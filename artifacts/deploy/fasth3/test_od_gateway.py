import json
import unittest

import httpx
from fastapi.testclient import TestClient

from artifacts.deploy.fasth3 import od_gateway


def wire_response(status, payload, **headers):
    """Simulate the unconsumed response body received from the network."""
    if isinstance(payload, dict):
        payload = json.dumps(payload).encode()
        headers.setdefault("content_type", "application/json")
    return httpx.Response(status, headers={key.replace("_", "-"): value for key, value in headers.items()},
                          stream=httpx.ByteStream(payload))


class GatewayTests(unittest.TestCase):
    def app_client(self, handler, mode="h3"):
        return TestClient(od_gateway.build_app("gateway-alias", "http://backend", mode,
                                               transport=httpx.MockTransport(handler)))

    def test_capabilities_label_fixed_eight_steps_and_native_t2va(self):
        for mode in ("h3", "fasth3"):
            with self.subTest(mode=mode), self.app_client(lambda req: self.fail("probe should be local"), mode) as client:
                data = client.get("/v1/omni/capabilities").json()
            profiles = data["models"][0]["operations"]["video_generation"]["profiles"]
            by_id = {entry["id"]: entry for entry in profiles}
            self.assertEqual(by_id["text_to_video"]["support"], "supported" if mode == "h3" else "unsupported")
            settings = by_id["image_to_video"]["request"]["parameters"]["num_inference_steps"]
            self.assertEqual((settings["minimum"], settings["maximum"]), (1, 200) if mode == "h3" else (8, 8))

    def test_only_read_only_job_poll_retries_connection_timeout(self):
        calls = []

        def handler(req):
            calls.append((req.method, req.url.path))
            if len(calls) < 3:
                raise httpx.ConnectTimeout("simulated upstream disconnect", request=req)
            return wire_response(200, {"status": "completed"})

        with self.app_client(handler) as client:
            response = client.get("/v1/videos/existing-job")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "completed"})
        self.assertEqual(calls, [("GET", "/v1/videos/existing-job")] * 3)

    def test_does_not_retry_submit_or_real_failed_job(self):
        calls = []

        def handler(req):
            calls.append(req.method)
            if req.method == "POST":
                raise httpx.ConnectTimeout("unknown post outcome", request=req)
            return wire_response(500, {"status": "failed", "error": {"message": "backend failed"}})

        with self.app_client(handler) as client:
            self.assertEqual(client.post("/v1/videos", json={"prompt": "test"}).status_code, 504)
            response = client.get("/v1/videos/existing-job")
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["status"], "failed")
        self.assertEqual(calls, ["POST", "GET"])

    def test_multipart_rewrite_preserves_prompt_and_uses_backend_alias(self):
        changed = []

        def handler(req):
            if req.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "/server/native-model"}]})
            changed.append(req.content)
            return wire_response(200, {"id": "existing-id"})

        prompt = "小猫在草地上玩耍"
        with self.app_client(handler) as client:
            response = client.post("/v1/videos", files=[("model", (None, "gateway-alias")),
                                   ("size", (None, "480x864")), ("prompt", (None, prompt)),
                                   ("extra_params", (None, json.dumps({"task": "t2va"})))])
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'name="model"\r\n\r\n/server/native-model\r\n', changed[0])
        self.assertIn(b'name="aspect_ratio"\r\n\r\n9:16\r\n', changed[0])
        self.assertIn(prompt.encode(), changed[0])

    def test_preserves_uploaded_file_bytes_and_quoted_boundary(self):
        before = (b'--form\r\nContent-Disposition: form-data; name="model"\r\n\r\nalias\r\n'
                  b'--form\r\nContent-Disposition: form-data; name="input_references"; filename="model"\r\n\r\n'
                  b'\x00content--form-test\r\n--form--\r\n')
        after = od_gateway._rewrite_video_form(before, 'multipart/form-data; boundary="form"', "target")
        self.assertEqual(after, before.replace(b"\r\n\r\nalias\r\n", b"\r\n\r\ntarget\r\n", 1))

    def test_content_is_streamed_with_range_headers(self):
        data = b"\x00\x00\x00\x18ftypisom"

        def handler(req):
            self.assertEqual(req.headers.get("range"), "bytes=0-11")
            return wire_response(206, data, content_type="video/mp4", content_range="bytes 0-11/12")

        with self.app_client(handler) as client:
            response = client.get("/v1/videos/id/content", headers={"range": "bytes=0-11"})
        self.assertEqual(response.status_code, 206)
        self.assertEqual(response.content, data)
        self.assertEqual(response.headers["content-range"], "bytes 0-11/12")
