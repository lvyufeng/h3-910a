"""Single-image wire and saved-job evidence tests; no network, media, or devices."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from email import policy
from email.parser import BytesParser
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from runtime import smoke_singularity_variant as smoke


PNG = b"\x89PNG\r\n\x1a\n"
JOB = "video_gen_" + "1" * 32
FOREIGN_JOB = "video_gen_" + "2" * 32
BASE = "http://127.0.0.1:28476/v1"
JOB_URL = f"{BASE}/videos/{JOB}"
PROMPT = "自然声音\r\nsingle image"
RECEIPT = "singularity-smoke-receipt.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parts(body, content_type):
    headers = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode()
    return list(BytesParser(policy=policy.default).parsebytes(headers + body).iter_parts())


class WireSnapshotTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        root_patch = patch.object(smoke, "DATA_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def test_one_snapshot_binds_each_wire_format_after_source_mutation(self):
        for suffix, mime, header in (
            (".PNG", "image/png", PNG),
            (".jpg", "image/jpeg", b"\xff\xd8\xff"),
            (".jpeg", "image/jpeg", b"\xff\xd8\xff"),
            (".webp", "image/webp", b"RIFF\x04\x00\x00\x00WEBP"),
        ):
            with self.subTest(suffix=suffix):
                path = self.root / ('private"name\r\n' + suffix)
                original = header + b"before\x00\r\n"
                path.write_bytes(original)
                encoder = smoke.multipart

                def mutate_then_encode(form, refs):
                    path.write_bytes(header + b"different synthetic evidence")
                    return encoder(form, refs)

                with (patch.object(smoke, "multipart", side_effect=mutate_then_encode),
                      patch.object(smoke, "read_bounded_file", wraps=smoke.read_bounded_file) as read):
                    form, body, content_type, ref = smoke.submission(PROMPT, path)
                read.assert_called_once_with(path, smoke.IMAGE_LIMIT)
                wire = parts(body, content_type)
                files = [part for part in wire if part.get_filename() is not None]
                self.assertEqual(len(files), 1)
                payload = files[0].get_payload(decode=True)
                self.assertEqual(payload, original)
                self.assertEqual((ref["bytes"], ref["sha256"]), (len(payload), digest(payload)))
                self.assertEqual(ref["path"], str(path))
                self.assertEqual(ref["wire_field"], files[0].get_param("name", header="Content-Disposition"))
                self.assertEqual(files[0].get_filename(), "ref-1" + suffix.lower())
                self.assertEqual(files[0].get_content_type(), mime)
                fields = [(part.get_param("name", header="Content-Disposition"), part.get_payload(decode=True))
                          for part in wire if part.get_filename() is None]
                self.assertEqual(fields, [(name, str(value).encode("utf-8")) for name, value in form.items()])
                self.assertNotIn(str(path).encode(), body)

    def test_growth_after_fstat_cannot_stretch_the_bound(self):
        image = self.root / "ref.png"
        image.write_bytes(PNG)
        real_fstat = os.fstat

        def grow(fd):
            info = real_fstat(fd)
            with image.open("ab") as handle:
                handle.write(b"growth past the byte limit")
            return info

        with (patch.object(smoke, "IMAGE_LIMIT", 16), patch.object(smoke.os, "fstat", side_effect=grow),
              self.assertRaisesRegex(ValueError, "snapshot exceeds")):
            smoke.submission(PROMPT, image)

    def test_invalid_empty_symlink_and_large_references_never_encode(self):
        invalid = self.root / "signature.jpeg"
        invalid.write_bytes(PNG)
        big = self.root / "oversized.webp"
        big.write_bytes(b"RIFF\x00\x00\x00\x00WEBP" + b"a" * 20)
        empty = self.root / "empty.png"
        empty.touch()
        link = self.root / "link.png"
        link.symlink_to(invalid)
        for path, message in ((invalid, "signature"), (big, "bounded regular"), (empty, "bounded regular"),
                              (link, "canonical"), (Path("relative.png"), "canonical")):
            with (self.subTest(path=path.name), patch.object(smoke, "IMAGE_LIMIT", 16),
                  patch.object(smoke, "multipart") as encoder, self.assertRaisesRegex(ValueError, message)):
                smoke.submission(PROMPT, path)
            encoder.assert_not_called()

    def test_embedded_wire_boundary_is_rejected(self):
        image = self.root / "ref.png"
        token = "a" * 32
        image.write_bytes(PNG + b"\r\n--h3-job-" + token.encode("ascii") + b"\r\n")
        with (patch("uuid.uuid4", return_value=SimpleNamespace(hex=token)),
              self.assertRaisesRegex(ValueError, "boundary collides")):
            smoke.submission(PROMPT, image)

    def test_body_digest_is_attempt_specific_not_the_input_digest(self):
        image = self.root / "ref.png"
        image.write_bytes(PNG + b"unchanged")
        with patch("uuid.uuid4", side_effect=[SimpleNamespace(hex=i * 32) for i in "ab"]):
            first = smoke.submission(PROMPT, image)
            second = smoke.submission(PROMPT, image)
        self.assertEqual((first[0], first[3]), (second[0], second[3]))
        self.assertNotEqual(digest(first[1]), digest(second[1]))


class StubTransport:
    """Exercise the real HTTP Request and wait helper with in-memory JSON only."""

    def __init__(self):
        self.calls = []
        self.at_post = None
        self.post_reply = None
        self.final_reply = None
        self.final_http = None
        self.model = smoke.ALIAS

    def open(self, req, timeout):
        method, url = req.get_method(), req.full_url
        self.calls.append((method, url, timeout))
        if (method, url) == ("GET", f"{BASE}/models"):
            value = {"data": [{"id": self.model}]}
        elif (method, url) == ("POST", f"{BASE}/videos"):
            if self.at_post:
                self.at_post(req)
            if isinstance(self.post_reply, Exception):
                raise self.post_reply
            value = self.post_reply
        elif (method, url) == ("GET", JOB_URL):
            value = self.final_reply
            if self.final_http is not None:
                raise HTTPError(url, self.final_http, "synthetic", None, BytesIO(json.dumps(value).encode()))
        else:
            raise AssertionError(f"Unexpected synthetic request: {method} {url}")
        return BytesIO(json.dumps(value).encode())


class SavedJobContractTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.ref = self.root / "ref.png"
        self.ref.write_bytes(PNG + b"original")
        self.attempt_file = self.root / smoke.ATTEMPT_FILE
        self.saved_file = self.root / smoke.SUBMITTED_FILE
        self.receipt = self.root / RECEIPT
        self.client = StubTransport()
        stack.enter_context(patch.object(smoke.socket, "gethostname", return_value="ascend88"))
        stack.enter_context(patch.object(smoke, "DATA_ROOT", self.root))
        stack.enter_context(patch.object(smoke, "select_endpoint", return_value=(self.root, BASE)))
        stack.enter_context(patch.object(smoke.request, "build_opener", return_value=self.client))
        self.fetch = stack.enter_context(patch.object(smoke, "fetch_video"))
        self.census = stack.enter_context(patch.object(smoke, "media_census", return_value={"synthetic_probe": True}))

    def invoke(self, args, error=None):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as err:
            if error is None:
                return smoke.main(args)
            with self.assertRaises(SystemExit) as cm:
                smoke.main(args)
            self.assertEqual(cm.exception.code, 2)
            self.assertRegex(err.getvalue(), error)

    def fresh(self, *extra, error=None):
        return self.invoke(["--prompt", PROMPT, "--image", str(self.ref), *extra], error=error)

    def resume(self, *extra, error=None, job=JOB):
        return self.invoke(["--wait-id", job, *extra], error=error)

    @staticmethod
    def response(status="queued", *, seconds=10, size="1344x768"):
        # Native schema uses seconds as a string, fps as a float, no seed/ref echo.
        return {"id": JOB, "model": smoke.ALIAS, "prompt": PROMPT,
                "size": size, "seconds": str(seconds), "fps": 24.0,
                "num_frames": {5: 124, 10: 243}[seconds], "object": "video",
                "quality": "lossless", "created_at": 101, "status": status}

    def capture_original(self):
        self.client.post_reply = self.response()
        self.client.final_http = 404
        self.client.final_reply = {"detail": "synthetic poll interruption"}
        self.fresh("--seconds", "10", "--size", "1344x768", "--seed", "802", error="Status query returned HTTP 404")
        self.assertEqual([(m, u) for m, u, _ in self.client.calls], [
            ("GET", f"{BASE}/models"), ("POST", f"{BASE}/videos"), ("GET", JOB_URL)])
        self.assertTrue(self.saved_file.is_file())
        self.assertFalse(self.receipt.exists())
        self.client.calls.clear()
        self.client.final_http = None
        self.client.final_reply = self.response("completed")
        return self.attempt_file.read_bytes(), self.saved_file.read_bytes()

    def test_single_post_persists_exact_claim_before_wire_and_native_defaults(self):
        self.client.post_reply = self.response(seconds=5, size="832x480")
        self.client.final_reply = {**self.response("failed", seconds=5, size="832x480"),
                                   "seconds": 5, "error": {"message": "synthetic failure"}}
        self.client.final_http = 500
        wire_digest = []

        def at_post(req):
            attempt = json.loads(self.attempt_file.read_bytes())
            self.assertFalse(self.saved_file.exists())
            self.assertEqual(self.attempt_file.stat().st_mode & 0o777, 0o600)
            wire_digest.append(digest(req.data))
            self.assertEqual((attempt["request_sha256"], attempt["content_type"]),
                             (wire_digest[-1], req.get_header("Content-type")))
            file = parts(req.data, attempt["content_type"])[-1]
            payload = file.get_payload(decode=True)
            self.assertEqual((attempt["reference"]["bytes"], attempt["reference"]["sha256"]),
                             (len(payload), digest(payload)))
            self.assertEqual((attempt["host"], attempt["endpoint"], attempt["model"]), ("ascend88", BASE, smoke.ALIAS))
            form = attempt["fields"]
            self.assertEqual((form["size"], form["seconds"], form["num_frames"], form["fps"], form["seed"]),
                             ("832x480", 5, 124, 24, 323))
            self.assertEqual((form["num_inference_steps"], form["flow_shift"], json.loads(form["extra_params"])),
                             (50, 12, {"task": "ref2va", "audio_flow_shift": 3}))

        self.client.at_post = at_post
        # Stub the clock-facing wrapper (not the transport) to verify the full wait budget.
        with patch.object(smoke, "wait_for_job", wraps=smoke.wait_for_job) as wait:
            self.assertEqual(self.fresh(), 1)
        wait.assert_called_once_with(self.client, JOB_URL, 5400, 5)
        self.assertEqual([(m, u) for m, u, _ in self.client.calls], [
            ("GET", f"{BASE}/models"), ("POST", f"{BASE}/videos"), ("GET", JOB_URL)])
        self.assertEqual(self.client.calls[1][2], 60)
        saved = json.loads(self.saved_file.read_bytes())
        receipt = json.loads(self.receipt.read_bytes())
        self.assertEqual(saved["id"], JOB)  # historical cleanup reader's key
        self.assertEqual(saved["_singularity_attempt_sha256"], digest(self.attempt_file.read_bytes()))
        self.assertEqual(receipt["attempt_sha256"], saved["_singularity_attempt_sha256"])
        self.assertEqual(receipt["request_sha256"], wire_digest[0])
        self.assertEqual((receipt["mode"], receipt["client_wall_scope"]), ("single_post", "post_and_wait"))
        self.assertEqual((receipt["ended"]["id"], receipt["ended"]["model"], receipt["ended"]["status"]),
                         (JOB, smoke.ALIAS, "failed"))
        self.fetch.assert_not_called()
        self.census.assert_not_called()

    def test_resume_uses_saved_fields_only_without_source_or_new_multipart(self):
        original, saved = self.capture_original()
        self.ref.write_bytes(b"Not the original image and not a valid header")
        with (patch.object(smoke, "reference_file", side_effect=AssertionError("resnapshot")),
              patch.object(smoke, "multipart", side_effect=AssertionError("new multipart"))):
            self.assertEqual(self.resume("--timeout", "60"), 0)
        self.assertEqual([(m, u) for m, u, _ in self.client.calls], [("GET", f"{BASE}/models"), ("GET", JOB_URL)])
        self.fetch.assert_called_once_with(self.client, JOB_URL, self.root / "singularity-smoke.mp4")
        self.census.assert_called_once_with(self.root / "singularity-smoke.mp4", "1344x768", 10)
        result = json.loads(self.receipt.read_bytes())
        manifest = json.loads(original)
        self.assertEqual((result["fields"], result["reference"]), (manifest["fields"], manifest["reference"]))
        self.assertEqual((result["mode"], result["client_wall_scope"]), ("get_only_resume", "resume_wait_only"))
        self.assertEqual((self.attempt_file.read_bytes(), self.saved_file.read_bytes()), (original, saved))

    def test_explicit_request_assertions_fail_then_original_resumes(self):
        self.capture_original()
        same_bytes_other_path = self.root / "other.png"
        same_bytes_other_path.write_bytes(self.ref.read_bytes())
        for args, msg in (
            (("--prompt", "different"), "Resume prompt"), (("--seed", "323"), "Resume seed"),
            (("--size", "832x480"), "Resume size"), (("--seconds", "5"), "Resume seconds"),
            (("--image", str(same_bytes_other_path)), "Resume reference metadata"),
        ):
            with self.subTest(args=args):
                self.resume(*args, error=msg)
        original_image = self.ref.read_bytes()
        self.ref.write_bytes(PNG + b"mutated!")  # same length, different digest
        self.resume("--image", str(self.ref), error="Resume reference metadata")
        self.ref.write_bytes(original_image)
        self.resume(job=FOREIGN_JOB, error="Response ID differs")
        self.assertEqual(self.client.calls, [])
        self.assertFalse(self.receipt.exists())
        self.assertEqual(self.resume("--prompt", PROMPT, "--seed", "802", "--size", "1344x768",
                                     "--seconds", "10", "--image", str(self.ref)), 0)

    def test_malformed_stale_legacy_or_mixed_records_fail_before_get(self):
        original, saved = self.capture_original()
        manifest, ack = json.loads(original), json.loads(saved)
        for attempt, response, msg in (
            (original + b"\n", saved, "legacy/unlinked"),
            (json.dumps({k: v for k, v in manifest.items() if k != "schema"}).encode(), saved, "legacy/unlinked"),
            (original, json.dumps({k: v for k, v in ack.items() if not k.startswith("_")}).encode(), "legacy/unlinked"),
            (b'{"fields": {}, "fields": {}}', saved, "Duplicate key"),
            (b'{"fields":', saved, "Expecting value"),
        ):
            with self.subTest(error=msg):
                self.attempt_file.write_bytes(attempt)
                self.saved_file.write_bytes(response)
                self.resume(error=msg)
        for changed, message in (
            ({"endpoint": "http://127.0.0.1:28479/v1"}, "Original attempt host, endpoint or model"),
            ({"request_sha256": "junk"}, "wire digest"),
            ({"fields": {**manifest["fields"], "num_inference_steps": 8}}, "exact Singularity form"),
            ({"reference": {**manifest["reference"], "wire_field": "input_reference"}}, "saved reference metadata"),
        ):
            with self.subTest(changed=changed):
                raw = json.dumps({**manifest, **changed}).encode()
                self.attempt_file.write_bytes(raw)
                self.saved_file.write_text(json.dumps({**ack, "_singularity_attempt_sha256": digest(raw)}))
                self.resume(error=message)
        self.attempt_file.write_bytes(original)
        self.saved_file.write_text(json.dumps({**ack, "prompt": "different saved job"}))
        self.resume(error="Response prompt differs")
        self.saved_file.write_bytes(saved)
        self.saved_file.chmod(0o644)
        self.resume(error="owner-private record")
        self.saved_file.chmod(0o600)
        self.assertEqual(self.client.calls, [])
        self.assertFalse(self.receipt.exists())
        self.assertEqual(self.resume(), 0)

    def test_terminal_mismatch_never_downloads_or_attests(self):
        self.capture_original()
        correct = self.response("completed")
        for key, val, error in (
            ("id", FOREIGN_JOB, "Response ID"), ("id", None, "Response ID"),
            ("model", "minimax-h3", "Response model"), ("model", None, "Response model"),
            ("prompt", "different", "Response prompt"), ("size", "864x480", "Response size"),
            ("seconds", "5", "Response seconds"), ("seed", 999, "Response seed"),
            ("reference", {"sha256": "other"}, "Response reference"),
            ("num_frames", 124, "Response num_frames"), ("fps", 23.0, "Response fps"),
            ("created_at", 102, "creation timestamp differs"),
        ):
            with self.subTest(key=key, val=val):
                self.client.final_reply = {**correct, key: val}
                self.resume(error=error)
                self.assertFalse(self.receipt.exists())
        self.client.final_reply = {**correct, "id": FOREIGN_JOB, "status": "failed"}
        self.client.final_http = 500
        self.resume(error="Response ID")
        self.assertTrue(all(method == "GET" for method, _, _ in self.client.calls))
        self.fetch.assert_not_called()
        self.census.assert_not_called()
        self.assertFalse(self.receipt.exists())

    def test_lost_post_response_does_not_retry_or_invent_a_saved_job(self):
        self.client.post_reply = TimeoutError("synthetic POST response loss")
        self.fresh(error="POST not durably acknowledged.*never replay")
        original = self.attempt_file.read_bytes()
        self.assertFalse(self.saved_file.exists())
        self.assertEqual([m for m, _, _ in self.client.calls], ["GET", "POST"])
        self.fresh(error="submission evidence exists; do not replay")
        self.resume(error="singularity-submitted.json")
        self.assertEqual(self.attempt_file.read_bytes(), original)
        self.assertEqual([m for m, _, _ in self.client.calls], ["GET", "POST"])
        self.fetch.assert_not_called()
        self.assertFalse(self.receipt.exists())

    def test_wrong_post_identity_consumes_attempt_without_saving_ack(self):
        self.client.post_reply = {**self.response(seconds=5, size="832x480"), "prompt": "foreign POST response"}
        self.fresh(error="not durably acknowledged.*Response prompt differs")
        self.assertTrue(self.attempt_file.is_file())
        self.assertFalse(self.saved_file.exists())
        self.assertEqual([m for m, _, _ in self.client.calls], ["GET", "POST"])
        self.fresh(error="do not replay POST")
        self.assertEqual([m for m, _, _ in self.client.calls], ["GET", "POST"])

    def test_pre_post_guard_failure_leaves_no_claim_and_can_be_corrected(self):
        self.client.model = "other model"
        self.fresh(error="Live served-model identity differs")
        self.assertFalse(self.attempt_file.exists())
        self.assertEqual([m for m, _, _ in self.client.calls], ["GET"])
        self.client.model = smoke.ALIAS
        self.client.post_reply = self.response(seconds=5, size="832x480")
        self.client.final_reply = self.response("failed", seconds=5, size="832x480")
        self.assertEqual(self.fresh(), 1)
        self.assertEqual([m for m, _, _ in self.client.calls], ["GET", "GET", "POST", "GET"])
        self.fresh(error="Existing smoke outputs are never overwritten")
        self.resume(error="Existing smoke outputs are never overwritten")
        self.assertEqual([m for m, _, _ in self.client.calls], ["GET", "GET", "POST", "GET"])

    def test_host_timeout_and_non_private_run_checks_precede_any_request(self):
        with patch.object(smoke.socket, "gethostname", return_value="wrong-machine"):
            self.fresh(error="authorized ascend88")
        for timeout in (59, 7201):
            self.fresh("--timeout", str(timeout), error="bounded timeout")
        self.root.chmod(0o755)
        self.fresh(error="owner-private")
        self.root.chmod(0o700)
        self.assertEqual(self.client.calls, [])
        self.assertFalse(self.attempt_file.exists())


if __name__ == "__main__":
    unittest.main()
