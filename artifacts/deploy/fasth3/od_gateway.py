"""Thin OpenDirector-facing gateway for a native vLLM-Omni H3-family service.

OpenDirector probes ``GET {base}/omni/capabilities`` and maps that document onto
its video capability model. A native ``vllm-omni serve`` does not implement that
endpoint, so the availability check reports ``protocol_unavailable`` even though
``/v1/videos`` already speaks the wire protocol OpenDirector's ``vllm_omni``
adapter uses. This gateway answers the discovery document for one FastH3
deployment and proxies every other request unchanged to the real service.

Run (FastH3, ref2va):
  python od_gateway.py --backend http://<host>:18091 --listen 127.0.0.1:18092 \
      --model minimax-h3-fasth3

Run (native MiniMax-H3, t2va + fl2va):
  python od_gateway.py --mode h3 --backend http://<host>:9198 --listen 127.0.0.1:18094 \
      --model minimax-h3
"""
from __future__ import annotations

import argparse
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

MODEL_ID = "minimax-h3-fasth3"
DEFAULT_MODE = "fasth3"
BACKEND = "http://127.0.0.1:18091"


def _video_generation_profile(profile_id: str, required_inputs: list[str], reason_code: str, observed: str) -> dict:
    inputs = {"text": {"support": "supported", "min_count": 1, "max_count": 1}}
    if "image" in required_inputs:
        inputs["image"] = {"support": "supported", "min_count": 1, "max_count": 1}
    return {
        "id": profile_id,
        "support": "supported",
        "required_inputs": required_inputs,
        "outputs": ["video"],
        "reason_code": reason_code,
        "routes": [
            {
                "method": "POST",
                "path": "/v1/videos",
                "transport": "http",
                "exposure": "enabled",
            }
        ],
        "request": {
            "inputs": inputs,
            "required_any_of": [["text"]],
            "parameters": {
                "seconds": {"support": "supported", "type": "integer", "minimum": 4, "maximum": 15},
                "size": {"support": "supported", "type": "string"},
                "seed": {"support": "supported", "type": "integer"},
                "num_inference_steps": {
                    "support": "supported",
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                },
            },
        },
    }


def text_to_video_profile(mode: str, observed: str) -> dict:
    if mode == "h3":
        # Native MiniMax-H3 checkpoints advertise tasks ["t2va", "fl2va"].
        return _video_generation_profile("text_to_video", ["text"], "h3_t2va_native_schedule", observed)
    return {
        "id": "text_to_video",
        "support": "unsupported",
        "reason_code": "ref2va_requires_reference_image",
    }


def capabilities(model_id: str, mode: str = DEFAULT_MODE) -> dict:
    observed = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    return {
        "object": "omni.capabilities",
        "schema_version": 1,
        "observed_at": observed,
        "models": [
            {
                "id": model_id,
                "operations": {
                    "video_generation": {
                        "support": "supported",
                        "exposure": "enabled",
                        "reason_code": "fasth3_ref2va_image_reference",
                        "execution": {
                            "state": "unpaused",
                            "scope": "deployment",
                            "observed_at": observed,
                        },
                        "profiles": [
                            {
                                "id": "image_to_video",
                                "support": "supported",
                                "required_inputs": ["text", "image"],
                                "outputs": ["video"],
                                "reason_code": "ref2va_reference_image",
                                "routes": [
                                    {
                                        "method": "POST",
                                        "path": "/v1/videos",
                                        "transport": "http",
                                        "exposure": "enabled",
                                    }
                                ],
                                "request": {
                                    "inputs": {
                                        "text": {"support": "supported", "min_count": 1, "max_count": 1},
                                        "image": {"support": "supported", "min_count": 1, "max_count": 1},
                                    },
                                    "required_any_of": [["text"]],
                                    "parameters": {
                                        "seconds": {
                                            "support": "supported",
                                            "type": "integer",
                                            "minimum": 4,
                                            "maximum": 15,
                                        },
                                        "size": {"support": "supported", "type": "string"},
                                        "seed": {"support": "supported", "type": "integer"},
                                        "num_inference_steps": {
                                            "support": "supported",
                                            "type": "integer",
                                            "minimum": 1,
                                            "maximum": 200,
                                        },
                                    },
                                },
                            },
                            text_to_video_profile(mode, observed),
                            {
                                "id": "video_to_video",
                                "support": "unsupported",
                                "reason_code": "video_references_not_supported",
                            },
                        ],
                    }
                },
            }
        ],
    }


def _multipart_boundary(content_type: str) -> bytes | None:
    for chunk in (content_type or "").split(";"):
        chunk = chunk.strip()
        if chunk.startswith("boundary="):
            value = chunk[len("boundary="):].strip().strip('"')
            return value.encode("latin-1")
    return None


_RATIOS = (("16:9", 16 / 9), ("9:16", 9 / 16), ("1:1", 1.0), ("4:3", 4 / 3), ("3:4", 3 / 4))


def _ratio_from_size(size: str) -> str:
    try:
        width, height = (float(part) for part in size.lower().split("x", 1))
    except Exception:
        return "16:9"
    if width <= 0 or height <= 0:
        return "16:9"
    aspect = width / height
    return min(_RATIOS, key=lambda item: abs(__import__("math").log(item[1] / aspect)))[0]


def _parts(body: bytes, content_type: str):
    boundary = _multipart_boundary(content_type)
    if boundary is None:
        return None, None
    delimiter = b"--" + boundary
    parsed = []
    for segment in body.split(delimiter):
        if not segment or segment in (b"--\r\n", b"--", b"\r\n"):
            parsed.append((None, segment))
            continue
        header_end = segment.find(b"\r\n\r\n")
        if header_end < 0:
            parsed.append((None, segment))
            continue
        parsed.append((segment[:header_end], segment[header_end + 4 :]))
    return parsed, delimiter


def _part_name(header: bytes) -> str | None:
    marker = b'name="'
    start = header.find(marker)
    if start < 0:
        return None
    start += len(marker)
    end = header.find(b'"', start)
    return header[start:end].decode("latin-1") if end > start else None


def _rewrite_video_form(body: bytes, content_type: str, model_id: str | None) -> bytes:
    """Make the OpenDirector upload acceptable to a native vLLM-Omni server.

    Two incompatibilities are repaired here:

    1. OpenDirector posts ``model`` = the connection's ``modelId`` (e.g.
       ``minimax-h3``) while the deployment serves the checkpoint path, which
       the server rejects with ``Model mismatch``. Rewrite that part to the
       served id, or drop it when the id is unknown (the field is optional).
    2. The ``vllm-omni-h3`` adapter omits ``aspect_ratio`` whenever it already
       sent a ``size``, but the native H3 pipeline always requires
       ``aspect_ratio`` for ``t2va`` and fails the job with
       ``t2va requires an explicit aspect_ratio``. Add it top-level, derived
       from ``size`` (or ``extra_params.ratio``), defaulting to ``16:9``.
    """
    parsed, delimiter = _parts(body, content_type)
    if parsed is None:
        return body
    fields = {}
    for header, payload in parsed:
        if header is None:
            continue
        name = _part_name(header)
        if name is not None:
            fields[name] = payload.rstrip(b"\r\n")

    task = None
    extra_raw = fields.get("extra_params")
    if extra_raw:
        try:
            import json

            extra = json.loads(extra_raw.decode())
            if isinstance(extra, dict):
                task = extra.get("task")
        except Exception:
            extra = None
    need_aspect = (
        task == "t2va"
        and "aspect_ratio" not in fields
        and "input_reference" not in fields
        and "input_references" not in fields
    )
    aspect = None
    if need_aspect:
        if fields.get("size"):
            aspect = _ratio_from_size(fields["size"].decode("latin-1", "ignore"))
        elif fields.get("width") and fields.get("height"):
            aspect = _ratio_from_size(f"{fields['width'].decode() }x{fields['height'].decode()}")
        elif isinstance(extra_raw and extra, dict) and extra.get("ratio") in dict(_RATIOS):
            aspect = extra["ratio"]
        else:
            aspect = "16:9"

    rebuilt = []
    for header, payload in parsed:
        if header is not None:
            name = _part_name(header)
            if name == "model":
                if model_id is None:
                    continue
                rebuilt.append((header, model_id.encode() + b"\r\n"))
                continue
            if name == "aspect_ratio" and aspect is not None:
                rebuilt.append((header, aspect.encode() + b"\r\n"))
                continue
        rebuilt.append((header, payload))

    if need_aspect:
        header = b'\r\nContent-Disposition: form-data; name="aspect_ratio"'
        # insert as a regular part just before the closing boundary segment
        rebuilt.insert(max(len(rebuilt) - 1, 0), (header, aspect.encode() + b"\r\n"))

    chunks = []
    for header, payload in rebuilt:
        if header is None:
            chunks.append(payload)
        else:
            chunks.append(header + b"\r\n\r\n" + payload)
    return delimiter.join(chunks)


def _served_model_id(client: httpx.Client, base: str) -> str | None:
    try:
        response = client.get(f"{base}/v1/models", timeout=10.0)
        payload = response.json()
        data = payload.get("data") or []
        if data and isinstance(data[0], dict) and data[0].get("id"):
            return str(data[0]["id"])
    except Exception:
        return None
    return None


def build_app(model_id: str, backend: str, mode: str = DEFAULT_MODE) -> FastAPI:
    app = FastAPI(title="FastH3 OpenDirector gateway")
    base = backend.rstrip("/")
    passthrough_headers = ("content-type", "accept", "authorization", "user-agent")
    served_model: dict[str, str | None] = {}

    def backend_model_id() -> str | None:
        if "id" not in served_model:
            with httpx.Client() as probe:
                served_model["id"] = _served_model_id(probe, base)
        return served_model["id"]

    @app.get("/v1/omni/capabilities")
    def omni_capabilities() -> JSONResponse:
        return JSONResponse(capabilities(model_id, mode))

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"])
    async def proxy(path: str, request: Request):
        url = f"{base}/{path}"
        headers = {key: value for key, value in request.headers.items() if key.lower() in passthrough_headers}
        body = await request.body()
        if path.rstrip("/") == "v1/videos" and request.method == "POST" and "multipart/form-data" in headers.get("content-type", ""):
            body = _rewrite_video_form(body, headers.get("content-type", ""), backend_model_id())
        client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=15.0))
        upstream_request = client.build_request(
            request.method, url, params=request.query_params, headers=headers, content=body
        )
        upstream = await client.send(upstream_request, stream=True)
        response_headers = {
            key: value
            for key, value in upstream.headers.items()
            if key.lower() in ("content-type", "content-length", "content-disposition", "etag")
        }

        async def stream():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()
                await client.aclose()

        return StreamingResponse(stream(), status_code=upstream.status_code, headers=response_headers)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="FastH3 OpenDirector gateway")
    parser.add_argument("--backend", default=BACKEND)
    parser.add_argument("--listen", default="127.0.0.1:18092")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--mode", choices=("fasth3", "h3"), default=DEFAULT_MODE)
    args = parser.parse_args()
    host, port = args.listen.rsplit(":", 1)
    import uvicorn

    uvicorn.run(build_app(args.model, args.backend, args.mode), host=host, port=int(port), log_level="warning")


if __name__ == "__main__":
    main()
