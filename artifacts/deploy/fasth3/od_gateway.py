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


def _rewrite_model_field(body: bytes, content_type: str, model_id: str | None) -> bytes:
    """Native vLLM-Omni rejects a ``model`` field that differs from its served id.

    OpenDirector always posts the connection's ``modelId`` (e.g. ``minimax-h3``)
    while the A-machine deployment serves the checkpoint path, so the request
    would fail with ``Model mismatch``. Rewrite that one text part to the served
    id; if the backend id is unknown, drop the part (the service accepts no
    ``model`` field at all).
    """
    boundary = _multipart_boundary(content_type)
    if boundary is None:
        return body
    delimiter = b"--" + boundary
    segments = body.split(delimiter)
    rewritten = []
    for segment in segments:
        header_end = segment.find(b"\r\n\r\n")
        if header_end >= 0 and b'name="model"' in segment[:header_end]:
            if model_id is None:
                continue
            rewritten.append(segment[:header_end + 4] + model_id.encode() + b"\r\n")
            continue
        rewritten.append(segment)
    return delimiter.join(rewritten)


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
            body = _rewrite_model_field(body, headers.get("content-type", ""), backend_model_id())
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
