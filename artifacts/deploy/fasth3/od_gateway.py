"""Thin OpenDirector-facing gateway for a native vLLM-Omni H3-family service.

An existing ``vllm-omni serve`` backend may not implement that endpoint.
This gateway supplies the discovery document, adapts model aliases and the
native H3 aspect ratio field, and streams results without storing them.

Run (FastH3, ref2va):
  python od_gateway.py --backend http://<host>:18091 --listen 127.0.0.1:18092 \
      --model minimax-h3-fasth3

Run (native MiniMax-H3, t2va + fl2va):
  python od_gateway.py --mode h3 --backend http://<host>:9198 --listen 127.0.0.1:18094 \
      --model minimax-h3
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import math
import re
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

MODEL_ID = "minimax-h3-fasth3"
DEFAULT_MODE = "fasth3"
BACKEND = "http://127.0.0.1:18091"


def _video_generation_profile(profile_id: str, required_inputs: list[str], reason_code: str, steps: tuple[int, int]) -> dict:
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
                    "minimum": steps[0],
                    "maximum": steps[1],
                },
            },
        },
    }


def capabilities(model_id: str, mode: str = DEFAULT_MODE) -> dict:
    observed = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    h3 = mode == "h3"
    profiles = [
        _video_generation_profile(
            "image_to_video", ["text", "image"], "h3_fl2va" if h3 else "ref2va_reference_image",
            (1, 200) if h3 else (8, 8),
        ),
        _video_generation_profile("text_to_video", ["text"], "h3_t2va_native_schedule", (1, 200)) if h3 else {
            "id": "text_to_video", "support": "unsupported", "reason_code": "ref2va_requires_reference_image",
        },
        {"id": "video_to_video", "support": "unsupported", "reason_code": "video_references_not_supported"},
    ]
    return {
        "object": "omni.capabilities",
        "schema_version": 1,
        "observed_at": observed,
        "models": [{
            "id": model_id,
            "operations": {
                "video_generation": {
                    "support": "supported",
                    "exposure": "enabled",
                    "reason_code": "h3_native" if h3 else "fasth3_ref2va_image_reference",
                    "execution": {"state": "unpaused", "scope": "deployment", "observed_at": observed},
                    "profiles": profiles,
                },
            },
        }],
    }


def _multipart_boundary(content_type: str) -> bytes | None:
    for chunk in (content_type or "").split(";"):
        chunk = chunk.strip()
        if chunk.startswith("boundary="):
            value = chunk[len("boundary="):].strip().strip('"')
            return value.encode("latin-1")
    return None


_RATIOS = (("16:9", 16 / 9), ("9:16", 9 / 16), ("1:1", 1.0), ("4:3", 4 / 3), ("3:4", 3 / 4))


def _ratio_from_size(size: bytes) -> str | None:
    found = re.fullmatch(rb"([0-9]{1,5})[xX]([0-9]{1,5})", size.strip())
    if not found:
        return None
    width, height = map(int, found.groups())
    if width == 0 or height == 0:
        return None
    aspect = width / height
    return min(_RATIOS, key=lambda item: abs(math.log(item[1] / aspect)))[0]


def _parts(body: bytes, content_type: str):
    boundary = _multipart_boundary(content_type)
    if not boundary or not body.startswith(b"--" + boundary + b"\r\n"):
        return None, None
    # A boundary is a line delimiter, not every occurrence of its token in
    # the body. Keep each leading/trailing CRLF for byte-preserving output.
    delimiter = b"--" + boundary
    start = len(delimiter)
    segments = [b""]
    pattern = re.compile(rb"\r\n" + re.escape(delimiter) + rb"(?=\r\n|--(?:\r\n|$))")
    for match in pattern.finditer(body, start):
        segments.append(body[start : match.start() + 2])
        start = match.end()
    segments.append(body[start:])
    if segments[-1] not in (b"--\r\n", b"--"):
        return None, None
    parsed = []
    for segment in segments:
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
    for line in header.split(b"\r\n"):
        key, _, value = line.partition(b":")
        if key.lower() == b"content-disposition":
            found = re.search(rb'(?:^|;)[ \t]*name="([^"\r\n]+)"', value)
            return found[1].decode("latin-1") if found else None
    return None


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

    try:
        extra = json.loads(fields.get("extra_params", b"{}"))
    except (ValueError, UnicodeError):
        extra = {}
    if not isinstance(extra, dict):
        extra = {}
    need_aspect = (
        extra.get("task") == "t2va" and not fields.get("aspect_ratio")
        and "input_reference" not in fields and "input_references" not in fields
    )
    aspect = None
    if need_aspect:
        allowed = dict(_RATIOS)
        explicit = extra.get("aspect_ratio") or extra.get("ratio")
        if isinstance(explicit, str) and explicit in allowed:
            aspect = explicit
        else:
            size = fields.get("size") or (fields.get("width", b"") + b"x" + fields.get("height", b""))
            aspect = _ratio_from_size(size) or "16:9"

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

    if need_aspect and "aspect_ratio" not in fields:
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


async def _served_model_id(client: httpx.AsyncClient, base: str, headers: dict) -> str | None:
    try:
        response = await client.get(f"{base}/v1/models", headers=headers, timeout=10.0)
        response.raise_for_status()
        data = response.json().get("data") or []
        if data and isinstance(data[0], dict) and data[0].get("id"):
            return str(data[0]["id"])
    except (httpx.HTTPError, ValueError, AttributeError):
        return None
    return None


def _upstream_error(status_code: int) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": "upstream_timeout" if status_code == 504 else "upstream_unavailable",
                   "message": "The upstream connection failed; check any existing job before retrying."}},
        status_code=status_code,
    )


def build_app(model_id: str, backend: str, mode: str = DEFAULT_MODE, *, transport=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=15.0),
                                     trust_env=False, transport=transport) as client:
            app.state.upstream = client
            yield

    app = FastAPI(title="H3 / FastH3 OpenDirector gateway", lifespan=lifespan)
    base = backend.rstrip("/")
    passthrough_headers = {"content-type", "accept", "authorization", "user-agent", "range"}

    @app.get("/v1/omni/capabilities")
    def omni_capabilities() -> JSONResponse:
        return JSONResponse(capabilities(model_id, mode))

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"])
    async def proxy(path: str, request: Request):
        client = request.app.state.upstream
        url = f"{base}/{path}"
        headers = {key: value for key, value in request.headers.items() if key.lower() in passthrough_headers}
        body = await request.body()
        if (path == "v1/videos" and request.method == "POST"
                and "multipart/form-data" in headers.get("content-type", "").lower()):
            # Discover the current backend alias instead of caching a failed
            # lookup or the model ID of a process that has since been replaced.
            auth = {key: val for key, val in headers.items() if key.lower() == "authorization"}
            backend_id = await _served_model_id(client, base, auth)
            body = _rewrite_video_form(body, headers["content-type"], backend_id)

        status_poll = request.method == "GET" and re.fullmatch(r"v1/videos/[^/]+", path) is not None
        # Retry only transport failures before an upstream response exists. A
        # real 500 can be a terminal failed-job payload and must pass through.
        attempts = 3 if status_poll else 1
        for attempt in range(attempts):
            kwargs = {"timeout": httpx.Timeout(8.0, connect=5.0)} if status_poll else {}
            outgoing = client.build_request(request.method, url, params=request.query_params,
                                            headers=headers, content=body, **kwargs)
            try:
                upstream = await client.send(outgoing, stream=True)
                break
            except httpx.TransportError as exc:
                if attempt + 1 == attempts:
                    return _upstream_error(504 if isinstance(exc, httpx.TimeoutException) else 502)
                await asyncio.sleep(0.25 * (attempt + 1))

        response_headers = {
            key: value for key, value in upstream.headers.items()
            if key.lower() in {"content-type", "content-length", "content-disposition", "content-encoding",
                               "content-range", "accept-ranges", "etag"}
        }

        async def stream():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()

        return StreamingResponse(stream(), status_code=upstream.status_code, headers=response_headers,
                                 background=BackgroundTask(upstream.aclose))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="H3 / FastH3 OpenDirector gateway")
    parser.add_argument("--backend", help="upstream origin, without /v1")
    parser.add_argument("--listen", help="local HOST:PORT; defaults to 18094 for H3, 18092 for FastH3")
    parser.add_argument("--model", help="model ID advertised to OpenDirector")
    parser.add_argument("--mode", choices=("fasth3", "h3"), default=DEFAULT_MODE)
    args = parser.parse_args()
    h3 = args.mode == "h3"
    model_id = args.model or ("minimax-h3" if h3 else MODEL_ID)
    backend = args.backend or ("http://127.0.0.1:9198" if h3 else BACKEND)
    host, port = (args.listen or ("127.0.0.1:18094" if h3 else "127.0.0.1:18092")).rsplit(":", 1)
    import uvicorn

    uvicorn.run(build_app(model_id, backend, args.mode), host=host, port=int(port), log_level="warning")


if __name__ == "__main__":
    main()
