"""Thin OpenDirector-facing gateway for a native vLLM-Omni FastH3 service.

OpenDirector probes ``GET {base}/omni/capabilities`` and maps that document onto
its video capability model. A native ``vllm-omni serve`` does not implement that
endpoint, so the availability check reports ``protocol_unavailable`` even though
``/v1/videos`` already speaks the wire protocol OpenDirector's ``vllm_omni``
adapter uses. This gateway answers the discovery document for one FastH3
deployment and proxies every other request unchanged to the real service.

Run:  python od_gateway.py --backend http://<host>:18091 --listen 127.0.0.1:18092 \
          --model minimax-h3-fasth3
"""
from __future__ import annotations

import argparse
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

MODEL_ID = "minimax-h3-fasth3"
BACKEND = "http://127.0.0.1:18091"


def capabilities(model_id: str) -> dict:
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
                            {
                                "id": "text_to_video",
                                "support": "unsupported",
                                "reason_code": "ref2va_requires_reference_image",
                            },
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


def build_app(model_id: str, backend: str) -> FastAPI:
    app = FastAPI(title="FastH3 OpenDirector gateway")
    base = backend.rstrip("/")
    passthrough_headers = ("content-type", "accept", "authorization", "user-agent")

    @app.get("/v1/omni/capabilities")
    def omni_capabilities() -> JSONResponse:
        return JSONResponse(capabilities(model_id))

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"])
    async def proxy(path: str, request: Request):
        url = f"{base}/{path}"
        headers = {key: value for key, value in request.headers.items() if key.lower() in passthrough_headers}
        body = await request.body()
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
    args = parser.parse_args()
    host, port = args.listen.rsplit(":", 1)
    import uvicorn

    uvicorn.run(build_app(args.model, args.backend), host=host, port=int(port), log_level="warning")


if __name__ == "__main__":
    main()
