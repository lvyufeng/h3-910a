#!/usr/bin/env python3
"""Write ``manifest.json`` for the FastH3 V2 VSA lane.

Deterministic: file hashes, test inventory and pinned upstream sources only.  Run
after the sources are final; the manifest is committed next to them so a reviewer
can confirm the lane was not edited after its tests ran.

    python3 artifacts/deploy/variants/fastvideo/make_manifest.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import upstream_contract  # noqa: E402

FILES: tuple[str, ...] = (
    "README.md",
    "golden_export.py",
    "fixtures.py",
    "make_manifest.py",
    "upstream_contract.py",
    "v2_contract.py",
    "v2_launcher.py",
    "vsa_tiles.py",
    "vsa_reference.py",
    "tests/test_v2_lane.py",
    "tests/test_vsa_tiles.py",
    "tests/test_vsa_reference.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest() -> dict[str, object]:
    verified = upstream_contract.verify_pinned_sources()
    files = {}
    for name in FILES:
        path = HERE / name
        if not path.is_file():
            raise FileNotFoundError(f"lane file missing: {name}")
        files[name] = {"sha256": _sha256(path), "bytes": path.stat().st_size}
    return {
        "lane": "fasth3-v2-8-step-t2va",
        "status": "offline-validation-only",
        "upstream": {
            "model_id": upstream_contract.V2_MODEL_ID,
            "revision": upstream_contract.V2_REVISION,
            "contract_file": upstream_contract.V2_CONTRACT_FILENAME,
            "checkpoint_attention_backend": upstream_contract.VSA_CHECKPOINT_BACKEND,
            "serving_backend": upstream_contract.VSA_BACKEND,
            "video_shift": upstream_contract.V2_VIDEO_SHIFT,
            "audio_shift": upstream_contract.V2_AUDIO_SHIFT,
            "forward_count": 8,
            "vsa_sparsity": 0.8,
            "vsa_tile_size": 64,
            "pinned_sources_verified": verified,
        },
        "files": files,
        "unverified": list(upstream_contract.VSA_UNVERIFIED) + [
            upstream_contract.SCHEDULE_ALTERNATIVE,
        ],
        "fail_closed": {
            "910a_trained_vsa_available": upstream_contract.VSA_910A_AVAILABLE,
            "blocker": upstream_contract.VSA_910A_BLOCKER,
            "dense_substitution_permitted": False,
        },
        "run_tests": (
            "python3 -B -m unittest discover -s "
            "artifacts/deploy/variants/fastvideo/tests"),
        "non_claims": [
            "no weight tensor was read, downloaded or converted",
            "no host, NPU, CANN or torch execution was performed",
            "no latency, quality or throughput number is claimed",
            "not wired into the production MiniMax-H3 / FastH3 Omni service",
            "the upstream fastvideo_inference.json is not vendored; the V2 "
            "metadata contract is transcribed from the committed upstream parser",
            "the upstream VSA operator (fastvideo_h3.py) is not vendored, so the "
            "trained tile score and gate application are not reproduced",
        ],
    }


def main() -> int:
    manifest = build_manifest()
    destination = HERE / "manifest.json"
    destination.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {destination} ({len(manifest['files'])} lane files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())