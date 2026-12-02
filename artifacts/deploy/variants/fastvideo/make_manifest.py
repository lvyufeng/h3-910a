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
    "v2_stage_contract.py",
    "v2_local_vae_handoff.py",
    "v2_native_backend_proof.py",
    "v2_native_vsa_adapter.py",
    "vsa_h3_replay.py",
    "vsa_910a_torch_candidate.py",
    "vsa_910a_stream_candidate.py",
    "smoke_vsa_910a_candidate.py",
    "smoke_vsa_d128_910a.py",
    "vsa_tiles.py",
    "vsa_reference.py",
    "tests/test_v2_lane.py",
    "tests/test_vsa_tiles.py",
    "tests/test_vsa_reference.py",
    "tests/test_vsa_h3_replay.py",
    "tests/test_vsa_910a_torch_candidate.py",
    "tests/test_vsa_910a_stream_candidate.py",
    "tests/test_v2_stage_contract.py",
    "tests/test_v2_local_vae_handoff.py",
    "tests/test_v2_native_backend_proof.py",
    "tests/test_v2_native_vsa_adapter.py",
    "release_metadata/component-identities-323.json",
    "release_metadata/fastvideo_inference.json",
    "release_metadata/modular_model_index.json",
)

#: Vendored upstream trees: the PROVENANCE file plus every file it lists.
UPSTREAM_DIRECTORIES: tuple[str, ...] = (
    "upstream_vllm_omni",
    "upstream_fastvideo_kernel",
)


def _upstream_files() -> list[str]:
    import json

    names: list[str] = []
    for directory in UPSTREAM_DIRECTORIES:
        provenance = json.loads(
            (HERE / directory / "PROVENANCE.json").read_text(encoding="utf-8"))
        names += [f"{directory}/PROVENANCE.json", f"{directory}/LICENSE"]
        names.extend(f"{directory}/{record['path']}" for record in provenance["files"])
    return names + ['upstream_fastvideo_kernel/.gitattributes']


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest() -> dict[str, object]:
    verified = upstream_contract.verify_pinned_sources()
    vendored = upstream_contract.verify_vendored_upstreams()
    files = {}
    for name in list(FILES) + _upstream_files():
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
            "release_metadata_verified": upstream_contract.verify_release_metadata(),
            "vllm_omni_commit": upstream_contract.VLLM_OMNI_COMMIT,
            "vllm_omni_repo": upstream_contract.VLLM_OMNI_REPO,
            "fastvideo_kernel_version": upstream_contract.FASTVIDEO_KERNEL_VERSION,
            "fastvideo_kernel_sdist_sha256":
                upstream_contract.FASTVIDEO_KERNEL_SDIST_SHA256,
            "vendored_directories_verified": sorted(vendored),
            "v2_native_vae_revision": upstream_contract.V2_NATIVE_VAE_REVISION,
        },
        "verified_operator_math": list(upstream_contract.VSA_OPERATOR_MATH),
        "files": files,
        "unverified": list(upstream_contract.VSA_UNVERIFIED),
        "replay": {
            "module": "vsa_h3_replay.py",
            "source_proven": upstream_contract.VSA_OPERATOR_SOURCE_PROVEN,
            "schedule_proven": upstream_contract.SCHEDULE_INTERPRETATION_VERIFIED,
            "keep_rule_proven": upstream_contract.VSA_KEEP_RULE_PROVEN,
            "topk_tie_break_unspecified": True,
            "precision": "double-precision replay, not the BF16/FP32-accum kernel",
        },
        "fail_closed": {
            "910a_trained_vsa_available": upstream_contract.VSA_910A_AVAILABLE,
            "blocker": upstream_contract.VSA_910A_BLOCKER,
            "dense_substitution_permitted": False,
        },
        "run_tests": (
            "python3 -B -m unittest discover -s "
            "artifacts/deploy/variants/fastvideo/tests"),
        "diagnostic_candidate": {
            "module": "vsa_910a_torch_candidate.py",
            "is_registered_model_backend": False,
            "uses_selected_valid_keys_and_all_block_gate": True,
            "models_padded_and_semantic_pairs_separately": True,
        },
        "cpu_source_proofs": {
            "packed_dispatch": "v2_native_backend_proof.py",
            "full_length_cpu_fixture": {
                "test": "tests/test_v2_native_backend_proof.py::test_full_832_geometry_one_cpu_block_with_sampled_fp64",
                "opt_in": "H3_V2_CPU_FULL_832=1",
                "scope": "one synthetic CPU attention block with paired padding, not a model or device test",
            },
            "local_vae_resolver": "v2_local_vae_handoff.py",
            "installed_in_runtime": False,
            "upstream_startup_gate_changed": False,
        },
        "non_claims": [
            "no FastH3 V2 full weight tensor was loaded or converted",
            "the deterministic manifest does not attest to execution; see the separately scoped test receipts",
            "no latency, quality or throughput number is claimed",
            "not wired into the production MiniMax-H3 / FastH3 Omni service",
            "the public release's num_inference_steps=9 is not its transformer_forwards=8",
            "the replay is double precision; BF16 kernel numerics and provider "
            "differences are not reproduced",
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