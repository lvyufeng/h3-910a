#!/usr/bin/env python3
"""Produce the static verification receipt for the Pika variant artifacts.

Runs only local, dependency-free checks: contract validation, step-plan
construction, adapter preflight, and hashing of the pinned files. It never
imports Torch, never loads weights, and never contacts a network.

Usage: ``python3 verify_variant.py`` (writes ``verification.json``).
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_DIR))

import pika_bridge as bridge  # noqa: E402
import pika_geometry as geometry  # noqa: E402
import pika_model_runtime as model_runtime  # noqa: E402
import pika_native_adapter as native_adapter  # noqa: E402
import pika_native_lora_binding as lora_binding  # noqa: E402
import pika_packing as packing  # noqa: E402
import pika_contract as contract  # noqa: E402
import pika_runtime_adapter as adapter  # noqa: E402
import pika_scheduler as sched  # noqa: E402
import pika_tensor_runtime as runtime  # noqa: E402

TRACKED = (
    "pika_contract.py",
    "pika_scheduler.py",
    "pika_runtime_adapter.py",
    "pika_tensor_runtime.py",
    "pika_bridge.py",
    "pika_geometry.py",
    "pika_packing.py",
    "pika_model_runtime.py",
    "pika_native_adapter.py",
    "pika_native_lora_binding.py",
    "verify_variant.py",
    "manifests/fl2va.manifest.json",
    "manifests/ref2va.manifest.json",
    "manifests/release.json",
    "tests/_fake_backend.py",
    "tests/test_pika_contract.py",
    "tests/test_pika_scheduler.py",
    "tests/test_pika_adapter.py",
    "tests/test_pika_tensor_runtime.py",
    "tests/test_pika_bridge.py",
    "tests/test_pika_packing108.py",
    "tests/test_pika_native_adapter.py",
    "tests/test_pika_native_lora_binding.py",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


def _numpy_available() -> bool:
    try:
        runtime.NumpyBackend()
    except runtime.RuntimeUnavailable:
        return False
    return True


def build_receipt() -> dict:
    consolidated = contract.pinned_contract()
    preflight = adapter.preflight()
    plans = {name: adapter.build_step_plan(name).as_dict() for name in (contract.FL2VA, contract.REF2VA)}
    schedule = sched.H3SigmaSchedule()
    return {
        "scope": "Static verification only; no weights, no device, no inference, no service change.",
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "pinned_partitions": {
            name: {
                "alias": entry["alias"],
                "release_id": entry["release_id"],
                "trunk": entry["trunk"],
                "numerics_policy": entry["numerics_policy"],
                "adapter_path": entry["adapter_path"],
                "adapter_sha256": entry["adapter_sha256"],
                "tasks": entry["tasks"],
            }
            for name, entry in consolidated["partitions"].items()
        },
        "base": consolidated["release"]["base"],
        "adapter_repo_revision": consolidated["release"]["model_revision"],
        "hf_snapshot_revision": contract.SOURCE["hf_tree_revision"],
        "sampling": consolidated["sampling"],
        "lora": consolidated["lora"],
        "sigma_ladders": {
            "video": schedule.video_ladder,
            "audio": schedule.audio_ladder,
            "eval_sigmas_video": schedule.eval_sigmas[0],
            "eval_sigmas_audio": schedule.eval_sigmas[1],
            "num_eval_steps": schedule.num_steps,
            "noise_version": sched.EVAL_NOISE_VERSION,
        },
        "step_plans": plans,
        "preflight": preflight,
        "tensor_runtime": {
            "availability": runtime.availability_report(),
            "released_latent_dtype": runtime.RELEASED_LATENT_DTYPE,
            "noise_dtype": runtime.NOISE_DTYPE,
            "seed_offsets": {
                "initial": runtime.INITIAL_SEED_OFFSET,
                "renoise": runtime.RENOISE_SEED_OFFSET,
                "augmentation": runtime.AUGMENTATION_SEED_OFFSET,
            },
        },
        "native_binding": {
            "native_supported_kwargs": sorted(native_adapter.NATIVE_SUPPORTED_KWARGS),
            "adapter_emitted_kwargs": sorted(native_adapter.NATIVE_EMITTED_KWARGS),
            "contract_table": native_adapter.native_contract_table(),
            "architecture": {
                "hidden_size": lora_binding.ARCH.hidden_size,
                "attention_inner_size": lora_binding.ARCH.attention_inner_size,
                "ffn_hidden_size": lora_binding.ARCH.ffn_hidden_size,
                "qkv_out": lora_binding.ARCH.qkv_out,
                "num_query_groups": lora_binding.ARCH.num_query_groups,
                "head_dim": lora_binding.ARCH.head_dim,
                "native_rank": lora_binding.ARCH.native_rank,
                "native_inference_steps": lora_binding.ARCH.native_inference_steps,
            },
            "pika_fl2va_adapter_fit": lora_binding.fit_pika_fl2va().summary(),
            "binding_path_ahead": lora_binding.binding_path_ahead(),
            "missing_protocol": native_adapter.missing_protocol(),
            "ref2va_requirements": dict(native_adapter.REF2VA_REQUIREMENTS),
            "source_pins": [
                "artifacts/diagnostics/round124/NPU_transformer_before124.py",
                "artifacts/diagnostics/round124/NPU_denoise_loop_before124.py",
                "private v0.30 snapshots: denoise_loop_old.py, time_request_old.py, npu_lora_old.py",
            ],
            "unported_native_sources": [
                "packed_sequence.py (minimax_h3_packed_sequence / _ref2va_blocks) - row order unverified",
                "scheduling_minimax_h3_euler_ancestral.py (minimax_h3_euler_eta0_step) - native update unverified",
                "DMD2SigmaSchedule - native shift formula unverified",
            ],
        },
        "packed_runtime": {
            "entry_points": model_runtime.deployable_callable(),
            "row_layout": "[text | keyframe condition rows | target audio rows | target video rows]",
            "packing_source": "Pika-Labs/Pika-H3-Flex@f961d7ed packing.py + diffusers@3a2f35d4 before_denoise.py",
            "benchmark_geometry": geometry.resolve_request_geometry(num_frames=124, num_text_tokens=2043),
            "torch_available_here": _torch_available(),
            "executable_here": _torch_available(),
        },
        "bridge": {
            "keyframe_noise_aug": bridge.KEYFRAME_NOISE_AUG,
            "roles": list(bridge.ROLES),
            "owns_row_order": False,
            "row_order_seam": "caller-supplied role_indices; upstream packing.py not ported",
            "describe_fl2va": bridge.PikaH3Bridge(
                lambda **kw: (None, None), backend=runtime.NumpyBackend(), partition=contract.FL2VA,
                latent_dtype="float32",
            ).describe() if _numpy_available() else "unavailable",
        },
        "file_sha256": {name: sha256_file(PACKAGE_DIR / name) for name in TRACKED},
        "claims": {
            "weights_downloaded": False,
            "device_touched": False,
            "cpu_weight_offload_used": False,
            "inference_run": False,
            "quality_measured": False,
            "npu_approved": False,
            "variant_published": False,
        },
        "open_gate_count": preflight["open_gate_count"],
        "status": preflight["status"],
    }


if __name__ == "__main__":
    receipt = build_receipt()
    if receipt["status"] != "wiring_only" or receipt["preflight"]["approved"]:
        raise SystemExit("refusing to write a receipt that claims approval")
    destination = PACKAGE_DIR / "verification.json"
    destination.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {destination.name}: K={receipt['sigma_ladders']['num_eval_steps']} "
          f"gates={receipt['open_gate_count']} status={receipt['status']}")