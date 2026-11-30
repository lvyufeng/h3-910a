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
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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