#!/usr/bin/env python3
"""Pinned Pika H3 Flex adapter contract for the 910A variant.

Stdlib only, by design: the macOS development host has no Torch/NPU, so this
module must be importable and testable without either. It performs no model
work; it only pins and validates the released adapter contracts.

Two partitions are pinned separately because they are NOT interchangeable:

* ``fl2va`` serves tasks t2va / i2va / l2va / fl2va, trunk ``transformer``,
  ``bf16_conditioning_v1``.
* ``ref2va`` serves ref2va only, trunk ``transformer_ref``,
  ``fp32_conditioning_v1``.

The ``numerics_policy`` therefore differs per partition. Anything that treats
the pair as one numeric mode is wrong.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

MANIFEST_DIR = Path(__file__).resolve().parent / "manifests"

# Immutable upstream pins used to snapshot the manifests in ``manifests/``.
# ``hf_tree_revision`` is the HF repository commit the files were read from;
# ``release_model_revision`` is the commit the publisher's own release.json
# tells CLI users to pass. They differ; see README "Pins that disagree".
SOURCE = {
    "hf_repo": "Pika-Labs/Pika-H3-Flex",
    "hf_tree_revision": "ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56",
    "release_model_revision": "0ddf55ad7067ca1e76812253bd7b4600df87f759",
    "github_repo": "Pika-Labs/Pika-H3-Flex",
    "github_tree_revision": "f961d7ed09a5932b7533559211b7d233e8f1c8e8",
    "manifest_urls": {
        "fl2va": "https://huggingface.co/Pika-Labs/Pika-H3-Flex/raw/"
        "ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56/fl2va/manifest.json",
        "ref2va": "https://huggingface.co/Pika-Labs/Pika-H3-Flex/raw/"
        "ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56/ref2va/manifest.json",
        "release": "https://raw.githubusercontent.com/Pika-Labs/Pika-H3-Flex/"
        "f961d7ed09a5932b7533559211b7d233e8f1c8e8/release.json",
    },
    "scheduler_source": "https://raw.githubusercontent.com/Pika-Labs/Pika-H3-Flex/"
    "f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/schedules.py",
    "sampling_source": "https://raw.githubusercontent.com/Pika-Labs/Pika-H3-Flex/"
    "f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/sampling.py",
    "wrapper_source": "https://raw.githubusercontent.com/Pika-Labs/Pika-H3-Flex/"
    "f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/wrapper.py",
    "numerics_source": "https://raw.githubusercontent.com/Pika-Labs/Pika-H3-Flex/"
    "f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/numerics.py",
    "evaluation_source": "https://raw.githubusercontent.com/Pika-Labs/Pika-H3-Flex/"
    "f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/evaluation.py",
    "pipeline_source": "https://raw.githubusercontent.com/Pika-Labs/Pika-H3-Flex/"
    "f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/pipeline.py",
}

# Base trunk identity. The publisher's adapters are derivatives of this exact
# revision; a different base revision is a different model, not a near-miss.
BASE = {"repo_id": "MiniMaxAI/MiniMax-H3", "revision": "42ed227ee7df40d41602854ae760620d6eb651fe"}

# Sampling contract shared by both partitions (upstream ``KNOTS``).
KNOTS = (1000, 750, 500, 250, 100, 40, 0)
VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
METHOD = "renoise"
NUM_EVALS = len(KNOTS) - 1  # 6

TARGET_MODULES = ("to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2")
LORA_RANK = 128
LORA_ALPHA = 128
FORMAT_VERSION = 1

FL2VA = "fl2va"
REF2VA = "ref2va"

# Task -> partition. Upstream: task = "ref2va" if task == "ref2va" else "fl2va".
TASKS_BY_PARTITION: dict[str, tuple[str, ...]] = {
    FL2VA: ("t2va", "i2va", "l2va", "fl2va"),
    REF2VA: ("ref2va",),
}

# Prospective stable variant IDs (not yet published/approved).
ALIASES = {FL2VA: "pika-h3-flex-fl2va-6", REF2VA: "pika-h3-flex-ref2va-6"}

PINNED: dict[str, dict[str, Any]] = {
    FL2VA: {
        "manifest_file": "fl2va.manifest.json",
        "task": "fl2va",
        "release_id": "pika-flex-fl2va-v1",
        "trunk": "transformer",
        "numerics_policy": "bf16_conditioning_v1",
        # sha256 is the ADAPTER WEIGHTS hash declared by the manifest, not a
        # self-hash of manifest.json. release.json lists the same value against
        # ``fl2va/adapter.safetensors``, which is what disambiguates it.
        "adapter_path": "fl2va/adapter.safetensors",
        "adapter_sha256": "8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327",
        "tasks": TASKS_BY_PARTITION[FL2VA],
        "alias": ALIASES[FL2VA],
    },
    REF2VA: {
        "manifest_file": "ref2va.manifest.json",
        "task": "ref2va",
        "release_id": "pika-flex-ref2va-v1",
        "trunk": "transformer_ref",
        "numerics_policy": "fp32_conditioning_v1",
        "adapter_path": "ref2va/adapter.safetensors",
        "adapter_sha256": "eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5",
        "tasks": TASKS_BY_PARTITION[REF2VA],
        "alias": ALIASES[REF2VA],
    },
}

NUMERICS_POLICIES = ("fp32_conditioning_v1", "bf16_conditioning_v1")

# Staging evidence reported by the root agent on 2026-11-30. Recorded, not
# re-verified inside this directory: nothing here has filesystem access to the
# host that holds the checkpoints. Kept structured so a reader can tell a
# declared fact from a locally measured one.
DECLARED_STAGING_EVIDENCE = {
    "reported_by": "root agent (lead), 2026-11-30",
    "independently_verified_in_this_directory": False,
    "fl2va_base_object_identity": {
        "local_revision": "0919fb684102ef115126612f3fbb84d1027e7317",
        "required_revision": BASE["revision"],
        "objects_matched": 81,
        "objects_total": 81,
        "byte_lengths_match": True,
        "claim_scope": "fl2va only",
        "conclusion": "the FL2VA base tree is object-identical between the revision already staged and the revision the adapters require",
    },
    "ref2va_base_object_identity": {
        "verified": False,
        "note": "the root agent explicitly did not claim Ref2VA base identity; treat as open",
    },
    "adapter_object_ids": {
        "hf_tree_revision": SOURCE["hf_tree_revision"],
        "release_model_revision": SOURCE["release_model_revision"],
        "note": "both adapter LFS and manifest object ids matched these two revisions; this directory pins the hf_tree_revision snapshots and records the CLI revision as a gate",
    },
}


class ContractError(ValueError):
    """A pinned adapter/sampling/base identity does not match the release."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def partition_for_task(task: str) -> str:
    for partition, tasks in TASKS_BY_PARTITION.items():
        if task in tasks:
            return partition
    raise ContractError(f"unknown Pika Flex task {task!r}; expected one of {sorted(sum(TASKS_BY_PARTITION.values(), ()))}")


def load_manifest(partition: str, manifest_dir: str | Path = MANIFEST_DIR) -> dict[str, Any]:
    pinned = PINNED.get(partition)
    if pinned is None:
        raise ContractError(f"unknown partition {partition!r}")
    return json.loads((Path(manifest_dir) / pinned["manifest_file"]).read_text(encoding="utf-8"))


def load_release(release_file: str | Path | None = None) -> dict[str, Any]:
    path = Path(release_file) if release_file else MANIFEST_DIR / "release.json"
    return json.loads(path.read_text(encoding="utf-8"))


def validate_sampling(sampling: Mapping[str, Any]) -> None:
    """Mirror upstream ``resolve_assets`` sampling check, with clearer errors."""
    if tuple(sampling.get("knots", ())) != KNOTS:
        raise ContractError(f"sampling.knots must be {list(KNOTS)}, got {sampling.get('knots')!r}")
    if float(sampling.get("video_shift", -1)) != VIDEO_SHIFT:
        raise ContractError(f"sampling.video_shift must be {VIDEO_SHIFT}, got {sampling.get('video_shift')!r}")
    if float(sampling.get("audio_shift", -1)) != AUDIO_SHIFT:
        raise ContractError(f"sampling.audio_shift must be {AUDIO_SHIFT}, got {sampling.get('audio_shift')!r}")
    if sampling.get("method") != METHOD:
        raise ContractError(
            f"sampling.method must be {METHOD!r}, got {sampling.get('method')!r}. A different method "
            "(plain Euler, Heun, ...) is a different model."
        )


def validate_manifest(manifest: Mapping[str, Any], partition: str) -> dict[str, Any]:
    """Validate one partition manifest against its pinned contract."""
    pinned = PINNED.get(partition)
    if pinned is None:
        raise ContractError(f"unknown partition {partition!r}")
    if int(manifest.get("format_version", -1)) != FORMAT_VERSION:
        raise ContractError(f"format_version must be {FORMAT_VERSION}, got {manifest.get('format_version')!r}")
    if manifest.get("model") != "pika-flex":
        raise ContractError(f"model must be 'pika-flex', got {manifest.get('model')!r}")
    if manifest.get("task") != pinned["task"]:
        raise ContractError(f"task must be {pinned['task']!r}, got {manifest.get('task')!r}")
    if manifest.get("release_id") != pinned["release_id"]:
        raise ContractError(f"release_id must be {pinned['release_id']!r}, got {manifest.get('release_id')!r}")
    if int(manifest.get("rank", -1)) != LORA_RANK or int(manifest.get("alpha", -1)) != LORA_ALPHA:
        raise ContractError(
            f"unsupported adapter format/rank/alpha: rank={manifest.get('rank')!r} alpha={manifest.get('alpha')!r}"
        )
    if manifest.get("trunk") != pinned["trunk"]:
        raise ContractError(f"adapter trunk must be {pinned['trunk']!r}, got {manifest.get('trunk')!r}")
    policy = manifest.get("numerics_policy")
    if policy not in NUMERICS_POLICIES:
        raise ContractError(f"unknown numerics_policy {policy!r}; expected one of {NUMERICS_POLICIES}")
    if policy != pinned["numerics_policy"]:
        raise ContractError(
            f"numerics_policy for {partition} must be {pinned['numerics_policy']!r}, got {policy!r}. "
            "The two partitions use different conditioning precision."
        )
    validate_sampling(manifest.get("sampling") or {})
    if tuple(manifest.get("target_modules") or ()) != TARGET_MODULES:
        raise ContractError(f"target_modules must be {list(TARGET_MODULES)}, got {manifest.get('target_modules')!r}")
    sha = manifest.get("sha256")
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ContractError(f"sha256 must be 64 lowercase hex characters, got {sha!r}")
    if sha != pinned["adapter_sha256"]:
        raise ContractError(f"adapter sha256 for {partition} is {sha!r}, pinned {pinned['adapter_sha256']!r}")
    if dict(manifest.get("base") or {}) != BASE:
        raise ContractError(f"adapter base identity must be {BASE}, got {manifest.get('base')!r}")
    return {
        "partition": partition,
        "alias": pinned["alias"],
        "release_id": pinned["release_id"],
        "trunk": pinned["trunk"],
        "numerics_policy": policy,
        "adapter_sha256": sha,
        "adapter_path": pinned["adapter_path"],
        "tasks": list(pinned["tasks"]),
        "num_eval_steps": NUM_EVALS,
        "base": dict(BASE),
    }


def validate_release(release: Mapping[str, Any]) -> dict[str, Any]:
    """Cross-check release.json against the pinned manifests.

    This is the check that catches a republished pair whose manifests were not
    updated together, and it is the only place the adapter *path* is pinned.
    """
    if int(release.get("format_version", -1)) != FORMAT_VERSION:
        raise ContractError(f"release format_version must be {FORMAT_VERSION}")
    if release.get("model") != "pika-h3-flex":
        raise ContractError(f"release model must be 'pika-h3-flex', got {release.get('model')!r}")
    if release.get("model_repo") != SOURCE["hf_repo"]:
        raise ContractError(f"release model_repo must be {SOURCE['hf_repo']!r}, got {release.get('model_repo')!r}")
    revision = release.get("model_revision")
    if revision != SOURCE["release_model_revision"]:
        raise ContractError(f"release model_revision is {revision!r}, pinned {SOURCE['release_model_revision']!r}")
    if dict(release.get("base") or {}) != BASE:
        raise ContractError(f"release base must be {BASE}, got {release.get('base')!r}")
    adapters = release.get("adapters") or {}
    if set(adapters) != {FL2VA, REF2VA}:
        raise ContractError(f"release must pin exactly the {FL2VA} and {REF2VA} adapters, got {sorted(adapters)}")
    resolved = {}
    for partition in (FL2VA, REF2VA):
        pinned = PINNED[partition]
        entry = adapters[partition]
        for key, expected in (
            ("release_id", pinned["release_id"]),
            ("path", pinned["adapter_path"]),
            ("sha256", pinned["adapter_sha256"]),
            ("numerics_policy", pinned["numerics_policy"]),
        ):
            if entry.get(key) != expected:
                raise ContractError(f"release adapter {partition}.{key} is {entry.get(key)!r}, pinned {expected!r}")
        manifest = load_manifest(partition)
        if manifest["sha256"] != entry["sha256"]:
            raise ContractError(f"{partition}: manifest sha256 disagrees with release.json")
        if manifest["numerics_policy"] != entry["numerics_policy"]:
            raise ContractError(f"{partition}: manifest numerics_policy disagrees with release.json")
        resolved[partition] = {
            "alias": pinned["alias"],
            "adapter_path": entry["path"],
            "adapter_sha256": entry["sha256"],
            "numerics_policy": entry["numerics_policy"],
        }
    return {
        "model_repo": release["model_repo"],
        "model_revision": revision,
        "base": dict(BASE),
        "adapters": resolved,
    }


def pinned_contract() -> dict[str, Any]:
    """Validate everything on disk and return the consolidated contract."""
    release = validate_release(load_release())
    partitions = {partition: validate_manifest(load_manifest(partition), partition) for partition in (FL2VA, REF2VA)}
    return {
        "variant_family": "pika-h3-flex",
        "partitions": partitions,
        "release": release,
        "sampling": {
            "knots": list(KNOTS),
            "video_shift": VIDEO_SHIFT,
            "audio_shift": AUDIO_SHIFT,
            "method": METHOD,
            "num_eval_steps": NUM_EVALS,
        },
        "lora": {"rank": LORA_RANK, "alpha": LORA_ALPHA, "target_modules": list(TARGET_MODULES)},
        "source": SOURCE,
    }


def assert_not_fused_turbo(*, steps: int, adapter_sha256: str) -> None:
    """Guard against silently substituting the fused Turbo derivative.

    Pika also publishes a separate *Turbo LoRA* repository. It is a different
    artifact with different sampling; this variant is the original six-step
    adapter pair only.
    """
    if int(steps) != NUM_EVALS:
        raise ContractError(
            f"Pika H3 Flex original uses {NUM_EVALS} generator evaluations; got {steps}. "
            "Turbo/fused derivatives use a different step count and are a different artifact."
        )
    known = {PINNED[FL2VA]["adapter_sha256"], PINNED[REF2VA]["adapter_sha256"]}
    if adapter_sha256 not in known:
        raise ContractError(
            "adapter sha256 is not one of the pinned Pika H3 Flex original adapters. "
            "The Turbo LoRA repository is a distinct derivative and must not be substituted."
        )


if __name__ == "__main__":
    print(json.dumps(pinned_contract(), indent=2))