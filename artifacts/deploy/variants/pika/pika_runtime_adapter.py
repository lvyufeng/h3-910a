#!/usr/bin/env python3
"""Private 910A runtime adapter for the Pika H3 Flex original six-step pair.

Scope and honesty
-----------------
This module is a *wiring and gating* layer, not an integration. It builds the
exact six-step plan the released ``renoise`` sampler implies, maps it onto the
910A variant conventions, and refuses configurations that would silently change
the released arithmetic.

It never imports vLLM-Omni, never touches production, never attaches a hook, and
never allocates a device tensor. Everything it returns is plain data. A caller
that wants to run it must do the integration and clear the gates listed by
``preflight()``.

The gates exist because the released package and our stack disagree in ways that
are not cosmetic; see ``GATES`` below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import pika_contract as contract
import pika_scheduler as scheduler


class RuntimeGateError(RuntimeError):
    """A configuration was requested that the released variant does not allow."""


# Known-good 910A variant invariants (from the repository's AGENTS.md contract).
# These are what the stack must keep; the adapter checks callers against them.
STACK_INVARIANTS = {
    "tensor_parallel": "on",  # TP2 + USP4 baseline; never silently single-device
    "matrix_dtype": "fp16",
    "fp32_exceptions": (
        "front/time/final/VAE parameters",
        "residual/norm/wide-GEMM outputs",
    ),
    "forbidden": (
        "runtime_cpu_weight_offload",
        "bf16_roundtrip",
        "hf32_tf32",
        "clipping",
        "student_lora_substitution",
        "teacher_hidden_reuse",
        "skip_step",
        "approximate_activation_cache",
        "sparse_attention",
        "pipefusion_previous_step_kv",
        "distilled_checkpoint_substitution",
    ),
}

# Structural mismatches between the released package and this stack. Each one is
# a real, measured-or-unmeasured difference; none may be closed by assumption.
GATES: tuple[dict[str, str], ...] = (
    {
        "id": "G1-precision-policy",
        "summary": "Released conditioning precision is BF16 (FL2VA) / FP32 (Ref2VA); our DiT matrices are FP16 with FP32 residual/norm.",
        "status": "open",
        "why_blocking": (
            "The adapter trains and runs against a BF16 master trunk with BF16 resident LoRA compute. "
            "Merging a rank-128 FP32 LoRA into an FP16 base and running FP16 matrices is a different "
            "numeric path. Per the repository contract an attributable numeric change needs a measured "
            "comparison and an explicit user decision, not an automatic tolerance."
        ),
        "recovery": "Merge into FP16 base under an explicit dtype map, then measure per-stage against an independently computed reference before any quality claim.",
    },
    {
        "id": "G2-base-revision",
        "summary": "Pinned base revision 42ed227e… differs from the revisions used by earlier rounds of this repository.",
        "status": "open",
        "why_blocking": (
            "The adapters declare base 42ed227ee7df40d41602854ae760620d6eb651fe. A locally cached H3 base at a "
            "different revision is a different model; LoRA weights are derivatives of the pinned one."
        ),
        "recovery": "Verify which base revision is present on the host; stage the pinned revision if absent. Do not substitute.",
    },
    {
        "id": "G3-sharding",
        "summary": "Released package is single-GPU per request; it implements no tensor/sequence parallelism.",
        "status": "open",
        "why_blocking": (
            "Our baseline is TP2+USP4 across two HCCS islands. The adapter's packing/layout code assumes one "
            "document per forward and batch_size=1. A TP/USP plan for the packed audio+video document does not "
            "exist and must be designed and proven with real shards, not assumed."
        ),
        "recovery": "Design and prove TP/USP row/column ownership for the packed document on the 910A two-island topology.",
    },
    {
        "id": "G4-environment",
        "summary": "Released package pins torch 2.13.0+cu129, transformers 5.15.0, peft 0.20.0, and a specific diffusers commit.",
        "status": "open",
        "why_blocking": (
            "Our host runs torch 2.10 with torch_npu and a different transformers. The package also applies "
            "private patches to diffusers (tools/apply_diffusers_patches.py), which our vLLM-Omni stack does "
            "not use. Version substitution must be validated, not assumed compatible."
        ),
        "recovery": "Re-express the adapter arithmetic on our stack; do not install the upstream CUDA package on shared hosts.",
    },
    {
        "id": "G5-adapter-hash-not-yet-verified-locally",
        "summary": "Adapter SHA-256 values are the publisher's declared hashes; no local file has been hashed.",
        "status": "open",
        "why_blocking": (
            "The pinned hashes come from the publisher's manifest/release.json. This development host has no "
            "weights and downloaded none. Hash equality can only be claimed after the real files are present."
        ),
        "recovery": "On the designated GPU/staging host, hash adapter.safetensors and compare to the pinned value before loading.",
    },
)

# Two knobs the released package sets that have no NPU equivalent. They must be
# translated into intent, not copied.
CUDA_ONLY_KNOBS = {
    "torch.backends.cuda.matmul.allow_tf32": False,
    "torch.backends.cudnn.allow_tf32": True,
}


@dataclass
class StepPlanEntry:
    """One of the six generator evaluations, as plain data."""

    index: int
    video_sigma: float
    audio_sigma: float
    video_timestep: float  # clean time t = 1 - sigma, what the transformer consumes
    audio_timestep: float
    renoise_to_video_sigma: float | None
    renoise_to_audio_sigma: float | None
    terminal: bool


@dataclass
class StepPlan:
    """The full six-step plan for one partition."""

    partition: str
    alias: str
    num_eval_steps: int
    entries: list[StepPlanEntry]
    fresh_noise_draws_expected: int
    initial_noise_streams: tuple[str, ...] = ("video", "audio")
    renoise_noise_version: str = scheduler.EVAL_NOISE_VERSION
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "partition": self.partition,
            "alias": self.alias,
            "num_eval_steps": self.num_eval_steps,
            "fresh_noise_draws_expected": self.fresh_noise_draws_expected,
            "initial_noise_streams": list(self.initial_noise_streams),
            "renoise_noise_version": self.renoise_noise_version,
            "entries": [
                {
                    "index": entry.index,
                    "video_sigma": entry.video_sigma,
                    "audio_sigma": entry.audio_sigma,
                    "video_timestep": entry.video_timestep,
                    "audio_timestep": entry.audio_timestep,
                    "renoise_to_video_sigma": entry.renoise_to_video_sigma,
                    "renoise_to_audio_sigma": entry.renoise_to_audio_sigma,
                    "terminal": entry.terminal,
                }
                for entry in self.entries
            ],
            "notes": list(self.notes),
        }


def build_step_plan(partition: str) -> StepPlan:
    """Build the exact six-evaluation plan for one pinned partition."""
    pinned = contract.PINNED.get(partition)
    if pinned is None:
        raise RuntimeGateError(f"unknown partition {partition!r}")
    manifest = contract.load_manifest(partition)
    validated = contract.validate_manifest(manifest, partition)
    schedule = scheduler.H3SigmaSchedule(
        denoising_step_list=manifest["sampling"]["knots"],
        video_score_sigma_shift=manifest["sampling"]["video_shift"],
        audio_score_sigma_shift=manifest["sampling"]["audio_shift"],
    )
    if schedule.num_steps != contract.NUM_EVALS:
        raise RuntimeGateError(f"{partition}: expected {contract.NUM_EVALS} evaluations, schedule has {schedule.num_steps}")
    video_sigmas, audio_sigmas = schedule.eval_sigmas
    K = schedule.num_steps
    entries: list[StepPlanEntry] = []
    for i in range(K):
        terminal = i == K - 1
        entries.append(
            StepPlanEntry(
                index=i,
                video_sigma=video_sigmas[i],
                audio_sigma=audio_sigmas[i],
                video_timestep=scheduler.timestep_from_sigma(video_sigmas[i]),
                audio_timestep=scheduler.timestep_from_sigma(audio_sigmas[i]),
                # The terminal evaluation is NOT re-noised: its output is the sample.
                renoise_to_video_sigma=None if terminal else schedule.video_ladder[i + 1],
                renoise_to_audio_sigma=None if terminal else schedule.audio_ladder[i + 1],
                terminal=terminal,
            )
        )
    return StepPlan(
        partition=partition,
        alias=validated["alias"],
        num_eval_steps=K,
        entries=entries,
        fresh_noise_draws_expected=2 * (K - 1),
        notes=[
            f"conditioning numerics policy: {validated['numerics_policy']}",
            f"trunk: {validated['trunk']}",
            "terminal entry returns the clean x0 prediction; the 0 knot is never evaluated",
            "sigma != timestep: the transformer consumes t = 1 - sigma",
        ],
    )


def assert_no_runtime_offload(*, cpu_offload: bool) -> None:
    """Reject the upstream ``--cpu-offload`` path for this variant."""
    if cpu_offload:
        raise RuntimeGateError(
            "runtime CPU weight offload is not authorized for this variant: it changes residency/timing and is "
            "excluded by the repository contract. Resident device weights are required."
        )


def assert_no_cuda_precision_knobs(settings: Mapping[str, Any]) -> None:
    """Refuse copying upstream's CUDA TF32 flags as if they were portable."""
    for key in CUDA_ONLY_KNOBS:
        if key in settings:
            raise RuntimeGateError(
                f"{key} is a CUDA-only knob with no NPU equivalent; express the intent (no reduced-precision "
                "matmul) through the stack's existing HF32/TF32 prohibition instead of copying the flag."
            )


def assert_six_step_original(*, partition: str, steps: int, adapter_sha256: str) -> None:
    """Refuse fused-Turbo substitution or a re-stepped derivative."""
    contract.assert_not_fused_turbo(steps=steps, adapter_sha256=adapter_sha256)
    expected = contract.PINNED[partition]["adapter_sha256"]
    if adapter_sha256 != expected:
        raise RuntimeGateError(
            f"adapter sha256 for partition {partition} must be {expected}; got {adapter_sha256}. "
            "A different adapter is a different variant."
        )


def preflight(
    partition: str | None = None,
    *,
    cpu_offload: bool = False,
    requested_settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Static preflight: validate the contract and report the open gates.

    Returns ``status == "wiring_only"`` because every gate is open. This function
    is not allowed to return an approved/launchable status.
    """
    assert_no_runtime_offload(cpu_offload=cpu_offload)
    if requested_settings:
        assert_no_cuda_precision_knobs(requested_settings)
    partitions = [partition] if partition else [contract.FL2VA, contract.REF2VA]
    plans = {name: build_step_plan(name) for name in partitions}
    consolidated = contract.pinned_contract()
    return {
        "variant_family": consolidated["variant_family"],
        "status": "wiring_only",
        # Still un-approved: FL2VA arithmetic+runtime wiring exists, but the
        # precision and sharding gates are untouched by that.
        "runtime_wired_for": "fl2va",
        "approved": False,
        "executed": False,
        "partitions": {name: plans[name].as_dict() for name in partitions},
        "open_gates": [dict(gate) for gate in GATES],
        "open_gate_count": len(GATES),
        "staging_evidence": contract.DECLARED_STAGING_EVIDENCE,
        "gate_status": {
            "G1-precision-policy": "open",
            # FL2VA base identity is resolved by declared object identity; the
            # Ref2VA half of this gate stays open and is not claimed.
            "G2-base-revision": "resolved_for_fl2va_open_for_ref2va",
            "G3-sharding": "open",
            "G4-environment": "open",
            "G5-adapter-hash-not-yet-verified-locally": "open",
        },
        "stack_invariants": {
            "tensor_parallel": STACK_INVARIANTS["tensor_parallel"],
            "matrix_dtype": STACK_INVARIANTS["matrix_dtype"],
            "fp32_exceptions": list(STACK_INVARIANTS["fp32_exceptions"]),
            "forbidden": list(STACK_INVARIANTS["forbidden"]),
        },
        "cuda_only_knobs_not_portable": dict(CUDA_ONLY_KNOBS),
        "notes": [
            "Six generator evaluations; the terminal 0 knot is a re-noise target only.",
            "Generic six-step Euler is not equivalent and must not be substituted.",
            "No weights were downloaded and no device was touched by this preflight.",
        ],
    }


if __name__ == "__main__":
    import json

    print(json.dumps(preflight(), indent=2))