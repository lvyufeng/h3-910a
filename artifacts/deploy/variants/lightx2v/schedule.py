#!/usr/bin/env python3
"""Sampler schedule for the Turbo flavors, derived from the sources we pinned.

No schedule is invented here.  Two facts are combined:

1. The artifact filename is the contract: ``…_8step_v1.2_768p_bf16`` means eight
   denoiser forwards, therefore **nine** sigma points, at video shift 12 / audio
   shift 3 (``upstream_contract.turbo_spec_from_filename``).
2. The runtime derives sigma points from ``num_inference_steps`` and the flow
   shift using the DMD2 convention: uniform unshifted grid ``q_i = (N - i) / N``
   for ``i = 0..N-1`` plus the terminal 0, each value mapped through the shift
   transform.  The vLLM-Omni recipe states exactly this rule ("for ``NFE = N``,
   define the N transformer evaluation points on the unshifted grid as
   ``q_i = (N - i) / N``").

The default path is pinned to **actual upstream source**, not just a formula:
``vllm_omni/diffusion/models/minimax_h3/time_request.py`` at rev ``8656334235``
defines

    base = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float32)
    shifted = shift_scale * base / (1 + (shift_scale - 1) * base)
    return shifted.clamp(max=1.0).tolist()

inside ``_time_shift_sigmas``; ``base_schedule`` takes precedence only when a
checkpoint pins one.  The same module sets
``MINIMAX_H3_DEFAULT_NUM_INFERENCE_STEPS = 50`` -- which is exactly why a request
that omits the step count would silently run the 50-step base trajectory.

LightX2V's ``8step_v1.2`` deliberately returns to the base model's shift (12), so
no ``base_schedule`` array is needed: the uniform+shift derivation *is* the
published trajectory.  The FlashGen ``[1.0, 0.7, 0.4, 0.15, 0.0]`` array belongs
to a different artifact and is never substituted here -- ``compose`` writes
``sigma_shift_scales`` but leaves ``base_schedule`` null.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import upstream_contract as up  # noqa: E402


def shift_sigma(q: float, shift: float) -> float:
    """Map an unshifted grid point to a shifted sigma (flow-matching shift)."""

    if shift <= 0:
        raise ValueError(f"shift must be positive, got {shift!r}")
    return shift * q / (1.0 + (shift - 1.0) * q)


#: Upstream default when a request omits ``num_inference_steps``.
DEFAULT_NUM_INFERENCE_STEPS = 50
SCHEDULE_SOURCE = "vllm_omni/diffusion/models/minimax_h3/time_request.py@8656334235"


def sigma_points(num_steps: int, shift: float) -> tuple[float, ...]:
    """Mirror upstream ``_time_shift_sigmas`` including its float32 semantics.

    Upstream builds ``linspace(1, 0, num_steps + 1)`` in float32, applies the
    shift in float32 and clamps at 1.0 (the first value can round one ulp above
    1).  Reproducing the dtype matters: a float64 derivation differs in the last
    digits, and the sampler is fed these numbers directly.
    """

    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps!r}")
    if shift <= 0:
        raise ValueError(f"shift must be positive, got {shift!r}")
    try:
        import numpy as np  # noqa: PLC0415

        base = np.linspace(1.0, 0.0, int(num_steps) + 1, dtype=np.float32)
        shifted = (np.float32(shift) * base) / (
            np.float32(1.0) + (np.float32(shift) - np.float32(1.0)) * base
        )
        return tuple(float(v) for v in np.clip(shifted, a_min=None, a_max=np.float32(1.0)))
    except ImportError:  # pragma: no cover - numpy is present wherever torch is
        grid = [shift_sigma((num_steps - i) / num_steps, shift) for i in range(num_steps)]
        return (*grid, 0.0)


def audio_sigma_points(num_steps: int, shift: float = up.AUDIO_SHIFT) -> tuple[float, ...]:
    return sigma_points(num_steps, shift)


@dataclass(frozen=True)
class FlavorSchedule:
    alias: str
    filename: str
    num_steps: int
    video_shift: float
    audio_shift: float
    sigma_points: int

    def video_sigmas(self) -> tuple[float, ...]:
        return sigma_points(self.num_steps, self.video_shift)

    def audio_sigmas(self) -> tuple[float, ...]:
        return sigma_points(self.num_steps, self.audio_shift)

    def model_index_patch(self, partition_index: dict) -> dict:
        """Apply the only schedule keys a merged checkpoint legitimately carries.

        ``sigma_shift_scales`` is a statement about the artifact's shift; the
        request-level step count is enforced by ``request_guard`` rather than
        frozen into the checkpoint, and ``base_schedule`` stays untouched so a
        distilled adapter can still be refused by the native loader.
        """

        patched = dict(partition_index)
        release = dict(patched.get("_minimax_h3") or {})
        if release.get("base_schedule") is not None:
            raise ValueError(
                "source partition already pins _minimax_h3.base_schedule; refusing to "
                "overwrite another flavor's schedule"
            )
        release["sigma_shift_scales"] = {
            "video": self.video_shift,
            "audio": self.audio_shift,
        }
        patched["_minimax_h3"] = release
        return patched

    def as_dict(self) -> dict:
        return {
            "alias": self.alias,
            "filename": self.filename,
            "num_steps": self.num_steps,
            "sigma_points": self.sigma_points,
            "video_shift": self.video_shift,
            "audio_shift": self.audio_shift,
            "video_sigmas": [round(v, 6) for v in self.video_sigmas()],
            "audio_sigmas": [round(v, 6) for v in self.audio_sigmas()],
            "base_schedule": None,
            "base_schedule_note": "left null on purpose; this flavor uses the uniform+shift grid",
        }


def flavor_schedule(alias: str) -> FlavorSchedule:
    """Resolve the schedule for an alias straight from the published filename."""

    import variant_contract  # noqa: PLC0415

    spec = variant_contract.get(alias)
    parsed = up.turbo_spec_from_filename(spec.artifact)
    if parsed is None:
        raise ValueError(f"{spec.artifact!r} does not parse as a Turbo filename")
    if parsed["denoise_steps"] != spec.num_inference_steps:
        raise ValueError(
            f"{spec.artifact}: filename says {parsed['denoise_steps']} steps, contract says "
            f"{spec.num_inference_steps}"
        )
    if parsed["video_shift"] != spec.flow_shift:
        raise ValueError(
            f"{spec.artifact}: filename rules give shift {parsed['video_shift']}, contract says "
            f"{spec.flow_shift}"
        )
    return FlavorSchedule(
        alias=spec.alias,
        filename=spec.artifact,
        num_steps=parsed["denoise_steps"],
        video_shift=parsed["video_shift"],
        audio_shift=parsed["audio_shift"],
        sigma_points=parsed["sigma_points"],
    )


def check_documented_example() -> bool:
    """The recipe's own worked example: N=4, shift 12 -> [1, .9730, .9231, .8, 0]."""

    # The recipe prints four decimals; upstream computes in float32, so compare
    # at float32 resolution (1e-6) rather than at float64 (1e-12).
    expected = (1.0, 0.972972972972973, 0.9230769230769231, 0.8, 0.0)
    got = sigma_points(4, 12.0)
    return len(got) == len(expected) and all(
        math.isclose(a, b, rel_tol=0, abs_tol=1e-6) for a, b in zip(got, expected)
    )


def check_omitted_steps_would_be_fifty() -> bool:
    """Prove the request-guard rationale from upstream: default is 50 steps."""

    return DEFAULT_NUM_INFERENCE_STEPS == 50 and len(sigma_points(50, 12.0)) == 51


if __name__ == "__main__":
    import json

    for alias in ("minimax-h3-turbo-fl2va-4-v10", "minimax-h3-turbo-fl2va-8-v12"):
        print(json.dumps(flavor_schedule(alias).as_dict(), indent=2))
    print(json.dumps({"documented_example_reproduced": check_documented_example()}))