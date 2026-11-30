#!/usr/bin/env python3
"""Reference-faithful Pika H3 Flex six-step ``renoise`` scheduler.

This is a reimplementation of the arithmetic the released package actually runs,
transcribed from the pinned upstream sources (see ``SOURCE`` in
``pika_contract.py``). It is deliberately *not* a generic sampler:

* ``renoise`` means the prediction from every generator evaluation is RE-NOISED
  with **fresh** Gaussian noise at the next knot. Standard Euler/DDIM rolls the
  same noise trajectory forward. The publisher states plainly that "Generic
  six-step Euler sampling is not equivalent".
* There are K = 6 generator evaluations for K + 1 = 7 knots. The terminal 0 knot
  is a re-noising target only and is **never fed to the model**.
* The final output is the generator's clean x0 prediction at ``sigmas[K-1]``
  (video 0.333333…, audio 0.111111…), not a re-noise to 0.
* The transformer consumes clean time ``t = 1 - sigma`` and predicts
  ``v = x0 - eps``; the wrapper converts with ``x0 = x_t + sigma * v``.

Stdlib only and backend-injected so it can be validated on a machine with no
Torch. Nothing here allocates model state, touches a device, or runs inference.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

SAMPLERS = ("renoise",)
EVAL_NOISE_VERSION = "pika-flex-noise-v1"

# Upstream ``KNOTS`` in the LTX base-grid x1000 convention.
DEFAULT_KNOTS = (1000, 750, 500, 250, 100, 40, 0)
DEFAULT_VIDEO_SHIFT = 12.0
DEFAULT_AUDIO_SHIFT = 3.0


class ScheduleError(ValueError):
    """The ladder violates the released schedule contract."""


def f32(value: float) -> float:
    """Round a Python float to IEEE-754 binary32, mirroring ``.to(torch.float32)``."""
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def shift_sigma(sigma: float, shift: float) -> float:
    """``sigma' = s*sigma / (1 + (s - 1)*sigma)`` (upstream ``shift_sigma``)."""
    sigma = float(sigma)
    shift = float(shift)
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def timestep_from_sigma(sigma: float) -> float:
    """Clean-time convention: the transformer is fed ``t = 1 - sigma``.

    Using ``sigma`` directly here is the single easiest way to produce a
    plausible-looking but wrong video, so it is a named function, not an inline
    subtraction.
    """
    return 1.0 - float(sigma)


def validate_knots(steps: Sequence[float], name: str = "denoising_step_list") -> None:
    """LTX convention: K + 1 knots, first 1000, strictly decreasing, LAST == 0."""
    steps = [float(s) for s in steps]
    if len(steps) < 2:
        raise ScheduleError(f"{name} needs at least two knots (one evaluation sigma + terminal 0), got {steps}")
    if steps[0] != 1000.0:
        raise ScheduleError(f"{name} must start at 1000, got {steps}")
    if steps[-1] != 0.0:
        raise ScheduleError(
            f"{name} must end with a terminal 0 (LTX convention [1000, ..., 0]: the last knot is the "
            f"re-noising target, not a generator timestep). Got {steps} -> append a trailing 0."
        )
    if any(a <= b for a, b in zip(steps[:-1], steps[1:])):
        raise ScheduleError(f"{name} must be strictly decreasing, got {steps}")


def num_eval_steps(sigmas: Sequence[float]) -> int:
    """K = evaluations for a K + 1 knot ladder ending in a terminal 0."""
    sigmas = [float(s) for s in sigmas]
    if len(sigmas) < 2 or sigmas[-1] != 0.0:
        raise ScheduleError(
            f"ladder must hold K + 1 knots ending in 0 (LTX convention, e.g. [1000, 750, 500, 250, 0]); "
            f"got {[round(s, 4) for s in sigmas]}"
        )
    return len(sigmas) - 1


class H3SigmaSchedule:
    """Per-modality sigma tables for the list form of ``denoising_step_list``.

    Only the plain-list form is implemented: the mapping (already-shifted) and
    ``beta`` spec forms exist upstream but the released Pika adapters use the
    plain ``KNOTS`` list, and supporting unused forms would add untested paths.
    """

    def __init__(
        self,
        denoising_step_list: Sequence[float] = DEFAULT_KNOTS,
        *,
        num_train_timestep: int = 1000,
        video_score_sigma_shift: float = DEFAULT_VIDEO_SHIFT,
        audio_score_sigma_shift: float = DEFAULT_AUDIO_SHIFT,
        generator_video_shift: float | None = None,
        generator_audio_shift: float | None = None,
    ) -> None:
        steps = [float(s) for s in denoising_step_list]
        validate_knots(steps)
        self.num_train_timestep = int(num_train_timestep)
        self.video_shift = float(video_score_sigma_shift)
        self.audio_shift = float(audio_score_sigma_shift)
        # Upstream: generator_* defaults to the score shift, and that default is
        # what the released pipeline exercises.
        self.ladder_video_shift = float(self.video_shift if generator_video_shift is None else generator_video_shift)
        self.ladder_audio_shift = float(self.audio_shift if generator_audio_shift is None else generator_audio_shift)
        self.base_knots = steps
        base = [step / float(self.num_train_timestep) for step in steps]
        self.base_grid = [f32(value) for value in base]
        video = [shift_sigma(value, self.ladder_video_shift) for value in base]
        audio = [shift_sigma(value, self.ladder_audio_shift) for value in base]
        # Upstream stores float64 math then casts the ladder to float32.
        self.video_ladder = [f32(value) for value in video]
        self.audio_ladder = [f32(value) for value in audio]
        if any(a <= b for a, b in zip(self.video_ladder[:-1], self.video_ladder[1:])):
            raise ScheduleError("video ladder must be strictly decreasing")
        if any(a <= b for a, b in zip(self.audio_ladder[:-1], self.audio_ladder[1:])):
            raise ScheduleError("audio ladder must be strictly decreasing")

    @property
    def num_steps(self) -> int:
        """K, the number of generator evaluations."""
        return len(self.video_ladder) - 1

    @property
    def eval_sigmas(self) -> tuple[list[float], list[float]]:
        """The K non-zero knots the model is evaluated at."""
        return self.video_ladder[:-1], self.audio_ladder[:-1]

    def describe(self) -> str:
        def fmt(values: Sequence[float]) -> str:
            return "[" + ", ".join(f"{v:.6f}" for v in values) + "]"

        return (
            f"H3SigmaSchedule(score shift video={self.video_shift} audio={self.audio_shift}; "
            f"ladder shift video={self.ladder_video_shift} audio={self.ladder_audio_shift}; K={self.num_steps}; "
            f"video_ladder={fmt(self.video_ladder)} audio_ladder={fmt(self.audio_ladder)})"
        )


class TensorBackend(Protocol):
    """The three primitive ops the scheduler needs from a tensor library."""

    def randn(self, shape: tuple[int, ...], seed_generator: Any) -> Any: ...

    def affine(self, x0: Any, eps: Any, coef_x0: float, coef_eps: float, dtype: str) -> Any: ...

    def stack(self, tensors: Sequence[Any]) -> Any: ...


@dataclass
class StepRecord:
    """One generator evaluation, recorded for inspection and tests."""

    index: int
    sigma_video: float
    sigma_audio: float
    timestep_video: float
    timestep_audio: float
    renoise_to_video_sigma: float | None = None
    renoise_to_audio_sigma: float | None = None
    terminal: bool = False


@dataclass
class TrajectoryResult:
    latents: tuple[Any, Any]
    records: list[StepRecord] = field(default_factory=list)
    generator_calls: int = 0
    renoise_draws: int = 0


def add_noise(original: Any, noise: Any, sigma: float, backend: TensorBackend, *, dtype: str = "float32") -> Any:
    """``x_t = (1 - sigma) x0 + sigma eps`` in fp32, returned in ``dtype``."""
    sigma = float(sigma)
    return backend.affine(original, noise, 1.0 - sigma, sigma, dtype)


def run_renoise(
    generator: Callable[..., tuple[Any, Any]],
    *,
    backend: TensorBackend,
    video_noise: Any,
    audio_noise: Any,
    sigmas_v: Sequence[float],
    sigmas_a: Sequence[float],
    noise_generator: Any,
    conditional_dict: Any = None,
    sampler: str = "renoise",
    video_dtype: str = "float32",
    audio_dtype: str = "float32",
    collect_records: bool = True,
) -> TrajectoryResult:
    """The released six-evaluation ``renoise`` sample.

    ``sigmas_v`` / ``sigmas_a`` are the FULL K + 1 knot ladders including the
    terminal 0, exactly as upstream passes them.

    Note on a genuinely confusing upstream detail: the generator kwarg is named
    ``timestep`` but carries the **sigma**, and the wrapper converts to clean
    time internally (``t = 1 - sigma``). ``StepRecord.timestep_video`` records
    the converted clean time, while the value handed to the generator is sigma. Mirrors ``few_step_sample``:
    the trajectory runs K - 1 calls re-noising after each, then one final call at
    ``sigmas[K-1]`` whose clean prediction is returned as the sample.
    """
    if sampler not in SAMPLERS:
        raise ScheduleError(f"sampler must be one of {' | '.join(SAMPLERS)}, got {sampler!r}")
    sigmas_v = [float(s) for s in sigmas_v]
    sigmas_a = [float(s) for s in sigmas_a]
    if len(sigmas_v) != len(sigmas_a):
        raise ScheduleError("video and audio ladders must be index-aligned")
    K = num_eval_steps(sigmas_v)
    if num_eval_steps(sigmas_a) != K:
        raise ScheduleError(
            f"video and audio ladders must have the same number of evaluations; got {K} and {num_eval_steps(sigmas_a)}"
        )

    records: list[StepRecord] = []
    draws = 0
    calls = 0
    noisy_video, noisy_audio = video_noise, audio_noise

    # Upstream: max_index = K - 1 -> range(K - 1) generator calls, re-noising
    # after each one to the NEXT knot. K - 1 calls plus the terminal call = K.
    for i in range(K - 1):
        pred_video, pred_audio = generator(
            noisy_image_or_video=noisy_video,
            conditional_dict=conditional_dict,
            timestep=sigmas_v[i],
            noisy_audio=noisy_audio,
            audio_timestep=sigmas_a[i],
        )
        calls += 1
        eps_video = backend.randn(_shape(backend, pred_video), noise_generator)
        noisy_video = add_noise(pred_video, eps_video, sigmas_v[i + 1], backend, dtype=video_dtype)
        eps_audio = backend.randn(_shape(backend, pred_audio), noise_generator)
        noisy_audio = add_noise(pred_audio, eps_audio, sigmas_a[i + 1], backend, dtype=audio_dtype)
        draws += 2
        if collect_records:
            records.append(
                StepRecord(
                    index=i,
                    sigma_video=sigmas_v[i],
                    sigma_audio=sigmas_a[i],
                    timestep_video=timestep_from_sigma(sigmas_v[i]),
                    timestep_audio=timestep_from_sigma(sigmas_a[i]),
                    renoise_to_video_sigma=sigmas_v[i + 1],
                    renoise_to_audio_sigma=sigmas_a[i + 1],
                )
            )

    # Terminal evaluation at the last non-zero knot; its clean prediction IS the
    # sample. The 0 knot is never fed to the model.
    pred_video, pred_audio = generator(
        noisy_image_or_video=noisy_video,
        conditional_dict=conditional_dict,
        timestep=sigmas_v[K - 1],
        noisy_audio=noisy_audio,
        audio_timestep=sigmas_a[K - 1],
    )
    calls += 1
    if collect_records:
        records.append(
            StepRecord(
                index=K - 1,
                sigma_video=sigmas_v[K - 1],
                sigma_audio=sigmas_a[K - 1],
                timestep_video=timestep_from_sigma(sigmas_v[K - 1]),
                timestep_audio=timestep_from_sigma(sigmas_a[K - 1]),
                terminal=True,
            )
        )
    return TrajectoryResult(
        latents=(pred_video, pred_audio),
        records=records,
        generator_calls=calls,
        renoise_draws=draws,
    )


def _shape(backend: TensorBackend, tensor: Any) -> tuple[int, ...]:
    shape_of = getattr(backend, "shape", None)
    if shape_of is None:
        raise ScheduleError(f"backend {type(backend).__name__} must expose shape(tensor)")
    return tuple(shape_of(tensor))


def euler_reference(
    generator: Callable[..., tuple[Any, Any]],
    *,
    sigmas_v: Sequence[float],
    sigmas_a: Sequence[float],
) -> TrajectoryResult:
    """The WRONG sampler, kept only so tests can prove the two differ.

    Plain Euler over the same knots: no fresh noise, and it steps the whole
    ladder including the transition to 0. This exists purely as a negative-test
    foil; it must never be selected for this variant. Takes the same full K + 1
    ladders as ``run_renoise`` so the comparison is apples to apples.
    """
    sigmas_v = [float(s) for s in sigmas_v]
    sigmas_a = [float(s) for s in sigmas_a]
    K = num_eval_steps(sigmas_v)
    calls = 0
    state_v, state_a = 0.0, 0.0
    records: list[StepRecord] = []
    for i in range(K):
        pred_v, pred_a = generator(
            noisy_image_or_video=state_v,
            conditional_dict=None,
            timestep=sigmas_v[i],
            noisy_audio=state_a,
            audio_timestep=sigmas_a[i],
        )
        calls += 1
        # Deterministic Euler move in sigma space, no new noise draw.
        delta_v = sigmas_v[i + 1] - sigmas_v[i]
        delta_a = sigmas_a[i + 1] - sigmas_a[i]
        state_v = pred_v + delta_v if isinstance(pred_v, float) else pred_v
        state_a = pred_a + delta_a if isinstance(pred_a, float) else pred_a
        records.append(
            StepRecord(
                index=i,
                sigma_video=sigmas_v[i],
                sigma_audio=sigmas_a[i],
                timestep_video=timestep_from_sigma(sigmas_v[i]),
                timestep_audio=timestep_from_sigma(sigmas_a[i]),
                renoise_to_video_sigma=sigmas_v[i + 1],
                renoise_to_audio_sigma=sigmas_a[i + 1],
                terminal=(i == K - 1),
            )
        )
    return TrajectoryResult(latents=(state_v, state_a), records=records, generator_calls=calls, renoise_draws=0)


if __name__ == "__main__":
    schedule = H3SigmaSchedule()
    print(schedule.describe())
    print("eval video:", [f"{v:.6f}" for v in schedule.eval_sigmas[0]])
    print("eval audio:", [f"{v:.6f}" for v in schedule.eval_sigmas[1]])
    for value in schedule.video_ladder:
        if not 0.0 <= value <= 1.0 or not math.isfinite(value):
            raise SystemExit(f"ladder value out of range: {value}")