#!/usr/bin/env python3
"""Original Pika six-evaluation ``renoise`` sampler over the **actual native** H3 loop.

This module is the request-local callable that replaces the native
``minimax_h3_denoise_loop`` for the Pika variant. It is deliberately *not* a
second copy of the sampler arithmetic: the ladder, the clean-time convention and
the x0/velocity relation are taken from the modules already pinned in this
directory, and the model plumbing is delegated to the real
``MiniMaxH3DenoiseBranch`` object (``forward_kwargs`` / ``fill_timesteps``) and
the real native forward.

Why the native loop cannot simply be reused
-------------------------------------------
``minimax_h3_denoise_loop`` advances with ``minimax_h3_euler_eta0_step``:

    x_next = (σ_next/σ_curr)·x_curr + (1 − σ_next/σ_curr)·x0

That is **deterministic**: the next state is a re-weighting of the current state
and the current prediction, with no fresh noise. The released Pika sampler is
``renoise``:

    x_next = (1 − σ_next)·x0 + σ_next·eps      eps ~ N(0, I), FRESH every step

The publisher states outright that "generic six-step Euler sampling is not
equivalent". So this module keeps the native *interfaces* (branch, packed
layout, row widths, timestep fill, condition pinning) and changes only the state
update. ``native_euler_equivalence`` is reported as ``False`` and is never
assumed.

Fidelity decisions recorded here, not hidden
--------------------------------------------
1. **State space is native rows.** ``video_rows``/``audio_rows`` are exactly what
   ``minimax_h3_prepare_denoise_rows`` returns; the terminal result is the same
   pair of row tensors the native loop returns. Row↔external conversion is not
   reinvented inside the loop.
2. **Noise is drawn in the RELEASED external shape**, then permuted into row
   order by an injected converter. Drawing ``[rows, 96]`` instead would consume a
   different RNG stream and silently change every value. The converter is
   supplied by the caller (``pika_packing.video_external_to_rows`` /
   ``audio_external_to_rows`` on a real host); this module never guesses the
   permutation.
3. **FP32 latent stream.** Initial rows arrive as FP32, the x0 blend runs in
   FP32, and the returned rows default to FP32 — matching
   ``RELEASED_LATENT_DTYPE``. A caller may request another ``out_dtype``, which
   is a declared deviation rather than a silent optimisation.
4. **The sampler owns target rows only.** Keyframe anchors are prepended to the
   rows for each forward and excluded from the prediction (``v[n_cond:]``), which
   is the released wrapper contract. Keeping them in the state would draw noise
   for rows that are never integrated and would shift the RNG stream. The
   returned pair still carries the full native row layout so callers do not have
   to know where the boundary sits.
5. **Finite checks are never disabled.** Every x0, every re-noised state and
   every velocity is checked; there is no flag to turn that off.

Scope: FL2VA only. Ref2VA (different trunk weights, different conditioning
dtype, extra reference rows) fails closed through
``pika_native_adapter.require_ref2va_support`` instead of being approximated.

Nothing here imports torch, allocates model state, touches a device, performs
CPU offload, or renames a job into "Turbo". The tensor primitives arrive through
the same ``TensorBackend`` protocol the rest of this variant uses, so the
control flow is executable on a machine with no NPU.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import pika_scheduler as S
from pika_native_adapter import require_ref2va_support

#: Guard for the native variant. Deliberately not named after the Turbo/student
#: releases: those are different checkpoints and must never share a switch.
PIKA_NATIVE_GUARD_ENV = "H3_PIKA_NATIVE_SIXSTEP"

#: The released partitions. FL2VA is the only executable one.
PIKA_VARIANT_FL2VA = "fl2va"
PIKA_VARIANT_REF2VA = "ref2va"

#: Which state update this loop performs. Reported so a receipt cannot be read
#: as Euler/DDIM.
SAMPLER = "renoise"
NATIVE_LOOP_SAMPLER = "euler_eta0"

#: Seed offset for the re-noising stream; the initial-noise stream is drawn by
#: the caller from the request seed itself and is never continued here.
RENOISE_SEED_OFFSET = 1

VIDEO_ROW_WIDTH = 96
AUDIO_ROW_WIDTH = 32


class PikaNativeError(RuntimeError):
    """The native Pika callback was asked to do something it cannot do exactly."""


class PikaNativeGuardError(PikaNativeError):
    """The variant was requested without its guard being on."""


class PikaRef2VAUnsupported(PikaNativeError):
    """Ref2VA is a different scope; refuse rather than approximate it."""


def guard_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Read the variant guard. Absent/anything else means off."""
    env = os.environ if environ is None else environ
    return str(env.get(PIKA_NATIVE_GUARD_ENV, "0")).strip().lower() in ("1", "true", "yes", "on")


def require_guard(environ: Mapping[str, str] | None = None) -> None:
    if not guard_enabled(environ):
        raise PikaNativeGuardError(
            f"the Pika six-step native callback is gated behind {PIKA_NATIVE_GUARD_ENV}=1; "
            "it is not the native sampler and must never be selected implicitly"
        )


# --------------------------------------------------------------------- plan
@dataclass(frozen=True)
class PikaNativePlan:
    """Everything that must be frozen before a request may touch a device."""

    variant: str
    schedule: S.H3SigmaSchedule
    request_seed: int
    video_noise_shape: tuple[int, ...]
    audio_noise_shape: tuple[int, ...]
    latent_grid: tuple[int, int, int]
    num_condition_video_rows: int
    num_condition_audio_rows: int
    out_dtype: str = "float32"

    @property
    def num_steps(self) -> int:
        return self.schedule.num_steps

    @property
    def video_ladder(self) -> tuple[float, ...]:
        return tuple(self.schedule.video_ladder)

    @property
    def audio_ladder(self) -> tuple[float, ...]:
        return tuple(self.schedule.audio_ladder)

    def validate(self) -> None:
        if self.variant not in (PIKA_VARIANT_FL2VA, PIKA_VARIANT_REF2VA):
            raise PikaNativeError(f"unknown variant {self.variant!r}")
        if self.variant == PIKA_VARIANT_REF2VA:
            raise PikaRef2VAUnsupported("the Pika six-step native callback executes FL2VA only")
        if self.num_steps != len(self.schedule.eval_sigmas[0]):
            raise PikaNativeError(
                f"schedule advertises {self.num_steps} evaluations but {len(self.schedule.eval_sigmas[0])} "
                "video eval sigmas were produced"
            )
        if len(self.video_ladder) != len(self.audio_ladder):
            raise PikaNativeError("video and audio ladders must be index-aligned")
        if self.video_ladder[-1] != 0.0 or self.audio_ladder[-1] != 0.0:
            raise PikaNativeError("both ladders must end with the terminal 0 knot")
        if len(self.video_noise_shape) != 5:
            raise PikaNativeError(
                f"video noise must be drawn in the released external shape [B, F, C, H, W], "
                f"got {self.video_noise_shape}"
            )
        if len(self.audio_noise_shape) != 3:
            raise PikaNativeError(
                f"audio noise must be drawn in the released external shape [B, T, 64], "
                f"got {self.audio_noise_shape}"
            )
        grid = tuple(int(v) for v in self.latent_grid)
        # External video latents are [B, F, C, H, W]: frames, then channels, then
        # the latent height/width the grid records.
        shape_grid = (
            int(self.video_noise_shape[1]),
            int(self.video_noise_shape[3]),
            int(self.video_noise_shape[4]),
        )
        if grid != shape_grid:
            raise PikaNativeError(
                f"latent_grid {grid} disagrees with the video noise shape {self.video_noise_shape} "
                f"(expected [B, {grid[0]}, C, {grid[1]}, {grid[2]}])"
            )
        if self.out_dtype != "float32":
            # Allowed, but it is a deviation from the released FP32 stream and is
            # reported as such rather than absorbed silently.
            if self.out_dtype not in ("float16", "bfloat16"):
                raise PikaNativeError(f"unsupported out_dtype {self.out_dtype!r}")


def build_plan(
    *,
    variant: str,
    request_seed: int,
    latent_grid: Sequence[int],
    video_noise_shape: Sequence[int],
    audio_noise_shape: Sequence[int],
    num_condition_video_rows: int = 0,
    num_condition_audio_rows: int = 0,
    schedule: S.H3SigmaSchedule | None = None,
    out_dtype: str = "float32",
) -> PikaNativePlan:
    """Freeze the ladder and the released noise shapes for one request."""
    plan = PikaNativePlan(
        variant=str(variant),
        schedule=schedule if schedule is not None else S.H3SigmaSchedule(),
        request_seed=int(request_seed),
        video_noise_shape=tuple(int(v) for v in video_noise_shape),
        audio_noise_shape=tuple(int(v) for v in audio_noise_shape),
        latent_grid=tuple(int(v) for v in latent_grid),
        num_condition_video_rows=int(num_condition_video_rows),
        num_condition_audio_rows=int(num_condition_audio_rows),
        out_dtype=str(out_dtype),
    )
    plan.validate()
    return plan


def native_noise_converter(packing_module: Any | None = None) -> Callable[[str, Any], Any]:
    """Released external-noise → native row order, via the pinned port.

    Both converters are permutations/reshapes taken from ``pika_packing`` (which
    itself is the port of the upstream builders); they are not re-derived here.
    """
    if packing_module is None:
        import pika_packing as packing_module  # noqa: PLC0415

    def convert(modality: str, value: Any) -> Any:
        if modality == "video":
            return packing_module.video_external_to_rows(value)
        if modality == "audio":
            return packing_module.audio_external_to_rows(value)
        raise PikaNativeError(f"unknown noise modality {modality!r}")

    return convert


# ------------------------------------------------------------------ records
@dataclass(frozen=True)
class PikaStepRecord:
    """One generator evaluation, in both conventions, frozen for the receipt."""

    index: int
    sigma_video: float
    sigma_audio: float
    timestep_video: float
    timestep_audio: float
    imgvid_cond_timestep: float
    audio_ref_cond_timestep: float
    renoise_video_sigma: float | None
    renoise_audio_sigma: float | None
    noise_draws: int
    terminal: bool = False


@dataclass
class PikaNativeResult:
    """The native row pair plus the evidence needed to audit how it was made."""

    video_rows: Any
    audio_rows: Any
    plan: PikaNativePlan
    target_video_rows: Any = None
    target_audio_rows: Any = None
    records: list[PikaStepRecord] = field(default_factory=list)
    forward_calls: int = 0
    renoise_draws: int = 0
    sampler: str = SAMPLER
    native_loop_sampler: str = NATIVE_LOOP_SAMPLER
    native_euler_equivalence: bool = False
    ref2va: str = "unsupported"
    lora_binding: str = "unknown"
    out_dtype: str = "float32"
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "variant": self.plan.variant,
            "sampler": self.sampler,
            "native_loop_sampler": self.native_loop_sampler,
            "native_euler_equivalence": self.native_euler_equivalence,
            "ref2va": self.ref2va,
            "lora_binding": self.lora_binding,
            "request_seed": self.plan.request_seed,
            "renoise_seed": self.plan.request_seed + RENOISE_SEED_OFFSET,
            "forward_calls": self.forward_calls,
            "renoise_draws": self.renoise_draws,
            "out_dtype": self.out_dtype,
            "video_ladder": list(self.plan.video_ladder),
            "audio_ladder": list(self.plan.audio_ladder),
            "condition_rows": [
                self.plan.num_condition_video_rows,
                self.plan.num_condition_audio_rows,
            ],
            "noise_shapes": {
                "video": list(self.plan.video_noise_shape),
                "audio": list(self.plan.audio_noise_shape),
            },
            "steps": [
                {
                    "index": record.index,
                    "sigma_video": record.sigma_video,
                    "sigma_audio": record.sigma_audio,
                    "timestep_video": record.timestep_video,
                    "timestep_audio": record.timestep_audio,
                    "renoise_video_sigma": record.renoise_video_sigma,
                    "renoise_audio_sigma": record.renoise_audio_sigma,
                    "noise_draws": record.noise_draws,
                    "terminal": record.terminal,
                }
                for record in self.records
            ],
            "notes": list(self.notes),
        }


# ------------------------------------------------------------------ helpers
def _num_rows(backend: Any, tensor: Any) -> int:
    return int(backend.shape(tensor)[0])


def _x0_from_velocity(backend: Any, state: Any, velocity: Any, sigma: float, label: str) -> Any:
    """``x0 = x_t + σ·v`` — the native ``minimax_h3_rf_v_to_x0`` relation.

    The native helper takes clean time and computes ``1 − t`` internally; this is
    the same identity, computed here so the loop stays backend-agnostic. The
    finite check runs before the value can enter the next state.
    """
    scale = getattr(backend, "affine", None)
    if scale is None:
        raise PikaNativeError(f"backend {type(backend).__name__} must expose affine()")
    # affine(x0=state, eps=velocity, coef_x0=1.0, coef_eps=σ) == state + σ·v
    x0 = scale(state, velocity, 1.0, float(sigma), "float32")
    if not _require_finite(backend, x0, f"{label} x0"):
        raise PikaNativeError(f"non-finite {label} x0 at sigma={sigma!r}")
    return x0


def _require_finite(backend: Any, tensor: Any, label: str) -> bool:
    check = getattr(backend, "is_finite", None)
    if check is None:
        raise PikaNativeError(
            f"backend {type(backend).__name__} must expose is_finite(); the finite gate is not optional"
        )
    return bool(check(tensor))


# -------------------------------------------------------------- native host
class NativePikaHost:
    """Validate that an object really is the native branch before using it.

    The callable needs exactly four native behaviours: the packed branch's
    ``forward_kwargs`` (which owns the scatter, the timestep fill and the static
    kwargs), the model call, the two update masks, and the levers to pin
    condition rows. This wrapper refuses to proceed if any of them is missing or
    shaped differently, so a stand-in cannot be mistaken for the real trunk.
    """

    REQUIRED_BRANCH_ATTRS = ("forward_kwargs", "fill_timesteps", "seq_len", "update_mask_dev", "img_pos")
    REQUIRED_BRANCH_ARRAYS = ("update_mask_dev", "audio_update_mask_dev")

    def __init__(self, branch: Any, model: Any, *, publish: Callable[[int, float, int], None] | None = None) -> None:
        missing = [name for name in self.REQUIRED_BRANCH_ATTRS if not hasattr(branch, name)]
        if missing:
            raise PikaNativeError(
                f"host object is not a MiniMaxH3DenoiseBranch: missing {missing}. "
                "The Pika callback operates on the real native branch, not a stand-in."
            )
        if not callable(getattr(branch, "forward_kwargs", None)):
            raise PikaNativeError("branch.forward_kwargs is not callable")
        if not callable(model):
            raise PikaNativeError("model must be callable (the native MiniMax-H3 forward)")
        for name in self.REQUIRED_BRANCH_ARRAYS:
            if not hasattr(branch, name):
                raise PikaNativeError(
                    f"branch has no {name}; the native branch always exposes both update masks "
                    "(a layout without audio rows is not the FL2VA branch this variant targets)"
                )
        self.branch = branch
        self.model = model
        self._publish = publish

    @property
    def update_mask(self) -> Any:
        return self.branch.update_mask_dev

    @property
    def audio_update_mask(self) -> Any:
        return self.branch.audio_update_mask_dev

    @property
    def seq_len(self) -> int:
        return int(self.branch.seq_len)

    def publish(self, step: int | None, sigma_video: float | None, total: int | None) -> None:
        """Report progress through the native publisher when it is importable."""
        if self._publish is not None:
            self._publish(step, sigma_video, total)
            return
        try:  # pragma: no cover - only on the real host
            from vllm_omni.diffusion.models.minimax_h3.denoise_loop import (  # noqa: PLC0415
                minimax_h3_publish_denoise_progress,
            )
        except Exception:
            return
        minimax_h3_publish_denoise_progress(step, sigma_video, total)

    def forward(
        self,
        *,
        video_rows: Any,
        audio_rows: Any,
        t_video: float,
        t_audio: float,
        imgvid_cond_timestep: float,
        audio_ref_cond_timestep: float,
    ) -> tuple[Any, Any]:
        kwargs = self.branch.forward_kwargs(
            video_rows=video_rows,
            audio_rows=audio_rows,
            t_video=float(t_video),
            t_audio=float(t_audio),
            imgvid_cond_timestep=float(imgvid_cond_timestep),
            audio_ref_cond_timestep=float(audio_ref_cond_timestep),
        )
        outputs = self.model(**kwargs)
        if not isinstance(outputs, (tuple, list)) or len(outputs) != 2:
            raise PikaNativeError(
                "native forward must return (video_velocity_rows, audio_velocity_rows), "
                f"got {type(outputs).__name__}"
            )
        return outputs[0], outputs[1]


def host_from_branch(
    branch: Any,
    model: Any,
    *,
    publish: Callable[[int, float, int], None] | None = None,
) -> NativePikaHost:
    """Bind the real native branch + model. Torch is only needed by the model."""
    return NativePikaHost(branch, model, publish=publish)


# -------------------------------------------------------------- real backend
#: Extra primitives this loop needs on top of ``pika_tensor_runtime.TensorBackend``.
#: They are row-shape operations the released state space requires; a backend that
#: cannot provide them must fail closed rather than fake a 3-D slice.
REQUIRED_BACKEND_PRIMITIVES = (
    "shape",
    "randn",          # (shape, generator) -> FP32 noise in the RELEASED external shape
    "affine",         # (x0, eps, coef_x0, coef_eps, dtype)
    "is_finite",
    "clone",
    "concat_rows",    # [list of 2-D rows] -> 2-D rows, in order
    "slice_rows",     # (rows, start) -> rows[start:]
    "where_rows",     # (rows, keep_mask, anchors) -> rows with pinned rows from anchors
    "generator",      # (seed) -> request-local generator
)


def backend_requirements() -> dict[str, str]:
    """What a backend must implement before this loop may run.

    Reported instead of assumed so a wiring attempt can be checked before a
    device is claimed.
    """
    return {
        "shape": "tensor -> tuple[int, ...]",
        "randn": "(shape, generator) -> FP32 tensor in the released external shape",
        "affine": "(x0, eps, coef_x0, coef_eps, dtype) -> blended tensor",
        "is_finite": "tensor -> bool; the finite gate is mandatory",
        "clone": "tensor -> independent copy (requests must not mutate inputs)",
        "concat_rows": "(rows_list) -> rows concatenated on dim 0",
        "slice_rows": "(rows, start) -> rows[start:] on dim 0",
        "where_rows": "(rows, keep_mask, anchors) -> rows with pinned rows from anchors",
        "generator": "(seed) -> torch.Generator (real host) or equivalent",
    }


def native_torch_backend(torch_module: Any = None, device: Any = None) -> Any:
    """Torch backend with the row primitives, for the real 910A host.

    Extends the variant's existing ``TorchBackend`` instead of reimplementing the
    noise/affine rules; torch is imported lazily so this module stays importable
    on a machine without it.
    """
    from pika_tensor_runtime import TorchBackend  # noqa: PLC0415

    class TorchRowBackend(TorchBackend):
        name = "torch_rows"

        def clone(self, tensor: Any) -> Any:
            return tensor.clone()

        def is_finite(self, tensor: Any) -> bool:
            return bool(self.torch.isfinite(tensor.float()).all())

        def concat_rows(self, rows: Sequence[Any]) -> Any:
            return self.torch.cat([row for row in rows], dim=0)

        def slice_rows(self, rows: Any, start: int) -> Any:
            return rows[int(start) :]

        def where_rows(self, rows: Any, keep_mask: Any, anchors: Any) -> Any:
            out = rows.clone()
            pinned = ~keep_mask.to(self.torch.bool)
            if int(pinned.sum()) != int(anchors.shape[0]):
                raise PikaNativeError(
                    f"{int(pinned.sum())} pinned rows but {int(anchors.shape[0])} anchors were supplied"
                )
            out[pinned] = anchors.to(dtype=out.dtype, device=out.device)
            return out

        def count_condition_rows(self, mask: Any) -> int:
            return int((~mask.to(self.torch.bool)).sum())

        def astype(self, tensor: Any, dtype: str) -> Any:
            return tensor.to(self._dtype(dtype))

    return TorchRowBackend(torch_module=torch_module, device=device)


# ------------------------------------------------------------------- the loop
def native_pika_denoise(
    *,
    model: Any,
    positive: Any,
    initial_target_video_rows: Any,
    initial_target_audio_rows: Any,
    request_seed: int,
    backend: Any,
    plan: PikaNativePlan,
    noise_generator: Any = None,
    keyframe_cond_rows: Any = None,
    audio_ref_rows: Any = None,
    noise_to_rows: Callable[[str, Any], Any] | None = None,
    imgvid_cond_noise_aug_for_inference: float = 0.999,
    audio_ref_cond_noise_aug_for_inference: float = 1.0,
    on_step: Callable[[int, Any, Any], None] | None = None,
    out_dtype: str | None = None,
    lora_binding: str = "unreported",
    publish: Callable[[int, float, str | int | None], None] | None = None,
) -> PikaNativeResult:
    """Run the released six-evaluation ``renoise`` sample over the native branch.

    Signature mirrors ``minimax_h3_denoise_loop`` closely enough for a guarded
    caller to swap one for the other; ``backend``/``plan``/``noise_generator`` are
    the additions that keep it Torch-free and auditable.

    **The sampler owns the target rows only.** That is the released contract: the
    generator wrapper receives the noisy *target* latents, prepends the keyframe
    conditioning rows for the forward, and drops them from the prediction. Keeping
    condition rows in the state instead would draw noise for rows that are never
    integrated and would change the RNG stream. They are therefore prepended per
    call and re-pinned from their step-0 anchors, exactly as
    ``minimax_h3_prepare_denoise_rows`` pins them.

    The returned ``video_rows``/``audio_rows`` are the full row pair the native
    loop returns (condition rows included) so callers do not have to know where
    the boundary sits; the target-only state is also reported.
    """
    plan.validate()
    if plan.variant == PIKA_VARIANT_REF2VA:
        require_ref2va_support(plan.variant)
        raise PikaRef2VAUnsupported("the Pika six-step native callback executes FL2VA only")
    if lora_binding == "unreported":
        raise PikaNativeError(
            "lora_binding must be reported explicitly for this request; the Pika sampler is not the "
            "base Euler loop, so a receipt that omits the native LoRA binding cannot be interpreted"
        )
    if audio_ref_rows is not None or plan.num_condition_audio_rows:
        raise PikaRef2VAUnsupported(
            "audio reference anchor rows belong to Ref2VA; FL2VA has none and this callback refuses to "
            "invent a conditioning contract for them"
        )
    if noise_to_rows is None:
        raise PikaNativeError(
            "noise_to_rows is required: noise must be drawn in the released external shape and permuted "
            "into native row order. Pass native_noise_converter()."
        )
    missing = [name for name in REQUIRED_BACKEND_PRIMITIVES if not hasattr(backend, name)]
    if missing:
        raise PikaNativeError(
            f"backend {type(backend).__name__} is missing {missing}; "
            f"a real host must use native_torch_backend(), which provides every primitive"
        )

    resolved_out_dtype = plan.out_dtype if out_dtype is None else str(out_dtype)
    host = NativePikaHost(positive, model, publish=publish)
    shapes = backend.shape

    n_cond_video = int(plan.num_condition_video_rows)
    video_mask = host.update_mask
    audio_mask = host.audio_update_mask
    n_video_rows = int(shapes(video_mask)[0])
    n_audio_rows = int(shapes(audio_mask)[0])
    n_target_video = n_video_rows - n_cond_video
    if n_target_video <= 0:
        raise PikaNativeError(
            f"branch has {n_video_rows} video rows and the plan pins {n_cond_video}; no target rows left"
        )
    branch_pinned_video = int(backend.count_condition_rows(video_mask))
    if branch_pinned_video != n_cond_video:
        raise PikaNativeError(
            f"plan reserves {n_cond_video} keyframe rows but the native mask pins {branch_pinned_video}"
        )

    # --- request-local state: TARGET rows only, exactly the released sampler
    # contract. Cloned so a caller's tensors are never written through.
    target_video = backend.clone(initial_target_video_rows)
    target_audio = backend.clone(initial_target_audio_rows)
    if int(shapes(target_video)[0]) != n_target_video:
        raise PikaNativeError(
            f"initial target video rows {int(shapes(target_video)[0])} != branch target rows {n_target_video} "
            f"(branch rows {n_video_rows} − pinned {n_cond_video})"
        )
    if int(shapes(target_audio)[0]) != n_audio_rows:
        raise PikaNativeError(
            f"initial target audio rows {int(shapes(target_audio)[0])} != branch audio rows {n_audio_rows}"
        )

    if keyframe_cond_rows is None:
        if n_cond_video:
            raise PikaNativeError(
                f"plan reserves {n_cond_video} keyframe rows but keyframe_cond_rows was not supplied"
            )
        cond_anchor = None
    else:
        if int(shapes(keyframe_cond_rows)[0]) != n_cond_video:
            raise PikaNativeError(
                f"keyframe_cond_rows has {int(shapes(keyframe_cond_rows)[0])} rows, plan reserves {n_cond_video}"
            )
        cond_anchor = backend.clone(keyframe_cond_rows)

    if noise_generator is None:
        noise_generator = backend.generator(plan.request_seed + RENOISE_SEED_OFFSET)

    video_ladder = plan.video_ladder
    audio_ladder = plan.audio_ladder
    K = plan.num_steps
    records: list[PikaStepRecord] = []
    calls = 0
    draws = 0
    notes = [
        "native_euler_equivalence=False: this loop re-noises with fresh Gaussian noise; "
        "the native eta0 update is deterministic and is not what runs here",
        "state is the released target-row-only latent stream; keyframe rows are prepended per "
        "forward and re-pinned from their step-0 anchors",
        f"noise is drawn in the released external shape {list(plan.video_noise_shape)} / "
        f"{list(plan.audio_noise_shape)} and permuted into native row order",
    ]
    if resolved_out_dtype != "float32":
        notes.append(
            f"out_dtype={resolved_out_dtype} deviates from the released FP32 latent stream "
            "(RELEASED_LATENT_DTYPE=float32); declare it rather than treating it as equivalent"
        )

    def _full_video_rows(target: Any) -> Any:
        if cond_anchor is None:
            return target
        return backend.concat_rows([cond_anchor, target])

    def _draw(modality: str) -> Any:
        nonlocal draws
        shape = plan.video_noise_shape if modality == "video" else plan.audio_noise_shape
        external_noise = backend.randn(shape, noise_generator)
        draws += 1
        return noise_to_rows(modality, external_noise)

    def _step_once(index: int, sigma_video: float, sigma_audio: float) -> tuple[Any, Any]:
        t_video = S.timestep_from_sigma(sigma_video)
        t_audio = S.timestep_from_sigma(sigma_audio)
        imgvid_cond_t = max(t_video, float(imgvid_cond_noise_aug_for_inference))
        v_video, v_audio = host.forward(
            video_rows=_full_video_rows(target_video),
            audio_rows=target_audio,
            t_video=t_video,
            t_audio=t_audio,
            imgvid_cond_timestep=imgvid_cond_t,
            audio_ref_cond_timestep=float(audio_ref_cond_noise_aug_for_inference),
        )
        nonlocal calls
        calls += 1
        if int(shapes(v_video)[0]) != n_video_rows:
            raise PikaNativeError(
                f"video velocity rows {int(shapes(v_video)[0])} != branch video rows {n_video_rows}"
            )
        if int(shapes(v_audio)[0]) != n_audio_rows:
            raise PikaNativeError(
                f"audio velocity rows {int(shapes(v_audio)[0])} != branch audio rows {n_audio_rows}"
            )
        if not _require_finite(backend, v_video, f"step {index} video velocity"):
            raise PikaNativeError(f"non-finite video velocity at step {index}")
        if not _require_finite(backend, v_audio, f"step {index} audio velocity"):
            raise PikaNativeError(f"non-finite audio velocity at step {index}")
        # Only the target rows are predictions; the pinned prefix is an input.
        v_video_targets = backend.slice_rows(v_video, n_cond_video)
        x0_video = _x0_from_velocity(backend, target_video, v_video_targets, sigma_video, f"step {index} video")
        x0_audio = _x0_from_velocity(backend, target_audio, v_audio, sigma_audio, f"step {index} audio")
        return x0_video, x0_audio

    total = K
    for i in range(K - 1):
        host.publish(i, video_ladder[i], total)
        x0_video, x0_audio = _step_once(i, video_ladder[i], audio_ladder[i])
        sigma_v_next = video_ladder[i + 1]
        sigma_a_next = audio_ladder[i + 1]
        # FRESH noise per step, video then audio, in released order.
        eps_video = _draw("video")
        eps_audio = _draw("audio")
        target_video = S.add_noise(x0_video, eps_video, sigma_v_next, backend, dtype="float32")
        target_audio = S.add_noise(x0_audio, eps_audio, sigma_a_next, backend, dtype="float32")
        if not _require_finite(backend, target_video, f"step {i} re-noised video state"):
            raise PikaNativeError(f"non-finite re-noised video state at step {i}")
        if not _require_finite(backend, target_audio, f"step {i} re-noised audio state"):
            raise PikaNativeError(f"non-finite re-noised audio state at step {i}")
        records.append(
            PikaStepRecord(
                index=i,
                sigma_video=video_ladder[i],
                sigma_audio=audio_ladder[i],
                timestep_video=S.timestep_from_sigma(video_ladder[i]),
                timestep_audio=S.timestep_from_sigma(audio_ladder[i]),
                imgvid_cond_timestep=max(
                    S.timestep_from_sigma(video_ladder[i]), float(imgvid_cond_noise_aug_for_inference)
                ),
                audio_ref_cond_timestep=float(audio_ref_cond_noise_aug_for_inference),
                renoise_video_sigma=sigma_v_next,
                renoise_audio_sigma=sigma_a_next,
                noise_draws=2,
            )
        )
        if on_step is not None:
            on_step(i, target_video, target_audio)

    # Terminal evaluation: its clean prediction IS the sample. The 0 knot is a
    # re-noising target only and is never fed to the model.
    host.publish(K - 1, video_ladder[K - 1], total)
    x0_video, x0_audio = _step_once(K - 1, video_ladder[K - 1], audio_ladder[K - 1])
    terminal_video = x0_video
    terminal_audio = x0_audio
    records.append(
        PikaStepRecord(
            index=K - 1,
            sigma_video=video_ladder[K - 1],
            sigma_audio=audio_ladder[K - 1],
            timestep_video=S.timestep_from_sigma(video_ladder[K - 1]),
            timestep_audio=S.timestep_from_sigma(audio_ladder[K - 1]),
            imgvid_cond_timestep=max(
                S.timestep_from_sigma(video_ladder[K - 1]), float(imgvid_cond_noise_aug_for_inference)
            ),
            audio_ref_cond_timestep=float(audio_ref_cond_noise_aug_for_inference),
            renoise_video_sigma=None,
            renoise_audio_sigma=None,
            noise_draws=0,
            terminal=True,
        )
    )
    host.publish(None, None, None)

    if resolved_out_dtype != "float32":
        terminal_video = backend.astype(terminal_video, resolved_out_dtype)
        terminal_audio = backend.astype(terminal_audio, resolved_out_dtype)

    full_video = _full_video_rows(terminal_video)
    return PikaNativeResult(
        video_rows=full_video,
        audio_rows=terminal_audio,
        target_video_rows=terminal_video,
        target_audio_rows=terminal_audio,
        plan=plan,
        records=records,
        forward_calls=calls,
        renoise_draws=draws,
        lora_binding=str(lora_binding),
        out_dtype=resolved_out_dtype,
        notes=notes,
    )


__all__ = [
    "AUDIO_ROW_WIDTH",
    "NATIVE_LOOP_SAMPLER",
    "PIKA_NATIVE_GUARD_ENV",
    "PIKA_VARIANT_FL2VA",
    "PIKA_VARIANT_REF2VA",
    "PikaNativeError",
    "PikaNativeGuardError",
    "PikaNativeHost",
    "PikaNativePlan",
    "PikaNativeResult",
    "PikaRef2VAUnsupported",
    "PikaStepRecord",
    "RENOISE_SEED_OFFSET",
    "SAMPLER",
    "VIDEO_ROW_WIDTH",
    "REQUIRED_BACKEND_PRIMITIVES",
    "backend_requirements",
    "build_plan",
    "guard_enabled",
    "host_from_branch",
    "native_noise_converter",
    "native_torch_backend",
    "native_pika_denoise",
    "require_guard",
]