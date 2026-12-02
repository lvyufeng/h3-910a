"""CPU-only Pika Ref2VA seam, from one encoded image to packed callback inputs.

The caller supplies the output of the publisher's FP32 media-conditioning
boundary, not pixels, native ``cond_anchor`` rows, or FL2VA keyframes. This is
an offline probe with an injected velocity fixture; it does not load or bind a
model. Publisher: Pika-H3-Flex f961d7ed, core/{conditioning,numerics,evaluation,
wrapper,packing,sampling}.py; layout: Diffusers 3a2f35d4, before_denoise.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import pika_bridge as bridge
import pika_contract as contract
import pika_geometry as geometry
import pika_packing as packing
import pika_ref2va_candidate as ref
import pika_scheduler as scheduler
import pika_tensor_runtime as runtime

# A guard for this diagnostic, not a limit claimed for the release or 910A.
MAX_CPU_PACKED_ROWS = 65_536
MAX_CPU_PROMPT_ROWS = 4_096
_VIDEO_WIDTH = geometry.VIDEO_LATENT_CHANNELS * geometry.PATCH_SIZE[1] * geometry.PATCH_SIZE[2]
_MAX_SEED = (1 << 64) - 1 - runtime.AUGMENTATION_SEED_OFFSET


@dataclass(frozen=True)
class CPURef2VAStep:
    index: int
    sigma_video: float
    sigma_audio: float
    # Publisher wrapper ABI, not native Omni kwargs. The masks below are
    # sideband assertions over modality gather order, not model inputs.
    model_inputs: dict[str, Any]
    video_update_mask: Any
    audio_update_mask: Any


@dataclass(frozen=True)
class CPURef2VAProbe:
    plan: ref.Ref2VAPlan
    trajectory: scheduler.TrajectoryResult
    augmentation_seed: int
    augmentation_draws: int = 1
    initial_target_draws: int = 2
    scope: str = "cpu_synthetic_velocity_fixture_only_not_native_binding"


def _require_seed(seed: int) -> int:
    if type(seed) is not int or not 0 <= seed <= _MAX_SEED:
        raise ref.Ref2VAError("an unsigned integer seed with room for seed+7919 is required")
    return seed


def _require_cpu(value: Any, name: str, torch: Any, *, dtype: Any = None) -> None:
    # Inspect metadata first: no transfers, accelerator calls, implicit narrowing,
    # or widening of provenance that the producer already rounded away.
    if (not torch.is_tensor(value) or value.device.type != "cpu"
            or value.layout != torch.strided or (dtype is not None and value.dtype != dtype)):
        raise ref.Ref2VAError(f"{name} must be a CPU strided tensor" + (" of dtype " + str(dtype) if dtype is not None else ""))


def _image_grid(image_latent: Any, torch: Any) -> tuple[int, int]:
    _require_cpu(image_latent, "post-policy image latent", torch, dtype=torch.float32)
    shape = tuple(image_latent.shape)
    if len(shape) != 5 or shape[:3] != (1, 1, geometry.VIDEO_LATENT_CHANNELS):
        raise ref.Ref2VAError("one image latent must use external [1,1,24,H,W] order")
    h, w = shape[-2:]
    if min(h, w) < 2 or h % 2 or w % 2:
        raise ref.Ref2VAError("image latent H and W must be positive multiples of the 2x2 patch")
    return h, w


def _one_image(references: Sequence[Mapping[str, Any]]) -> Any:
    if (not isinstance(references, (tuple, list)) or len(references) != 1
            or not isinstance(references[0], Mapping)
            or set(references[0]) != {"kind", "video_latents"}
            or references[0]["kind"] != "image"):
        raise ref.Ref2VAError("exactly one image reference entry is required; no audio/video, keyframe or pre-noised rows")
    return references[0]["video_latents"]


def prepare_cpu_image_anchor(image_latent: Any, *, seed: int) -> Any:
    """Return the once-augmented FP32 image rows ``[1, R, 96]`` on CPU.

    For a single image, the publisher uses the first ``torch.randn`` draw in
    external ``[1,1,24,H,W]`` shape inside its seed+7919 scope. A dedicated CPU
    Torch generator yields the same first draw without reseeding the caller's
    defaults. Only then patchify the blend. No supplied-noise shortcut here.
    """
    _require_seed(seed)
    backend = runtime.TorchBackend(device="cpu")
    torch = backend.torch
    h, w = _image_grid(image_latent, torch)
    if geometry.rows_per_frame(h, w) > MAX_CPU_PACKED_ROWS:
        raise ref.Ref2VAError("image exceeds the CPU probe packed-row budget")
    with torch.no_grad():
        if not backend.is_finite(image_latent):
            raise ref.Ref2VAError("image latent must be finite")
        aug_rng = backend.generator(seed + runtime.AUGMENTATION_SEED_OFFSET)
        anchor = bridge.noise_condition_latents(image_latent, backend=backend, generator=aug_rng,
                                                t=geometry.KEYFRAME_NOISE_AUG, dtype="float32")
        return packing.video_external_to_rows(anchor).contiguous()


@dataclass(frozen=True)
class _SingleImageInputs:
    image: Any
    prompt: Any
    plan: ref.Ref2VAPlan
    seed: int
    schedule: scheduler.H3SigmaSchedule
    sampler: str


def _prepare_single_image_inputs(
    *,
    torch: Any,
    task: str,
    references: Sequence[Mapping[str, Any]],
    text_token_tags: Any,
    prompt_embeds: Any,
    target_latent_grid: tuple[int, int, int],
    target_audio_latents: int,
    seed: int,
    manifest: Mapping[str, Any] | None,
    publisher_sqrt: bool = False,
) -> _SingleImageInputs:
    """Validate the publisher's already-encoded boundary before any draws."""
    if task != contract.REF2VA:
        raise ref.Ref2VAError("this CPU probe needs an exact Ref2VA task")
    manifest = contract.load_manifest(task) if manifest is None else manifest
    contract.validate_manifest(manifest, task)
    _require_seed(seed)
    image_latent = _one_image(references)
    rh, rw = _image_grid(image_latent, torch)
    if (not isinstance(target_latent_grid, tuple) or len(target_latent_grid) != 3
            or any(type(n) is not int or n <= 0 for n in (*target_latent_grid, target_audio_latents))):
        raise ref.Ref2VAError("target geometry needs a positive (F,H,W) integer tuple and audio latent length")
    frames, h, w = target_latent_grid
    if h % 2 or w % 2:
        raise ref.Ref2VAError("target H and W must be multiples of the 2x2 patch")
    _require_cpu(text_token_tags, "presentation tags", torch, dtype=torch.long)
    if text_token_tags.ndim != 1 or not text_token_tags.numel():
        raise ref.Ref2VAError("presentation tags must be a nonempty [L] tensor")
    text_len = text_token_tags.numel()
    if text_len > MAX_CPU_PROMPT_ROWS:
        raise ref.Ref2VAError("presentation exceeds the CPU probe prompt-row budget")
    total_rows = (text_len + geometry.rows_per_frame(rh, rw) + frames * geometry.rows_per_frame(h, w)
                  + geometry.AUDIO_CHANNELS * target_audio_latents)
    if total_rows > MAX_CPU_PACKED_ROWS:
        raise ref.Ref2VAError("request exceeds the CPU probe packed-row budget")
    # The publisher's CLI keeps the text presentation BF16 independently of
    # the Ref2VA policy's media latents. No cast is hidden at this seam.
    _require_cpu(prompt_embeds, "publisher-default prompt_embeds", torch, dtype=torch.bfloat16)
    if tuple(prompt_embeds.shape) not in ((text_len, geometry.TEXT_DIM), (1, text_len, geometry.TEXT_DIM)):
        raise ref.Ref2VAError("prompt_embeds must be [L,5120] or [1,L,5120] with the same text rows")
    if not bool(torch.isfinite(prompt_embeds).all()):
        raise ref.Ref2VAError("prompt_embeds must be finite")
    text_tags = text_token_tags.tolist()
    if text_tags.count(geometry.TEXT_TAG) > geometry.MAX_TEXT_TOKENS:
        raise ref.Ref2VAError("presentation exceeds the publisher's text token limit")
    plan = ref.build_ref2va_plan(
        text_len=text_len, latent_t=frames, latent_h=h, latent_w=w, audio_t=target_audio_latents,
        text_token_tags=text_tags, references=[ref.ReferenceEntry("image", latent_h=rh, latent_w=rw)],
        single_image_publisher_sqrt=publisher_sqrt,
    )
    sampling = manifest["sampling"]
    schedule = scheduler.H3SigmaSchedule(sampling["knots"], video_score_sigma_shift=sampling["video_shift"],
                                         audio_score_sigma_shift=sampling["audio_shift"])
    return _SingleImageInputs(image_latent, prompt_embeds.reshape(text_len, geometry.TEXT_DIM), plan,
                              seed, schedule, sampling["method"])


def _run_single_image_trajectory(
    prepared: _SingleImageInputs, backend: runtime.TorchBackend,
    velocity_fixture: Callable[[CPURef2VAStep], tuple[Any, Any]],
) -> CPURef2VAProbe:
    """Shared Pika trajectory; its only model boundary remains a CPU fixture."""
    torch = backend.torch
    plan, seed = prepared.plan, prepared.seed
    text_len, frames, h, w = plan.text_len, plan.latent_t, plan.latent_h, plan.latent_w
    target_audio_latents = plan.audio_t
    layout = packing.PackedLayout(
        position_ids=plan.img_position_ids, token_tags=plan.token_tags,
        video_indices=plan.img_pos, audio_indices=plan.audio_pos, text_indices=plan.text_pos,
        num_condition_video_rows=plan.reference_visual_rows, num_condition_audio_rows=plan.reference_audio_rows,
        num_text_tokens=text_len,
    )
    layout.validate()
    n_anchor = layout.num_condition_video_rows
    static = packing.to_torch(layout, torch, device="cpu")
    video_mask = torch.tensor(plan.update_mask, dtype=torch.bool, device="cpu")
    audio_mask = torch.tensor(plan.audio_update_mask, dtype=torch.bool, device="cpu")
    video_shape = (1, frames, geometry.VIDEO_LATENT_CHANNELS, h, w)
    audio_shape = (1, target_audio_latents, geometry.AUDIO_EXTERNAL_DIM)
    index = 0

    def step(*, noisy_image_or_video, noisy_audio, timestep, audio_timestep, conditional_dict):
        nonlocal index
        clocks = bridge.role_timesteps(timestep, audio_timestep)
        unique, indices = packing.build_row_timesteps(layout, video_timestep=clocks.target_video,
                                                      audio_timestep=clocks.target_audio,
                                                      condition_video_timestep=clocks.condition_video)
        v_target = packing.video_external_to_rows(noisy_image_or_video)
        a_target = packing.audio_external_to_rows(noisy_audio)
        model_inputs = {
            "hidden_states": torch.cat((anchor_rows, v_target), dim=1),
            "audio_hidden_states": a_target.clone(),
            "encoder_hidden_states": prepared.prompt.unsqueeze(0).clone(),
            "timestep": torch.tensor(unique, dtype=torch.float32, device="cpu"),
            "timestep_indices": torch.tensor(indices, dtype=torch.long, device="cpu"),
            "return_dict": False,
            **{name: static[name].clone() for name in ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices")},
        }
        v, a = velocity_fixture(CPURef2VAStep(index, timestep, audio_timestep, model_inputs,
                                             video_mask.clone(), audio_mask.clone()))
        index += 1
        _require_cpu(v, "full video velocity", torch)
        _require_cpu(a, "target audio velocity", torch)
        if (not v.is_floating_point() or not a.is_floating_point()
                or tuple(v.shape) != (1, len(plan.img_pos), _VIDEO_WIDTH) or tuple(a.shape) != tuple(a_target.shape)):
            raise ref.Ref2VAError("fixture must return full image-prefix+target video and target-only audio velocity rows")
        # Prefix is not an output. As in the publisher, the target is x_t + sigma*v.
        v_x0 = v_target + timestep * v[:, n_anchor:].float()
        a_x0 = a_target + audio_timestep * a.float()
        if not backend.is_finite(v_x0) or not backend.is_finite(a_x0):
            raise ref.Ref2VAError("target predictions must be finite")
        return (packing.video_rows_to_external(v_x0, frames, h, w).contiguous(),
                packing.audio_rows_to_external(a_x0, target_audio_latents).contiguous())

    with torch.no_grad():
        anchor_rows = prepare_cpu_image_anchor(prepared.image, seed=seed)
        if tuple(anchor_rows.shape) != (1, n_anchor, _VIDEO_WIDTH):
            raise ref.Ref2VAError("image rows do not match the pinned reference span")
        video, audio = runtime.make_initial_noise(backend, video_shape=video_shape, audio_shape=audio_shape, seed=seed)
        trajectory = scheduler.run_renoise(
            step, backend=backend, video_noise=video, audio_noise=audio,
            sigmas_v=prepared.schedule.video_ladder, sigmas_a=prepared.schedule.audio_ladder,
            noise_generator=runtime.make_renoise_generator(backend, seed), sampler=prepared.sampler,
        )
    return CPURef2VAProbe(plan, trajectory, seed + runtime.AUGMENTATION_SEED_OFFSET)


def run_cpu_single_image_ref2va(
    *,
    task: str,
    references: Sequence[Mapping[str, Any]],
    text_token_tags: Any,
    prompt_embeds: Any,
    target_latent_grid: tuple[int, int, int],
    target_audio_latents: int,
    seed: int,
    velocity_fixture: Callable[[CPURef2VAStep], tuple[Any, Any]],
    manifest: Mapping[str, Any] | None = None,
) -> CPURef2VAProbe:
    """Exercise six synthetic evaluations and ten target-only draws on CPU.

    The callback returns full reference-prefix+target video and target-only
    audio velocities. Reference predictions are discarded, not sampled. The
    old unpadded layout is retained; this is not a native runner or encoder.
    """
    if not callable(velocity_fixture):
        raise ref.Ref2VAError("this CPU probe needs an explicit velocity fixture")
    backend = runtime.TorchBackend(device="cpu")
    prepared = _prepare_single_image_inputs(
        torch=backend.torch, task=task, references=references, text_token_tags=text_token_tags,
        prompt_embeds=prompt_embeds, target_latent_grid=target_latent_grid,
        target_audio_latents=target_audio_latents, seed=seed, manifest=manifest,
    )
    return _run_single_image_trajectory(prepared, backend, velocity_fixture)
