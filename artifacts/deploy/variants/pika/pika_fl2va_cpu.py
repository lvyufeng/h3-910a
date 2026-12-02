"""CPU-only Pika FL2VA first/last probe, not a native Omni runtime binding.

Starts after the publisher's image encoder (normalized FP32 external latents)
with its default BF16 prompt. Sources: Pika-H3-Flex f961d7ed and Diffusers
3a2f35d4. No pixels, media producer, checkpoint, or device inference here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import pika_bridge as bridge
import pika_contract as contract
import pika_geometry as G
import pika_model_runtime as model_runtime
import pika_packing as packing
import pika_scheduler as scheduler
import pika_tensor_runtime as runtime

_FIRST_LAST = ("first", "last")
_MAX_SEED = (1 << 64) - 1 - runtime.AUGMENTATION_SEED_OFFSET
_VIDEO_WIDTH = G.VIDEO_LATENT_CHANNELS * G.PATCH_SIZE[1] * G.PATCH_SIZE[2]
# Diagnostic bounds, not publisher or production limits.
MAX_CPU_PROMPT_ROWS = 4_096
MAX_CPU_PACKED_ROWS = 65_536


class CPUFL2VAError(ValueError):
    """An input does not belong to the scoped first/last CPU probe."""


@dataclass(frozen=True)
class CPUFL2VAStep:
    index: int
    sigma_video: float
    sigma_audio: float
    # Publisher wrapper kwargs, not native Omni kwargs. The update masks
    # describe modality-gather order and are diagnostic sideband only.
    model_inputs: dict[str, Any]
    video_update_mask: Any
    audio_update_mask: Any


@dataclass(frozen=True)
class CPUFL2VAProbe:
    layout: packing.PackedLayout
    trajectory: scheduler.TrajectoryResult
    augmentation_seed: int
    augmentation_draws: int = 2
    initial_target_draws: int = 2
    scope: str = "cpu_fl2va_first_last_synthetic_velocity_not_native_binding"


def _require_cpu(value: Any, name: str, torch: Any, *, dtype: Any = None) -> None:
    # Exact tensor type excludes synthetic dispatch wrappers (e.g. FakeTensor
    # reporting a CPU device and shape without owning any real values).
    if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.layout != torch.strided
            or (dtype is not None and value.dtype != dtype)):
        raise CPUFL2VAError(f"{name} must be a CPU strided tensor" + (f" of dtype {dtype}" if dtype is not None else ""))


def _keys_to_bf16(keyframes: Sequence[Mapping[str, Any]], shape: tuple[int, ...], torch: Any) -> tuple[Any, ...]:
    if not isinstance(keyframes, (tuple, list)) or len(keyframes) != 2:
        raise CPUFL2VAError("exactly two keyframes in first, last order are required")
    values = []
    for expected, entry in zip(_FIRST_LAST, keyframes, strict=True):
        if not isinstance(entry, Mapping) or set(entry) != {"anchor", "latents"} or entry["anchor"] != expected:
            raise CPUFL2VAError("expected exact first, last keyframe entries; no references or pre-noised rows")
        latent = entry["latents"]
        _require_cpu(latent, f"encoded {expected} latent", torch, dtype=torch.float32)
        if tuple(latent.shape) != shape:
            raise CPUFL2VAError(f"{expected} latent must have external shape {shape} on the target grid")
        if not bool(torch.isfinite(latent).all()):
            raise CPUFL2VAError(f"{expected} latent must be finite")
        # The policy casts media to the BF16 prompt dtype; the wrapper widens
        # to FP32 before the blend. It does not narrow the mixed latents again.
        rounded = latent.to(torch.bfloat16)
        if not bool(torch.isfinite(rounded).all()):
            raise CPUFL2VAError(f"{expected} latent must be finite after the BF16 policy cast")
        values.append(rounded)
    return tuple(values)


@dataclass(frozen=True)
class _FirstLastInputs:
    prompt: Any
    tags: Any
    keys_bf16: tuple[Any, ...]
    video_shape: tuple[int, ...]
    audio_shape: tuple[int, ...]
    used_rows: int
    seed: int
    schedule: scheduler.H3SigmaSchedule
    sampler: str

    @property
    def augmentation_seed(self) -> int:
        return self.seed + runtime.AUGMENTATION_SEED_OFFSET


def _prepare_first_last_inputs(
    *,
    torch: Any,
    task: str,
    keyframes: Sequence[Mapping[str, Any]],
    text_token_tags: Any,
    prompt_embeds: Any,
    target_latent_grid: tuple[int, int, int],
    target_audio_latents: int,
    seed: int,
    manifest: Mapping[str, Any] | None,
) -> _FirstLastInputs:
    """The shared CPU boundary, before either layout or any noise draws."""
    if task != contract.FL2VA:
        raise CPUFL2VAError("this CPU probe needs exact FL2VA")
    manifest = contract.load_manifest(task) if manifest is None else manifest
    contract.validate_manifest(manifest, task)
    if type(seed) is not int or not 0 <= seed <= _MAX_SEED:
        raise CPUFL2VAError("an unsigned integer seed with room for seed+7919 is required")
    if (not isinstance(target_latent_grid, tuple) or len(target_latent_grid) != 3
            or any(type(n) is not int or n <= 0 for n in (*target_latent_grid, target_audio_latents))):
        raise CPUFL2VAError("target geometry needs a positive (F,H,W) integer tuple and audio latent length")
    frames, h, w = target_latent_grid
    if h % G.PATCH_SIZE[1] or w % G.PATCH_SIZE[2]:
        raise CPUFL2VAError("target H and W must be multiples of the 2x2 patch")
    _require_cpu(text_token_tags, "presentation tags", torch, dtype=torch.long)
    if text_token_tags.ndim != 1 or not 0 < text_token_tags.numel() <= MAX_CPU_PROMPT_ROWS:
        raise CPUFL2VAError("presentation tags must be a nonempty [L] tensor within the CPU prompt-row budget")
    n_text = text_token_tags.numel()
    counts = G.packed_token_count(
        num_text_tokens=n_text, num_latent_frames=frames, latent_height=h, latent_width=w,
        num_audio_latents=target_audio_latents, num_keyframes=2,
    )
    if counts["total"] > MAX_CPU_PACKED_ROWS:
        raise CPUFL2VAError("request exceeds the CPU probe packed-row budget")
    tags = text_token_tags.tolist()
    if any(t not in (G.VIDEO_TAG, G.TEXT_TAG) for t in tags) or tags.count(G.TEXT_TAG) > G.MAX_TEXT_TOKENS:
        raise CPUFL2VAError("presentation requires video/text tags within the publisher text-token limit")
    _require_cpu(prompt_embeds, "publisher-default prompt_embeds", torch, dtype=torch.bfloat16)
    if tuple(prompt_embeds.shape) not in ((n_text, G.TEXT_DIM), (1, n_text, G.TEXT_DIM)):
        raise CPUFL2VAError("prompt_embeds must be [L,5120] or [1,L,5120] with the same text rows")
    if not bool(torch.isfinite(prompt_embeds).all()):
        raise CPUFL2VAError("prompt_embeds must be finite")
    keys = _keys_to_bf16(keyframes, (1, 1, G.VIDEO_LATENT_CHANNELS, h, w), torch)

    sampling = manifest["sampling"]
    schedule = scheduler.H3SigmaSchedule(
        sampling["knots"], video_score_sigma_shift=sampling["video_shift"], audio_score_sigma_shift=sampling["audio_shift"],
    )
    return _FirstLastInputs(
        prompt_embeds.detach().reshape(n_text, G.TEXT_DIM).clone(), text_token_tags.clone(), keys,
        (1, frames, G.VIDEO_LATENT_CHANNELS, h, w), (1, target_audio_latents, G.AUDIO_EXTERNAL_DIM),
        counts["total"], seed, schedule, sampling["method"],
    )


def _draw_first_last_inputs(prepared: _FirstLastInputs, backend: runtime.TorchBackend) -> tuple[Any, Any, Any]:
    # Evaluation initializes targets before the first two consecutive anchor
    # draws. No other event uses the isolated augmentation stream.
    video, audio = runtime.make_initial_noise(
        backend, video_shape=prepared.video_shape, audio_shape=prepared.audio_shape, seed=prepared.seed,
    )
    augmentation = backend.generator(prepared.augmentation_seed)
    anchor_rows = backend.torch.cat([
        packing.video_external_to_rows(bridge.noise_condition_latents(
            latent, backend=backend, generator=augmentation, dtype="float32")) for latent in prepared.keys_bf16
    ], dim=1)
    return video, audio, anchor_rows


def _check_velocities(result: Any, video_shape: tuple[int, ...], audio_shape: tuple[int, ...], torch: Any) -> None:
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        raise CPUFL2VAError("fixture must return a pair of video/audio velocity tensors")
    for value, shape, name in zip(result, (video_shape, audio_shape), ("video", "audio"), strict=True):
        _require_cpu(value, f"{name} velocity", torch)
        if not value.is_floating_point() or tuple(value.shape) != shape:
            raise CPUFL2VAError(f"fixture {name} velocity must be floating with full row shape {shape}")


def run_cpu_first_last_fl2va(
    *,
    task: str,
    keyframes: Sequence[Mapping[str, Any]],
    text_token_tags: Any,
    prompt_embeds: Any,
    target_latent_grid: tuple[int, int, int],
    target_audio_latents: int,
    seed: int,
    velocity_fixture: Callable[[CPUFL2VAStep], tuple[Any, Any]],
    manifest: Mapping[str, Any] | None = None,
) -> CPUFL2VAProbe:
    """Exercise the released first+last boundary with six synthetic callbacks.

    Tiny latent geometry need not be a legal pixel request. No caller-supplied
    noise, cached rows or alternate policy. The fixture returns full video
    (both anchors + target) and target-only audio velocity rows. The prefix
    predictions are not sampled.
    """
    if not callable(velocity_fixture):
        raise CPUFL2VAError("this CPU probe needs an explicit velocity fixture")
    backend = runtime.TorchBackend(device="cpu")
    torch = backend.torch
    prepared = _prepare_first_last_inputs(
        torch=torch, task=task, keyframes=keyframes, text_token_tags=text_token_tags, prompt_embeds=prompt_embeds,
        target_latent_grid=target_latent_grid, target_audio_latents=target_audio_latents, seed=seed, manifest=manifest,
    )
    frames, h, w = target_latent_grid
    n_text = prepared.tags.numel()
    layout = packing.build_packed_sequence(
        prepared.tags.tolist(), num_latent_frames=frames, latent_height=h, latent_width=w,
        num_audio_latents=target_audio_latents, keyframe_anchors=_FIRST_LAST, publisher_sqrt=True,
    )
    n_anchor = layout.num_condition_video_rows
    v_full_shape = (1, len(layout.video_indices), _VIDEO_WIDTH)
    a_rows_shape = (1, len(layout.audio_indices), G.AUDIO_LATENT_CHANNELS)
    video_mask = torch.arange(v_full_shape[1], device="cpu") >= n_anchor
    audio_mask = torch.ones(a_rows_shape[1], dtype=torch.bool, device="cpu")
    text_indices = torch.arange(n_text, dtype=torch.long, device="cpu")

    with torch.no_grad():
        video, audio, anchor_rows = _draw_first_last_inputs(prepared, backend)
        if tuple(anchor_rows.shape) != (1, n_anchor, _VIDEO_WIDTH):
            raise CPUFL2VAError("packed anchors disagree with the first/last layout")
        document = model_runtime.FL2VADocument(
            layout=layout, geometry=layout.geometry, prompt_embeds=prepared.prompt.unsqueeze(0),
            text_token_tags=prepared.tags, condition_video_rows=anchor_rows,
            condition_audio_rows=audio.new_empty((1, 0, G.AUDIO_LATENT_CHANNELS)),
            video_noise=video, audio_noise=audio, seed=seed,
        )
        sigma_video, sigma_audio = 0.0, 0.0

        def predict(**model_inputs):
            # Video rows concatenate into fresh storage; layout and clocks
            # are materialized per call. Audio (e.g. T=1) may alias x_t.
            for name in ("audio_hidden_states", "encoder_hidden_states", "text_indices"):
                model_inputs[name] = model_inputs[name].clone()
            state = CPUFL2VAStep(generator.calls, sigma_video, sigma_audio, model_inputs,
                                video_mask.clone(), audio_mask.clone())
            result = velocity_fixture(state)
            _check_velocities(result, v_full_shape, a_rows_shape, torch)
            return result

        generator = model_runtime.PikaPackedGenerator(predict, document, torch_module=torch, layout_device="cpu")

        def step(*, noisy_image_or_video, noisy_audio, timestep, audio_timestep, conditional_dict):
            nonlocal sigma_video, sigma_audio
            sigma_video, sigma_audio = timestep, audio_timestep
            v, a = generator(noisy_image_or_video=noisy_image_or_video, noisy_audio=noisy_audio,
                             timestep=timestep, audio_timestep=audio_timestep,
                             conditional_dict={"text_indices": text_indices, "return_dict": False})
            if not bool(torch.isfinite(v).all()) or not bool(torch.isfinite(a).all()):
                raise CPUFL2VAError("target predictions must be finite")
            return v.contiguous(), a.contiguous()

        result = scheduler.run_renoise(
            step, backend=backend, video_noise=video, audio_noise=audio,
            sigmas_v=prepared.schedule.video_ladder, sigmas_a=prepared.schedule.audio_ladder,
            noise_generator=runtime.make_renoise_generator(backend, seed), sampler=prepared.sampler,
        )
    return CPUFL2VAProbe(layout, result, prepared.augmentation_seed)
