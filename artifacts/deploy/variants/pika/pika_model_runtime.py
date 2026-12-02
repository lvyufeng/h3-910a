#!/usr/bin/env python3
"""Reusable packed-row generator for the Pika FL2VA-family six-step ``renoise`` loop.

The generator packs the carried external FP32 latents, invokes the supplied
transformer, and returns external x0. The older ``prepare_fl2va_document`` and
``run_fl2va`` wiring below is not the reference for conditioned publisher
numerics; the separate ``pika_fl2va_cpu`` probe exercises that boundary.

State stays in **external latent space**, exactly as upstream: the released
wrapper packs rows internally on every forward, converts the prediction to
``x0`` in external space, and the sampler re-noises that. Keeping the packed
rows as the carried state instead would change the arithmetic.

Precision: the released sampler stream is FP32. The transformer runs in its own
parameter dtype (BF16 upstream; the 910A stack intends FP16). That mismatch is a
declared deviation, reported rather than hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import pika_contract as contract
import pika_geometry as G
import pika_packing as packing
import pika_scheduler as scheduler
import pika_tensor_runtime as runtime

# The released sampler keeps latents in FP32; see pika_tensor_runtime.
LATENT_DTYPE = runtime.RELEASED_LATENT_DTYPE


class RuntimeWiringError(RuntimeError):
    """The packed document and the model contract disagree."""


def _require_torch(torch_module: Any = None) -> Any:
    if torch_module is not None:
        return torch_module
    try:
        import torch as torch_module  # noqa: PLC0415
    except ImportError as error:  # pragma: no cover
        raise runtime.RuntimeUnavailable(
            "torch is not importable here; the packed-row runtime can only execute on the staging/910A host. "
            "Packing and geometry remain testable without torch."
        ) from error
    return torch_module


def _shape(tensor: Any) -> tuple[int, ...]:
    return tuple(int(v) for v in tensor.shape)


@dataclass
class FL2VADocument:
    """A fully prepared request: geometry, packed layout, conditioning, noise."""

    layout: packing.PackedLayout
    geometry: dict[str, int]
    prompt_embeds: Any
    text_token_tags: Any
    condition_video_rows: Any
    condition_audio_rows: Any
    video_noise: Any
    audio_noise: Any
    seed: int
    latent_dtype: str = LATENT_DTYPE
    notes: list[str] = field(default_factory=list)

    @property
    def num_condition_video_rows(self) -> int:
        return self.layout.num_condition_video_rows

    @property
    def num_condition_audio_rows(self) -> int:
        return self.layout.num_condition_audio_rows


def prepare_fl2va_document(
    *,
    model_inputs: Mapping[str, Any],
    text_token_tags: Sequence[int],
    prompt_embeds: Any,
    num_frames: int,
    seed: int,
    height: int | None = None,
    width: int | None = None,
    keyframe_anchors: Sequence[str] = (),
    keyframe_latents: Sequence[Any] = (),
    keyframe_noise_aug: float = G.KEYFRAME_NOISE_AUG,
    torch_module: Any = None,
    generator: Any = None,
) -> FL2VADocument:
    """Legacy document preparation, not the conditioned publisher path.

    This historical helper used a shared stream (anchors, video, audio) and
    narrowed the mixed anchors back to their input dtype. The published Pika
    evaluator separates the streams and retains FP32 rows after the blend.
    Keep this helper's ABI unchanged; use the first/last CPU probe for a
    publisher-faithful conditioned fixture.
    """
    torch = _require_torch(torch_module)
    anchors = tuple(keyframe_anchors)
    if len(anchors) != len(keyframe_latents):
        raise RuntimeWiringError(
            f"{len(anchors)} keyframe anchors but {len(keyframe_latents)} keyframe latents; they must pair up"
        )
    tags = [int(t) for t in text_token_tags]
    geometry = G.resolve_request_geometry(
        num_frames=num_frames, num_text_tokens=len(tags), keyframe_anchors=anchors, height=height, width=width
    )
    layout = packing.build_packed_sequence(
        tags,
        num_latent_frames=geometry["num_latent_frames"],
        latent_height=geometry["latent_height"],
        latent_width=geometry["latent_width"],
        num_audio_latents=geometry["num_audio_latents"],
        keyframe_anchors=anchors,
    )
    if generator is None:
        generator = torch.Generator(device=_device_of(prompt_embeds)).manual_seed(int(seed))

    # 1. Conditioning noise, one draw per condition, in packed order.
    rows_per_frame = geometry["rows_per_frame"]
    packed_conditions = []
    for index, latents in enumerate(keyframe_latents):
        external = _as_external_video(latents)
        if _shape(external)[1] != 1:
            raise RuntimeWiringError(
                f"keyframe {index} must be a single latent frame [B, 1, C, H, W], got {_shape(external)}"
            )
        noise = torch.randn(_shape(external), generator=generator, device=_device_of(external), dtype=torch.float32)
        # x = t*x0 + (1-t)*eps at t=0.999 (clean-time convention): nearly clean.
        noised = _anchor_mix(external, noise, keyframe_noise_aug, torch)
        packed_conditions.append(packing.video_external_to_rows(noised, G.PATCH_SIZE))
    condition_video_rows = (
        torch.cat(packed_conditions, dim=1) if packed_conditions else torch.empty((1, 0, 96), dtype=torch.float32, device=_device_of(prompt_embeds))
    )
    expected_condition_rows = len(anchors) * rows_per_frame
    if _shape(condition_video_rows)[1] != expected_condition_rows:
        raise RuntimeWiringError(
            f"layout reserved {expected_condition_rows} conditioning rows but the packed keyframes give "
            f"{_shape(condition_video_rows)[1]}"
        )

    # 2. Video noise as an external latent tensor, then 3. audio noise.
    video_noise = torch.randn(
        (1, geometry["num_latent_frames"], G.VIDEO_LATENT_CHANNELS, geometry["latent_height"], geometry["latent_width"]),
        generator=generator,
        device=_device_of(prompt_embeds),
        dtype=torch.float32,
    )
    audio_noise = torch.randn(
        (1, geometry["num_audio_latents"], G.AUDIO_EXTERNAL_DIM),
        generator=generator,
        device=_device_of(prompt_embeds),
        dtype=torch.float32,
    )
    empty_audio = torch.empty((1, 0, G.AUDIO_LATENT_CHANNELS), dtype=torch.float32, device=_device_of(prompt_embeds))
    return FL2VADocument(
        layout=layout,
        geometry=geometry,
        prompt_embeds=prompt_embeds,
        text_token_tags=torch.tensor(tags, dtype=torch.long),
        condition_video_rows=condition_video_rows,
        condition_audio_rows=empty_audio,
        video_noise=video_noise,
        audio_noise=audio_noise,
        seed=int(seed),
        notes=[
            f"conditioning precision policy: {contract.PINNED[contract.FL2VA]['numerics_policy']}",
            "sampler latents are FP32 (released behaviour)",
            "anchor noise drawn before the generated-row noise, in packed order",
        ],
    )


def _device_of(tensor: Any) -> Any:
    device = getattr(tensor, "device", None)
    return device if device is not None else "cpu"


def _anchor_mix(latents: Any, noise: Any, t: float, torch: Any) -> Any:
    """Legacy anchor blend (narrows to input dtype, unlike Pika's FP32 rows)."""
    blended = float(t) * latents.to(torch.float32) + (1.0 - float(t)) * noise.to(torch.float32)
    return blended.to(latents.dtype)


def _as_external_video(latents: Any) -> Any:
    """Accept either external ``[B, F, C, H, W]`` or storage ``[24, F, H, W]``."""
    shape = _shape(latents)
    if len(shape) == 5:
        return latents
    if len(shape) == 4 and shape[0] == G.VIDEO_LATENT_CHANNELS:
        return packing.video_storage_to_external(latents)[None, ...]
    raise RuntimeWiringError(
        f"keyframe latents must be [B, F, C, H, W] or [24, F, H, W], got {shape}"
    )


class PikaPackedGenerator:
    """The real generator: packs rows, calls the transformer, returns external x0.

    Exactly the released wrapper's contract, with the packed layout supplied by
    ``pika_packing`` instead of a caller-side placeholder.
    """

    def __init__(
        self,
        model: Callable[..., Any],
        document: FL2VADocument,
        *,
        torch_module: Any = None,
        prompt_dtype: str = "bfloat16",
        layout_device: Any = None,
    ) -> None:
        self.torch = _require_torch(torch_module)
        self.model = model
        self.document = document
        self.prompt_dtype = prompt_dtype
        self.layout_device = layout_device
        self.calls = 0
        self.last_velocity_shapes: tuple[tuple[int, ...], tuple[int, ...]] | None = None

    def _row_timesteps(self, sigma_video: float, sigma_audio: float) -> tuple[Any, Any]:
        layout = self.document.layout
        t_video = scheduler.timestep_from_sigma(sigma_video)
        t_audio = scheduler.timestep_from_sigma(sigma_audio)
        unique, inverse = packing.build_row_timesteps(
            layout,
            video_timestep=t_video,
            audio_timestep=t_audio,
            condition_video_timestep=max(t_video, G.KEYFRAME_NOISE_AUG),
            condition_audio_timestep=1.0,
        )
        device = _device_of(self.document.prompt_embeds)
        return (
            self.torch.tensor(unique, dtype=self.torch.float32, device=device),
            self.torch.tensor(inverse, dtype=self.torch.long, device=device),
        )

    def __call__(
        self,
        *,
        noisy_image_or_video: Any,
        conditional_dict: Mapping[str, Any] | None = None,
        timestep: Any,
        noisy_audio: Any,
        audio_timestep: Any,
        frozen_video_latents: Any = None,
        frozen_audio_latents: Any = None,
        **_: Any,
    ) -> tuple[Any, Any]:
        torch = self.torch
        document = self.document
        if frozen_video_latents is not None or frozen_audio_latents is not None:
            raise RuntimeWiringError(
                "frozen branches (v2a/a2v) are not wired for FL2VA; they need their own layout and are not claimed"
            )
        sigma_v = float(timestep) if not hasattr(timestep, "shape") else float(timestep.reshape(-1)[0])
        sigma_a = float(audio_timestep) if not hasattr(audio_timestep, "shape") else float(audio_timestep.reshape(-1)[0])
        unique_t, timestep_indices = self._row_timesteps(sigma_v, sigma_a)

        # Pack the external state exactly as the release does on every forward.
        video_rows = packing.video_external_to_rows(noisy_image_or_video.to(torch.float32), G.PATCH_SIZE)
        if document.condition_video_rows.shape[1]:
            video_rows = torch.cat([document.condition_video_rows.to(video_rows.dtype), video_rows], dim=1)
        audio_rows = packing.audio_external_to_rows(noisy_audio.to(torch.float32))
        if document.condition_audio_rows.shape[1]:
            audio_rows = torch.cat([document.condition_audio_rows.to(audio_rows.dtype), audio_rows], dim=1)

        # The CPU probe pins host metadata despite an inherited default
        # device. Legacy callers preserve their original allocation behavior.
        layout = packing.to_torch(document.layout, torch, device=self.layout_device)
        device = video_rows.device
        model_inputs = {
            "hidden_states": video_rows,
            "audio_hidden_states": audio_rows,
            "encoder_hidden_states": document.prompt_embeds,
            "timestep": unique_t,
            "timestep_indices": timestep_indices,
            "position_ids": layout["position_ids"].to(device),
            "token_tags": layout["token_tags"].to(device),
            "video_indices": layout["video_indices"].to(device),
            "audio_indices": layout["audio_indices"].to(device),
        }
        for key, value in (conditional_dict or {}).items():
            model_inputs.setdefault(key, value)
        velocity_video, velocity_audio = self.model(**model_inputs)
        self.calls += 1
        self.last_velocity_shapes = (_shape(velocity_video), _shape(velocity_audio))

        # Drop conditioning rows: they ride through unchanged, they are not predictions.
        n_cond_v = document.num_condition_video_rows
        n_cond_a = document.num_condition_audio_rows
        v_video = velocity_video[:, n_cond_v:] if n_cond_v else velocity_video
        v_audio = velocity_audio[:, n_cond_a:] if n_cond_a else velocity_audio
        if not torch.isfinite(v_video.to(torch.float32)).all() or not torch.isfinite(v_audio.to(torch.float32)).all():
            raise RuntimeWiringError("transformer produced non-finite velocity; stop rather than continue")

        # x0 = x_t + sigma*v in FP32, then unpack to external latents.
        x0_video_rows = packing.video_external_to_rows(noisy_image_or_video.to(torch.float32), G.PATCH_SIZE)
        x0_video_rows = x0_video_rows + sigma_v * v_video.to(torch.float32)
        video_x0 = packing.video_rows_to_external(
            x0_video_rows,
            document.geometry["num_latent_frames"],
            document.geometry["latent_height"],
            document.geometry["latent_width"],
            G.PATCH_SIZE,
        ).to(noisy_image_or_video.dtype)

        audio_x0_rows = packing.audio_external_to_rows(noisy_audio.to(torch.float32))
        audio_x0_rows = audio_x0_rows + sigma_a * v_audio.to(torch.float32)
        audio_x0 = packing.audio_rows_to_external(audio_x0_rows, document.geometry["num_audio_latents"]).to(
            noisy_audio.dtype
        )
        return video_x0, audio_x0


@dataclass
class FL2VARunResult:
    video: Any
    audio: Any
    document: FL2VADocument
    records: list[scheduler.StepRecord]
    generator_calls: int
    renoise_draws: int
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "backend": LATENT_DTYPE,
            "seed": self.document.seed,
            "generator_calls": self.generator_calls,
            "renoise_draws": self.renoise_draws,
            "num_eval_steps": len(self.records),
            "sequence_length": self.document.layout.sequence_length,
            "rows": {
                "text": len(self.document.layout.text_indices),
                "condition_video": self.document.layout.num_condition_video_rows,
                "audio": len(self.document.layout.audio_indices),
                "video": len(self.document.layout.video_indices),
            },
            "geometry": dict(self.document.geometry),
            "notes": list(self.notes),
        }


def run_fl2va(
    model: Callable[..., Any],
    *,
    text_token_tags: Sequence[int],
    prompt_embeds: Any,
    num_frames: int,
    seed: int,
    height: int | None = None,
    width: int | None = None,
    keyframe_anchors: Sequence[str] = (),
    keyframe_latents: Sequence[Any] = (),
    torch_module: Any = None,
) -> FL2VARunResult:
    """Run the legacy FL2VA-family wiring with a caller-supplied transformer.

    Conditioned calls are not the publisher numerics reference; see
    ``pika_fl2va_cpu.run_cpu_first_last_fl2va`` for that isolated boundary.
    """
    torch = _require_torch(torch_module)
    backend = runtime.TorchBackend(torch_module=torch, device=_device_of(prompt_embeds))
    document = prepare_fl2va_document(
        model_inputs={},
        text_token_tags=text_token_tags,
        prompt_embeds=prompt_embeds,
        num_frames=num_frames,
        seed=seed,
        height=height,
        width=width,
        keyframe_anchors=keyframe_anchors,
        keyframe_latents=keyframe_latents,
        torch_module=torch,
    )
    generator = PikaPackedGenerator(model, document, torch_module=torch)
    result = runtime.sample_fl2va(
        backend=backend,
        generator_fn=generator,
        partition=contract.FL2VA,
        seed=seed,
        video_shape=_shape(document.video_noise),
        audio_shape=_shape(document.audio_noise),
        initial_noise=(document.video_noise, document.audio_noise),
        video_dtype=LATENT_DTYPE,
        audio_dtype=LATENT_DTYPE,
    )
    notes = list(document.notes) + [
        "packed layout from pika_packing (upstream build_packed_sequence port)",
        "no placeholder generator: predictions come only from the supplied transformer",
    ]
    return FL2VARunResult(
        video=result.video,
        audio=result.audio,
        document=document,
        records=result.records,
        generator_calls=result.generator_calls,
        renoise_draws=result.renoise_draws,
        notes=notes,
    )


# ---------------------------------------------------------------- callable map
def deployable_callable() -> dict[str, str]:
    """The exact entry points a launcher should call, and what each needs."""
    return {
        "run": "pika_model_runtime.run_fl2va(model, *, text_token_tags, prompt_embeds, num_frames, seed, "
               "height=None, width=None, keyframe_anchors=(), keyframe_latents=())",
        "prepare": "pika_model_runtime.prepare_fl2va_document(...)",
        "generator": "pika_model_runtime.PikaPackedGenerator(model, document)",
        "layout": "pika_packing.build_packed_sequence(tags, *, num_latent_frames, latent_height, latent_width, "
                  "num_audio_latents, keyframe_anchors=())",
        "timesteps": "pika_packing.build_row_timesteps(layout, *, video_timestep, audio_timestep, "
                     "condition_video_timestep)",
        "model_input_keys": [
            "hidden_states",
            "audio_hidden_states",
            "encoder_hidden_states",
            "timestep",
            "timestep_indices",
            "position_ids",
            "token_tags",
            "video_indices",
            "audio_indices",
        ],
    }


if __name__ == "__main__":
    import json

    print(json.dumps(deployable_callable(), indent=2))