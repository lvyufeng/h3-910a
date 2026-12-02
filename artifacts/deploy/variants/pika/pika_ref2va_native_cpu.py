"""Pika single-image Ref2VA through the public Omni packed ABI, on CPU only.

This starts after FP32 image encoding. It uses the existing Pika Ref2VA noise
and re-noise trajectory, not Omni's condition augmentation or sampler, and
never loads a trunk, adapter, producer, or service. The only model boundary is
an injected synthetic velocity fixture.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import pika_bridge as bridge
import pika_omni_cpu_sources as omni
import pika_ref2va_candidate as ref
import pika_ref2va_cpu as release
import pika_scheduler as scheduler
import pika_tensor_runtime as runtime


@dataclass(frozen=True)
class NativeRef2VAStep:
    index: int
    sigma_video: float
    sigma_audio: float
    model_inputs: dict[str, Any]
    # Actual fill_timesteps output and the Ref2VA audio mask are sideband.
    row_timesteps: Any
    audio_update_mask: Any


@dataclass(frozen=True)
class NativeRef2VAProbe:
    trajectory: scheduler.TrajectoryResult
    used_len: int
    seq_len: int
    augmentation_seed: int
    augmentation_draws: int
    initial_target_draws: int
    omni_revision: str = omni.OMNI_REVISION
    scope: str = "cpu_ref2va_public_omni_branch_synthetic_velocity_only"


def _load_omni_cpu(torch: Any) -> tuple[Any, Any, Any]:
    import numpy as np

    try:
        packer = omni.selected_defs(
            omni.PACKER,
            """minimax_h3_packed_sequence_ref2va_blocks _positive_int _axis_from_sqrt_area
               _video_t_grid _video_t_span _range_for_slice _cat_ranges _resolve_padded_seq_len
               MINIMAX_H3_TEXT_ID MINIMAX_H3_IMGVID_COND_ID MINIMAX_H3_AUDIO_REF_COND_ID
               MINIMAX_H3_AUDIO_FIRST_ID MINIMAX_H3_AUDIO_ID MINIMAX_H3_VIDEO_FIRST_ID
               MINIMAX_H3_VIDEO_ID MINIMAX_H3_VIDEO_LAST_ID MINIMAX_H3_PAD_ID MINIMAX_H3_SEQ_ALIGN
               _PATCH_H _PATCH_W _FRAME_RESCALE _T_GROUP _FRAME_PER_TOKEN _INTERP""",
            dict(torch=torch, np=np, math=math, Sequence=Sequence, Mapping=Mapping, OmniClientError=ref.Ref2VAError),
        )
        branch, pin_rows = omni.load_denoise_branch(torch)
    except omni.OmniSourceError as exc:
        raise ref.Ref2VAError(str(exc)) from exc
    return packer["minimax_h3_packed_sequence_ref2va_blocks"], branch, pin_rows


def _real_cpu(value: Any, name: str, torch: Any, *, dtype: Any = None) -> None:
    # Refuse dispatch wrappers (e.g. FakeTensor) before reading any values.
    if type(value) is not torch.Tensor:
        raise ref.Ref2VAError(f"{name} must be a real CPU strided tensor")
    release._require_cpu(value, name, torch, dtype=dtype)


def _require_bits(name: str, actual: Any, expected: Any, torch: Any) -> None:
    _real_cpu(actual, name, torch, dtype=expected.dtype)
    if actual.shape != expected.shape or not torch.equal(actual.reshape(-1).contiguous().view(torch.uint8),
                                                         expected.reshape(-1).contiguous().view(torch.uint8)):
        raise ref.Ref2VAError(f"public Omni Ref2VA {name} differs from the exact single-image CPU layout")


def _check_packed(packed: dict[str, Any], plan: ref.Ref2VAPlan, seq: int, torch: Any) -> None:
    # Compare the physical ABI with the separate Pika plan before RNG. The
    # static image is a dense prefix, not a video-token span, and the entire
    # audio gather is target. Merely checking the False counts is not enough.
    keys = {"seq_len", "input_ids", "image_mask", "audio_mask", "img_pos", "audio_pos", "text_pos",
            "update_mask", "audio_update_mask", "img_position_ids", "token_tags", "cu_seqlens", "document_id",
            "latent_grid", "video_row_start", "video_spans", "vsa_prefix_segments"}
    if type(packed) is not dict or set(packed) != keys:
        raise ref.Ref2VAError("unsupported public Omni Ref2VA packed schema")
    used, text = plan.used, plan.text_len
    rows = torch.arange(seq)
    img = torch.tensor(plan.img_pos, dtype=torch.long)
    audio = torch.tensor(plan.audio_pos, dtype=torch.long)
    image_mask = torch.zeros(seq, dtype=torch.bool)
    audio_mask = torch.zeros_like(image_mask)
    image_mask[img], audio_mask[audio] = True, True
    positions = torch.zeros((seq, 3), dtype=torch.float64)
    positions[:used] = torch.tensor(plan.img_position_ids, dtype=torch.float64)
    tags = torch.full((seq,), -1, dtype=torch.long)
    tags[:used] = torch.tensor(plan.token_tags, dtype=torch.long)
    tags[:text] = 1  # the upstream packer's pre-overlay text tags
    for name, expected in (
        ("seq_len", torch.tensor(seq)),
        ("input_ids", torch.tensor(plan.input_ids + [-1] * (seq - used))),
        ("image_mask", image_mask), ("audio_mask", audio_mask),
        ("img_pos", img), ("audio_pos", audio), ("text_pos", rows[:text]),
        ("update_mask", torch.tensor(plan.update_mask, dtype=torch.bool)),
        ("audio_update_mask", torch.tensor(plan.audio_update_mask, dtype=torch.bool)),
        ("img_position_ids", positions), ("token_tags", tags),
        ("cu_seqlens", torch.tensor([0, used, seq], dtype=torch.int32)),
        ("document_id", (rows >= used).to(torch.int32)),
        ("latent_grid", torch.tensor((plan.latent_t, plan.latent_h // 2, plan.latent_w // 2))),
        ("video_row_start", torch.tensor(plan.target_video_slice[0])),
    ):
        _require_bits(name, packed[name], expected, torch)
    if (packed["video_spans"] != tuple(plan.video_spans)
            or packed["vsa_prefix_segments"] != (text, plan.reference_visual_rows, plan.target_audio_rows)):
        raise ref.Ref2VAError("public Omni Ref2VA spans do not describe exactly the single-image prefix and target")


def run_cpu_native_single_image_ref2va(
    *,
    task: str,
    references: Sequence[Mapping[str, Any]],
    text_token_tags: Any,
    prompt_embeds: Any,
    target_latent_grid: tuple[int, int, int],
    target_audio_latents: int,
    seed: int,
    velocity_fixture: Callable[[NativeRef2VAStep], tuple[Any, Any]],
    pad_seq_len: int | None = None,
) -> NativeRef2VAProbe:
    """Run the exact public Ref2VA pack/branch at each existing Pika CPU step.

    The fixture receives the padded native inputs and returns compact CPU
    ``[image_rows+target_video_rows,96]`` and ``[target_audio_rows,32]``
    velocities. Only target predictions enter Pika's update. No caller-supplied
    branch, packed metadata, pre-noised anchor or task substitution is allowed.
    """
    if not callable(velocity_fixture):
        raise ref.Ref2VAError("this CPU probe needs an explicit velocity fixture")
    backend = runtime.TorchBackend(device="cpu")
    torch = backend.torch
    device = torch.device("cpu")
    with device, torch.no_grad():
        image = release._one_image(references)
        _real_cpu(image, "post-policy image latent", torch, dtype=torch.float32)
        _real_cpu(text_token_tags, "presentation tags", torch, dtype=torch.long)
        _real_cpu(prompt_embeds, "publisher-default prompt_embeds", torch, dtype=torch.bfloat16)
        prepared = release._prepare_single_image_inputs(
            torch=torch, task=task, references=references, text_token_tags=text_token_tags,
            prompt_embeds=prompt_embeds, target_latent_grid=target_latent_grid,
            target_audio_latents=target_audio_latents, seed=seed, manifest=None, publisher_sqrt=True,
        )
        plan = prepared.plan
        used, align = plan.used, omni.SEQ_ALIGN
        seq = ((used + align - 1) // align) * align if pad_seq_len is None else pad_seq_len
        if type(seq) is not int or not used <= seq <= release.MAX_CPU_PACKED_ROWS or seq % align:
            raise ref.Ref2VAError("pad_seq_len must cover used rows, align to 64 and fit the CPU row budget")
        pack, branch_type, pin_rows = _load_omni_cpu(torch)
        packed = pack(
            text_len=plan.text_len, latent_t=plan.latent_t, latent_h=plan.latent_h, latent_w=plan.latent_w,
            audio_t=plan.audio_t, ref_blocks=[{"kind": "image", "latent_h": image.shape[-2], "latent_w": image.shape[-1]}],
            seq_len=pad_seq_len,
        )
        _check_packed(packed, plan, seq, torch)
        tags = packed["token_tags"].clone()
        # Public pipeline_minimax_h3.py at 8656334 L2525–2532: vision tags
        # modify presentation rows, not img_pos, masks, or their video clock.
        tags[packed["text_pos"]] = text_token_tags
        branch = branch_type(packed=packed, text_embeddings=prepared.prompt, token_tags=tags, device=device)
        _require_bits("branch video mask", branch.update_mask_dev, packed["update_mask"], torch)
        _require_bits("branch audio mask", branch.audio_update_mask_dev, packed["audio_update_mask"], torch)
        n_anchor = plan.reference_visual_rows

        def predict(step: release.CPURef2VAStep) -> tuple[Any, Any]:
            model = step.model_inputs
            v_rows, a_rows = model["hidden_states"][0], model["audio_hidden_states"][0]
            if step.index == 0:
                # Exercise public phase-0 pinning without re-encoding or
                # drawing a second anchor. Later Pika steps keep this prefix.
                initial_rows = v_rows.clone()
                initial_rows[:n_anchor].zero_()
                v_rows, a_rows = pin_rows(
                    positive=branch, initial_video_rows=initial_rows, initial_audio_rows=a_rows,
                    keyframe_cond_rows=v_rows[:n_anchor], audio_ref_rows=None, device=device,
                )
                _require_bits("phase-0 pinned video rows", v_rows, model["hidden_states"][0], torch)
                _require_bits("phase-0 target audio rows", a_rows, model["audio_hidden_states"][0], torch)
            clocks = bridge.role_timesteps(step.sigma_video, step.sigma_audio)
            clock_args = dict(t_video=clocks.target_video, t_audio=clocks.target_audio,
                              imgvid_cond_timestep=clocks.condition_video, audio_ref_cond_timestep=clocks.condition_audio)
            kwargs = branch.forward_kwargs(video_rows=v_rows, audio_rows=a_rows, **clock_args)
            filled = torch.empty(seq, dtype=torch.float32)
            branch.fill_timesteps(filled, **clock_args)
            expanded = kwargs["unique_timesteps"][kwargs["inverse_indices"]]
            _require_bits("scalar timestep reduction", expanded, filled, torch)
            _require_bits("valid row timesteps", expanded[:used], model["timestep"][model["timestep_indices"]], torch)
            for key in branch.static_kwargs:
                kwargs[key] = omni.copy_static(kwargs[key], torch)
            result = velocity_fixture(NativeRef2VAStep(step.index, step.sigma_video, step.sigma_audio,
                                                         kwargs, filled, branch.audio_update_mask_dev.clone()))
            if not isinstance(result, tuple) or len(result) != 2:
                raise ref.Ref2VAError("the fixture must return a pair of compact velocity tensors")
            v, a = result
            _real_cpu(v, "full video velocity", torch)
            _real_cpu(a, "target audio velocity", torch)
            # Delegate shape and target-finite checks to the existing CPU
            # Ref2VA trajectory; it drops the image prediction before x0.
            return v.unsqueeze(0), a.unsqueeze(0)

        result = release._run_single_image_trajectory(prepared, backend, predict)
    return NativeRef2VAProbe(result.trajectory, used, seq, result.augmentation_seed,
                            result.augmentation_draws, result.initial_target_draws)
