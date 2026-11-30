#!/usr/bin/env python3
"""Native vLLM-Omni packed-forward adapter for the Pika FL2VA six-step loop.

The native ``MiniMaxH3DiTModel.forward`` does **not** take the diffusers-style
arguments the earlier wrapper assumed. It has an exhaustive 18-keyword contract
that rejects anything else with ``TypeError`` before touching a tensor, so the
adapter has to translate, not rename.

Bind point: ``pika_runtime_adapter``'s model object is a
``MiniMaxH3DiTModel`` (see ``artifacts/diagnostics/round124/NPU_transformer_before124.py``);
this module turns a ``pika_packing.PackedLayout`` plus compact rows into exactly
that contract, and turns the two returned logit tensors back into external
latents.

Ground truth for every name/shape here is the pinned native source:

* ``NPU_transformer_before124.py``  — ``_FORWARD_SUPPORTED_KWARGS``, the ``x`` /
  ``audio_x`` scatter buffers, ``inverse_indices`` semantics, the output gather
  at ``img_pos_for_infer_output_info`` / ``audio_pos`` and the ``update_mask``
  zeroing.
* ``NPU_denoise_loop_before124.py`` — ``MiniMaxH3DenoiseBranch``: which kwargs
  are static, the ``{"position_ids": ...}`` wrappers, ``cu_seqlens_q`` =
  ``[0, used_len]``, ``num_requests=1``, the refiner padding triple, row widths
  96/32 and ``MINIMAX_H3_ADALN_MODALITY_NUM = 3``.

Nothing here fabricates a prediction: the only callable that produces logits is
the native DiT forward.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import pika_geometry as G
import pika_packing as packing

VIDEO_ROW_WIDTH = 96   # 24 latent channels * patch (1, 2, 2)
AUDIO_ROW_WIDTH = 32   # audio latent channels
ADALN_MODALITY_NUM = 3

#: The native forward's complete supported-keyword set, copied verbatim from
#: ``NPU_transformer_before124.py::_FORWARD_SUPPORTED_KWARGS``. Used to prove the
#: adapter cannot emit a key the model rejects.
NATIVE_SUPPORTED_KWARGS = frozenset(
    {
        "x",
        "audio_x",
        "img_position_ids",
        "unique_timesteps",
        "inverse_indices",
        "update_mask",
        "update_audio_mask",
        "token_tags",
        "skip_mask_out_condition",
        "prompt_embeds",
        "img_pos_info",
        "audio_pos_info",
        "text_pos_info",
        "img_pos_for_infer_output_info",
        "packed_seq_params",
        "refiner_packed_seq_params",
        "video_token_layout",
        "rope_table",
    }
)

#: Keys this adapter always emits. ``rope_table`` and ``update_audio_mask`` are
#: optional in the native forward (it builds the table on NPU when absent).
NATIVE_EMITTED_KWARGS = frozenset(
    {
        "x",
        "audio_x",
        "img_position_ids",
        "unique_timesteps",
        "inverse_indices",
        "update_mask",
        "token_tags",
        "skip_mask_out_condition",
        "prompt_embeds",
        "img_pos_info",
        "audio_pos_info",
        "text_pos_info",
        "img_pos_for_infer_output_info",
        "packed_seq_params",
        "refiner_packed_seq_params",
        "video_token_layout",
    }
)


class NativeAdapterError(RuntimeError):
    """The native contract cannot be satisfied by the current document."""


# --------------------------------------------------------------------- the plan
@dataclass
class NativeRequestPlan:
    """Pure-Python description of one native denoise request.

    Holds only indices and scalars so it can be validated without torch; the
    tensors are materialised by :meth:`to_kwargs`.
    """

    seq_len: int
    text_len: int
    video_indices: list[int]      # condition video rows first, then target video
    audio_indices: list[int]
    text_indices: list[int]
    condition_video_rows: int
    inverse_indices: list[int]    # full-sequence index into unique_timesteps
    unique_timesteps: list[float]
    position_ids: list[tuple[float, float, float]]
    token_tags: list[int]
    latent_grid: tuple[int, int, int]  # (num_latent_frames, latent_height, latent_width)

    @property
    def num_video_rows(self) -> int:
        return len(self.video_indices)

    @property
    def num_audio_rows(self) -> int:
        return len(self.audio_indices)

    @property
    def target_video_rows(self) -> int:
        return self.num_video_rows - self.condition_video_rows

    @property
    def video_row_start(self) -> int:
        """First target-video row: text + condition video + audio precede it."""
        return self.text_len + self.condition_video_rows + self.num_audio_rows

    @property
    def used_len(self) -> int:
        return self.seq_len

    def update_mask(self) -> list[bool]:
        """``True`` for rows the sampler owns; ``False`` for condition rows.

        Length is ``num_video_rows`` because the native forward gathers video
        logits at ``img_pos`` and then multiplies by this mask elementwise.
        """
        return [False] * self.condition_video_rows + [True] * self.target_video_rows

    def validate(self) -> None:
        if self.seq_len <= 0:
            raise NativeAdapterError("empty packed sequence")
        covered = sorted(self.text_indices + self.video_indices + self.audio_indices)
        if covered != list(range(self.seq_len)):
            raise NativeAdapterError("text/video/audio indices must partition the packed sequence")
        if len(self.inverse_indices) != self.seq_len:
            raise NativeAdapterError(
                f"inverse_indices must cover all {self.seq_len} rows, got {len(self.inverse_indices)}"
            )
        if len(self.token_tags) != self.seq_len:
            raise NativeAdapterError("token_tags must cover all rows")
        if len(self.position_ids) != self.seq_len:
            raise NativeAdapterError("img_position_ids must cover all rows")
        if any(index >= len(self.unique_timesteps) for index in self.inverse_indices):
            raise NativeAdapterError("inverse_indices points past the unique timestep table")
        frames, height, width = self.latent_grid
        rpf = (height // G.PATCH_SIZE[1]) * (width // G.PATCH_SIZE[2])
        if self.target_video_rows != frames * rpf:
            raise NativeAdapterError(
                f"target video rows {self.target_video_rows} != {frames} frames * {rpf} rows/frame"
            )
        if self.condition_video_rows % rpf:
            raise NativeAdapterError("condition video rows are not a whole number of latent frames")
        for tag in self.token_tags:
            if tag not in (G.VIDEO_TAG, G.TEXT_TAG, G.AUDIO_TAG):
                raise NativeAdapterError(f"unexpected token tag {tag}")


def plan_native_request(
    layout: packing.PackedLayout,
    *,
    video_timestep: float,
    audio_timestep: float,
    condition_video_timestep: float,
    condition_audio_timestep: float = 1.0,
) -> NativeRequestPlan:
    """Translate a packed layout into the native request plan."""
    unique, inverse = packing.build_row_timesteps(
        layout,
        video_timestep=video_timestep,
        audio_timestep=audio_timestep,
        condition_video_timestep=condition_video_timestep,
        condition_audio_timestep=condition_audio_timestep,
    )
    grid = layout.geometry
    plan = NativeRequestPlan(
        seq_len=layout.sequence_length,
        text_len=len(layout.text_indices),
        video_indices=list(layout.video_indices),
        audio_indices=list(layout.audio_indices),
        text_indices=list(layout.text_indices),
        condition_video_rows=int(layout.num_condition_video_rows),
        inverse_indices=list(inverse),
        unique_timesteps=list(unique),
        position_ids=list(layout.position_ids),
        token_tags=list(layout.token_tags),
        latent_grid=(
            int(grid["num_latent_frames"]),
            int(grid["latent_height"]),
            int(grid["latent_width"]),
        ),
    )
    plan.validate()
    return plan


def plan_from_native_packed(
    packed: Mapping[str, Any],
    *,
    unique_timesteps: Sequence[float],
    inverse_indices: Sequence[int],
) -> NativeRequestPlan:
    """Build the plan from the NATIVE ``minimax_h3_packed_sequence`` result.

    This is the authoritative path. ``pika_packing`` reproduces the layout from
    the diffusers builder, but the native emitter lives in
    ``packed_sequence.py`` (not in the pinned snapshots), so if its row order
    differs the ported order would be wrong. Feeding the native dict here means
    the adapter uses whatever the real producer emits, and the two can be
    compared row-for-row instead of assumed equal.

    Expected ``packed`` keys (v0.30 ``MiniMaxH3DenoiseBranch``):
    ``seq_len``, ``img_pos``, ``audio_pos``, ``text_pos``, ``update_mask``,
    ``cu_seqlens``, ``img_position_ids``, ``token_tags``, and either
    ``latent_grid``/``video_row_start`` or ``video_spans``.
    """
    required = ("seq_len", "img_pos", "audio_pos", "text_pos", "update_mask", "img_position_ids", "token_tags")
    missing = [key for key in required if key not in packed]
    if missing:
        raise NativeAdapterError(
            f"native packed dict is missing {missing}; a native emitter result is required here"
        )
    video_indices = _to_list(packed["img_pos"])
    audio_indices = _to_list(packed["audio_pos"])
    text_indices = _to_list(packed["text_pos"])
    update_mask = [bool(v) for v in _to_list(packed["update_mask"])]
    if len(update_mask) != len(video_indices):
        raise NativeAdapterError(
            f"update_mask length {len(update_mask)} != img_pos length {len(video_indices)}"
        )
    condition_rows = update_mask.index(True) if True in update_mask else len(update_mask)
    if any(update_mask[condition_rows:]):
        pass  # trailing True is fine; only the condition prefix is pinned False
    elif condition_rows != len(update_mask) and any(m is False for m in update_mask[condition_rows:]):
        raise NativeAdapterError("update_mask marks condition rows after target rows; native expects a prefix")

    grid = _latent_grid_from_packed(packed)
    plan = NativeRequestPlan(
        seq_len=int(packed["seq_len"]),
        text_len=len(text_indices),
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
        condition_video_rows=condition_rows,
        inverse_indices=[int(v) for v in _to_list(inverse_indices)],
        unique_timesteps=[float(v) for v in _to_list(unique_timesteps)],
        position_ids=[tuple(float(x) for x in row) for row in _to_list(packed["img_position_ids"])],
        token_tags=[int(v) for v in _to_list(packed["token_tags"])],
        latent_grid=grid,
    )
    plan.validate()
    return plan


def _to_list(value: Any) -> list[Any]:
    if hasattr(value, "tolist"):
        out = value.tolist()
        return out if isinstance(out, list) else [out]
    if hasattr(value, "view"):
        return list(value.view(-1).tolist())
    return list(value)


def _latent_grid_from_packed(packed: Mapping[str, Any]) -> tuple[int, int, int]:
    if "latent_grid" in packed:
        grid = _to_list(packed["latent_grid"])
        return (int(grid[0]), int(grid[1]), int(grid[2]))
    spans = packed.get("video_spans")
    if spans:
        for span in reversed(list(spans)):
            if str(span.get("role", "")) == "target":
                grid = _to_list(span["latent_grid"])
                return (int(grid[0]), int(grid[1]), int(grid[2]))
        grid = _to_list(spans[-1]["latent_grid"])
        return (int(grid[0]), int(grid[1]), int(grid[2]))
    raise NativeAdapterError(
        "native packed dict has neither latent_grid nor video_spans; cannot determine the target video grid"
    )


def compare_ported_and_native_plan(ported: NativeRequestPlan, native: NativeRequestPlan) -> dict[str, Any]:
    """Diff the ported (diffusers-derived) plan against the native emitter's.

    Returns a report instead of raising: a mismatch is information about the
    unported ``packed_sequence.py``, not necessarily a bug in the port.
    """
    differences = []
    for name in ("seq_len", "text_len", "condition_video_rows", "video_indices",
                 "audio_indices", "text_indices", "token_tags", "latent_grid"):
        left, right = getattr(ported, name), getattr(native, name)
        if left != right:
            differences.append({"field": name, "ported": left, "native": right})
    position_mismatch = sum(
        1 for a, b in zip(ported.position_ids, native.position_ids) if tuple(a) != tuple(b)
    )
    return {
        "order_agrees": not differences and position_mismatch == 0,
        "field_differences": differences,
        "rows_with_different_position_ids": position_mismatch,
        "advice": (
            "orders agree: the ported layout can stand in locally"
            if not differences and position_mismatch == 0
            else "orders differ: bind the native packed dict (plan_from_native_packed) rather than the port"
        ),
    }


# ---------------------------------------------------------------- tensor binder
def _make_video_token_layout(
    plan: NativeRequestPlan, factory: Callable[..., Any] | None
) -> Any:
    """Build the native ``VideoTokenLayout``.

    Upstream uses the ``video_spans`` form when the producer supplies spans and
    the ``prefix_len`` + ``latent_grid`` form otherwise. The Pika layout has one
    target video span after a fixed prefix, so the second form applies exactly.
    """
    if factory is None:
        try:
            from vllm_omni.diffusion.attention.backends.abstract import VideoTokenLayout  # noqa: PLC0415
        except ImportError as error:  # pragma: no cover - staging only
            raise NativeAdapterError(
                "vllm_omni is not importable, so VideoTokenLayout cannot be constructed. "
                "Pass video_token_layout_factory=... explicitly when binding off-host."
            ) from error
        factory = VideoTokenLayout
    return factory(
        prefix_len=int(plan.video_row_start),
        latent_grid=tuple(int(dim) for dim in plan.latent_grid),
    )


def to_native_kwargs(
    plan: NativeRequestPlan,
    *,
    video_rows: Any,
    audio_rows: Any,
    prompt_embeds: Any,
    torch_module: Any,
    device: Any = None,
    dtype: Any = None,
    video_token_layout_factory: Callable[..., Any] | None = None,
    rope_table: Any = None,
) -> dict[str, Any]:
    """Materialise the exact kwargs ``MiniMaxH3DiTModel.forward`` accepts.

    ``video_rows`` is ``[1, plan.num_video_rows, 96]`` and ``audio_rows`` is
    ``[1, plan.num_audio_rows, 32]`` in *compact* order; they are scattered into
    the native ``[1, S, W]`` buffers at ``img_pos`` / ``audio_pos``.
    """
    torch = torch_module
    seq_len = plan.seq_len
    device = device if device is not None else video_rows.device
    dtype = dtype if dtype is not None else torch.float32

    if tuple(int(v) for v in video_rows.shape) != (1, plan.num_video_rows, VIDEO_ROW_WIDTH):
        raise NativeAdapterError(
            f"video_rows must be [1, {plan.num_video_rows}, {VIDEO_ROW_WIDTH}], got "
            f"{tuple(int(v) for v in video_rows.shape)}"
        )
    if tuple(int(v) for v in audio_rows.shape) != (1, plan.num_audio_rows, AUDIO_ROW_WIDTH):
        raise NativeAdapterError(
            f"audio_rows must be [1, {plan.num_audio_rows}, {AUDIO_ROW_WIDTH}], got "
            f"{tuple(int(v) for v in audio_rows.shape)}"
        )

    # Native buffers are length-S with rows scattered at the position vectors.
    x = torch.zeros((1, seq_len, VIDEO_ROW_WIDTH), dtype=dtype, device=device)
    audio_x = torch.zeros((1, seq_len, AUDIO_ROW_WIDTH), dtype=dtype, device=device)
    video_index = torch.tensor(plan.video_indices, dtype=torch.long, device=device)
    audio_index = torch.tensor(plan.audio_indices, dtype=torch.long, device=device)
    x[0].index_copy_(0, video_index, video_rows[0].to(dtype))
    audio_x[0].index_copy_(0, audio_index, audio_rows[0].to(dtype))

    kwargs = {
        "x": x,
        "audio_x": audio_x,
        "img_position_ids": torch.tensor(plan.position_ids, dtype=torch.float64, device=device)[None],
        "unique_timesteps": torch.tensor(plan.unique_timesteps, dtype=torch.float32, device=device),
        "inverse_indices": torch.tensor(plan.inverse_indices, dtype=torch.long, device=device),
        "update_mask": torch.tensor(plan.update_mask(), dtype=torch.bool, device=device),
        "token_tags": torch.tensor(plan.token_tags, dtype=torch.long, device=device),
        "skip_mask_out_condition": False,
        "prompt_embeds": prompt_embeds.to(dtype),
        "img_pos_info": {"position_ids": video_index},
        "audio_pos_info": {"position_ids": audio_index},
        "text_pos_info": {"position_ids": torch.tensor(plan.text_indices, dtype=torch.long, device=device)},
        "img_pos_for_infer_output_info": {"position_ids": video_index},
        "packed_seq_params": {
            "cu_seqlens_q": torch.tensor([0, plan.used_len], dtype=torch.int32, device=device),
            "max_seqlen_q": plan.used_len,
            "num_requests": 1,
        },
        "refiner_packed_seq_params": {
            "cu_seqlens_q": torch.tensor([0, plan.text_len, plan.text_len], dtype=torch.int32, device=device),
            "max_seqlen_q": plan.text_len,
        },
        "video_token_layout": _make_video_token_layout(plan, video_token_layout_factory),
    }
    if rope_table is not None:
        kwargs["rope_table"] = rope_table
    unexpected = sorted(set(kwargs) - NATIVE_SUPPORTED_KWARGS)
    if unexpected:
        raise NativeAdapterError(f"adapter emitted kwargs the native forward rejects: {unexpected}")
    return kwargs


# ------------------------------------------------------------------- the callback
class NativeOmniPackedCallback:
    """Bind the Pika six-step loop to a real native ``MiniMaxH3DiTModel``.

    Used as ``generator_fn`` for ``pika_tensor_runtime.sample_fl2va``. It holds
    the layout and conditioning fixed, so only the per-step tensors and the
    timestep pair change — matching ``MiniMaxH3DenoiseBranch``'s static/dynamic
    split.
    """

    def __init__(
        self,
        model: Callable[..., Sequence[Any]],
        *,
        layout: packing.PackedLayout,
        prompt_embeds: Any,
        torch_module: Any = None,
        device: Any = None,
        input_dtype: Any = None,
        video_token_layout_factory: Callable[..., Any] | None = None,
        rope_table: Any = None,
        condition_video_rows: Any = None,
        keyframe_noise_aug: float = G.KEYFRAME_NOISE_AUG,
    ) -> None:
        if torch_module is None:
            try:
                import torch as torch_module  # noqa: PLC0415
            except ImportError as error:  # pragma: no cover
                raise NativeAdapterError(
                    "torch is required to bind the native packed callback; this host cannot execute it"
                ) from error
        self.torch = torch_module
        self.model = model
        self.layout = layout
        self.prompt_embeds = prompt_embeds
        self.device = device if device is not None else prompt_embeds.device
        self.input_dtype = input_dtype if input_dtype is not None else torch_module.float32
        self.video_token_layout_factory = video_token_layout_factory
        self.rope_table = rope_table
        # Condition (keyframe) rows are packed once per request and reused every
        # step; they are inputs, not predictions, so the sampler never sees them.
        self.condition_video_rows = condition_video_rows
        n_cond = int(layout.num_condition_video_rows)
        if n_cond and condition_video_rows is None:
            raise NativeAdapterError(
                f"layout reserves {n_cond} condition video rows but condition_video_rows was not supplied; "
                "build them with prepare_fl2va_document (pika_model_runtime)"
            )
        if condition_video_rows is not None and int(condition_video_rows.shape[1]) != n_cond:
            raise NativeAdapterError(
                f"condition_video_rows has {int(condition_video_rows.shape[1])} rows but the layout "
                f"reserves {n_cond}"
            )
        self.keyframe_noise_aug = float(keyframe_noise_aug)
        if int(prompt_embeds.shape[0]) != len(layout.text_indices):
            raise NativeAdapterError(
                f"prompt_embeds has {int(prompt_embeds.shape[0])} rows but the layout reserves "
                f"{len(layout.text_indices)} text rows"
            )
        self.calls = 0
        self.last_plan: NativeRequestPlan | None = None
        self.last_logit_shapes: tuple[tuple[int, ...], tuple[int, ...]] | None = None

    def __call__(
        self,
        *,
        noisy_image_or_video: Any,
        noisy_audio: Any,
        timestep: Any,
        audio_timestep: Any,
        **_: Any,
    ) -> tuple[Any, Any]:
        torch = self.torch
        sigma_video = _scalar(timestep)
        sigma_audio = _scalar(audio_timestep)
        t_video = 1.0 - sigma_video
        t_audio = 1.0 - sigma_audio
        # Anchor rows are pinned at max(t_video, 0.999); the native forward takes
        # clean times, so the floor is applied here, once.
        plan = plan_native_request(
            self.layout,
            video_timestep=t_video,
            audio_timestep=t_audio,
            condition_video_timestep=max(t_video, self.keyframe_noise_aug),
            condition_audio_timestep=1.0,
        )
        self.last_plan = plan

        video_rows = packing.video_external_to_rows(noisy_image_or_video.to(torch.float32), G.PATCH_SIZE)
        audio_rows = packing.audio_external_to_rows(noisy_audio.to(torch.float32))
        if plan.condition_video_rows:
            # Condition rows come first in img_pos order, matching the native
            # gather-then-mask contract.
            video_rows = torch.cat(
                [self.condition_video_rows.to(video_rows.dtype).to(video_rows.device), video_rows], dim=1
            )

        kwargs = to_native_kwargs(
            plan,
            video_rows=video_rows,
            audio_rows=audio_rows,
            prompt_embeds=self.prompt_embeds,
            torch_module=torch,
            device=self.device,
            dtype=self.input_dtype,
            video_token_layout_factory=self.video_token_layout_factory,
            rope_table=self.rope_table,
        )
        outputs = self.model(**kwargs)
        if not isinstance(outputs, (tuple, list)) or len(outputs) != 2:
            raise NativeAdapterError(
                f"native forward must return (video_logits, audio_logits), got {type(outputs).__name__}"
            )
        video_logits, audio_logits = outputs
        self.calls += 1
        self.last_logit_shapes = (
            tuple(int(v) for v in video_logits.shape),
            tuple(int(v) for v in audio_logits.shape),
        )
        if self.last_logit_shapes[0][0] != plan.num_video_rows:
            raise NativeAdapterError(
                f"video logits have {self.last_logit_shapes[0][0]} rows, expected {plan.num_video_rows} "
                "(the native forward gathers at img_pos_for_infer_output_info)"
            )
        if self.last_logit_shapes[1][0] != plan.num_audio_rows:
            raise NativeAdapterError(
                f"audio logits have {self.last_logit_shapes[1][0]} rows, expected {plan.num_audio_rows}"
            )
        if not torch.isfinite(video_logits.to(torch.float32)).all():
            raise NativeAdapterError("native forward produced non-finite video velocity")

        # Condition rows ride along; only the target rows are predictions.
        velocity_video = video_logits[plan.condition_video_rows :]
        velocity_audio = audio_logits
        x0_video_rows = packing.video_external_to_rows(noisy_image_or_video.to(torch.float32), G.PATCH_SIZE)
        x0_video_rows = x0_video_rows + sigma_video * velocity_video.to(torch.float32)
        video_x0 = packing.video_rows_to_external(
            x0_video_rows,
            plan.latent_grid[0],
            plan.latent_grid[1],
            plan.latent_grid[2],
            G.PATCH_SIZE,
        ).to(noisy_image_or_video.dtype)
        x0_audio_rows = packing.audio_external_to_rows(noisy_audio.to(torch.float32))
        x0_audio_rows = x0_audio_rows + sigma_audio * velocity_audio.to(torch.float32)
        audio_x0 = packing.audio_rows_to_external(x0_audio_rows, plan.num_audio_rows).to(noisy_audio.dtype)
        return video_x0, audio_x0

    def describe(self) -> dict[str, Any]:
        return {
            "adapter": "native vLLM-Omni MiniMaxH3DiTModel packed forward",
            "native_kwargs": sorted(NATIVE_EMITTED_KWARGS),
            "optional_kwargs": sorted(NATIVE_SUPPORTED_KWARGS - NATIVE_EMITTED_KWARGS),
            "row_widths": {"video": VIDEO_ROW_WIDTH, "audio": AUDIO_ROW_WIDTH},
            "buffers": "x/audio_x are [1, S, width] with rows scattered at img_pos/audio_pos",
            "update_mask": "len = num_video_rows; False marks condition rows",
            "calls": self.calls,
        }


def _scalar(value: Any) -> float:
    if not hasattr(value, "shape"):
        return float(value)
    return float(value.reshape(-1)[0])


# ----------------------------------------------------------------- contract report
def native_contract_table() -> list[dict[str, str]]:
    """One row per native keyword: name, shape and how the adapter fills it."""
    return [
        {"kwarg": "x", "shape": "[1, S, 96]", "source": "video rows scattered at img_pos"},
        {"kwarg": "audio_x", "shape": "[1, S, 32]", "source": "audio rows scattered at audio_pos"},
        {"kwarg": "img_position_ids", "shape": "[1, S, 3]", "source": "pika_packing rotary grid (t,h,w)"},
        {"kwarg": "unique_timesteps", "shape": "[K]", "source": "build_row_timesteps unique values"},
        {"kwarg": "inverse_indices", "shape": "[S]", "source": "build_row_timesteps per-row index"},
        {"kwarg": "update_mask", "shape": "[num_video_rows]", "source": "False for condition rows"},
        {"kwarg": "token_tags", "shape": "[S]", "source": "video 0 / text 1 / audio 2"},
        {"kwarg": "skip_mask_out_condition", "shape": "bool", "source": "False (mask, do not skip)"},
        {"kwarg": "prompt_embeds", "shape": "[text_len, 5120]", "source": "Qwen3-VL layer-50 hidden"},
        {"kwarg": "img_pos_info", "shape": "dict(position_ids[num_video_rows])", "source": "video row indices"},
        {"kwarg": "audio_pos_info", "shape": "dict(position_ids[num_audio_rows])", "source": "audio row indices"},
        {"kwarg": "text_pos_info", "shape": "dict(position_ids[text_len])", "source": "text row indices"},
        {"kwarg": "img_pos_for_infer_output_info", "shape": "dict(position_ids[num_video_rows])", "source": "same as img_pos"},
        {"kwarg": "packed_seq_params", "shape": "cu_seqlens_q[2], max_seqlen_q, num_requests", "source": "[0, S], S, 1"},
        {"kwarg": "refiner_packed_seq_params", "shape": "cu_seqlens_q[3], max_seqlen_q", "source": "[0, text_len, text_len], text_len"},
        {"kwarg": "video_token_layout", "shape": "VideoTokenLayout", "source": "prefix_len=video_row_start, latent_grid=(F,H,W)"},
        {"kwarg": "rope_table", "shape": "optional", "source": "omitted -> native builds it on NPU"},
        {"kwarg": "update_audio_mask", "shape": "optional [num_audio_rows]", "source": "omitted -> native uses all ones"},
    ]


# ------------------------------------------------------------------ Ref2VA
REF2VA_REQUIREMENTS = {
    "layout_builder": (
        "build_ref2va_packed_sequence — the Ref2VA form of the layout. It is NOT "
        "build_packed_sequence with extra flags: it places reference video rows and "
        "reference audio anchor rows into the condition segments, and it fills "
        "packed['audio_update_mask'] so those anchors are excluded from the sampler. "
        "Its source was not among the pinned files read here, so it is not guessed."
    ),
    "trunk": "transformer_ref weights, not transformer; different checkpoint than FL2VA",
    "numerics_policy": "fp32_conditioning_v1, not FL2VA's bf16_conditioning_v1",
    "base_identity": "the Ref2VA base tree identity was explicitly NOT claimed (gate G2 open for Ref2VA)",
    "row_budget": (
        "packed_token_count(reference_video_rows=..., reference_audio_rows=...) extends the "
        "condition budget beyond keyframes; the native forward reads audio_update_mask to "
        "keep reference-audio rows out of the sampler"
    ),
}


class Ref2VANotWired(NotImplementedError):
    """Raised instead of approximating the Ref2VA layout."""


def require_ref2va_support(partition: str) -> None:
    """Fail closed for Ref2VA with the exact missing pieces, rather than guessing."""
    if str(partition).lower() != "ref2va":
        return
    details = "\n".join(f"  - {name}: {text}" for name, text in REF2VA_REQUIREMENTS.items())
    raise Ref2VANotWired(
        "Ref2VA is a distinct scope from FL2VA and is not wired here. Missing:\n"
        f"{details}\n"
        "FL2VA remains the only executable partition in this directory."
    )


def missing_protocol() -> list[str]:
    """What still stands between this adapter and a real end-to-end run."""
    return [
        "torch + torch_npu on the 910A host (absent on the Mac that wrote this)",
        "vllm_omni importable for VideoTokenLayout and the native DiT class",
        "real MiniMax-H3 trunk weights at the pinned revision, resident in the isolated env",
        "Pika FL2VA adapter merged into the trunk in the decided dtype (open gate G1)",
        "Qwen3-VL 32B text encoder producing layer-50 hidden states [text_len, 5120]",
        "tokenizer + fl2va vision-span token_tags overrides for keyframe rows",
        "VAE decode for pixels and audio (not needed for a latent-only fit check)",
        "Ref2VA separately: transformer_ref trunk + build_ref2va_packed_sequence + audio_update_mask anchors",
        "TP2+USP4 plan for the single packed document (open gate G3): native forward is single-rank-shaped",
    ]


if __name__ == "__main__":
    import json

    print(json.dumps({"contract": native_contract_table(), "missing": missing_protocol()}, indent=2))