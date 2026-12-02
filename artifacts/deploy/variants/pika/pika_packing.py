#!/usr/bin/env python3
"""Faithful port of the pinned upstream packed-sequence layout.

Two upstream files matter and both are reproduced here:

* ``pika_h3/core/packing.py`` — the external<->row converters.
* ``diffusers/modular_pipelines/minimax_h3/before_denoise.py`` @ ``3a2f35d4`` —
  ``build_packed_sequence`` and ``build_row_timesteps``, which ``packing.py``
  merely re-exports. That file is the actual source of packed truth; porting
  only ``packing.py`` would have left the layout undefined.

Layout (t2va / fl2va)::

    [ text | keyframe condition rows | target audio rows | target video rows ]

Rotary grid, float64, ``(t, h, w)`` per row:

* text rows sit on the time axis at their row index, so text length shifts the
  whole media clock;
* video rows use a non-uniform temporal grid of ``5/3 * (1, 4, 4, 4, 4)`` per
  latent frame and an aspect-normalized spatial grid scaled by 32;
* audio rows carry no height, share the video clock (one unit per latent), and
  are pinned to the two extremes of the width grid.

Row timesteps reduce to the transformer's ``(unique_timesteps, per-row index)``
pair; text rows inherit the video timestep.

Pure stdlib for the layout maths so it is testable without torch; the tensor
converters accept torch or numpy because they only use reshape/permute.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Any, Sequence

import pika_geometry as G

_ROPE_FRAME_RESCALE = 5.0 / 3.0
_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_ROPE_SPATIAL_SCALE = 32
NUM_ACTIVATION_ROWS = None  # documented reminder: layout is over rows, not pixels


class PackingError(ValueError):
    """A layout request or tensor shape cannot be packed as the release does."""


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


# --------------------------------------------------------------------------- sums
def _pairwise_sum(values: Sequence[float]) -> float:
    """NumPy-compatible pairwise summation (``pairwise_sum_DOUBLE``).

    The reference computes the ``"last"`` keyframe anchor with ``np.sum`` over a
    float64 span series. A plain left-to-right sum differs in the last ulp from
    16 latent frames upwards, and the upstream comment calls that difference out
    explicitly, so the order is reproduced rather than approximated.
    """
    n = len(values)
    if n == 0:
        return 0.0
    if n < 8:
        result = 0.0
        for value in values:
            result += value
        return result
    if n <= 128:
        acc = list(values[:8])
        index = 8
        while index + 8 <= n:
            for offset in range(8):
                acc[offset] += values[index + offset]
            index += 8
        result = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
        while index < n:
            result += values[index]
            index += 1
        return result
    split = n // 2
    split -= split % 8
    return _pairwise_sum(values[:split]) + _pairwise_sum(values[split:])


# ------------------------------------------------------------------- rotary grid
def spatial_position_grid(dim: int, patch: int, sqrt_area: float) -> list[float]:
    """One aspect-normalized spatial rotary axis: ``dim // patch`` coords in ``[0, 32)``."""
    ratio = dim / sqrt_area
    start = (1.0 - ratio) / 2.0
    num = dim // patch
    # Reproduce numpy.linspace(start, start + ratio, num, endpoint=False) bit for
    # bit: it forms ``delta = stop - start`` (which is not exactly ``ratio`` once
    # ``start`` is non-zero), then ``step = delta / num``, then ``start + i*step``.
    # Computing ``(i * ratio) / num`` instead differs in the last few ulps.
    stop = start + ratio
    delta = stop - start
    step = delta / num
    return [(start + index * step) * _ROPE_SPATIAL_SCALE for index in range(num)]


def temporal_position_grid(num_latent_frames: int, origin: float) -> list[float]:
    """Rotary time of each latent frame; spacing ``5/3 * (1, 4, 4, 4, 4)``."""
    spans = [_ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[index % 5] for index in range(num_latent_frames)]
    # Upstream is ``origin + cat([0, spans[:-1].cumsum(0)])``: the running sum
    # accumulates the SPANS from zero and the origin is added to each result.
    # Accumulating onto the origin instead differs in the last ulp.
    origin = float(origin)
    positions = [origin + 0.0]
    running = 0.0
    for span in spans[:-1]:
        running += span
        positions.append(origin + running)
    return positions


def frame_position_grid(
    latent_height: int, latent_width: int, patch_h: int, patch_w: int, *, publisher_sqrt: bool = False,
) -> tuple[list[tuple[float, float]], list[float]]:
    """``(h, w)`` rotary coordinates of one latent frame, plus the width axis used."""
    area = latent_height * latent_width
    # Diffusers uses np.sqrt. The historical power expression can be off by
    # one ulp. Opt in only in the source-verified CPU path; keep older callers
    # numerically unchanged until their own precision gates are checked.
    sqrt_area = math.sqrt(area) if publisher_sqrt else area ** 0.5
    height_grid = spatial_position_grid(latent_height, patch_h, sqrt_area)
    width_grid = spatial_position_grid(latent_width, patch_w, sqrt_area)
    grid = [(h, w) for h in height_grid for w in width_grid]
    return grid, width_grid


# ----------------------------------------------------------------------- layout
@dataclass
class PackedLayout:
    """One packed document. Mirrors upstream ``PackedLayout`` plus the fp64 grid."""

    position_ids: list[tuple[float, float, float]]
    token_tags: list[int]
    video_indices: list[int]
    audio_indices: list[int]
    text_indices: list[int]
    num_condition_video_rows: int
    num_condition_audio_rows: int
    num_text_tokens: int
    geometry: dict[str, int] = field(default_factory=dict)

    @property
    def sequence_length(self) -> int:
        return len(self.position_ids)

    def row_roles(self) -> list[str]:
        """Role of every row, useful for receipts and for assembling timesteps."""
        roles = ["unknown"] * self.sequence_length
        for index in self.text_indices:
            roles[index] = "text"
        for offset, index in enumerate(self.video_indices):
            roles[index] = "condition_video" if offset < self.num_condition_video_rows else "target_video"
        for offset, index in enumerate(self.audio_indices):
            roles[index] = "condition_audio" if offset < self.num_condition_audio_rows else "target_audio"
        return roles

    def role_index_map(self) -> dict[str, list[int]]:
        """role -> packed row indices, for the bridge's ``role_indices`` seam."""
        mapping: dict[str, list[int]] = {
            "text": [],
            "condition_video": [],
            "condition_audio": [],
            "target_video": [],
            "target_audio": [],
        }
        for role, index in zip(self.row_roles(), range(self.sequence_length)):
            mapping[role].append(index)
        return mapping

    def validate(self) -> None:
        """Fail closed on any internal inconsistency."""
        if self.sequence_length == 0:
            raise PackingError("packed layout is empty")
        if not (len(self.token_tags) == len(self.video_indices) + len(self.audio_indices) + len(self.text_indices) == self.sequence_length):
            raise PackingError("row counts disagree with the token tag vector")
        covered = set(self.text_indices) | set(self.video_indices) | set(self.audio_indices)
        if covered != set(range(self.sequence_length)):
            raise PackingError("row indices do not cover the sequence exactly once")
        if len(covered) != self.sequence_length:
            raise PackingError("a row was assigned to more than one modality")
        if self.num_condition_video_rows > len(self.video_indices):
            raise PackingError("more condition video rows than video rows")
        if self.num_condition_audio_rows > len(self.audio_indices):
            raise PackingError("more condition audio rows than audio rows")
        for value in self.position_ids:
            if not all(isinstance(v, float) for v in value):
                raise PackingError("position ids must be float64-compatible floats")
        expected_video_tag = G.VIDEO_TAG
        expected_audio_tag = G.AUDIO_TAG
        for index in self.video_indices:
            if self.token_tags[index] != expected_video_tag:
                raise PackingError("video rows must carry the video tag")
        for index in self.audio_indices:
            if self.token_tags[index] != expected_audio_tag:
                raise PackingError("audio rows must carry the audio tag")


def build_packed_sequence(
    text_token_tags: Sequence[int],
    *,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    keyframe_anchors: Sequence[str] = (),
    patch_size: tuple[int, int, int] = G.PATCH_SIZE,
    audio_channels: int = G.AUDIO_CHANNELS,
    audio_tag: int = G.AUDIO_TAG,
    video_tag: int = G.VIDEO_TAG,
    publisher_sqrt: bool = False,
) -> PackedLayout:
    """Port of ``MiniMaxH3PrepareLayoutStep.build_packed_sequence``.

    ``publisher_sqrt`` opts into the publisher's FP64 square-root arithmetic
    for the bounded CPU regression; the existing callers keep their old grid.
    """
    _, patch_h, patch_w = patch_size
    rpf = (latent_height // patch_h) * (latent_width // patch_w)
    num_text_tokens = len(text_token_tags)
    num_condition_rows = len(keyframe_anchors) * rpf
    num_audio_rows = num_audio_latents * audio_channels
    num_video_rows = num_latent_frames * rpf
    sequence_length = num_text_tokens + num_condition_rows + num_audio_rows + num_video_rows
    if sequence_length <= 0:
        raise PackingError("packed sequence would be empty")

    condition_start = num_text_tokens
    audio_start = condition_start + num_condition_rows
    video_start = audio_start + num_audio_rows

    positions: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(sequence_length)]
    for index in range(num_text_tokens):
        positions[index][0] = float(index)

    frame_grid, width_grid = frame_position_grid(
        latent_height, latent_width, patch_h, patch_w, publisher_sqrt=publisher_sqrt,
    )

    for block, anchor in enumerate(keyframe_anchors):
        if anchor == "first":
            anchor_time = float(num_text_tokens)
        elif anchor == "last":
            spans = [_ROPE_FRAME_RESCALE] * num_latent_frames
            for offset in range(len(_ROPE_FRAMES_PER_LATENT)):
                for index in range(offset, num_latent_frames, len(_ROPE_FRAMES_PER_LATENT)):
                    spans[index] *= _ROPE_FRAMES_PER_LATENT[offset]
            anchor_time = float(num_text_tokens) + _pairwise_sum(spans) - _ROPE_FRAME_RESCALE
        else:
            raise PackingError(f"A keyframe anchor must be 'first' or 'last', got {anchor!r}.")
        start = condition_start + block * rpf
        for offset in range(rpf):
            row = positions[start + offset]
            row[0] = anchor_time
            row[1], row[2] = frame_grid[offset]

    # Audio rows: channel-major, share the video clock, pinned to the width extremes.
    first_width = width_grid[0]
    last_width = width_grid[-1]
    for row_index in range(num_audio_rows):
        latent_index = row_index % num_audio_latents
        channel = row_index // num_audio_latents
        row = positions[audio_start + row_index]
        row[0] = float(num_text_tokens) + latent_index
        row[1] = 0.0
        row[2] = first_width if channel == 0 else last_width

    # Target video rows.
    frame_times = temporal_position_grid(num_latent_frames, float(num_text_tokens))
    for frame in range(num_latent_frames):
        for offset in range(rpf):
            row = positions[video_start + frame * rpf + offset]
            row[0] = frame_times[frame]
            row[1], row[2] = frame_grid[offset]

    video_indices = list(range(condition_start, audio_start)) + list(range(video_start, sequence_length))
    audio_indices = list(range(audio_start, video_start))
    text_indices = list(range(num_text_tokens))

    token_tags = [0] * sequence_length
    for index, tag in zip(text_indices, text_token_tags):
        token_tags[index] = int(tag)
    for index in audio_indices:
        token_tags[index] = int(audio_tag)
    for index in video_indices:
        token_tags[index] = int(video_tag)

    layout = PackedLayout(
        position_ids=[(row[0], row[1], row[2]) for row in positions],
        token_tags=token_tags,
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
        num_condition_video_rows=num_condition_rows,
        num_condition_audio_rows=0,
        num_text_tokens=num_text_tokens,
        geometry={
            "num_latent_frames": int(num_latent_frames),
            "latent_height": int(latent_height),
            "latent_width": int(latent_width),
            "num_audio_latents": int(num_audio_latents),
            "rows_per_frame": int(rpf),
            "num_audio_rows": int(num_audio_rows),
            "num_video_rows": int(num_video_rows),
        },
    )
    layout.validate()
    return layout


def build_row_timesteps(
    layout: PackedLayout,
    *,
    video_timestep: float,
    audio_timestep: float,
    condition_video_timestep: float,
    condition_audio_timestep: float = 1.0,
) -> tuple[list[float], list[int]]:
    """Port of ``MiniMaxH3SetTimestepsStep.build_row_timesteps``.

    Returns ``(unique_timesteps_sorted, per_row_index)``. Values are reduced to
    float32 first because upstream builds a float32 tensor before ``torch.unique``.
    """
    sequence_length = layout.sequence_length
    row_values = [_f32(video_timestep)] * sequence_length
    for index in layout.video_indices[: layout.num_condition_video_rows]:
        row_values[index] = _f32(condition_video_timestep)
    for index in layout.audio_indices[layout.num_condition_audio_rows :]:
        row_values[index] = _f32(audio_timestep)
    for index in layout.audio_indices[: layout.num_condition_audio_rows]:
        row_values[index] = _f32(condition_audio_timestep)
    unique = sorted(set(row_values))
    index_of = {value: position for position, value in enumerate(unique)}
    return unique, [index_of[value] for value in row_values]


# ---------------------------------------------------------------- converters
def _permute(tensor: Any, dims: Sequence[int]) -> Any:
    permute = getattr(tensor, "permute", None)
    if permute is not None:
        return permute(*dims)
    transpose = getattr(tensor, "transpose", None)
    if transpose is None:
        raise PackingError(f"{type(tensor).__name__} supports neither permute nor transpose")
    return transpose(tuple(dims))


def _shape(tensor: Any) -> tuple[int, ...]:
    shape = getattr(tensor, "shape", None)
    if shape is None:
        raise PackingError(f"{type(tensor).__name__} has no shape")
    return tuple(int(v) for v in shape)


def video_external_to_rows(video: Any, patch_size: tuple[int, int, int] = G.PATCH_SIZE) -> Any:
    """``[B, F, C, H, W]`` -> ``[B, rows, C*pt*ph*pw]``, frame-major then row-major."""
    patch_t, patch_h, patch_w = patch_size
    b, f, c, h, w = _shape(video)
    if f % patch_t or h % patch_h or w % patch_w:
        raise PackingError(f"latents {_shape(video)} are not divisible by patch {patch_size}")
    # External latents are [B, F, C, H, W]; patchify wants [B, C, F, H, W].
    channels_first = _permute(video, (0, 2, 1, 3, 4))
    x = channels_first.reshape(b, c, f // patch_t, patch_t, h // patch_h, patch_h, w // patch_w, patch_w)
    x = _permute(x, (0, 2, 4, 6, 1, 3, 5, 7))
    return x.reshape(b, -1, c * patch_t * patch_h * patch_w)


def video_rows_to_external(rows: Any, num_frames: int, latent_height: int, latent_width: int,
                           patch_size: tuple[int, int, int] = G.PATCH_SIZE) -> Any:
    """Inverse of :func:`video_external_to_rows`."""
    patch_t, patch_h, patch_w = patch_size
    b = _shape(rows)[0]
    c = _shape(rows)[-1] // (patch_t * patch_h * patch_w)
    x = rows.reshape(b, num_frames // patch_t, latent_height // patch_h, latent_width // patch_w, c, patch_t, patch_h, patch_w)
    x = _permute(x, (0, 4, 1, 5, 2, 6, 3, 7)).reshape(b, c, num_frames, latent_height, latent_width)
    return _permute(x, (0, 2, 1, 3, 4))


def audio_external_to_rows(audio: Any) -> Any:
    """``[B, T, 64]`` -> ``[B, 2*T, 32]`` channel-major (all left rows, then all right)."""
    b, t, d = _shape(audio)
    if d != G.AUDIO_EXTERNAL_DIM:
        raise PackingError(f"audio external dim must be {G.AUDIO_EXTERNAL_DIM}, got {d}")
    x = audio.reshape(b, t, G.AUDIO_CHANNELS, G.AUDIO_LATENT_CHANNELS)
    return _permute(x, (0, 2, 1, 3)).reshape(b, G.AUDIO_CHANNELS * t, G.AUDIO_LATENT_CHANNELS)


def audio_rows_to_external(rows: Any, num_latents: int) -> Any:
    b = _shape(rows)[0]
    x = rows.reshape(b, G.AUDIO_CHANNELS, num_latents, G.AUDIO_LATENT_CHANNELS)
    return _permute(x, (0, 2, 1, 3)).reshape(b, num_latents, G.AUDIO_EXTERNAL_DIM)


def video_storage_to_external(latents: Any) -> Any:
    """Artifact layout ``[24, F, H, W]`` -> external ``[F, 24, H, W]``."""
    if len(_shape(latents)) != 4 or _shape(latents)[0] != G.VIDEO_LATENT_CHANNELS:
        raise PackingError(f"expected video latents [24, F, H, W], got {_shape(latents)}")
    return _permute(latents, (1, 0, 2, 3))


def video_external_to_storage(latents: Any) -> Any:
    return _permute(latents, (1, 0, 2, 3))


def audio_storage_to_external(latents: Any) -> Any:
    """Artifact layout ``[2, 32, T]`` -> external ``[T, 64]``."""
    shape = _shape(latents)
    if len(shape) != 3 or shape[0] != G.AUDIO_CHANNELS or shape[1] != G.AUDIO_LATENT_CHANNELS:
        raise PackingError(f"expected audio latents [2, 32, T], got {shape}")
    return _permute(latents, (2, 0, 1)).reshape(shape[-1], G.AUDIO_EXTERNAL_DIM)


def audio_external_to_storage(latents: Any) -> Any:
    t = _shape(latents)[0]
    return _permute(latents.reshape(t, G.AUDIO_CHANNELS, G.AUDIO_LATENT_CHANNELS), (1, 2, 0))


def to_torch(layout: PackedLayout, torch_module: Any = None, *, device: Any = None) -> dict[str, Any]:
    """Materialise the layout as the tensors the transformer consumes."""
    if torch_module is None:
        import torch as torch_module  # noqa: PLC0415
    return {
        "position_ids": torch_module.tensor(layout.position_ids, dtype=torch_module.float64, device=device),
        "token_tags": torch_module.tensor(layout.token_tags, dtype=torch_module.long, device=device),
        "video_indices": torch_module.tensor(layout.video_indices, dtype=torch_module.long, device=device),
        "audio_indices": torch_module.tensor(layout.audio_indices, dtype=torch_module.long, device=device),
        "text_indices": torch_module.tensor(layout.text_indices, dtype=torch_module.long, device=device),
        "num_condition_video_rows": layout.num_condition_video_rows,
        "num_condition_audio_rows": layout.num_condition_audio_rows,
        "num_text_tokens": layout.num_text_tokens,
    }


if __name__ == "__main__":
    layout = build_packed_sequence([1] * 8, num_latent_frames=4, latent_height=6, latent_width=8, num_audio_latents=5)
    print(f"seq={layout.sequence_length} video={len(layout.video_indices)} audio={len(layout.audio_indices)}")
    unique, inverse = build_row_timesteps(layout, video_timestep=0.5, audio_timestep=0.25, condition_video_timestep=0.999)
    print(f"unique_t={unique} inverse_len={len(inverse)}")