#!/usr/bin/env python3
"""Isolated HyperFlow H3 Flash FL2VA 14B / 6-evaluation FP16 candidate contract.

This module is a *source-only* port skeleton for the pinned HyperFlow release.
It owns the parts that can be validated without a GPU, a runtime, or the real
weights, and it fails closed on everything else:

* architecture contract of ``HyperFlowH3FlashTransformer3DModel`` transcribed
  from the pinned ``fl2va_bf16/config.json`` (pruned blocks, low-rank linears,
  compressed AdaLN, dual-time endpoint embedding);
* the genuine **dual-time** sampling table from the pinned upstream sampler
  (``schedule.py``): the published raw sigma grids, the per-modality shift, and
  ``r_i = 1 - sigma_{i+1}`` as the endpoint of each step;
* FP32-exception-preserving FP16 dtype policy plus a staging inventory gate;
* rank-local TP8 weight partitioning with **no runtime CPU weight offload**.

Deliberately NOT implemented here (reported as remaining adaptation in README):

* the NPU/CUDA kernels (attention, INT8/fp8, VSA) - NVIDIA-only in upstream;
* a concrete diffusion pipeline / service wiring;
* a verified per-tensor dtype inventory of the real shards (the staging gate
  requires the operator to supply one instead of trusting this file).

Standard library only, so the contract and its tests run anywhere.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Pinned provenance. Every constant below is transcribed from this revision.
# ---------------------------------------------------------------------------
REPO = "VideoRebirthAI/hyperflow-h3-flash"
REVISION = "6834923e1a9ca4d15a2349a622b6677bea1404cb"
PARTITION = "fl2va_bf16"
CONFIG_PATH = f"{PARTITION}/config.json"
TRANSFORMER_SOURCE = f"{PARTITION}/hyperflow_h3_flash_transformer.py"
#: Authoritative sampler source for the grids, the shift and the ``(t, r)`` rule.
UPSTREAM_REPO = "Video-Rebirth/hyperflow-h3-flash"
UPSTREAM_REVISION = "dc67ea77de7795a570a41f98dc97e48f66a5828b"
UPSTREAM_SCHEDULE = f"src/hyperflow_h3_flash/schedule.py@{UPSTREAM_REVISION[:12]}"
UPSTREAM_BLOCKS = f"src/hyperflow_h3_flash/blocks.py@{UPSTREAM_REVISION[:12]}"
#: Prospective service alias; not registered in any gateway by this module.
PROSPECTIVE_ALIAS = "hyperflow-h3-flash-fl2va-6"
LICENSE = "minimax-h3-community-license-agreement"

#: From the official base ``FL2VA/model_index.json``:
#: ``_minimax_h3.sigma_shift_scales = {"video": 12.0, "audio": 3.0}``.
VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
#: ``MINIMAX_H3_ADALN_MODALITY_NUM`` in the locally retained H3 transformer.
ADALN_MODALITY_NUM = 3
#: ``RANK_MULTIPLE`` in the pinned ``transformer.py``: ranks pad to multiples of 64.
LOWRANK_PAD_MULTIPLE = 64
#: ``FF_CHUNK_TOKENS`` in the pinned ``transformer.py``: activation chunking, not weight offload.
FF_CHUNK_TOKENS = 16384
#: Only these three grids exist upstream (``schedule.SIGMA_GRIDS``).
DEFAULT_EVALUATIONS = 6
SUPPORTED_EVALUATIONS = (4, 6, 8)
#: HyperFlow is released for CFG-free sampling; a second forward would be a
#: different model than the one published.
GUIDANCE_SCALE = 1.0


class ContractError(ValueError):
    """Raised whenever the checkpoint, schedule or plan violates the contract."""


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HyperFlowArch:
    """``HyperFlowH3FlashTransformer3DModel`` shape contract, FL2VA partition."""

    hidden_size: int = 5376
    num_layers: int = 50
    num_refiner_layers: int = 2
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    ffn_dim: int = 14336
    in_channels: int = 24
    audio_in_channels: int = 32
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 5120
    freq_dim: int = 256
    time_embed_hidden_dim: int = 5376
    time_embed_dim: int = 16
    rope_freq_dim: int = 16
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5
    hyperflow_gate: float = 0.25
    dropped_blocks: tuple[int, ...] = (6, 21, 22)
    #: Verbatim from the pinned config; only these modules are factorised.
    lowrank_ranks: tuple[tuple[str, int], ...] = ()

    # -- derived quantities -------------------------------------------------
    @property
    def inner_attention_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @property
    def executed_blocks(self) -> tuple[int, ...]:
        dropped = set(self.dropped_blocks)
        return tuple(i for i in range(self.num_layers) if i not in dropped)

    @property
    def adaln_modulation_dim(self) -> int:
        """Output width of one AdaLN projection: 6 modulation vectors."""
        return 6 * self.hidden_size

    @property
    def adaln_out_features(self) -> int:
        """Base-H3 ``adaln_out_features`` == modalities * 6 * hidden."""
        return ADALN_MODALITY_NUM * self.adaln_modulation_dim

    @property
    def modulations_per_timestep(self) -> int:
        """Rows ``adaln_proj`` must emit for one ``(t, r)`` pair."""
        return ADALN_MODALITY_NUM * 6

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if self.adaln_out_features != 96768:
            raise ContractError(
                f"adaln_out_features {self.adaln_out_features} != base H3 96768 "
                f"({ADALN_MODALITY_NUM} modalities x 6 vectors x {self.hidden_size})"
            )
        if self.inner_attention_dim != 7168:
            raise ContractError(f"heads*head_dim {self.inner_attention_dim} != 7168")
        if self.inner_attention_dim % self.num_attention_heads:
            raise ContractError("attention inner dim must divide by heads")
        if not 0 < self.num_refiner_layers <= self.num_layers:
            raise ContractError("num_refiner_layers out of range")
        dropped = tuple(self.dropped_blocks)
        if len(set(dropped)) != len(dropped):
            raise ContractError(f"duplicate dropped block ids {dropped}")
        for index in dropped:
            if not 0 <= index < self.num_layers:
                raise ContractError(f"dropped block {index} outside 0..{self.num_layers - 1}")
        if len(dropped) >= self.num_layers:
            raise ContractError("all blocks dropped")
        if not 0.0 <= self.hyperflow_gate <= 1.0:
            raise ContractError("hyperflow_gate must be a convex mix weight in [0, 1]")
        if self.time_embed_dim != 16:
            # The release replaces the dense 2688-wide base AdaLN input with a
            # 16-wide dual-time embedding; anything else is a different model.
            raise ContractError(
                f"time_embed_dim {self.time_embed_dim} != pinned compressed width 16"
            )
        seen: set[str] = set()
        for name, rank in self.lowrank_ranks:
            if name in seen:
                raise ContractError(f"duplicate low-rank module {name}")
            seen.add(name)
            block = _block_index_of(name)
            if block is None:
                raise ContractError(f"low-rank module {name} is not inside transformer_blocks")
            if block in dropped:
                raise ContractError(f"low-rank module {name} lives in dropped block {block}")
            if int(rank) < 1:
                raise ContractError(f"low-rank rank for {name} must be >= 1")

    # -- low-rank plan ------------------------------------------------------
    def module_geometry(self, name: str) -> tuple[int, int]:
        """Return ``(in_features, out_features)`` for a supported linear name."""
        block = _block_index_of(name)
        if block is None:
            raise ContractError(f"{name}: not a transformer-block linear")
        if block in self.dropped_blocks:
            raise ContractError(f"{name}: block {block} is dropped and has no weights")
        suffix = name.split(f"transformer_blocks.{block}.", 1)[1]
        attention = self.inner_attention_dim
        if suffix in {"attn.to_q", "attn.to_k", "attn.to_v"}:
            return self.hidden_size, attention
        if suffix == "attn.to_out.0":
            return attention, self.hidden_size
        if suffix == "ff.net.0.proj":
            return self.hidden_size, 2 * self.ffn_dim
        if suffix == "ff.net.2":
            return 2 * self.ffn_dim // 2, self.hidden_size
        raise ContractError(f"{name}: unsupported low-rank target {suffix!r}")

    @staticmethod
    def pad_rank(rank: int, multiple: int = LOWRANK_PAD_MULTIPLE) -> int:
        if rank < 1:
            raise ContractError("rank must be >= 1")
        return int(math.ceil(rank / multiple) * multiple)

    def lowrank_plan(self) -> tuple[dict[str, object], ...]:
        """Factor plan per module: the checkpoint's shape and the runtime-padded shape.

        Upstream stores this release at the **unpadded** ranks written in
        ``config.json`` (``transformer.py``: *"Ranks are zero-padded to multiples of
        64, in the checkpoint or at load"*); ``pad_lowrank_ranks`` pads in memory.
        """
        plan = []
        for name, rank in self.lowrank_ranks:
            in_features, out_features = self.module_geometry(name)
            padded = self.pad_rank(rank)
            if padded > min(in_features, out_features):
                raise ContractError(f"{name}: padded rank {padded} exceeds min geometry")
            plan.append(
                {
                    "module": name,
                    "rank": int(rank),
                    "padded_rank": padded,
                    "in_features": in_features,
                    "out_features": out_features,
                    # what the released shards must contain (unpadded)
                    "checkpoint_down_shape": (int(rank), in_features),
                    "checkpoint_up_shape": (out_features, int(rank)),
                    # what the runtime allocates after pad_lowrank_ranks
                    "runtime_down_shape": (padded, in_features),
                    "runtime_up_shape": (out_features, padded),
                    "dense_replaced_shape": (out_features, in_features),
                }
            )
        return tuple(plan)


def _block_index_of(name: str) -> int | None:
    match = re.match(r"transformer_blocks\.(\d+)\.", name)
    return int(match.group(1)) if match else None


#: Verbatim ``lowrank_ranks`` from the pinned ``fl2va_bf16/config.json``.
PINNED_LOWRANK_RANKS: tuple[tuple[str, int], ...] = (
    ("transformer_blocks.1.attn.to_k", 670),
    ("transformer_blocks.1.attn.to_out.0", 1731),
    ("transformer_blocks.1.attn.to_q", 743),
    ("transformer_blocks.1.attn.to_v", 836),
    ("transformer_blocks.1.ff.net.0.proj", 1642),
    ("transformer_blocks.1.ff.net.2", 2450),
    ("transformer_blocks.10.attn.to_k", 273),
    ("transformer_blocks.10.attn.to_out.0", 388),
    ("transformer_blocks.10.attn.to_q", 265),
    ("transformer_blocks.10.attn.to_v", 448),
    ("transformer_blocks.10.ff.net.0.proj", 335),
    ("transformer_blocks.10.ff.net.2", 1478),
    ("transformer_blocks.11.attn.to_k", 256),
    ("transformer_blocks.11.attn.to_out.0", 410),
    ("transformer_blocks.11.attn.to_q", 264),
    ("transformer_blocks.11.attn.to_v", 445),
    ("transformer_blocks.11.ff.net.0.proj", 361),
    ("transformer_blocks.11.ff.net.2", 456),
    ("transformer_blocks.12.attn.to_k", 145),
    ("transformer_blocks.12.attn.to_out.0", 201),
    ("transformer_blocks.12.attn.to_q", 155),
    ("transformer_blocks.12.attn.to_v", 300),
    ("transformer_blocks.12.ff.net.0.proj", 210),
    ("transformer_blocks.12.ff.net.2", 1082),
    ("transformer_blocks.13.attn.to_k", 559),
    ("transformer_blocks.13.attn.to_out.0", 696),
    ("transformer_blocks.13.attn.to_q", 565),
    ("transformer_blocks.13.attn.to_v", 790),
    ("transformer_blocks.13.ff.net.0.proj", 734),
    ("transformer_blocks.13.ff.net.2", 2),
    ("transformer_blocks.14.attn.to_k", 238),
    ("transformer_blocks.14.attn.to_out.0", 357),
    ("transformer_blocks.14.attn.to_q", 258),
    ("transformer_blocks.14.attn.to_v", 438),
    ("transformer_blocks.14.ff.net.0.proj", 315),
    ("transformer_blocks.14.ff.net.2", 1566),
    ("transformer_blocks.15.attn.to_k", 248),
    ("transformer_blocks.15.attn.to_out.0", 394),
    ("transformer_blocks.15.attn.to_q", 261),
    ("transformer_blocks.15.attn.to_v", 431),
    ("transformer_blocks.15.ff.net.0.proj", 315),
    ("transformer_blocks.15.ff.net.2", 1539),
    ("transformer_blocks.16.attn.to_k", 451),
    ("transformer_blocks.16.attn.to_out.0", 711),
    ("transformer_blocks.16.attn.to_q", 460),
    ("transformer_blocks.16.attn.to_v", 694),
    ("transformer_blocks.16.ff.net.0.proj", 652),
    ("transformer_blocks.16.ff.net.2", 2287),
    ("transformer_blocks.17.attn.to_k", 242),
    ("transformer_blocks.17.attn.to_out.0", 413),
    ("transformer_blocks.17.attn.to_q", 261),
    ("transformer_blocks.17.attn.to_v", 443),
    ("transformer_blocks.17.ff.net.0.proj", 334),
    ("transformer_blocks.17.ff.net.2", 1489),
    ("transformer_blocks.18.attn.to_k", 210),
    ("transformer_blocks.18.attn.to_out.0", 440),
    ("transformer_blocks.18.attn.to_q", 238),
    ("transformer_blocks.18.attn.to_v", 433),
    ("transformer_blocks.18.ff.net.0.proj", 390),
    ("transformer_blocks.18.ff.net.2", 1417),
    ("transformer_blocks.2.attn.to_k", 1551),
    ("transformer_blocks.2.attn.to_out.0", 2092),
    ("transformer_blocks.2.attn.to_q", 1587),
    ("transformer_blocks.2.attn.to_v", 1615),
    ("transformer_blocks.2.ff.net.0.proj", 3137),
    ("transformer_blocks.20.attn.to_k", 814),
    ("transformer_blocks.20.attn.to_out.0", 1209),
    ("transformer_blocks.20.attn.to_q", 831),
    ("transformer_blocks.20.attn.to_v", 1093),
    ("transformer_blocks.20.ff.net.0.proj", 1300),
    ("transformer_blocks.20.ff.net.2", 3061),
    ("transformer_blocks.23.attn.to_k", 70),
    ("transformer_blocks.23.attn.to_out.0", 267),
    ("transformer_blocks.23.attn.to_q", 102),
    ("transformer_blocks.23.attn.to_v", 241),
    ("transformer_blocks.23.ff.net.0.proj", 232),
    ("transformer_blocks.23.ff.net.2", 1121),
    ("transformer_blocks.4.attn.to_k", 182),
    ("transformer_blocks.4.attn.to_out.0", 255),
    ("transformer_blocks.4.attn.to_q", 170),
    ("transformer_blocks.4.attn.to_v", 280),
    ("transformer_blocks.4.ff.net.0.proj", 333),
    ("transformer_blocks.4.ff.net.2", 815),
    ("transformer_blocks.49.ff.net.2", 2932),
    ("transformer_blocks.7.attn.to_k", 186),
    ("transformer_blocks.7.attn.to_out.0", 315),
    ("transformer_blocks.7.attn.to_q", 197),
    ("transformer_blocks.7.attn.to_v", 330),
    ("transformer_blocks.7.ff.net.0.proj", 265),
    ("transformer_blocks.7.ff.net.2", 843),
    ("transformer_blocks.8.attn.to_k", 129),
    ("transformer_blocks.8.attn.to_out.0", 224),
    ("transformer_blocks.8.attn.to_q", 136),
    ("transformer_blocks.8.attn.to_v", 255),
    ("transformer_blocks.8.ff.net.0.proj", 209),
    ("transformer_blocks.8.ff.net.2", 1120),
    ("transformer_blocks.9.attn.to_k", 132),
    ("transformer_blocks.9.attn.to_out.0", 270),
    ("transformer_blocks.9.attn.to_q", 146),
    ("transformer_blocks.9.attn.to_v", 260),
    ("transformer_blocks.9.ff.net.0.proj", 185),
    ("transformer_blocks.9.ff.net.2", 1121),
)

PINNED_ARCH = HyperFlowArch(lowrank_ranks=PINNED_LOWRANK_RANKS)


# ---------------------------------------------------------------------------
# Dual-time conditioning + schedule (pinned upstream sampler, not reconstructed)
# ---------------------------------------------------------------------------
#: Raw **unshifted** sigma grids, verbatim from ``schedule.SIGMA_GRIDS``.
#: Each has ``steps + 1`` knots and needs ``steps`` model evaluations.
RAW_SIGMA_GRIDS: dict[int, tuple[float, ...]] = {
    4: (1.0, 0.681872, 0.205019, 0.036496, 0.0),
    6: (1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0),
    8: (1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0),
}


def f32(value: float) -> float:
    """Round to IEEE-754 binary32, matching the float32 tensors upstream samples with."""
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def shift_sigmas(grid: Sequence[float], shift: float) -> tuple[float, ...]:
    """``shift * s / (1 + (shift - 1) * s)`` evaluated in float32, as upstream.

    Upstream applies this to the **published raw grid** (``blocks.py``:
    ``shift_sigmas(grid, VIDEO_SHIFT)`` / ``AUDIO_SHIFT``); it is not applied to a
    uniform ladder, and this module no longer synthesises one.
    """
    if not math.isfinite(shift) or shift <= 0:
        raise ContractError("shift must be a positive finite number")
    out = []
    for value in grid:
        s = f32(value)
        numerator = f32(f32(shift) * s)
        denominator = f32(1.0 + f32(f32(shift - 1.0) * s))
        out.append(f32(numerator / denominator))
    return tuple(out)


def sigma_grid(evaluations: int | None = None) -> tuple[float, ...]:
    """The pinned raw grid for ``evaluations`` model evaluations."""
    steps = DEFAULT_EVALUATIONS if evaluations is None else int(evaluations)
    if steps not in RAW_SIGMA_GRIDS:
        raise ContractError(
            f"HyperFlow H3 Flash samples {sorted(RAW_SIGMA_GRIDS)} steps, got {steps}"
        )
    return RAW_SIGMA_GRIDS[steps]


@dataclass(frozen=True)
class DualTimePair:
    """One evaluation's conditioning pair, on MiniMax-H3's ``t = 1 - sigma`` axis.

    Upstream ``schedule.py``: *"HyperFlow H3 Flash also gives every row the endpoint
    ``r`` its step aims at, ``r_i = 1 - sigma_{i+1}``"*, and ``blocks.py`` computes
    ``video_r, audio_r = 1.0 - video_sigmas[1:], 1.0 - audio_sigmas[1:]``.
    """

    index: int
    video_t: float
    video_r: float
    audio_t: float
    audio_r: float
    video_sigma_cur: float
    video_sigma_next: float
    audio_sigma_cur: float
    audio_sigma_next: float

    @property
    def is_final(self) -> bool:
        return self.video_sigma_next == 0.0 and self.audio_sigma_next == 0.0


@dataclass(frozen=True)
class DualTimeSchedule:
    """The pinned grids for both modalities plus their per-step ``(t, r)`` pairs."""

    evaluations: int
    raw_grid: tuple[float, ...]
    video_sigmas: tuple[float, ...]
    audio_sigmas: tuple[float, ...]
    video_t: tuple[float, ...]
    audio_t: tuple[float, ...]
    video_r: tuple[float, ...]
    audio_r: tuple[float, ...]
    pairs: tuple[DualTimePair, ...]

    def __post_init__(self) -> None:
        n = self.evaluations
        if len(self.raw_grid) != n + 1:
            raise ContractError("raw grid must have steps+1 knots")
        for lad in (self.video_sigmas, self.audio_sigmas, self.video_t, self.audio_t):
            if len(lad) != n + 1:
                raise ContractError("every ladder must have steps+1 entries")
        for lad in (self.video_r, self.audio_r):
            if len(lad) != n:
                raise ContractError("endpoints are per evaluation, so steps entries")
        if len(self.pairs) != n:
            raise ContractError("need exactly one pair per evaluation")
        for i, pair in enumerate(self.pairs):
            if pair.index != i:
                raise ContractError("pair indices must be contiguous")

    def timestep_pairs(self) -> tuple[tuple[float, float], ...]:
        return tuple((pair.video_t, pair.video_r) for pair in self.pairs)


def dual_time_schedule(
    evaluations: int = DEFAULT_EVALUATIONS,
    video_shift: float = VIDEO_SHIFT,
    audio_shift: float = AUDIO_SHIFT,
) -> DualTimeSchedule:
    """The genuine dual-time plan: pinned grid, per-modality shift, endpoint = next knot."""
    grid = sigma_grid(evaluations)
    video_sigmas = shift_sigmas(grid, video_shift)
    audio_sigmas = shift_sigmas(grid, audio_shift)
    # ``t`` is the scheduler axis: upstream reads it back from the scheduler, which
    # holds ``t = 1 - sigma``; the endpoints are built as ``1 - sigma_{i+1}``.
    video_t = tuple(f32(1.0 - sigma) for sigma in video_sigmas)
    audio_t = tuple(f32(1.0 - sigma) for sigma in audio_sigmas)
    video_r = tuple(f32(1.0 - sigma) for sigma in video_sigmas[1:])
    audio_r = tuple(f32(1.0 - sigma) for sigma in audio_sigmas[1:])
    if video_t[0] != 0.0 or audio_t[0] != 0.0:
        raise ContractError("pinned grid must start at pure noise (t = 0)")
    if video_sigmas[0] != 1.0 or video_sigmas[-1] != 0.0:
        raise ContractError("pinned grid must run sigma 1 -> 0")
    for i in range(len(grid) - 1):
        # r_i == t_{i+1}: the endpoint of a step is the next knot, exactly.
        if video_r[i] != video_t[i + 1] or audio_r[i] != audio_t[i + 1]:
            raise ContractError(f"step {i}: endpoint must equal the next timestep")
        if video_r[i] == video_t[i]:
            raise ContractError(f"step {i}: video endpoint equals its current time")
    if video_r[-1] != 1.0 or audio_r[-1] != 1.0:
        raise ContractError("last endpoint must be the clean corner (t = 1)")
    pairs = tuple(
        DualTimePair(
            index=i,
            video_t=video_t[i],
            video_r=video_r[i],
            audio_t=audio_t[i],
            audio_r=audio_r[i],
            video_sigma_cur=video_sigmas[i],
            video_sigma_next=video_sigmas[i + 1],
            audio_sigma_cur=audio_sigmas[i],
            audio_sigma_next=audio_sigmas[i + 1],
        )
        for i in range(len(grid) - 1)
    )
    return DualTimeSchedule(
        evaluations=len(grid) - 1,
        raw_grid=grid,
        video_sigmas=video_sigmas,
        audio_sigmas=audio_sigmas,
        video_t=video_t,
        audio_t=audio_t,
        video_r=video_r,
        audio_r=audio_r,
        pairs=pairs,
    )


def endpoint_to_current_distance(schedule: DualTimeSchedule) -> tuple[float, ...]:
    """Sanity metric: how far each generated-row endpoint is from its current time."""
    return tuple(abs(pair.video_r - pair.video_t) for pair in schedule.pairs)


@dataclass(frozen=True)
class RowTimePlan:
    """One step's per-row ``(timestep, endpoint_timestep)`` plan.

    Mirrors ``schedule.build_row_time_pairs``: pairs are made unique **as pairs**
    (sorted), so step 0 keeps video and audio separate even though both sit at
    ``t = 0``.
    """

    step: int
    unique_t: tuple[float, ...]
    unique_r: tuple[float, ...]
    row_indices: tuple[int, ...]

    @property
    def num_pairs(self) -> int:
        return len(self.unique_t)


def build_row_time_pairs(
    *,
    video_indices: Sequence[int],
    audio_indices: Sequence[int],
    num_condition_video_rows: int,
    num_condition_audio_rows: int,
    num_text_tokens: int,
    video_time: tuple[float, float],
    audio_time: tuple[float, float],
    condition_video_timestep: float,
    condition_audio_timestep: float = 1.0,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[int, ...]]:
    """Pure-Python mirror of the pinned ``build_row_time_pairs``.

    Pin rule (verbatim from upstream): generated video rows step ``video_time``;
    text rows never reach an output head and follow video; generated audio rows step
    ``audio_time``; keyframe / image / video reference rows are held at
    ``condition_video_timestep`` with ``r == t``; reference audio rows are never
    noised (``t == r == 1``).
    """
    video = [int(i) for i in video_indices]
    audio = [int(i) for i in audio_indices]
    if len(set(video) & set(audio)):
        raise ContractError("video and audio row indices must be disjoint")
    if not 0 <= num_condition_video_rows <= len(video):
        raise ContractError("num_condition_video_rows out of range")
    if not 0 <= num_condition_audio_rows <= len(audio):
        raise ContractError("num_condition_audio_rows out of range")
    sequence_length = len(video) + len(audio) + int(num_text_tokens)
    pair: list[tuple[float, float]] = [video_time] * sequence_length
    for row in video[:num_condition_video_rows]:
        pair[row] = (condition_video_timestep, condition_video_timestep)
    for row in audio[num_condition_audio_rows:]:
        pair[row] = audio_time
    for row in audio[:num_condition_audio_rows]:
        pair[row] = (condition_audio_timestep, condition_audio_timestep)
    unique = sorted(set(pair))
    index_of = {value: pos for pos, value in enumerate(unique)}
    return (
        tuple(value[0] for value in unique),
        tuple(value[1] for value in unique),
        tuple(index_of[value] for value in pair),
    )


def plan_steps(
    *,
    evaluations: int = DEFAULT_EVALUATIONS,
    video_indices: Sequence[int],
    audio_indices: Sequence[int],
    num_condition_video_rows: int = 0,
    num_condition_audio_rows: int = 0,
    num_text_tokens: int = 0,
    keyframe_noise_aug: float = 0.0,
) -> tuple[RowTimePlan, ...]:
    """The full ``row_timestep_plan``: one ``(t, r, indices)`` triple per step."""
    schedule = dual_time_schedule(evaluations)
    plans = []
    for step, pair in enumerate(schedule.pairs):
        unique_t, unique_r, indices = build_row_time_pairs(
            video_indices=video_indices,
            audio_indices=audio_indices,
            num_condition_video_rows=num_condition_video_rows,
            num_condition_audio_rows=num_condition_audio_rows,
            num_text_tokens=num_text_tokens,
            video_time=(pair.video_t, pair.video_r),
            audio_time=(pair.audio_t, pair.audio_r),
            # ``blocks.py``: max(video timestep, components.keyframe_noise_aug)
            condition_video_timestep=max(pair.video_t, float(keyframe_noise_aug)),
        )
        plans.append(RowTimePlan(step, unique_t, unique_r, indices))
    return tuple(plans)


# ---------------------------------------------------------------------------
# RF Euler integrator (same algebra as the locally retained H3 scheduler)
# ---------------------------------------------------------------------------
def rf_v_to_x0(x_t: Sequence[float], v: Sequence[float], sigma_t: float) -> list[float]:
    """``x0 = x_t + sigma_t * v`` with ``sigma_t = 1 - cond_timestep``."""
    if len(x_t) != len(v):
        raise ContractError("x_t and v must have equal length")
    return [x + sigma_t * vi for x, vi in zip(x_t, v)]


def euler_eta0_step(
    x_t: Sequence[float], denoised: Sequence[float], sigma_cur: float, sigma_next: float
) -> list[float]:
    """``x_next = ratio*x + (1-ratio)*x0`` with ``ratio = sigma_next/sigma_cur``."""
    if len(x_t) != len(denoised):
        raise ContractError("x_t and denoised must have equal length")
    for value in (sigma_cur, sigma_next):
        if not math.isfinite(value) or value < 0.0:
            raise ContractError(f"invalid sigma {value}")
    if sigma_cur == 0.0:
        if sigma_next != 0.0:
            raise ContractError("sigma_next must be 0 when sigma_cur is 0")
        return list(x_t)
    ratio = sigma_next / sigma_cur
    return [ratio * x + (1.0 - ratio) * d for x, d in zip(x_t, denoised)]


def sample_dual_time(
    model_fn,
    video_latent: Sequence[float],
    audio_latent: Sequence[float],
    schedule: DualTimeSchedule,
) -> dict[str, object]:
    """Illustrate dual-time Euler algebra with Python lists and floats.

    This does not reproduce FP32 rounding or the two distinct sigma sources
    in Diffusers' `MiniMaxH3Scheduler.step`. For a bitwise CPU comparison of
    the packed six-step path, use `hyperflow_cpu_trajectory` instead.

    ``model_fn(*, video, audio, video_t, video_r, audio_t, audio_r)`` must return
    ``(video_velocity, audio_velocity)``. Passing ``r == t`` would silently turn
    this into ordinary single-time Euler sampling, so the schedule is asserted
    to carry distinct endpoints.
    """
    calls: list[dict[str, float]] = []
    video = list(video_latent)
    audio = list(audio_latent)
    for pair in schedule.pairs:
        if pair.video_r == pair.video_t:
            raise ContractError(
                "endpoint equals current time; this is ordinary Euler, not HyperFlow"
            )
        out = model_fn(
            video=video,
            audio=audio,
            video_t=pair.video_t,
            video_r=pair.video_r,
            audio_t=pair.audio_t,
            audio_r=pair.audio_r,
        )
        video_v, audio_v = out
        calls.append(
            {
                "index": pair.index,
                "video_t": pair.video_t,
                "video_r": pair.video_r,
                "audio_t": pair.audio_t,
                "audio_r": pair.audio_r,
            }
        )
        video = euler_eta0_step(
            video,
            rf_v_to_x0(video, video_v, pair.video_sigma_cur),
            pair.video_sigma_cur,
            pair.video_sigma_next,
        )
        audio = euler_eta0_step(
            audio,
            rf_v_to_x0(audio, audio_v, pair.audio_sigma_cur),
            pair.audio_sigma_cur,
            pair.audio_sigma_next,
        )
    return {"video": video, "audio": audio, "model_calls": calls}


# ---------------------------------------------------------------------------
# Dtype policy: BF16 storage -> FP16 execution, FP32 exceptions preserved
# ---------------------------------------------------------------------------
#: Authoritative FP32 policy of the pinned release: the base H3
#: ``_keep_in_fp32_modules`` substrings plus the two HyperFlow additions.
#: ``transformer.py``: *"Mixed-precision checkpoint: the two input patch
#: projections, the timestep MLP and the two output heads are float32 while
#: everything else (including the AdaLN projections) is bfloat16."* Entries are
#: matched as **substrings** of the parameter name, so ``proj_in``/``proj_out``
#: also cover the audio heads.
FP32_MODULE_SUBSTRINGS: tuple[str, ...] = (
    "proj_in",
    "audio_proj_in",
    "time_embedder",
    "proj_out",
    "audio_proj_out",
    "rope",
    "endpoint_time_embedder",
    "wscale",
)


@dataclass(frozen=True)
class DtypePolicy:
    """16-bit body to FP16, upstream FP32 islands preserved.

    The FP16 candidate changes the *storage* dtype of the 16-bit body only. It must
    not widen a float32 island down to 16 bits, and must not invent new ones: both
    directions fail closed.
    """

    storage_dtype: str = "BF16"
    compute_dtype: str = "F16"

    def is_fp32_exception(self, tensor_name: str) -> bool:
        return any(token in tensor_name for token in FP32_MODULE_SUBSTRINGS)

    def target_dtype(self, tensor_name: str, stored_dtype: str) -> str:
        stored = stored_dtype.upper()
        if stored not in {"BF16", "F16", "F32"}:
            raise ContractError(f"{tensor_name}: unsupported stored dtype {stored_dtype!r}")
        if self.is_fp32_exception(tensor_name):
            if stored != "F32":
                raise ContractError(
                    f"{tensor_name}: upstream keeps this module FP32 but shard stores {stored}"
                )
            return "F32"
        if stored == "F32":
            raise ContractError(
                f"{tensor_name}: shard stores FP32 but upstream declares it bf16; "
                "do not add FP32 islands of your own"
            )
        return "F16"

    def convert_map(self, inventory: Mapping[str, str]) -> dict[str, str]:
        """Return ``{name: target_dtype}`` and fail closed on any violation."""
        return {name: self.target_dtype(name, stored) for name, stored in inventory.items()}


# ---------------------------------------------------------------------------
# Staging guards over a real safetensors inventory
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GuardReport:
    tensors_seen: int
    fp16_tensors: int
    fp32_tensors: int
    dropped_blocks_verified: tuple[int, ...]
    lowrank_modules_verified: int
    dual_time_vectors_present: bool
    adaln_widths_ok: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "tensors_seen": self.tensors_seen,
            "fp16_tensors": self.fp16_tensors,
            "fp32_tensors": self.fp32_tensors,
            "dropped_blocks_verified": list(self.dropped_blocks_verified),
            "lowrank_modules_verified": self.lowrank_modules_verified,
            "dual_time_vectors_present": self.dual_time_vectors_present,
            "adaln_widths_ok": self.adaln_widths_ok,
        }


_REQUIRED_DUAL_TIME = ("endpoint_time_embedder",)


def check_inventory(
    arch: HyperFlowArch,
    shapes: Mapping[str, Sequence[int]],
    dtypes: Mapping[str, str],
    policy: DtypePolicy = DtypePolicy(),
) -> GuardReport:
    """Validate a real shard inventory against the pinned contract.

    ``shapes``/``dtypes`` come from the safetensors headers of the staged
    checkpoint. The gate refuses to run on a checkpoint that is not the pinned
    architecture (e.g. base H3, a dense export, or an INT8 repack).
    """
    if set(shapes) != set(dtypes):
        missing = set(shapes) ^ set(dtypes)
        raise ContractError(f"inventory keys disagree on {len(missing)} tensors")
    if not shapes:
        raise ContractError("empty inventory")

    names = set(shapes)
    for dropped in arch.dropped_blocks:
        for name in names:
            if name.startswith(f"transformer_blocks.{dropped}."):
                raise ContractError(f"dropped block {dropped} still ships weights ({name})")
    for index in range(arch.num_layers):
        if index in arch.dropped_blocks:
            continue
        prefix = f"transformer_blocks.{index}."
        adaln = prefix + "adaln_proj.linear.weight"
        if adaln in names:
            shape = tuple(shapes[adaln])
            if shape != (arch.adaln_out_features, arch.time_embed_dim):
                raise ContractError(
                    f"{adaln}: {shape} != {(arch.adaln_out_features, arch.time_embed_dim)}"
                )
        elif index in {0, arch.num_layers - 1}:
            raise ContractError(f"missing AdaLN projection for block {index}")

    dual = sorted(n for n in names if any(key in n for key in _REQUIRED_DUAL_TIME))
    if not dual:
        raise ContractError(
            "no endpoint_time_embedder tensors: this is base H3 single-time conditioning"
        )

    lowrank_verified = 0
    for entry in arch.lowrank_plan():
        name = str(entry["module"])
        dense = name + ".weight"
        down = name + ".down.weight"
        up = name + ".up.weight"
        if dense in names:
            raise ContractError(f"{name}: dense weight present, expected low-rank factors")
        if down not in names or up not in names:
            raise ContractError(f"{name}: missing low-rank factor tensors")
        # the released shards hold config.json's unpadded ranks; the runtime pads
        if tuple(shapes[down]) != tuple(entry["checkpoint_down_shape"]):
            raise ContractError(
                f"{down}: {tuple(shapes[down])} != {entry['checkpoint_down_shape']} "
                f"(runtime pads to {entry['runtime_down_shape']})"
            )
        if tuple(shapes[up]) != tuple(entry["checkpoint_up_shape"]):
            raise ContractError(
                f"{up}: {tuple(shapes[up])} != {entry['checkpoint_up_shape']} "
                f"(runtime pads to {entry['runtime_up_shape']})"
            )
        lowrank_verified += 1

    targets = policy.convert_map(dtypes)
    fp16 = sum(1 for value in targets.values() if value == "F16")
    fp32 = sum(1 for value in targets.values() if value == "F32")
    return GuardReport(
        tensors_seen=len(names),
        fp16_tensors=fp16,
        fp32_tensors=fp32,
        dropped_blocks_verified=tuple(arch.dropped_blocks),
        lowrank_modules_verified=lowrank_verified,
        dual_time_vectors_present=True,
        adaln_widths_ok=True,
    )


# ---------------------------------------------------------------------------
# Rank-local TP8 partition, no runtime CPU weight offload
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RankPlan:
    world_size: int
    rank: int
    tensors: int
    bytes_per_rank: int
    examples: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]
    cpu_weight_offload: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "world_size": self.world_size,
            "rank": self.rank,
            "tensors": self.tensors,
            "bytes_per_rank": self.bytes_per_rank,
            "cpu_weight_offload": self.cpu_weight_offload,
            "examples": [
                {"name": name, "local_shape": list(local), "global_shape": list(global_)}
                for name, local, global_ in self.examples
            ],
        }


def _linear_family(name: str) -> str:
    """``transformer_blocks.7.attn.to_q.weight`` -> ``attn.to_q``."""
    match = re.match(r"transformer_blocks\.\d+\.(.*)$", name)
    body = match.group(1) if match else name
    suffix = ".weight"
    return body[: -len(suffix)] if body.endswith(suffix) else body


def tp8_local_shape(name: str, global_shape: Sequence[int], world_size: int = 8) -> tuple[int, ...]:
    """Column/row-parallel split for the supported TP8 linear families."""
    if world_size < 1:
        raise ContractError("world_size must be >= 1")
    shape = tuple(int(v) for v in global_shape)
    if len(shape) != 2:
        # Norms, embeddings and scalars are replicated, not split.
        return shape
    out_features, in_features = shape
    suffix = _linear_family(name)
    # Output-sharded (colwise / packed-colwise): q/k/v, FFN gate+up, lowrank up.
    column_parallel = suffix in {"attn.to_q", "attn.to_k", "attn.to_v", "ff.net.0.proj"} or (
        suffix.endswith(".up")
    )
    # Input-sharded (rowwise): attention out, FFN down, lowrank down. Upstream shards
    # ``adaln_proj.linear`` ``rowwise_split_input`` over time_embed_dim ("sharding it
    # colwise would need an all-gather to rebuild that width").
    row_parallel = suffix in {"attn.to_out.0", "ff.net.2", "adaln_proj.linear"} or (
        suffix.endswith(".down")
    )
    if column_parallel or row_parallel:
        shard_dim = 0 if column_parallel else 1
    else:
        return shape
    if shape[shard_dim] % world_size:
        raise ContractError(f"{name}: {shape[shard_dim]} not divisible by TP{world_size}")
    local = list(shape)
    local[shard_dim] = shape[shard_dim] // world_size
    return tuple(local)


def rank_local_plan(
    arch: HyperFlowArch, world_size: int = 8, rank: int = 0, bytes_per_element: int = 2
) -> RankPlan:
    """Build one rank's resident slice. Weights stay on the accelerator."""
    if not 0 <= rank < world_size:
        raise ContractError(f"rank {rank} outside world_size {world_size}")
    entries: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    total = 0
    # Every non-dropped block: dense/factored projections; norms are out of scope.
    ranks = dict(arch.lowrank_ranks)
    lowrank_plan = {entry['module']: entry for entry in arch.lowrank_plan()}
    for index in arch.executed_blocks:
        prefix = f"transformer_blocks.{index}."
        dense_families = {
            "attn.to_q": (arch.inner_attention_dim, arch.hidden_size),
            "attn.to_k": (arch.inner_attention_dim, arch.hidden_size),
            "attn.to_v": (arch.inner_attention_dim, arch.hidden_size),
            "attn.to_out.0": (arch.hidden_size, arch.inner_attention_dim),
            "ff.net.0.proj": (2 * arch.ffn_dim, arch.hidden_size),
            "ff.net.2": (arch.hidden_size, arch.ffn_dim),
            "adaln_proj.linear": (arch.adaln_out_features, arch.time_embed_dim),
        }
        for family, shape in dense_families.items():
            name = prefix + family + ".weight"
            lowered = prefix + family
            if lowered in ranks:
                continue  # factorised below
            local = tp8_local_shape(name, shape, world_size)
            entries.append((name, local, shape))
            total += _prod(local) * bytes_per_element
        # Factoring attention-out only removes its dense weight, not the
        # independent Q/K/V/MLP/out factors in this block.
        for module_name, entry in lowrank_plan.items():
            if not module_name.startswith(prefix):
                continue
            for factor, shape in (
                ("down", entry["checkpoint_down_shape"]),
                ("up", entry["checkpoint_up_shape"]),
            ):
                name = f"{module_name}.{factor}.weight"
                local = tp8_local_shape(name, shape, world_size)
                entries.append((name, local, shape))
                total += _prod(local) * bytes_per_element
    return RankPlan(
        world_size=world_size,
        rank=rank,
        tensors=len(entries),
        bytes_per_rank=total,
        examples=tuple(entries[:6]),
        cpu_weight_offload=False,
    )


def _prod(values: Iterable[int]) -> int:
    product = 1
    for value in values:
        product *= int(value)
    return product


def check_rank_coverage(arch: HyperFlowArch, world_size: int = 8) -> dict[str, object]:
    """All ranks must rebuild every global weight exactly once (TP8 sum check)."""
    if arch.inner_attention_dim % world_size or arch.ffn_dim % world_size:
        raise ContractError("inner attention / ffn dims must divide by TP degree")
    per_rank = [rank_local_plan(arch, world_size, rank) for rank in range(world_size)]
    tensors = {plan.tensors for plan in per_rank}
    if len(tensors) != 1:
        raise ContractError(f"unbalanced tensor counts across TP{world_size}: {sorted(tensors)}")
    return {
        "world_size": world_size,
        # Scope guard: this accounting covers transformer-block linear and
        # low-rank weights only. Norms, token refiner, patch/audio projections,
        # time/endpoint embedders and the final islands are NOT partitioned yet,
        # so bytes_total is a floor, not the checkpoint size.
        "scope": "transformer_blocks linear + low-rank weights only; islands not partitioned",
        "tensors_per_rank": tensors.pop(),
        "bytes_per_rank": per_rank[0].bytes_per_rank,
        "bytes_total": per_rank[0].bytes_per_rank * world_size,
        "cpu_weight_offload": any(plan.cpu_weight_offload for plan in per_rank),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _load_inventory(path: str) -> tuple[dict[str, list[int]], dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    shapes = {name: list(value["shape"]) for name, value in payload.items()}
    dtypes = {name: value["dtype"] for name, value in payload.items()}
    return shapes, dtypes


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true", help="print schedule and TP8 plan")
    parser.add_argument("--verify-inventory", metavar="JSON", help="safetensors inventory to gate")
    parser.add_argument("--evaluations", type=int, default=DEFAULT_EVALUATIONS)
    args = parser.parse_args(argv)

    if args.plan:
        schedule = dual_time_schedule(args.evaluations)
        print(f"alias={PROSPECTIVE_ALIAS} repo={REPO}@{REVISION[:12]} partition={PARTITION}")
        print(f"schedule_source={UPSTREAM_REPO}@{UPSTREAM_REVISION[:12]}:{UPSTREAM_SCHEDULE}")
        print(f"evaluations={schedule.evaluations} guidance={GUIDANCE_SCALE} cfg_free=True")
        print(f"raw_grid={list(schedule.raw_grid)}")
        print(f"video_sigmas={[round(s, 6) for s in schedule.video_sigmas]}")
        print(f"audio_sigmas={[round(s, 6) for s in schedule.audio_sigmas]}")
        for pair in schedule.pairs:
            print(
                f"  eval {pair.index}: video(t={pair.video_t:.6f}, r={pair.video_r:.6f}) "
                f"audio(t={pair.audio_t:.6f}, r={pair.audio_r:.6f})"
            )
        coverage = check_rank_coverage(PINNED_ARCH)
        print(f"tp8={json.dumps(coverage, sort_keys=True)}")
        print(f"executed_blocks={len(PINNED_ARCH.executed_blocks)} "
              f"dropped={list(PINNED_ARCH.dropped_blocks)} "
              f"lowrank_modules={len(PINNED_ARCH.lowrank_ranks)}")

    if args.verify_inventory:
        shapes, dtypes = _load_inventory(args.verify_inventory)
        report = check_inventory(PINNED_ARCH, shapes, dtypes)
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
        digest = hashlib.sha256(
            json.dumps(shapes, sort_keys=True).encode("utf-8")
        ).hexdigest()
        print(f"inventory_shape_digest={digest}")

    if not (args.plan or args.verify_inventory):
        parser.print_help()
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())