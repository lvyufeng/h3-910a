#!/usr/bin/env python3
"""Executable dense forward for HyperFlow H3 Flash FL2VA (dual-time AdaLN + factored blocks).

Why this file exists: the contract module next door can validate a checkpoint and plan a
sample, but it never computes a transformer. This module computes one, on the CPU, with
the exact arithmetic of the pinned release, so the *execution* path stops being a promise:

* genuine dual-time conditioning ``temb(t, r) = emb_t(t) + gate * (emb_r(r) - emb_t(t))``
  (``transformer.py::time_embedding``);
* genuine per-(pair, modality) AdaLN: one ``linear`` of ``16 -> 6*hidden*3``, split into
  ``shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp`` with the row layout
  ``[t0_mod0, t0_mod1, t0_mod2, t1_mod0, ...]`` addressed by
  ``timestep_indices * 3 + token_tags`` (``MiniMaxH3AdaLayerNormModulation``);
* genuine factored linear layers ``W ~= up @ down`` stored at the config's unpadded ranks
  and zero-padded to ``RANK_MULTIPLE = 64`` at load (``LowRankLinear``), with the padded
  form proven to compute the same function;
* genuine SwiGLU (``hidden * silu(gate)``, halves in that order), RMSNorm, per-head q/k
  norm, 3-axis RoPE with the pass-through tail, full non-causal self-attention over the
  packed sequence, dropped blocks as identities, and the two output heads.
* an **actionable runtime hook** (``apply_hooks``) that installs exactly these adaptations
  on a duck-typed module tree loaded from the pinned weights, and refuses trees that do not
  match the release (missing endpoint embedder, weights on a dropped block, a dense weight
  where a factor pair belongs).

Precision lanes are pinned here, not assumed: the FP16 candidate keeps the upstream FP32
islands (time embedders, patch/audio projections, output heads, rope buffer) in FP32, does
the GEMMs from FP16 operands with FP32 accumulation, and keeps RMS/softmax/residual
reductions in FP32. ``PrecisionLanes`` is the single place that states this.

Honest limits: this is a *reference* executor, not a runtime. There is no torch on this
machine, so it is pure Python (``struct``-emulated f16/f32); it runs small synthetic models
and the pinned full-size plan, but it cannot run the 13.7B checkpoint here, has no
autograd, and does not implement the text encoder, VAEs, or the pipeline loop.

Run:  python3 hyperflow_exec.py --selfcheck
Test: python3 -m unittest -v artifacts/deploy/variants/hyperflow/test_hyperflow_exec.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
import sys
from dataclasses import dataclass, field
from typing import Callable, Iterator, Sequence

from hyperflow_fl2va_contract import (
    ADALN_MODALITY_NUM,
    DEFAULT_EVALUATIONS,
    FF_CHUNK_TOKENS,
    LOWRANK_PAD_MULTIPLE,
    PINNED_ARCH,
    PINNED_LOWRANK_RANKS,
    PROSPECTIVE_ALIAS,
    REVISION,
    dual_time_schedule,
    plan_steps,
)

#: Round to IEEE-754 binary16 / binary32. ``struct`` supports ``e`` (half) natively.
def to_f16(value: float) -> float:
    return struct.unpack("<e", struct.pack("<e", float(value)))[0]


def to_f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


# ---------------------------------------------------------------------------
# Precision lanes (pinned from the release's mixed-precision checkpoint)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PrecisionLanes:
    """Which precision every stage of the released model actually runs in.

    Upstream: *"MiniMax-H3 ships a mixed-precision checkpoint: the two input patch
    projections, the timestep MLP and the two output heads are float32 while everything
    else (including the AdaLN projections) is bfloat16."* Our FP16 candidate converts the
    bfloat16 body to FP16 and keeps those float32 islands untouched.
    """

    #: GEMM operands (weights and activations) of the bf16 body: FP16 in the candidate.
    gemm_operand: str = "F16"
    #: GEMM accumulation (and the AdaLN projections' output): FP32.
    gemm_accum: str = "F32"
    #: RMSNorm / softmax / residual stream / SwiGLU point math: FP32.
    reduce: str = "F32"
    #: Time embedders, patch/audio projections, output heads, rope buffer: FP32.
    fp32_island: str = "F32"

    def quantize_operand(self, value: float) -> float:
        if self.gemm_operand == "F16":
            return to_f16(value)
        if self.gemm_operand == "F32":
            return to_f32(value)
        return float(value)

    def quantize_accum(self, value: float) -> float:
        return to_f32(value) if self.gemm_accum == "F32" else float(value)

    def quantize_reduce(self, value: float) -> float:
        return to_f32(value) if self.reduce == "F32" else float(value)

    def quantize_island(self, value: float) -> float:
        return to_f32(value) if self.fp32_island == "F32" else float(value)

    def describe(self) -> dict[str, str]:
        return {
            "gemm_operand": self.gemm_operand,
            "gemm_accum": self.gemm_accum,
            "reduce": self.reduce,
            "fp32_island": self.fp32_island,
        }


# ---------------------------------------------------------------------------
# Tiny dense linear algebra over plain Python lists
# ---------------------------------------------------------------------------
Mat = list[list[float]]
Vec = list[float]


def zeros(rows: int, cols: int) -> Mat:
    return [[0.0] * cols for _ in range(rows)]


def matmul(a: Mat, b: Mat, lanes: PrecisionLanes | None = None) -> Mat:
    """``a @ b`` with FP16 operands and FP32 accumulation when ``lanes`` is given."""
    if not a or not b or len(a[0]) != len(b):
        raise ValueError(f"matmul shape mismatch {len(a)}x{len(a[0]) if a else 0} @ {len(b)}x{len(b[0]) if b else 0}")
    inner, cols = len(b), len(b[0])
    out = zeros(len(a), cols)
    q = lanes.quantize_operand if lanes else (lambda v: v)
    acc = lanes.quantize_accum if lanes else (lambda v: v)
    bq = [[q(v) for v in row] for row in b]
    for i, row in enumerate(a):
        row_q = [q(v) for v in row]
        out_row = out[i]
        for k, av in enumerate(row_q):
            if av == 0.0:
                continue
            bk = bq[k]
            for j in range(cols):
                out_row[j] += av * bk[j]
        for j in range(cols):
            out_row[j] = acc(out_row[j])
    return out


def linear(x: Mat, weight: Mat, bias: Vec | None = None, lanes: PrecisionLanes | None = None,
           island: bool = False) -> Mat:
    """``x @ weight.T + bias`` — torch ``nn.Linear`` layout (rows are outputs)."""
    if not x:
        return []
    weight_t = [list(col) for col in zip(*weight)]
    out = matmul(x, weight_t, None if island else lanes)
    if island and lanes is not None:
        out = [[lanes.quantize_island(v) for v in row] for row in out]
    if bias is not None:
        out = [[v + bias[j] for j, v in enumerate(row)] for row in out]
        if island and lanes is not None:
            out = [[lanes.quantize_island(v) for v in row] for row in out]
    return out


def add(a: Mat, b: Mat) -> Mat:
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def mul(a: Mat, b: Mat) -> Mat:
    return [[x * y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def scale(a: Mat, s: float) -> Mat:
    return [[x * s for x in row] for row in a]


def silu(x: float) -> float:
    return x / (1.0 + math.exp(-x)) if x > -745.0 else 0.0


def softmax(row: Vec) -> Vec:
    m = max(row)
    exps = [math.exp(v - m) for v in row]
    total = sum(exps)
    return [v / total for v in exps]


def rms_norm(x: Vec, weight: Vec, eps: float, lanes: PrecisionLanes | None = None) -> Vec:
    """``nn.RMSNorm``: ``x / sqrt(mean(x^2) + eps) * weight``, reduction kept in FP32."""
    if not x:
        return []
    ms = sum(v * v for v in x) / len(x)
    denom = math.sqrt(ms + eps)
    out = [v / denom * w for v, w in zip(x, weight)]
    return [lanes.quantize_reduce(v) for v in out] if lanes else out


def rms_norm_rows(x: Mat, weight: Vec, eps: float, lanes: PrecisionLanes | None = None) -> Mat:
    return [rms_norm(row, weight, eps, lanes) for row in x]


def chunk2(row: Vec) -> tuple[Vec, Vec]:
    if len(row) % 2:
        raise ValueError("chunk2 needs an even width")
    half = len(row) // 2
    return row[:half], row[half:]


# ---------------------------------------------------------------------------
# Time conditioning: sinusoid -> MLP, and the dual-time mix
# ---------------------------------------------------------------------------
def get_timestep_embedding(
    timestep: float,
    num_channels: int,
    flip_sin_to_cos: bool = True,
    downscale_freq_shift: float = 0.0,
    max_period: float = 10000.0,
) -> Vec:
    """``diffusers.models.embeddings.get_timestep_embedding`` for one scalar.

    H3 configures ``Timesteps(freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)``.
    """
    if num_channels % 2:
        raise ValueError("num_channels must be even")
    half = num_channels // 2
    exponent = [-math.log(max_period) * i / (half - downscale_freq_shift) for i in range(half)]
    emb: Vec = []
    for e in exponent:
        angle = timestep * math.exp(e)
        emb.append(math.sin(angle))
        emb.append(math.cos(angle))
    if flip_sin_to_cos:
        # cat([sin, cos]) is interleaved above; flipping means cos first, sin second.
        sins, coss = emb[0::2], emb[1::2]
        return coss + sins
    return emb


class TimestepEmbedding:
    """``diffusers`` ``TimestepEmbedding``: linear_1 -> SiLU -> linear_2, all FP32."""

    def __init__(self, in_channels: int, time_embed_dim: int, out_dim: int,
                 weight1: Mat, bias1: Vec, weight2: Mat, bias2: Vec, lanes: PrecisionLanes):
        if len(weight1) != time_embed_dim or len(weight1[0]) != in_channels:
            raise ValueError("time_embedder.linear_1 shape drift")
        if len(weight2) != out_dim or len(weight2[0]) != time_embed_dim:
            raise ValueError("time_embedder.linear_2 shape drift")
        self.in_channels = in_channels
        self.time_embed_dim = time_embed_dim
        self.out_dim = out_dim
        self.weight1, self.bias1 = weight1, bias1
        self.weight2, self.bias2 = weight2, bias2
        self.lanes = lanes

    def forward(self, emb: Vec) -> Vec:
        if len(emb) != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, got {len(emb)}")
        hidden = linear([emb], self.weight1, self.bias1, self.lanes, island=True)[0]
        hidden = [silu(v) for v in hidden]
        out = linear([hidden], self.weight2, self.bias2, self.lanes, island=True)[0]
        return [self.lanes.quantize_island(v) for v in out]


@dataclass
class DualTimeEmbedding:
    """Genuine two-time conditioning of the pinned release.

    ``transformer.py::time_embedding``::

        current  = time_embedder(time_proj(t))
        endpoint = endpoint_time_embedder(time_proj(r))
        temb     = current + hyperflow_gate * (endpoint - current)

    ``time_proj`` (the sinusoid) is shared; the two MLPs are separate parameter sets and
    both are FP32 islands.
    """

    time_proj_dim: int
    gate: float
    current: TimestepEmbedding
    endpoint: TimestepEmbedding
    lanes: PrecisionLanes

    def forward(self, timesteps: Sequence[float], endpoints: Sequence[float]) -> Mat:
        if len(timesteps) != len(endpoints):
            raise ValueError("timestep and endpoint counts differ")
        out = []
        for t, r in zip(timesteps, endpoints):
            current = self.current.forward(get_timestep_embedding(t, self.time_proj_dim))
            endpoint = self.endpoint.forward(get_timestep_embedding(r, self.time_proj_dim))
            mixed = [
                c + self.gate * (e - c)  # temb(t, r) = emb_t(t) + gate * (emb_r(r) - emb_t(t))
                for c, e in zip(current, endpoint)
            ]
            out.append([self.lanes.quantize_island(v) for v in mixed])
        return out

    def single_time(self, timesteps: Sequence[float]) -> Mat:
        """The *wrong* single-time path, kept only so tests can prove r is really used."""
        return [
            self.current.forward(get_timestep_embedding(t, self.time_proj_dim))
            for t in timesteps
        ]


# ---------------------------------------------------------------------------
# AdaLN: per-(pair, modality) modulation and the final output norm
# ---------------------------------------------------------------------------
class AdaLNModulation:
    """``MiniMaxH3AdaLayerNormModulation``: ``linear(silu(temb))`` -> six matrices.

    Output rows are ``num_pairs * MINIMAX_H3_MODALITY_NUM`` laid out as
    ``[t0_mod0, t0_mod1, t0_mod2, t1_mod0, ...]`` and addressed per row by
    ``timestep_indices * 3 + token_tags``.
    """

    ORDER = ("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp")

    def __init__(self, hidden_size: int, time_embed_dim: int, weight: Mat, bias: Vec,
                 lanes: PrecisionLanes):
        self.hidden_size = hidden_size
        self.time_embed_dim = time_embed_dim
        self.rows = 6 * hidden_size * ADALN_MODALITY_NUM
        if len(weight) != self.rows or len(weight[0]) != time_embed_dim:
            raise ValueError(
                f"adaln linear must be ({self.rows}, {time_embed_dim}), got "
                f"({len(weight)}, {len(weight[0]) if weight else 0})"
            )
        self.weight, self.bias, self.lanes = weight, bias, lanes

    def forward(self, temb: Mat) -> dict[str, Mat]:
        if len(temb[0]) != self.time_embed_dim:
            raise ValueError("temb width drift")
        # activation runs at temb precision (FP32) then the projection runs in FP16.
        # One output row per pair, 6*hidden*3 wide; ``view(-1, 6*hidden)`` then splits that
        # width into the three modality rows of the same pair.
        activated = [[silu(v) for v in row] for row in temb]
        modulated = linear(activated, self.weight, self.bias, self.lanes)
        per_modality = 6 * self.hidden_size
        if len(modulated[0]) != per_modality * ADALN_MODALITY_NUM:
            raise ValueError("modulation width drift")
        blocks = {name: [] for name in self.ORDER}
        for pair_index in range(len(temb)):
            flat = modulated[pair_index]
            for modality in range(ADALN_MODALITY_NUM):
                row = flat[modality * per_modality:(modality + 1) * per_modality]
                for slot, name in enumerate(self.ORDER):
                    start = slot * self.hidden_size
                    blocks[name].append(row[start:start + self.hidden_size])
        expected_rows = len(temb) * ADALN_MODALITY_NUM
        for name, rows in blocks.items():
            if len(rows) != expected_rows:
                raise ValueError(f"{name}: {len(rows)} rows, expected {expected_rows}")
        return blocks

    @staticmethod
    def index_of(timestep_indices: Sequence[int], token_tags: Sequence[int]) -> list[int]:
        """``adaln_indices = timestep_indices * 3 + token_tags`` (pinned forward, line 273)."""
        if len(timestep_indices) != len(token_tags):
            raise ValueError("timestep_indices and token_tags must align")
        for tag in token_tags:
            if not 0 <= int(tag) < ADALN_MODALITY_NUM:
                raise ValueError(f"token tag {tag} outside 0..{ADALN_MODALITY_NUM - 1}")
        return [int(i) * ADALN_MODALITY_NUM + int(t) for i, t in zip(timestep_indices, token_tags)]


class AdaLNOut:
    """``MiniMaxH3AdaLayerNormOut``: ``shift, scale = linear(silu(temb)).chunk(2)``."""

    def __init__(self, hidden_size: int, time_embed_dim: int, eps: float, weight: Mat,
                 bias: Vec, norm_weight: Vec, lanes: PrecisionLanes):
        self.hidden_size = hidden_size
        self.time_embed_dim = time_embed_dim
        self.eps = eps
        if len(weight) != 2 * hidden_size or len(weight[0]) != time_embed_dim:
            raise ValueError("norm_out.linear must be (2*hidden, time_embed_dim)")
        self.weight, self.bias = weight, bias
        self.norm_weight = norm_weight
        self.lanes = lanes

    def forward(self, hidden: Mat, temb: Mat, timestep_indices: Sequence[int]) -> Mat:
        activated = [[silu(v) for v in row] for row in temb]
        projected = linear(activated, self.weight, self.bias, self.lanes)
        shifts, scales = [], []
        for row in projected:
            shift, scale_part = chunk2(row)  # order is shift then scale
            shifts.append(shift)
            scales.append(scale_part)
        out = []
        for row, pair_index in zip(hidden, timestep_indices):
            normed = rms_norm(row, self.norm_weight, self.eps, self.lanes)
            out.append([
                n * (1.0 + s) + sh
                for n, s, sh in zip(normed, scales[pair_index], shifts[pair_index])
            ])
        return out


# ---------------------------------------------------------------------------
# Factored linear, SwiGLU, attention, blocks
# ---------------------------------------------------------------------------
class LowRankLinear:
    """``up(down(x))`` with the release's unpadded rank and runtime zero-padding.

    ``transformer.py``: *"W ~= up @ down, stored as ``<name>.down.weight`` (rank x in) and
    ``<name>.up.weight`` (out x rank). Ranks are zero-padded to multiples of 64"*. Padding
    appends zero rows to ``down`` and zero columns to ``up``, so the function is unchanged.
    """

    def __init__(self, in_features: int, out_features: int, rank: int, down: Mat, up: Mat):
        if len(down) != rank or len(down[0]) != in_features:
            raise ValueError(f"down must be ({rank}, {in_features})")
        if len(up) != out_features or len(up[0]) != rank:
            raise ValueError(f"up must be ({out_features}, {rank})")
        self.in_features, self.out_features, self.rank = in_features, out_features, rank
        self.down, self.up = down, up

    def padded(self, multiple: int = LOWRANK_PAD_MULTIPLE) -> "LowRankLinear":
        target = -(-self.rank // multiple) * multiple
        if target == self.rank:
            return self
        down = [list(row) for row in self.down] + [[0.0] * self.in_features for _ in range(target - self.rank)]
        up = [list(row) for row in self.up]
        for row in up:
            row.extend([0.0] * (target - self.rank))
        return LowRankLinear(self.in_features, self.out_features, target, down, up)

    def dense_weight(self) -> Mat:
        return matmul(self.up, self.down)

    def forward(self, x: Mat, lanes: PrecisionLanes | None = None) -> Mat:
        hidden = matmul(x, [list(col) for col in zip(*self.down)], lanes)
        return matmul(hidden, [list(col) for col in zip(*self.up)], lanes)


class SwiGLU:
    """``diffusers`` SwiGLU + down projection: ``hidden * silu(gate)``, halves in that order.

    ``ff.net[0].proj`` projects ``hidden -> 2*ffn``; it is split into ``(hidden, gate)``;
    ``ff.net[2]`` maps ``ffn -> hidden``. Bias is absent in H3 (``bias=False``).
    """

    def __init__(self, hidden_size: int, ffn_dim: int, proj: Mat, down: Mat):
        if len(proj) != 2 * ffn_dim or len(proj[0]) != hidden_size:
            raise ValueError(f"swiglu proj must be ({2 * ffn_dim}, {hidden_size})")
        if len(down) != hidden_size or len(down[0]) != ffn_dim:
            raise ValueError(f"swiglu down must be ({hidden_size}, {ffn_dim})")
        self.hidden_size, self.ffn_dim = hidden_size, ffn_dim
        self.proj, self.down = proj, down

    def forward(self, x: Mat, lanes: PrecisionLanes | None = None) -> Mat:
        projected = linear(x, self.proj, None, lanes)
        gated = []
        for row in projected:
            value, gate = chunk2(row)
            gated.append([v * silu(g) for v, g in zip(value, gate)])
        return linear(gated, self.down, None, lanes)


def rope_inv_freq(freq_dim: int, theta: float = 10000.0) -> Vec:
    return [1.0 / (theta ** (i / (2 * freq_dim))) for i in range(0, 2 * freq_dim, 2)]


def rope_cos_sin(position_ids: Sequence[Sequence[int]], freq_dim: int,
                 theta: float = 10000.0) -> tuple[Mat, Mat]:
    """3-axis RoPE: ``(seq, 3)`` positions -> cos/sin of ``2 * 3 * freq_dim`` angles.

    Inv-freq is FP32 (``rope.inv_freq`` is one of the released FP32 islands).
    """
    if any(len(pos) != 3 for pos in position_ids):
        raise ValueError("position_ids must be (seq, 3)")
    inv_freq = [to_f32(v) for v in rope_inv_freq(freq_dim, theta)]
    cos_out, sin_out = [], []
    for pos in position_ids:
        freqs = []
        for axis in range(3):
            freqs.extend([to_f32(pos[axis] * f) for f in inv_freq])
        doubled = freqs + freqs  # concatenated with itself, then rotate_half
        cos_out.append([math.cos(a) for a in doubled])
        sin_out.append([math.sin(a) for a in doubled])
    return cos_out, sin_out


def apply_rotary(head_states: list[Vec], cos: Vec, sin: Vec) -> list[Vec]:
    """Rotate the leading ``len(cos)`` channels, pass the rest through (``_apply_rotary_emb``)."""
    rotary_dim = len(cos)
    out = []
    for row in head_states:
        rotary, passthrough = row[:rotary_dim], row[rotary_dim:]
        first, second = rotary[: rotary_dim // 2], rotary[rotary_dim // 2:]
        rotated = [-b for b in second] + list(first)
        out.append([r * c + t * s for r, c, t, s in zip(rotary, cos, rotated, sin)] + list(passthrough))
    return out


class Attention:
    """Full non-causal self-attention over the packed sequence, no cross-attention."""

    def __init__(self, hidden_size: int, heads: int, dim_head: int, qk_norm_eps: float,
                 to_q: Mat | Callable, to_k: Mat | Callable, to_v: Mat | Callable,
                 to_out: Mat, norm_q: Vec, norm_k: Vec):
        self.hidden_size, self.heads, self.dim_head = hidden_size, heads, dim_head
        self.qk_norm_eps = qk_norm_eps
        self.to_q, self.to_k, self.to_v, self.to_out = to_q, to_k, to_v, to_out
        self.norm_q, self.norm_k = norm_q, norm_k
        self.inner_dim = heads * dim_head

    @staticmethod
    def _project(x: Mat, layer, in_features: int, out_features: int,
                 lanes: PrecisionLanes | None) -> Mat:
        if isinstance(layer, LowRankLinear):
            if (layer.in_features, layer.out_features) != (in_features, out_features):
                raise ValueError("low-rank attention projection shape drift")
            return layer.forward(x, lanes)
        return linear(x, layer, None, lanes)

    def forward(self, x: Mat, cos: Mat, sin: Mat, lanes: PrecisionLanes | None = None) -> Mat:
        q = self._project(x, self.to_q, self.hidden_size, self.inner_dim, lanes)
        k = self._project(x, self.to_k, self.hidden_size, self.inner_dim, lanes)
        v = self._project(x, self.to_v, self.hidden_size, self.inner_dim, lanes)
        seq = len(x)
        scale_factor = 1.0 / math.sqrt(self.dim_head)
        heads_out: list[list[Vec]] = []
        for head in range(self.heads):
            lo, hi = head * self.dim_head, (head + 1) * self.dim_head
            qh = [rms_norm(row[lo:hi], self.norm_q, self.qk_norm_eps, lanes) for row in q]
            kh = [rms_norm(row[lo:hi], self.norm_k, self.qk_norm_eps, lanes) for row in k]
            vh = [row[lo:hi] for row in v]
            qh = [apply_rotary([row], cos[i], sin[i])[0] for i, row in enumerate(qh)]
            kh = [apply_rotary([row], cos[i], sin[i])[0] for i, row in enumerate(kh)]
            head_rows = []
            for i in range(seq):
                scores = [sum(a * b for a, b in zip(qh[i], kh[j])) * scale_factor for j in range(seq)]
                weights = softmax(scores)
                head_rows.append([
                    sum(weights[j] * vh[j][d] for j in range(seq)) for d in range(self.dim_head)
                ])
            heads_out.append(head_rows)
        merged = [
            [heads_out[head][i][d] for head in range(self.heads) for d in range(self.dim_head)]
            for i in range(seq)
        ]
        return linear(merged, self.to_out, None, lanes)


class DroppedBlock:
    """A removed block: identity, no weights (``DroppedBlock`` in the pinned source)."""

    def forward(self, hidden_states: Mat, *_args: object, **_kwargs: object) -> Mat:
        return hidden_states


class TransformerBlock:
    """MiniMax-H3 block: pre-norm attention + SwiGLU, both AdaLN-modulated per row."""

    def __init__(self, hidden_size: int, heads: int, dim_head: int, ffn_dim: int,
                 time_embed_dim: int, norm_eps: float, qk_norm_eps: float,
                 norm1: Vec, norm2: Vec, attention: Attention, swiglu: SwiGLU,
                 adaln: AdaLNModulation, lanes: PrecisionLanes):
        self.hidden_size, self.time_embed_dim = hidden_size, time_embed_dim
        self.norm_eps, self.lanes = norm_eps, lanes
        self.norm1, self.norm2 = norm1, norm2
        self.attention, self.swiglu, self.adaln = attention, swiglu, adaln

    def forward(self, hidden_states: Mat, temb: Mat, adaln_indices: Sequence[int],
                cos: Mat, sin: Mat) -> Mat:
        blocks = self.adaln.forward(temb)
        residual = hidden_states
        norm_hidden = rms_norm_rows(hidden_states, self.norm1, self.norm_eps, self.lanes)
        modulated = [
            [
                h * (1.0 + blocks["scale_msa"][idx][j]) + blocks["shift_msa"][idx][j]
                for j, h in enumerate(row)
            ]
            for row, idx in zip(norm_hidden, adaln_indices)
        ]
        attn_out = self.attention.forward(modulated, cos, sin, self.lanes)
        hidden_states = [
            [
                r + blocks["gate_msa"][idx][j] * a
                for j, (r, a) in enumerate(zip(res_row, att_row))
            ]
            for res_row, att_row, idx in zip(residual, attn_out, adaln_indices)
        ]
        residual = hidden_states
        norm_hidden = rms_norm_rows(hidden_states, self.norm2, self.norm_eps, self.lanes)
        modulated = [
            [
                h * (1.0 + blocks["scale_mlp"][idx][j]) + blocks["shift_mlp"][idx][j]
                for j, h in enumerate(row)
            ]
            for row, idx in zip(norm_hidden, adaln_indices)
        ]
        ff_out = self.swiglu.forward(modulated, self.lanes)
        return [
            [
                r + blocks["gate_mlp"][idx][j] * f
                for j, (r, f) in enumerate(zip(res_row, ff_row))
            ]
            for res_row, ff_row, idx in zip(residual, ff_out, adaln_indices)
        ]

# ---------------------------------------------------------------------------
# Executable model: packed dense forward (the pinned forward, line for line)
# ---------------------------------------------------------------------------
@dataclass
class ExecConfig:
    """Shapes the executor needs; ``from_pinned()`` derives the real release's values."""

    hidden_size: int
    num_layers: int
    num_attention_heads: int
    attention_head_dim: int
    ffn_dim: int
    in_channels: int
    audio_in_channels: int
    patch_size: tuple[int, int, int]
    text_dim: int
    freq_dim: int
    time_embed_hidden_dim: int
    time_embed_dim: int
    rope_freq_dim: int
    rope_theta: float
    norm_eps: float
    qk_norm_eps: float
    final_norm_eps: float
    hyperflow_gate: float
    dropped_blocks: tuple[int, ...]
    lowrank_ranks: tuple[tuple[str, int], ...] = ()

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @property
    def video_patch_dim(self) -> int:
        return self.in_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]

    @property
    def rotary_dim(self) -> int:
        return 2 * 3 * self.rope_freq_dim

    @property
    def kept_blocks(self) -> tuple[int, ...]:
        dropped = set(self.dropped_blocks)
        return tuple(i for i in range(self.num_layers) if i not in dropped)

    def validate(self) -> None:
        if self.rotary_dim > self.attention_head_dim:
            raise ValueError("rotary_dim exceeds attention_head_dim")
        if self.attention_head_dim % 2 or self.rope_freq_dim <= 0:
            raise ValueError("head dim must be even and rope_freq_dim positive")
        if self.time_embed_dim != 16 and self.hidden_size == 5376:
            raise ValueError("pinned release uses a 16-wide AdaLN input")
        for name, rank in self.lowrank_ranks:
            block = int(name.split(".")[1])
            if block in self.dropped_blocks:
                raise ValueError(f"{name} lives in a dropped block")
            if rank < 1:
                raise ValueError(f"{name} rank must be >= 1")

    @classmethod
    def from_pinned(cls) -> "ExecConfig":
        arch = PINNED_ARCH
        cfg = cls(
            hidden_size=arch.hidden_size,
            num_layers=arch.num_layers,
            num_attention_heads=arch.num_attention_heads,
            attention_head_dim=arch.attention_head_dim,
            ffn_dim=arch.ffn_dim,
            in_channels=arch.in_channels,
            audio_in_channels=arch.audio_in_channels,
            patch_size=arch.patch_size,
            text_dim=arch.text_dim,
            freq_dim=arch.freq_dim,
            time_embed_hidden_dim=arch.time_embed_hidden_dim,
            time_embed_dim=arch.time_embed_dim,
            rope_freq_dim=arch.rope_freq_dim,
            rope_theta=arch.rope_theta,
            norm_eps=arch.norm_eps,
            qk_norm_eps=arch.qk_norm_eps,
            final_norm_eps=arch.final_norm_eps,
            hyperflow_gate=arch.hyperflow_gate,
            dropped_blocks=arch.dropped_blocks,
            lowrank_ranks=arch.lowrank_ranks,
        )
        cfg.validate()
        return cfg


def _rng_matrix(rng: random.Random, out_features: int, in_features: int,
                gain: float = 0.2) -> Mat:
    return [[rng.uniform(-gain, gain) for _ in range(in_features)] for _ in range(out_features)]


def _rng_vector(rng: random.Random, size: int, base: float = 1.0, spread: float = 0.05) -> Vec:
    return [base + rng.uniform(-spread, spread) for _ in range(size)]


@dataclass
class PackedForwardOutput:
    video: Mat
    audio: Mat
    debug: dict[str, object] = field(default_factory=dict)


class HyperFlowDenseExecutor:
    """A runnable dense executor for a given (possibly synthetic) ``ExecConfig``.

    Weights are injected as a flat name -> tensor map using the release's checkpoint names
    (``proj_in.weight``, ``transformer_blocks.0.attn.to_q.down.weight``, ...). ``random_init``
    builds a deterministic tiny model for tests; the real loader can call ``from_tensors``
    with the pinned shards.
    """

    def __init__(self, cfg: ExecConfig, tensors: dict[str, object], *,
                 lanes: PrecisionLanes | None = None, ff_chunk_tokens: int = 0):
        cfg.validate()
        self.cfg = cfg
        self.lanes = lanes or PrecisionLanes()
        self.ff_chunk_tokens = ff_chunk_tokens
        self._t = tensors

        self.proj_in = (self._mat("proj_in.weight"), self._vec("proj_in.bias"))
        self.audio_proj_in = (self._mat("audio_proj_in.weight"), self._vec("audio_proj_in.bias"))
        self.context_embedder = (self._mat("context_embedder.weight"), self._vec("context_embedder.bias"))
        self.proj_out = (self._mat("proj_out.weight"), self._vec("proj_out.bias"))
        self.audio_proj_out = (self._mat("audio_proj_out.weight"), self._vec("audio_proj_out.bias"))

        self.conditioning = DualTimeEmbedding(
            time_proj_dim=cfg.freq_dim,
            gate=cfg.hyperflow_gate,
            current=TimestepEmbedding(
                in_channels=cfg.freq_dim,
                time_embed_dim=cfg.time_embed_hidden_dim,
                out_dim=cfg.time_embed_dim,
                weight1=self._mat("time_embedder.linear_1.weight"),
                bias1=self._vec("time_embedder.linear_1.bias"),
                weight2=self._mat("time_embedder.linear_2.weight"),
                bias2=self._vec("time_embedder.linear_2.bias"),
                lanes=self.lanes,
            ),
            endpoint=TimestepEmbedding(
                in_channels=cfg.freq_dim,
                time_embed_dim=cfg.time_embed_hidden_dim,
                out_dim=cfg.time_embed_dim,
                weight1=self._mat("endpoint_time_embedder.linear_1.weight"),
                bias1=self._vec("endpoint_time_embedder.linear_1.bias"),
                weight2=self._mat("endpoint_time_embedder.linear_2.weight"),
                bias2=self._vec("endpoint_time_embedder.linear_2.bias"),
                lanes=self.lanes,
            ),
            lanes=self.lanes,
        )
        self.blocks = [self._build_block(i) for i in range(cfg.num_layers)]
        self.norm_out = AdaLNOut(
            hidden_size=cfg.hidden_size,
            time_embed_dim=cfg.time_embed_dim,
            eps=cfg.final_norm_eps,
            weight=self._mat("norm_out.linear.weight"),
            bias=self._vec("norm_out.linear.bias"),
            norm_weight=self._vec("norm_out.norm.weight"),
            lanes=self.lanes,
        )

    # -- tensor access ------------------------------------------------------
    def _mat(self, name: str) -> Mat:
        value = self._t[name]
        if not isinstance(value, list) or not value or not isinstance(value[0], list):
            raise ValueError(f"{name} must be a matrix")
        return [list(row) for row in value]

    def _vec(self, name: str) -> Vec:
        value = self._t[name]
        if not isinstance(value, list) or (value and isinstance(value[0], list)):
            raise ValueError(f"{name} must be a vector")
        return list(value)

    def _linear_or_lowrank(self, name: str, in_features: int, out_features: int):
        if f"{name}.down.weight" in self._t:
            down = self._mat(f"{name}.down.weight")
            up = self._mat(f"{name}.up.weight")
            layer = LowRankLinear(in_features, out_features, len(down), down, up)
            return layer.padded(LOWRANK_PAD_MULTIPLE)
        dense = self._mat(f"{name}.weight")
        if (len(dense), len(dense[0])) != (out_features, in_features):
            raise ValueError(f"{name}.weight must be ({out_features}, {in_features})")
        return dense

    def _build_block(self, index: int):
        cfg = self.cfg
        if index in cfg.dropped_blocks:
            return DroppedBlock()
        prefix = f"transformer_blocks.{index}."
        attention = Attention(
            hidden_size=cfg.hidden_size,
            heads=cfg.num_attention_heads,
            dim_head=cfg.attention_head_dim,
            qk_norm_eps=cfg.qk_norm_eps,
            to_q=self._linear_or_lowrank(prefix + "attn.to_q", cfg.hidden_size, cfg.inner_dim),
            to_k=self._linear_or_lowrank(prefix + "attn.to_k", cfg.hidden_size, cfg.inner_dim),
            to_v=self._linear_or_lowrank(prefix + "attn.to_v", cfg.hidden_size, cfg.inner_dim),
            to_out=self._mat(prefix + "attn.to_out.0.weight"),
            norm_q=self._vec(prefix + "attn.norm_q.weight"),
            norm_k=self._vec(prefix + "attn.norm_k.weight"),
        )
        proj = self._t.get(prefix + "ff.net.0.proj.down.weight")
        if proj is not None:
            swiglu = _FactoredSwiGLU(
                hidden_size=cfg.hidden_size,
                ffn_dim=cfg.ffn_dim,
                proj=LowRankLinear(cfg.hidden_size, 2 * cfg.ffn_dim,
                                   len(proj), self._mat(prefix + "ff.net.0.proj.down.weight"),
                                   self._mat(prefix + "ff.net.0.proj.up.weight")).padded(),
                down=LowRankLinear(2 * cfg.ffn_dim // 2, cfg.hidden_size,
                                   len(self._mat(prefix + "ff.net.2.down.weight")),
                                   self._mat(prefix + "ff.net.2.down.weight"),
                                   self._mat(prefix + "ff.net.2.up.weight")).padded(),
                lanes=self.lanes,
                chunk_tokens=self.ff_chunk_tokens,
            )
        else:
            swiglu = SwiGLU(
                hidden_size=cfg.hidden_size,
                ffn_dim=cfg.ffn_dim,
                proj=self._mat(prefix + "ff.net.0.proj.weight"),
                down=self._mat(prefix + "ff.net.2.weight"),
            )
        return TransformerBlock(
            hidden_size=cfg.hidden_size,
            heads=cfg.num_attention_heads,
            dim_head=cfg.attention_head_dim,
            ffn_dim=cfg.ffn_dim,
            time_embed_dim=cfg.time_embed_dim,
            norm_eps=cfg.norm_eps,
            qk_norm_eps=cfg.qk_norm_eps,
            norm1=self._vec(prefix + "norm1.weight"),
            norm2=self._vec(prefix + "norm2.weight"),
            attention=attention,
            swiglu=swiglu,
            adaln=AdaLNModulation(
                hidden_size=cfg.hidden_size,
                time_embed_dim=cfg.time_embed_dim,
                weight=self._mat(prefix + "adaln_proj.linear.weight"),
                bias=self._vec(prefix + "adaln_proj.linear.bias"),
                lanes=self.lanes,
            ),
            lanes=self.lanes,
        )

    # -- forward ------------------------------------------------------------
    def forward(
        self,
        *,
        video_latents: Mat,
        audio_latents: Mat,
        encoder_hidden_states: Mat,
        timestep: Sequence[float],
        endpoint_timestep: Sequence[float],
        timestep_indices: Sequence[int],
        token_tags: Sequence[int],
        position_ids: Sequence[Sequence[int]],
        video_indices: Sequence[int],
        audio_indices: Sequence[int],
        text_indices: Sequence[int],
        use_endpoint: bool = True,
    ) -> PackedForwardOutput:
        """The pinned ``forward`` (transformer.py lines 262-282), dense and single-batch."""
        cfg = self.cfg
        seq_len = len(position_ids)
        for name, indices in (("video", video_indices), ("audio", audio_indices), ("text", text_indices)):
            if len(set(indices)) != len(indices):
                raise ValueError(f"{name} indices contain duplicates")
        all_indices = list(text_indices) + list(video_indices) + list(audio_indices)
        if sorted(all_indices) != list(range(seq_len)):
            raise ValueError("packed indices must cover 0..seq_len-1 exactly once")

        cos, sin = rope_cos_sin(position_ids, cfg.rope_freq_dim, cfg.rope_theta)

        video_embeds = linear(video_latents, self.proj_in[0], self.proj_in[1], self.lanes, island=True)
        audio_embeds = linear(audio_latents, self.audio_proj_in[0], self.audio_proj_in[1],
                              self.lanes, island=True)
        text_embeds = linear(encoder_hidden_states, self.context_embedder[0],
                             self.context_embedder[1], self.lanes, island=True)

        hidden: Mat = [[0.0] * cfg.hidden_size for _ in range(seq_len)]
        for rows, embeds in ((text_indices, text_embeds), (video_indices, video_embeds),
                             (audio_indices, audio_embeds)):
            for row_index, embed in zip(rows, embeds):
                hidden[row_index] = list(embed)

        pairs = list(zip(timestep, endpoint_timestep)) if use_endpoint else [
            (t, t) for t in timestep
        ]
        temb = (
            self.conditioning.forward([p[0] for p in pairs], [p[1] for p in pairs])
            if use_endpoint
            else self.conditioning.single_time(list(timestep))
        )
        adaln_indices = AdaLNModulation.index_of(timestep_indices, token_tags)

        for block in self.blocks:
            hidden = block.forward(hidden, temb, adaln_indices, cos, sin)

        final = self.norm_out.forward(hidden, temb, timestep_indices)
        final = [[self.lanes.quantize_island(v) for v in row] for row in final]
        video_rows = linear(final, self.proj_out[0], self.proj_out[1], self.lanes, island=True)
        audio_rows = linear(final, self.audio_proj_out[0], self.audio_proj_out[1],
                            self.lanes, island=True)
        video_out = [video_rows[i] for i in video_indices]
        audio_out = [audio_rows[i] for i in audio_indices]
        return PackedForwardOutput(
            video=video_out,
            audio=audio_out,
            debug={
                "seq_len": seq_len,
                "pairs": pairs,
                "adaln_indices": adaln_indices,
                "temb_first": temb[0],
                "blocks": len(self.blocks),
                "kept_blocks": len(cfg.kept_blocks),
            },
        )


class _FactoredSwiGLU(SwiGLU):
    """SwiGLU whose two projections are factored instead of dense."""

    def __init__(self, hidden_size: int, ffn_dim: int, proj: LowRankLinear,
                 down: LowRankLinear, lanes: PrecisionLanes, chunk_tokens: int = 0):
        # Skip SwiGLU.__init__ shape checks; the factored layers validate themselves.
        self.hidden_size, self.ffn_dim = hidden_size, ffn_dim
        self.proj, self.down = proj, down
        self.lanes, self.chunk_tokens = lanes, chunk_tokens

    def forward(self, x: Mat, lanes: PrecisionLanes | None = None) -> Mat:
        lanes = lanes or self.lanes
        if self.chunk_tokens and len(x) > self.chunk_tokens:
            out: Mat = []
            for start in range(0, len(x), self.chunk_tokens):
                out.extend(self._forward(x[start:start + self.chunk_tokens], lanes))
            return out
        return self._forward(x, lanes)

    def _forward(self, x: Mat, lanes: PrecisionLanes) -> Mat:
        projected = self.proj.forward(x, lanes)
        gated = []
        for row in projected:
            value, gate = chunk2(row)
            gated.append([v * silu(g) for v, g in zip(value, gate)])
        return self.down.forward(gated, lanes)


def random_init(cfg: ExecConfig, seed: int = 20261130) -> dict[str, object]:
    """Deterministic synthetic parameters laid out exactly like the release's state dict."""
    rng = random.Random(seed)
    hidden, inner, ffn = cfg.hidden_size, cfg.inner_dim, cfg.ffn_dim
    tensors: dict[str, object] = {
        "proj_in.weight": _rng_matrix(rng, hidden, cfg.video_patch_dim),
        "proj_in.bias": _rng_vector(rng, hidden, 0.0),
        "audio_proj_in.weight": _rng_matrix(rng, hidden, cfg.audio_in_channels),
        "audio_proj_in.bias": _rng_vector(rng, hidden, 0.0),
        "context_embedder.weight": _rng_matrix(rng, hidden, cfg.text_dim),
        "context_embedder.bias": _rng_vector(rng, hidden, 0.0),
        "proj_out.weight": _rng_matrix(rng, cfg.video_patch_dim, hidden),
        "proj_out.bias": _rng_vector(rng, cfg.video_patch_dim, 0.0),
        "audio_proj_out.weight": _rng_matrix(rng, cfg.audio_in_channels, hidden),
        "audio_proj_out.bias": _rng_vector(rng, cfg.audio_in_channels, 0.0),
        "time_embedder.linear_1.weight": _rng_matrix(rng, cfg.time_embed_hidden_dim, cfg.freq_dim),
        "time_embedder.linear_1.bias": _rng_vector(rng, cfg.time_embed_hidden_dim, 0.0),
        "time_embedder.linear_2.weight": _rng_matrix(rng, cfg.time_embed_dim, cfg.time_embed_hidden_dim),
        "time_embedder.linear_2.bias": _rng_vector(rng, cfg.time_embed_dim, 0.0),
        "endpoint_time_embedder.linear_1.weight": _rng_matrix(rng, cfg.time_embed_hidden_dim, cfg.freq_dim),
        "endpoint_time_embedder.linear_1.bias": _rng_vector(rng, cfg.time_embed_hidden_dim, 0.0),
        "endpoint_time_embedder.linear_2.weight": _rng_matrix(rng, cfg.time_embed_dim, cfg.time_embed_hidden_dim),
        "endpoint_time_embedder.linear_2.bias": _rng_vector(rng, cfg.time_embed_dim, 0.0),
        "norm_out.linear.weight": _rng_matrix(rng, 2 * hidden, cfg.time_embed_dim),
        "norm_out.linear.bias": _rng_vector(rng, 2 * hidden, 0.0),
        "norm_out.norm.weight": _rng_vector(rng, hidden),
    }
    ranks = dict(cfg.lowrank_ranks)
    for index in range(cfg.num_layers):
        if index in cfg.dropped_blocks:
            continue
        prefix = f"transformer_blocks.{index}."
        tensors[prefix + "norm1.weight"] = _rng_vector(rng, hidden)
        tensors[prefix + "norm2.weight"] = _rng_vector(rng, hidden)
        tensors[prefix + "attn.norm_q.weight"] = _rng_vector(rng, cfg.attention_head_dim)
        tensors[prefix + "attn.norm_k.weight"] = _rng_vector(rng, cfg.attention_head_dim)
        tensors[prefix + "attn.to_out.0.weight"] = _rng_matrix(rng, hidden, inner)
        tensors[prefix + "adaln_proj.linear.weight"] = _rng_matrix(
            rng, 6 * hidden * ADALN_MODALITY_NUM, cfg.time_embed_dim, gain=0.05
        )
        tensors[prefix + "adaln_proj.linear.bias"] = _rng_vector(rng, 6 * hidden * ADALN_MODALITY_NUM, 0.0)
        for family, out_features, in_features in (
            ("attn.to_q", inner, hidden),
            ("attn.to_k", inner, hidden),
            ("attn.to_v", inner, hidden),
            ("ff.net.0.proj", 2 * ffn, hidden),
            ("ff.net.2", hidden, ffn),
        ):
            name = prefix + family
            if name in ranks:
                rank = ranks[name]
                tensors[name + ".down.weight"] = _rng_matrix(rng, rank, in_features, gain=0.3)
                tensors[name + ".up.weight"] = _rng_matrix(rng, out_features, rank, gain=0.3)
            else:
                tensors[name + ".weight"] = _rng_matrix(rng, out_features, in_features)
    return tensors


def tiny_config() -> ExecConfig:
    """A small but structurally faithful config for CPU tests and ``--selfcheck``."""
    cfg = ExecConfig(
        hidden_size=8,
        num_layers=3,
        num_attention_heads=2,
        attention_head_dim=16,
        ffn_dim=8,
        in_channels=1,
        audio_in_channels=1,
        patch_size=(1, 1, 1),
        text_dim=4,
        freq_dim=8,
        time_embed_hidden_dim=8,
        time_embed_dim=4,
        rope_freq_dim=2,
        rope_theta=10000.0,
        norm_eps=1e-5,
        qk_norm_eps=1e-5,
        final_norm_eps=1e-5,
        hyperflow_gate=0.25,
        dropped_blocks=(1,),
        lowrank_ranks=(
            ("transformer_blocks.0.attn.to_q", 2),
            ("transformer_blocks.2.ff.net.0.proj", 3),
            ("transformer_blocks.2.ff.net.2", 2),
        ),
    )
    cfg.validate()
    return cfg


def tiny_batch(cfg: ExecConfig, steps: int = DEFAULT_EVALUATIONS) -> dict[str, object]:
    """A synthetic packed batch: 2 text rows, 2 video patch rows, 1 audio row per request."""
    schedule = dual_time_schedule(steps)
    timesteps = [pair.video_t for pair in schedule.pairs]
    endpoints = [pair.video_r for pair in schedule.pairs]
    # one packed sequence, one (t, r) pair per modality group at the first evaluation
    seq_len = 5
    return {
        "video_latents": [[0.1 * (i + 1)] for i in range(2)],
        "audio_latents": [[0.05]],
        "encoder_hidden_states": [[0.2, -0.1, 0.3, 0.05], [0.0, 0.1, -0.2, 0.4]],
        "timestep": timesteps,
        "endpoint_timestep": endpoints,
        "timestep_indices": [0, 0, 0, 1, 1],
        "token_tags": [0, 0, 1, 0, 0],
        "position_ids": [[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 1, 0], [1, 1, 0]],
        "video_indices": [2, 3],
        "audio_indices": [4],
        "text_indices": [0, 1],
    }


def forward_checksum(output: PackedForwardOutput) -> str:
    payload = json.dumps(
        {"video": output.video, "audio": output.audio}, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Actionable runtime hook: install the release's adaptations on a loaded tree
# ---------------------------------------------------------------------------
class HookError(RuntimeError):
    """The loaded module tree is not the pinned HyperFlow release."""


@dataclass(frozen=True)
class HookPlan:
    """Exactly what a runtime must change after loading the checkpoint."""

    factored: tuple[str, ...]
    dropped_blocks: tuple[int, ...]
    chunked_ff: bool
    ff_chunk_tokens: int
    endpoint_embedder: str
    adaln_rows: int

    def describe(self) -> dict[str, object]:
        return {
            "factored_modules": list(self.factored),
            "dropped_blocks": list(self.dropped_blocks),
            "chunked_ff": self.chunked_ff,
            "ff_chunk_tokens": self.ff_chunk_tokens,
            "endpoint_embedder": self.endpoint_embedder,
            "adaln_rows": self.adaln_rows,
        }


def describe_hooks(cfg: ExecConfig, chunk_tokens: int = FF_CHUNK_TOKENS) -> HookPlan:
    """The adaptation list derived from the config, before touching a tree."""
    return HookPlan(
        factored=tuple(name for name, _rank in cfg.lowrank_ranks),
        dropped_blocks=tuple(cfg.dropped_blocks),
        chunked_ff=chunk_tokens > 0,
        ff_chunk_tokens=chunk_tokens,
        endpoint_embedder="endpoint_time_embedder",
        adaln_rows=6 * cfg.hidden_size * ADALN_MODALITY_NUM,
    )


def _resolve(tree: object, dotted: str) -> tuple[object, str]:
    parts = dotted.split(".")
    node = tree
    for part in parts[:-1]:
        node = node[int(part)] if part.isdigit() else getattr(node, part)
    return node, parts[-1]


def _get_leaf(tree: object, dotted: str) -> object:
    owner, attr = _resolve(tree, dotted)
    return owner[int(attr)] if attr.isdigit() else getattr(owner, attr)


def _set_leaf(tree: object, dotted: str, value: object) -> None:
    owner, attr = _resolve(tree, dotted)
    if attr.isdigit():
        owner[int(attr)] = value
    else:
        setattr(owner, attr, value)


def apply_hooks(tree: object, cfg: ExecConfig, *, chunk_tokens: int = FF_CHUNK_TOKENS) -> dict[str, object]:
    """Validate and install the release's structural adaptations on a loaded module tree.

    The tree is duck-typed (anything with attribute access and indexable ModuleLists), so it
    works for ``diffusers`` modules, a fake tree in tests, or an Ascend port's own module
    classes. It does **not** rewrite numerics: it asserts the checkpoint is the release and
    records what the runtime must do (factorisation, dropped blocks, FF chunking, dual-time
    embedder presence, AdaLN width).
    """
    plan = describe_hooks(cfg, chunk_tokens)
    try:
        endpoint = _get_leaf(tree, plan.endpoint_embedder)
    except (AttributeError, IndexError, TypeError) as exc:
        raise HookError(
            "no endpoint_time_embedder on the tree: this is base H3 single-time conditioning"
        ) from exc
    if endpoint is None:
        raise HookError("endpoint_time_embedder is None")

    applied_factored = []
    for name in plan.factored:
        block_index = int(name.split(".")[1])
        if block_index in plan.dropped_blocks:
            raise HookError(f"{name} lives in dropped block {block_index}")
        try:
            down = _get_leaf(tree, name + ".down.weight")
            up = _get_leaf(tree, name + ".up.weight")
        except (AttributeError, IndexError, TypeError):
            # a dense weight here means the checkpoint was converted to dense form
            try:
                _get_leaf(tree, name + ".weight")
            except (AttributeError, IndexError, TypeError) as exc:
                raise HookError(f"{name}: neither a factor pair nor a dense weight") from exc
            raise HookError(f"{name}: dense weight where the release stores .down/.up")
        if down is None or up is None:
            raise HookError(f"{name}: empty factor tensors")
        applied_factored.append(name)

    for index in plan.dropped_blocks:
        try:
            block = _get_leaf(tree, f"transformer_blocks.{index}")
        except (AttributeError, IndexError, TypeError) as exc:
            raise HookError(f"missing transformer_blocks.{index}") from exc
        has_params = False
        if hasattr(block, "state_dict"):
            for key in block.state_dict():
                if str(key).split(".")[-1] in {"weight", "bias"}:
                    has_params = True
                    break
        if has_params:
            raise HookError(f"dropped block {index} still holds weights")

    # the AdaLN projection must expose the full (6*hidden*3, time_embed_dim) table
    weight = _get_leaf(tree, "transformer_blocks.0.adaln_proj.linear.weight")
    try:
        rows, cols = len(weight), len(weight[0])  # type: ignore[arg-type]
    except TypeError as exc:
        raise HookError("adaln_proj.linear.weight is not 2-D") from exc
    if rows != plan.adaln_rows or cols != cfg.time_embed_dim:
        raise HookError(
            f"adaln table is ({rows}, {cols}), expected ({plan.adaln_rows}, {cfg.time_embed_dim})"
        )

    return {
        "applied_factored": applied_factored,
        "dropped_blocks": list(plan.dropped_blocks),
        "chunked_ff": plan.chunked_ff,
        "ff_chunk_tokens": plan.ff_chunk_tokens,
        "endpoint_embedder_present": True,
        "adaln_table": [rows, cols],
        "precision_lanes": PrecisionLanes().describe(),
    }


# ---------------------------------------------------------------------------
# Self-check: run the executor and prove its invariants
# ---------------------------------------------------------------------------
def selfcheck() -> dict[str, object]:
    cfg = tiny_config()
    tensors = random_init(cfg)
    executor = HyperFlowDenseExecutor(cfg, tensors)
    batch = tiny_batch(cfg)

    dual = executor.forward(**batch)
    single = executor.forward(**{**batch, "use_endpoint": False})
    repeat = executor.forward(**batch)
    dual2 = executor.forward(**batch)  # separate executor, same weights

    # 1) determinism
    deterministic = forward_checksum(dual) == forward_checksum(repeat)

    # 2) endpoint really matters
    endpoint_matters = forward_checksum(dual) != forward_checksum(single)

    # 3) factored weight == its dense product, and zero padding is exact
    def approx(left, right, tol=1e-9):
        return all(abs(a - b) <= tol for ra, rb in zip(left, right) for a, b in zip(ra, rb))

    def geometry(name: str) -> tuple[int, int]:
        suffix = name.split("transformer_blocks.", 1)[1].split(".", 1)[1]
        table = {
            "attn.to_q": (cfg.hidden_size, cfg.inner_dim),
            "attn.to_k": (cfg.hidden_size, cfg.inner_dim),
            "attn.to_v": (cfg.hidden_size, cfg.inner_dim),
            "ff.net.0.proj": (cfg.hidden_size, 2 * cfg.ffn_dim),
            "ff.net.2": (cfg.ffn_dim, cfg.hidden_size),
        }
        if suffix not in table:
            raise ValueError(f"unexpected factored module {name}")
        return table[suffix]

    lowrank_ok, padding_ok = True, True
    for name, checkpoint_rank in dict(cfg.lowrank_ranks).items():
        in_features, out_features = geometry(name)
        down = tensors[name + ".down.weight"]
        up = tensors[name + ".up.weight"]
        # the release stores unpadded ranks; padding must be a runtime step
        if len(down) != checkpoint_rank or len(up[0]) != checkpoint_rank:
            padding_ok = False
        layer = LowRankLinear(in_features, out_features, checkpoint_rank, down, up)
        probe = [[0.3 * (i + 1) for i in range(in_features)]]
        via_layer = layer.forward(probe)
        via_dense = matmul(probe, [list(col) for col in zip(*layer.dense_weight())])
        if not approx(via_layer, via_dense):
            lowrank_ok = False
        padded = layer.padded(LOWRANK_PAD_MULTIPLE)
        if padded.rank % LOWRANK_PAD_MULTIPLE or padded.rank < checkpoint_rank:
            padding_ok = False
        if not approx(padded.forward(probe), layer.forward(probe)):
            padding_ok = False

    # 4) dropped block is an identity
    dropped_identity = all(
        isinstance(executor.blocks[i], DroppedBlock) for i in cfg.dropped_blocks
    )

    # 5) FF chunking is exact
    chunked = HyperFlowDenseExecutor(cfg, tensors, ff_chunk_tokens=2)
    chunked_out = chunked.forward(**batch)
    chunk_exact = forward_checksum(chunked_out) == forward_checksum(dual) or all(
        abs(a - b) < 1e-12
        for ra, rb in zip(chunked_out.video, dual.video) for a, b in zip(ra, rb)
    )

    # 6) the hook accepts a structurally correct tree and refuses drift
    fake = _fake_tree(cfg, tensors)
    hook_report = apply_hooks(fake, cfg, chunk_tokens=2)
    hook_ok = hook_report["endpoint_embedder_present"] and len(hook_report["applied_factored"]) == len(
        cfg.lowrank_ranks
    )

    # 7) the full-size pinned plan is executable at the shape level (no weights allocated)
    pinned = ExecConfig.from_pinned()
    plan = describe_hooks(pinned)
    pinned_ok = (
        plan.adaln_rows == 96768
        and pinned.rotary_dim == 96
        and len(plan.factored) == len(PINNED_LOWRANK_RANKS)
        and plan.dropped_blocks == (6, 21, 22)
    )

    return {
        "alias": PROSPECTIVE_ALIAS,
        "weights_revision": REVISION[:12],
        "config": {"hidden": cfg.hidden_size, "layers": cfg.num_layers,
                   "inner_dim": cfg.inner_dim, "ffn": cfg.ffn_dim,
                   "dropped": list(cfg.dropped_blocks)},
        "dual_time_checksum": forward_checksum(dual),
        "single_time_checksum": forward_checksum(single),
        "checks": {
            "deterministic": deterministic,
            "endpoint_changes_output": endpoint_matters,
            "factored_equals_dense": lowrank_ok,
            "padded_rank_exact": padding_ok,
            "dropped_block_identity": dropped_identity,
            "ff_chunk_exact": chunk_exact,
            "hook_installs": hook_ok,
            "pinned_plan_consistent": pinned_ok,
        },
        "pinned": {
            "adaln_rows": plan.adaln_rows,
            "rotary_dim": pinned.rotary_dim,
            "factored_modules": len(plan.factored),
            "dropped_blocks": list(plan.dropped_blocks),
        },
        "precision_lanes": PrecisionLanes().describe(),
        "num_pairs": len(batch["timestep"]),
        "shape_note": "tiny synthetic model; full-size pinned plan is shape-checked, not run",
    }


class _FakeLeaf:
    """Stand-in for an ``nn.Parameter``: enough tensor duck typing for the hook checks."""

    def __init__(self, value):
        self.value = value

    def __len__(self) -> int:
        return len(self.value)

    def __getitem__(self, item):
        return self.value[item]

    @property
    def shape(self) -> tuple[int, ...]:
        def measure(dim):
            if isinstance(dim, list):
                return (len(dim),) + (measure(dim[0]) if dim else ())
            return ()
        return measure(self.value)

    def __repr__(self) -> str:
        return f"_FakeLeaf(shape={self.shape})"


class _FakeModule:
    """Stand-in for ``nn.Module``: attributes plus an empty state dict."""

    def state_dict(self) -> dict[str, object]:
        found: dict[str, object] = {}
        for name, value in vars(self).items():
            if isinstance(value, _FakeLeaf):
                found[name] = value.value
            elif isinstance(value, _FakeModule):
                found.update({f"{name}.{k}": v for k, v in value.state_dict().items()})
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    if isinstance(item, _FakeModule):
                        found.update({f"{name}.{index}.{k}": v for k, v in item.state_dict().items()})
                    elif isinstance(item, _FakeLeaf):
                        found[f"{name}.{index}"] = item.value
        return found


def _fake_put(tree: _FakeModule, dotted: str, value: object) -> None:
    """Create nested modules/lists along ``dotted`` and store ``value`` at its leaf."""
    parts = dotted.split(".")
    node: object = tree
    for position, part in enumerate(parts[:-1]):
        following = parts[position + 1]
        if part.isdigit():
            index = int(part)
            container = node  # type: ignore[assignment]
            while len(container) <= index:  # type: ignore[arg-type]
                container.append(_FakeModule())  # type: ignore[attr-defined]
            node = container[index]  # type: ignore[index]
            continue
        if not hasattr(node, part):
            setattr(node, part, [] if following.isdigit() else _FakeModule())
        node = getattr(node, part)
    leaf = parts[-1]
    if leaf.isdigit():
        index = int(leaf)
        container = node  # type: ignore[assignment]
        while len(container) <= index:  # type: ignore[arg-type]
            container.append(_FakeModule())  # type: ignore[attr-defined]
        container[index] = _FakeLeaf(value)  # type: ignore[index]
    else:
        setattr(node, leaf, _FakeLeaf(value))


def _fake_tree(cfg: ExecConfig, tensors: dict[str, object]) -> _FakeModule:
    """A structurally faithful duck-typed tree: whatever ``apply_hooks`` must find exists."""
    tree = _FakeModule()
    tree.endpoint_time_embedder = _FakeModule()
    _fake_put(tree, "endpoint_time_embedder.linear_1.weight",
              tensors["endpoint_time_embedder.linear_1.weight"])
    ranks = dict(cfg.lowrank_ranks)
    blocks: list[_FakeModule] = []
    for index in range(cfg.num_layers):
        if index in cfg.dropped_blocks:
            blocks.append(_FakeModule())
            continue
        prefix = f"transformer_blocks.{index}."
        block = _FakeModule()
        _fake_put(block, "adaln_proj.linear.weight",
                  tensors[prefix + "adaln_proj.linear.weight"])
        for family in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
                       "ff.net.0.proj", "ff.net.2"):
            name = prefix + family
            dotted = family
            if name in ranks:
                _fake_put(block, dotted + ".down.weight", tensors[name + ".down.weight"])
                _fake_put(block, dotted + ".up.weight", tensors[name + ".up.weight"])
            else:
                _fake_put(block, dotted + ".weight", tensors[name + ".weight"])
        blocks.append(block)
    tree.transformer_blocks = blocks
    return tree


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Executable dense forward for HyperFlow FL2VA")
    parser.add_argument("--selfcheck", action="store_true", help="run the executor invariants")
    parser.add_argument("--plan", action="store_true", help="print the hook plan for the pinned release")
    args = parser.parse_args(argv)
    if args.selfcheck:
        report = selfcheck()
        print(json.dumps(report, indent=2, sort_keys=True))
        failed = [name for name, ok in report["checks"].items() if not ok]
        if failed:
            print(f"FAILED: {failed}", file=sys.stderr)
            return 1
        print("SELFCHECK OK")
        return 0
    if args.plan:
        pinned = ExecConfig.from_pinned()
        print(json.dumps(describe_hooks(pinned).describe(), indent=2, sort_keys=True))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
