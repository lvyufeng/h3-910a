#!/usr/bin/env python3
"""Real Torch module graph for HyperFlow H3 Flash FL2VA-14B (requires ``torch``).

This is the deployable model, not a scratch reference: every module name matches the pinned
release's checkpoint keys (``transformer_blocks.7.attn.to_q.down.weight``,
``ff.net.0.proj.weight``, ``time_embedder.linear_1.weight`` ...), so a strict
``load_state_dict`` of the real shards is the intended path. The numpy oracle next door is
only a parity check for machines without torch.

Architecture, line for line from the pinned sources:

* ``Video-Rebirth/hyperflow-h3-flash`` @ ``dc67ea77``: ``schedule.py`` (grids, ``r_i = 1 -
  sigma_{i+1}``, per-row pairs), ``blocks.py`` (one ``(t, r)`` triple per step), and
  ``transformer.py`` (``time_embedding`` mix, ``LowRankLinear``, ``ChunkedFeedForward``,
  ``DroppedBlock``, forward order).
* ``diffusers`` ``transformer_minimax_h3.py``: ``MiniMaxH3AdaLayerNormModulation`` /
  ``MiniMaxH3AdaLayerNormOut``, ``MiniMaxH3Attention`` (q/k RMSNorm per head, 3-axis RoPE,
  full non-causal attention over one packed sequence), ``MiniMaxH3TokenRefiner``,
  ``MiniMaxH3TransformerBlock``; ``models/activations.py::SwiGLU`` (value * silu(gate));
  ``models/attention.py::FeedForward`` (``net = [SwiGLU, Dropout, Linear]``).

Attention is **injectable and never silently substituted**: ``resolve_attention_backend`` has
no default, unknown names raise, and generic ``sdpa`` refuses to run unless the caller
explicitly asserts it is proven on the target device. On a 910A an external Ascend attention
kernel must be injected; there is no CPU fallback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn

from hyperflow_fl2va_contract import (
    ADALN_MODALITY_NUM,
    FF_CHUNK_TOKENS,
    LOWRANK_PAD_MULTIPLE,
)
from hyperflow_torch import (
    AttentionBackendError,
    AttentionFn,
    math_attention,
    resolve_attention_backend,
    sdpa_attention,
)


# ---------------------------------------------------------------------------
# Time conditioning
# ---------------------------------------------------------------------------
def timestep_embedding(
    timesteps: Tensor,
    dim: int,
    flip_sin_to_cos: bool = True,
    downscale_freq_shift: float = 0.0,
    max_period: float = 10000.0,
) -> Tensor:
    """``diffusers.models.embeddings.get_timestep_embedding``; H3 uses flip=True, shift=0."""
    if dim % 2:
        raise ValueError("embedding dim must be even")
    half = dim // 2
    exponent = -math.log(max_period) * torch.arange(
        half, dtype=torch.float32, device=timesteps.device
    ) / (half - downscale_freq_shift)
    emb = torch.exp(exponent)
    emb = timesteps.to(torch.float32)[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half:], emb[:, :half]], dim=-1)
    return emb


class TimeProj(nn.Module):
    """The parameter-free sinusoidal projection (``Timesteps`` in diffusers)."""

    def __init__(self, freq_dim: int):
        super().__init__()
        self.freq_dim = freq_dim

    def forward(self, timesteps: Tensor) -> Tensor:
        return timestep_embedding(timesteps, self.freq_dim)


class TimestepEmbedding(nn.Module):
    """``linear_1 -> SiLU -> linear_2``, matching the released checkpoint keys."""

    def __init__(self, in_channels: int, time_embed_dim: int, out_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, out_dim)

    def forward(self, sample: Tensor) -> Tensor:
        return self.linear_2(self.act(self.linear_1(sample)))


class DualTimeTimeEmbedding(nn.Module):
    """``transformer.py::time_embedding``: ``cur + gate * (endpoint - cur)``."""

    def __init__(self, freq_dim: int, time_embed_hidden_dim: int, time_embed_dim: int,
                 gate: float):
        super().__init__()
        self.freq_dim = freq_dim
        self.hyperflow_gate = gate
        self.time_proj = TimeProj(freq_dim)
        self.time_embedder = TimestepEmbedding(freq_dim, time_embed_hidden_dim, time_embed_dim)
        self.endpoint_time_embedder = TimestepEmbedding(
            freq_dim, time_embed_hidden_dim, time_embed_dim
        )

    def forward(self, timestep: Tensor, endpoint_timestep: Tensor) -> Tensor:
        if endpoint_timestep.shape != timestep.shape:
            raise ValueError(
                f"endpoint_timestep {list(endpoint_timestep.shape)} != timestep "
                f"{list(timestep.shape)}"
            )
        dtype = self.time_embedder.linear_1.weight.dtype
        current = self.time_embedder(self.time_proj(timestep).to(dtype))
        endpoint = self.endpoint_time_embedder(self.time_proj(endpoint_timestep).to(dtype))
        return current + self.hyperflow_gate * (endpoint - current)


# ---------------------------------------------------------------------------
# AdaLN (per (pair, modality) modulation; final per-pair norm)
# ---------------------------------------------------------------------------
class AdaLNModulation(nn.Module):
    """``MiniMaxH3AdaLayerNormModulation``: six modulations for every (pair, modality)."""

    ORDER = ("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp")

    def __init__(self, hidden_size: int, time_embed_dim: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(time_embed_dim, 6 * hidden_size * ADALN_MODALITY_NUM, bias=True)

    def forward(self, temb: Tensor) -> tuple[Tensor, ...]:
        modulated = self.linear(torch.nn.functional.silu(temb).to(self.linear.weight.dtype))
        modulated = modulated.view(-1, 6 * self.hidden_size)
        return modulated.chunk(6, dim=-1)


class AdaLNOut(nn.Module):
    """``MiniMaxH3AdaLayerNormOut``: ``hidden * (1 + scale) + shift`` per row."""

    def __init__(self, hidden_size: int, time_embed_dim: int, eps: float):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.linear = nn.Linear(time_embed_dim, 2 * hidden_size, bias=True)

    def forward(self, hidden_states: Tensor, temb: Tensor,
                timestep_indices: Tensor) -> Tensor:
        shift, scale = self.linear(
            torch.nn.functional.silu(temb).to(self.linear.weight.dtype)
        ).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (
            1.0 + scale.index_select(0, timestep_indices)
        ) + shift.index_select(0, timestep_indices)


# ---------------------------------------------------------------------------
# Factored linear + SwiGLU feed-forward
# ---------------------------------------------------------------------------
class LowRankLinear(nn.Module):
    """``up(down(x))`` at the config's unpadded rank; ``pad_rank`` zero-pads to 64."""

    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.up(self.down(hidden_states))

    @torch.no_grad()
    def pad_rank(self, multiple: int = LOWRANK_PAD_MULTIPLE) -> bool:
        target = -(-self.rank // multiple) * multiple
        if target == self.rank:
            return False
        extra = target - self.rank
        down, up = self.down.weight, self.up.weight
        self.down.weight = nn.Parameter(
            torch.cat([down, down.new_zeros(extra, down.shape[1])]), requires_grad=False
        )
        self.up.weight = nn.Parameter(
            torch.cat([up, up.new_zeros(up.shape[0], extra)], dim=1), requires_grad=False
        )
        self.down.out_features = self.up.in_features = self.rank = target
        return True

    def dense_weight(self) -> Tensor:
        return self.up.weight @ self.down.weight


class SwiGLUProj(nn.Module):
    """``proj -> chunk -> value * silu(gate)``; the first half is the value."""

    def __init__(self, hidden_size: int, ffn_dim: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, 2 * ffn_dim, bias=False)
        self.activation = nn.SiLU()

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = self.proj(hidden_states)
        value, gate = hidden_states.chunk(2, dim=-1)
        return value * self.activation(gate)


class FeedForward(nn.Module):
    """``diffusers`` ``FeedForward(activation_fn="swiglu", bias=False)`` net layout.

    ``chunk_tokens`` bounds the activation size exactly like upstream
    ``ChunkedFeedForward``: every module here is token-wise, so slicing rows cannot change the
    function (only the rounding of a bigger GEMM, as upstream notes).
    """

    def __init__(self, hidden_size: int, ffn_dim: int, chunk_tokens: int = 0):
        super().__init__()
        self.net = nn.ModuleList(
            [SwiGLUProj(hidden_size, ffn_dim), nn.Dropout(0.0),
             nn.Linear(ffn_dim, hidden_size, bias=False)]
        )
        self.chunk_tokens = chunk_tokens

    def _forward(self, hidden_states: Tensor) -> Tensor:
        for module in self.net:
            hidden_states = module(hidden_states)
        return hidden_states

    def forward(self, hidden_states: Tensor) -> Tensor:
        tokens = hidden_states.shape[-2]
        if not self.chunk_tokens or tokens <= self.chunk_tokens:
            return self._forward(hidden_states)
        output = hidden_states.new_empty(*hidden_states.shape[:-1], self.net[-1].out_features)
        for start in range(0, tokens, self.chunk_tokens):
            stop = start + self.chunk_tokens
            output[..., start:stop, :] = self._forward(hidden_states[..., start:stop, :])
        return output


# ---------------------------------------------------------------------------
# Rotary positions, attention, packed block
# ---------------------------------------------------------------------------
def apply_rotary_emb(hidden_states: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the leading channels of every head, pass the tail through."""
    rotary_dim = cos.shape[-1]
    rotary, passthrough = hidden_states[..., :rotary_dim], hidden_states[..., rotary_dim:]
    cos = cos.to(hidden_states.dtype)[None, :, None, :]
    sin = sin.to(hidden_states.dtype)[None, :, None, :]
    first, second = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    rotary = rotary * cos + rotated * sin
    return torch.cat((rotary, passthrough), dim=-1)


class RotaryPosEmbed(nn.Module):
    """3-axis RoPE over the packed ``(t, h, w)`` grid; ``inv_freq`` is a FP32 buffer."""

    def __init__(self, rope_freq_dim: int, rope_theta: float = 10000.0):
        super().__init__()
        self.rope_freq_dim = rope_freq_dim
        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        position_ids = position_ids.to(torch.float32)
        freqs = position_ids.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        freqs_t, freqs_h, freqs_w = freqs.unbind(dim=1)
        freqs = torch.cat((freqs_t, freqs_h, freqs_w), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()


class Attention(nn.Module):
    """``MiniMaxH3Attention`` with an injected backend; q/k RMSNorm then 3-axis RoPE."""

    def __init__(self, hidden_size: int, heads: int, dim_head: int, qk_norm_eps: float,
                 attention_backend: AttentionFn):
        super().__init__()
        self.heads = heads
        self.head_dim = dim_head
        self.inner_dim = heads * dim_head
        self.to_q = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.to_k = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.to_v = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.norm_q = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.to_out = nn.ModuleList(
            [nn.Linear(self.inner_dim, hidden_size, bias=False), nn.Dropout(0.0)]
        )
        self.attention_backend = attention_backend

    def forward(self, hidden_states: Tensor,
                rotary_emb: tuple[Tensor, Tensor] | None = None) -> Tensor:
        batch, seq, _ = hidden_states.shape
        query = self.to_q(hidden_states).unflatten(-1, (self.heads, self.head_dim))
        key = self.to_k(hidden_states).unflatten(-1, (self.heads, self.head_dim))
        value = self.to_v(hidden_states).unflatten(-1, (self.heads, self.head_dim))
        query = self.norm_q(query)
        key = self.norm_k(key)
        if rotary_emb is not None:
            query = apply_rotary_emb(query, *rotary_emb)
            key = apply_rotary_emb(key, *rotary_emb)
        # backend contract: (B, H, S, D) in, (B, H, S, D) out
        output = self.attention_backend(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        )
        if output.shape[0] != batch or output.shape[-1] != self.head_dim:
            raise AttentionBackendError(
                f"attention backend returned {tuple(output.shape)}, expected "
                f"(B={batch}, H, S={seq}, D={self.head_dim})"
            )
        output = output.transpose(1, 2).flatten(2, 3).type_as(query)
        return self.to_out[1](self.to_out[0](output))


class DroppedBlock(nn.Module):
    """A removed block: identity with no parameters."""

    def forward(self, hidden_states: Tensor, *_args: object, **_kwargs: object) -> Tensor:
        return hidden_states


class TransformerBlock(nn.Module):
    """``MiniMaxH3TransformerBlock``: pre-norm attention + FF, AdaLN-modulated per row."""

    def __init__(self, hidden_size: int, heads: int, dim_head: int, ffn_dim: int,
                 time_embed_dim: int, norm_eps: float, qk_norm_eps: float,
                 attention_backend: AttentionFn, chunk_tokens: int = 0):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = Attention(hidden_size, heads, dim_head, qk_norm_eps, attention_backend)
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = FeedForward(hidden_size, ffn_dim, chunk_tokens=chunk_tokens)
        self.adaln_proj = AdaLNModulation(hidden_size, time_embed_dim)

    def forward(self, hidden_states: Tensor, temb: Tensor, adaln_indices: Tensor,
                rotary_emb: tuple[Tensor, Tensor] | None) -> Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)

        residual = hidden_states
        normed = self.norm1(hidden_states)
        normed = normed * (
            1.0 + scale_msa.index_select(0, adaln_indices)
        ) + shift_msa.index_select(0, adaln_indices)
        hidden_states = residual + gate_msa.index_select(0, adaln_indices) * self.attn(
            normed, rotary_emb
        )

        residual = hidden_states
        normed = self.norm2(hidden_states)
        normed = normed * (
            1.0 + scale_mlp.index_select(0, adaln_indices)
        ) + shift_mlp.index_select(0, adaln_indices)
        return residual + gate_mlp.index_select(0, adaln_indices) * self.ff(normed)


class TokenRefinerBlock(nn.Module):
    """Plain pre-norm block over the text stream: no AdaLN, no RoPE."""

    def __init__(self, hidden_size: int, heads: int, dim_head: int, ffn_dim: int,
                 norm_eps: float, qk_norm_eps: float, attention_backend: AttentionFn):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = Attention(hidden_size, heads, dim_head, qk_norm_eps, attention_backend)
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = FeedForward(hidden_size, ffn_dim)

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        return hidden_states + self.ff(self.norm2(hidden_states))


class TokenRefiner(nn.Module):
    def __init__(self, hidden_size: int, heads: int, dim_head: int, ffn_dim: int,
                 num_layers: int, norm_eps: float, qk_norm_eps: float,
                 final_norm_eps: float, attention_backend: AttentionFn):
        super().__init__()
        self.refiner_blocks = nn.ModuleList(
            [
                TokenRefinerBlock(hidden_size, heads, dim_head, ffn_dim, norm_eps,
                                  qk_norm_eps, attention_backend)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(hidden_size, eps=final_norm_eps)

    def forward(self, hidden_states: Tensor) -> Tensor:
        for block in self.refiner_blocks:
            hidden_states = block(hidden_states)
        return self.final_norm(hidden_states)


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
@dataclass
class HyperFlowArchSpec:
    """Shape/behaviour spec; ``from_pinned()`` derives the real release's values."""

    hidden_size: int
    num_layers: int
    num_refiner_layers: int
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
    lowrank_ranks: tuple[tuple[str, int], ...]

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @property
    def video_patch_dim(self) -> int:
        return self.in_channels * math.prod(self.patch_size)

    @property
    def rotary_dim(self) -> int:
        return 2 * 3 * self.rope_freq_dim

    @classmethod
    def from_pinned(cls) -> "HyperFlowArchSpec":
        from hyperflow_fl2va_contract import PINNED_ARCH

        arch = PINNED_ARCH
        return cls(
            hidden_size=arch.hidden_size,
            num_layers=arch.num_layers,
            num_refiner_layers=arch.num_refiner_layers,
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


class HyperFlowTransformer3DModel(nn.Module):
    """Packed-sequence HyperFlow H3 Flash transformer (FL2VA partition)."""

    def __init__(self, spec: HyperFlowArchSpec, attention_backend: AttentionFn,
                 ff_chunk_tokens: int = FF_CHUNK_TOKENS):
        super().__init__()
        self.spec = spec
        self.attention_backend = attention_backend
        self.ff_chunk_tokens = ff_chunk_tokens

        self.proj_in = nn.Linear(spec.video_patch_dim, spec.hidden_size, bias=True)
        self.audio_proj_in = nn.Linear(spec.audio_in_channels, spec.hidden_size, bias=True)
        self.context_embedder = nn.Linear(spec.text_dim, spec.hidden_size, bias=True)

        # Upstream keeps these as direct attributes (transformer.py: self.time_embedder,
        # self.endpoint_time_embedder), so the state-dict keys match the release exactly.
        self.time_proj = TimeProj(spec.freq_dim)
        self.time_embedder = TimestepEmbedding(
            spec.freq_dim, spec.time_embed_hidden_dim, spec.time_embed_dim
        )
        self.endpoint_time_embedder = TimestepEmbedding(
            spec.freq_dim, spec.time_embed_hidden_dim, spec.time_embed_dim
        )

        self.rope = RotaryPosEmbed(spec.rope_freq_dim, spec.rope_theta)
        self.token_refiner = TokenRefiner(
            spec.hidden_size, spec.num_attention_heads, spec.attention_head_dim, spec.ffn_dim,
            spec.num_refiner_layers, spec.norm_eps, spec.qk_norm_eps,
            spec.final_norm_eps, attention_backend,
        )

        dropped = set(spec.dropped_blocks)
        blocks: list[nn.Module] = []
        for index in range(spec.num_layers):
            blocks.append(
                DroppedBlock() if index in dropped
                else TransformerBlock(
                    spec.hidden_size, spec.num_attention_heads, spec.attention_head_dim,
                    spec.ffn_dim, spec.time_embed_dim, spec.norm_eps, spec.qk_norm_eps,
                    attention_backend, chunk_tokens=ff_chunk_tokens,
                )
            )
        self.transformer_blocks = nn.ModuleList(blocks)

        self.norm_out = AdaLNOut(spec.hidden_size, spec.time_embed_dim, spec.final_norm_eps)
        self.proj_out = nn.Linear(spec.hidden_size, spec.video_patch_dim, bias=True)
        self.audio_proj_out = nn.Linear(spec.hidden_size, spec.audio_in_channels, bias=True)

    def time_embedding(self, timestep: Tensor, endpoint_timestep: Tensor) -> Tensor:
        """Upstream ``transformer.py::time_embedding``: shared sinusoid, two MLPs, gated mix."""
        if endpoint_timestep.shape != timestep.shape:
            raise ValueError(
                f"endpoint_timestep {list(endpoint_timestep.shape)} != timestep "
                f"{list(timestep.shape)}"
            )
        dtype = self.time_embedder.linear_1.weight.dtype
        current = self.time_embedder(self.time_proj(timestep).to(dtype))
        endpoint = self.endpoint_time_embedder(self.time_proj(endpoint_timestep).to(dtype))
        return current + self.spec.hyperflow_gate * (endpoint - current)

    # -- authoring helpers --------------------------------------------------
    def apply_lowrank_factors(self) -> int:
        """Replace the linears the release factorises with ``LowRankLinear`` shells."""
        replaced = 0
        for name, rank in self.spec.lowrank_ranks:
            owner_name, _, attr = name.rpartition(".")
            owner = self.get_submodule(owner_name)
            # ``attn.to_out.0`` lives in an nn.ModuleList: attribute access cannot reach it
            if attr.isdigit():
                dense = owner[int(attr)]
            else:
                dense = getattr(owner, attr)
            if not isinstance(dense, nn.Linear) or dense.bias is not None:
                raise TypeError(f"{name} is not a bias-free nn.Linear")
            layer = LowRankLinear(dense.in_features, dense.out_features, int(rank))
            if attr.isdigit():
                owner[int(attr)] = layer
            else:
                setattr(owner, attr, layer)
            replaced += 1
        for layer in self.modules():
            if isinstance(layer, LowRankLinear):
                layer.pad_rank(LOWRANK_PAD_MULTIPLE)
        return replaced

    # -- forward: the pinned signature --------------------------------------
    def forward(
        self,
        hidden_states: Tensor,
        audio_hidden_states: Tensor,
        encoder_hidden_states: Tensor,
        timestep: Tensor,
        timestep_indices: Tensor,
        token_tags: Tensor,
        position_ids: Tensor,
        video_indices: Tensor,
        audio_indices: Tensor,
        text_indices: Tensor,
        endpoint_timestep: Tensor | None = None,
        return_dict: bool = False,
    ):
        if endpoint_timestep is None:
            raise ValueError(
                "HyperFlow H3 Flash needs `endpoint_timestep`, the endpoint r of every (t, r) "
                "pair: it is a few-step model and has no single-time mode."
            )
        # Upstream always sees a batch axis (the packed sequence is one document per request).
        # A packed single request is naturally written as [L, D]; accept both that and [B, L, D]
        # and hand the internals one shape.
        unbatched = any(t.dim() == 2 for t in
                        (hidden_states, audio_hidden_states, encoder_hidden_states))
        for name, value in (("hidden_states", hidden_states),
                            ("audio_hidden_states", audio_hidden_states),
                            ("encoder_hidden_states", encoder_hidden_states)):
            if value.dim() not in (2, 3):
                raise ValueError(f"{name} must be (L, D) or (B, L, D), got {tuple(value.shape)}")
        if unbatched:
            hidden_states = hidden_states.unsqueeze(0) if hidden_states.dim() == 2 else hidden_states
            audio_hidden_states = (
                audio_hidden_states.unsqueeze(0) if audio_hidden_states.dim() == 2
                else audio_hidden_states
            )
            encoder_hidden_states = (
                encoder_hidden_states.unsqueeze(0) if encoder_hidden_states.dim() == 2
                else encoder_hidden_states
            )
        batch_size = hidden_states.shape[0]
        for name, value in (("hidden_states", hidden_states),
                            ("audio_hidden_states", audio_hidden_states),
                            ("encoder_hidden_states", encoder_hidden_states)):
            if value.shape[0] != batch_size:
                raise ValueError(f"{name} batch {value.shape[0]} != {batch_size}")
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(f"position_ids must be (seq, 3), got {list(position_ids.shape)}")
        sequence_length = position_ids.shape[0]
        if tuple(token_tags.shape) != (sequence_length,) or tuple(
            timestep_indices.shape
        ) != (sequence_length,):
            raise ValueError("token_tags and timestep_indices must both be (seq,)")
        timestep_indices = timestep_indices.to(torch.long)
        token_tags = token_tags.to(torch.long)
        video_indices = video_indices.to(torch.long)
        audio_indices = audio_indices.to(torch.long)
        text_indices = text_indices.to(torch.long)
        if token_tags.min() < 0 or int(token_tags.max()) >= ADALN_MODALITY_NUM:
            raise ValueError(f"token_tags must be in 0..{ADALN_MODALITY_NUM - 1}")
        if int(timestep_indices.max()) >= int(timestep.shape[0]):
            raise ValueError("timestep_indices point past the (t, r) pair table")

        rotary_emb = self.rope(position_ids)

        video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        audio_embeds = self.audio_proj_in(
            audio_hidden_states.to(self.audio_proj_in.weight.dtype)
        )
        text_embeds = self.context_embedder(
            encoder_hidden_states.to(self.context_embedder.weight.dtype)
        )
        text_embeds = self.token_refiner(text_embeds)

        packed = text_embeds.new_zeros(
            (text_embeds.shape[0], sequence_length, text_embeds.shape[-1])
        )
        packed = packed.index_copy(1, text_indices, text_embeds)
        packed = packed.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
        packed = packed.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))

        temb = self.time_embedding(timestep, endpoint_timestep)
        adaln_indices = timestep_indices * ADALN_MODALITY_NUM + token_tags
        for block in self.transformer_blocks:
            packed = block(packed, temb, adaln_indices, rotary_emb)

        packed = self.norm_out(packed, temb, timestep_indices).to(
            self.proj_out.weight.dtype
        )
        video_output = self.proj_out(packed).index_select(1, video_indices)
        audio_output = self.audio_proj_out(packed).index_select(1, audio_indices)
        if unbatched:
            video_output = video_output.squeeze(0)
            audio_output = audio_output.squeeze(0)
        if return_dict:
            return {"sample": video_output, "audio_sample": audio_output}
        return video_output, audio_output

    # -- residency ----------------------------------------------------------
    @torch.no_grad()
    def assert_resident(self, device: torch.device | str, *, require_no_offload: bool = True
                        ) -> dict[str, object]:
        """Fail if any weight is off-device, meta, or hooked for CPU offload."""
        target = torch.device(device)
        off_device, meta, hooked, total_bytes = [], [], [], 0
        for name, parameter in self.named_parameters():
            total_bytes += parameter.numel() * parameter.element_size()
            if parameter.device.type == "meta":
                meta.append(name)
            elif parameter.device != target:
                off_device.append(f"{name}@{parameter.device}")
            if require_no_offload:
                for attr in ("_hf_hook", "hook"):
                    if getattr(parameter, attr, None) is not None:
                        hooked.append(name)
                        break
        if off_device or meta or hooked:
            raise RuntimeError(
                f"residency check failed: off_device={off_device[:8]} meta={meta[:8]} "
                f"offload_hooks={hooked[:8]}"
            )
        return {
            "device": str(target),
            "parameters": sum(1 for _ in self.parameters()),
            "weight_bytes": total_bytes,
            "weight_gib": round(total_bytes / 2**30, 3),
            "cpu_weight_offload": False,
        }


def build_model(
    spec: HyperFlowArchSpec | None = None,
    *,
    attention_backend_name: str | None = None,
    attention_backend: AttentionFn | None = None,
    attention_proven: bool = False,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    ff_chunk_tokens: int = FF_CHUNK_TOKENS,
    lowrank: bool = True,
) -> HyperFlowTransformer3DModel:
    """Build the model with an explicitly supplied attention implementation."""
    spec = spec or HyperFlowArchSpec.from_pinned()
    backend = resolve_attention_backend(
        attention_backend_name, backend=attention_backend, proven=attention_proven
    )
    model = HyperFlowTransformer3DModel(spec, backend, ff_chunk_tokens=ff_chunk_tokens)
    if lowrank:
        model.apply_lowrank_factors()
    model = model.to(device)
    if dtype is not None:
        model = model.to(dtype)
    model.eval()
    return model


@torch.no_grad()
def random_init_(model: HyperFlowTransformer3DModel, seed: int = 20261201,
                 std: float = 0.02) -> None:
    """Deterministic small weights so the model can be smoke-tested without a checkpoint."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for name, parameter in model.named_parameters():
        if name.endswith((".norm.weight", "norm1.weight", "norm2.weight",
                          "norm_q.weight", "norm_k.weight", "final_norm.weight")):
            parameter.fill_(1.0)
        elif "adaln_proj" in name or name.endswith("weight"):
            parameter.normal_(0.0, std, generator=generator)
        else:
            parameter.zero_()


def mini_spec() -> HyperFlowArchSpec:
    """A small but structurally faithful spec for CPU smoke tests."""
    return HyperFlowArchSpec(
        hidden_size=8,
        num_layers=3,
        num_refiner_layers=1,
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


def mini_batch(steps: int = 6, step: int = 0) -> dict[str, Tensor]:
    """A synthetic packed batch for ONE evaluation, built from the contract's row plan.

    Row layout: 2 text rows, 2 video patch rows, 1 audio row (indices 0..4). The ``(t, r)``
    pairs and ``timestep_indices`` come from ``plan_steps`` so the model is exercised with the
    same structure ``FlashSetTimestepsStep`` hands ``FlashLoopDenoiser``.
    """
    from hyperflow_fl2va_contract import plan_steps

    plan = plan_steps(
        evaluations=steps,
        video_indices=[2, 3],
        audio_indices=[4],
        num_text_tokens=2,
    )[step]
    return {
        "hidden_states": torch.tensor([[0.1], [0.2]]),
        "audio_hidden_states": torch.tensor([[0.05]]),
        "encoder_hidden_states": torch.tensor(
            [[0.2, -0.1, 0.3, 0.05], [0.0, 0.1, -0.2, 0.4]]
        ),
        "timestep": torch.tensor(plan.unique_t, dtype=torch.float32),
        "endpoint_timestep": torch.tensor(plan.unique_r, dtype=torch.float32),
        "timestep_indices": torch.tensor(plan.row_indices, dtype=torch.long),
        "token_tags": torch.tensor([0, 0, 1, 1, 2], dtype=torch.long),
        "position_ids": torch.tensor(
            [[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 1, 0], [1, 1, 0]], dtype=torch.long
        ),
        "video_indices": torch.tensor([2, 3], dtype=torch.long),
        "audio_indices": torch.tensor([4], dtype=torch.long),
        "text_indices": torch.tensor([0, 1], dtype=torch.long),
    }