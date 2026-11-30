#!/usr/bin/env python3
"""Vectorized NumPy mirror of the HyperFlow FL2VA forward — a parity oracle, not the runtime.

The deployable implementation is ``hyperflow_torch_model.py``. This file exists so the same
formulas can be executed on a machine without torch (this Mac) and compared tensor-for-tensor
with the Torch model on a machine that has torch. It is complementary by construction: the
tests use it to (a) cross-check the already-tested pure-Python executor and (b) check Torch on
the host.

Formulas are the pinned ones: dual-time ``cur + gate*(endpoint-cur)``; AdaLN
``linear(silu(temb))`` over ``16 -> 6*hidden*3`` flattened to ``(-1, 6*hidden)`` and indexed by
``timestep_indices*3+token_tags``; final AdaLN ``chunk(2)`` shift/scale; factored
``up(down(x))``; SwiGLU ``value*silu(gate)``; 3-axis RoPE with pass-through tail; full
non-causal attention over one packed sequence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hyperflow_fl2va_contract import ADALN_MODALITY_NUM


def timestep_embedding(timesteps: np.ndarray, dim: int, flip_sin_to_cos: bool = True,
                       downscale_freq_shift: float = 0.0,
                       max_period: float = 10000.0) -> np.ndarray:
    half = dim // 2
    exponent = -math.log(max_period) * np.arange(half, dtype=np.float32) / (
        half - downscale_freq_shift
    )
    emb = np.exp(exponent).astype(np.float32)
    emb = timesteps.astype(np.float32)[:, None] * emb[None, :]
    emb = np.concatenate([np.sin(emb), np.cos(emb)], axis=-1)
    if flip_sin_to_cos:
        emb = np.concatenate([emb[:, half:], emb[:, :half]], axis=-1)
    return emb


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(np.square(x, dtype=np.float64), axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * weight


def linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    out = x @ weight.T
    return out + bias if bias is not None else out


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


@dataclass
class OracleSpec:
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

    @classmethod
    def from_object(cls, obj) -> "OracleSpec":
        """Build from any spec-like object (Torch spec, executor config, PINNED_ARCH)."""
        return cls(
            hidden_size=obj.hidden_size,
            num_layers=obj.num_layers,
            num_refiner_layers=getattr(obj, "num_refiner_layers", 0),
            num_attention_heads=obj.num_attention_heads,
            attention_head_dim=obj.attention_head_dim,
            ffn_dim=obj.ffn_dim,
            in_channels=obj.in_channels,
            audio_in_channels=obj.audio_in_channels,
            patch_size=tuple(obj.patch_size),
            text_dim=obj.text_dim,
            freq_dim=obj.freq_dim,
            time_embed_hidden_dim=obj.time_embed_hidden_dim,
            time_embed_dim=obj.time_embed_dim,
            rope_freq_dim=obj.rope_freq_dim,
            rope_theta=obj.rope_theta,
            norm_eps=obj.norm_eps,
            qk_norm_eps=obj.qk_norm_eps,
            final_norm_eps=obj.final_norm_eps,
            hyperflow_gate=obj.hyperflow_gate,
            dropped_blocks=tuple(obj.dropped_blocks),
            lowrank_ranks=tuple(obj.lowrank_ranks),
        )

    @classmethod
    def from_exec_config(cls, cfg) -> "OracleSpec":
        return cls(
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            num_refiner_layers=0,  # the pure-Python executor has no text refiner
            num_attention_heads=cfg.num_attention_heads,
            attention_head_dim=cfg.attention_head_dim,
            ffn_dim=cfg.ffn_dim,
            in_channels=cfg.in_channels,
            audio_in_channels=cfg.audio_in_channels,
            patch_size=cfg.patch_size,
            text_dim=cfg.text_dim,
            freq_dim=cfg.freq_dim,
            time_embed_hidden_dim=cfg.time_embed_hidden_dim,
            time_embed_dim=cfg.time_embed_dim,
            rope_freq_dim=cfg.rope_freq_dim,
            rope_theta=cfg.rope_theta,
            norm_eps=cfg.norm_eps,
            qk_norm_eps=cfg.qk_norm_eps,
            final_norm_eps=cfg.final_norm_eps,
            hyperflow_gate=cfg.hyperflow_gate,
            dropped_blocks=cfg.dropped_blocks,
            lowrank_ranks=cfg.lowrank_ranks,
        )


def rename_exec_weights(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Executor and Torch model share the release's flat key names, so this is a copy.

    Kept as an explicit seam: if either side ever renames a module, the parity tests fail on
    the key diff instead of silently comparing the wrong tensors.
    """
    return dict(weights)


def kwargs_from_exec_batch(batch: dict) -> dict:
    """Translate the pure-Python executor's batch names to the Torch forward's names."""
    return {
        "hidden_states": batch["video_latents"],
        "audio_hidden_states": batch["audio_latents"],
        "encoder_hidden_states": batch["encoder_hidden_states"],
        "timestep": batch["timestep"],
        "endpoint_timestep": batch["endpoint_timestep"],
        "timestep_indices": batch["timestep_indices"],
        "token_tags": batch["token_tags"],
        "position_ids": batch["position_ids"],
        "video_indices": batch["video_indices"],
        "audio_indices": batch["audio_indices"],
        "text_indices": batch["text_indices"],
    }


class NumpyOracle:
    """Vectorized forward with the Torch model's call structure."""

    def __init__(self, spec: OracleSpec, weights: dict[str, np.ndarray]):
        self.spec = spec
        self.w = {name: np.asarray(value, dtype=np.float64) for name, value in weights.items()}
        self.ranks = dict(spec.lowrank_ranks)

    # -- pieces -------------------------------------------------------------
    def _time_embedding(self, prefix: str, timesteps: np.ndarray) -> np.ndarray:
        emb = timestep_embedding(timesteps, self.spec.freq_dim).astype(np.float64)
        hidden = linear(emb, self.w[f"{prefix}.linear_1.weight"], self.w[f"{prefix}.linear_1.bias"])
        hidden = silu(hidden)
        return linear(hidden, self.w[f"{prefix}.linear_2.weight"],
                      self.w[f"{prefix}.linear_2.bias"])

    def conditioning(self, timesteps: np.ndarray, endpoints: np.ndarray) -> np.ndarray:
        current = self._time_embedding("time_embedder", timesteps)
        endpoint = self._time_embedding("endpoint_time_embedder", endpoints)
        return current + self.spec.hyperflow_gate * (endpoint - current)

    def _modulation_matrix(self, prefix: str, temb: np.ndarray) -> np.ndarray:
        weight = self.w[f"{prefix}.linear.weight"]
        bias = self.w[f"{prefix}.linear.bias"]
        return linear(silu(temb), weight, bias)

    def adaln(self, prefix: str, temb: np.ndarray) -> dict[str, np.ndarray]:
        modulated = self._modulation_matrix(prefix, temb)
        modulated = modulated.reshape(-1, 6 * self.spec.hidden_size)
        parts = np.split(modulated, 6, axis=-1)
        return dict(zip(("shift_msa", "scale_msa", "gate_msa",
                         "shift_mlp", "scale_mlp", "gate_mlp"), parts))

    @staticmethod
    def adaln_indices(timestep_indices: np.ndarray, token_tags: np.ndarray) -> np.ndarray:
        return timestep_indices.astype(np.int64) * ADALN_MODALITY_NUM + token_tags.astype(np.int64)

    def ada_out(self, hidden: np.ndarray, temb: np.ndarray,
                timestep_indices: np.ndarray) -> np.ndarray:
        projected = linear(silu(temb), self.w["norm_out.linear.weight"],
                           self.w["norm_out.linear.bias"])
        shift, scale = np.split(projected, 2, axis=-1)
        normed = rms_norm(hidden, self.w["norm_out.norm.weight"], self.spec.final_norm_eps)
        return normed * (1.0 + scale[timestep_indices]) + shift[timestep_indices]

    def _lowrank_weight(self, name: str, out_features: int, in_features: int) -> np.ndarray:
        up = self.w[f"{name}.up.weight"]
        down = self.w[f"{name}.down.weight"]
        return up @ down

    def _project(self, x: np.ndarray, name: str, out_features: int) -> np.ndarray:
        if f"{name}.down.weight" in self.w:
            return x @ self._lowrank_weight(name, out_features, x.shape[-1]).T
        return x @ self.w[f"{name}.weight"].T

    def _ff(self, proj_name: str, down_name: str, x: np.ndarray) -> np.ndarray:
        """SwiGLU: proj -> chunk -> value * silu(gate) -> down."""
        if f"{proj_name}.down.weight" in self.w:
            projected = self._project(x, proj_name, 2 * self.spec.ffn_dim)
        else:
            projected = x @ self.w[f"{proj_name}.weight"].T
        value, gate = np.split(projected, 2, axis=-1)
        gated = value * silu(gate)
        if f"{down_name}.down.weight" in self.w:
            return self._project(gated, down_name, self.spec.hidden_size)
        return gated @ self.w[f"{down_name}.weight"].T

    def rope(self, position_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inv_freq = 1.0 / (
            self.spec.rope_theta
            ** (np.arange(0, 2 * self.spec.rope_freq_dim, 2, dtype=np.float64)
               / (2 * self.spec.rope_freq_dim))
        )
        freqs = position_ids.astype(np.float64)[:, :, None] * inv_freq[None, None, :]
        freqs = np.concatenate([freqs[:, 0], freqs[:, 1], freqs[:, 2]], axis=-1)
        freqs = np.concatenate([freqs, freqs], axis=-1)
        return np.cos(freqs), np.sin(freqs)

    @staticmethod
    def apply_rotary(hidden: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        rotary_dim = cos.shape[-1]
        rotary, passthrough = hidden[..., :rotary_dim], hidden[..., rotary_dim:]
        first, second = np.split(rotary, 2, axis=-1)
        rotated = np.concatenate([-second, first], axis=-1)
        rotary = rotary * cos[:, None, :] + rotated * sin[:, None, :]
        return np.concatenate([rotary, passthrough], axis=-1)

    def attention(self, prefix: str, hidden: np.ndarray, cos: np.ndarray,
                  sin: np.ndarray) -> np.ndarray:
        spec = self.spec
        heads, dim_head = spec.num_attention_heads, spec.attention_head_dim
        inner = heads * dim_head
        query = self._project(hidden, f"{prefix}.to_q", inner)
        key = self._project(hidden, f"{prefix}.to_k", inner)
        value = self._project(hidden, f"{prefix}.to_v", inner)
        query = query.reshape(len(hidden), heads, dim_head)
        key = key.reshape(len(hidden), heads, dim_head)
        value = value.reshape(len(hidden), heads, dim_head)
        query = rms_norm(query, self.w[f"{prefix}.norm_q.weight"], spec.qk_norm_eps)
        key = rms_norm(key, self.w[f"{prefix}.norm_k.weight"], spec.qk_norm_eps)
        query = self.apply_rotary(query, cos, sin)
        key = self.apply_rotary(key, cos, sin)
        scale = 1.0 / math.sqrt(dim_head)
        out = np.zeros_like(value)
        for head in range(heads):
            scores = (query[:, head, :] * scale) @ key[:, head, :].T
            out[:, head, :] = softmax(scores) @ value[:, head, :]
        merged = out.reshape(len(hidden), inner)
        return self._project(merged, f"{prefix}.to_out.0", self.spec.hidden_size)

    def block(self, index: int, hidden: np.ndarray, temb: np.ndarray,
              adaln_indices: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        prefix = f"transformer_blocks.{index}"
        mod = self.adaln(f"{prefix}.adaln_proj", temb)
        spec = self.spec

        residual = hidden
        normed = rms_norm(hidden, self.w[f"{prefix}.norm1.weight"], spec.norm_eps)
        normed = normed * (1.0 + mod["scale_msa"][adaln_indices]) + mod["shift_msa"][adaln_indices]
        hidden = residual + mod["gate_msa"][adaln_indices] * self.attention(
            f"{prefix}.attn", normed, cos, sin
        )

        residual = hidden
        normed = rms_norm(hidden, self.w[f"{prefix}.norm2.weight"], spec.norm_eps)
        normed = normed * (1.0 + mod["scale_mlp"][adaln_indices]) + mod["shift_mlp"][adaln_indices]
        return residual + mod["gate_mlp"][adaln_indices] * self._ff(
            f"{prefix}.ff.net.0.proj", f"{prefix}.ff.net.2", normed
        )

    def refiner(self, text: np.ndarray) -> np.ndarray:
        spec = self.spec
        for index in range(spec.num_refiner_layers):
            prefix = f"token_refiner.refiner_blocks.{index}"
            normed = rms_norm(text, self.w[f"{prefix}.norm1.weight"], spec.norm_eps)
            text = text + self.attention_no_rope(f"{prefix}.attn", normed)
            normed = rms_norm(text, self.w[f"{prefix}.norm2.weight"], spec.norm_eps)
            projected = normed @ self.w[f"{prefix}.ff.net.0.proj.weight"].T
            value, gate = np.split(projected, 2, axis=-1)
            text = text + ((value * silu(gate)) @ self.w[f"{prefix}.ff.net.2.weight"].T)
        return rms_norm(text, self.w["token_refiner.final_norm.weight"], spec.final_norm_eps)

    def attention_no_rope(self, prefix: str, hidden: np.ndarray) -> np.ndarray:
        spec = self.spec
        heads, dim_head = spec.num_attention_heads, spec.attention_head_dim
        inner = heads * dim_head
        query = self._project(hidden, f"{prefix}.to_q", inner)
        key = self._project(hidden, f"{prefix}.to_k", inner)
        value = self._project(hidden, f"{prefix}.to_v", inner)
        query = rms_norm(query.reshape(len(hidden), heads, dim_head),
                         self.w[f"{prefix}.norm_q.weight"], spec.qk_norm_eps)
        key = rms_norm(key.reshape(len(hidden), heads, dim_head),
                       self.w[f"{prefix}.norm_k.weight"], spec.qk_norm_eps)
        value = value.reshape(len(hidden), heads, dim_head)
        scale = 1.0 / math.sqrt(dim_head)
        out = np.zeros_like(value)
        for head in range(heads):
            scores = (query[:, head, :] * scale) @ key[:, head, :].T
            out[:, head, :] = softmax(scores) @ value[:, head, :]
        return self._project(out.reshape(len(hidden), inner), f"{prefix}.to_out.0",
                             self.spec.hidden_size)

    # -- packed forward -----------------------------------------------------
    def forward(self, *, hidden_states, audio_hidden_states, encoder_hidden_states,
                timestep, endpoint_timestep, timestep_indices, token_tags, position_ids,
                video_indices, audio_indices, text_indices):
        spec = self.spec
        cos, sin = self.rope(np.asarray(position_ids))
        video = linear(np.asarray(hidden_states), self.w["proj_in.weight"],
                       self.w["proj_in.bias"])
        audio = linear(np.asarray(audio_hidden_states), self.w["audio_proj_in.weight"],
                       self.w["audio_proj_in.bias"])
        text = linear(np.asarray(encoder_hidden_states), self.w["context_embedder.weight"],
                      self.w["context_embedder.bias"])
        if spec.num_refiner_layers:
            text = self.refiner(text)

        seq = len(position_ids)
        packed = np.zeros((seq, spec.hidden_size), dtype=np.float64)
        packed[np.asarray(text_indices)] = text
        packed[np.asarray(video_indices)] = video
        packed[np.asarray(audio_indices)] = audio

        temb = self.conditioning(np.asarray(timestep, dtype=np.float64),
                                 np.asarray(endpoint_timestep, dtype=np.float64))
        adaln_indices = self.adaln_indices(np.asarray(timestep_indices),
                                           np.asarray(token_tags))
        for index in range(spec.num_layers):
            if index in spec.dropped_blocks:
                continue
            packed = self.block(index, packed, temb, adaln_indices, cos, sin)

        packed = self.ada_out(packed, temb, np.asarray(timestep_indices))
        video_out = linear(packed, self.w["proj_out.weight"], self.w["proj_out.bias"])[
            np.asarray(video_indices)
        ]
        audio_out = linear(packed, self.w["audio_proj_out.weight"],
                           self.w["audio_proj_out.bias"])[np.asarray(audio_indices)]
        return video_out, audio_out