#!/usr/bin/env python3
"""Torch-facing façade for HyperFlow H3 Flash FL2VA: lazy import, inventory audit, runtime.

Why a façade: this file must stay importable on machines without torch (it holds the
checkpoint contract, the base-model revision policy and the audit that runs against safetensors
headers), while the actual ``nn.Module`` graph lives in ``hyperflow_torch_model.py`` and is
imported only when torch is really needed.

Pinned to:
* weights ``VideoRebirthAI/hyperflow-h3-flash`` @ ``6834923e1a9ca4d15a2349a622b6677bea1404cb``
  (``fl2va_bf16``),
* sampler ``Video-Rebirth/hyperflow-h3-flash`` @ ``dc67ea77de7795a570a41f98dc97e48f66a5828b``.

Base-model revision policy (deliberately not assumed): upstream pins **no** base revision --
``pipeline.py:39`` defines ``BASE_MODEL = "MiniMaxAI/MiniMax-H3"`` and ``cli.py`` exposes
``--base-model`` without a revision, and the modular pipeline resolves components by name. So
this module refuses to guess: callers must pass an explicit base revision, and
``extract_snapshot_revision()`` records the one a staged Hugging Face snapshot actually has.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from hyperflow_fl2va_contract import (
    ADALN_MODALITY_NUM,
    DEFAULT_EVALUATIONS,
    FF_CHUNK_TOKENS,
    LOWRANK_PAD_MULTIPLE,
    PINNED_ARCH,
    PINNED_LOWRANK_RANKS,
    PROSPECTIVE_ALIAS,
    REPO,
    REVISION,
    SUPPORTED_EVALUATIONS,
    UPSTREAM_REPO,
    UPSTREAM_REVISION,
    build_row_time_pairs,
    dual_time_schedule,
    f32,
    plan_steps,
)

# ---------------------------------------------------------------------------
# Lazy torch
# ---------------------------------------------------------------------------
try:  # pragma: no cover - exercised on both kinds of machine
    import torch as _torch  # noqa: F401

    _TORCH_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover
    _torch = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc

TORCH_REQUIREMENT = "torch>=2.6"
TORCH_MISSING_REASON = (
    f"torch is not importable on this interpreter ({_TORCH_IMPORT_ERROR}); the HyperFlow Torch "
    f"runtime needs {TORCH_REQUIREMENT}. The numpy oracle and the checkpoint audit still run."
)


def torch_available() -> bool:
    """Whether the real torch runtime can be imported here."""
    return _TORCH_IMPORT_ERROR is None


def require_torch():
    """Return the torch module or raise with the exact requirement."""
    if _TORCH_IMPORT_ERROR is not None:
        raise RuntimeError(TORCH_MISSING_REASON) from _TORCH_IMPORT_ERROR
    return _torch


def load_model_module():
    """Import the real ``nn.Module`` graph (requires torch)."""
    require_torch()
    import hyperflow_torch_model as model_module

    return model_module


# ---------------------------------------------------------------------------
# Attention policy: explicit, injectable, never silently substituted
# ---------------------------------------------------------------------------
AttentionFn = Callable[["Any", "Any", "Any"], "Any"]


class AttentionBackendError(RuntimeError):
    """The requested attention backend is unknown or not proven on this device."""


def math_attention(query, key, value):
    """Reference dense attention over ``(B, H, S, D)``; deterministic, any device."""
    torch = require_torch()
    scale = 1.0 / math.sqrt(query.shape[-1])
    scores = (query * scale) @ key.transpose(-1, -2)
    weights = torch.softmax(scores.float(), dim=-1).to(query.dtype)
    return weights @ value


def sdpa_attention(query, key, value):
    """Generic PyTorch SDPA; only reachable after an explicit ``proven=True`` resolution."""
    torch = require_torch()
    return torch.nn.functional.scaled_dot_product_attention(
        query, key, value, dropout_p=0.0, is_causal=False
    )


_NAMED_BACKENDS: dict[str, AttentionFn] = {"math": math_attention, "sdpa": sdpa_attention}


def resolve_attention_backend(
    name: str | None = None,
    *,
    backend: AttentionFn | None = None,
    proven: bool = False,
) -> AttentionFn:
    """Resolve the attention implementation, refusing anything implicit.

    * ``backend=<callable>`` -- externally supplied target kernel (required on Ascend);
      returned as-is, the caller owns its correctness on that device.
    * ``name="math"`` -- the reference implementation (correct everywhere, not fast).
    * ``name="sdpa"`` -- generic SDPA; requires ``proven=True`` because it is *not* the Ascend
      flash-attention kernel and must be explicitly validated for the target device.
    * nothing / unknown -> :class:`AttentionBackendError`. There is no CPU fallback.
    """
    if backend is not None:
        if name is not None:
            raise AttentionBackendError("pass either a backend callable or a name, not both")
        if not callable(backend):
            raise AttentionBackendError("backend must be callable")
        return backend
    if name is None:
        raise AttentionBackendError(
            "no attention backend: pass attention_backend=<callable> for the target kernel "
            "(required on Ascend) or attention_backend_name='math' for the reference path"
        )
    if name not in _NAMED_BACKENDS:
        raise AttentionBackendError(
            f"unknown attention backend {name!r}; named backends are {sorted(_NAMED_BACKENDS)} "
            "and device kernels must be injected as callables"
        )
    if name == "sdpa" and not proven:
        raise AttentionBackendError(
            "sdpa is not the Ascend flash-attention kernel and is not proven on 910A; pass "
            "proven=True only after validating it on the target device, or inject the real "
            "target backend as a callable"
        )
    return _NAMED_BACKENDS[name]


# ---------------------------------------------------------------------------
# Base model revision: upstream has no pin, so we refuse to guess
# ---------------------------------------------------------------------------
BASE_MODEL_ID = "MiniMaxAI/MiniMax-H3"
#: Upstream evidence: ``pipeline.py:39`` ``BASE_MODEL = "MiniMaxAI/MiniMax-H3"``; ``cli.py``
#: passes ``--base-model`` through and ``init_pipeline`` resolves components by name.
BASE_MODEL_REVISION_PINNED_BY_UPSTREAM: str | None = None
BASE_MODEL_EVIDENCE = (
    f"{UPSTREAM_REPO}@{UPSTREAM_REVISION[:12]} src/hyperflow_h3_flash/pipeline.py:39 "
    "(BASE_MODEL = 'MiniMaxAI/MiniMax-H3', no revision argument) and cli.py --base-model"
)


class UnpinnedBaseRevision(RuntimeError):
    """The caller did not state which base MiniMax-H3 revision it staged."""


def require_base_revision(revision: str | None) -> str:
    """Return the base revision or refuse, naming the reason."""
    if revision is None or not str(revision).strip():
        raise UnpinnedBaseRevision(
            f"the release does not pin a base revision ({BASE_MODEL_EVIDENCE}); pass the exact "
            f"`MiniMaxAI/MiniMax-H3` commit you staged (or use extract_snapshot_revision() on "
            f"the staged snapshot directory) so the run is reproducible"
        )
    return str(revision).strip()


_SNAPSHOT_RE = re.compile(r"snapshots/([0-9a-f]{40})")


def extract_snapshot_revision(path: str) -> str | None:
    """Recover the commit of a staged huggingface_hub snapshot from its cache path."""
    match = _SNAPSHOT_RE.search(str(path))
    if match:
        return match.group(1)
    # a plain checkout may carry the commit in a refs file
    for candidate in ("refs/main", ".git/refs/heads/main", "revision.txt"):
        full = os.path.join(path, candidate)
        try:
            with open(full, "r", encoding="utf-8") as handle:
                value = handle.read().strip()
        except OSError:
            continue
        if re.fullmatch(r"[0-9a-f]{40}", value):
            return value
    return None


# ---------------------------------------------------------------------------
# Checkpoint inventory contract (torch-free; works on shapes/dtypes from headers)
# ---------------------------------------------------------------------------
#: Upstream ``_keep_in_fp32_modules`` substrings plus the HyperFlow additions.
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


def is_fp32_island(name: str) -> bool:
    return any(token in name for token in FP32_MODULE_SUBSTRINGS)


@dataclass(frozen=True)
class TensorContract:
    shape: tuple[int, ...]
    role: str  # "FP32" or "BODY"


def _linear(out_features: int, in_features: int, *, bias: bool = True) -> dict[str, TensorContract]:
    entries = {"weight": TensorContract((out_features, in_features), "BODY")}
    if bias:
        entries["bias"] = TensorContract((out_features,), "BODY")
    return entries


def expected_state_dict(spec=None, *, factorised: bool = True) -> dict[str, TensorContract]:
    """Every tensor a correct HyperFlow FL2VA checkpoint exposes, with shapes and roles."""
    if spec is None:
        spec = PINNED_ARCH
    ranks = dict(spec.lowrank_ranks) if factorised else {}
    inner_dim = spec.num_attention_heads * spec.attention_head_dim
    video_patch_dim = spec.in_channels * math.prod(spec.patch_size)
    expected: dict[str, TensorContract] = {}

    def add(prefix: str, entries: Mapping[str, TensorContract]) -> None:
        for name, contract in entries.items():
            role = "FP32" if is_fp32_island(f"{prefix}{name}") else contract.role
            expected[f"{prefix}{name}"] = TensorContract(contract.shape, role)

    add("proj_in.", _linear(spec.hidden_size, video_patch_dim))
    add("audio_proj_in.", _linear(spec.hidden_size, spec.audio_in_channels))
    add("context_embedder.", _linear(spec.hidden_size, spec.text_dim))
    for prefix in ("time_embedder.", "endpoint_time_embedder."):
        add(prefix + "linear_1.", _linear(spec.time_embed_hidden_dim, spec.freq_dim))
        add(prefix + "linear_2.", _linear(spec.time_embed_dim, spec.time_embed_hidden_dim))
    # time_proj has no parameters; rope.inv_freq is a non-persistent buffer
    for index in range(spec.num_refiner_layers):
        prefix = f"token_refiner.refiner_blocks.{index}."
        add(prefix + "norm1.", {"weight": TensorContract((spec.hidden_size,), "BODY")})
        add(prefix + "norm2.", {"weight": TensorContract((spec.hidden_size,), "BODY")})
        for family, out_features in (
            ("attn.to_q", inner_dim), ("attn.to_k", inner_dim),
            ("attn.to_v", inner_dim),
        ):
            add(prefix + family + ".", {"weight": TensorContract((out_features, spec.hidden_size), "BODY")})
        add(prefix + "attn.to_out.0.", {"weight": TensorContract((spec.hidden_size, inner_dim), "BODY")})
        add(prefix + "attn.norm_q.", {"weight": TensorContract((spec.attention_head_dim,), "BODY")})
        add(prefix + "attn.norm_k.", {"weight": TensorContract((spec.attention_head_dim,), "BODY")})
        add(prefix + "ff.net.0.proj.", {"weight": TensorContract((2 * spec.ffn_dim, spec.hidden_size), "BODY")})
        add(prefix + "ff.net.2.", {"weight": TensorContract((spec.hidden_size, spec.ffn_dim), "BODY")})
    add("token_refiner.final_norm.", {"weight": TensorContract((spec.hidden_size,), "BODY")})

    dropped = set(spec.dropped_blocks)
    for index in range(spec.num_layers):
        if index in dropped:
            continue
        prefix = f"transformer_blocks.{index}."
        add(prefix + "norm1.", {"weight": TensorContract((spec.hidden_size,), "BODY")})
        add(prefix + "norm2.", {"weight": TensorContract((spec.hidden_size,), "BODY")})
        for family, out_features, in_features in (
            ("attn.to_q", inner_dim, spec.hidden_size),
            ("attn.to_k", inner_dim, spec.hidden_size),
            ("attn.to_v", inner_dim, spec.hidden_size),
            ("attn.to_out.0", spec.hidden_size, inner_dim),
            ("ff.net.0.proj", 2 * spec.ffn_dim, spec.hidden_size),
            ("ff.net.2", spec.hidden_size, spec.ffn_dim),
        ):
            name = prefix + family
            if name in ranks:
                rank = int(ranks[name])
                add(name + ".", {
                    "down.weight": TensorContract((rank, in_features), "BODY"),
                    "up.weight": TensorContract((out_features, rank), "BODY"),
                })
            else:
                add(name + ".", {"weight": TensorContract((out_features, in_features), "BODY")})
        add(prefix + "attn.norm_q.", {"weight": TensorContract((spec.attention_head_dim,), "BODY")})
        add(prefix + "attn.norm_k.", {"weight": TensorContract((spec.attention_head_dim,), "BODY")})
        add(prefix + "adaln_proj.linear.", _linear(6 * spec.hidden_size * ADALN_MODALITY_NUM,
                                                   spec.time_embed_dim))
    add("norm_out.norm.", {"weight": TensorContract((spec.hidden_size,), "BODY")})
    add("norm_out.linear.", _linear(2 * spec.hidden_size, spec.time_embed_dim))
    add("proj_out.", _linear(video_patch_dim, spec.hidden_size))
    add("audio_proj_out.", _linear(spec.audio_in_channels, spec.hidden_size))
    return expected


def load_state_dict_strict(model: Any, state: Mapping[str, Any]) -> Any:
    """Load a release checkpoint into the Torch model, reporting key drift first.

    The model's parameter names are the release's checkpoint keys, so this must be a plain
    strict load. Any missing/unexpected key is reported as a diff instead of a truncated
    ``load_state_dict`` error, because that is the failure a staged run actually needs to see.
    """
    own = set(model.state_dict())
    given = set(state)
    missing = sorted(own - given)
    unexpected = sorted(given - own)
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint does not match the HyperFlow FL2VA module tree: "
            f"missing={missing[:12]} ({len(missing)}) "
            f"unexpected={unexpected[:12]} ({len(unexpected)})"
        )
    model.load_state_dict(state, strict=True)
    return model


def _describe_tensor(value: Any) -> tuple[tuple[int, ...] | None, str | None]:
    """Best-effort (shape, dtype) for a torch tensor, a header dict, or a fake."""
    if isinstance(value, Mapping):
        shape = value.get("shape")
        dtype = value.get("dtype")
        # Safetensors header tags differ from torch dtype string names.
        names = {"BF16":"bfloat16", "F16":"float16", "F32":"float32"}
        return (tuple(shape) if shape is not None else None), names.get(dtype, str(dtype) if dtype else None)
    shape_attr = getattr(value, "shape", None)
    dtype_attr = getattr(value, "dtype", None)
    shape = tuple(shape_attr) if shape_attr is not None else None
    if dtype_attr is not None:
        dtype = str(dtype_attr).replace("torch.", "")
    else:
        dtype = None
    return shape, dtype


def audit_state_dict(state: Mapping[str, Any], spec=None, *,
                     allow_bf16_body: bool = True) -> dict[str, Any]:
    """Verify a checkpoint inventory against the pinned architecture.

    ``state`` maps names to anything with ``.shape``/``.dtype`` (torch tensors) or to
    ``{"shape": [...], "dtype": "float16"}`` dicts. Returns a report; never raises for drift,
    so a staging script can print it.
    """
    expected = expected_state_dict(spec)
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    shape_errors, dtype_errors = [], []
    dtype_histogram: dict[str, int] = {}
    body_dtypes: set[str] = set()
    for name, contract in expected.items():
        if name not in state:
            continue
        shape, dtype = _describe_tensor(state[name])
        if shape != contract.shape:
            shape_errors.append({"name": name, "expected": list(contract.shape),
                                 "actual": list(shape) if shape is not None else None})
        if dtype is None:
            dtype_errors.append({"name": name, "role": contract.role, "actual": None})
            continue
        dtype_histogram[dtype] = dtype_histogram.get(dtype, 0) + 1
        if contract.role == "FP32":
            if dtype not in {"float32", "float"}:
                dtype_errors.append({"name": name, "role": "FP32", "actual": dtype})
        else:
            body_dtypes.add(dtype)
            allowed = {"float16", "bfloat16"} if allow_bf16_body else {"float16"}
            if dtype not in allowed:
                dtype_errors.append(
                    {"name": name, "role": "BODY", "actual": dtype,
                     "expected": sorted(allowed)}
                )
    heads = {
        "video": all(key in state for key in ("proj_out.weight", "proj_out.bias")),
        "audio": all(key in state for key in ("audio_proj_out.weight", "audio_proj_out.bias")),
    }
    endpoint_embedder = any("endpoint_time_embedder" in name for name in state)
    dropped_weights = [
        name for name in state
        if any(name.startswith(f"transformer_blocks.{index}.") for index in set(
            (spec.dropped_blocks if spec is not None else PINNED_ARCH.dropped_blocks)
        ))
    ]
    factored_modules = sorted({name.rsplit(".", 2)[0] for name in expected
                               if name.endswith((".down.weight", ".up.weight"))})
    dense_where_factored = [f"{module}.weight" for module in factored_modules
                            if f"{module}.weight" in state]
    return {
        "ok": not (missing or unexpected or shape_errors or dtype_errors or dropped_weights
                   or dense_where_factored or not all(heads.values()) or not endpoint_embedder),
        "tensors_expected": len(expected),
        "tensors_seen": len(state),
        "missing": missing[:20],
        "missing_count": len(missing),
        "unexpected": unexpected[:20],
        "unexpected_count": len(unexpected),
        "shape_errors": shape_errors[:20],
        "dtype_errors": dtype_errors[:20],
        "dtype_histogram": dtype_histogram,
        "body_dtypes": sorted(body_dtypes),
        "heads": heads,
        "endpoint_time_embedder": endpoint_embedder,
        "dropped_block_weights": dropped_weights[:20],
        "dense_weights_where_factored": dense_where_factored[:20],
        "factored_modules": len(factored_modules),
        "fp32_islands": sum(1 for contract in expected.values() if contract.role == "FP32"),
        "loader_precision_contract": {
            "fp32_islands_must_be_float32": True,
            "body_accepts": ["bfloat16", "float16"] if allow_bf16_body else ["float16"],
            "reason": "release body is bf16; the FP16 candidate converts it, FP32 islands stay",
        },
    }


# ---------------------------------------------------------------------------
# Split clocks: video and audio advance on their own sigma ladders
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SplitClock:
    """The two modality clocks of one request, from the pinned 4/6/8-step schedule."""

    evaluations: int
    video_sigmas: tuple[float, ...]
    audio_sigmas: tuple[float, ...]
    pairs: tuple[tuple[float, float, float, float], ...]

    @classmethod
    def pinned(cls, evaluations: int = DEFAULT_EVALUATIONS) -> "SplitClock":
        schedule = dual_time_schedule(evaluations)
        return cls(
            evaluations=schedule.evaluations,
            video_sigmas=schedule.video_sigmas,
            audio_sigmas=schedule.audio_sigmas,
            pairs=tuple(
                (pair.video_t, pair.video_r, pair.audio_t, pair.audio_r)
                for pair in schedule.pairs
            ),
        )

    def row_plan(self, **kwargs) -> tuple:
        """Per-row ``(t, r, indices)`` plan, the contract's pinned builder."""
        return plan_steps(evaluations=self.evaluations, **kwargs)


def torch_batch(
    clock: SplitClock,
    *,
    video_latents,
    audio_latents,
    encoder_hidden_states,
    token_tags,
    position_ids,
    video_indices,
    audio_indices,
    text_indices,
    step: int = 0,
    num_condition_video_rows: int = 0,
    keyframe_noise_aug: float | None = None,
    spec=PINNED_ARCH,
) -> dict[str, Any]:
    """Marshal one pinned forward for an unpadded CPU T2VA/FL2VA document.

    Consume the caller's native layout and already-packed media, not arbitrary
    pair indices. MiniMax-H3's layout is [text, keyframe, target audio, target
    video], with the condition rows first in ``video_latents``. The caller owns
    RoPE geometry, conditioning noise, and updating only the target rows; this
    bridge neither changes the inputs nor implements a padded attention backend.
    CPU-only until target-side layout validation and FP64 positions are proven
    without per-step readbacks. ``spec`` defaults to the released architecture;
    small CPU fixtures may supply their own widths.
    """
    torch = require_torch()
    if (not isinstance(clock, SplitClock) or type(clock.evaluations) is not int
            or clock.evaluations not in SUPPORTED_EVALUATIONS
            or clock != SplitClock.pinned(clock.evaluations)):
        raise ValueError("clock must match the pinned HyperFlow 4/6/8-step schedule")
    if type(step) is not int or not 0 <= step < clock.evaluations:
        raise ValueError(f"step must be an integer in 0..{clock.evaluations - 1}, got {step!r}")

    inputs = {
        "video_latents": video_latents, "audio_latents": audio_latents,
        "encoder_hidden_states": encoder_hidden_states, "position_ids": position_ids,
        "token_tags": token_tags, "video_indices": video_indices,
        "audio_indices": audio_indices, "text_indices": text_indices,
    }
    for name, tensor in inputs.items():
        if not torch.is_tensor(tensor) or tensor.layout != torch.strided:
            raise ValueError(f"{name} must be a strided Torch tensor")
    device = video_latents.device
    for name, tensor in inputs.items():
        if tensor.device.type != "cpu" or tensor.device != device:
            raise ValueError(f"{name} must share the CPU device; the packed-row bridge is CPU-only")

    def row_count(name, width, dtypes):
        tensor = inputs[name]
        if (tensor.ndim not in (2, 3) or (tensor.ndim == 3 and tensor.shape[0] != 1)
                or tensor.shape[-2] < 1 or tensor.shape[-1] != width):
            raise ValueError(f"{name} must have shape [rows, {width}] or [1, rows, {width}] with nonempty rows")
        if tensor.dtype not in dtypes:
            raise ValueError(f"{name} must keep its input dtype in {dtypes}, got {tensor.dtype}")
        return tensor.shape[-2]

    video_rows = row_count("video_latents", spec.in_channels * math.prod(spec.patch_size), (torch.float32,))
    audio_rows = row_count("audio_latents", spec.audio_in_channels, (torch.float32,))
    # The published text encoder supplies its own conditioning dtype. Do not
    # cast it here or conflate the source's BF16 lane with 910A acceptance.
    text_rows = row_count("encoder_hidden_states", spec.text_dim, (torch.float16, torch.bfloat16, torch.float32))
    condition_rows = num_condition_video_rows
    if type(condition_rows) is not int or not 0 <= condition_rows < video_rows:
        raise ValueError("num_condition_video_rows must leave at least one target video row")
    if (condition_rows and keyframe_noise_aug is None) or (
            keyframe_noise_aug is not None and (
                type(keyframe_noise_aug) not in (int, float) or not 0 <= keyframe_noise_aug <= 1)):
        raise ValueError("keyframe_noise_aug must be explicit for anchors and in [0, 1]")

    seq_len = text_rows + video_rows + audio_rows
    if position_ids.shape != (seq_len, 3) or position_ids.dtype != torch.float64:
        raise ValueError("position_ids must be the unpadded FP64 [sequence_length, 3] rotary grid")
    if token_tags.shape != (seq_len,) or token_tags.dtype != torch.int64:
        raise ValueError("token_tags must be an unpadded int64 row vector")

    audio_start = text_rows + condition_rows
    video_start = audio_start + audio_rows
    expected_rows = {
        "text_indices": list(range(text_rows)),
        "audio_indices": list(range(audio_start, video_start)),
        "video_indices": list(range(text_rows, audio_start)) + list(range(video_start, seq_len)),
    }
    for name, expected in expected_rows.items():
        tensor = inputs[name]
        if tensor.dtype != torch.int64 or tensor.shape != (len(expected),) or tensor.tolist() != expected:
            raise ValueError(f"{name} must be the int64 positions in [text, keyframe, audio, video] order")

    # Source: MiniMaxH3PrepareLayoutStep and MiniMaxH3FL2VATextEncoderStep
    # (Diffusers v0.40.0). A vision token in the text prefix keeps its VIDEO
    # AdaLN tag (0) but still follows the video *target* clock as a text row.
    tags = token_tags.tolist()
    allowed_text_tags = (0, 1) if condition_rows else (1,)
    if (any(tag not in allowed_text_tags for tag in tags[:text_rows])
            or any(tag != 0 for tag in tags[text_rows:audio_start] + tags[video_start:])
            or any(tag != 2 for tag in tags[audio_start:video_start])):
        raise ValueError("token_tags differ from H3 modality tags (VIDEO=0, TEXT=1, AUDIO=2)")

    video_t, video_r, audio_t, audio_r = clock.pairs[step]
    unique_t, unique_r, row_indices = build_row_time_pairs(
        video_indices=expected_rows["video_indices"], audio_indices=expected_rows["audio_indices"],
        num_condition_video_rows=condition_rows, num_condition_audio_rows=0, num_text_tokens=text_rows,
        video_time=(video_t, video_r), audio_time=(audio_t, audio_r),
        # The publisher writes FP32 rows before unique(..., dim=0); round the
        # condition time before pair deduplication as well as at materialization.
        condition_video_timestep=f32(max(video_t, keyframe_noise_aug or 0.0)),
    )
    return {
        "hidden_states": video_latents,
        "audio_hidden_states": audio_latents,
        "encoder_hidden_states": encoder_hidden_states,
        "timestep": torch.tensor(unique_t, dtype=torch.float32, device=device),
        "endpoint_timestep": torch.tensor(unique_r, dtype=torch.float32, device=device),
        "timestep_indices": torch.tensor(row_indices, dtype=torch.int64, device=device),
        "token_tags": token_tags,
        "position_ids": position_ids,
        "video_indices": video_indices,
        "audio_indices": audio_indices,
        "text_indices": text_indices,
    }


def build_runtime(
    *,
    attention_backend: Callable[..., Any] | None = None,
    attention_backend_name: str | None = None,
    attention_proven: bool = False,
    device: str = "cpu",
    dtype: str = "float32",
    spec=None,
    ff_chunk_tokens: int = FF_CHUNK_TOKENS,
):
    """Build the resident model with an explicitly chosen attention implementation."""
    torch = require_torch()
    model_module = load_model_module()
    spec = spec or model_module.HyperFlowArchSpec.from_pinned()
    torch_dtype = getattr(torch, dtype)
    model = model_module.build_model(
        spec,
        attention_backend_name=attention_backend_name,
        attention_backend=attention_backend,
        attention_proven=attention_proven,
        device=torch.device(device),
        dtype=torch_dtype,
        ff_chunk_tokens=ff_chunk_tokens,
    )
    model_module.random_init_(model)
    return model


# ---------------------------------------------------------------------------
# Self-test / audit CLI
# ---------------------------------------------------------------------------
def _self_test() -> dict[str, Any]:
    torch = require_torch()
    model_module = load_model_module()
    spec = model_module.mini_spec()
    model = model_module.build_model(spec, attention_backend_name="math", device="cpu")
    model_module.random_init_(model)
    batch = model_module.mini_batch(DEFAULT_EVALUATIONS)

    with torch.no_grad():
        video, audio = model(**batch)
        again_video, again_audio = model(**batch)
    deterministic = bool(torch.equal(video, again_video) and torch.equal(audio, again_audio))
    heads = {
        "video_shape": list(video.shape),
        "audio_shape": list(audio.shape),
        "video_finite": bool(torch.isfinite(video).all()),
        "audio_finite": bool(torch.isfinite(audio).all()),
    }

    endpoint_matters = False
    with torch.no_grad():
        try:
            model(**{**batch, "endpoint_timestep": None})
        except ValueError:
            endpoint_matters = True

    factored_ok = True
    for module in model.modules():
        if isinstance(module, model_module.LowRankLinear):
            dense = module.dense_weight()
            probe = torch.randn(1, module.in_features)
            if not torch.allclose(module(probe), probe @ dense.T, atol=1e-6):
                factored_ok = False
            padded = module.rank % LOWRANK_PAD_MULTIPLE == 0
            if not padded:
                factored_ok = False

    resident = model.assert_resident("cpu")
    clock = SplitClock.pinned()
    return {
        "alias": PROSPECTIVE_ALIAS,
        "weights": f"{REPO}@{REVISION[:12]}",
        "sampler": f"{UPSTREAM_REPO}@{UPSTREAM_REVISION[:12]}",
        "torch": torch.__version__,
        "spec": {"hidden": spec.hidden_size, "layers": spec.num_layers,
                 "inner_dim": spec.inner_dim, "dropped": list(spec.dropped_blocks)},
        "checks": {
            "forward_ran": heads["video_finite"] and heads["audio_finite"],
            "deterministic": deterministic,
            "endpoint_required": endpoint_matters,
            "factored_equals_dense_and_padded": factored_ok,
            "no_cpu_offload": resident["cpu_weight_offload"] is False,
        },
        "heads": heads,
        "resident": resident,
        "split_clock": {
            "evaluations": clock.evaluations,
            "video_sigmas": list(clock.video_sigmas),
            "audio_sigmas": list(clock.audio_sigmas),
        },
        "unverified": [
            "mini weights only; real checkpoint load not exercised",
            "reference attention (math) only; target kernel must be injected",
            "no pipeline/text encoder/VAE, no TP execution, no fit claim",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HyperFlow FL2VA torch runtime façade")
    parser.add_argument("--self-test", action="store_true",
                        help="run the mini Torch model end to end (requires torch)")
    parser.add_argument("--audit", metavar="JSON",
                        help="audit a safetensors inventory JSON: {name: {shape, dtype}}")
    parser.add_argument("--mini", action="store_true",
                        help="with --audit, use the mini spec (host smoke test)")
    parser.add_argument("--plan", action="store_true", help="print the inventory/runtime plan")
    parser.add_argument("--base-revision", metavar="SHA",
                        help="staged MiniMaxAI/MiniMax-H3 commit (required for a real run)")
    args = parser.parse_args(argv)

    if args.self_test:
        if not torch_available():
            print(json.dumps({"error": TORCH_MISSING_REASON, "torch_available": False}, indent=2))
            return 3
        report = _self_test()
        print(json.dumps(report, indent=2, sort_keys=True))
        failed = [name for name, ok in report["checks"].items() if not ok]
        if failed:
            print(f"FAILED: {failed}", file=sys.stderr)
            return 1
        print("TORCH SELF-TEST OK")
        return 0

    if args.audit:
        with open(args.audit, "r", encoding="utf-8") as handle:
            state = json.load(handle)
        spec = None
        if args.mini:
            require_torch()
            spec = load_model_module().mini_spec()
        report = audit_state_dict(state, spec)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["ok"] else 1

    if args.plan:
        expected = expected_state_dict()
        base = (
            {"base_model": BASE_MODEL_ID, "revision": require_base_revision(args.base_revision),
             "evidence": BASE_MODEL_EVIDENCE}
            if args.base_revision
            else {"base_model": BASE_MODEL_ID, "revision": None,
                  "warning": "upstream pins no revision; a real run must pass --base-revision",
                  "evidence": BASE_MODEL_EVIDENCE}
        )
        print(json.dumps({
            "alias": PROSPECTIVE_ALIAS,
            "weights": f"{REPO}@{REVISION}",
            "sampler": f"{UPSTREAM_REPO}@{UPSTREAM_REVISION}",
            "torch_available": torch_available(),
            "tensors_expected": len(expected),
            "fp32_islands": sum(1 for c in expected.values() if c.role == "FP32"),
            "factored_modules": len(PINNED_ARCH.lowrank_ranks),
            "supported_evaluations": list(SUPPORTED_EVALUATIONS),
            "ff_chunk_tokens": FF_CHUNK_TOKENS,
            "base_model": base,
        }, indent=2, sort_keys=True))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())