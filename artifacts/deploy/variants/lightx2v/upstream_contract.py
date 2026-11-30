#!/usr/bin/env python3
"""Pinned facts from the upstream loader this integration must agree with.

Everything here is transcribed from ``vllm_omni/diffusion/models/minimax_h3/lora.py``
at upstream revision ``8656334235`` (read-only fetch; the file is not vendored).
Nothing is inferred: where upstream derives a rule from vLLM internals rather
than stating it, that rule is marked as *convention* and is never presented as
proven locally.

Why pin facts at all: the deployed runtime is v0.30, which predates this loader.
Two integration routes were possible -- a private source overlay that adds v1.2
support to v0.30, or an offline compose that merges the adapter into checkpoint
shards.  The overlay cannot be verified from this repository (v0.30's ``lora.py``
is a server file, and the overlay would have to reproduce mixed-rank buffers,
per-target alphas, the fc1 gate/up swap and the v1.2 shift override blind).  The
offline route is verifiable here because every input it needs -- tensor names,
shapes, ranks, alphas, fnord row grouping -- is now pinned.  So this module backs
the offline route and the oracle, and the overlay is explicitly *not* attempted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

#: Upstream revision the contract below was read from.
UPSTREAM_REVISION: Final = "8656334235"
UPSTREAM_PATH: Final = "vllm_omni/diffusion/models/minimax_h3/lora.py"

# --- model dimensions (upstream module constants) ---------------------------
HIDDEN_SIZE: Final = 5376
ATTENTION_INNER_SIZE: Final = 7168
FFN_HIDDEN_SIZE: Final = 14336
TIME_EMBED_DIM: Final = 2688

#: Fused native shapes, as reported by the round-122 base checkpoint header.
NATIVE_FUSED_SHAPES: Final = {
    "blocks.{i}.attn.qkv_proj.weight": (3 * ATTENTION_INNER_SIZE, HIDDEN_SIZE),   # 21504 x 5376
    "blocks.{i}.mlp.fc1.weight": (2 * FFN_HIDDEN_SIZE, HIDDEN_SIZE),              # 28672 x 5376
}

# --- adapter contract -------------------------------------------------------
TURBO_RANK: Final = 128
TURBO_DEFAULT_ALPHA: Final = 8.0
ALPHA_SUFFIX: Final = ".alpha"
LORA_A_SUFFIX: Final = ".lora_A.default.weight"
LORA_B_SUFFIX: Final = ".lora_B.default.weight"

NAME_RE: Final = re.compile(
    r"^minimax_h3_(?P<task>fl2v|ref2v)_turbo_(?P<steps>\d+)step"
    r"_v\d+\.\d+(?P<res>_768p)?(?:_bf16)?\.safetensors$"
)
VIDEO_SHIFT_768P: Final = 6.0
VIDEO_SHIFT_544P: Final = 12.0
AUDIO_SHIFT: Final = 3.0
#: v1.2 breaks the 768p=6 rule and returns to the base model's shift.
V1_2_8STEP_FILENAME: Final = "minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors"
VIDEO_SHIFT_BY_NAME: Final = {V1_2_8STEP_FILENAME: 12.0}

#: Diffusers-layout raw targets, per block; 50 transformer blocks + 2 refiner
#: blocks = 312 rank-128 pairs for the published FL2VA artifacts.
RAW_TARGET_SUFFIXES: Final = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
)
BLOCK_PREFIXES: Final = (("transformer_blocks", 50), ("token_refiner.refiner_blocks", 2))

#: (input_dim, output_dim) of each raw target, from upstream ``_TURBO_TARGET_DIMS``.
RAW_TARGET_DIMS: Final = {
    "attn.to_q": (HIDDEN_SIZE, ATTENTION_INNER_SIZE),
    "attn.to_k": (HIDDEN_SIZE, ATTENTION_INNER_SIZE),
    "attn.to_v": (HIDDEN_SIZE, ATTENTION_INNER_SIZE),
    "attn.to_out.0": (ATTENTION_INNER_SIZE, HIDDEN_SIZE),
    "ff.net.0.proj": (HIDDEN_SIZE, 2 * FFN_HIDDEN_SIZE),
    "ff.net.2": (FFN_HIDDEN_SIZE, HIDDEN_SIZE),
}

#: The v1.2 timestep-modulation branch: 50 blocks + the output norm, rank 16.
ADALN_TARGET_DIMS: Final = {
    "adaln_proj.linear": (TIME_EMBED_DIM, 18 * HIDDEN_SIZE),
    "norm_out.linear": (TIME_EMBED_DIM, 2 * HIDDEN_SIZE),
}
ADALN_BLOCK_TARGETS: Final = tuple(f"transformer_blocks.{i}.adaln_proj.linear" for i in range(50))
ADALN_NORM_TARGET: Final = "norm_out.linear"
ADALN_RAW_TARGETS: Final = (*ADALN_BLOCK_TARGETS, ADALN_NORM_TARGET)
ADALN_RANK: Final = 16
ADALN_ALPHA: Final = 16.0

#: Raw target -> native module, from upstream ``_TURBO_WEIGHTS_MAPPER``.
RAW_TO_NATIVE_SUBSTR: Final = (
    ("token_refiner.refiner_blocks.", "token_refiner.blocks."),
    ("transformer_blocks.", "blocks."),
    ("norm_out.linear.", "final_layer.adaln_proj.linear."),
    (".attn.to_out.0.", ".attn.out_proj."),
    (".ff.net.0.proj.", ".mlp.fc1."),
    (".ff.net.2.", ".mlp.fc2."),
    (".lora_A.default.", ".lora_A."),
    (".lora_B.default.", ".lora_B."),
)

# --- FP32 precision islands (authoritative enumeration, not an assumption) --
#: ``artifacts/diagnostics/round124/NPU_transformer_before124.py`` lines 155-171
#: (the deployed revision).  These parameters are FP32 *by construction*; every
#: other transformer parameter is the runtime compute dtype (BF16 in the raw
#: ts-134 reference, FP16 in the 910A conversion).
#:
#: Note what is NOT here: ``blocks.N.adaln_proj.linear`` and
#: ``final_layer.adaln_proj.linear`` are **not** FP32 islands -- the raw ts-134
#: base stores them BF16.  Any claim of "51 FP32 AdaLN islands" would be wrong.
FP32_PARAM_NAMES: Final = frozenset(
    {
        "video_patch_proj.weight",
        "video_patch_proj.bias",
        "audio_patch_proj.weight",
        "audio_patch_proj.bias",
        "time_embedder.proj_in.weight",
        "time_embedder.proj_in.bias",
        "time_embedder.proj_out.weight",
        "time_embedder.proj_out.bias",
        "final_layer.video_out.weight",
        "final_layer.video_out.bias",
        "final_layer.audio_out.weight",
        "final_layer.audio_out.bias",
    }
)
FP32_BUFFER_NAMES: Final = frozenset({"rope.inv_freq"})
FP32_ISLANDS_SOURCE: Final = "artifacts/diagnostics/round124/NPU_transformer_before124.py"
#: Compute dtypes a merged (non-island) target may legitimately have.
MERGED_TARGET_DTYPES: Final = ("BF16", "F16")

# --- native checkpoint row layout (proven from round-124 source) ------------
#: ``artifacts/diagnostics/round124/NPU_transformer_before124.py`` line ~220
#: (``_reorder_grouped_qkv_to_qkv``) and ``load_weights`` line ~1390.  The
#: *checkpoint* stores Q/K/V **per head**: for head ``h`` the three heads occupy
#: ``[h*3*hd, (h+1)*3*hd)`` as ``q, k, v``; the runtime reshapes to
#: ``(56, 3*128)``, splits ``[128, 128, 128]`` on dim 1 and concatenates into the
#: contiguous ``[Q_all, K_all, V_all]`` that vLLM's packed parameter expects.
#: So an adapter's ``to_q`` rows belong at the *strided* per-head positions, not
#: at rows ``[0:7168]``.  Treating them as contiguous is the bug this module
#: exists to prevent.
NUM_ATTENTION_HEADS: Final = 56
ATTENTION_HEAD_DIM: Final = 128
QKV_GROUP_STRIDE: Final = 3 * ATTENTION_HEAD_DIM
QKV_LAYOUT_SOURCE: Final = "artifacts/diagnostics/round124/NPU_transformer_before124.py"
QKV_GROUPED_LAYOUT_PROVEN: Final = True

#: ``fc1`` gate-first is proven by the same ``load_weights``: native layout gets
#: ``gate, up = first, second`` while the Diffusers layout uses ``swap_halves``.
FC1_GATE_FIRST: Final = True
FC1_SAFE_MERGE_PROVEN: Final = True


def qkv_grouped_ranges(segment: str, *, heads: int = NUM_ATTENTION_HEADS,
                       head_dim: int = ATTENTION_HEAD_DIM) -> tuple[tuple[int, int], ...]:
    """Rows of one projection (``q``/``k``/``v``) inside the grouped checkpoint.

    A single adapter projection is scattered across one slice per head, so the
    result is ``heads`` separate ranges rather than one contiguous run.
    """

    if segment not in ("q", "k", "v"):
        raise ValueError(f"segment must be q/k/v, got {segment!r}")
    offset = {"q": 0, "k": head_dim, "v": 2 * head_dim}[segment]
    stride = 3 * head_dim
    return tuple((h * stride + offset, h * stride + offset + head_dim) for h in range(heads))


def grouped_row_permutation(*, heads: int = NUM_ATTENTION_HEADS,
                            head_dim: int = ATTENTION_HEAD_DIM) -> tuple[int, ...]:
    """Permutation taking grouped checkpoint rows -> contiguous ``[Q|K|V]`` rows.

    ``packed[i] = grouped[permutation[i]]``, exactly like
    ``_reorder_grouped_qkv_to_qkv``.  Its inverse maps an adapter projection's
    row ``j`` to the checkpoint row it must be written to.
    """

    packed: list[int] = []
    for segment in (0, 1, 2):            # q, k, v -- the runtime's concat order
        for head in range(heads):
            start = head * 3 * head_dim + segment * head_dim
            packed.extend(range(start, start + head_dim))
    return tuple(packed)


def grouped_target_rows(segment: str, *, heads: int = NUM_ATTENTION_HEADS,
                        head_dim: int = ATTENTION_HEAD_DIM) -> tuple[int, ...]:
    """Checkpoint row index for each contiguous adapter row of ``segment``."""

    per_head = qkv_grouped_ranges(segment, heads=heads, head_dim=head_dim)
    return tuple(row for start, stop in per_head for row in range(start, stop))


def packed_to_grouped_rows(segment: str, *, heads: int = NUM_ATTENTION_HEADS,
                           head_dim: int = ATTENTION_HEAD_DIM) -> tuple[int, ...]:
    """Runtime packed index for each checkpoint row of ``segment`` (inverse view)."""

    return grouped_target_rows(segment, heads=heads, head_dim=head_dim)


def expected_raw_targets(*, require_adaln: bool) -> frozenset[str]:
    base = {
        f"{prefix}.{index}.{suffix}"
        for prefix, count in BLOCK_PREFIXES
        for index in range(count)
        for suffix in RAW_TARGET_SUFFIXES
    }
    if require_adaln:
        base |= set(ADALN_RAW_TARGETS)
    return frozenset(base)


def turbo_spec_from_filename(name: str) -> dict | None:
    """Mirror upstream ``parse_turbo_filename``: the filename *is* the contract."""

    match = NAME_RE.match(name)
    if match is None:
        return None
    steps = int(match["steps"])
    if steps <= 0:
        return None
    return {
        "filename": name,
        "task_family": match["task"],
        "denoise_steps": steps,
        "sigma_points": steps + 1,
        "video_shift": VIDEO_SHIFT_BY_NAME.get(
            name, VIDEO_SHIFT_768P if match["res"] else VIDEO_SHIFT_544P
        ),
        "audio_shift": AUDIO_SHIFT,
        "rank": TURBO_RANK,
        "alpha": TURBO_DEFAULT_ALPHA,
        "supported_tasks": ("ref2va",) if match["task"] == "ref2v" else ("t2va", "fl2va"),
    }


def map_raw_to_native(raw_target: str) -> str:
    """Apply upstream's substring mapper to one raw target (module, no suffix).

    Upstream maps *tensor names*, and three of its patterns rely on the trailing
    dot before the tensor suffix (``.attn.to_out.0.``, ``.ff.net.0.proj.``,
    ``norm_out.linear.``).  Mapping a bare module name would silently skip those
    three rewrites, so the suffix is appended first and stripped afterwards.
    """

    name = f"{raw_target}.weight"
    for old, new in RAW_TO_NATIVE_SUBSTR:
        name = name.replace(old, new)
    if not name.endswith(".weight"):  # pragma: no cover - defensive
        raise ValueError(f"mapper lost the tensor suffix for {raw_target!r}: {name!r}")
    return name[: -len(".weight")]


@dataclass(frozen=True)
class NativeTarget:
    """Where one adapter pair lands in the native checkpoint."""

    raw: str
    module: str
    #: Native weight key in the base checkpoint.
    weight: str
    #: Row ranges inside that weight; empty means a 1:1 whole-matrix pair.
    row_ranges: tuple[tuple[int, int], ...]
    #: ``(input_dim, output_dim)`` of the adapter pair.
    dims: tuple[int, int]
    rank: int
    alpha: float
    #: True when the adapter's B matrix stores Diffusers (value, gate) order and
    #: must be swapped to native gate-first before the rows are split.
    b_needs_gate_swap: bool = False


def native_target(
    raw: str,
    *,
    alpha: float | None = None,
    adaln: bool | None = None,
    heads: int = NUM_ATTENTION_HEADS,
    head_dim: int = ATTENTION_HEAD_DIM,
    ffn_hidden: int = FFN_HIDDEN_SIZE,
) -> NativeTarget:
    """Describe exactly where one adapter pair lands, using upstream's mapper.

    ``adaln`` is forced by the caller from the contract (the 51 v1.2 pairs);
    otherwise it is inferred from the raw target name.
    """

    if adaln is None:
        adaln = raw in ADALN_RAW_TARGETS
    module = map_raw_to_native(raw)
    if adaln:
        suffix = "norm_out.linear" if raw == ADALN_NORM_TARGET else "adaln_proj.linear"
        return NativeTarget(
            raw=raw,
            module=module,
            weight=f"{module}.weight",
            row_ranges=(),
            dims=ADALN_TARGET_DIMS[suffix],
            rank=ADALN_RANK,
            alpha=ADALN_ALPHA if alpha is None else alpha,
        )

    suffix = next(s for s in RAW_TARGET_SUFFIXES if raw.endswith(s))
    dims = RAW_TARGET_DIMS[suffix]
    pair_alpha = TURBO_DEFAULT_ALPHA if alpha is None else alpha
    if suffix in ("attn.to_q", "attn.to_k", "attn.to_v"):
        segment = {"attn.to_q": "q", "attn.to_k": "k", "attn.to_v": "v"}[suffix]
        fused = f"{module.rsplit('.', 1)[0]}.qkv_proj.weight"
        # Per-head grouped: one slice per head, not a contiguous 7168-row block.
        ranges = qkv_grouped_ranges(segment, heads=heads, head_dim=head_dim)
        return NativeTarget(raw, module, fused, ranges, dims, TURBO_RANK, pair_alpha)
    if suffix == "ff.net.0.proj":
        # Diffusers stores (value, gate); upstream swaps to native gate-first and
        # only then splits into the fused fc1's two row halves.
        if FC1_GATE_FIRST:
            ranges = ((0, ffn_hidden), (ffn_hidden, 2 * ffn_hidden))
        else:
            ranges = ((ffn_hidden, 2 * ffn_hidden), (0, ffn_hidden))
        return NativeTarget(raw, module, f"{module}.weight", ranges,
                            dims, TURBO_RANK, pair_alpha, b_needs_gate_swap=True)
    return NativeTarget(raw, module, f"{module}.weight", (), dims,
                        TURBO_RANK, pair_alpha)


__all__ = [
    "ADALN_ALPHA",
    "ADALN_NORM_TARGET",
    "ADALN_RAW_TARGETS",
    "ADALN_RANK",
    "ADALN_TARGET_DIMS",
    "ATTENTION_INNER_SIZE",
    "AUDIO_SHIFT",
    "FC1_GATE_FIRST",
    "FC1_SAFE_MERGE_PROVEN",
    "FFN_HIDDEN_SIZE",
    "FP32_BUFFER_NAMES",
    "FP32_ISLANDS_SOURCE",
    "FP32_PARAM_NAMES",
    "MERGED_TARGET_DTYPES",
    "HIDDEN_SIZE",
    "NATIVE_FUSED_SHAPES",
    "NativeTarget",
    "ATTENTION_HEAD_DIM",
    "NUM_ATTENTION_HEADS",
    "QKV_GROUPED_LAYOUT_PROVEN",
    "QKV_GROUP_STRIDE",
    "QKV_LAYOUT_SOURCE",
    "grouped_row_permutation",
    "grouped_target_rows",
    "packed_to_grouped_rows",
    "qkv_grouped_ranges",
    "RAW_TARGET_DIMS",
    "RAW_TARGET_SUFFIXES",
    "TIME_EMBED_DIM",
    "TURBO_DEFAULT_ALPHA",
    "TURBO_RANK",
    "UPSTREAM_PATH",
    "UPSTREAM_REVISION",
    "V1_2_8STEP_FILENAME",
    "expected_raw_targets",
    "map_raw_to_native",
    "native_target",
    "turbo_spec_from_filename",
]