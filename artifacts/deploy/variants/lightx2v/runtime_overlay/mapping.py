#!/usr/bin/env python3
"""Pinned Turbo adapter semantics, transcribed from upstream ``lora.py``.

Source of truth: ``vllm_omni/diffusion/models/minimax_h3/lora.py`` at public
commit ``8656334235`` (fetched read-only).  Nothing here is inferred: tables,
patterns, dimension checks and the shift override are copied from that file so
the overlay can apply them to a runtime that predates it.

Two artifacts are supported by this overlay, both Diffusers layout:

* ``minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16`` -- 4 forwards, shift 6/3,
  312 rank-128 pairs, no timestep-modulation branch, alpha 128 in metadata;
* ``minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16`` -- 8 forwards, shift 12/3,
  the same 312 rank-128 pairs **plus** 51 rank-16 AdaLN pairs (50 blocks +
  ``norm_out.linear``) that each carry their own alpha, applied at 16/16.
"""

from __future__ import annotations

import re
from typing import Final

UPSTREAM_COMMIT: Final = "8656334235"
UPSTREAM_FILE: Final = "vllm_omni/diffusion/models/minimax_h3/lora.py"

# --- model geometry (upstream module constants) -----------------------------
HIDDEN_SIZE: Final = 5376
ATTENTION_INNER_SIZE: Final = 7168
FFN_HIDDEN_SIZE: Final = 14336
TIME_EMBED_DIM: Final = 2688

# --- adapter geometry ------------------------------------------------------
TURBO_RANK: Final = 128
ADALN_RANK: Final = 16
ADALN_ALPHA: Final = 16.0
#: LightX2V's reference script never reads metadata and defaults to 8, so an
#: artifact that declares nothing is driven at 8.  Both supported files declare
#: 128, which the loader must prefer.
TURBO_DEFAULT_ALPHA: Final = 8.0
DECLARED_ALPHA: Final = {"4step_v1.0_768p": 128.0, "8step_v1.2_768p": 128.0}

LORA_A_SUFFIX: Final = ".lora_A.default.weight"
LORA_B_SUFFIX: Final = ".lora_B.default.weight"
ALPHA_SUFFIX: Final = ".alpha"

# --- sampler contract ------------------------------------------------------
V1_2_8STEP_FILENAME: Final = "minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors"
V1_0_4STEP_FILENAME: Final = "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"
SUPPORTED_FILENAMES: Final = (V1_0_4STEP_FILENAME, V1_2_8STEP_FILENAME)
SUPPORTED_SHA256: Final = {
    V1_0_4STEP_FILENAME: "1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c",
    V1_2_8STEP_FILENAME: "4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39",
}
_NAME_RE: Final = re.compile(
    r"^minimax_h3_(?P<task>fl2v|ref2v)_turbo_(?P<steps>\d+)step"
    r"_v(?P<major>\d+)\.(?P<minor>\d+)(?P<res>_768p)?(?:_bf16)?\.safetensors$"
)
VIDEO_SHIFT_768P: Final = 6.0
VIDEO_SHIFT_544P: Final = 12.0
AUDIO_SHIFT: Final = 3.0
#: v1.2 breaks the 768p=6 rule and returns to the base model's shift.
VIDEO_SHIFT_BY_NAME: Final = {V1_2_8STEP_FILENAME: 12.0}

# --- Diffusers-layout targets ---------------------------------------------
RAW_TARGET_SUFFIXES: Final = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
)
BLOCK_PREFIXES: Final = (("transformer_blocks", 50), ("token_refiner.refiner_blocks", 2))
RAW_TARGET_DIMS: Final = {
    "attn.to_q": (HIDDEN_SIZE, ATTENTION_INNER_SIZE),
    "attn.to_k": (HIDDEN_SIZE, ATTENTION_INNER_SIZE),
    "attn.to_v": (HIDDEN_SIZE, ATTENTION_INNER_SIZE),
    "attn.to_out.0": (ATTENTION_INNER_SIZE, HIDDEN_SIZE),
    "ff.net.0.proj": (HIDDEN_SIZE, 2 * FFN_HIDDEN_SIZE),
    "ff.net.2": (FFN_HIDDEN_SIZE, HIDDEN_SIZE),
}
ADALN_TARGET_DIMS: Final = {
    "adaln_proj.linear": (TIME_EMBED_DIM, 18 * HIDDEN_SIZE),
    "norm_out.linear": (TIME_EMBED_DIM, 2 * HIDDEN_SIZE),
}
ADALN_BLOCK_TARGETS: Final = tuple(f"transformer_blocks.{i}.adaln_proj.linear" for i in range(50))
ADALN_NORM_TARGET: Final = "norm_out.linear"
ADALN_RAW_TARGETS: Final = (*ADALN_BLOCK_TARGETS, ADALN_NORM_TARGET)

#: Raw target -> native module name, applying upstream's ``WeightsMapper`` to a
#: full tensor name (three of its patterns need the trailing dot).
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

#: vLLM module-name tails the manager accepts for a plain (non-AdaLN) pair.
MANAGER_TARGET_TAILS: Final = frozenset({"to_q", "to_k", "to_v", "out_proj", "fc1", "fc2"})

#: Targets whose B matrix stores Diffusers ``(value, gate)`` order and must be
#: swapped to native gate-first before the fused fc1 halves are packed.
GATE_SWAP_SUFFIXES: Final = ("ff.net.0.proj",)


def parse_turbo_filename(name: str) -> dict | None:
    """Return the sampler contract encoded in a Turbo filename, or ``None``."""

    match = _NAME_RE.match(name)
    if match is None:
        return None
    steps = int(match["steps"])
    if steps <= 0:
        return None
    task_family = match["task"]
    return {
        "filename": name,
        "task_family": task_family,
        "denoise_steps": steps,
        "sigma_points": steps + 1,
        "video_shift": VIDEO_SHIFT_BY_NAME.get(
            name, VIDEO_SHIFT_768P if match["res"] else VIDEO_SHIFT_544P
        ),
        "audio_shift": AUDIO_SHIFT,
        "rank": TURBO_RANK,
        "alpha": DECLARED_ALPHA.get(_flavor_key(match), TURBO_DEFAULT_ALPHA),
        "supported_tasks": ("ref2va",) if task_family == "ref2v" else ("t2va", "fl2va"),
        "supported_by_overlay": name in SUPPORTED_FILENAMES,
    }


def _flavor_key(match) -> str:
    res = "768p" if match["res"] else "544p"
    return f"{match['steps']}step_v{match['major']}.{match['minor']}_{res}"


def map_raw_to_native(raw_target: str) -> str:
    """Map a Diffusers raw target to the native module name (upstream mapper)."""

    name = f"{raw_target}.weight"
    for old, new in RAW_TO_NATIVE_SUBSTR:
        name = name.replace(old, new)
    if not name.endswith(".weight"):
        raise ValueError(f"mapper lost the tensor suffix for {raw_target!r}")
    return name[: -len(".weight")]


def expected_raw_targets(*, require_adaln: bool) -> frozenset[str]:
    targets = {
        f"{prefix}.{index}.{suffix}"
        for prefix, count in BLOCK_PREFIXES
        for index in range(count)
        for suffix in RAW_TARGET_SUFFIXES
    }
    if require_adaln:
        targets |= set(ADALN_RAW_TARGETS)
    return frozenset(targets)


def is_adaln(raw_target: str) -> bool:
    return raw_target in ADALN_RAW_TARGETS


def raw_dims(raw_target: str) -> tuple[int, int]:
    """``(input_dim, output_dim)`` of one raw target, per upstream tables."""

    if is_adaln(raw_target):
        suffix = "norm_out.linear" if raw_target == ADALN_NORM_TARGET else "adaln_proj.linear"
        return ADALN_TARGET_DIMS[suffix]
    for suffix in RAW_TARGET_SUFFIXES:
        if raw_target.endswith(suffix):
            return RAW_TARGET_DIMS[suffix]
    raise ValueError(f"no dimensions defined for {raw_target!r}")


def needs_gate_swap(raw_target: str) -> bool:
    return any(raw_target.endswith(suffix) for suffix in GATE_SWAP_SUFFIXES)


def expected_alpha(raw_target: str, *, main_alpha: float) -> float:
    return ADALN_ALPHA if is_adaln(raw_target) else main_alpha


__all__ = [
    "ADALN_ALPHA",
    "ADALN_NORM_TARGET",
    "ADALN_RAW_TARGETS",
    "ADALN_RANK",
    "ADALN_TARGET_DIMS",
    "ATTENTION_INNER_SIZE",
    "AUDIO_SHIFT",
    "BLOCK_PREFIXES",
    "DECLARED_ALPHA",
    "FFN_HIDDEN_SIZE",
    "GATE_SWAP_SUFFIXES",
    "HIDDEN_SIZE",
    "LORA_A_SUFFIX",
    "LORA_B_SUFFIX",
    "ALPHA_SUFFIX",
    "MANAGER_TARGET_TAILS",
    "RAW_TARGET_DIMS",
    "RAW_TARGET_SUFFIXES",
    "SUPPORTED_FILENAMES",
    "SUPPORTED_SHA256",
    "TIME_EMBED_DIM",
    "TURBO_DEFAULT_ALPHA",
    "TURBO_RANK",
    "UPSTREAM_COMMIT",
    "UPSTREAM_FILE",
    "V1_0_4STEP_FILENAME",
    "V1_2_8STEP_FILENAME",
    "VIDEO_SHIFT_BY_NAME",
    "expected_alpha",
    "expected_raw_targets",
    "is_adaln",
    "map_raw_to_native",
    "needs_gate_swap",
    "parse_turbo_filename",
    "raw_dims",
]