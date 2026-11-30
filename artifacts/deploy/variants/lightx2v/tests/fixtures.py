#!/usr/bin/env python3
"""Synthetic fixtures: containers shaped like the real artefacts, no real weights.

Everything here is built with the pure-Python writer in
``safetensors_header.py``, so the suite runs on a machine with only numpy (and
even the header-only tests run without it).  Values are deterministic so a
failure is reproducible.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import safetensors_header as st  # noqa: E402


def _np():
    import numpy  # noqa: PLC0415

    return numpy


def bf16_payload(values) -> bytes:
    """Encode floats as BF16 little-endian words (truncating like the real cast)."""

    np = _np()
    array = np.asarray(values, dtype=np.float32)
    return (array.view(np.uint32) >> 16).astype("<u2").tobytes()


def f16_payload(values) -> bytes:
    np = _np()
    return np.ascontiguousarray(values, dtype=np.float16).astype("<f2").tobytes()


def pair_tensors(
    module: str,
    rank: int,
    in_features: int,
    out_features: int,
    *,
    alpha: float | None = None,
    dtype: str = "BF16",
) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    np = _np()
    rng = np.random.default_rng(abs(hash(module)) % (2**32))
    a = rng.standard_normal((rank, in_features)).astype(np.float32) * 0.02
    b = rng.standard_normal((out_features, rank)).astype(np.float32) * 0.02
    encode = bf16_payload if dtype == "BF16" else f16_payload
    out = {
        f"{module}.lora_A.weight": (dtype, (rank, in_features), encode(a)),
        f"{module}.lora_B.weight": (dtype, (out_features, rank), encode(b)),
    }
    if alpha is not None:
        out[f"{module}.alpha"] = ("F32", (1,), np.asarray([alpha], dtype="<f4").tobytes())
    return out


def lora_file(
    path: Path,
    *,
    modules: int = 3,
    rank: int = 128,
    adaln_pairs: int = 0,
    adaln_rank: int = 16,
    adaln_alpha: float | None = 16.0,
    in_features: int = 8,
    out_features: int = 6,
    metadata: dict[str, str] | None = None,
    prefix: str = "transformer.",
    projection: str = "fused",
) -> Path:
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for index in range(modules):
        if projection == "fused":
            modules_here = [f"{prefix}blocks.{index}.attn.qkv_proj"]
        else:
            modules_here = [f"{prefix}blocks.{index}.attn.{name}_proj" for name in ("q", "k", "v")]
        for module_here in modules_here:
            tensors.update(pair_tensors(module_here, rank, in_features, out_features))
    for index in range(adaln_pairs):
        tensors.update(
            pair_tensors(
                f"{prefix}blocks.{index}.adaln_proj.linear",
                adaln_rank,
                in_features,
                out_features,
                alpha=adaln_alpha,
            )
        )
    st.write_safetensors(path, tensors, metadata=metadata or {})
    return path


def base_model(
    root: Path,
    *,
    in_features: int = 8,
    out_features: int = 6,
    layers: int = 3,
    index_name: str = "model.safetensors.index.json",
    weight_dtype: str = "F16",
    projection: str = "fused",
    pin_base_schedule=None,
) -> Path:
    """Minimal H3-shaped model tree: one transformer shard plus a sibling part."""

    np = _np()
    variant = root / "FL2VA"
    transformer = variant / "transformer"
    transformer.mkdir(parents=True)
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    weight_map: dict[str, str] = {}
    shard = "model-00001-of-00001.safetensors"
    def encode(values):
        array = np.asarray(values, dtype=np.float32)
        if weight_dtype == "F32":
            return array.astype("<f4").tobytes()
        if weight_dtype == "BF16":
            return (array.view(np.uint32) >> 16).astype("<u2").tobytes()
        return f16_payload(array)

    for index in range(layers):
        names = [f"blocks.{index}.attn.qkv_proj"] if projection == "fused" else [
            f"blocks.{index}.attn.{n}_proj" for n in ("q", "k", "v")
        ]
        for name in names:
            key = f"{name}.weight"
            tensors[key] = (weight_dtype, (out_features, in_features),
                            encode(np.zeros((out_features, in_features))))
            weight_map[key] = shard
        adaln = f"blocks.{index}.adaln_proj.linear.weight"
        tensors[adaln] = ("F16", (out_features, in_features), f16_payload(np.zeros((out_features, in_features))))
        weight_map[adaln] = shard
    tensors["final.weight"] = ("F16", (out_features, in_features), f16_payload(np.ones((out_features, in_features))))
    weight_map["final.weight"] = shard
    st.write_safetensors(transformer / shard, tensors)
    (transformer / index_name).write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2) + "\n"
    )
    partition_index = {"partition": "fl2va", "tasks": ["t2va", "fl2va"], "_minimax_h3": {
        "sigma_shift_scales": {"video": 12.0, "audio": 3.0}}}
    if pin_base_schedule is not None:
        partition_index["_minimax_h3"]["base_schedule"] = list(pin_base_schedule)
    (variant / "model_index.json").write_text(json.dumps(partition_index, indent=2) + "\n")
    (variant / "vae").mkdir()
    (variant / "vae" / "config.json").write_text("{}\n")
    (root / "model_index.json").write_text(json.dumps({"_class_name": "MiniMaxH3Pipeline"}) + "\n")
    return root


def corrupt_offsets(path: Path) -> None:
    """Rewrite the header so a tensor's declared size no longer matches. """

    raw = path.read_bytes()
    (length,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + length])
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        spec["data_offsets"] = [spec["data_offsets"][0], spec["data_offsets"][1] + 4]
        break
    blob = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + raw[8 + length :])