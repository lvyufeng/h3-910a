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
        # Verified artifact shape: rank-0 [] BF16 scalars, not [1] F32.
        out[f"{module}.alpha"] = ("BF16", (), bf16_payload([alpha]))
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
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import upstream_contract as _up

    for index in range(adaln_pairs):
        raw = _up.ADALN_RAW_TARGETS[index]
        tensors.update(
            pair_tensors(
                raw,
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

def v12_header_facts(*, with_adaln: bool = True, adaln_rank: int = 16,
                     main_rank: int = 128, alpha: float = 128.0,
                     adaln_alpha: float = 16.0, alpha_shape: tuple = (),
                     filename=None) -> dict:
    """Header facts shaped exactly like the verified v1.2 artifact (no payload)."""

    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import upstream_contract as up

    facts: dict = {}
    meta = {"alpha": str(alpha)} if alpha is not None else {}
    for prefix, count in up.BLOCK_PREFIXES:
        for index in range(count):
            for suffix in up.RAW_TARGET_SUFFIXES:
                in_dim, out_dim = up.RAW_TARGET_DIMS[suffix]
                raw = f"{prefix}.{index}.{suffix}"
                facts[f"{raw}.lora_A.default.weight"] = ("BF16", (main_rank, in_dim))
                facts[f"{raw}.lora_B.default.weight"] = ("BF16", (out_dim, main_rank))
                facts[f"{raw}.alpha"] = ("BF16", alpha_shape)
    if with_adaln:
        for raw in up.ADALN_RAW_TARGETS:
            suffix = "norm_out.linear" if raw == up.ADALN_NORM_TARGET else "adaln_proj.linear"
            in_dim, out_dim = up.ADALN_TARGET_DIMS[suffix]
            facts[f"{raw}.lora_A.default.weight"] = ("BF16", (adaln_rank, in_dim))
            facts[f"{raw}.lora_B.default.weight"] = ("BF16", (out_dim, adaln_rank))
            facts[f"{raw}.alpha"] = ("BF16", alpha_shape)
    return {"artifact": facts, "metadata": meta, "filename": filename}


def native_base_facts(*, adaln_dtype: str = "BF16", qkv_dtype: str = "BF16",
                      merged_dtype: str = "BF16") -> dict:
    """Header facts shaped like the round-122 native base transformer."""

    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import upstream_contract as up

    facts: dict = {}
    for index in range(50):
        facts[f"blocks.{index}.attn.qkv_proj.weight"] = (qkv_dtype, (21504, 5376))
        facts[f"blocks.{index}.attn.out_proj.weight"] = (merged_dtype, (5376, 7168))
        facts[f"blocks.{index}.mlp.fc1.weight"] = (merged_dtype, (28672, 5376))
        facts[f"blocks.{index}.mlp.fc2.weight"] = (merged_dtype, (5376, 14336))
        facts[f"blocks.{index}.adaln_proj.linear.weight"] = (adaln_dtype, (96768, 2688))
    for index in range(2):
        facts[f"token_refiner.blocks.{index}.attn.qkv_proj.weight"] = (qkv_dtype, (21504, 5376))
        facts[f"token_refiner.blocks.{index}.attn.out_proj.weight"] = (merged_dtype, (5376, 7168))
        facts[f"token_refiner.blocks.{index}.mlp.fc1.weight"] = (merged_dtype, (28672, 5376))
        facts[f"token_refiner.blocks.{index}.mlp.fc2.weight"] = (merged_dtype, (5376, 14336))
    facts["final_layer.adaln_proj.linear.weight"] = (adaln_dtype, (10752, 2688))
    return facts


def write_alpha_probe(path: Path, *, main: float = 128.0, adaln: float = 16.0) -> Path:
    """Tiny container with rank-0 BF16 alpha scalars for stdlib-decode tests."""

    st.write_safetensors(
        path,
        {
            "ok_main.alpha": ("BF16", (), bf16_payload([main])),
            "ok_adaln.alpha": ("BF16", (), bf16_payload([adaln])),
            "bad_main.alpha": ("BF16", (), bf16_payload([main / 2])),
        },
    )
    return path
