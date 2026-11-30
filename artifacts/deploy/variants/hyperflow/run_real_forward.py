#!/usr/bin/env python3
"""One full HyperFlow H3 Flash FL2VA 14B transformer forward on a real checkpoint.

Purpose: the first ts-58 1-card probe — load 708/708 real tensors, run one full transformer
forward on a narrow synthetic packed sequence, and report the measured evidence. The attention
kernel is the real TIK ``flash_attention_910a`` (taken from the supplied private source), never
SDPA/math fallback.

Fail-closed stages (each exits with a structured JSON report):

  2 CLI/env        bad arguments or missing runtime
  3 torch         torch/torch_npu unavailable
  4 attention     kernel missing / signature mismatch / self-test failure
  5 budget        estimate does not fit ``--budget-mib``
  6 checkpoint    config/index/shards/SHA/key-set mismatch
  7 tp            tensor parallel requested but not implemented
  8 forward       anything that fails while building/running

The TIK kernel's exact contract (from ``fa910a_private.py`` SHA f4252782…):

* signature ``flash_attention_910a(q, k, v, scale=None, stream=None, n_pad=0)``;
* Q/K/V are **B,H,N,D** (same layout the model passes), FP16, on an NPU, same shape,
  contiguous-friendly; ``D % 16 == 0`` and ``N`` a positive multiple of 16;
* the kernel computes ``softmax(QKᵀ)V`` *without* 1/sqrt(D); ``scale=None`` makes it scale Q
  by ``1/sqrt(D)`` — which is what this model needs, so the adapter passes no scale;
* it is compiled per (B, H, N, D) and cached (~19 s for a new shape); env must provide
  ``H3_FA215_LIB``, ``H3_FA215_KERNEL_DIR`` and ``H3_FA215_PKG``;
* ``n_pad`` marks an invalid suffix. This probe uses exactly-aligned lengths, so no padding
  is needed: the probe sequence and the token-refiner sequence are both multiples of 16, and
  the adapter refuses anything else instead of silently padding.

Measured probe geometry: text 16 + video 14 + audio 2 = 32 packed rows; refiner sees 16 rows;
heads 56, head_dim 128. No claim about longer sequences or TP is made from this run.

Usage (lead executes on ts-58; this file reads only the paths given, no network):

    export H3_FA215_LIB=... H3_FA215_KERNEL_DIR=... H3_FA215_PKG=...
    python3 run_real_forward.py \
      --weights-dir /home/h3-variants-437-extra-stage/hyperflow \
      --attention-file /path/to/fa910a_private.py --attention-name flash_attention_910a \
      --device npu:0 --budget-mib 32768 --out /tmp/forward_report.json

    # numbers only (no weights read):
    python3 run_real_forward.py --weights-dir ... --dry-run
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np  # noqa: F401  - TIK FA needs host numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hyperflow_fl2va_contract import (
    PINNED_ARCH,
    PROSPECTIVE_ALIAS,
    REVISION,
    UPSTREAM_REVISION,
    plan_steps,
)
import hyperflow_torch as ht

MIB = 1024 * 1024
GIB = 1024 * MIB
BODY_DTYPES = ("float16", "bfloat16")


class StageFailure(RuntimeError):
    """Fail-closed stage: carries an exit code and a machine-readable reason."""

    def __init__(self, code: int, stage: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.message = message
        self.details = details


def _prod(values: Sequence[int]) -> int:
    product = 1
    for value in values:
        product *= int(value)
    return product


# ---------------------------------------------------------------------------
# Estimates (torch-free: locally testable)
# ---------------------------------------------------------------------------
def weight_bytes(spec=None) -> dict[str, int]:
    """Exact checkpoint bytes: 16-bit body plus the upstream FP32 islands."""
    expected = ht.expected_state_dict(spec)
    body = sum(_prod(c.shape) * 2 for c in expected.values() if c.role == "BODY")
    fp32 = sum(_prod(c.shape) * 4 for c in expected.values() if c.role == "FP32")
    return {
        "tensors": len(expected),
        "body_bytes_16bit": body,
        "fp32_island_bytes": fp32,
        "total_bytes": body + fp32,
        "total_mib": (body + fp32) // MIB,
        "largest_tensor_bytes": max(
            _prod(c.shape) * (4 if c.role == "FP32" else 2) for c in expected.values()
        ),
    }


def activation_bound_mib(spec, *, seq_len: int, batch: int = 1) -> int:
    """Upper-bound sketch of one block's live activations (4-byte reduce lanes)."""
    rows = batch * seq_len
    inner = spec.num_attention_heads * spec.attention_head_dim
    video_patch_dim = getattr(spec, "video_patch_dim", None) or (
        int(spec.in_channels) * _prod(spec.patch_size)
    )
    per_row = spec.hidden_size * 4 + 6 * spec.hidden_size + 3 * inner + 2 * spec.ffn_dim
    live = rows * per_row * 4
    attention = batch * spec.num_attention_heads * seq_len * seq_len * 4 * 2
    extras = (rows * spec.hidden_size + 2 * rows * video_patch_dim) * 4
    return max(1, (live + attention + extras) // MIB)


def budget_check(weight_info: Mapping[str, int], *, budget_mib: int, seq_len: int,
                 spec, margin_mib: int = 512) -> dict[str, Any]:
    """Fail-closed device budget: weights + largest transient copy + activations + margin."""
    # Loading casts on the host before the H2D copy, so the device never holds a second copy of
    # a weight. What remains is kernel scratch + activations + allocator margin.
    transient = 64
    activations = activation_bound_mib(spec, seq_len=seq_len)
    required = weight_info["total_mib"] + transient + activations + margin_mib
    return {
        "budget_mib": budget_mib,
        "weight_mib": weight_info["total_mib"],
        "device_transient_mib": transient,
        "activation_bound_mib": activations,
        "safety_margin_mib": margin_mib,
        "required_mib": required,
        "headroom_mib": budget_mib - required,
        "fits": required <= budget_mib,
        "note": "estimate only; measured peaks are reported after the forward",
    }


# ---------------------------------------------------------------------------
# The real TIK FA kernel: exact signature, no fallback
# ---------------------------------------------------------------------------
TIK_FA_SHA256 = "f4252782f5e0b7c059e8466495d4f85986b8e8df6d87ba4efa6d8ccfffc3fbb1"
TIK_FA_SIGNATURE = "(q, k, v, scale=None, stream=None, n_pad=0)"
TIK_FA_ENV = ("H3_FA215_LIB", "H3_FA215_KERNEL_DIR", "H3_FA215_PKG")


def configure_npu(torch, device: str) -> dict[str, Any]:
    """Bind NPU 0 explicitly and disable HF32; never touch HCCL/distributed."""
    index = int(device.split(":")[1]) if ":" in device else 0
    if index != 0:
        raise StageFailure(2, "runtime",
                           f"this probe is strict one-device on NPU 0 (got {device})")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        raise StageFailure(3, "runtime", "torch.npu is not available")
    torch.npu.set_device(index)
    flags: dict[str, Any] = {}
    for attribute in ("allow_hf32",):
        for family in ("conv", "matmul"):
            holder = getattr(getattr(torch, "npu", None), family, None)
            if holder is not None and hasattr(holder, attribute):
                setattr(holder, attribute, False)
                flags[f"{family}.{attribute}"] = getattr(holder, attribute)
    report = {"device": f"npu:{index}", "set_device": True, "hf32_flags": flags,
              "hf32_disabled": all(value is False for value in flags.values())}
    if not report["hf32_disabled"]:
        report["warning"] = "HF32 flags not found; verify torch_npu defaults before trusting GEMMs"
    return report


def ensure_torch_npu(torch) -> dict[str, Any]:
    """Import the NPU bridge if torch has not done it, and report versions."""
    info: dict[str, Any] = {"torch": torch.__version__, "npu": hasattr(torch, "npu")}
    if not info["npu"]:
        try:
            import torch_npu  # noqa: F401 - installs torch.npu
        except Exception as exc:  # noqa: BLE001
            raise StageFailure(3, "runtime", f"torch_npu unavailable: {exc}") from exc
        info["npu"] = hasattr(torch, "npu")
        if not info["npu"]:
            raise StageFailure(3, "runtime", "importing torch_npu did not register torch.npu")
    info["torch_npu_version"] = getattr(sys.modules.get("torch_npu"), "__version__", None)
    return info


def load_attention_kernel(module: str | None, file: str | None, name: str) -> tuple[Callable, str]:
    """Load the kernel by dotted module or by private source path; no substitution."""
    if bool(module) == bool(file):
        raise StageFailure(4, "attention",
                           "give exactly one of --attention-module / --attention-file")
    origin = module or file
    if not name:
        raise StageFailure(4, "attention", "--attention-name is required")
    loaded = None
    if module:
        try:
            loaded = importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001
            raise StageFailure(4, "attention", f"cannot import {module!r}: {exc}") from exc
    else:
        if not os.path.isfile(file):
            raise StageFailure(4, "attention", f"attention source not found: {file}")
        sha = sha256_file(file)
        if sha != TIK_FA_SHA256:
            raise StageFailure(4, "attention",
                               f"attention source SHA {sha} != pinned {TIK_FA_SHA256} "
                               "(full equality required)")
        spec = importlib.util.spec_from_file_location("_h3_attn_kernel", file)
        if spec is None or spec.loader is None:
            raise StageFailure(4, "attention", f"cannot load module from {file}")
        loaded = importlib.util.module_from_spec(spec)
        sys.modules["_h3_attn_kernel"] = loaded
        try:
            spec.loader.exec_module(loaded)
        except Exception as exc:  # noqa: BLE001
            raise StageFailure(4, "attention", f"executing {file} failed: {exc}") from exc
    kernel = getattr(loaded, name, None)
    if kernel is None:
        raise StageFailure(4, "attention", f"{origin} has no {name!r}")
    if not callable(kernel):
        raise StageFailure(4, "attention", f"{origin}:{name} is not callable")
    return kernel, origin


def check_tik_kernel(kernel: Callable) -> dict[str, Any]:
    """Validate the exact TIK FA signature before spending 27 GiB of weights."""
    try:
        signature = inspect.signature(kernel)
    except (TypeError, ValueError):
        signature = None
    if signature is not None:
        parameters = list(signature.parameters)
        if parameters[:3] != ["q", "k", "v"] or len(parameters) < 3:
            raise StageFailure(
                4, "attention",
                f"kernel signature {signature} does not start with (q, k, v); expected "
                f"{TIK_FA_SIGNATURE}",
            )
        supported = [p for p in parameters[3:]
                     if p in ("scale", "stream", "n_pad")]
        if "n_pad" not in parameters:
            raise StageFailure(4, "attention",
                               f"kernel signature {signature} lacks n_pad; expected {TIK_FA_SIGNATURE}")
        return {"signature": str(signature), "optional": supported}
    return {"signature": "unavailable", "optional": []}


def tik_attention_adapter(kernel: Callable, *, heads: int, seq_len: int, head_dim: int,
                          device: str) -> Callable[[Any, Any, Any], Any]:
    """Adapt the model's (B, H, S, D) contract to the exact TIK FA contract.

    Refuses: non-FP16, non-NPU, wrong rank/head/dim, or a sequence length that is not a
    positive multiple of 16. This probe runs aligned lengths so ``n_pad`` stays 0; anything
    else is a hard error rather than an implicit pad the caller did not ask for.
    """
    torch = ht.require_torch()

    def attention(query, key, value):
        if query.dtype != torch.float16:
            raise StageFailure(4, "attention",
                               f"TIK FA requires FP16, got {query.dtype}; use --body-dtype float16")
        if query.device.type not in ("npu", "privateuseone"):
            raise StageFailure(4, "attention", f"TIK FA requires NPU tensors, got {query.device}")
        b, h, n, d = query.shape
        if (b, h, d) != (1, heads, head_dim):
            raise StageFailure(4, "attention",
                               f"unexpected attention shape {(b, h, n, d)}, expected "
                               f"(1, {heads}, S, {head_dim})")
        if n % 16 or n <= 0:
            raise StageFailure(4, "attention",
                               f"TIK FA needs N as a positive multiple of 16, got {n}")
        if d % 16:
            raise StageFailure(4, "attention", f"TIK FA needs D % 16 == 0, got {d}")
        query, key, value = (t.contiguous() for t in (query, key, value))
        output = kernel(query, key, value)
        if tuple(output.shape) != (b, h, n, d):
            raise StageFailure(4, "attention",
                               f"kernel returned {tuple(output.shape)}, expected {(b, h, n, d)}")
        return output

    del seq_len, device
    return attention


def attention_self_test(adapter: Callable, *, heads: int, seq_len: int, head_dim: int,
                        device: str) -> dict[str, Any]:
    """One call on the real shape before the checkpoint is loaded."""
    torch = ht.require_torch()
    target = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(7)
    q = torch.randn(1, heads, seq_len, head_dim, generator=generator,
                    dtype=torch.float16).to(target) * 0.1
    out = adapter(q, q.clone(), q.clone())
    if not torch.isfinite(out).all():
        raise StageFailure(4, "attention", "kernel produced non-finite output on the self test")
    return {"shape": list(out.shape), "dtype": str(out.dtype), "finite": True,
            "kind": "real-shape TIK FA self test (allocates kernel cache entry)"}


# ---------------------------------------------------------------------------
# Checkpoint: locate, config cross-check, pins, SHA
# ---------------------------------------------------------------------------
INDEX_NAME = "diffusion_pytorch_model.safetensors.index.json"


@dataclass(frozen=True)
class Checkpoint:
    root: str
    config_path: str
    index_path: str
    shard_paths: tuple[str, ...]
    pins_path: str | None


def locate_checkpoint(weights_dir: str) -> Checkpoint:
    """Accept the partition directory, its parent, or a repo root with fl2va_bf16/."""
    candidates = [weights_dir]
    for name in ("fl2va_bf16", "FL2VA", "transformer"):
        candidates.append(os.path.join(weights_dir, name))
    for root in candidates:
        index_path = os.path.join(root, INDEX_NAME)
        config_path = os.path.join(root, "config.json")
        if not (os.path.isfile(index_path) and os.path.isfile(config_path)):
            continue
        with open(index_path, "r", encoding="utf-8") as handle:
            weight_map = (json.load(handle) or {}).get("weight_map") or {}
        shards = tuple(os.path.join(root, name) for name in sorted(set(weight_map.values())))
        missing = [path for path in shards if not os.path.isfile(path)]
        if missing:
            raise StageFailure(6, "checkpoint", f"index points at missing shards: {missing}")
        if not shards:
            raise StageFailure(6, "checkpoint", "weight_map is empty")
        pins = None
        for parent in (root, os.path.dirname(root.rstrip("/")),
                       os.path.dirname(os.path.dirname(root.rstrip("/")))):
            candidate = os.path.join(parent, "verified-pins.json")
            if os.path.isfile(candidate):
                pins = candidate
                break
        return Checkpoint(root=root, config_path=config_path, index_path=index_path,
                          shard_paths=shards, pins_path=pins)
    raise StageFailure(
        6, "checkpoint",
        f"no config.json + {INDEX_NAME} under {weights_dir} or its fl2va_bf16/ subdirectory",
    )


def sha256_file(path: str, chunk_bytes: int = 32 * MIB) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _looks_hex(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdefABCDEF" for c in value))


def _looks_filename(value: Any) -> bool:
    return (isinstance(value, str)
            and (value.endswith(".safetensors") or value.endswith(".json")))


def _harvest_pins(node: Any, out: dict[str, str], prefix: str = "") -> None:
    """Collect filename -> sha256 from the real receipt shape ``{id: [part, filename, bytes, sha]}``."""
    if isinstance(node, Mapping):
        for key, value in node.items():
            name = str(key)
            entries = value if isinstance(value, (list, tuple)) else [value]
            filename = next((item for item in entries if _looks_filename(item)), None)
            digest = next((item for item in entries if _looks_hex(item)), None)
            if filename is not None and digest is not None:
                out[filename] = digest.lower()
                out.setdefault(os.path.basename(filename), digest.lower())
                continue
            if isinstance(value, str) and _looks_hex(value):
                out[name] = value.lower()
                out.setdefault(os.path.basename(name), value.lower())
                continue
            if isinstance(value, Mapping):
                digest = next(
                    (value[k] for k in ("sha256", "sha256sum", "sha", "hash", "digest")
                     if _looks_hex(value.get(k))),
                    None,
                )
                if digest is not None:
                    out[name] = digest.lower()
                    out.setdefault(os.path.basename(name), digest.lower())
                    continue
            _harvest_pins(value, out, f"{prefix}{name}/")
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            _harvest_pins(value, out, f"{prefix}{index}/")


def load_pins_file(path: str) -> dict[str, str]:
    with open(path, "r", encoding="utf-8") as handle:
        pins: dict[str, str] = {}
        _harvest_pins(json.load(handle), pins)
        return pins


def load_pins(checkpoint: Checkpoint) -> dict[str, str]:
    if not checkpoint.pins_path:
        return {}
    return load_pins_file(checkpoint.pins_path)


def verify_pins(checkpoint: Checkpoint, pins: Mapping[str, str],
                *, required: bool = False) -> dict[str, Any]:
    """Verify shard/config/index SHA against the receipt; report unmatched entries."""
    wanted = [checkpoint.config_path, checkpoint.index_path, *checkpoint.shard_paths]
    results, ok, matched = [], True, 0
    for path in wanted:
        name = os.path.basename(path)
        expected = pins.get(name)
        if expected is None:
            results.append({"file": name, "verified": None, "reason": "no pin entry"})
            ok = ok and not required
            continue
        actual = sha256_file(path)
        matches = actual == expected
        ok = ok and matches
        matched += 1
        results.append({"file": name, "verified": matches, "sha256": actual,
                        "expected": expected, "bytes": os.path.getsize(path)})
    return {"ok": ok, "verified_files": matched, "results": results,
            "pins_path": checkpoint.pins_path}


CONFIG_COMPARE = {
    "num_attention_heads": PINNED_ARCH.num_attention_heads,
    "attention_head_dim": PINNED_ARCH.attention_head_dim,
    "hidden_size": PINNED_ARCH.hidden_size,
    "num_layers": PINNED_ARCH.num_layers,
    "num_refiner_layers": PINNED_ARCH.num_refiner_layers,
    "ffn_dim": PINNED_ARCH.ffn_dim,
    "in_channels": PINNED_ARCH.in_channels,
    "audio_in_channels": PINNED_ARCH.audio_in_channels,
    "text_dim": PINNED_ARCH.text_dim,
    "freq_dim": PINNED_ARCH.freq_dim,
    "time_embed_hidden_dim": PINNED_ARCH.time_embed_hidden_dim,
    "time_embed_dim": PINNED_ARCH.time_embed_dim,
    "rope_freq_dim": PINNED_ARCH.rope_freq_dim,
    "rope_theta": PINNED_ARCH.rope_theta,
    "hyperflow_gate": PINNED_ARCH.hyperflow_gate,
}


def check_config(config_path: str) -> dict[str, Any]:
    """Cross-check config.json against the pinned architecture; report drift, never ignore."""
    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    mismatches, missing = [], []
    for key, expected in CONFIG_COMPARE.items():
        if key not in config:
            missing.append(key)
        elif config[key] != expected:
            mismatches.append({"key": key, "expected": expected, "actual": config[key]})
    warnings = []
    if missing:
        warnings.append(f"config omits {missing}; values taken from the pinned contract")
    dropped = config.get("dropped_blocks")
    if dropped is not None and tuple(dropped) != tuple(PINNED_ARCH.dropped_blocks):
        mismatches.append({"key": "dropped_blocks", "expected": list(PINNED_ARCH.dropped_blocks),
                           "actual": list(dropped)})
    if mismatches:
        raise StageFailure(6, "config", f"config.json drifted: {mismatches[:6]}",
                           mismatches=mismatches[:20])
    return {"mismatches": [], "warnings": warnings, "class_name": config.get("_class_name"),
            "inventory_note": "tensor-level truth is the 708-key index, checked by the loader"}


# ---------------------------------------------------------------------------
# Dtype residency plan (torch-free)
# ---------------------------------------------------------------------------
def audit_headers(checkpoint: Checkpoint, spec) -> dict[str, Any]:
    """Audit the real safetensors headers (keys + exact shapes) before any allocation."""
    try:
        from safetensors import safe_open
    except Exception as exc:  # noqa: BLE001
        raise StageFailure(2, "headers", f"safetensors is required: {exc}") from exc
    expected = ht.expected_state_dict(spec)
    seen: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str, str] = {}
    for path in checkpoint.shard_paths:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                try:
                    slice_ = handle.get_slice(name)
                except AttributeError as exc:  # pragma: no cover - old safetensors
                    raise StageFailure(
                        2, "headers",
                        "safetensors without get_slice(); cannot audit headers cheaply",
                    ) from exc
                seen[name] = tuple(int(v) for v in slice_.get_shape())
                dtypes[name] = str(slice_.get_dtype())
    missing = sorted(set(expected) - set(seen))
    unexpected = sorted(set(seen) - set(expected))
    shape_bad = {name: {"checkpoint": list(seen[name]), "contract": list(expected[name].shape)}
                 for name in sorted(set(expected) & set(seen))
                 if tuple(seen[name]) != tuple(expected[name].shape)}
    histogram: dict[str, int] = {}
    for dtype in dtypes.values():
        histogram[dtype] = histogram.get(dtype, 0) + 1
    report = {"tensors": len(seen), "expected": len(expected),
              "missing": missing[:20], "unexpected": unexpected[:20],
              "missing_count": len(missing), "unexpected_count": len(unexpected),
              "shape_mismatches": shape_bad, "dtype_histogram": histogram,
              "shards": [os.path.basename(p) for p in checkpoint.shard_paths]}
    report["ok"] = not (missing or unexpected or shape_bad)
    if not report["ok"]:
        raise StageFailure(6, "headers", "checkpoint headers do not match the contract",
                           audit=report)
    return report


def padded_rank_plan(name: str, ckpt_shape: Sequence[int], param_shape: Sequence[int]
                     ) -> dict[str, Any] | None:
    """Describe an unpadded-checkpoint -> zero-padded-runtime lowrank copy, or None.

    ``LowRankLinear.pad_rank`` pads the runtime rank to a multiple of 64, so the checkpoint
    stores ``(rank, in)`` / ``(out, rank)`` while the materialised parameter is
    ``(padded, in)`` / ``(out, padded)``. Returns the copy geometry; ``None`` means the shapes
    are expected to be equal and any difference is a real error.
    """
    ckpt, param = tuple(int(v) for v in ckpt_shape), tuple(int(v) for v in param_shape)
    if ckpt == param:
        return None
    kind = ("down" if name.endswith(".down.weight")
            else "up" if name.endswith(".up.weight") else None)
    if kind is None or len(ckpt) != 2 or len(param) != 2:
        return None
    padded = param[0] if kind == "down" else param[1]
    rank = ckpt[0] if kind == "down" else ckpt[1]
    other_ckpt = ckpt[1] if kind == "down" else ckpt[0]
    other_param = param[1] if kind == "down" else param[0]
    if other_ckpt != other_param:
        return None
    if padded != ((rank + 63) // 64) * 64:
        return None
    return {"kind": kind, "rank": rank, "padded": padded}


def target_dtype_for(name: str, body_dtype: str) -> str:
    return "float32" if ht.is_fp32_island(name) else body_dtype


def residency_plan(spec, *, body_dtype: str) -> dict[str, Any]:
    expected = ht.expected_state_dict(spec)
    census: dict[str, int] = {}
    fp32_islands = 0
    for name in expected:
        dtype = target_dtype_for(name, body_dtype)
        census[dtype] = census.get(dtype, 0) + 1
        fp32_islands += dtype == "float32"
    return {"tensors": len(expected), "dtype_census": census,
            "fp32_islands": fp32_islands, "body_dtype": body_dtype}


# ---------------------------------------------------------------------------
# Build on meta, materialise on device, stream the six shards
# ---------------------------------------------------------------------------
def materialize_model(spec, attention, *, device: str, body_dtype: str):
    """Build on meta (no memory), allocate device storage, fix FP32 islands and rope buffer."""
    torch = ht.require_torch()
    model_module = ht.load_model_module()
    target = torch.device(device)
    if body_dtype != "float16":
        raise StageFailure(4, "build",
                           "this kernel path is FP16-only: use --body-dtype float16")
    dtype = torch.float16
    with torch.device("meta"):
        model = model_module.build_model(spec, attention_backend=attention, device="meta",
                                         dtype=dtype)
    model = model.to_empty(device=target)

    expected = ht.expected_state_dict(spec)
    with torch.no_grad():
        for name, parameter in list(model.named_parameters()):
            planned = target_dtype_for(name, body_dtype)
            wanted = {"float32": torch.float32, "float16": torch.float16,
                      "bfloat16": torch.bfloat16}[planned]
            if parameter.dtype != wanted:
                parameter.data = torch.empty_like(parameter, dtype=wanted)
        rope = getattr(model, "rope", None)
        if rope is not None:
            inv = 1.0 / (
                float(spec.rope_theta)
                ** (torch.arange(0, 2 * spec.rope_freq_dim, 2, dtype=torch.float32,
                                device=target) / (2 * spec.rope_freq_dim))
            )
            rope.inv_freq = inv.to(target)
        for name, buffer in model.named_buffers():
            if buffer.is_floating_point() and not torch.isfinite(buffer).all():
                raise StageFailure(6, "build",
                                   f"non-persistent buffer {name} uninitialised after to_empty",
                                   buffer=name)
    model.eval()
    return model


def stream_checkpoint(model, checkpoint: Checkpoint, *, device: str, body_dtype: str
                      ) -> dict[str, Any]:
    """Load the shards tensor by tensor: one host read + one device copy in flight."""
    torch = ht.require_torch()
    try:
        from safetensors import safe_open
    except Exception as exc:  # noqa: BLE001
        raise StageFailure(2, "loader", f"safetensors is required: {exc}") from exc
    with open(checkpoint.index_path, "r", encoding="utf-8") as handle:
        weight_map = (json.load(handle) or {}).get("weight_map") or {}
    own = set(model.state_dict())
    if set(weight_map) != own:
        missing = sorted(own - set(weight_map))
        unexpected = sorted(set(weight_map) - own)
        raise StageFailure(6, "loader",
                           f"key set mismatch: missing={missing[:8]} ({len(missing)}) "
                           f"unexpected={unexpected[:8]} ({len(unexpected)})",
                           missing=missing[:20], unexpected=unexpected[:20])
    dtypes = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    device_obj = torch.device(device)
    by_shard: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(name)
    loaded, census, peak = 0, {}, 0
    padded_loads: list[dict[str, Any]] = []
    started = time.time()
    for path in checkpoint.shard_paths:
        shard = os.path.basename(path)
        names = by_shard.get(shard)
        if not names:
            raise StageFailure(6, "loader", f"index shard {shard} has no tensors")
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in sorted(names):
                tensor = handle.get_tensor(name)
                peak = max(peak, tensor.numel() * tensor.element_size())
                planned = target_dtype_for(name, body_dtype)
                parameter = model.get_parameter(name)
                geometry = padded_rank_plan(name, tensor.shape, parameter.shape)
                if geometry is None and tuple(parameter.shape) != tuple(tensor.shape):
                    raise StageFailure(
                        6, "loader",
                        f"{name}: checkpoint {tuple(tensor.shape)} != model "
                        f"{tuple(parameter.shape)}")
                if parameter.dtype != dtypes[planned]:
                    raise StageFailure(
                        6, "loader",
                        f"{name}: planned {parameter.dtype} != load target {dtypes[planned]}")
                # Cast on the host, then one H2D copy: the device never holds a second copy.
                staged = tensor.to(dtype=dtypes[planned])
                del tensor
                with torch.no_grad():
                    if geometry is None:
                        parameter.copy_(staged)
                    else:
                        # The runtime rank is zero-padded to 64; the checkpoint is unpadded.
                        parameter.zero_()
                        rank = geometry["rank"]
                        if geometry["kind"] == "down":
                            parameter[:rank].copy_(staged)
                        else:
                            parameter[:, :rank].copy_(staged)
                        padded_loads.append({"name": name, **geometry})
                del staged
                loaded += 1
                census[planned] = census.get(planned, 0) + 1
        gc.collect()
        print(f"[loader] {shard}: {len(names)} tensors, {loaded} total, "
              f"{time.time() - started:.1f}s", file=sys.stderr, flush=True)
    return {"loaded": loaded, "dtype_census": census,
            "peak_host_tensor_mib": peak // MIB,
            "padded_lowrank_tensors": len(padded_loads),
            "padded_lowrank_sample": padded_loads[:4],
            "seconds": round(time.time() - started, 2)}


# ---------------------------------------------------------------------------
# Probe batch, forward, device memory
# ---------------------------------------------------------------------------
def build_probe_batch(torch, spec, *, text_rows: int = 64, video_rows: int = 62,
                      audio_rows: int = 2, steps: int = 6, step: int = 0):
    """Packed sequence whose lengths satisfy the TIK FA multiples (refiner 16, main 32)."""
    if text_rows % 16:
        raise StageFailure(4, "probe", f"text rows must be a multiple of 16, got {text_rows}")
    seq_len = text_rows + video_rows + audio_rows
    if seq_len % 16:
        raise StageFailure(4, "probe",
                           f"packed sequence must be a multiple of 16, got {seq_len}")
    text_indices = list(range(text_rows))
    video_indices = list(range(text_rows, text_rows + video_rows))
    audio_indices = list(range(text_rows + video_rows, seq_len))
    plan = plan_steps(evaluations=steps, video_indices=video_indices,
                      audio_indices=audio_indices, num_text_tokens=text_rows)[step]
    generator = torch.Generator(device="cpu").manual_seed(20261201)
    batch = {
        "hidden_states": torch.randn(len(video_indices), spec.video_patch_dim,
                                     generator=generator) * 0.1,
        "audio_hidden_states": torch.randn(len(audio_indices), spec.audio_in_channels,
                                           generator=generator) * 0.1,
        "encoder_hidden_states": torch.randn(text_rows, spec.text_dim,
                                             generator=generator) * 0.02,
        "timestep": torch.tensor(plan.unique_t, dtype=torch.float32),
        "endpoint_timestep": torch.tensor(plan.unique_r, dtype=torch.float32),
        "timestep_indices": torch.tensor(plan.row_indices, dtype=torch.long),
        "token_tags": torch.tensor(
            [0] * text_rows + [1] * len(video_indices) + [2] * len(audio_indices),
            dtype=torch.long),
        "position_ids": torch.tensor(
            [[0, row // 8, row % 8] for row in range(seq_len)], dtype=torch.long),
        "video_indices": torch.tensor(video_indices, dtype=torch.long),
        "audio_indices": torch.tensor(audio_indices, dtype=torch.long),
        "text_indices": torch.tensor(text_indices, dtype=torch.long),
    }
    return batch, seq_len


def device_free_mib(torch, device: str) -> int | None:
    index = int(device.split(":")[1]) if ":" in device else 0
    try:
        if hasattr(torch, "npu") and torch.npu.is_available():
            free, _total = torch.npu.mem_get_info(index)
            return int(free) // MIB
        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info(index)
            return int(free) // MIB
    except Exception:  # noqa: BLE001 - absence of a query is not an error
        return None
    return None


def host_peak_mib() -> int:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(usage) // 1024  # Linux reports KiB
    except Exception:  # noqa: BLE001
        return -1


def fp32_audit(model, spec) -> dict[str, Any]:
    """Every FP32 island must really be FP32 on the device; report by name."""
    expected = ht.expected_state_dict(spec)
    islands = sorted(name for name, c in expected.items() if c.role == "FP32")
    actual: dict[str, str] = {}
    for name in islands:
        parameter = model.get_parameter(name)
        actual[name] = str(parameter.dtype)
    bad = {name: dtype for name, dtype in actual.items() if dtype != "torch.float32"}
    return {"fp32_modules": islands, "count": len(islands), "dtypes": actual,
            "ok": not bad, "violations": bad}


def device_memory(torch, device: str) -> dict[str, Any]:
    result: dict[str, Any] = {"device": device}
    index = int(device.split(":")[1]) if ":" in device else 0
    try:
        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.synchronize()
            result.update({
                "backend": "npu",
                "allocated_mib": torch.npu.memory_allocated(index) // MIB,
                "reserved_mib": torch.npu.memory_reserved(index) // MIB,
                "max_allocated_mib": torch.npu.max_memory_allocated(index) // MIB,
                "max_reserved_mib": torch.npu.max_memory_reserved(index) // MIB,
            })
            try:
                free, total = torch.npu.mem_get_info(index)
                result["free_mib"] = free // MIB
                result["total_mib"] = total // MIB
            except Exception:  # noqa: BLE001 - informational only
                pass
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
            result.update({"backend": "cuda",
                           "allocated_mib": torch.cuda.memory_allocated(index) // MIB,
                           "reserved_mib": torch.cuda.memory_reserved(index) // MIB,
                           "max_allocated_mib": torch.cuda.max_memory_allocated(index) // MIB,
                           "max_reserved_mib": torch.cuda.max_memory_reserved(index) // MIB})
        else:
            result["backend"] = "cpu"
    except Exception as exc:  # noqa: BLE001 - reporting must not kill the run
        result["error"] = repr(exc)
    return result


def run_forward(model, batch, *, device: str) -> dict[str, Any]:
    torch = ht.require_torch()
    target = torch.device(device)
    tensors = {name: value.to(target) for name, value in batch.items()}
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()
    started = time.time()
    with torch.inference_mode():
        video, audio = model(**tensors)
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()
    wall = time.time() - started
    return {
        "wall_seconds": round(wall, 3),
        "video_shape": list(video.shape),
        "audio_shape": list(audio.shape),
        "video_dtype": str(video.dtype),
        "audio_dtype": str(audio.dtype),
        "video_finite": bool(torch.isfinite(video).all()),
        "audio_finite": bool(torch.isfinite(audio).all()),
        "abs_sum": float(video.float().abs().sum().item() + audio.float().abs().sum().item()),
        "seq_len": int(tensors["position_ids"].shape[0]),
        "pairs": int(tensors["timestep"].shape[0]),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights-dir", required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--attention-module")
    source.add_argument("--attention-file")
    parser.add_argument("--attention-name", default="flash_attention_910a")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--body-dtype", default="float16", choices=BODY_DTYPES)
    parser.add_argument("--budget-mib", type=int, default=32768)
    parser.add_argument("--margin-mib", type=int, default=512,
                        help="allocator/runtime margin inside the budget estimate")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--require-pins", action="store_true")
    parser.add_argument("--pins-file", default=None,
                        help="explicit verified-pins.json for the eight release objects")
    # Defaults are the two shapes the card already preflighted: refiner (1,56,64,128) and
    # blocks (1,56,128,128), so a warm kernel dir means no cold compile.
    parser.add_argument("--text-rows", type=int, default=64)
    parser.add_argument("--video-rows", type=int, default=62)
    parser.add_argument("--audio-rows", type=int, default=2)
    parser.add_argument("--steps", type=int, default=6, choices=(4, 6, 8))
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--out", default=None)
    return parser.parse_args(argv)


def emit(report: Mapping[str, Any], out: str | None) -> None:
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if out:
        with open(out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report: dict[str, Any] = {"alias": PROSPECTIVE_ALIAS, "weights_revision": REVISION,
                              "sampler_revision": UPSTREAM_REVISION, "ok": False}
    stage = "start"
    try:
        # 1. checkpoint + per-object pins (torch-free)
        stage = "checkpoint"
        checkpoint = locate_checkpoint(args.weights_dir)
        report["checkpoint"] = {
            "root": checkpoint.root,
            "shards": [os.path.basename(p) for p in checkpoint.shard_paths],
            "shard_bytes": [os.path.getsize(p) for p in checkpoint.shard_paths],
            "pins_path": checkpoint.pins_path,
        }
        if args.pins_file:
            pins_path = args.pins_file
            if not os.path.isfile(pins_path):
                raise StageFailure(6, "pins", f"pins file not found: {pins_path}")
            pins = load_pins_file(pins_path)
            report["pins"] = {"entries": len(pins), "path": pins_path, "explicit": True}
        else:
            pins = load_pins(checkpoint)
            report["pins"] = {"entries": len(pins), "path": checkpoint.pins_path}
        if args.require_pins and not pins:
            raise StageFailure(6, "pins", "verified-pins.json not found next to the weights")
        if pins:
            verification = verify_pins(checkpoint, pins, required=args.require_pins)
            report["pin_verification"] = verification
            if not verification["ok"]:
                raise StageFailure(6, "pins", "per-file SHA verification failed")
        if args.verify_only:
            report.update({"ok": True, "stage": "verified"})
            emit(report, args.out)
            return 0

        # 2. config cross-check + fail-closed estimate (torch-free)
        stage = "configure"
        report["config_check"] = check_config(checkpoint.config_path)
        weights = weight_bytes(PINNED_ARCH)
        seq_len = args.text_rows + args.video_rows + args.audio_rows
        budget = budget_check(weights, budget_mib=args.budget_mib, seq_len=seq_len,
                              spec=PINNED_ARCH, margin_mib=args.margin_mib)
        plan = residency_plan(PINNED_ARCH, body_dtype=args.body_dtype)
        report["budget"] = budget
        report["residency_plan"] = plan
        report["estimates"] = weights
        report["precision"] = {
            "release_body_dtype": "bfloat16",
            "run_body_dtype": args.body_dtype,
            "fp32_islands_preserved": plan["fp32_islands"],
            "numeric_change": (
                "body tensors are cast bfloat16 -> float16 because the TIK FA kernel requires "
                "FP16; FP32 islands stay FP32. This is an attributable numeric change for the "
                "probe, not a quality claim; the release weights themselves are bf16."
            ),
        }
        if args.tp != 1:
            raise StageFailure(7, "tp",
                               f"--tp {args.tp} is not implemented in this build; the "
                               "per-device floor is in `budget`, not a fit claim")
        if budget["device_transient_mib"] + 1 > budget["budget_mib"]:
            raise StageFailure(5, "budget", "budget too small for a single weight copy")
        if not budget["fits"]:
            raise StageFailure(5, "budget",
                               f"estimate {budget['required_mib']} MiB > "
                               f"{budget['budget_mib']} MiB; refusing to start")
        if args.dry_run:
            report["attention"] = {"kernel": args.attention_name,
                                   "source": args.attention_module or args.attention_file,
                                   "self_test": "skipped (dry run)"}
            report.update({"ok": True, "stage": "dry_run",
                           "note": "estimates only: no weights read, no torch needed"})
            emit(report, args.out)
            return 0

        # 3. runtime + explicit TIK FA kernel
        stage = "runtime"
        try:
            torch = ht.require_torch()
        except RuntimeError as exc:
            raise StageFailure(3, "runtime", f"torch unavailable: {exc}") from exc
        report["runtime_info"] = ensure_torch_npu(torch)
        report["npu"] = configure_npu(torch, args.device)
        report["torch"] = report["runtime_info"]["torch"]
        report["env"] = {name: bool(os.environ.get(name)) for name in TIK_FA_ENV}
        if not all(report["env"].values()):
            raise StageFailure(2, "runtime", f"TIK FA env incomplete: {report['env']}")

        stage = "attention"
        kernel, origin = load_attention_kernel(args.attention_module, args.attention_file,
                                               args.attention_name)
        spec = ht.load_model_module().HyperFlowArchSpec.from_pinned()
        report["attention"] = {"origin": origin, "name": args.attention_name,
                               "signature_expected": TIK_FA_SIGNATURE,
                               "checks": check_tik_kernel(kernel)}

        stage = "attention_self_test"
        adapter = tik_attention_adapter(kernel, heads=spec.num_attention_heads,
                                        seq_len=seq_len, head_dim=spec.attention_head_dim,
                                        device=args.device)
        report["attention"]["self_test"] = attention_self_test(
            adapter, heads=spec.num_attention_heads, seq_len=seq_len,
            head_dim=spec.attention_head_dim, device=args.device)

        # 4. measured-memory gate, then meta build + streaming load
        stage = "build"
        stage = "headers"
        report["headers"] = audit_headers(checkpoint, spec)
        stage = "build"
        free_mib = device_free_mib(torch, args.device)
        report["device_free_mib_before_load"] = free_mib
        if free_mib is not None and weight_bytes(spec)["total_mib"] + 256 > free_mib:
            raise StageFailure(
                5, "build",
                f"device reports {free_mib} MiB free but the weights alone are "
                f"{weight_bytes(spec)['total_mib']} MiB; refusing to start "
                "(no offload, no partial load)",
                free_mib=free_mib,
            )
        model = materialize_model(spec, adapter, device=args.device,
                                  body_dtype=args.body_dtype)
        report["device_memory_after_materialize"] = device_memory(torch, args.device)
        stage = "load"
        report["load"] = stream_checkpoint(model, checkpoint, device=args.device,
                                           body_dtype=args.body_dtype)
        stage = "verify_loaded"
        report["resident"] = model.assert_resident(args.device)
        if report["load"]["dtype_census"] != plan["dtype_census"]:
            raise StageFailure(6, "verify_loaded",
                               f"dtype census {report['load']['dtype_census']} != planned "
                               f"{plan['dtype_census']}")
        report["fp32_audit"] = fp32_audit(model, spec)
        if not report["fp32_audit"]["ok"]:
            raise StageFailure(6, "verify_loaded",
                               f"FP32 island not preserved: {report['fp32_audit']['violations']}")
        report["memory_timeline"] = [
            {"stage": "after_materialize", **report.get("device_memory_after_materialize", {})},
            {"stage": "after_load", **device_memory(torch, args.device)},
        ]
        report["host_peak_mib"] = host_peak_mib()

        # 5. one full forward
        stage = "forward"
        batch, seq_len = build_probe_batch(torch, spec, text_rows=args.text_rows,
                                           video_rows=args.video_rows,
                                           audio_rows=args.audio_rows,
                                           steps=args.steps, step=args.step)
        report["probe"] = {"text_rows": args.text_rows, "video_rows": args.video_rows,
                           "audio_rows": args.audio_rows, "seq_len": seq_len,
                           "heads": spec.num_attention_heads,
                           "head_dim": spec.attention_head_dim, "steps": args.steps,
                           "step": args.step}
        report["memory_timeline"].append({"stage": "before_forward",
                                          **device_memory(torch, args.device)})
        report["forward"] = run_forward(model, batch, device=args.device)
        report["device_memory_after_forward"] = device_memory(torch, args.device)
        report["memory_timeline"].append({"stage": "after_forward",
                                          **report["device_memory_after_forward"]})
        report["host_peak_mib"] = host_peak_mib()
        report.update({"ok": True, "stage": "done",
                       "note": ("one full transformer forward on the real checkpoint; not an "
                                "end-to-end pipeline (no text encoder/VAE/scheduler), and no "
                                "claim about longer sequences or TP")})
        emit(report, args.out)
        return 0
    except StageFailure as failure:
        report.update({"ok": False, "stage": failure.stage,
                       "error": {"code": failure.code, "stage": failure.stage,
                                 "message": failure.message, **failure.details},
                       "exit_code": failure.code})
        emit(report, args.out)
        return failure.code
    except Exception as exc:  # noqa: BLE001 - emit structured evidence, then fail
        report.update({"ok": False, "stage": stage,
                       "error": {"code": 8, "stage": stage, "type": type(exc).__name__,
                                 "message": repr(exc)},
                       "exit_code": 8})
        emit(report, args.out)
        return 8


if __name__ == "__main__":
    sys.exit(main())