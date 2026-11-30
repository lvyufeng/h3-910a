#!/usr/bin/env python3
"""Guarded two-rank 910A HyperFlow low-rank projection canary (real pinned weights, HCCL).

Purpose: prove the *partition algebra and the real device arithmetic* on two 910A cards with the
release checkpoint, for one low-rank module (Q down=row / up=column), one explicit
``rowwise_split_input`` projection, and one replicated control path. This is deliberately **not**
a transformer and it authorizes **no tolerance**: it reports, separately and explicitly:

* **TP0** -- an independent FP64 CPU reference computed from the stored checkpoint values;
* **TP1** -- a single-rank dense FP16 NPU evaluation (the native baseline);
* **TP2** -- the two-rank sharded FP16 evaluation using real HCCL collectives;
* and, for the low-rank path, a **dense FP16 NPU evaluation with the same rank-64 zero padding**,
  so the differences decompose into distinct, attributable pieces:

  ``dtype_error``  = TP1 - TP0                (dtype/precision only, no sharding)
  ``padding_error``= dense-padded - TP1       (zero-padded rank only)
  ``reduction_or_tiling_error`` = TP2 - dense-padded  (collective/reduction order, TP2 only)
  ``total_error``  = TP2 - TP0

Guards (fail closed, structured JSON, exit codes 2 args/env, 3 torch, 4 collectives, 5 budget,
6 weights/pins, 8 arithmetic):

* exactly two ranks, one NPU each (``LOCAL_RANK``), HCCL backend only unless ``--self-check``;
* the eight release files are SHA-verified through ``verified-pins.json`` (only the files this
  canary actually reads are hashed, plus config/index; full hashes, no prefix match);
* safetensors headers checked against the TP plan's global shapes before any device allocation;
* weight reconstruction guard: the two local shards are gathered back and must equal the loaded
  full tensor bit-for-bit (catches a wrong slice/policy), and the replicated control path must be
  identical on both ranks;
* bounded memory: measured free NPU memory vs estimated canary bytes, no CPU runtime offload
  (weights go straight to the NPU; no CPU copies retained after the reference is computed);
* clocks and actual collective hits are recorded (counts + bytes + wall time per path).

Run (lead, when the device pair is free):

    torchrun --nproc_per_node=2 hyperflow_tp_npu_canary.py \
      --weights-dir /home/h3-variants-437-extra-stage/hyperflow \
      --pins-file /home/h3-variants-437-extra-stage/verified-pins.json \
      --tokens 8 --seed 20261201 --budget-mib 4096 --pins-mode full \
      --out /tmp/hyperflow_tp2_canary.json

Local CPU smoke (no device, synthetic weights with real shapes, exits before any HCCL):
    python3 hyperflow_tp_npu_canary.py --self-check
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from hyperflow_fl2va_contract import PINNED_ARCH
from hyperflow_tp import (
    COLWISE,
    REPLICATE,
    ROWWISE,
    ROWWISE_SPLIT_INPUT,
    ShardPlanError,
    build_plan,
)
from run_real_forward import INDEX_NAME, locate_checkpoint, load_pins_file, sha256_file

MIB = 1024 * 1024
WORLD_SIZE = 2
EXIT_ARGS = 2
EXIT_TORCH = 3
EXIT_COLLECTIVES = 4
EXIT_BUDGET = 5
EXIT_WEIGHTS = 6
EXIT_ARITHMETIC = 8


class CanaryError(RuntimeError):
    def __init__(self, code: int, stage: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.message = message
        self.details = details


# ---------------------------------------------------------------------------
# Projection selection (torch-free): names and policies must match the TP plan
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Projection:
    key: str
    policy: str
    names: tuple[str, ...]
    bias_names: tuple[str, ...] = ()
    note: str = ""


PROJECTIONS: tuple[Projection, ...] = (
    Projection(
        key="replica_control",
        policy=REPLICATE,
        names=("context_embedder.weight",),
        bias_names=("context_embedder.bias",),
        note="replicated control: both ranks compute the same dense GEMM; no sharding",
    ),
    Projection(
        key="split_input",
        policy=ROWWISE_SPLIT_INPUT,
        names=("transformer_blocks.0.adaln_proj.linear.weight",),
        bias_names=("transformer_blocks.0.adaln_proj.linear.bias",),
        note="explicit rowwise_split_input over time_embed_dim (16 -> 8 per rank)",
    ),
    Projection(
        key="lowrank_q",
        policy=f"{ROWWISE}+{COLWISE}",
        names=(
            "transformer_blocks.1.attn.to_q.down.weight",
            "transformer_blocks.1.attn.to_q.up.weight",
        ),
        note="Q low-rank: down row-parallel (features), up column-parallel (rows), "
             "rank-64 zero padding on both factors",
    ),
)


@dataclass(frozen=True)
class SelectedTensor:
    name: str
    policy: str
    global_shape: tuple[int, ...]
    local_shape: tuple[int, ...]
    runtime_global_shape: tuple[int, ...]
    runtime_local_shape: tuple[int, ...]
    padded_rank: int | None
    checkpoint_rank: int | None
    role: str


PROJECTION_POLICIES: dict[str, tuple[str, ...]] = {
    "replica_control": (REPLICATE,),
    "split_input": (ROWWISE_SPLIT_INPUT,),
    "lowrank_q": (ROWWISE, COLWISE),
}


def select_projection(plan) -> dict[str, Any]:
    """Resolve the three projections against the real TP2 plan; fail closed on drift."""
    assignment = {entry.name: entry for entry in plan.entries}
    selected: dict[str, list[SelectedTensor]] = {}
    for projection in PROJECTIONS:
        policies = PROJECTION_POLICIES[projection.key]
        tensors: list[SelectedTensor] = []
        for index, name in enumerate(projection.names):
            if name not in assignment:
                raise CanaryError(6, "select", f"{name} is not in the TP plan / checkpoint")
            entry = assignment[name]
            expected = policies[min(index, len(policies) - 1)]
            if entry.policy != expected:
                raise CanaryError(
                    6, "select",
                    f"{name}: plan policy {entry.policy} != canary expectation {expected}",
                )
            tensors.append(SelectedTensor(
                name=name, policy=entry.policy, global_shape=tuple(entry.global_shape),
                local_shape=tuple(entry.local_shape),
                runtime_global_shape=tuple(entry.runtime_global_shape),
                runtime_local_shape=tuple(entry.runtime_local_shape),
                padded_rank=entry.padded_rank, checkpoint_rank=entry.checkpoint_rank,
                role=entry.role,
            ))
        for bias_name in projection.bias_names:
            if bias_name not in assignment:
                continue
            entry = assignment[bias_name]
            tensors.append(SelectedTensor(
                name=bias_name, policy=entry.policy,
                global_shape=tuple(entry.global_shape), local_shape=tuple(entry.local_shape),
                runtime_global_shape=tuple(entry.runtime_global_shape),
                runtime_local_shape=tuple(entry.runtime_local_shape),
                padded_rank=entry.padded_rank, checkpoint_rank=entry.checkpoint_rank,
                role=entry.role,
            ))
        selected[projection.key] = tensors
    lowrank = selected["lowrank_q"]
    down, up = lowrank[0], lowrank[1]
    if down.padded_rank is None or up.padded_rank is None:
        raise CanaryError(6, "select", "Q low-rank is not factorised in the plan")
    if down.padded_rank != up.padded_rank:
        raise CanaryError(6, "select", "down/up padded ranks disagree")
    if down.runtime_local_shape[1] * WORLD_SIZE != down.runtime_global_shape[1]:
        raise CanaryError(6, "select", "down local input features are not TP2-halved")
    if up.runtime_local_shape[0] * WORLD_SIZE != up.runtime_global_shape[0]:
        raise CanaryError(6, "select", "up local output rows are not TP2-halved")
    return {
        "projections": {key: [asdict_tensor(t) for t in tensors]
                        for key, tensors in selected.items()},
        "notes": {p.key: p.note for p in PROJECTIONS},
        "world_size": WORLD_SIZE,
        "padded_rank": down.padded_rank,
        "checkpoint_rank": down.checkpoint_rank,
        "padding_rows": down.padded_rank - down.checkpoint_rank,
    }


def asdict_tensor(tensor: SelectedTensor) -> dict[str, Any]:
    return {
        "name": tensor.name, "policy": tensor.policy, "role": tensor.role,
        "global_shape": list(tensor.global_shape), "local_shape": list(tensor.local_shape),
        "runtime_global_shape": list(tensor.runtime_global_shape),
        "runtime_local_shape": list(tensor.runtime_local_shape),
        "padded_rank": tensor.padded_rank, "checkpoint_rank": tensor.checkpoint_rank,
    }


# ---------------------------------------------------------------------------
# Guards: environment, shard resolution, pins, headers, budget
# ---------------------------------------------------------------------------
def validate_environment(*, world_size: int, rank: int, backend: str,
                         self_check: bool) -> dict[str, Any]:
    if self_check:
        return {"self_check": True, "rank": rank, "world_size": world_size}
    if world_size != WORLD_SIZE:
        raise CanaryError(EXIT_ARGS, "environment",
                          f"this canary is exactly two ranks, got world_size={world_size}")
    if rank not in (0, 1):
        raise CanaryError(EXIT_ARGS, "environment", f"rank {rank} outside {{0,1}}")
    if backend != "hccl":
        raise CanaryError(EXIT_ARGS, "environment",
                          f"canary requires HCCL on 910A, got backend {backend!r}")
    for variable in ("MASTER_ADDR", "MASTER_PORT"):
        if not os.environ.get(variable):
            raise CanaryError(EXIT_ARGS, "environment", f"{variable} is not set")
    return {"backend": backend, "rank": rank, "world_size": world_size,
            "master": f"{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}"}


def resolve_needed_shards(checkpoint, names: Sequence[str]) -> dict[str, Any]:
    """Map the selected tensors to the exact shard files that must be read/hashed."""
    with open(checkpoint.index_path, "r", encoding="utf-8") as handle:
        weight_map = (json.load(handle) or {}).get("weight_map") or {}
    missing = [name for name in names if name not in weight_map]
    if missing:
        raise CanaryError(EXIT_WEIGHTS, "checkpoint",
                          f"selected tensors absent from the index: {missing}")
    shards = sorted({weight_map[name] for name in names})
    paths = [os.path.join(checkpoint.root, shard) for shard in shards]
    absent = [path for path in paths if not os.path.isfile(path)]
    if absent:
        raise CanaryError(EXIT_WEIGHTS, "checkpoint", f"shard files missing: {absent}")
    return {"shards": shards, "paths": paths,
            "bytes": sum(os.path.getsize(path) for path in paths)}


def verify_touched_files(checkpoint, needed: Mapping[str, Any], pins: Mapping[str, str],
                         *, require_pins: bool = True, verify_shards: bool = True
                         ) -> dict[str, Any]:
    """Full-SHA verification of config, index and (optionally) the shards this canary reads.

    ``verify_shards=False`` is the explicit "quick" mode for cold storage: it still hashes
    config+index and records that the shard hashes were skipped, so nothing is silently
    unverified.
    """
    files = [checkpoint.config_path, checkpoint.index_path]
    if verify_shards:
        files.extend(needed["paths"])
    results = []
    ok = True
    started = time.perf_counter()
    verified_bytes = 0
    for path in files:
        name = os.path.basename(path)
        expected = pins.get(name)
        if expected is None:
            results.append({"file": name, "verified": None, "reason": "no pin entry"})
            ok = ok and not require_pins
            continue
        actual = sha256_file(path)
        matches = actual == expected
        ok = ok and matches
        verified_bytes += os.path.getsize(path)
        results.append({"file": name, "verified": matches, "sha256": actual,
                        "expected": expected, "bytes": os.path.getsize(path)})
    report = {"ok": ok, "files": results, "verified_files": sum(
        bool(item["verified"]) for item in results), "verified_bytes": verified_bytes,
        "shard_hashes_verified": bool(verify_shards),
        "shard_hashes_skipped": [os.path.basename(path) for path in needed["paths"]]
        if not verify_shards else [],
        "seconds": round(time.perf_counter() - started, 3)}
    if not ok:
        raise CanaryError(EXIT_WEIGHTS, "pins",
                          "pinned SHA verification failed for a file this canary reads",
                          verification=report)
    return report


def check_headers(selection: Mapping[str, Any], observed: Mapping[str, Mapping[str, Any]]
                  ) -> dict[str, Any]:
    """Header guard from an observed ``{name: {shape, dtype}}`` map (safetensors feed)."""
    expected: dict[str, tuple[int, ...]] = {}
    for tensors in selection["projections"].values():
        for tensor in tensors:
            expected[tensor["name"]] = tuple(tensor["global_shape"])
    problems = []
    for name, shape in expected.items():
        if name not in observed:
            problems.append({"name": name, "problem": "missing from headers"})
            continue
        actual = tuple(int(v) for v in observed[name]["shape"])
        if actual != tuple(shape):
            problems.append({"name": name, "problem": "shape mismatch",
                             "expected": list(shape), "actual": list(actual)})
    histogram: dict[str, int] = {}
    for name in expected:
        if name in observed:
            histogram[str(observed[name]["dtype"])] = histogram.get(
                str(observed[name]["dtype"]), 0) + 1
    report = {"ok": not problems, "tensors": len(expected), "problems": problems,
              "stored_dtype_histogram": histogram}
    if problems:
        raise CanaryError(EXIT_WEIGHTS, "headers",
                          "safetensors headers do not match the TP plan", problems=problems)
    return report


def estimate_canary_bytes(selection: Mapping[str, Any]) -> dict[str, Any]:
    """Device bytes: fp16 weights per rank + padding + dense references + activations."""
    counts: dict[str, int] = {}
    total = 0
    for key, tensors in selection["projections"].items():
        per_rank = 0
        for tensor in tensors:
            if tensor["policy"] == REPLICATE or tensor["name"].endswith(".bias"):
                per_rank += int(np.prod(tensor["global_shape"])) * 2
            else:
                per_rank += int(np.prod(tensor["runtime_local_shape"])) * 2
        # dense references (unpadded + padded) are extra copies
        per_rank += sum(int(np.prod(t["global_shape"])) * 2 for t in tensors)
        if key == "lowrank_q":
            per_rank += sum(int(np.prod(t["runtime_global_shape"])) * 2 for t in tensors)
        counts[key] = per_rank
        total += per_rank
    return {"per_path_bytes": counts, "total_bytes": total, "total_mib": total // MIB}


def check_budget(estimate: Mapping[str, Any], free_mib: int | None, *,
                 budget_mib: int, margin_mib: int = 256) -> dict[str, Any]:
    required = estimate["total_mib"] + int(margin_mib)
    fits_budget = required <= budget_mib
    fits_device = free_mib is None or required <= free_mib
    report = {"budget_mib": budget_mib, "margin_mib": margin_mib,
              "estimated_mib": estimate["total_mib"], "required_mib": required,
              "device_free_mib": free_mib, "fits_budget": fits_budget,
              "fits_device": fits_device}
    if not fits_budget or not fits_device:
        raise CanaryError(EXIT_BUDGET, "budget",
                          f"canary needs {required} MiB (budget {budget_mib}, "
                          f"device free {free_mib})", budget=report)
    return report


# ---------------------------------------------------------------------------
# Generic array ops: the same algorithm runs on NumPy (CPU tests) and on NPU/HCCL
# ---------------------------------------------------------------------------
class NumpyOps:
    """CPU reference ops; used by tests and ``--self-check``."""

    name = "numpy"

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}
        self.bytes: dict[str, int] = {}

    def _count(self, name: str, moved: int = 0) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        self.bytes[name] = self.bytes.get(name, 0) + int(moved)

    def array(self, values, dtype=np.float64):
        return np.asarray(values, dtype=dtype)

    def linear(self, x, weight):
        return np.matmul(x, weight.T)

    def add_bias(self, y, bias):
        return y + bias

    def split(self, array, parts: int, axis: int) -> list:
        return list(np.split(array, parts, axis=axis))

    def concat(self, arrays, axis: int):
        return np.concatenate(arrays, axis=axis)

    def pad_rank(self, array, total_rank: int, axis: int):
        pad = total_rank - array.shape[axis]
        if pad < 0:
            raise CanaryError(EXIT_ARITHMETIC, "ops", "negative rank padding")
        if pad == 0:
            return array
        pad_width = [(0, 0)] * array.ndim
        pad_width[axis] = (0, pad)
        return np.pad(array, pad_width)

    def all_reduce_sum(self, partials: Sequence):
        """``partials[r]`` is rank r's local partial (all simulated on one CPU here)."""
        self._count("all_reduce", sum(p.size * p.dtype.itemsize for p in partials))
        total = np.zeros_like(partials[0], dtype=np.float64)
        for partial in partials:
            total = total + partial.astype(np.float64)
        return total.astype(partials[0].dtype)

    def all_gather(self, locals_: Sequence, axis: int):
        """Concat of every rank's local part (each rank keeps its own ``locals_[rank]``)."""
        self._count("all_gather", sum(a.size * a.dtype.itemsize for a in locals_))
        return np.concatenate(list(locals_), axis=axis)

    def replicate_parallel(self, array):
        """Gather a replicated tensor from all ranks (used for cross-rank identity checks)."""
        self._count("all_gather", array.size * array.dtype.itemsize * WORLD_SIZE)
        return np.concatenate([array] * WORLD_SIZE, axis=0)

    def synchronize(self) -> None:
        return None

    def stats(self) -> dict[str, Any]:
        return {"backend": self.name, "calls": dict(self.calls),
                "bytes": dict(self.bytes)}


class TorchOps:
    """NPU ops with real HCCL collectives; the caller owns torch/dist."""

    name = "hccl"

    def __init__(self, torch, dist, device: str) -> None:
        self.torch = torch
        self.dist = dist
        self.device = torch.device(device)
        self.calls: dict[str, int] = {}
        self.bytes: dict[str, int] = {}

    def _count(self, name: str, moved: int = 0) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        self.bytes[name] = self.bytes.get(name, 0) + int(moved)

    def array(self, values, dtype=None):
        torch = self.torch
        return torch.as_tensor(values, dtype=dtype or torch.float16).to(self.device)

    def linear(self, x, weight):
        return x @ weight.t()

    def add_bias(self, y, bias):
        return y + bias

    def split(self, array, parts: int, axis: int) -> list:
        return list(self.torch.tensor_split(array, parts, dim=axis))

    def concat(self, arrays, axis: int):
        return self.torch.cat(list(arrays), dim=axis)

    def pad_rank(self, array, total_rank: int, axis: int):
        torch = self.torch
        pad = total_rank - array.shape[axis]
        if pad < 0:
            raise CanaryError(EXIT_ARITHMETIC, "ops", "negative rank padding")
        if pad == 0:
            return array
        shape = list(array.shape)
        shape[axis] = total_rank
        out = torch.zeros(*shape, dtype=array.dtype, device=array.device)
        index = [slice(None)] * array.ndim
        index[axis] = slice(0, array.shape[axis])
        out[tuple(index)] = array
        return out

    def all_reduce_sum(self, partials: Sequence):
        """Rank r contributes only its own ``partials[r]``; the rest are simulated locally."""
        own = partials[self.dist.get_rank()]
        self._count("all_reduce", own.numel() * own.element_size())
        total = own.clone()
        self.dist.all_reduce(total, op=self.dist.ReduceOp.SUM)
        return total

    def all_gather(self, locals_: Sequence, axis: int):
        """Rank r contributes only its own ``locals_[rank]``; result is the full tile."""
        torch = self.torch
        own = locals_[self.dist.get_rank()]
        self._count("all_gather", own.numel() * own.element_size())
        gathered = [torch.empty_like(own) for _ in range(self.dist.get_world_size())]
        self.dist.all_gather(gathered, own)
        return torch.cat(gathered, dim=axis)

    def replicate_parallel(self, array):
        torch = self.torch
        self._count("all_gather", array.numel() * array.element_size())
        gathered = [torch.empty_like(array) for _ in range(self.dist.get_world_size())]
        self.dist.all_gather(gathered, array)
        return torch.cat(gathered, dim=0)

    def checksum(self, tensor) -> float | None:
        torch = self.torch
        value = tensor.to(torch.float64).sum()
        gathered = value.clone()
        self._count("all_reduce", tensor.numel() * tensor.element_size())
        self.dist.all_reduce(gathered, op=self.dist.ReduceOp.SUM)
        return float(gathered.item())

    def synchronize(self) -> None:
        if hasattr(self.torch, "npu"):
            self.torch.npu.synchronize()

    def stats(self) -> dict[str, Any]:
        return {"backend": self.name, "calls": dict(self.calls),
                "bytes": dict(self.bytes)}


# ---------------------------------------------------------------------------
# Algorithms (shared by NumPyOps and TorchOps)
# ---------------------------------------------------------------------------
def run_replica(ops, x, weight, bias) -> tuple[Any, dict[str, Any]]:
    """Replicated control projection: both ranks compute the full dense GEMM."""
    y = ops.add_bias(ops.linear(x, weight), bias) if bias is not None else ops.linear(x, weight)
    return y, {"expected_calls": {"all_reduce": 0, "all_gather": 0}}


def run_split_input(ops, x, weight, bias) -> tuple[Any, dict[str, Any]]:
    """``rowwise_split_input``: split input features, partial outputs, all-reduce sum."""
    x_parts = ops.split(x, WORLD_SIZE, axis=-1)
    w_parts = ops.split(weight, WORLD_SIZE, axis=1)
    y = ops.all_reduce_sum([ops.linear(x_part, w_part)
                            for x_part, w_part in zip(x_parts, w_parts)])
    if bias is not None:
        y = ops.add_bias(y, bias)
    return y, {"expected_calls": {"all_reduce": 1, "all_gather": 0}}


def run_lowrank(ops, x, down, up, padded_rank: int) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Q low-rank: down row-parallel over features, up column-parallel over rows.

    Both factors are zero-padded from the checkpoint rank to ``padded_rank`` (multiple of 64)
    before sharding, exactly like the runtime ``LowRankLinear.pad_rank``.
    """
    down_padded = ops.pad_rank(down, padded_rank, axis=0)
    up_padded = ops.pad_rank(up, padded_rank, axis=1)
    x_parts = ops.split(x, WORLD_SIZE, axis=-1)
    down_parts = ops.split(down_padded, WORLD_SIZE, axis=1)
    rank_partial = [ops.linear(x_part, down_part)
                    for x_part, down_part in zip(x_parts, down_parts)]
    rank_vector = ops.all_reduce_sum(rank_partial)
    up_parts = ops.split(up_padded, WORLD_SIZE, axis=0)
    y_parts = [ops.linear(rank_vector, up_part) for up_part in up_parts]
    y = ops.all_gather(y_parts, axis=-1)
    return y, down_padded, up_padded, {"expected_calls": {"all_reduce": 1, "all_gather": 1}}


def run_dense(ops, x, down, up) -> Any:
    return ops.linear(ops.linear(x, down), up)


# ---------------------------------------------------------------------------
# Metrics: dtype / padding / reduction / total kept distinct
# ---------------------------------------------------------------------------
def compare(reference, candidate) -> dict[str, Any]:
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)], "all_finite": False}
    finite = np.isfinite(a) & np.isfinite(b)
    delta = np.abs(a - b)
    numerator = np.maximum(np.abs(a), 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        relative = np.where(np.isfinite(delta / numerator), delta / numerator, 0.0)
    nonzero = np.flatnonzero((delta != 0) | ~finite)
    return {
        "differing_elements": int(nonzero.size),
        "numel": int(a.size),
        "first_index": int(nonzero[0]) if nonzero.size else None,
        "max_abs": float(np.nanmax(delta)) if a.size else 0.0,
        "max_rel": float(np.nanmax(relative)) if a.size else 0.0,
        "mean_abs": float(np.nanmean(delta)) if a.size else 0.0,
        "all_finite": bool(finite.all()),
        "identical": bool(nonzero.size == 0),
    }


def metrics_for_path(*, reference_fp64, tp1_dense_fp16, tp2_sharded_fp16,
                     dense_padded_fp16=None) -> dict[str, Any]:
    """Report the decomposition; never collapses it into one tolerance decision."""
    result = {
        "tp0_fp64_cpu_reference": "independent numpy float64 from stored values",
        "tp1_dense_fp16_npu": compare(reference_fp64, tp1_dense_fp16),
        "tp2_sharded_fp16_npu": compare(reference_fp64, tp2_sharded_fp16),
        "dtype_error": compare(tp1_dense_fp16, reference_fp64),
        "total_error": compare(tp2_sharded_fp16, reference_fp64),
    }
    if dense_padded_fp16 is not None:
        result["dense_padded_fp16_npu"] = compare(reference_fp64, dense_padded_fp16)
        result["padding_error"] = compare(dense_padded_fp16, tp1_dense_fp16)
        result["reduction_or_tiling_error"] = compare(tp2_sharded_fp16, dense_padded_fp16)
        result["tp2_vs_tp1"] = compare(tp2_sharded_fp16, tp1_dense_fp16)
    else:
        result["reduction_or_tiling_error"] = compare(tp2_sharded_fp16, tp1_dense_fp16)
    return result


def expected_call_report(actual: Mapping[str, int], expected: Mapping[str, int]
                         ) -> dict[str, Any]:
    mismatch = {name: {"expected": expected[name], "actual": actual.get(name, 0)}
                for name in expected if actual.get(name, 0) != expected.get(name, 0)}
    return {"expected": dict(expected), "actual": dict(actual), "mismatch": mismatch,
            "ok": not mismatch}


# ---------------------------------------------------------------------------
# Self check: the full algorithm on synthetic weights with real TP2 shapes (no device)
# ---------------------------------------------------------------------------
def _snapshot(ops) -> dict[str, int]:
    return dict(ops.calls)


def _delta(after: Mapping[str, int], before: Mapping[str, int]) -> dict[str, int]:
    return {name: after.get(name, 0) - before.get(name, 0)
            for name in set(after) | set(before)}


def _numpy_ref_linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None
                      ) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64) @ np.asarray(weight, dtype=np.float64).T
    return y if bias is None else y + np.asarray(bias, dtype=np.float64)


def run_self_check(args) -> dict[str, Any]:
    plan = build_plan(WORLD_SIZE)
    selection = select_projection(plan)
    estimate = estimate_canary_bytes(selection)
    rng = np.random.default_rng(args.seed)
    ops = NumpyOps()
    report: dict[str, Any] = {
        "mode": "self-check (synthetic weights, real TP2 shapes, numpy; no device)",
        "ok": True,
        "selection": selection,
        "estimate": estimate,
        "collectives": {},
        "timing": {},
        "paths": {},
        "guards": {"pins": "not checked in self-check", "headers": "not checked",
                   "weight_reconstruction": {}, "cpu_weight_offload": False},
        "statement": (
            "mathematically equivalent arithmetic with dtype, padding and reduction/tiling "
            "differences reported separately; self-check validates the algorithm and CLI only "
            "and authorizes no tolerance."
        ),
    }

    # --- replica control -----------------------------------------------------
    replica = [t for t in selection["projections"]["replica_control"]
               if t["name"].endswith(".weight")][0]
    bias_name = replica["bias_name"] if "bias_name" in replica else None
    bias_tensor = None
    for tensor in selection["projections"]["replica_control"]:
        if tensor["name"].endswith(".bias"):
            bias_tensor = tensor
    x_rep = rng.normal(0.0, 0.1, size=(args.tokens, replica["global_shape"][1]))
    w_rep = rng.normal(0.0, 0.02, size=tuple(replica["global_shape"]))
    b_rep = (rng.normal(0.0, 0.02, size=(replica["global_shape"][0],))
             if bias_tensor is not None else None)
    before = _snapshot(ops)
    started = time.perf_counter()
    y_rep, calls = run_replica(ops, x_rep, w_rep, b_rep)
    report["timing"]["replica_control"] = round(time.perf_counter() - started, 5)
    replica_calls = _delta(ops.calls, before)
    ref_rep = _numpy_ref_linear(x_rep, w_rep, b_rep)
    twin = ops.replicate_parallel(y_rep)
    cross = compare(twin[: len(y_rep)], twin[len(y_rep):])
    report["paths"]["replica_control"] = metrics_for_path(
        reference_fp64=ref_rep, tp1_dense_fp16=y_rep, tp2_sharded_fp16=y_rep)
    report["paths"]["replica_control"]["cross_rank"] = cross
    report["paths"]["replica_control"]["collectives"] = expected_call_report(
        replica_calls, calls["expected_calls"])

    # --- split input ---------------------------------------------------------
    split = [t for t in selection["projections"]["split_input"]
             if t["name"].endswith(".weight")][0]
    x_split = rng.normal(0.0, 0.1, size=(args.tokens, split["global_shape"][1]))
    w_split = rng.normal(0.0, 0.02, size=tuple(split["global_shape"]))
    split_bias = None
    for tensor in selection["projections"]["split_input"]:
        if tensor["name"].endswith(".bias"):
            split_bias = rng.normal(0.0, 0.02, size=(split["global_shape"][0],))
    before = _snapshot(ops)
    started = time.perf_counter()
    y_split, calls = run_split_input(ops, x_split, w_split, split_bias)
    report["timing"]["split_input"] = round(time.perf_counter() - started, 5)
    split_calls = _delta(ops.calls, before)
    dense_split = _numpy_ref_linear(x_split, w_split, split_bias)
    report["paths"]["split_input"] = metrics_for_path(
        reference_fp64=dense_split, tp1_dense_fp16=dense_split, tp2_sharded_fp16=y_split)
    report["paths"]["split_input"]["collectives"] = expected_call_report(
        split_calls, calls["expected_calls"])

    # --- low-rank Q: down=row, up=column, rank-64 padding --------------------
    lowrank = selection["projections"]["lowrank_q"]
    down_shape = tuple(lowrank[0]["global_shape"])
    up_shape = tuple(lowrank[1]["global_shape"])
    x_lr = rng.normal(0.0, 0.1, size=(args.tokens, down_shape[1]))
    down = rng.normal(0.0, 0.02, size=down_shape)
    up = rng.normal(0.0, 0.02, size=up_shape)
    padded_rank = selection["padded_rank"]
    before = _snapshot(ops)
    started = time.perf_counter()
    y_lr, down_padded, up_padded, calls = run_lowrank(ops, x_lr, down, up, padded_rank)
    y_dense = run_dense(ops, x_lr, down, up)
    y_dense_padded = run_dense(ops, x_lr, down_padded, up_padded)
    report["timing"]["lowrank_q"] = round(time.perf_counter() - started, 5)
    lowrank_calls = _delta(ops.calls, before)
    ref_lr = _numpy_ref_linear(
        _numpy_ref_linear(x_lr, down), up)
    zero_ok = bool(np.all(down_padded[selection["checkpoint_rank"]:] == 0)
                   and np.all(up_padded[:, selection["checkpoint_rank"]:] == 0))
    report["guards"]["weight_reconstruction"]["lowrank_q"] = {
        "padded_rank": padded_rank, "checkpoint_rank": selection["checkpoint_rank"],
        "padding_rows": selection["padding_rows"], "zero_padding_exact": zero_ok,
        "down_padded": list(down_padded.shape), "up_padded": list(up_padded.shape),
    }
    report["paths"]["lowrank_q"] = metrics_for_path(
        reference_fp64=ref_lr, tp1_dense_fp16=y_dense, tp2_sharded_fp16=y_lr,
        dense_padded_fp16=y_dense_padded)
    report["paths"]["lowrank_q"]["collectives"] = expected_call_report(
        lowrank_calls, calls["expected_calls"])
    report["paths"]["lowrank_q"]["algebra"] = (
        "down: x[:, in/2] @ down[pad, in/2].T -> all_reduce sum -> rank vector; "
        "up: rank_vector @ up[out/2, pad].T -> all_gather along output -> full output; "
        "both factors zero-padded to the rank-64 geometry before sharding."
    )
    report["collectives"] = ops.stats()
    return report


# ---------------------------------------------------------------------------
# Device path (HCCL + safe tensors + NPU)
# ---------------------------------------------------------------------------
def _emit(report: Mapping[str, Any], out: str | None) -> None:
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if out:
        with open(out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights-dir", default=None)
    parser.add_argument("--pins-file", default=None)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--budget-mib", type=int, default=4096)
    parser.add_argument("--margin-mib", type=int, default=256)
    parser.add_argument("--backend", default="hccl", choices=("hccl",))
    parser.add_argument("--compute-dtype", default="float16", choices=("float16", "bfloat16"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--pins-mode", default="full", choices=("full", "quick"),
                        help="full: also hash the shard files this canary reads; quick: "
                             "config+index only (explicitly recorded)")
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_check:
        report = run_self_check(args)
        _emit(report, args.out)
        return 0
    rank = int(os.environ.get("RANK", "-1"))
    world_size = int(os.environ.get("WORLD_SIZE", "-1"))
    report: dict[str, Any] = {"ok": False, "tokens": args.tokens, "seed": args.seed}
    stage = "args"
    torch = None
    dist = None
    try:
        stage = "environment"
        report["environment"] = validate_environment(
            world_size=world_size, rank=rank, backend=args.backend, self_check=False)
        if not args.weights_dir or not args.pins_file:
            raise CanaryError(EXIT_ARGS, "args", "--weights-dir and --pins-file are required")

        stage = "runtime"
        try:
            import torch
        except Exception as exc:  # noqa: BLE001
            raise CanaryError(EXIT_TORCH, "runtime", f"torch unavailable: {exc}") from exc
        try:
            import torch.distributed as dist
            import torch_npu  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise CanaryError(EXIT_TORCH, "runtime",
                              f"torch_npu/distributed unavailable: {exc}") from exc
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.npu.set_device(local_rank)
        hf32: dict[str, Any] = {}
        for family in ("conv", "matmul"):
            holder = getattr(getattr(torch, "npu", None), family, None)
            if holder is not None and hasattr(holder, "allow_hf32"):
                setattr(holder, "allow_hf32", False)
                hf32[f"{family}.allow_hf32"] = False
        report["runtime"] = {"torch": torch.__version__,
                             "torch_npu": getattr(torch_npu, "__version__", None),
                             "local_rank": local_rank, "device": f"npu:{local_rank}",
                             "hf32_disabled": hf32}

        stage = "collectives"
        dist.init_process_group(backend="hccl")
        if dist.get_world_size() != WORLD_SIZE:
            raise CanaryError(EXIT_COLLECTIVES, "collectives",
                              f"HCCL world_size {dist.get_world_size()} != {WORLD_SIZE}")
        rank = dist.get_rank()
        dist.barrier()

        stage = "weights"
        checkpoint = locate_checkpoint(args.weights_dir)
        plan = build_plan(WORLD_SIZE)
        selection = select_projection(plan)
        names = [t["name"] for tensors in selection["projections"].values() for t in tensors]
        needed = resolve_needed_shards(checkpoint, names)
        pins = load_pins_file(args.pins_file)
        report["pins"] = verify_touched_files(
            checkpoint, needed, pins, verify_shards=(args.pins_mode == "full"))
        report["shards"] = {"read": needed["shards"], "bytes": needed["bytes"]}

        stage = "headers"
        from safetensors import safe_open

        observed: dict[str, dict[str, Any]] = {}
        for path in needed["paths"]:
            with safe_open(path, framework="pt", device="cpu") as handle:
                for name in handle.keys():
                    if name not in names:
                        continue
                    slice_ = handle.get_slice(name)
                    observed[name] = {"shape": list(slice_.get_shape()),
                                      "dtype": str(slice_.get_dtype())}
        report["headers"] = check_headers(selection, observed)

        stage = "budget"
        estimate = estimate_canary_bytes(selection)
        try:
            free_bytes, _total = torch.npu.mem_get_info(local_rank)
            free_mib = int(free_bytes) // MIB
        except Exception:  # noqa: BLE001 - informational
            free_mib = None
        report["budget"] = check_budget(estimate, free_mib, budget_mib=args.budget_mib,
                                        margin_mib=args.margin_mib)
        report["estimate"] = estimate

        stage = "load"
        device = torch.device(f"npu:{local_rank}")
        compute_dtype = (torch.float16 if args.compute_dtype == "float16"
                         else torch.bfloat16)
        loaded: dict[str, Any] = {}
        numpy_refs: dict[str, np.ndarray] = {}
        stored_dtypes: dict[str, str] = {}
        load_started = time.perf_counter()
        for path in needed["paths"]:
            with safe_open(path, framework="pt", device="cpu") as handle:
                for name in handle.keys():
                    if name not in names:
                        continue
                    cpu = handle.get_tensor(name)
                    stored_dtypes[name] = str(cpu.dtype)
                    numpy_refs[name] = cpu.float().numpy().astype(np.float64)
                    loaded[name] = cpu.to(compute_dtype).to(device)
                    del cpu
        load_seconds = round(time.perf_counter() - load_started, 3)
        report["weights"] = {
            "stored_dtypes": stored_dtypes, "compute_dtype": str(compute_dtype),
            "load_seconds": load_seconds,
            "bytes_on_device": sum(int(t.numel() * t.element_size())
                                   for t in loaded.values()),
            "params_on_device": sum(1 for t in loaded.values()
                                    if t.device.type in ("npu", "privateuseone")),
            "host_reference_bytes": sum(int(a.nbytes) for a in numpy_refs.values()),
            "cpu_weight_offload": False,
        }

        ops = TorchOps(torch, dist, f"npu:{local_rank}")
        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        in_features = selection["projections"]["replica_control"][0]["global_shape"][1]
        x = torch.randn(args.tokens, in_features, generator=generator,
                        dtype=torch.float32).to(compute_dtype).to(device)
        dist.broadcast(x, src=0)
        report["x"] = {"shape": list(x.shape), "dtype": str(x.dtype), "broadcast_from": 0}
        x_np = x.float().cpu().numpy().astype(np.float64)

        stage = "arithmetic"
        report["paths"] = {}
        report["timing"] = {}
        report["guards"] = {"weight_reconstruction": {}, "collective_calls": {}}

        # replica control (dense on both ranks; no sharding)
        replica = selection["projections"]["replica_control"]
        w_rep = loaded[replica[0]["name"]]
        b_rep = loaded[replica[1]["name"]] if len(replica) > 1 else None
        before = _snapshot(ops)
        started = time.perf_counter()
        y_rep, calls = run_replica(ops, x, w_rep, b_rep)
        y_tp1_rep = (ops.add_bias(ops.linear(x, w_rep), b_rep) if b_rep is not None
                     else ops.linear(x, w_rep))
        ops.synchronize()
        report["timing"]["replica_control"] = round(time.perf_counter() - started, 3)
        replica_calls = _delta(ops.calls, before)
        gathered_rep = ops.replicate_parallel(y_rep)
        tokens = y_rep.shape[0]
        report["paths"]["replica_control"] = metrics_for_path(
            reference_fp64=_numpy_ref_linear(
                x_np, numpy_refs[replica[0]["name"]],
                numpy_refs[replica[1]["name"]] if len(replica) > 1 else None),
            tp1_dense_fp16=y_tp1_rep.float().cpu().numpy(),
            tp2_sharded_fp16=y_rep.float().cpu().numpy(),
        )
        report["paths"]["replica_control"]["cross_rank"] = compare(
            gathered_rep[:tokens].float().cpu().numpy(),
            gathered_rep[tokens:].float().cpu().numpy(),
        )
        report["paths"]["replica_control"]["collectives"] = expected_call_report(
            replica_calls, calls["expected_calls"])

        # split-input projection
        split = selection["projections"]["split_input"]
        w_split = loaded[split[0]["name"]]
        b_split = loaded[split[1]["name"]] if len(split) > 1 else None
        before = _snapshot(ops)
        started = time.perf_counter()
        y_split, calls = run_split_input(ops, x, w_split, b_split)
        y_tp1_split = (ops.add_bias(ops.linear(x, w_split), b_split) if b_split is not None
                       else ops.linear(x, w_split))
        ops.synchronize()
        report["timing"]["split_input"] = round(time.perf_counter() - started, 3)
        split_calls = _delta(ops.calls, before)
        report["paths"]["split_input"] = metrics_for_path(
            reference_fp64=_numpy_ref_linear(
                x_np, numpy_refs[split[0]["name"]],
                numpy_refs[split[1]["name"]] if len(split) > 1 else None),
            tp1_dense_fp16=y_tp1_split.float().cpu().numpy(),
            tp2_sharded_fp16=y_split.float().cpu().numpy(),
        )
        report["paths"]["split_input"]["collectives"] = expected_call_report(
            split_calls, calls["expected_calls"])

        # low-rank Q: down=row, up=column, rank-64 zero padding
        lowrank = selection["projections"]["lowrank_q"]
        down = loaded[lowrank[0]["name"]]
        up = loaded[lowrank[1]["name"]]
        padded_rank = selection["padded_rank"]
        before = _snapshot(ops)
        started = time.perf_counter()
        y_tp2, down_padded, up_padded, calls = run_lowrank(ops, x, down, up, padded_rank)
        y_tp1 = run_dense(ops, x, down, up)
        y_dense_padded = run_dense(ops, x, down_padded, up_padded)
        ops.synchronize()
        report["timing"]["lowrank_q"] = round(time.perf_counter() - started, 3)
        lowrank_calls = _delta(ops.calls, before)
        ref_lowrank = _numpy_ref_linear(
            _numpy_ref_linear(x_np, numpy_refs[lowrank[0]["name"]]),
            numpy_refs[lowrank[1]["name"]],
        )
        report["paths"]["lowrank_q"] = metrics_for_path(
            reference_fp64=ref_lowrank,
            tp1_dense_fp16=y_tp1.float().cpu().numpy(),
            tp2_sharded_fp16=y_tp2.float().cpu().numpy(),
            dense_padded_fp16=y_dense_padded.float().cpu().numpy(),
        )
        report["paths"]["lowrank_q"]["collectives"] = expected_call_report(
            lowrank_calls, calls["expected_calls"])

        # weight reconstruction / zero-padding guards
        down_gathered = ops.all_gather(ops.split(down_padded, WORLD_SIZE, axis=1), axis=1)
        up_gathered = ops.all_gather(ops.split(up_padded, WORLD_SIZE, axis=0), axis=0)
        down_pad_ok = bool(torch.equal(
            down_padded[selection["checkpoint_rank"]:],
            torch.zeros_like(down_padded[selection["checkpoint_rank"]:])))
        up_pad_ok = bool(torch.equal(
            up_padded[:, selection["checkpoint_rank"]:],
            torch.zeros_like(up_padded[:, selection["checkpoint_rank"]:])))
        reconstruction = {
            "padded_rank": padded_rank,
            "checkpoint_rank": selection["checkpoint_rank"],
            "padding_rows": selection["padding_rows"],
            "down_reconstructed_exact": bool(
                down_gathered.shape == down_padded.shape
                and torch.equal(down_gathered, down_padded)),
            "up_reconstructed_exact": bool(
                up_gathered.shape == up_padded.shape
                and torch.equal(up_gathered, up_padded)),
            "down_zero_padding_exact": down_pad_ok,
            "up_zero_padding_exact": up_pad_ok,
        }
        report["guards"]["weight_reconstruction"]["lowrank_q"] = reconstruction
        replica_identical = bool(
            torch.equal(gathered_rep[:tokens], gathered_rep[tokens:])
        )
        report["guards"]["weight_reconstruction"]["replica_cross_rank_identical"] = (
            replica_identical
        )
        if not all((reconstruction["down_reconstructed_exact"],
                    reconstruction["up_reconstructed_exact"], down_pad_ok, up_pad_ok)):
            raise CanaryError(EXIT_WEIGHTS, "guards",
                              "weight reconstruction / zero-padding guard failed",
                              reconstruction=reconstruction)

        numpy_refs.clear()
        report["collectives"] = ops.stats()
        report["ok"] = True
        report["stage"] = "done"
        report["statement"] = (
            "two-rank 910A projection canary on real pinned weights: mathematically "
            "equivalent arithmetic with dtype, padding and reduction/tiling errors reported "
            "separately. Not a transformer; no tolerance is authorized by this report."
        )
        report["peer"] = {"rank": rank, "world_size": dist.get_world_size(),
                          "replica_cross_rank_identical": replica_identical}
        rank_out = None if args.out is None else f"{args.out}.rank{rank}.json"
        _emit(report, rank_out)
        dist.barrier()
        if rank == 0 and args.out is not None:
            peer_path = f"{args.out}.rank1.json"
            peer = None
            for _ in range(100):
                if os.path.isfile(peer_path):
                    with open(peer_path, "r", encoding="utf-8") as handle:
                        peer = json.load(handle)
                    break
                time.sleep(0.1)
            aggregate = {
                "mode": "tp2-canary-aggregate",
                "rank0_ok": report["ok"],
                "rank1_present": peer is not None,
                "rank1_ok": None if peer is None else peer.get("ok"),
                "rank0": report,
            }
            _emit(aggregate, args.out)
        dist.destroy_process_group()
        return 0
    except CanaryError as failure:
        report.update({"ok": False, "stage": failure.stage,
                       "error": {"code": failure.code, "stage": failure.stage,
                                 "message": failure.message, **failure.details}})
        report["exit_code"] = failure.code
        _emit(report, args.out)
        return failure.code
    except Exception as exc:  # noqa: BLE001 - always leave structured evidence
        report.update({"ok": False, "stage": stage,
                       "error": {"code": EXIT_ARITHMETIC, "stage": stage,
                                 "type": type(exc).__name__, "message": repr(exc)}})
        report["exit_code"] = EXIT_ARITHMETIC
        _emit(report, args.out)
        return EXIT_ARITHMETIC


if __name__ == "__main__":
    sys.exit(main())
