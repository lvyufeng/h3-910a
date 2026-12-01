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
6 weights/pins, 8 arithmetic, 9 deferred gating):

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

Arithmetic guards (replica cross-rank identity and shard reconstruction) **do not abort**: every
path runs to completion first, then ``gating`` reports any failure with its full evidence and the
process exits 9 with ``ok=false``. No tolerance is inferred from a mismatch.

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
EXIT_GATE = 9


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

    def to_numpy(self, array):
        return np.asarray(array, dtype=np.float64)

    def equal(self, left, right) -> bool:
        return bool(np.array_equal(left, right))

    def zeros_like(self, array):
        return np.zeros_like(array)

    def narrow(self, array, axis: int, start: int, end: int | None = None):
        if end is None:
            end = array.shape[axis]
        index = [slice(None)] * array.ndim
        index[axis] = slice(start, end)
        return array[tuple(index)]

    def broadcast(self, array, src: int = 0):
        self._count("broadcast", array.size * array.dtype.itemsize)
        return array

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
        total = own.contiguous().clone()
        self.dist.all_reduce(total, op=self.dist.ReduceOp.SUM)
        return total

    def all_gather(self, locals_: Sequence, axis: int):
        """Rank r contributes only its own ``locals_[rank]``; result is the full tile."""
        torch = self.torch
        own = locals_[self.dist.get_rank()].contiguous()
        self._count("all_gather", own.numel() * own.element_size())
        gathered = [torch.empty_like(own) for _ in range(self.dist.get_world_size())]
        self.dist.all_gather(gathered, own)
        return torch.cat(gathered, dim=axis)

    def replicate_parallel(self, array):
        torch = self.torch
        array = array.contiguous()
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

    def to_numpy(self, array):
        return array.float().cpu().numpy().astype(np.float64)

    def equal(self, left, right) -> bool:
        return bool(left.shape == right.shape and self.torch.equal(left, right))

    def zeros_like(self, array):
        return self.torch.zeros_like(array)

    def narrow(self, array, axis: int, start: int, end: int | None = None):
        index = [slice(None)] * array.ndim
        index[axis] = slice(start, end)
        return array[tuple(index)]

    def broadcast(self, array, src: int = 0):
        self._count("broadcast", array.numel() * array.element_size())
        self.dist.broadcast(array, src=src)
        return array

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
# Shared wiring: operands, references, path execution, guards, gating
# ---------------------------------------------------------------------------
def build_operands(selection: Mapping[str, Any], tokens: int, make) -> dict[str, Any]:
    """One input per projection, sized from *that projection's* weight in_features.

    This is the fix for the first device run: the replica input is (tokens, 5120), the AdaLN
    split-input is (tokens, 16) and the Q low-rank input is (tokens, 5376). Slicing one shared
    (tokens, 5120) tensor fed 2560 features into a weight expecting 8 and is exactly the CANN
    failure this builder prevents.
    """
    operands: dict[str, Any] = {}
    for key, tensors in selection["projections"].items():
        weight = next(tensor for tensor in tensors if not tensor["name"].endswith(".bias"))
        in_features = int(weight["global_shape"][1])
        operands[key] = make((int(tokens), in_features))
    return operands


def operand_shape_guard(selection: Mapping[str, Any], operands: Mapping[str, Any]
                        ) -> dict[str, Any]:
    """Each operand's last dimension must equal its projection's weight in_features."""
    guard: dict[str, Any] = {}
    for key, tensors in selection["projections"].items():
        weight = next(tensor for tensor in tensors
                      if not tensor["name"].endswith(".bias"))
        expected = int(weight["global_shape"][1])
        actual = int(operands[key].shape[-1])
        guard[key] = {"weight": weight["name"], "in_features": expected,
                      "operand_shape": list(operands[key].shape),
                      "ok": actual == expected}
    return guard


def reference_arrays(selection: Mapping[str, Any], stored: Mapping[str, np.ndarray],
                     operands: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Independent NumPy FP64 reference for every path, from stored values and *its own* input."""
    references: dict[str, np.ndarray] = {}
    replica = selection["projections"]["replica_control"]
    references["replica_control"] = _numpy_ref_linear(
        operands["replica_control"], stored[replica[0]["name"]],
        stored[replica[1]["name"]] if len(replica) > 1 else None,
    )
    split = selection["projections"]["split_input"]
    references["split_input"] = _numpy_ref_linear(
        operands["split_input"], stored[split[0]["name"]],
        stored[split[1]["name"]] if len(split) > 1 else None,
    )
    lowrank = selection["projections"]["lowrank_q"]
    references["lowrank_q"] = _numpy_ref_linear(
        _numpy_ref_linear(operands["lowrank_q"], stored[lowrank[0]["name"]]),
        stored[lowrank[1]["name"]],
    )
    return references


def _weights_by_name(selection: Mapping[str, Any], weights: Mapping[str, Any]) -> dict[str, Any]:
    found = {}
    for tensors in selection["projections"].values():
        for tensor in tensors:
            if tensor["name"] not in weights:
                raise CanaryError(EXIT_WEIGHTS, "execute",
                                  f"missing weight {tensor['name']} for execution")
            found[tensor["name"]] = weights[tensor["name"]]
    return found


def execute_paths(ops, selection: Mapping[str, Any], operands: Mapping[str, Any],
                  weights: Mapping[str, Any]) -> dict[str, Any]:
    """Run all three paths on any operand, sharing one implementation with the self-check."""
    resolved = _weights_by_name(selection, weights)
    outputs: dict[str, Any] = {}
    tp1: dict[str, Any] = {}
    collectives: dict[str, Any] = {}
    timings: dict[str, float] = {}

    # replica control: dense on both ranks, plus a gather for the cross-rank identity check
    replica = selection["projections"]["replica_control"]
    replica_bias = resolved[replica[1]["name"]] if len(replica) > 1 else None
    before = _snapshot(ops)
    started = time.perf_counter()
    y_rep, calls = run_replica(ops, operands["replica_control"],
                               resolved[replica[0]["name"]], replica_bias)
    y_tp1_rep = (ops.add_bias(ops.linear(operands["replica_control"],
                                         resolved[replica[0]["name"]]), replica_bias)
                 if replica_bias is not None
                 else ops.linear(operands["replica_control"], resolved[replica[0]["name"]]))
    replica_gathered = ops.replicate_parallel(y_rep)
    ops.synchronize()
    timings["replica_control"] = round(time.perf_counter() - started, 3)
    outputs["replica_control"] = y_rep
    tp1["replica_control"] = y_tp1_rep
    collectives["replica_control"] = expected_call_report(
        _delta(ops.calls, before), {"all_reduce": 0, "all_gather": 1})

    # explicit split-input projection (rowwise_split_input)
    split = selection["projections"]["split_input"]
    split_bias = resolved[split[1]["name"]] if len(split) > 1 else None
    before = _snapshot(ops)
    started = time.perf_counter()
    y_split, calls = run_split_input(ops, operands["split_input"],
                                     resolved[split[0]["name"]], split_bias)
    y_tp1_split = (ops.add_bias(ops.linear(operands["split_input"],
                                           resolved[split[0]["name"]]), split_bias)
                   if split_bias is not None
                   else ops.linear(operands["split_input"], resolved[split[0]["name"]]))
    ops.synchronize()
    timings["split_input"] = round(time.perf_counter() - started, 3)
    outputs["split_input"] = y_split
    tp1["split_input"] = y_tp1_split
    collectives["split_input"] = expected_call_report(
        _delta(ops.calls, before), calls["expected_calls"])

    # Q low-rank: down=row over features, up=column over rows, rank-64 zero padding
    lowrank = selection["projections"]["lowrank_q"]
    padded_rank = selection["padded_rank"]
    before = _snapshot(ops)
    started = time.perf_counter()
    y_lowrank, down_padded, up_padded, calls = run_lowrank(
        ops, operands["lowrank_q"], resolved[lowrank[0]["name"]],
        resolved[lowrank[1]["name"]], padded_rank)
    y_tp1_lowrank = run_dense(ops, operands["lowrank_q"],
                              resolved[lowrank[0]["name"]], resolved[lowrank[1]["name"]])
    y_dense_padded = run_dense(ops, operands["lowrank_q"], down_padded, up_padded)
    ops.synchronize()
    timings["lowrank_q"] = round(time.perf_counter() - started, 3)
    outputs["lowrank_q"] = y_lowrank
    tp1["lowrank_q"] = y_tp1_lowrank
    collectives["lowrank_q"] = expected_call_report(
        _delta(ops.calls, before), calls["expected_calls"])

    return {
        "outputs": outputs,
        "tp1": tp1,
        "dense_padded": y_dense_padded,
        "padded": {"down": down_padded, "up": up_padded},
        "replica_gathered": replica_gathered,
        "collectives": collectives,
        "timings": timings,
    }


def cross_rank_checks(ops, execution: Mapping[str, Any], tokens: int) -> dict[str, Any]:
    """Replica control must be identical on both ranks (reported, not tolerated)."""
    gathered = execution["replica_gathered"]
    left = ops.narrow(gathered, 0, 0, tokens)
    right = ops.narrow(gathered, 0, tokens, 2 * tokens)
    comparison = compare(ops.to_numpy(left), ops.to_numpy(right))
    return {"guard": "replica_cross_rank_identical", "identical": ops.equal(left, right),
            "comparison": comparison,
            "note": "a mismatch is reported as a guard failure after all arithmetic runs"}


def reconstruction_checks(ops, selection: Mapping[str, Any], execution: Mapping[str, Any]
                          ) -> dict[str, Any]:
    """Gather the two local shards and require bit-exact equality with the padded tensors."""
    padded = execution["padded"]
    checkpoint_rank = selection["checkpoint_rank"]
    down_gathered = ops.all_gather(ops.split(padded["down"], WORLD_SIZE, axis=1), axis=1)
    up_gathered = ops.all_gather(ops.split(padded["up"], WORLD_SIZE, axis=0), axis=0)
    down_pad = ops.narrow(padded["down"], 0, checkpoint_rank)
    up_pad = ops.narrow(padded["up"], 1, checkpoint_rank)
    checks = {
        "padded_rank": selection["padded_rank"],
        "checkpoint_rank": checkpoint_rank,
        "padding_rows": selection["padding_rows"],
        "down_reconstructed_exact": ops.equal(down_gathered, padded["down"]),
        "up_reconstructed_exact": ops.equal(up_gathered, padded["up"]),
        "down_zero_padding_exact": ops.equal(down_pad, ops.zeros_like(down_pad)),
        "up_zero_padding_exact": ops.equal(up_pad, ops.zeros_like(up_pad)),
    }
    return checks


def path_metrics(selection: Mapping[str, Any], execution: Mapping[str, Any],
                 references: Mapping[str, np.ndarray], ops) -> dict[str, Any]:
    """Compute the per-path metric decomposition from the shared execution output."""
    metrics: dict[str, Any] = {}
    for key in ("replica_control", "split_input", "lowrank_q"):
        metrics[key] = metrics_for_path(
            reference_fp64=references[key],
            tp1_dense_fp16=ops.to_numpy(execution["tp1"][key]),
            tp2_sharded_fp16=ops.to_numpy(execution["outputs"][key]),
            dense_padded_fp16=(ops.to_numpy(execution["dense_padded"])
                               if key == "lowrank_q" else None),
        )
        metrics[key]["collectives"] = execution["collectives"][key]
    metrics["lowrank_q"]["algebra"] = (
        "down: x[:, in/2] @ down[pad, in/2].T -> all_reduce sum -> rank vector; "
        "up: rank_vector @ up[out/2, pad].T -> all_gather along output -> full output; "
        "both factors zero-padded to the rank-64 geometry before sharding."
    )
    return metrics


def evaluate_gates(*, paths: Mapping[str, Any], cross_rank: Mapping[str, Any],
                   reconstruction: Mapping[str, Any],
                   extra_failures: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Gate only after every path has run; report failures, never apply a tolerance."""
    failures: list[dict[str, Any]] = [dict(item) for item in extra_failures]
    if not cross_rank.get("identical"):
        failures.append({"guard": cross_rank.get("guard", "replica_cross_rank_identical"),
                         "detail": cross_rank.get("comparison")})
    for name, value in reconstruction.items():
        if name.endswith("_exact") and value is not True:
            failures.append({"guard": f"reconstruction.{name}", "detail": value})
    return {
        "passed": not failures,
        "failures": failures,
        "paths_evaluated": sorted(paths),
        "note": "all arithmetic finished before gating; failures are reported, "
                "no tolerance is inferred from these numbers",
        "tolerance_authorized": False,
    }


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
    """Synthetic-weight run through the *same* operand builder, execution and gating code."""
    plan = build_plan(WORLD_SIZE)
    selection = select_projection(plan)
    estimate = estimate_canary_bytes(selection)
    rng = np.random.default_rng(args.seed)
    ops = NumpyOps()
    stored: dict[str, np.ndarray] = {}
    for tensors in selection["projections"].values():
        for tensor in tensors:
            shape = tuple(tensor["global_shape"])
            if tensor["name"].endswith(".bias"):
                stored[tensor["name"]] = rng.normal(0.0, 0.02, size=shape)
            else:
                stored[tensor["name"]] = rng.normal(0.0, 0.02, size=shape)
    operands = build_operands(selection, args.tokens,
                              lambda shape: rng.normal(0.0, 0.1, size=shape))
    execution = execute_paths(ops, selection, operands, stored)
    references = reference_arrays(
        selection, stored, {key: value for key, value in operands.items()})
    cross_rank = cross_rank_checks(ops, execution, args.tokens)
    reconstruction = reconstruction_checks(ops, selection, execution)
    metrics = path_metrics(selection, execution, references, ops)
    gates = evaluate_gates(paths=metrics, cross_rank=cross_rank,
                           reconstruction=reconstruction)
    report: dict[str, Any] = {
        "mode": "self-check (synthetic weights, real TP2 shapes, numpy; no device)",
        "ok": gates["passed"],
        "selection": selection,
        "estimate": estimate,
        "operands": {key: list(value.shape) for key, value in operands.items()},
        "paths": metrics,
        "collectives": ops.stats(),
        "timing": execution["timings"],
        "guards": {
            "pins": "not checked in self-check",
            "headers": "not checked",
            "replica_cross_rank": cross_rank,
            "weight_reconstruction": reconstruction,
            "cpu_weight_offload": False,
        },
        "gating": gates,
        "statement": (
            "mathematically equivalent arithmetic with dtype, padding and reduction/tiling "
            "differences reported separately; self-check validates the same operand/execution/"
            "gating wiring as the device path and authorizes no tolerance."
        ),
    }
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

        stage = "arithmetic"
        operands: dict[str, Any] = {}
        generator_base = args.seed
        for index, (key, _tensors) in enumerate(selection["projections"].items()):
            generator = torch.Generator(device="cpu").manual_seed(generator_base + index)
            weight = next(t for t in selection["projections"][key]
                          if not t["name"].endswith(".bias"))
            shape = (args.tokens, int(weight["global_shape"][1]))
            operand = torch.randn(*shape, generator=generator, dtype=torch.float32)
            operand = operand.to(compute_dtype).to(device)
            operands[key] = ops.broadcast(operand, src=0)
        report["operands"] = {key: {"shape": list(value.shape), "dtype": str(value.dtype),
                                    "broadcast_from": 0}
                              for key, value in operands.items()}
        report["operand_guard"] = operand_shape_guard(selection, operands)
        if not all(item["ok"] for item in report["operand_guard"].values()):
            raise CanaryError(EXIT_ARGS, "operands",
                              "operand in_features do not match their projection weights",
                              operand_guard=report["operand_guard"])

        execution = execute_paths(ops, selection, operands, loaded)
        references = reference_arrays(
            selection, numpy_refs,
            {key: ops.to_numpy(value) for key, value in operands.items()},
        )
        paths = path_metrics(selection, execution, references, ops)
        cross_rank = cross_rank_checks(ops, execution, args.tokens)
        reconstruction = reconstruction_checks(ops, selection, execution)
        gates = evaluate_gates(paths=paths, cross_rank=cross_rank,
                               reconstruction=reconstruction)
        report["paths"] = paths
        report["timing"] = execution["timings"]
        report["guards"] = {
            "operand_shapes": report["operand_guard"],
            "replica_cross_rank": cross_rank,
            "weight_reconstruction": reconstruction,
            "cpu_weight_offload": False,
        }
        report["gating"] = gates
        report["collectives"] = ops.stats()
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
        return 0 if gates["passed"] else EXIT_GATE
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
