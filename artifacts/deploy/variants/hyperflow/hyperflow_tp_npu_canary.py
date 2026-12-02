#!/usr/bin/env python3
"""Guarded two-rank 910A HyperFlow low-rank projection canary (real pinned weights, HCCL).

Purpose: prove the *partition algebra and the real device arithmetic* on two 910A cards with the
release checkpoint, for one low-rank module (Q down=row / up=column), one explicit
``rowwise_split_input`` projection, and one replicated control path. This is deliberately **not**
a transformer and it authorizes **no tolerance**: it reports, separately and explicitly:

* **TP0** -- an independent FP64 CPU reference computed from the stored checkpoint values;
* **TP1** -- two independent executions of the same dense NPU expression at the requested dtype;
* **TP2** -- the two-rank sharded evaluation at that dtype using real HCCL collectives;
* and, for the low-rank path, a **dense evaluation with the same rank-64 zero padding**.

The stored-value FP64 comparison includes effects of weight precision, arithmetic and kernels;
it is not a pure rounding model. Padding and split/reduction/tiling are measured against their
same-dtype dense controls (no attribution to HCCL alone).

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
  (host copies are diagnostic only; no projection uses offloaded weights);
* actual collective calls and payload bytes are recorded separately for the projection paths,
  shard checks and rank-exit census. Per-path wall times include dense controls and TP1 repeats.

The strict device gate requires finite, same-dtype raw-word identity (including signed zero)
for TP1 repeats, the replica pair, TP2 vs its dense comparison, and low-rank dense padding.
Comparison against stored-value FP64 is informational, not a device parity criterion. Deferred
failures retain all completed path evidence and both ranks exit 9. The NumPy self-check exercises
synthetic FP64 algebra/wiring, not device parity or HCCL, and authorizes no numerical tolerance.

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
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from hyperflow_tp import (
    COLWISE,
    REPLICATE,
    ROWWISE,
    ROWWISE_SPLIT_INPUT,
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
GROUP_TIMEOUT_SECONDS = 600
DEVICE_MODE = "hccl-tp2-projection-canary"
SELF_CHECK_MODE = "numpy-fp64-algebra-self-check"
TIMING_SCOPE = ("local diagnostic wall time with dense controls and TP1 repeats; "
                "excludes reconstruction, host audits and rank-exit census")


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

    def to_host(self, array):
        return np.asarray(array)

    def to_numpy(self, array):
        return np.asarray(array, dtype=np.float64)

    def raw_words(self, host):
        return np.ascontiguousarray(host).reshape(-1).view(np.uint8).reshape(-1, host.itemsize)

    def equal(self, left, right) -> bool:
        return bool(left.shape == right.shape and left.dtype == right.dtype
                    and np.array_equal(self.raw_words(left), self.raw_words(right)))

    def itemsize(self, array) -> int:
        return int(array.dtype.itemsize)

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

    def to_host(self, array):
        return array.detach().cpu()

    def to_numpy(self, array):
        # Widen diagnostics only after the original-dtype host copy. NumPy
        # cannot directly read a Torch BF16 tensor.
        return self.to_host(array).to(self.torch.float64).numpy()

    def raw_words(self, host):
        return host.contiguous().reshape(-1).view(self.torch.uint8).numpy().reshape(-1, host.element_size())

    def equal(self, left, right) -> bool:
        return bool(left.shape == right.shape and left.dtype == right.dtype and np.array_equal(
            self.raw_words(self.to_host(left)), self.raw_words(self.to_host(right))))

    def itemsize(self, array) -> int:
        return array.element_size()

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
    """Numeric diagnostics only; extrema describe the pairs that are both finite."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)], "all_finite": False,
                "identical": False}
    finite = np.isfinite(a) & np.isfinite(b)
    nonzero = np.flatnonzero((a != b) | ~finite)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        delta = np.abs(a[finite] - b[finite])
        relative = delta / np.maximum(np.abs(a[finite]), 1e-12)

        def json_float(value):
            return float(value) if np.isfinite(value) else None

        return {
            "differing_elements": int(nonzero.size),
            "numel": int(a.size),
            "first_index": int(nonzero[0]) if nonzero.size else None,
            "max_abs": json_float(delta.max()) if delta.size else None,
            "max_rel": json_float(relative.max()) if relative.size else None,
            "mean_abs": json_float(delta.mean()) if delta.size else None,
            "nonfinite_elements": int(finite.size - np.count_nonzero(finite)),
            "all_finite": bool(finite.all()),
            "identical": bool(nonzero.size == 0),
        }


def compare_words(ops, reference, candidate) -> dict[str, Any]:
    """Compare host snapshots without casting either side before the word check."""
    comparable = reference.shape == candidate.shape and reference.dtype == candidate.dtype
    indices = (np.flatnonzero(np.any(ops.raw_words(reference) != ops.raw_words(candidate), axis=1))
               if comparable else None)
    report = compare(ops.to_numpy(reference), ops.to_numpy(candidate))
    exact = indices is not None and not indices.size
    return {**report, "dtypes": [str(reference.dtype), str(candidate.dtype)],
            "word_comparable": comparable, "differing_words": int(indices.size) if comparable else None,
            "first_word_index": int(indices[0]) if comparable and indices.size else None,
            "words_identical": exact, "identical": exact and report["all_finite"]}


def metrics_for_path(*, ops, reference_fp64, tp1_dense, tp1_repeat, tp2_sharded,
                     dense_padded=None) -> dict[str, Any]:
    """Stored-value comparison is informational; same-dtype lanes use raw words."""
    tp1, repeat, tp2 = (ops.to_host(t) for t in (tp1_dense, tp1_repeat, tp2_sharded))
    result = {
        "tp0_fp64_cpu_reference": "informational; independent numpy float64 from stored values",
        "dtype_error": compare(ops.to_numpy(tp1), reference_fp64),
        "total_error": compare(ops.to_numpy(tp2), reference_fp64),
        "tp1_repeat": compare_words(ops, tp1, repeat),
        "tp2_vs_tp1": compare_words(ops, tp1, tp2),
    }
    if dense_padded is not None:
        padded = ops.to_host(dense_padded)
        result["dense_padded_vs_stored_fp64"] = compare(reference_fp64, ops.to_numpy(padded))
        result["padding_error"] = compare_words(ops, tp1, padded)
        result["reduction_or_tiling_error"] = compare_words(ops, padded, tp2)
    else:
        result["reduction_or_tiling_error"] = result["tp2_vs_tp1"]
    return result


def _counter_mismatches(actual: Mapping[str, int], expected: Mapping[str, int]) -> dict[str, Any]:
    return {name: {"expected": expected.get(name, 0), "actual": actual.get(name, 0)}
            for name in sorted(set(expected) | set(actual))
            if type(actual.get(name, 0)) is not int or actual.get(name, 0) != expected.get(name, 0)}


def expected_call_report(actual: Mapping[str, int], expected: Mapping[str, int], *,
                         actual_bytes: Mapping[str, int] | None = None,
                         expected_bytes: Mapping[str, int] | None = None) -> dict[str, Any]:
    mismatch = _counter_mismatches(actual, expected)
    result = {"expected": dict(expected), "actual": dict(actual), "mismatch": mismatch,
              "ok": not mismatch}
    if expected_bytes is not None:
        observed = {} if actual_bytes is None else actual_bytes
        bad_bytes = _counter_mismatches(observed, expected_bytes)
        result.update({"expected_bytes": dict(expected_bytes), "actual_bytes": dict(observed),
                       "byte_mismatch": bad_bytes, "ok": not (mismatch or bad_bytes)})
    return result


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
    """Run the same projection arithmetic and same-dtype dense controls on each backend."""
    resolved = _weights_by_name(selection, weights)
    outputs, tp1, repeats, collectives, timings = {}, {}, {}, {}, {}

    # CPU simulates both contributors; device counters record the local payload only.
    contributors = WORLD_SIZE if ops.name == "numpy" else 1

    def payload(key, output_width):
        x = operands[key]
        return x.shape[0] * output_width * ops.itemsize(x) * contributors

    def record(key, before, started, expected, expected_bytes, output, dense, repeat):
        ops.synchronize()
        timings[key] = round(time.perf_counter() - started, 3)
        outputs[key], tp1[key], repeats[key] = output, dense, repeat
        collectives[key] = _path_calls(ops, before, expected, expected_bytes)

    replica = selection["projections"]["replica_control"]
    replica_w = resolved[replica[0]["name"]]
    replica_bias = resolved[replica[1]["name"]] if len(replica) > 1 else None
    before, started = _snapshot(ops), time.perf_counter()
    y_rep, _ = run_replica(ops, operands["replica_control"], replica_w, replica_bias)
    y_tp1_rep, _ = run_replica(ops, operands["replica_control"], replica_w, replica_bias)
    replica_gathered = ops.replicate_parallel(y_rep)
    # The replicated output is itself an independent same-expression run.
    record("replica_control", before, started, {"all_reduce": 0, "all_gather": 1},
           {"all_gather": payload("replica_control", replica[0]["global_shape"][0])},
           y_rep, y_tp1_rep, y_rep)

    split = selection["projections"]["split_input"]
    split_w = resolved[split[0]["name"]]
    split_bias = resolved[split[1]["name"]] if len(split) > 1 else None
    before, started = _snapshot(ops), time.perf_counter()
    y_split, calls = run_split_input(ops, operands["split_input"], split_w, split_bias)
    y_tp1_split, _ = run_replica(ops, operands["split_input"], split_w, split_bias)
    y_repeat_split, _ = run_replica(ops, operands["split_input"], split_w, split_bias)
    record("split_input", before, started, calls["expected_calls"],
           {"all_reduce": payload("split_input", split[0]["global_shape"][0])},
           y_split, y_tp1_split, y_repeat_split)

    # Q low-rank: down=row over features, up=column over rows, rank-64 zero padding.
    lowrank = selection["projections"]["lowrank_q"]
    down, up = (resolved[t["name"]] for t in lowrank)
    padded_rank = selection["padded_rank"]
    x = operands["lowrank_q"]
    before, started = _snapshot(ops), time.perf_counter()
    y_lowrank, down_padded, up_padded, calls = run_lowrank(ops, x, down, up, padded_rank)
    y_tp1_lowrank = run_dense(ops, x, down, up)
    y_dense_padded = run_dense(ops, x, down_padded, up_padded)
    y_repeat_lowrank = run_dense(ops, x, down, up)
    record("lowrank_q", before, started, calls["expected_calls"],
           {"all_reduce": payload("lowrank_q", padded_rank),
            "all_gather": payload("lowrank_q", lowrank[1]["global_shape"][0] // WORLD_SIZE)},
           y_lowrank, y_tp1_lowrank, y_repeat_lowrank)

    return {
        "outputs": outputs,
        "tp1": tp1,
        "tp1_repeat": repeats,
        "dense_padded": y_dense_padded,
        "original": {"down": down, "up": up},
        "padded": {"down": down_padded, "up": up_padded},
        "replica_gathered": replica_gathered,
        "collectives": collectives,
        "timings": timings,
    }


def cross_rank_checks(ops, execution: Mapping[str, Any], tokens: int) -> dict[str, Any]:
    """Replica control must be finite, match the local output, and be exact on both ranks."""
    gathered = ops.to_host(execution["replica_gathered"])
    local = ops.to_host(execution["outputs"]["replica_control"])
    left = ops.narrow(gathered, 0, 0, tokens)
    right = ops.narrow(gathered, 0, tokens, 2 * tokens)
    comparison = compare_words(ops, left, right)
    expected = (2 * tokens, *local.shape[1:])
    local_slice = right if ops.name != "numpy" and ops.dist.get_rank() == 1 else left
    local_match = ops.equal(local, local_slice)
    return {"guard": "replica_cross_rank_identical",
            "identical": comparison["identical"] and gathered.shape == expected and local_match,
            "comparison": comparison, "gathered_shape": list(gathered.shape),
            "expected_shape": list(expected), "local_slice_exact": local_match}


def reconstruction_checks(ops, selection: Mapping[str, Any], execution: Mapping[str, Any]
                          ) -> dict[str, Any]:
    """Gather both Q shards; padding must preserve the source prefix and positive zero words."""
    padded, original = execution["padded"], execution["original"]
    checkpoint_rank = selection["checkpoint_rank"]
    before = _snapshot(ops)
    down_gathered = ops.all_gather(ops.split(padded["down"], WORLD_SIZE, axis=1), axis=1)
    up_gathered = ops.all_gather(ops.split(padded["up"], WORLD_SIZE, axis=0), axis=0)
    # Counts here are separate from projection collectives/timing. Round trips
    # record only local payload bytes on each NPU, both on the CPU simulator.
    factor = WORLD_SIZE if ops.name != "numpy" else 1
    bytes_ = sum(int(np.prod(t.shape)) * ops.itemsize(t) // factor for t in padded.values())
    collectives = _path_calls(ops, before, {"all_gather": 2}, {"all_gather": bytes_})
    down_pad = ops.narrow(padded["down"], 0, checkpoint_rank)
    up_pad = ops.narrow(padded["up"], 1, checkpoint_rank)
    return {
        "padded_rank": selection["padded_rank"],
        "checkpoint_rank": checkpoint_rank,
        "padding_rows": selection["padding_rows"],
        "down_reconstructed_exact": ops.equal(down_gathered, padded["down"]),
        "up_reconstructed_exact": ops.equal(up_gathered, padded["up"]),
        "down_original_prefix_exact": ops.equal(ops.narrow(padded["down"], 0, 0, checkpoint_rank), original["down"]),
        "up_original_prefix_exact": ops.equal(ops.narrow(padded["up"], 1, 0, checkpoint_rank), original["up"]),
        "down_zero_padding_exact": ops.equal(down_pad, ops.zeros_like(down_pad)),
        "up_zero_padding_exact": ops.equal(up_pad, ops.zeros_like(up_pad)),
        "collectives": collectives,
    }


def path_metrics(selection: Mapping[str, Any], execution: Mapping[str, Any],
                 references: Mapping[str, np.ndarray], ops, *, tokens: int,
                 compute_dtype: str) -> dict[str, Any]:
    """Report independent stored-FP64 and same-dtype controls separately."""
    metrics = {}
    for key, tensors in selection["projections"].items():
        relevant = {"tp1": execution["tp1"][key], "tp1_repeat": execution["tp1_repeat"][key],
                    "tp2": execution["outputs"][key]}
        if key == "lowrank_q":
            relevant["dense_padded"] = execution["dense_padded"]
        dense_weight = tensors[1] if key == "lowrank_q" else tensors[0]
        shape = [tokens, dense_weight["global_shape"][0]]
        metrics[key] = metrics_for_path(
            ops=ops, reference_fp64=references[key], tp1_dense=relevant["tp1"],
            tp1_repeat=relevant["tp1_repeat"], tp2_sharded=relevant["tp2"],
            dense_padded=relevant.get("dense_padded"),
        )
        metrics[key]["collectives"] = execution["collectives"][key]
        actual = {name: {"shape": list(t.shape), "dtype": str(t.dtype)} for name, t in relevant.items()}
        expected = {"shape": shape, "dtype": compute_dtype}
        metrics[key]["output_contract"] = {
            "expected": expected, "actual": actual, "ok": all(v == expected for v in actual.values()),
        }
    metrics["lowrank_q"]["algebra"] = (
        "down: x[:, in/2] @ down[pad, in/2].T -> all_reduce sum -> rank vector; "
        "up: rank_vector @ up[out/2, pad].T -> all_gather along output -> full output; "
        "both factors zero-padded to the rank-64 geometry before sharding."
    )
    return metrics


RECONSTRUCTION_EXACT = tuple(f"{factor}_{kind}_exact" for factor in ("down", "up")
                             for kind in ("reconstructed", "original_prefix", "zero_padding"))


def evaluate_gates(*, paths: Mapping[str, Any], cross_rank: Mapping[str, Any],
                   reconstruction: Mapping[str, Any], strict_device: bool,
                   extra_failures: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Gate completed evidence. Stored FP64 never licenses device arithmetic differences."""
    failures = [dict(item) for item in extra_failures]

    def require(guard, detail, field):
        if not isinstance(detail, Mapping) or detail.get(field) is not True:
            failures.append({"guard": guard, "detail": detail})

    if set(paths) != set(PROJECTION_POLICIES):
        failures.append({"guard": "path_census", "detail": sorted(paths)})
    require("replica_cross_rank_identical", cross_rank, "identical")
    for name in RECONSTRUCTION_EXACT:
        if reconstruction.get(name) is not True:
            failures.append({"guard": f"reconstruction.{name}", "detail": reconstruction.get(name)})
    require("reconstruction.collectives", reconstruction.get("collectives"), "ok")
    for key in PROJECTION_POLICIES:
        path = paths.get(key, {})
        for field in ("output_contract", "collectives"):
            require(f"{key}.{field}", path.get(field), "ok")
        controls = ["tp1_repeat"]
        if key != "replica_control":  # its TP2 output is the repeat, not a different projection
            controls.append("reduction_or_tiling_error")
        if key == "lowrank_q":
            controls.append("padding_error")
        for field in controls:
            report = path.get(field)
            require(f"{key}.{field}.finite", report, "all_finite")
            require(f"{key}.{field}.comparable", report, "word_comparable")
            # FP64 NumPy may change summation/tiling order when it splits or pads;
            # only require raw identity for same-expression/local-repeat there.
            if strict_device or field == "tp1_repeat":
                require(f"{key}.{field}.words", report, "words_identical")
    return {
        "passed": not failures,
        "failures": failures,
        "paths_evaluated": sorted(paths),
        "scope": "strict_same_dtype_device" if strict_device else "numpy_fp64_algebra_wiring_only",
        "note": "gates run after all arithmetic; stored FP64 reference differences are informational",
        "tolerance_authorized": False,
    }


# ---------------------------------------------------------------------------
# Self check: the full algorithm on synthetic weights with real TP2 shapes (no device)
# ---------------------------------------------------------------------------
def _snapshot(ops) -> tuple[dict[str, int], dict[str, int]]:
    return dict(ops.calls), dict(ops.bytes)


def _path_calls(ops, before, expected, expected_bytes) -> dict[str, Any]:
    return expected_call_report(_delta(ops.calls, before[0]), expected,
                                actual_bytes=_delta(ops.bytes, before[1]), expected_bytes=expected_bytes)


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
    metrics = path_metrics(selection, execution, references, ops, tokens=args.tokens,
                           compute_dtype="float64")
    gates = evaluate_gates(paths=metrics, cross_rank=cross_rank,
                           reconstruction=reconstruction, strict_device=False)
    report: dict[str, Any] = {
        "mode": SELF_CHECK_MODE,
        "ok": gates["passed"],
        "exit_code": 0 if gates["passed"] else EXIT_GATE,
        "device_parity": False,
        "selection": selection,
        "estimate": estimate,
        "operands": {key: list(value.shape) for key, value in operands.items()},
        "paths": metrics,
        "collectives": ops.stats(),
        "timing": execution["timings"],
        "timing_scope": TIMING_SCOPE,
        "guards": {
            "pins": "not checked in self-check",
            "headers": "not checked",
            "replica_cross_rank": cross_rank,
            "weight_reconstruction": reconstruction,
            "cpu_weight_offload": False,
        },
        "gating": gates,
        "statement": (
            "synthetic FP64 algebra/wiring, no NPU or real HCCL. Partition/padding FP64 word "
            "differences are diagnostic (summation order); no tolerance or device parity is authorized."
        ),
    }
    return report


# ---------------------------------------------------------------------------
# Device path (HCCL + safe tensors + NPU)
# ---------------------------------------------------------------------------
def _json_text(report: Mapping[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False)


def _write_receipt(report: Mapping[str, Any], out: str) -> None:
    text = _json_text(report)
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


def _rank_exit_census(torch, dist, device, *, rank: int, local_code: int) -> list[int]:
    """One separate HCCL status gather, never read stale peer receipt files."""
    own = torch.tensor([local_code], dtype=torch.int32, device=device)
    peers = [torch.full_like(own, -1) for _ in range(WORLD_SIZE)]
    dist.all_gather(peers, own)
    codes = [int(peer.item()) for peer in peers]
    if codes[rank] != local_code or any(code not in (0, EXIT_GATE) for code in codes):
        raise CanaryError(EXIT_COLLECTIVES, "rank_exit_census", "inconsistent rank status",
                          rank_exit_codes=codes)
    return codes


def _record_rank_verdict(report, torch, dist, device) -> int:
    local_ok = report["gating"]["passed"] is True
    local_code = 0 if local_ok else EXIT_GATE
    report.update({"local_ok": local_ok, "local_exit_code": local_code})
    codes = _rank_exit_census(torch, dist, device, rank=report["rank"], local_code=local_code)
    exit_code = EXIT_GATE if any(codes) else 0
    report["rank_exit_census"] = {"all_gather_calls": 1, "local_payload_bytes": 4,
                                  "local_gate_codes": codes, "dtype": "int32",
                                  "gate_exit_code": exit_code}
    return exit_code


def _emit_receipts(report: dict[str, Any], out: str | None) -> None:
    """Publish rank-local facts plus rank 0's live gate census, not a job verdict."""
    rank = report.get("rank")
    rank_out = f"{out}.rank{rank}.json" if out is not None and rank in (0, 1) else out
    wrote_local = False
    aggregate = None
    try:
        if rank_out is not None:
            _write_receipt(report, rank_out)
            wrote_local = True
        if rank == 0 and out is not None:
            census = report.get("rank_exit_census")
            codes = None if census is None else census["local_gate_codes"]
            aggregate = {
                "mode": "tp2-canary-aggregate", "ok": report["ok"], "exit_code": report["exit_code"],
                "scope": "both local numeric gates and rank 0 completion only",
                "rank0_gate_ok": report.get("local_ok"), "rank1_participated": codes is not None,
                "rank1_gate_ok": None if codes is None else codes[1] == 0,
                "peer_receipt_read": False, "peer_process_exit_verified": False,
                "rank_exit_census": census, "rank0": report,
            }
            _write_receipt(aggregate, out)
    except OSError as exc:
        _failure(report, CanaryError(EXIT_ARITHMETIC, "write_receipt", repr(exc)))
        aggregate = None
        if wrote_local:
            # Replace a confirmed rank-local write with the changed final status,
            # never retry the failed aggregate write or read an older peer file.
            try:
                _write_receipt(report, rank_out)
            except OSError as update_exc:
                report["local_receipt_update_error"] = repr(update_exc)
    print(_json_text(report))
    if aggregate is not None:
        print(_json_text(aggregate))


def _failure(report, failure: CanaryError) -> None:
    report.update({"ok": False, "exit_code": failure.code, "stage": failure.stage,
                   "error": {"code": failure.code, "stage": failure.stage,
                             "message": failure.message, **failure.details}})


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_check:
        report = {"mode": SELF_CHECK_MODE, "device_parity": False}
        try:
            if args.tokens < 1:
                raise CanaryError(EXIT_ARGS, "args", "tokens must be positive")
            report.update(run_self_check(args))
        except CanaryError as failure:
            _failure(report, failure)
        except Exception as exc:  # noqa: BLE001 - always leave structured evidence
            _failure(report, CanaryError(EXIT_ARITHMETIC, "self_check", repr(exc)))
        _emit_receipts(report, args.out)
        return report["exit_code"]

    report: dict[str, Any] = {"mode": DEVICE_MODE, "ok": False, "tokens": args.tokens,
                              "seed": args.seed, "rank": None, "rank_exit_census": None}
    stage = "environment"
    dist = None
    try:
        try:
            rank = int(os.environ.get("RANK", "-1"))
            report["rank"] = rank
            world_size = int(os.environ.get("WORLD_SIZE", "-1"))
            local_rank = int(os.environ.get("LOCAL_RANK", rank))
        except ValueError as exc:
            raise CanaryError(EXIT_ARGS, stage, "rank environment must be integer-valued") from exc
        report["environment"] = validate_environment(
            world_size=world_size, rank=rank, backend=args.backend, self_check=False)
        if not args.weights_dir or not args.pins_file:
            raise CanaryError(EXIT_ARGS, "args", "--weights-dir and --pins-file are required")
        if args.tokens < 1:
            raise CanaryError(EXIT_ARGS, "args", "tokens must be positive")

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
        report["environment"]["process_group_timeout_seconds"] = GROUP_TIMEOUT_SECONDS
        dist.init_process_group(backend="hccl", timeout=timedelta(seconds=GROUP_TIMEOUT_SECONDS))
        if dist.get_world_size() != WORLD_SIZE or dist.get_rank() != rank:
            raise CanaryError(EXIT_COLLECTIVES, stage, "HCCL world size/rank disagreement")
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
        before_operands = _snapshot(ops)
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

        operand_payload = sum(int(np.prod(t.shape)) * ops.itemsize(t) for t in operands.values())
        operand_collectives = _path_calls(ops, before_operands, {"broadcast": len(PROJECTIONS)},
                                          {"broadcast": operand_payload})
        execution = execute_paths(ops, selection, operands, loaded)
        references = reference_arrays(
            selection, numpy_refs,
            {key: ops.to_numpy(value) for key, value in operands.items()},
        )
        paths = path_metrics(selection, execution, references, ops, tokens=args.tokens,
                             compute_dtype=str(compute_dtype))
        report["paths"] = paths
        report["timing"] = execution["timings"]
        report["timing_scope"] = TIMING_SCOPE
        cross_rank = cross_rank_checks(ops, execution, args.tokens)
        reconstruction = reconstruction_checks(ops, selection, execution)
        extra_failures = (() if operand_collectives["ok"] else
                          ({"guard": "operand_broadcasts", "detail": operand_collectives},))
        gates = evaluate_gates(paths=paths, cross_rank=cross_rank, reconstruction=reconstruction,
                               strict_device=True, extra_failures=extra_failures)
        report["guards"] = {
            "operand_shapes": report["operand_guard"],
            "operand_broadcasts": operand_collectives,
            "replica_cross_rank": cross_rank,
            "weight_reconstruction": reconstruction,
            "cpu_weight_offload": False,
        }
        report["gating"] = gates
        report["collectives"] = ops.stats()
        stage = "rank_exit_census"
        exit_code = _record_rank_verdict(report, torch, dist, device)
        stage = "teardown"
        dist.destroy_process_group()
        dist = None
        report.update({"ok": exit_code == 0, "exit_code": exit_code, "stage": "complete"})
    except CanaryError as failure:
        _failure(report, failure)
    except Exception as exc:  # noqa: BLE001 - always leave structured evidence
        code = EXIT_COLLECTIVES if stage in ("collectives", "rank_exit_census", "teardown") else EXIT_ARITHMETIC
        _failure(report, CanaryError(code, stage, repr(exc)))
    finally:
        # A failed rendezvous/census has no trustworthy peer result, and must
        # not be retried under a different collective or by reading old files.
        if dist is not None and stage != "teardown":
            try:
                if dist.is_initialized():
                    dist.destroy_process_group()
            except Exception as exc:  # noqa: BLE001 - keep the original failure
                report["teardown_error"] = repr(exc)

    _emit_receipts(report, args.out)
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
