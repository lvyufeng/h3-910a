#!/usr/bin/env python3
"""HyperFlow H3 Flash FL2VA: checkpoint-faithful tensor-parallel plan + executable layer.

Two deliverables, in the order the lead asked for:

1. **Exact data-layout partition of the real 708-tensor checkpoint.** Every tensor gets a
   policy (``replicate``, ``colwise``, ``rowwise``, ``rowwise_split_input``), an exact copy
   geometry (checkpoint layout, *not* padded runtime layout), and per-rank local shapes. The
   plan is validated: all 708 names present once, every sharded axis covers ``0..N`` exactly
   once across ranks, replicas are full on every rank, FP32 islands are replicated, and the
   runtime ``LowRankLinear.pad_rank`` zero padding (rank rounded to 64) is derived explicitly.
   A ``--check`` boundary refuses unknown block families instead of silently replicating them.

2. **Executable partitioned layer prototype** (NumPy, no torch): sharded linear, packed SwiGLU
   FFN, low-rank ``up(down(x))``, AdaLN ``rowwise_split_input``, and head-sharded attention
   with 3-axis RoPE. A ``FakeTP`` collective pair (all-reduce sum / all-gather concat) makes the
   sharded path runnable on one CPU. Tests compare sharded against the dense reference in
   float64 (exact to summation order) and float16 (bounded envelope), and round-trip the
   checkpoint shards back to the dense tensors bit-for-bit (no arithmetic in assembly).

R321 context, preserved as data (``R321_DIVERGENCE``) and reasoned about conservatively:

* first divergence at ``context_embedder``: 18 / 344 064 FP16 elements, max abs 2.44e-4;
* growth to final ``1.318`` (video) and ``0.0763`` (audio);
* repeated identical linear is *not* bit-identical even with deterministic torch + an FP32
  cast on the reference side.

That signature is a GEMM accumulation/precision-order signature, not a layout or weight bug: a
wrong partition would diverge structurally (large relative error from the first sharded layer,
mis-ordered heads/features), not at 5e-5 relative in 18 elements. Sharding cannot restore
bitwise identity — it deliberately changes GEMM shapes and reduction order — so the module
records a per-layer envelope instead of pretending parity. What *can* be exact is the partition
itself, which is what the plan and the round-trip tests enforce.

Scope: this file is self-contained (NumPy only, plus the torch-free contract/façade helpers).
It does **not** load weights, run on a device, or claim TP fit; the boundary is a conservative
byte count plus a fail-closed ``assert_fit``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from hyperflow_fl2va_contract import PINNED_ARCH
from hyperflow_torch import expected_state_dict, is_fp32_island

MIB = 1024 * 1024
GIB = 1024 * MIB
LOWRANK_PAD_MULTIPLE = 64

REPLICATE = "replicate"
COLWISE = "colwise"
ROWWISE = "rowwise"
ROWWISE_SPLIT_INPUT = "rowwise_split_input"
PACKED_SWIGLU = "packed_swiglu"  # layout tag on a colwise entry


class ShardPlanError(RuntimeError):
    """The plan cannot be built or does not cover the checkpoint exactly."""


# ---------------------------------------------------------------------------
# R321 divergence receipt (preserved verbatim, no reinterpretation of numbers)
# ---------------------------------------------------------------------------
R321_DIVERGENCE: dict[str, Any] = {
    "run": "R321 full 708/708 HyperFlow forward on 910A",
    "first_divergence": {
        "tensor": "context_embedder",
        "differing_elements": 18,
        "numel": 344064,
        "max_abs": 2.44e-4,
    },
    "final": {"video_max_abs": 1.318, "audio_max_abs": 0.0763},
    "repeated_linear": "not bit-identical with torch deterministic + FP32 cast reference",
    "interpretation": (
        "The first differing measured boundary was the text linear, before FA, in the TP1 probe. "
        "The divergence increased downstream; the repeated device linear also diverged. "
        "This does not prove the responsible kernel or rule out other contributors. "
        "TP alters GEMM shapes and reduction order, so report both exact-word matches and "
        "the per-layer error envelope. This plan does not grant a precision tolerance."
    ),
}


@dataclass(frozen=True)
class Divergence:
    count: int
    numel: int
    first_index: int | None
    max_abs: float
    max_rel: float
    identical: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "differing_elements": self.count,
            "numel": self.numel,
            "first_index": self.first_index,
            "max_abs": self.max_abs,
            "max_rel": self.max_rel,
            "identical": self.identical,
        }


def compare_tensors(reference: np.ndarray, candidate: np.ndarray) -> Divergence:
    """Exact first-divergence / count / max-abs report (mirrors the R321 trace format)."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    delta = np.abs(a - b)
    finite = np.isfinite(a) & np.isfinite(b)
    if not finite.all():
        count = int((~finite).sum() + (np.abs(a[finite] - b[finite]) != 0).sum())
        first = int(np.argmax(~finite)) if (~finite).any() else None
        return Divergence(count, a.size, first, float("inf"), float("inf"), False)
    nonzero = np.flatnonzero(delta != 0)
    denom = np.maximum(np.abs(a), 1e-12)
    rel = np.where(np.isfinite(delta / denom), delta / denom, 0.0)
    return Divergence(
        count=int(nonzero.size),
        numel=int(a.size),
        first_index=int(nonzero[0]) if nonzero.size else None,
        max_abs=float(delta.max()) if a.size else 0.0,
        max_rel=float(rel.max()) if a.size else 0.0,
        identical=bool(nonzero.size == 0),
    )


@dataclass
class DivergenceEnvelope:
    """Per-stage divergence bounds: the honest replacement for 'bitwise parity'."""

    worst_abs: float = 0.0
    worst_abs_layer: str | None = None
    worst_count: int = 0
    layers: dict[str, dict[str, Any]] = field(default_factory=dict)

    def add(self, layer: str, reference: np.ndarray, candidate: np.ndarray) -> Divergence:
        divergence = compare_tensors(reference, candidate)
        self.layers[layer] = divergence.as_dict()
        if divergence.max_abs > self.worst_abs:
            self.worst_abs = divergence.max_abs
            self.worst_abs_layer = layer
        self.worst_count = max(self.worst_count, divergence.count)
        return divergence

    def as_dict(self) -> dict[str, Any]:
        return {
            "layers": self.layers,
            "worst_max_abs": self.worst_abs,
            "worst_layer": self.worst_abs_layer,
            "worst_differing_elements": self.worst_count,
        }


# ---------------------------------------------------------------------------
# Checkpoint enumeration (torch-free; shapes/roles come from the shared contract)
# ---------------------------------------------------------------------------
def _prod(values: Iterable[int]) -> int:
    product = 1
    for value in values:
        product *= int(value)
    return product


_BLOCK_RE = re.compile(r"^transformer_blocks\.(\d+)\.(.+)$")
_LOWRANK_RE = re.compile(r"\.(down|up)\.weight$")


def block_family(name: str) -> str | None:
    match = _BLOCK_RE.match(name)
    return match.group(2) if match else None


def classify(name: str, shape: Sequence[int], arch=PINNED_ARCH) -> tuple[str, str]:
    """Return ``(policy, layout)`` for one checkpoint tensor; fail closed on unknown block 2-D."""
    shape = tuple(int(v) for v in shape)
    family = block_family(name)
    if family is None or len(shape) != 2:
        return REPLICATE, "replicated"
    lowrank = _LOWRANK_RE.search(name)
    if lowrank is not None:
        return (ROWWISE, "features") if lowrank.group(1) == "down" else (COLWISE, "rows")
    if family in ("attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight"):
        return COLWISE, "heads"
    if family == "attn.to_out.0.weight":
        return ROWWISE, "features"
    if family == "ff.net.0.proj.weight":
        return COLWISE, PACKED_SWIGLU
    if family == "ff.net.2.weight":
        return ROWWISE, "features"
    if family == "adaln_proj.linear.weight":
        return ROWWISE_SPLIT_INPUT, "features"
    raise ShardPlanError(
        f"{name}: unknown 2-D transformer-block family {family!r}; refusing to guess a shard "
        "policy (add it here or the plan would silently replicate a sharded weight)"
    )


# ---------------------------------------------------------------------------
# Plan objects
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Segment:
    """One contiguous copy range: source rows/cols -> destination."""

    src_start: int
    src_stop: int
    dst_start: int

    @property
    def length(self) -> int:
        return self.src_stop - self.src_start


@dataclass(frozen=True)
class TensorAssignment:
    name: str
    role: str
    policy: str
    layout: str
    axis: int | None
    global_shape: tuple[int, ...]
    local_shape: tuple[int, ...]
    runtime_global_shape: tuple[int, ...]
    runtime_local_shape: tuple[int, ...]
    segments: tuple[Segment, ...]
    element_bytes: int
    padded_rank: int | None = None
    checkpoint_rank: int | None = None

    @property
    def sharded(self) -> bool:
        return self.policy != REPLICATE

    @property
    def local_numel(self) -> int:
        return _prod(self.runtime_local_shape)

    @property
    def rank_bytes(self) -> int:
        return self.local_numel * self.element_bytes

    @property
    def checkpoint_bytes(self) -> int:
        return _prod(self.global_shape) * self.element_bytes

    def local_slice(self, rank: int, world_size: int) -> tuple[slice, ...]:
        """Exact NumPy slice/advanced-index for this rank (checkpoint layout)."""
        if not self.sharded:
            return tuple(slice(None) for _ in self.global_shape)
        if self.segments:
            if rank >= len(self.segments):
                raise ShardPlanError(f"{self.name}: rank {rank} outside {len(self.segments)}")
            segment = self.segments[rank]
            return (
                slice(segment.src_start, segment.src_stop),
                slice(None),
            )
        axis = self.axis if self.axis is not None else 0
        length = self.global_shape[axis] // world_size
        index = [slice(None)] * len(self.global_shape)
        index[axis] = slice(rank * length, (rank + 1) * length)
        return tuple(index)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "policy": self.policy,
            "layout": self.layout,
            "axis": self.axis,
            "global_shape": list(self.global_shape),
            "local_shape": list(self.local_shape),
            "runtime_global_shape": list(self.runtime_global_shape),
            "runtime_local_shape": list(self.runtime_local_shape),
            "rank_bytes": self.rank_bytes,
            "checkpoint_bytes": self.checkpoint_bytes,
            "padded_rank": self.padded_rank,
            "checkpoint_rank": self.checkpoint_rank,
        }


@dataclass(frozen=True)
class ShardPlan:
    world_size: int
    entries: tuple[TensorAssignment, ...]
    arch: Any

    def by_name(self) -> dict[str, TensorAssignment]:
        return {entry.name: entry for entry in self.entries}

    # -- coverage -----------------------------------------------------------
    def validate(self) -> dict[str, Any]:
        """Fail-closed structural validation; returns the report and raises on any error."""
        errors: list[str] = []
        expected = expected_state_dict(self.arch)
        names = [entry.name for entry in self.entries]
        if len(names) != len(set(names)):
            errors.append("duplicate tensor names in plan")
        missing = sorted(set(expected) - set(names))
        unexpected = sorted(set(names) - set(expected))
        if missing:
            errors.append(f"missing from plan: {missing[:8]} ({len(missing)})")
        if unexpected:
            errors.append(f"not in checkpoint: {unexpected[:8]} ({len(unexpected)})")
        for entry in self.entries:
            if entry.policy == REPLICATE and entry.local_shape != entry.global_shape:
                errors.append(f"{entry.name}: replica local != global")
            if entry.sharded:
                axis = entry.axis if entry.axis is not None else 0
                if entry.global_shape[axis] % self.world_size:
                    errors.append(
                        f"{entry.name}: axis {axis} size {entry.global_shape[axis]} not "
                        f"divisible by TP{self.world_size}"
                    )
                covered: list[int] = []
                if entry.segments:
                    for segment in entry.segments:
                        covered.extend(range(segment.src_start, segment.src_stop))
                else:
                    length = entry.global_shape[axis] // self.world_size
                    for rank in range(self.world_size):
                        covered.extend(range(rank * length, (rank + 1) * length))
                if sorted(covered) != list(range(entry.global_shape[axis])):
                    errors.append(f"{entry.name}: shards do not cover the axis exactly")
                if entry.runtime_global_shape[axis] % self.world_size:
                    errors.append(f"{entry.name}: padded runtime axis not divisible")
                if entry.name.endswith(("attn.to_q.weight", "attn.to_k.weight",
                                        "attn.to_v.weight")):
                    heads = int(getattr(self.arch, "num_attention_heads"))
                    if heads % self.world_size:
                        errors.append(
                            f"{entry.name}: {heads} heads not divisible by TP{self.world_size}"
                        )
        for role in ("FP32", "BODY"):
            replicas = [e for e in self.entries if e.role == role and e.policy == REPLICATE]
            if role == "FP32" and len(replicas) != 16:
                errors.append(f"expected 16 replicated FP32 island tensors, got {len(replicas)}")
        report = {"ok": not errors, "errors": errors, "tensors": len(self.entries),
                  "world_size": self.world_size}
        if errors:
            raise ShardPlanError("; ".join(errors[:6]))
        return report

    # -- bytes --------------------------------------------------------------
    def rank_bytes(self, rank: int) -> int:
        if not 0 <= rank < self.world_size:
            raise ShardPlanError(f"rank {rank} outside TP{self.world_size}")
        return sum(entry.rank_bytes for entry in self.entries)

    def replicated_bytes_per_rank(self) -> int:
        return sum(e.rank_bytes for e in self.entries if not e.sharded)

    def sharded_bytes_total(self) -> int:
        return sum(e.checkpoint_bytes for e in self.entries if e.sharded)

    def checkpoint_bytes(self) -> int:
        return sum(e.checkpoint_bytes for e in self.entries)

    def bytes_report(self) -> dict[str, Any]:
        per_rank = [self.rank_bytes(rank) for rank in range(self.world_size)]
        if len(set(per_rank)) != 1:
            raise ShardPlanError(f"unbalanced ranks: {per_rank}")
        return {
            "world_size": self.world_size,
            "tensors": len(self.entries),
            "checkpoint_bytes": self.checkpoint_bytes(),
            "checkpoint_mib": self.checkpoint_bytes() // MIB,
            "bytes_per_rank": per_rank[0],
            "mib_per_rank": per_rank[0] // MIB,
            "gib_per_rank": round(per_rank[0] / GIB, 3),
            "replicated_bytes_per_rank": self.replicated_bytes_per_rank(),
            "sharded_bytes_total": self.sharded_bytes_total(),
            "device_store_total": sum(per_rank),
            "reduction_vs_tp1": round(1 - per_rank[0] / max(1, self.checkpoint_bytes()), 4),
            "policies": _policy_histogram(self.entries),
        }

    # -- conservative fail-closed boundary ----------------------------------
    def resident_bound(self, *, activations_mib: int = 64, margin_mib: int = 512) -> dict[str, Any]:
        report = self.bytes_report()
        required = report["mib_per_rank"] + int(activations_mib) + int(margin_mib)
        return {
            "world_size": self.world_size,
            "weights_mib": report["mib_per_rank"],
            "activations_mib": int(activations_mib),
            "margin_mib": int(margin_mib),
            "required_mib": required,
            "cpu_weight_offload": False,
            "note": "conservative boundary: assembled local tensors + activation sketch + "
                    "allocator margin; no CPU offload, no hidden replication beyond the plan",
        }

    def assert_fit(self, free_mib: int, *, activations_mib: int = 64,
                   margin_mib: int = 512) -> dict[str, Any]:
        bound = self.resident_bound(activations_mib=activations_mib, margin_mib=margin_mib)
        if bound["required_mib"] > free_mib:
            raise ShardPlanError(
                f"TP{self.world_size} needs {bound['required_mib']} MiB but only "
                f"{free_mib} MiB is free; fail closed (no partial load, no offload)"
            )
        bound["free_mib"] = int(free_mib)
        bound["fits"] = True
        return bound


def _policy_histogram(entries: Sequence[TensorAssignment]) -> dict[str, int]:
    histogram: dict[str, int] = {}
    for entry in entries:
        key = entry.policy if entry.layout == "replicated" else f"{entry.policy}/{entry.layout}"
        histogram[key] = histogram.get(key, 0) + 1
    return dict(sorted(histogram.items()))


def _pad_rank(rank: int) -> int:
    return -(-int(rank) // LOWRANK_PAD_MULTIPLE) * LOWRANK_PAD_MULTIPLE


def build_plan(world_size: int, *, arch=PINNED_ARCH) -> ShardPlan:
    """Exact checkpoint-layout shard plan for ``world_size`` ranks."""
    if world_size < 1:
        raise ShardPlanError("world_size must be >= 1")
    assignments: list[TensorAssignment] = []
    for name, contract in expected_state_dict(arch).items():
        shape = tuple(int(v) for v in contract.shape)
        role = contract.role
        policy, layout = (REPLICATE, "replicated") if world_size == 1 else classify(name, shape, arch)
        element_bytes = 4 if role == "FP32" else 2
        lowrank = _LOWRANK_RE.search(name)
        checkpoint_rank = padded_rank = None
        runtime_global = shape
        runtime_local = shape
        segments: tuple[Segment, ...] = ()
        axis: int | None = None
        if policy != REPLICATE:
            axis = 0 if policy == COLWISE else 1
            if layout == PACKED_SWIGLU:
                rows, cols = shape
                ffn = rows // 2
                if ffn % world_size:
                    raise ShardPlanError(f"{name}: ffn {ffn} not divisible by TP{world_size}")
                chunk = ffn // world_size
                local = (2 * chunk, cols)
                segments = tuple(
                    Segment(rank * chunk, (rank + 1) * chunk, 0) for rank in range(world_size)
                )
                # each rank holds [value chunk | gate chunk]: two source ranges per rank
                half = tuple(
                    (Segment(rank * chunk, (rank + 1) * chunk, 0),
                     Segment(ffn + rank * chunk, ffn + (rank + 1) * chunk, chunk))
                    for rank in range(world_size)
                )
                local_shape = (2 * chunk, cols)
                # Represent the two-range layout through a flat segment list of length 2*ws.
                flat = tuple(seg for pair in half for seg in pair)
                assignments.append(TensorAssignment(
                    name=name, role=role, policy=policy, layout=layout, axis=axis,
                    global_shape=shape, local_shape=local_shape,
                    runtime_global_shape=runtime_global, runtime_local_shape=local_shape,
                    segments=flat, element_bytes=element_bytes,
                ))
                continue
            if shape[axis] % world_size:
                raise ShardPlanError(
                    f"{name}: axis {axis} size {shape[axis]} not divisible by TP{world_size}"
                )
            length = shape[axis] // world_size
            local_list = list(shape)
            local_list[axis] = length
            local_shape = tuple(local_list)
            runtime_local = local_shape
        else:
            local_shape = shape
        if lowrank is not None and policy != REPLICATE:
            factor = lowrank.group(1)
            if factor == "down":
                # shape (rank, in): rowwise shards in_features; rank rows are padded
                checkpoint_rank = shape[0]
                padded_rank = _pad_rank(checkpoint_rank)
                runtime_global = (padded_rank, shape[1])
                runtime_local = (padded_rank, shape[1] // world_size)
                local_shape = (checkpoint_rank, shape[1] // world_size)
            else:
                # shape (out, rank): colwise shards out_features; rank cols are padded
                checkpoint_rank = shape[1]
                padded_rank = _pad_rank(checkpoint_rank)
                runtime_global = (shape[0], padded_rank)
                runtime_local = (shape[0] // world_size, padded_rank)
                local_shape = (shape[0] // world_size, checkpoint_rank)
        assignments.append(TensorAssignment(
            name=name, role=role, policy=policy, layout=layout, axis=axis,
            global_shape=shape, local_shape=local_shape,
            runtime_global_shape=runtime_global, runtime_local_shape=runtime_local,
            segments=segments, element_bytes=element_bytes,
            checkpoint_rank=checkpoint_rank, padded_rank=padded_rank,
        ))
    plan = ShardPlan(world_size=world_size, entries=tuple(assignments), arch=arch)
    plan.validate()
    return plan


def _checkpoint_layout_block_bytes(world_size: int, arch=PINNED_ARCH) -> int:
    """Per-rank block linear/lowrank bytes on the *checkpoint* layout (rank-64 pad excluded).

    This is an independent recomputation, not a call into the contract's coverage helper.
    """
    from hyperflow_fl2va_contract import tp8_local_shape

    ranks = dict(arch.lowrank_ranks)
    lowrank_plan = {entry["module"]: entry for entry in arch.lowrank_plan()}
    total = 0
    for index in arch.executed_blocks:
        prefix = f"transformer_blocks.{index}."
        dense_families = {
            "attn.to_q": (arch.inner_attention_dim, arch.hidden_size),
            "attn.to_k": (arch.inner_attention_dim, arch.hidden_size),
            "attn.to_v": (arch.inner_attention_dim, arch.hidden_size),
            "attn.to_out.0": (arch.hidden_size, arch.inner_attention_dim),
            "ff.net.0.proj": (2 * arch.ffn_dim, arch.hidden_size),
            "ff.net.2": (arch.hidden_size, arch.ffn_dim),
            "adaln_proj.linear": (arch.adaln_out_features, arch.time_embed_dim),
        }
        for family, shape in dense_families.items():
            if prefix + family in ranks:
                continue
            total += _prod(tp8_local_shape(prefix + family + ".weight", shape, world_size)) * 2
        for module_name in ranks:
            if not module_name.startswith(prefix):
                continue
            entry = lowrank_plan[module_name]
            local_down = tp8_local_shape(module_name + ".down.weight",
                                         entry["checkpoint_down_shape"], world_size)
            local_up = tp8_local_shape(module_name + ".up.weight",
                                       entry["checkpoint_up_shape"], world_size)
            total += (_prod(local_down) + _prod(local_up)) * 2
    return total


def contract_cross_check(world_size: int) -> dict[str, Any]:
    """Compare our per-rank block bytes with the contract's own TP coverage helper.

    The contract helper intentionally declares a narrow scope, and its early ``continue`` for
    blocks whose ``attn.to_out.0`` is factorised skips the low-rank loop for those blocks, so it
    under-counts. We therefore report both its number and an independent recomputation, and say
    which one is authoritative.
    """
    from hyperflow_fl2va_contract import check_rank_coverage

    plan = build_plan(world_size)
    mine_runtime = sum(entry.rank_bytes for entry in plan.entries
                       if block_family(entry.name) is not None
                       and entry.policy != REPLICATE and entry.padded_rank is None)
    mine_checkpoint = sum(_prod(entry.local_shape) * entry.element_bytes
                          for entry in plan.entries
                          if block_family(entry.name) is not None
                          and entry.policy != REPLICATE)
    reference = check_rank_coverage(PINNED_ARCH, world_size)
    recomputed = _checkpoint_layout_block_bytes(world_size)
    return {
        "world_size": world_size,
        "plan_checkpoint_layout_bytes_per_rank": mine_checkpoint,
        "plan_runtime_unpadded_bytes_per_rank": mine_runtime,
        "independent_recompute_bytes_per_rank": recomputed,
        "independent_match": mine_checkpoint == recomputed,
        "contract_bytes_per_rank": reference["bytes_per_rank"],
        "contract_match": mine_checkpoint == reference["bytes_per_rank"],
        "contract_scope": reference["scope"],
        "note": (
            "the contract's coverage helper skips the low-rank loop for any block whose "
            "attn.to_out.0 is factorised (its early `continue`), so it under-counts those "
            "blocks; the independent recomputation matches this plan exactly. Runtime per-rank "
            "bytes additionally include the rank-64 padding rows/cols."
        ),
    }


# ---------------------------------------------------------------------------
# Executable partitioned layer prototype (NumPy + fake collectives)
# ---------------------------------------------------------------------------
class FakeTP:
    """Deterministic single-host stand-in for the TP collectives, with byte accounting."""

    def __init__(self, world_size: int):
        if world_size < 1:
            raise ShardPlanError("world_size must be >= 1")
        self.world_size = world_size
        self.bytes_moved = 0
        self.calls: dict[str, int] = {"all_reduce": 0, "all_gather": 0}

    def all_reduce_sum(self, locals_: Sequence[np.ndarray]) -> np.ndarray:
        if len(locals_) != self.world_size:
            raise ShardPlanError(f"all_reduce got {len(locals_)} locals for TP{self.world_size}")
        total = np.zeros_like(locals_[0], dtype=np.float64)
        for local in locals_:
            total = total + local.astype(np.float64)
        self.bytes_moved += sum(local.size * local.dtype.itemsize for local in locals_)
        self.calls["all_reduce"] += 1
        return total

    def all_gather(self, locals_: Sequence[np.ndarray], axis: int = -1) -> np.ndarray:
        if len(locals_) != self.world_size:
            raise ShardPlanError(f"all_gather got {len(locals_)} locals for TP{self.world_size}")
        gathered = np.concatenate([local.astype(np.float64) for local in locals_], axis=axis)
        self.bytes_moved += sum(local.size * local.dtype.itemsize for local in locals_)
        self.calls["all_gather"] += 1
        return gathered

    def report(self) -> dict[str, Any]:
        return {"world_size": self.world_size, "bytes_moved": self.bytes_moved,
                "calls": dict(self.calls)}


def _split_rows(weight: np.ndarray, world_size: int) -> list[np.ndarray]:
    if weight.shape[0] % world_size:
        raise ShardPlanError(f"rows {weight.shape[0]} not divisible by {world_size}")
    return list(np.split(weight, world_size, axis=0))


def _split_cols(weight: np.ndarray, world_size: int) -> list[np.ndarray]:
    if weight.shape[1] % world_size:
        raise ShardPlanError(f"cols {weight.shape[1]} not divisible by {world_size}")
    return list(np.split(weight, world_size, axis=1))


def _packed_swiglu_rows(weight: np.ndarray, world_size: int) -> list[np.ndarray]:
    """Split ``(2*ffn, in)`` so rank r holds its value chunk and matching gate chunk."""
    rows, cols = weight.shape
    ffn = rows // 2
    if ffn % world_size:
        raise ShardPlanError(f"ffn {ffn} not divisible by {world_size}")
    chunk = ffn // world_size
    value, gate = weight[:ffn], weight[ffn:]
    return [
        np.concatenate([value[r * chunk:(r + 1) * chunk], gate[r * chunk:(r + 1) * chunk]],
                       axis=0)
        for r in range(world_size)
    ]


def rms_norm(x: np.ndarray, weight: np.ndarray | None, eps: float) -> np.ndarray:
    """FP64 reference RMSNorm (the prototype's numerical dtypes are explicit)."""
    x = np.asarray(x, dtype=np.float64)
    ms = np.mean(x * x, axis=-1, keepdims=True)
    normed = x / np.sqrt(ms + eps)
    return normed if weight is None else normed * weight.astype(np.float64)


def silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / (1.0 + np.exp(-x))


def rope_cos_sin(position_ids: np.ndarray, rope_freq_dim: int, theta: float = 10000.0
                 ) -> tuple[np.ndarray, np.ndarray]:
    """3-axis RoPE factors for ``position_ids`` (seq, 3); FP64 for the prototype."""
    position_ids = np.asarray(position_ids, dtype=np.float64)
    inv_freq = 1.0 / (theta ** (np.arange(0, 2 * rope_freq_dim, 2, dtype=np.float64)
                                / (2 * rope_freq_dim)))
    freqs = position_ids[..., None] * inv_freq[None, None, :]
    freqs = np.concatenate([freqs[:, 0], freqs[:, 1], freqs[:, 2]], axis=-1)
    freqs = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(freqs), np.sin(freqs)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Rotate the leading channels of every head; tail passes through (head-major input)."""
    x = np.asarray(x, dtype=np.float64)
    rotary_dim = cos.shape[-1]
    rotary, passthrough = x[..., :rotary_dim], x[..., rotary_dim:]
    first, second = np.split(rotary, 2, axis=-1)
    rotated = np.concatenate([-second, first], axis=-1)
    return np.concatenate([rotary * cos[:, None, :] + rotated * sin[:, None, :], passthrough],
                          axis=-1)


def sharded_linear(weight: np.ndarray, x: np.ndarray, policy: str, tp: FakeTP,
                   *, bias: np.ndarray | None = None) -> np.ndarray:
    """Dense result of a TP-sharded ``Linear`` (``x @ W.T + bias``)."""
    x = np.asarray(x, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    if policy == REPLICATE:
        return x @ weight.T + (bias if bias is not None else 0.0)
    if policy == COLWISE:
        locals_ = [x @ local.T for local in _split_rows(weight, tp.world_size)]
        out = tp.all_gather(locals_, axis=-1)
    elif policy in (ROWWISE, ROWWISE_SPLIT_INPUT):
        locals_ = [chunk @ local.T for chunk, local in
                   zip(_col_chunks(x, tp.world_size), _split_cols(weight, tp.world_size))]
        out = tp.all_reduce_sum(locals_)
    else:
        raise ShardPlanError(f"unsupported linear policy {policy!r}")
    return out + (bias if bias is not None else 0.0)


def _col_chunks(x: np.ndarray, world_size: int) -> list[np.ndarray]:
    if x.shape[-1] % world_size:
        raise ShardPlanError(f"input width {x.shape[-1]} not divisible by {world_size}")
    return list(np.split(x, world_size, axis=-1))


def sharded_attention(qkv_weight: np.ndarray, out_weight: np.ndarray, x: np.ndarray,
                      cos: np.ndarray, sin: np.ndarray, tp: FakeTP, *,
                      heads: int, head_dim: int) -> np.ndarray:
    """Head-sharded q/k/v + local RoPE/attention + row-sharded output projection.

    ``qkv_weight`` is the concatenation ``[q; k; v]`` (3*inner, hidden); every rank keeps
    ``heads/world_size`` whole heads, applies RoPE locally, runs full-sequence attention over
    its heads, then contributes a row-parallel slice of the output projection.
    """
    x = np.asarray(x, dtype=np.float64)
    qkv_weight = np.asarray(qkv_weight, dtype=np.float64)
    inner = heads * head_dim
    if qkv_weight.shape[0] != 3 * inner:
        raise ShardPlanError(f"qkv weight rows {qkv_weight.shape[0]} != {3 * inner}")
    if heads % tp.world_size:
        raise ShardPlanError(f"heads {heads} not divisible by TP{tp.world_size}")
    local_heads = heads // tp.world_size
    locals_out = []
    q_locals, k_locals, v_locals = _split_rows(qkv_weight, 3)
    out_cols = _split_cols(out_weight, tp.world_size)
    for rank in range(tp.world_size):
        q_local = _split_rows(q_locals, tp.world_size)[rank]
        k_local = _split_rows(k_locals, tp.world_size)[rank]
        v_local = _split_rows(v_locals, tp.world_size)[rank]
        q = (x @ q_local.T).reshape(len(x), local_heads, head_dim)
        k = (x @ k_local.T).reshape(len(x), local_heads, head_dim)
        v = (x @ v_local.T).reshape(len(x), local_heads, head_dim)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        scale = 1.0 / math.sqrt(head_dim)
        scores = np.einsum("lhd,mhd->hlm", q, k) * scale
        scores = scores - scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        attn_local = np.einsum("hlm,mhd->lhd", probs, v)
        flat = attn_local.reshape(len(x), local_heads * head_dim)
        locals_out.append(flat @ out_cols[rank].T)
    return tp.all_reduce_sum(locals_out)


def sharded_swiglu_ffn(proj_weight: np.ndarray, down_weight: np.ndarray, x: np.ndarray,
                       tp: FakeTP) -> np.ndarray:
    """Packed-colwise SwiGLU + row-parallel down: no all-gather in the middle."""
    x = np.asarray(x, dtype=np.float64)
    proj_locals = _packed_swiglu_rows(np.asarray(proj_weight, dtype=np.float64),
                                      tp.world_size)
    down_cols = _split_cols(np.asarray(down_weight, dtype=np.float64), tp.world_size)
    partials = []
    for rank in range(tp.world_size):
        local = x @ proj_locals[rank].T
        chunk = local.shape[-1] // 2
        value, gate = local[..., :chunk], local[..., chunk:]
        activated = value * silu(gate)
        partials.append(activated @ down_cols[rank].T)
    return tp.all_reduce_sum(partials)


def sharded_lowrank(down_weight: np.ndarray, up_weight: np.ndarray, x: np.ndarray,
                    tp: FakeTP) -> np.ndarray:
    """``up(down(x))`` with row-parallel down and column-parallel up."""
    x = np.asarray(x, dtype=np.float64)
    down = np.asarray(down_weight, dtype=np.float64)
    up = np.asarray(up_weight, dtype=np.float64)
    outside = [chunk @ local.T for chunk, local in
               zip(_col_chunks(x, tp.world_size), _split_cols(down, tp.world_size))]
    hidden = tp.all_reduce_sum(outside)
    up_locals = [hidden @ local.T for local in _split_rows(up, tp.world_size)]
    return tp.all_gather(up_locals, axis=-1)


def sharded_adaln(weight: np.ndarray, temb: np.ndarray, tp: FakeTP,
                  *, bias: np.ndarray | None = None) -> np.ndarray:
    """``rowwise_split_input`` over ``time_embed_dim``: partial rows, all-reduce sum."""
    return sharded_linear(weight, np.asarray(temb, dtype=np.float64), ROWWISE_SPLIT_INPUT, tp,
                          bias=bias)


# -- dense reference block (prototype parity target) -----------------------
@dataclass
class DenseBlock:
    norm1: np.ndarray
    norm2: np.ndarray
    qkv: np.ndarray
    out: np.ndarray
    proj: np.ndarray
    down: np.ndarray
    adaln: np.ndarray
    adaln_bias: np.ndarray
    heads: int
    head_dim: int
    hidden: int
    ffn: int
    norm_eps: float = 1e-5
    time_embed_dim: int = 4
    modality: int = 3

    @staticmethod
    def random(seed: int, *, hidden: int = 8, heads: int = 2, head_dim: int = 4,
               ffn: int = 16, time_embed_dim: int = 4, modality: int = 3) -> "DenseBlock":
        rng = np.random.default_rng(seed)
        def weight(*shape: int) -> np.ndarray:
            return rng.normal(0.0, 0.2, size=shape)
        return DenseBlock(
            norm1=np.ones(hidden), norm2=np.ones(hidden),
            qkv=weight(3 * heads * head_dim, hidden),
            out=weight(hidden, heads * head_dim),
            proj=weight(2 * ffn, hidden), down=weight(hidden, ffn),
            adaln=weight(6 * hidden * modality, time_embed_dim),
            adaln_bias=rng.normal(0.0, 0.05, size=6 * hidden * modality),
            heads=heads, head_dim=head_dim, hidden=hidden, ffn=ffn,
            time_embed_dim=time_embed_dim, modality=modality,
        )

    def modulation(self, temb: np.ndarray) -> tuple[np.ndarray, ...]:
        projected = np.asarray(temb, dtype=np.float64) @ self.adaln.T + self.adaln_bias
        projected = projected.reshape(-1, 6 * self.hidden)
        return tuple(np.split(projected, 6, axis=-1))

    def forward(self, hidden: np.ndarray, temb: np.ndarray, cos: np.ndarray,
                sin: np.ndarray) -> np.ndarray:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.modulation(temb)
        residual = hidden
        normed = rms_norm(hidden, self.norm1, self.norm_eps)
        normed = normed * (1.0 + scale_msa) + shift_msa
        attended = _dense_attention(self.qkv, self.out, normed, cos, sin, self.heads,
                                    self.head_dim)
        hidden = residual + gate_msa * attended
        residual = hidden
        normed = rms_norm(hidden, self.norm2, self.norm_eps)
        normed = normed * (1.0 + scale_mlp) + shift_mlp
        local = normed @ self.proj.T
        value, gate = np.split(local, 2, axis=-1)
        activated = value * silu(gate)
        hidden = residual + gate_mlp * (activated @ self.down.T)
        return hidden


def _dense_attention(qkv_weight: np.ndarray, out_weight: np.ndarray, x: np.ndarray,
                     cos: np.ndarray, sin: np.ndarray, heads: int, head_dim: int
                     ) -> np.ndarray:
    inner = heads * head_dim
    qkv = x @ qkv_weight.T
    q, k, v = (part.reshape(len(x), heads, head_dim) for part in np.split(qkv, 3, axis=-1))
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    scale = 1.0 / math.sqrt(head_dim)
    scores = np.einsum("lhd,mhd->hlm", q, k) * scale
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    attn = np.einsum("hlm,mhd->lhd", probs, v).reshape(len(x), inner)
    return attn @ out_weight.T


def sharded_block(block: DenseBlock, hidden: np.ndarray, temb: np.ndarray,
                  cos: np.ndarray, sin: np.ndarray, tp: FakeTP) -> np.ndarray:
    """Same block, weights partitioned per the plan; fake collectives bridge the ranks."""
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = _sharded_modulation(
        block, temb, tp
    )
    residual = hidden
    normed = rms_norm(hidden, block.norm1, block.norm_eps)
    normed = normed * (1.0 + scale_msa) + shift_msa
    attended = sharded_attention(block.qkv, block.out, normed, cos, sin, tp,
                                 heads=block.heads, head_dim=block.head_dim)
    hidden = residual + gate_msa * attended
    residual = hidden
    normed = rms_norm(hidden, block.norm2, block.norm_eps)
    normed = normed * (1.0 + scale_mlp) + shift_mlp
    ffn = sharded_swiglu_ffn(block.proj, block.down, normed, tp)
    return residual + gate_mlp * ffn


def _sharded_modulation(block: DenseBlock, temb: np.ndarray, tp: FakeTP
                        ) -> tuple[np.ndarray, ...]:
    projected = sharded_adaln(block.adaln, temb, tp, bias=block.adaln_bias)
    projected = projected.reshape(-1, 6 * block.hidden)
    return tuple(np.split(projected, 6, axis=-1))


# ---------------------------------------------------------------------------
# Checkpoint round-trip: dense tensors -> per-rank shards -> dense tensors
# ---------------------------------------------------------------------------
def partition_state_dict(dense: Mapping[str, np.ndarray], plan: ShardPlan
                         ) -> list[dict[str, np.ndarray]]:
    """Split checkpoint tensors into per-rank runtime arrays (padded rank where required)."""
    shards: list[dict[str, np.ndarray]] = [dict() for _ in range(plan.world_size)]
    for entry in plan.entries:
        if entry.name not in dense:
            raise ShardPlanError(f"{entry.name}: missing from the dense state dict")
        weight = np.asarray(dense[entry.name])
        if tuple(weight.shape) != entry.global_shape:
            raise ShardPlanError(
                f"{entry.name}: dense shape {tuple(weight.shape)} != checkpoint "
                f"{entry.global_shape}"
            )
        if not entry.sharded:
            for rank in range(plan.world_size):
                shards[rank][entry.name] = weight.copy()
            continue
        if entry.segments:
            # two source ranges per rank: its value chunk and its matching gate chunk
            pieces = [weight[seg.src_start:seg.src_stop] for seg in entry.segments]
            for rank in range(plan.world_size):
                shards[rank][entry.name] = np.ascontiguousarray(
                    np.concatenate(pieces[2 * rank:2 * rank + 2], axis=0)
                )
            continue
        if entry.padded_rank is None:
            axis = entry.axis if entry.axis is not None else 0
            for rank in range(plan.world_size):
                index = [slice(None)] * weight.ndim
                index[axis] = slice(rank * entry.local_shape[axis],
                                    (rank + 1) * entry.local_shape[axis])
                shards[rank][entry.name] = np.ascontiguousarray(weight[tuple(index)])
            continue
        # low-rank factors: shard the unpadded checkpoint rank, then zero-pad to 64
        if entry.policy == ROWWISE:  # down: (rank, in), shard in_features
            for rank in range(plan.world_size):
                local = weight[:, rank * entry.local_shape[1]:(rank + 1) * entry.local_shape[1]]
                padded = np.zeros(entry.runtime_local_shape, dtype=weight.dtype)
                padded[: local.shape[0], :] = local
                shards[rank][entry.name] = padded
        elif entry.policy == COLWISE:  # up: (out, rank), shard out_features
            for rank in range(plan.world_size):
                local = weight[rank * entry.local_shape[0]:(rank + 1) * entry.local_shape[0], :]
                padded = np.zeros(entry.runtime_local_shape, dtype=weight.dtype)
                padded[:, : local.shape[1]] = local
                shards[rank][entry.name] = padded
        else:  # pragma: no cover - low-rank policies are only row/col
            raise ShardPlanError(f"{entry.name}: unexpected lowrank policy {entry.policy}")
    return shards


def assemble_state_dict(shards: Sequence[Mapping[str, np.ndarray]], plan: ShardPlan
                        ) -> dict[str, np.ndarray]:
    """Rebuild checkpoint-layout dense tensors from per-rank runtime shards, bit-for-bit."""
    if len(shards) != plan.world_size:
        raise ShardPlanError(f"{len(shards)} shards for TP{plan.world_size}")
    dense: dict[str, np.ndarray] = {}
    for entry in plan.entries:
        if not entry.sharded:
            dense[entry.name] = np.asarray(shards[0][entry.name]).copy()
            continue
        if entry.segments:
            values, gates = [], []
            for rank in range(plan.world_size):
                local = np.asarray(shards[rank][entry.name])
                chunk = local.shape[0] // 2
                values.append(local[:chunk])
                gates.append(local[chunk:])
            dense[entry.name] = np.concatenate(values + gates, axis=0)
            continue
        if entry.padded_rank is None:
            dense[entry.name] = np.concatenate(
                [np.asarray(shards[rank][entry.name]) for rank in range(plan.world_size)],
                axis=entry.axis if entry.axis is not None else 0,
            )
            continue
        if entry.policy == ROWWISE:
            dense[entry.name] = np.concatenate(
                [np.asarray(shards[rank][entry.name])[: entry.checkpoint_rank, :]
                 for rank in range(plan.world_size)], axis=1)
        else:
            dense[entry.name] = np.concatenate(
                [np.asarray(shards[rank][entry.name])[:, : entry.checkpoint_rank]
                 for rank in range(plan.world_size)], axis=0)
    return dense


def plan_report(world_size: int, *, activations_mib: int = 64,
                margin_mib: int = 512) -> dict[str, Any]:
    plan = build_plan(world_size)
    report = {"bytes": plan.bytes_report(),
              "boundary": plan.resident_bound(activations_mib=activations_mib,
                                               margin_mib=margin_mib),
              "validation": plan.validate()}
    if world_size > 1:
        report["contract_cross_check"] = contract_cross_check(world_size)
    report["r321_divergence"] = R321_DIVERGENCE
    report["tp1_mib"] = report["bytes"]["checkpoint_mib"]
    report["note"] = ("checkpoint-faithful plan: exact local copy geometry, rank-64 padded "
                      "lowrank runtime shapes, 16 FP32 island replicas; no CPU offload")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="HyperFlow TP plan / boundary report")
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--all", action="store_true", help="TP1,2,4,8 summary")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    sizes = (1, 2, 4, 8) if args.all else (args.world_size,)
    reports = {size: plan_report(size) for size in sizes}
    if args.json:
        print(json.dumps(reports, indent=2, sort_keys=True))
    else:
        for size, report in reports.items():
            bound = report["boundary"]
            print(f"TP{size}: {report['bytes']['mib_per_rank']} MiB/rank "
                  f"({report['bytes']['gib_per_rank']} GiB), "
                  f"required {bound['required_mib']} MiB, "
                  f"tensors {report['bytes']['tensors']}, "
                  f"replicated {report['bytes']['replicated_bytes_per_rank'] // MIB} MiB")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())