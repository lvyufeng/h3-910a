#!/usr/bin/env python3
"""Precision audit: FP32 additive compose vs the runtime LoRA arithmetic path.

These two paths are **not the same arithmetic** and this module exists to say so
with numbers instead of a claim:

* compose path (this candidate): decode W (BF16/F16) to float32, decode the
  adapter factors to float32, compute ``W + (alpha/rank) * (B @ A)`` in float32,
  round the result to F16 and *store* it;
* runtime path (vLLM LoRA): leave W in its storage dtype, and at inference add
  ``(h @ Aᵀ @ Bᵀ) * (alpha/rank)`` to the layer output computed in the
  activation dtype.  Nothing is materialised, so the rounding happens once per
  activation element rather than once per weight element.

Consequences that are measured here, never assumed away:

1. merged-weight rounding: every stored weight is rounded to F16 once, so the
   composed model cannot reproduce the un-merged product exactly;
2. activation rounding: the runtime path rounds the low-rank product in the
   activation dtype, which the composed model does not do at all;
3. neither path can be called bit-identical to the other, and this module
   reports the divergence magnitude for a given shape and magnitude regime.

The helper is deliberately small and uses only numpy/torch CPU so it runs in CI
and on the staging host.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _np():
    import numpy  # noqa: PLC0415

    return numpy


@dataclass(frozen=True)
class Divergence:
    """Reported difference between the two arithmetic paths."""

    shape: tuple[int, int]
    rank: int
    scale: float
    storage_dtype: str
    max_abs_weight_delta: float
    max_rel_weight_delta: float
    weights_changed_by_storage_rounding: int
    max_abs_output_delta: float
    max_rel_output_delta: float
    storage_dtype_floor: float

    def as_dict(self) -> dict:
        return {
            "shape": list(self.shape),
            "rank": self.rank,
            "scale": self.scale,
            "storage_dtype": self.storage_dtype,
            "max_abs_weight_delta": self.max_abs_weight_delta,
            "max_rel_weight_delta": self.max_rel_weight_delta,
            "weights_changed_by_storage_rounding": self.weights_changed_by_storage_rounding,
            "max_abs_output_delta": self.max_abs_output_delta,
            "max_rel_output_delta": self.max_rel_output_delta,
            "storage_dtype_floor": self.storage_dtype_floor,
            "bit_identical": False,
            "relative_error_floor": "computed where |output| > 1e-3 * max|output|",
            "note": (
                "FP32 additive compose with F16 storage is a different arithmetic "
                "path from runtime LoRA; the two are not interchangeable and are "
                "never claimed indistinguishable."
            ),
        }


def _round_to_bf16(values):
    """Round float32 to BF16 and back, using round-to-nearest-even on the high half."""

    np = _np()
    bits = np.asarray(values, dtype=np.float32).view(np.uint32).copy()
    lsb = (bits >> 16) & 1
    rounding = ((bits >> 15) & 1) + 0x7FFF + lsb
    return ((bits + rounding) & 0xFFFF0000).view(np.float32)


def _cast(values, dtype: str):
    np = _np()
    if dtype == "F16":
        return np.asarray(values, dtype=np.float16)
    if dtype == "BF16":
        return _round_to_bf16(values)
    if dtype == "F32":
        return np.asarray(values, dtype=np.float32)
    raise ValueError(f"unsupported storage dtype {dtype!r}")


def _store_floor(dtype: str) -> float:
    np = _np()
    if dtype == "F16":
        return float(np.finfo(np.float16).eps)
    if dtype == "BF16":
        return float(2**-8)
    return float(np.finfo(np.float32).eps)


def compare_paths(
    *,
    out_features: int = 256,
    in_features: int = 256,
    rank: int = 16,
    scale: float = 1.0,
    storage_dtype: str = "F16",
    seed: int = 0,
    batch: int = 64,
) -> Divergence:
    """Measure the divergence between compose and runtime-LoRA arithmetic.

    The input magnitudes are chosen to resemble H3 activations (standard normal,
    unit scale).  Results scale with magnitude, so the reported deltas are an
    order-of-magnitude reference, not a bound for every tensor.
    """

    np = _np()
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((out_features, in_features)).astype(np.float32)
    a = (rng.standard_normal((rank, in_features)) * 0.02).astype(np.float32)
    b = (rng.standard_normal((out_features, rank)) * 0.02).astype(np.float32)
    x = rng.standard_normal((batch, in_features)).astype(np.float32)

    base_stored = _cast(base, storage_dtype).astype(np.float32)

    # Path A: compose (merge then store), i.e. what this candidate writes.
    merged_f32 = base_stored + np.float32(scale) * (b @ a)
    merged_stored = _cast(merged_f32, storage_dtype)
    out_compose = x @ merged_stored.astype(np.float32).T

    # Path B: runtime LoRA -- base output plus the low-rank term, in activation dtype.
    out_base = x @ base_stored.T
    low_rank = ((x @ a.T) @ b.T) * np.float32(scale)
    out_runtime_f32 = out_base + low_rank
    out_runtime = _cast(out_runtime_f32, storage_dtype).astype(np.float32)

    weight_delta = np.abs(merged_stored.astype(np.float32) - merged_f32)
    changed = int(np.count_nonzero(weight_delta))
    denom = np.maximum(np.abs(merged_f32), np.float32(1e-6))
    out_delta = np.abs(out_compose - out_runtime).astype(np.float32)
    # Relative error is only meaningful where the output is not dominated by
    # cancellation; report over a declared floor instead of dividing by ~0.
    floor = np.float32(1e-3) * max(float(np.abs(out_runtime).max()), np.float32(1e-12))
    mask = np.abs(out_runtime) > floor
    rel = np.zeros_like(out_delta)
    if mask.any():
        rel[mask] = out_delta[mask] / np.abs(out_runtime[mask])
    return Divergence(
        shape=(out_features, in_features),
        rank=rank,
        scale=float(scale),
        storage_dtype=storage_dtype,
        max_abs_weight_delta=float(weight_delta.max()) if weight_delta.size else 0.0,
        max_rel_weight_delta=float((weight_delta / denom).max()) if weight_delta.size else 0.0,
        weights_changed_by_storage_rounding=changed,
        max_abs_output_delta=float(out_delta.max()),
        max_rel_output_delta=float(rel.max()) if rel.size else 0.0,
        storage_dtype_floor=_store_floor(storage_dtype),
    )


def assert_bounded(divergence: Divergence, *, abs_tol: float, rel_tol: float) -> None:
    """Fail when a path diverges beyond a *declared* tolerance.

    The tolerance is chosen by the caller and stated in the report; it is not a
    claim that the paths are equivalent.
    """

    if divergence.max_abs_output_delta > abs_tol:
        raise AssertionError(
            f"compose vs runtime output delta {divergence.max_abs_output_delta:g} > abs tol {abs_tol:g}"
        )
    if divergence.max_rel_output_delta > rel_tol:
        raise AssertionError(
            f"compose vs runtime relative delta {divergence.max_rel_output_delta:g} > rel tol {rel_tol:g}"
        )


if __name__ == "__main__":
    import json

    for dtype in ("F16", "BF16"):
        div = compare_paths(storage_dtype=dtype)
        print(json.dumps(div.as_dict(), indent=2))