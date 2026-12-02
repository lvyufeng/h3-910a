#!/usr/bin/env python3
"""Synthetic CPU attribution for the HyperFlow R321/R323 projections.

Shapes match the named experiments, but no model weights, Ascend libraries,
collectives, serving code, or media are accessed. Half materialization stages
are compared to independent NumPy FP64 dot products on bounded dyadic inputs.
"""
from __future__ import annotations

import json
import platform

import numpy as np
import torch

SEED = 20261201
RANK, PAD = 743, 768
TP2_TOKENS = 8


def fixture(rng, shape, exponent):
    # Integer numerators fit in five magnitude bits. Power-of-two scaling
    # stores every input exactly in Half, independently of the torch RNG.
    data = rng.integers(-31, 32, size=shape, dtype=np.int16).astype(np.float16)
    data *= np.float16(2.0**exponent)
    return torch.from_numpy(data)


def f64(x):
    return np.asarray(x, dtype=np.float64)


def half(x):
    return np.asarray(x, dtype=np.float16)


def dot(x, w):
    # Bound the FP64 weight scratch even for the 5376 x 5120 context weight.
    x = f64(x)
    y = np.empty((*x.shape[:-1], w.shape[0]), dtype=np.float64)
    for first in range(0, w.shape[0], 256):
        last = first + 256
        y[..., first:last] = x @ f64(w[first:last]).T
    return y


def words(expected, actual):
    a, b = np.asarray(expected), np.asarray(actual)
    if a.dtype != np.float16 or b.dtype != np.float16 or a.shape != b.shape:
        raise ValueError("compare equal-shape Half arrays without casting")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("non-finite output in bounded synthetic fixture")
    aw, bw = a.view(np.uint16), b.view(np.uint16)
    changed = np.flatnonzero(aw != bw)
    result = {"words": a.size, "different_words": int(changed.size),
              "max_abs": float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32))))}
    if changed.size:
        i = int(changed[0])
        result["first"] = {"flat_index": i, "expected_hex": f"{aw.flat[i]:04x}", "actual_hex": f"{bw.flat[i]:04x}"}
    return result


def split_dot(x, w):
    xx, ww = x.chunk(2, dim=-1), w.chunk(2, dim=-1)
    reference = [dot(a, b) for a, b in zip(xx, ww, strict=True)]
    partial = [a @ b.T for a, b in zip(xx, ww, strict=True)]
    rounded_once = half(reference[0] + reference[1])
    rounded_parts = half(f64(half(reference[0])) + f64(half(reference[1])))
    realized = partial[0] + partial[1]
    return rounded_once, rounded_parts, realized, {
        "partial_vs_own_rounded_fp64": [words(half(r), p) for r, p in zip(reference, partial, strict=True)],
        "round_each_partial_before_sum_vs_round_once": words(rounded_once, rounded_parts),
        "cpu_half_add_vs_rounded_partial_oracle": words(rounded_parts, realized),
    }


def ada_ln(rng):
    x, w, bias = fixture(rng, (TP2_TOKENS, 16), -5), fixture(rng, (96768, 16), -6), fixture(rng, (96768,), -7)
    once, parts, reduced, checks = split_dot(x, w)
    dense = (x @ w.T) + bias
    sharded = reduced + bias
    return {"x": list(x.shape), "w": list(w.shape), **checks,
            "dense_cpu_vs_round_once_then_bias": words(half(f64(once) + f64(bias)), dense),
            "split_cpu_vs_rounded_partials_then_bias": words(half(f64(parts) + f64(bias)), sharded),
            "split_vs_dense_after_bias": words(dense, sharded)}


def lowrank_q(rng):
    x = fixture(rng, (TP2_TOKENS, 5376), -5)
    down = fixture(rng, (RANK, 5376), -9)
    up = fixture(rng, (7168, RANK), -8)
    dpad = torch.nn.functional.pad(down, (0, 0, 0, PAD - RANK))
    upad = torch.nn.functional.pad(up, (0, PAD - RANK))
    t_short = x @ down.T
    t_full = x @ dpad.T
    dense = t_short @ up.T
    dense_padded = t_full @ upad.T
    once, parts, reduced, checks = split_dot(x, dpad)
    same_up = reduced @ upad.T
    tp2 = torch.cat([reduced @ u.T for u in upad.chunk(2, dim=0)], dim=-1)
    unpadded_up_fp64, padded_up_fp64 = dot(t_short, up), dot(t_full, upad)
    return {"x": list(x.shape), "down": list(down.shape), "up": list(up.shape), "runtime_rank": PAD,
            "down_tail_all_positive_zero_bits": bool((t_full[:, RANK:].numpy().view(np.uint16) == 0).all()),
            "padding_down_prefix": words(t_short, t_full[:, :RANK]),
            "padding_only_end_to_end": words(dense, dense_padded), **checks,
            "padding_in_fp64_up_oracle_exact": bool(np.array_equal(unpadded_up_fp64, padded_up_fp64)),
            "dense_down_vs_rounded_fp64": words(once, t_full),
            "unpadded_up_vs_rounded_fp64_same_down": words(half(unpadded_up_fp64), dense),
            "dense_up_vs_rounded_fp64_same_down": words(half(padded_up_fp64), dense_padded),
            "changed_down_same_full_up": words(dense_padded, same_up),
            "output_sharding_same_reduced_down": words(same_up, tp2),
            "tp2_vs_unpadded_dense": words(dense, tp2)}


def context(rng):
    # R321 input had a batch dimension. R323's replicated control instead
    # used mm + add on eight rows. Use the same tensor for both op forms
    # here to isolate the bias/materialization boundary, not device repeat.
    x = fixture(rng, (1, 64, 5120), -5)
    w = fixture(rng, (5376, 5120), -9)
    b = fixture(rng, (5376,), -7)
    exact_dot = dot(x, w)
    fused_ref = half(exact_dot + f64(b))
    split_ref = half(f64(half(exact_dot)) + f64(b))
    linear = torch.nn.functional.linear(x, w, b)
    separate = (x @ w.T) + b
    return {"x": list(x.shape), "w": list(w.shape),
            "oracle_fused_vs_round_dot_before_bias": words(fused_ref, split_ref),
            "f_linear_vs_round_after_bias": words(fused_ref, linear),
            "mm_add_vs_round_dot_before_bias": words(split_ref, separate),
            "f_linear_vs_mm_add": words(linear, separate),
            "f_linear_same_cpu_repeat": words(linear, torch.nn.functional.linear(x, w, b)),
            "mm_add_same_cpu_repeat": words(separate, (x @ w.T) + b)}


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.device("cpu"), torch.inference_mode():
        result = {name: fn(np.random.default_rng(SEED + i))
                  for i, (name, fn) in enumerate((("adaln_split_input", ada_ln), ("lowrank_q", lowrank_q), ("context_embedder", context)))}
    print(json.dumps({"scope": "exact-geometry synthetic CPU, no weights/NPU/HCCL or precision approval",
                      "seed_base": SEED, "torch": torch.__version__, "numpy": np.__version__,
                      "python": platform.python_version(), "projections": result}, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
