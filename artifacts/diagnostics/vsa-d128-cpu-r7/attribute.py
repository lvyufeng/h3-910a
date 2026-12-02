#!/usr/bin/env python3
"""R323 D128 geometry on CPU: sparse structure and Half boundary attribution.

No vendor operator, model, data download, NPU runtime, or serving code is
executed. Only scalar summaries, selected-row digests and first differing
words leave the process. Run with OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1.
"""
from __future__ import annotations

import ast
from hashlib import sha1, sha256
import json
import math
import os
from pathlib import Path
import platform
import sys
from types import ModuleType

import numpy as np
import torch

BASE = "febfdf4a2fc65e1b612916de00b2e9eaf6eebc59"
ROOT = Path(__file__).resolve().parents[3]
LANE = "artifacts/deploy/variants/fastvideo/"
SOURCES = {
    "smoke_vsa_d128_910a.py": (
        "0f9ecf8149185c2eeb9446f7f02a0b10fe28ce39",
        "ff404d5c82c7089cb6248d5faf0ecd49fe768534f68d460b4be24bc20bbc89bc",
    ),
    "vsa_910a_stream_candidate.py": (
        "c76d238260e50fedcb0a51504b76d236c3c3e54e",
        "9144f7623489c865343429b4e8e4b2bff9db015f56a74a235483492b46037da0",
    ),
    "tests/test_vsa_910a_stream_candidate.py": (
        "9a0ad444ea30516200c353f4e5b29e6a946e265f",
        "85c08a7b106b1cfd939260ab4d501430987e72e2bf09c343a12dca1a724c2256",
    ),
}
ROWS, HEADS, DIM = 640, 2, 128
TILE, PREFIX_BLOCKS, VIDEO_BLOCKS, KEEP = 64, 2, 8, 2
BLOCKS = PREFIX_BLOCKS + VIDEO_BLOCKS
BUDGET = 16 << 20
# R323 used the default 1,024 rows per stream chunk; even prefix K is only 640.
THRESHOLDS = {"gather": 10**9, "stream": 4096}
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load_sources():
    blobs = {}
    for name, (git_blob, digest) in SOURCES.items():
        path = ROOT / LANE / name
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == digest and
                sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == git_blob,
                f"offline source pin changed: {name}")
        blobs[name] = raw
    return blobs


def exec_only(source, nodes, namespace, filename):
    # The files are SHA-pinned before parsing. Execute the selected syntax only;
    # in particular never execute the on-host smoke main(), imports or guards.
    module = ast.Module(body=nodes(ast.parse(source)), type_ignores=[])
    exec(compile(module, filename, "exec"), namespace)


def r323_fixture(blobs):
    name = "vsa_910a_stream_candidate.py"
    stream = ModuleType("_r323_pinned_vsa_cpu")
    stream.__file__ = str(ROOT / LANE / name)
    sys.modules[stream.__name__] = stream
    exec(compile(blobs[name], stream.__file__, "exec"), vars(stream))

    def assignments(tree):
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        result = [n for n in main.body if n.lineno in (44, 45)]
        targets = [n.targets[0].id for n in result if isinstance(n, ast.Assign)]
        require(targets == ["layout", "g", "inputs"], "R323 input line census drift")
        return result

    name = "smoke_vsa_d128_910a.py"
    ns = {"build_tile64_layout": stream.build_tile64_layout, "torch": torch}
    exec_only(blobs[name], assignments, ns, name)
    layout, inputs = ns["layout"], ns["inputs"]
    require(len(inputs) == 4 and all(
        tuple(x.shape) == (1, ROWS, HEADS, DIM) and x.dtype == torch.float16
        and x.device.type == "cpu" and x.is_contiguous() and torch.isfinite(x).all().item() for x in inputs
    ), "R323 fixture did not produce contiguous finite CPU Half operands")
    return stream, layout, inputs


def independent_tiles(layout):
    # Independent row geometry specialized to this fixture: T/H/W each split
    # into two groups of four, coarsest axes first, then three intra-tile axes.
    video = np.arange(128, 640).reshape(2, 4, 2, 4, 2, 4)
    video = video.transpose(0, 2, 4, 1, 3, 5).reshape(VIDEO_BLOCKS, TILE)
    groups = np.vstack((np.arange(128).reshape(PREFIX_BLOCKS, TILE), video))
    permutation = groups.ravel()
    require((layout.prefix_segments, layout.video_shape, layout.topk, layout.sparsity,
             layout.tile_size, layout.prefix_blocks, layout.video_blocks, layout.span,
             layout.rows, layout.padded_rows) == ((128,), (8, 8, 8), KEEP, .8, TILE,
                                                  PREFIX_BLOCKS, VIDEO_BLOCKS, (2, 10), ROWS, ROWS),
            "independent layout contract differs")
    for name, expected in (("partition", permutation), ("sizes", [TILE] * BLOCKS),
                           ("non_pad", np.arange(ROWS)), ("untile", np.argsort(permutation))):
        require(np.array_equal(getattr(layout, name), expected), f"independent {name} differs")
    return groups


def f64(x):
    return np.asarray(x, dtype=np.float64)


def half(x):
    return np.asarray(x, dtype=np.float16)


def softmax(x):
    w = np.exp(x - x.max(axis=-1, keepdims=True))
    return w / w.sum(axis=-1, keepdims=True)


def compress_for_rows(values, groups):
    result = np.empty((ROWS, HEADS, DIM), dtype=values.dtype)
    for b, rows in enumerate(groups):
        result[rows, :, :] = values[:, b, :]
    return result


def fp64_oracle(inputs, groups):
    """FP64 gathers valid keys per unit, without sharing the Torch engine's math."""
    q, k, v, gate = (f64(x[0].numpy()) for x in inputs)
    pooled = [x[groups].mean(axis=1).transpose(1, 0, 2) for x in (q, k, v)]
    scores = (pooled[0] @ pooled[1].swapaxes(-1, -2)) * DIM**-.5
    core = np.empty_like(v)
    compressed = softmax(scores) @ pooled[2]
    selected_compressed = np.empty_like(compressed)
    keys, margins = {}, []
    for h in range(HEADS):
        for b, rows_here in enumerate(groups):
            if b < PREFIX_BLOCKS:
                selected_blocks = np.arange(BLOCKS)
            else:
                row = scores[h, b]
                ranked = np.argsort(-row[PREFIX_BLOCKS:], kind="stable") + PREFIX_BLOCKS
                margins.append(row[ranked[KEEP - 1]] - row[ranked[KEEP]])
                selected_blocks = np.r_[np.arange(PREFIX_BLOCKS), ranked[:KEEP]]
            indexes = groups[selected_blocks].ravel()
            keys[h, b] = indexes
            logits = (q[rows_here, h] @ k[indexes, h].T) * DIM**-.5
            core[rows_here, h] = softmax(logits) @ v[indexes, h]
            row_scores = scores[h, b, selected_blocks]
            selected_compressed[h, b] = softmax(row_scores) @ pooled[2][h, selected_blocks]
    require(min(margins) > 0, "ambiguous FP64 top-k boundary")
    return {"pools": pooled, "scores": scores, "keys": keys, "margin": float(min(margins)),
            "core": core, "compressed": compressed, "selected_compressed": selected_compressed,
            "gate": gate}


def old_fp64_oracle(blobs, inputs, layout):
    # Cross-check the original direct-reference functions, not their test module.
    name = "tests/test_vsa_910a_stream_candidate.py"
    wanted = {"block_row_lists", "softmax_rows", "numpy_reference"}
    ns = {"np": np}
    exec_only(blobs[name], lambda tree: [n for n in tree.body if
              isinstance(n, ast.FunctionDef) and n.name in wanted], ns, name)
    return ns["numpy_reference"](*(f64(x[0].numpy()) for x in inputs), layout, HEADS, DIM)


def pack_final(core, compressed_rows, gate, *, core_half=False, compressed_half=False, mul_half=False):
    """Independently reproduce the materialization schedule using FP64 arithmetic."""
    c = f64(half(core)) if core_half else f64(core)
    comp = f64(half(compressed_rows)) if compressed_half else f64(compressed_rows)
    residual = f64(gate) * comp
    if mul_half:
        residual = f64(half(residual))
    return half(c + residual)


def staged(core, compressed_rows, gate):
    return pack_final(core, compressed_rows, gate, core_half=True, compressed_half=True, mul_half=True)


def digest(x, dtype):
    return sha256(np.ascontiguousarray(x, dtype=dtype).tobytes()).hexdigest()


def compare(expected, actual):
    a, b = np.asarray(expected), np.asarray(actual)
    require(a.shape == b.shape and a.size > 0 and np.isfinite(a).all() and np.isfinite(b).all(),
            "comparison would mix shapes, empty arrays or nonfinite output")
    return float(np.max(np.abs(f64(a) - f64(b))))


def words(expected, actual):
    a, b = np.asarray(expected), np.asarray(actual)
    require(a.dtype == b.dtype and a.dtype in (np.float16, np.float32), "compare original equal dtype words")
    max_abs = compare(a, b)
    word_dtype = np.uint16 if a.dtype == np.float16 else np.uint32
    aw, bw = np.ascontiguousarray(a).view(word_dtype), np.ascontiguousarray(b).view(word_dtype)
    neq = aw != bw
    different = int(np.count_nonzero(neq))
    result = {"words": a.size, "different_words": different, "max_abs": max_abs,
              "signed_zero_word_differences": int(np.count_nonzero(neq & (a == 0) & (b == 0)))}
    if a.shape == (ROWS, HEADS, DIM):
        result["prefix_different_words"] = int(np.count_nonzero(neq[:128]))
        result["video_different_words"] = int(np.count_nonzero(neq[128:]))
    if different:
        first = tuple(map(int, np.unravel_index(int(np.argmax(neq)), a.shape)))
        width = a.itemsize * 2
        result["first"] = {"index": list(first), "expected_hex": f"{aw[first]:0{width}x}",
                           "actual_hex": f"{bw[first]:0{width}x}"}
    return result


def bare_result(stream, inputs, layout, plan):
    result = stream.stream_vsa_forward(*inputs, layout, plan)
    out = result.output
    require(out.dtype == torch.float16 and out.device.type == "cpu" and tuple(out.shape) == (1, ROWS, HEADS, DIM),
            "engine output contract changed")
    return out[0].numpy(), result.receipt


class Trace:
    """Read-only local trace points in the exact SHA-pinned CPU engine source."""

    def __init__(self, stream, groups):
        self.forward = stream.stream_vsa_forward.__code__
        self.gather = stream._attend_gather.__code__
        self.stream = stream._attend_stream.__code__
        self.groups = groups
        self.pools = np.empty((3, HEADS, BLOCKS, DIM), dtype=np.float32)
        self.scores = np.empty((HEADS, BLOCKS, BLOCKS), dtype=np.float32)
        self.compressed = np.empty((HEADS, BLOCKS, DIM), dtype=np.float32)
        self.core = np.empty((ROWS, HEADS, DIM), dtype=np.float32)
        self.compressed_half = np.empty_like(self.compressed, dtype=np.float16)
        self.core_half = np.empty_like(self.core, dtype=np.float16)
        self.residual = np.empty_like(self.core_half)
        self.keys, self.logit_shapes, self.score_units = {}, [], set()

    def call(self, frame, event, _arg):
        return self.line if event == "call" and frame.f_code in (self.forward, self.gather, self.stream) else None

    def line(self, frame, event, _arg):
        if event != "line":
            return self.line
        loc = frame.f_locals
        line = frame.f_lineno
        if (frame.f_code is self.gather and line == 1137) or (frame.f_code is self.stream and line == 1161):
            logits = loc["logits"]
            self.logit_shapes.append(tuple(logits.shape))
        if frame.f_code is not self.forward:
            return self.line
        if line == 1242:  # both branches' shared all-block scores and compression
            h, a, b = (loc[n] for n in ("head", "query_start", "query_stop"))
            weights = loc["block_weights"]
            require(tuple(weights.shape) == (b - a, BLOCKS) and bool((weights > 0).all()),
                    "all-pool compression did not read every pool")
            for pos, name in enumerate(("q_pool", "k_pool", "v_pool")):
                self.pools[pos, h] = loc[name].numpy()
            self.scores[h, a:b] = loc["scores"].numpy()
            self.compressed[h, a:b] = loc["compressed"].numpy()
            units = {(h, i) for i in range(a, b)}
            require(not (units & self.score_units), "repeated scoring unit")
            self.score_units.update(units)
        if line in (1288, 1320):  # right before the two Half additions
            h, b = loc["head"], loc["query_block"]
            rows = loc["rows_here"].numpy()
            require((h, b) not in self.keys and np.array_equal(rows, self.groups[b]), "wrong query tile")
            if line == 1288:
                i = loc["offset"]
                keys = loc["index"][i, loc["valid"][i]].numpy()
                core = loc["core"][i, :loc["size"]]
                compressed_half = loc["compressed_dtype"][i]
            else:
                keys = np.asarray(loc["key_row_list"])
                core = loc["core"]
                compressed_half = loc["compressed_dtype"]
            self.keys[h, b] = keys.copy()
            self.core[rows, h] = core.numpy()
            self.core_half[rows, h] = loc["core_dtype"].numpy()
            self.compressed_half[h, b] = compressed_half.numpy()
            self.residual[rows, h] = loc["residual"].numpy()
        return self.line


def check_structure(trace, ref, receipt, plan, mode):
    # Includes actual K order inspected at the Q/K/V boundary, not just pair counts.
    require(set(trace.keys) == set(ref["keys"]) == trace.score_units, "incomplete head/tile census")
    prefix_pairs = video_pairs = 0
    for (h, b), expected in sorted(ref["keys"].items()):
        got = trace.keys[h, b]
        require(np.array_equal(got, expected), f"selected key order differs head={h} block={b}")
        if b < PREFIX_BLOCKS:
            require(got.size == ROWS, "prefix query is not full as prescribed")
            prefix_pairs += TILE * got.size
        else:
            require(got.size == (PREFIX_BLOCKS + KEEP) * TILE < ROWS, "video query was dense")
            video_pairs += TILE * got.size
    cells = receipt["cells"]
    total_pairs = prefix_pairs + video_pairs
    materialised = sum(math.prod(shape) for shape in trace.logit_shapes)
    require((prefix_pairs, video_pairs, total_pairs, cells["semantic_selected_pairs"], materialised,
             cells["block_score_cells"]) == (163840, 262144, 425984, 425984, 425984, 200),
            "R323 pair and all-pool score census drift")
    gather, stream = (HEADS * BLOCKS, 0) if mode == "gather" else (0, HEADS * BLOCKS)
    require((cells["gathered_units"], cells["streamed_units"], cells["materialised_gather_cells"]) ==
            (gather, stream, materialised if mode == "gather" else 0), "wrong strategy did work")
    require(all(chunk.strategy == mode for chunk in plan.chunks) and plan.temp_budget_bytes == BUDGET
            and plan.max_chunk_bytes <= BUDGET and plan.stream_key_chunk == 1024
            and plan.query_chunk == 32, "R323 plan ceiling or strategy drift")
    require(len(trace.logit_shapes) == (len(plan.chunks) if mode == "gather" else stream)
            and all(shape[-2:] in ((64, 640), (64, 256)) for shape in trace.logit_shapes),
            "unexpected actual attention extent / streaming key-chunk count")
    structure = receipt["structure"]
    for flag in ("dense_fallback_used", "dense_attention_materialised", "dense_provider_used",
                 "all_query_blocks_x_max_keys_allocated"):
        require(structure[flag] is False, flag)
    require(structure["prefix_queries_dense_by_rule"] and structure["gate_over_all_pools_per_head"],
            "prefix or gate contract changed")
    scores = trace.scores[:, PREFIX_BLOCKS:, PREFIX_BLOCKS:]
    ranked = np.sort(scores, axis=-1)
    return {"per_unit_key_order_exact_units": len(trace.keys),
            "min_video_topk_margin_fp32": float(np.min(ranked[..., -KEEP] - ranked[..., -KEEP - 1])),
            "prefix_pairs": prefix_pairs, "video_pairs": video_pairs, "semantic_pairs": total_pairs,
            "fully_dense_pair_counterfactual": HEADS * ROWS * ROWS,
            "all_pool_score_cells": cells["block_score_cells"],
            "gathered_units": gather, "streamed_units": stream, "plan_chunks": len(plan.chunks),
            "logit_matmuls": len(trace.logit_shapes), "total_observed_logit_cells": materialised,
            "max_one_logit_tensor_cells": max(math.prod(shape) for shape in trace.logit_shapes),
            "max_planned_chunk_bytes": plan.max_chunk_bytes,
            "no_dense_video_fallback": True, "prefix_queries_dense_by_rule": True,
            "gate_all_pools": True}


def run_mode(stream, inputs, layout, groups, ref, mode):
    plan = stream.plan_stream(layout, HEADS, DIM, temp_budget_bytes=BUDGET, gather_max_cells=THRESHOLDS[mode])
    first, receipt = bare_result(stream, inputs, layout, plan)
    second, second_receipt = bare_result(stream, inputs, layout, plan)
    repeat = words(first, second)
    require(not np.shares_memory(first, second) and repeat["different_words"] == 0 and receipt == second_receipt,
            f"{mode} intra-process output/receipt repeat drift")
    trace = Trace(stream, groups)
    old_trace = sys.gettrace()
    require(old_trace is None, "diagnostic needs exclusive trace inspection")
    try:
        sys.settrace(trace.call)
        third, trace_receipt = bare_result(stream, inputs, layout, plan)
    finally:
        sys.settrace(old_trace)
    traced = words(first, third)
    require(traced["different_words"] == 0 and receipt == trace_receipt, "observing the engine changed its result")
    structure = check_structure(trace, ref, receipt, plan, mode)
    return first, trace, {"output_sha256_le_c_f16": digest(first, "<f2"), "bare_repeat": repeat,
                          "trace_vs_bare": traced, "structure": structure}


def measure(stream, layout, inputs, blobs):
    input_hashes = {name: digest(x.numpy(), "<f2") for name, x in zip(("q", "k", "v", "gate"), inputs, strict=True)}
    groups = independent_tiles(layout)
    ref = fp64_oracle(inputs, groups)
    g = ref["gate"]
    c, p = ref["core"], compress_for_rows(ref["compressed"], groups)
    unrounded = c + g * p
    once = half(unrounded)
    early_core = pack_final(c, p, g, core_half=True)
    early_compressed = pack_final(c, p, g, core_half=True, compressed_half=True)
    all_staged = staged(c, p, g)
    old = old_fp64_oracle(blobs, inputs, layout)
    pool_only_selected = compress_for_rows(ref["selected_compressed"], groups)
    oracle = {
        "independent_vs_r323_numpy_max_abs_fp64": compare(old, unrounded),
        "independent_vs_r323_numpy_final_half": words(half(old), once),
        "min_video_topk_margin_fp64": ref["margin"],
        "one_round_to_core_rounded_early": words(once, early_core),
        "core_rounded_to_core_and_compressed_rounded": words(early_core, early_compressed),
        "add_half_mul_to_already_rounded_core_and_compressed": words(early_compressed, all_staged),
        "one_round_vs_all_half_stages": words(once, all_staged),
        "all_half_stages_vs_no_gate": words(all_staged, half(c)),
        "all_half_stages_vs_gate_over_selected_only": words(all_staged, staged(c, pool_only_selected, g)),
        "final_only_sha256_le_c_f16": digest(once, "<f2"),
        "all_half_stages_sha256_le_c_f16": digest(all_staged, "<f2"),
    }
    out, traces, reports, comp_rows = {}, {}, {}, {}
    for mode in THRESHOLDS:
        a, t, report = run_mode(stream, inputs, layout, groups, ref, mode)
        comp = compress_for_rows(t.compressed, groups)
        cpu_half_comp = compress_for_rows(t.compressed_half, groups)
        core_cast = words(t.core_half, half(t.core))
        comp_cast = words(t.compressed_half, half(t.compressed))
        mul = words(t.residual, half(g * f64(cpu_half_comp)))
        add = words(a, half(f64(t.core_half) + f64(t.residual)))
        require(all(check["different_words"] == 0 for check in (core_cast, comp_cast, mul, add)),
                "captured Half boundaries do not reconstitute the CPU stages")
        report.update({"vs_final_only_half": words(once, a), "vs_all_half_stages": words(all_staged, a),
                       "max_abs_vs_unrounded_fp64": compare(unrounded, a),
                       "core_fp32_max_abs_vs_fp64": compare(c, t.core),
                       "scores_fp32_max_abs_vs_fp64": compare(ref["scores"], t.scores),
                       "compressed_fp32_max_abs_vs_fp64": compare(ref["compressed"], t.compressed),
                       "pools_fp32_max_abs_vs_fp64": {name: compare(expected, actual) for name, expected, actual in
                           zip(("q", "k", "v"), ref["pools"], t.pools, strict=True)},
                       "half_core_vs_rounded_fp64": words(half(c), t.core_half),
                       "half_compressed_vs_rounded_fp64": words(half(ref["compressed"]), t.compressed_half),
                       "half_core_cast_from_captured_fp32": core_cast,
                       "half_compressed_cast_from_captured_fp32": comp_cast,
                       "half_mul_from_captured_compressed": mul, "half_add_from_captured_stages": add,
                       "vs_staged_fp64_replace_only_core": words(all_staged, staged(t.core, p, g)),
                       "vs_staged_fp64_replace_only_compressed": words(all_staged, staged(c, comp, g))})
        out[mode], traces[mode], reports[mode], comp_rows[mode] = a, t, report, comp
    a, b = traces["gather"], traces["stream"]
    # Swaps hold the other captured component fixed. These are not additive
    # attribution counts; rounding at the final add can mask or amplify either.
    swap_core = staged(b.core, comp_rows["gather"], g)
    swap_compressed = staged(a.core, comp_rows["stream"], g)
    cross = {"output": words(out["gather"], out["stream"]), "core_fp32": words(a.core, b.core),
             "core_half": words(a.core_half, b.core_half), "scores_fp32": words(a.scores, b.scores),
             "compressed_fp32": words(a.compressed, b.compressed),
             "compressed_half": words(a.compressed_half, b.compressed_half),
             "residual_half": words(a.residual, b.residual),
             "pools_fp32": {name: words(x, y) for name, x, y in zip(("q", "k", "v"), a.pools, b.pools, strict=True)},
             "gather_replace_only_core_with_stream": words(out["gather"], swap_core),
             "gather_replace_only_compressed_with_stream": words(out["gather"], swap_compressed),
             "core_swap_vs_actual_stream": words(out["stream"], swap_core)}
    require(input_hashes == {name: digest(x.numpy(), "<f2") for name, x in zip(input_hashes, inputs, strict=True)},
            "audit mutated an input")
    key_order = np.concatenate([np.r_[h, tile, keys.size, keys] for (h, tile), keys in sorted(ref["keys"].items())])
    return {"dataset": {"shape": [1, ROWS, HEADS, DIM], "seed": 323, "torch_generator": "cpu",
                        "creation": "4 sequential FP32 randn, multiply 0.25 then Half (R323 lines 44–45)",
                        "input_sha256_le_c_f16": input_hashes, "bytes_per_operand": 2 * ROWS * HEADS * DIM,
                        "tile_partition_sha256_le_i32": digest(groups, "<i4"),
                        "ordered_keys_sha256_le_i32_head_tile_count_rows": digest(key_order, "<i4"),
                        "video_grid": [8, 8, 8], "prefix_rows": 128, "tile": [4, 4, 4],
                        "valid_rows": ROWS, "padding_rows": 0, "video_keep_tiles": KEEP},
            "oracle": oracle, "gather_vs_stream": cross, "strategies": reports}


def main():
    require(len(sys.argv) == 1 and sys.byteorder == "little" and platform.system() == "Linux",
            "only the fixed little-endian Linux CPU fixture is supported")
    require(torch.__version__ == "2.10.0+cpu" and torch.version.cuda is None and np.__version__ == "2.3.5",
            "need pinned CPU Torch 2.10.0+cpu and NumPy 2.3.5")
    require(all(os.environ.get(name) == "1" for name in THREAD_VARS), "all specified BLAS thread envs must be 1")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    blobs = load_sources()
    with torch.inference_mode():
        engine, layout, inputs = r323_fixture(blobs)
        report = measure(engine, layout, inputs, blobs)
    report.update({"scope": "one synthetic FastH3 V2-style CPU attention call of R323 geometry; no weights, NPU, throughput or parity claims",
                   "source_baseline": BASE,
                   "source_pins": {LANE + name: {"git_blob": pin[0], "sha256": pin[1]} for name, pin in SOURCES.items()},
                   "cpu_environment": {"python": platform.python_version(), "machine": platform.machine(),
                                       "torch": str(torch.__version__), "numpy": np.__version__,
                                       "thread_env": {name: os.environ[name] for name in THREAD_VARS},
                                       "torch_threads": torch.get_num_threads(),
                                       "torch_interop_threads": torch.get_num_interop_threads()},
                   "plan": {"temp_budget_bytes": BUDGET, "gather_max_cells_by_mode": THRESHOLDS,
                            "stream_key_chunk": 1024, "query_chunk": 32,
                            "stream_note": "one key chunk per unit at 640/256 rows; no multi-chunk state comparison"},
                   "trace": "two untouched forwards per mode, then read-only trace replay of exact pinned source; outputs and full receipts match within each mode",
                   "case_limit": "historical 73,479 real 910A words (R323) not rerun or attributed; no vendor equivalence or tolerance authorized"})
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
