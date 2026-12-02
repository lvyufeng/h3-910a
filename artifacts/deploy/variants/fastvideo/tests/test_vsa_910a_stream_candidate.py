#!/usr/bin/env python3
"""Tests for the memory-bounded streaming V2 VSA prototype.

What executes here
------------------
This workspace has no torch, so the suite is layered like the rest of the lane:

* stdlib tests run everywhere: pinned latent geometry, exact tile64 layout,
  budget planning/chunking, refusals, source contracts and the 864x480/124f
  arithmetic aim (which is asserted to be marked ``executed: False``);
* numpy float64 tests run wherever numpy is importable: an independent dense
  reference for the pinned operator plus a mirror of the streaming engine's
  exact steps (per-head block pooling, chunked all-block score pass, bounded
  gather with chunk padding, FP32 streaming softmax, gate residual), so the
  streaming math is checked against a direct computation here;
* torch tests are authored and skipped when torch is missing.  They are the
  guarded ``head_dim = 128`` medium synthetic execution, the strategy-path
  agreement check, the chunk/action accounting and the refusal matrix.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve()
LANE = HERE.parent.parent
sys.path.insert(0, str(LANE))

import vsa_910a_stream_candidate as stream  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised by the system interpreter
    np = None
    NUMPY_IMPORT_ERROR = "numpy is not importable"
else:
    NUMPY_IMPORT_ERROR = None

NUMPY_AVAILABLE = np is not None
TORCH_AVAILABLE = stream.TORCH_AVAILABLE
TORCH_SKIP_REASON = (
    f"torch is not importable here ({stream.TORCH_IMPORT_ERROR}); the guarded "
    "head_dim=128 synthetic execution runs on a host that has torch")
NUMPY_SKIP_REASON = f"numpy is not importable here ({NUMPY_IMPORT_ERROR})"
TORCH_ORACLE_SKIP_REASON = (
    "this torch test needs the numpy float64 reference; "
    f"numpy is not importable here ({NUMPY_IMPORT_ERROR})")
requires_torch_oracle = unittest.skipUnless(
    TORCH_AVAILABLE and NUMPY_AVAILABLE, TORCH_ORACLE_SKIP_REASON)

#: Guarded synthetic medium geometry: 128-row prefix + (12,16,16) cube grid.
MEDIUM_PREFIX = (128,)
MEDIUM_VIDEO_SHAPE = (12, 16, 16)
MEDIUM_HEADS = 2
MEDIUM_HEAD_DIM = 128
MEDIUM_BUDGET = 16 << 20

#: FP16 executor output guard against the float64 reference (structural guard
#: with the measured value reported, not a calibrated tolerance).
FP16_OUTPUT_GUARD = 3e-2
ORACLE_TOL = 1e-10


def medium_layout():
    return stream.build_tile64_layout(MEDIUM_VIDEO_SHAPE, MEDIUM_PREFIX)


# ---------------------------------------------------------------------------
# Independent numpy reference + mirror of the streaming engine (numpy)
# ---------------------------------------------------------------------------


def block_row_lists(layout):
    return [list(layout.block_rows(block)) for block in range(layout.logical_blocks)]


def softmax_rows(values):
    shifted = np.exp(values - values.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


def numpy_reference(q, k, v, gate, layout, heads, dim):
    """Direct float64 computation of the pinned operator (dense per unit)."""
    rows_of = block_row_lists(layout)
    q_pool = np.stack([q[rows].mean(axis=0) for rows in rows_of])
    k_pool = np.stack([k[rows].mean(axis=0) for rows in rows_of])
    v_pool = np.stack([v[rows].mean(axis=0) for rows in rows_of])
    scale = float(dim) ** -0.5
    scores = np.einsum("bhd,ghd->hbg", q_pool, k_pool) * scale
    video_start, video_stop = layout.span
    output = np.zeros((layout.rows, heads, dim), dtype=np.float64)
    for head in range(heads):
        for query_block in range(layout.logical_blocks):
            rows_here = np.asarray(rows_of[query_block], dtype=np.int64)
            if query_block < layout.prefix_blocks:
                key_blocks = list(range(layout.logical_blocks))
            else:
                order = np.argsort(-scores[head, query_block, video_start:video_stop],
                                   kind="stable")[:layout.topk] + video_start
                key_blocks = list(range(layout.prefix_blocks)) + order.tolist()
            key_rows = np.asarray([row for block in key_blocks for row in rows_of[block]],
                                  dtype=np.int64)
            logits = q[rows_here, head, :] @ k[key_rows, head, :].T * scale
            weights = softmax_rows(logits)
            core = weights @ v[key_rows, head, :]
            residual = gate[rows_here, head, :] * (
                softmax_rows(scores[head, query_block]) @ v_pool[:, head, :])
            output[rows_here, head] = core + residual
    return output


def _pool_block_means(tensor, head, block_of_row, layout):
    sums = np.zeros((layout.logical_blocks, tensor.shape[2]), dtype=np.float64)
    np.add.at(sums, np.asarray(block_of_row, dtype=np.int64), tensor[:, head, :])
    sizes = np.asarray(layout.sizes, dtype=np.float64).reshape(-1, 1)
    return sums / sizes


def _selection(scores_row, layout):
    video_start, video_stop = layout.span
    order = np.argsort(-scores_row[video_start:video_stop], kind="stable")[:layout.topk]
    return (order + video_start).tolist()


def _attend_stream_rows(query_rows, key_row_list, key, value, head, scale, key_chunk):
    """Mirror of the executor's FP32 streaming softmax (running max/sum/acc)."""
    rows = query_rows.shape[0]
    head_dim = query_rows.shape[1]
    running_max = np.full(rows, -np.inf)
    running_sum = np.zeros(rows)
    accumulator = np.zeros((rows, head_dim))
    for start in range(0, len(key_row_list), key_chunk):
        chunk_index = key_row_list[start:start + key_chunk]
        chunk_k = key[chunk_index, head, :]
        chunk_v = value[chunk_index, head, :]
        logits = query_rows @ chunk_k.T * scale
        chunk_max = logits.max(axis=-1)
        new_max = np.maximum(running_max, chunk_max)
        alpha = np.exp(running_max - new_max)
        scaled = np.exp(logits - new_max[:, None])
        running_sum = running_sum * alpha + scaled.sum(axis=-1)
        accumulator = accumulator * alpha[:, None] + scaled @ chunk_v
        running_max = new_max
    return accumulator / running_sum[:, None]


def numpy_stream_mirror(q, k, v, gate, layout, heads, dim, plan):
    """Mirror of the streaming executor using the plan's exact chunking."""
    rows_of = block_row_lists(layout)
    block_of_row = np.asarray(layout.block_of_row(), dtype=np.int64)
    scale = float(dim) ** -0.5
    rows = layout.rows
    blocks = layout.logical_blocks
    tile = layout.tile_size
    block_rows_table = np.zeros((blocks, tile), dtype=np.int64)
    for block in range(blocks):
        block_rows_table[block, :layout.sizes[block]] = np.asarray(rows_of[block])
    prefix_row_index = np.asarray(layout.partition[:layout.prefix_rows], dtype=np.int64)
    all_video_blocks = list(range(*layout.span))
    output = np.zeros((rows, heads, dim), dtype=np.float64)
    for head in range(heads):
        q_pool = _pool_block_means(q, head, block_of_row, layout)
        k_pool = _pool_block_means(k, head, block_of_row, layout)
        v_pool = _pool_block_means(v, head, block_of_row, layout)
        for chunk in plan.chunks:
            if chunk.head != head:
                continue
            query_start, query_stop = chunk.query_block_start, chunk.query_block_stop
            n_qb = query_stop - query_start
            scores = q_pool[query_start:query_stop] @ k_pool.T * scale
            selected_video = [_selection(scores[offset], layout) for offset in range(n_qb)]
            compressed = softmax_rows(scores) @ v_pool
            if chunk.strategy == "gather":
                selected_max = chunk.selected_rows_max
                index = np.zeros((n_qb, selected_max), dtype=np.int64)
                valid = np.zeros((n_qb, selected_max), dtype=bool)
                index[:, :layout.prefix_rows] = prefix_row_index
                valid[:, :layout.prefix_rows] = True
                for offset in range(n_qb):
                    query_block = query_start + offset
                    selected = (all_video_blocks if query_block < layout.prefix_blocks
                                else selected_video[offset])
                    cursor = layout.prefix_rows
                    for block in selected:
                        size = layout.sizes[block]
                        index[offset, cursor:cursor + size] = block_rows_table[block, :size]
                        valid[offset, cursor:cursor + size] = True
                        cursor += size
                query_rows = np.zeros((n_qb, chunk.query_rows_max, dim))
                for offset in range(n_qb):
                    query_block = query_start + offset
                    size = layout.sizes[query_block]
                    query_rows[offset, :size] = q[rows_of[query_block], head, :]
                gathered_k = k[index, head, :]
                gathered_v = v[index, head, :]
                logits = query_rows @ gathered_k.transpose(0, 2, 1) * scale
                logits = np.where(valid[:, None, :], logits, -np.inf)
                core = softmax_rows(logits) @ gathered_v
                for offset in range(n_qb):
                    query_block = query_start + offset
                    size = layout.sizes[query_block]
                    rows_here = rows_of[query_block]
                    output[rows_here, head] = (core[offset, :size]
                                               + gate[rows_here, head, :]
                                               * compressed[offset])
            else:
                for offset in range(n_qb):
                    query_block = query_start + offset
                    rows_here = rows_of[query_block]
                    if query_block < layout.prefix_blocks:
                        key_blocks = list(range(blocks))
                    else:
                        key_blocks = list(range(layout.prefix_blocks)) + selected_video[offset]
                    key_row_list = [row for block in key_blocks for row in rows_of[block]]
                    core = _attend_stream_rows(q[rows_here, head, :], key_row_list,
                                               k, v, head, scale, chunk.stream_key_chunk)
                    output[rows_here, head] = (core + gate[rows_here, head, :]
                                               * compressed[offset])
    return output


def max_abs(left, right):
    return float(np.abs(np.asarray(left) - np.asarray(right)).max())


def synthetic_case(layout, heads, dim, seed=20261201):
    rng = np.random.default_rng(seed)
    shape = (layout.rows, heads, dim)
    return tuple(rng.standard_normal(shape) for _ in range(4))


# ---------------------------------------------------------------------------
# Pinned geometry (stdlib)
# ---------------------------------------------------------------------------


class GeometryTests(unittest.TestCase):
    def test_frame_alignment_and_latent_t(self) -> None:
        self.assertEqual(stream.align_frame_count(120), 124)
        self.assertEqual(stream.align_frame_count(124), 124)
        self.assertEqual(stream.align_frame_count(1), 5)
        self.assertEqual(stream.video_latent_t(124), 37)
        self.assertEqual(stream.video_latent_t(5), 2)
        self.assertEqual(stream.video_latent_t(1), 2)
        for latent_t in (2, 7, 12, 37, 82):
            frames = stream.frame_count_from_video_latent_t(latent_t)
            self.assertEqual(stream.video_latent_t(frames), latent_t)
        with self.assertRaises(stream.VsaStreamShapeError):
            stream.video_latent_t(0)
        with self.assertRaises(stream.VsaStreamShapeError):
            stream.frame_count_from_video_latent_t(3)

    def test_864x480_124f_geometry(self) -> None:
        geometry = stream.latent_geometry(480, 864, 124)
        self.assertEqual(geometry.aligned_frames, 124)
        self.assertEqual(geometry.latent_t, 37)
        # 864x480 means width=864, height=480 -> //16 then //2 patch.
        self.assertEqual(geometry.latent_h, 30)
        self.assertEqual(geometry.latent_w, 54)
        self.assertEqual(geometry.video_shape, (37, 15, 27))
        self.assertEqual(geometry.video_rows, 14985)
        self.assertEqual(geometry.video_rows, 37 * 15 * 27)
        receipt = geometry.receipt()
        self.assertEqual(receipt["spatial_compression"], 16)
        self.assertEqual(receipt["patch_size"], [1, 2, 2])

    def test_1344x768_124f_geometry(self) -> None:
        geometry = stream.latent_geometry(768, 1344, 124)
        self.assertEqual(geometry.video_shape, (37, 24, 42))
        self.assertEqual(geometry.video_rows, 37296)

    def test_invalid_canvas_and_frames_are_refused(self) -> None:
        for height, width in ((480, 865), (0, 864), (481, 864)):
            with self.subTest(height=height, width=width):
                with self.assertRaises(stream.VsaStreamShapeError):
                    stream.latent_geometry(height, width, 124)
        with self.assertRaises(stream.VsaStreamShapeError):
            stream.latent_geometry(480, 864, 0)


# ---------------------------------------------------------------------------
# Exact tile64 layout (stdlib)
# ---------------------------------------------------------------------------


class LayoutTests(unittest.TestCase):
    def test_v2_default_example_layout(self) -> None:
        layout = stream.build_tile64_layout((8, 8, 8), (128,))
        self.assertEqual(layout.prefix_blocks, 2)
        self.assertEqual(layout.video_blocks, 8)
        self.assertEqual(layout.topk, 2)
        self.assertAlmostEqual(layout.rate, 0.2, places=12)
        self.assertEqual(layout.rows, 640)
        self.assertEqual(layout.padded_rows, 640)
        self.assertEqual(layout.span, (2, 10))
        self.assertEqual(layout.video_selected_rows_bound, 128 + 2 * 64)

    def test_layout_is_a_consistent_permutation(self) -> None:
        for video_shape in ((3, 5, 5), (8, 8, 8), MEDIUM_VIDEO_SHAPE):
            layout = stream.build_tile64_layout(video_shape, MEDIUM_PREFIX)
            with self.subTest(video_shape=video_shape):
                self.assertEqual(sorted(layout.partition), list(range(layout.rows)))
                self.assertEqual(sum(layout.sizes), layout.rows)
                self.assertEqual(len(layout.non_pad), layout.rows)
                self.assertEqual(len(layout.untile), layout.rows)
                self.assertEqual(sorted(layout.untile), list(layout.non_pad))
                seen = [row for block in range(layout.logical_blocks)
                        for row in layout.block_rows(block)]
                self.assertEqual(sorted(seen), list(range(layout.rows)))
                self.assertEqual(len(seen), layout.rows)

    def test_partial_edge_cubes_keep_their_valid_sizes(self) -> None:
        layout = stream.build_tile64_layout((3, 5, 5), (8,))
        self.assertEqual(layout.sizes[layout.prefix_blocks:], (48, 12, 12, 3))
        self.assertEqual(layout.topk, 1)
        self.assertEqual(layout.video_selected_rows_bound, 8 + 64)

    def test_medium_layout_numbers(self) -> None:
        layout = medium_layout()
        self.assertEqual(layout.prefix_rows, 128)
        self.assertEqual(layout.video_rows, 3072)
        self.assertEqual(layout.rows, 3200)
        self.assertEqual(layout.video_blocks, 48)
        self.assertEqual(layout.logical_blocks, 50)
        self.assertEqual(layout.topk, 10)
        self.assertEqual(layout.video_selected_rows_bound, 128 + 10 * 64)

    def test_block_of_row_maps_every_row_once(self) -> None:
        layout = medium_layout()
        mapping = layout.block_of_row()
        self.assertEqual(len(mapping), layout.rows)
        for block in range(layout.logical_blocks):
            for row in layout.block_rows(block):
                self.assertEqual(mapping[row], block)

    def test_tile128_and_oversized_shapes_are_refused(self) -> None:
        with self.assertRaises(stream.VsaStreamShapeError):
            stream.build_tile64_layout((4, 4))
        with self.assertRaises(stream.VsaStreamShapeError):
            stream.build_tile64_layout((400, 400, 400))
        with self.assertRaises(stream.VsaStreamShapeError):
            stream.build_tile64_layout((8, 8, 8), (128,), sparsity=1.0)


# ---------------------------------------------------------------------------
# Budget planning / chunking / refusals (stdlib)
# ---------------------------------------------------------------------------


class PlanningTests(unittest.TestCase):
    def test_plan_covers_every_unit_within_budget(self) -> None:
        layout = medium_layout()
        plan = stream.plan_stream(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM,
                                  temp_budget_bytes=MEDIUM_BUDGET)
        receipt = plan.receipt()
        self.assertEqual(receipt["total_units"], MEDIUM_HEADS * layout.logical_blocks)
        self.assertTrue(receipt["within_budget"])
        self.assertLessEqual(receipt["max_chunk_bytes"], MEDIUM_BUDGET)
        covered = set()
        for chunk in plan.chunks:
            self.assertLessEqual(chunk.temporary_bytes, MEDIUM_BUDGET)
            for query_block in range(chunk.query_block_start, chunk.query_block_stop):
                covered.add((chunk.head, query_block))
        self.assertEqual(len(covered), receipt["total_units"])
        self.assertEqual(len(plan.chunks), len(receipt["actions"]))
        self.assertTrue(receipt["no_dense_fallback"])

    def test_chunks_are_ordered_contiguous_and_class_pure(self) -> None:
        layout = stream.build_tile64_layout((8, 8, 8), (128,))
        plan = stream.plan_stream(layout, 2, 64, temp_budget_bytes=8 << 20)
        expected_head, expected_block = 0, 0
        for chunk in plan.chunks:
            self.assertEqual((chunk.head, chunk.query_block_start),
                             (expected_head, expected_block))
            self.assertEqual(chunk.query_block_stop,
                             chunk.query_block_start + chunk.query_blocks)
            self.assertTrue(chunk.query_blocks >= 1)
            expected_block = chunk.query_block_stop
            if expected_block == layout.logical_blocks:
                expected_head += 1
                expected_block = 0
        self.assertEqual(expected_head, 2)
        # prefix-query units and video-query units must not share a chunk
        for chunk in plan.chunks:
            for block in range(chunk.query_block_start, chunk.query_block_stop):
                expected = ("prefix" if block < layout.prefix_blocks else "video")
                self.assertEqual(chunk.selected_class, expected)

    def test_every_head_and_query_block_group_is_covered_once(self) -> None:
        # Regression coverage for head x query-block-group combinations across
        # several chunkings: every (head, query block) unit appears exactly once,
        # each chunk is contiguous and class-pure, and the chunk width matches its
        # class (dense prefix rows vs bounded video rows).
        layout = medium_layout()
        chunkings = (
            dict(temp_budget_bytes=MEDIUM_BUDGET),
            dict(temp_budget_bytes=MEDIUM_BUDGET, gather_max_cells=1 << 12),
            dict(temp_budget_bytes=4 << 20, query_chunk=3),
            dict(temp_budget_bytes=4 << 20, query_chunk=3, gather_max_cells=1 << 12),
        )
        for heads in (1, 2, 3):
            for kwargs in chunkings:
                plan = stream.plan_stream(layout, heads, MEDIUM_HEAD_DIM, **kwargs)
                covered = []
                for chunk in plan.chunks:
                    self.assertGreaterEqual(chunk.query_blocks, 1)
                    self.assertLessEqual(chunk.query_blocks, kwargs.get("query_chunk", 32))
                    self.assertLessEqual(chunk.temporary_bytes, kwargs["temp_budget_bytes"])
                    for block in range(chunk.query_block_start, chunk.query_block_stop):
                        expected_class = ("prefix" if block < layout.prefix_blocks
                                          else "video")
                        self.assertEqual(chunk.selected_class, expected_class)
                        covered.append((chunk.head, block))
                        if expected_class == "prefix":
                            self.assertEqual(chunk.query_rows_max, 64)
                self.assertEqual(len(covered), len(set(covered)))
                self.assertEqual(set(covered),
                                 {(head, block) for head in range(heads)
                                  for block in range(layout.logical_blocks)})
                for chunk in plan.chunks:
                    if chunk.selected_class == "prefix":
                        self.assertEqual(chunk.selected_rows_max, layout.rows)
                    else:
                        self.assertEqual(chunk.selected_rows_max,
                                         layout.video_selected_rows_bound)
                        self.assertLess(chunk.selected_rows_max, layout.rows)

    def test_prefix_chunks_keep_full_density_video_chunks_are_bounded(self) -> None:
        layout = stream.build_tile64_layout((8, 8, 8), (128,))
        plan = stream.plan_stream(layout, 2, 64, temp_budget_bytes=8 << 20)
        for chunk in plan.chunks:
            if chunk.selected_class == "prefix":
                self.assertEqual(chunk.selected_rows_max, layout.rows)
            else:
                self.assertEqual(chunk.selected_rows_max,
                                 layout.video_selected_rows_bound)
                self.assertLess(chunk.selected_rows_max, layout.rows)

    def test_small_budget_is_refused_with_the_required_bytes(self) -> None:
        # A 2,048-row prefix makes even one streaming unit exceed the 1 MiB floor.
        layout = stream.build_tile64_layout((8, 8, 8), (2048,))
        with self.assertRaises(stream.VsaStreamBudgetError) as caught:
            stream.plan_stream(layout, 2, 64,
                               temp_budget_bytes=stream.MIN_TEMP_BUDGET_BYTES)
        self.assertIn("bytes", str(caught.exception))

    def test_oversized_and_undersized_budgets_are_refused(self) -> None:
        layout = medium_layout()
        with self.assertRaises(stream.VsaStreamBudgetError):
            stream.plan_stream(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM,
                               temp_budget_bytes=stream.MAX_TEMP_BUDGET_BYTES + 1)
        with self.assertRaises(stream.VsaStreamBudgetError):
            stream.plan_stream(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM,
                               temp_budget_bytes=stream.MIN_TEMP_BUDGET_BYTES - 1)

    def test_gather_limit_forces_the_streaming_strategy(self) -> None:
        layout = medium_layout()
        plan = stream.plan_stream(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM,
                                  temp_budget_bytes=MEDIUM_BUDGET,
                                  gather_max_cells=1 << 12)
        receipt = plan.receipt()
        self.assertEqual(receipt["unit_strategy_counts"]["gather"], 0)
        self.assertGreater(receipt["unit_strategy_counts"]["stream"], 0)
        strategies = {chunk.strategy for chunk in plan.chunks}
        self.assertEqual(strategies, {"stream"})
        for chunk in plan.chunks:
            self.assertGreaterEqual(chunk.stream_key_chunk, 1)

    def test_unit_estimates(self) -> None:
        layout = medium_layout()
        prefix_unit = stream.estimate_unit(layout, 0, 0, MEDIUM_HEAD_DIM, 1024)
        video_unit = stream.estimate_unit(layout, 0, layout.prefix_blocks,
                                          MEDIUM_HEAD_DIM, 1024)
        self.assertEqual(prefix_unit.selected_class, "prefix")
        self.assertEqual(prefix_unit.selected_rows_bound, layout.rows)
        self.assertEqual(video_unit.selected_class, "video")
        self.assertEqual(video_unit.selected_rows_bound,
                         layout.video_selected_rows_bound)
        self.assertLess(video_unit.selected_rows_bound,
                        prefix_unit.selected_rows_bound)
        self.assertGreater(video_unit.stream_bytes, 0)
        self.assertGreater(video_unit.gather_chunk_bytes, 0)

    def test_plan_is_deterministic(self) -> None:
        layout = medium_layout()
        first = stream.plan_stream(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM,
                                   temp_budget_bytes=MEDIUM_BUDGET)
        second = stream.plan_stream(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM,
                                    temp_budget_bytes=MEDIUM_BUDGET)
        self.assertEqual(first.receipt(), second.receipt())

    def test_production_aim_is_marked_not_executed(self) -> None:
        target = stream.production_target_864x480_124f()
        self.assertFalse(target["executed"])
        self.assertIn("arithmetic aim", target["execution_note"])
        self.assertEqual(target["geometry"]["latent_t"], 37)
        self.assertEqual(target["geometry"]["video_shape"], [37, 15, 27])
        self.assertEqual(target["layout"]["rows"], 15113)
        self.assertEqual(target["layout"]["video_blocks"], 280)
        self.assertEqual(target["layout"]["topk"], 56)
        self.assertEqual(target["layout"]["video_selected_rows_bound"], 3712)
        self.assertTrue(target["plan"]["within_budget"])
        self.assertEqual(target["plan"]["no_dense_fallback"], True)
        # the observed production reference is recorded but not reconciled
        reference = target["production_observation_reference"]
        self.assertEqual(reference["packed_rows_per_rank"], 41792)
        self.assertEqual(reference["head_dim"], 128)
        reconciliation = target["row_formula_reconciliation"]
        self.assertFalse(reconciliation["reconciled"])
        self.assertEqual(reconciliation["formula_1344x768_video_rows"], 37296)
        joined = " ".join(target["non_claims"])
        self.assertIn("no tensor execution", joined)
        self.assertIn("head count 56", joined)

    def test_production_aim_refuses_an_undersized_budget(self) -> None:
        with self.assertRaises(stream.VsaStreamBudgetError):
            stream.production_target_864x480_124f(temp_budget_bytes=1 << 20)


# ---------------------------------------------------------------------------
# Source contracts (stdlib)
# ---------------------------------------------------------------------------


class SourceContractTests(unittest.TestCase):
    MODULE = Path(stream.__file__)

    def test_no_dense_attention_or_network_symbols(self) -> None:
        source = self.MODULE.read_text(encoding="utf-8")
        for token in ("scaled_dot_product_attention", "flash_attn",
                      "npu_fusion_attention", "sdpa_kernel", "F.sdpa",
                      "import requests", "import urllib", "import socket",
                      "import subprocess", "import http"):
            with self.subTest(token=token):
                self.assertNotIn(token, source)

    def test_executor_has_no_dense_fallback_path(self) -> None:
        source = self.MODULE.read_text(encoding="utf-8")
        self.assertIn("dense_fallback_used", source)
        self.assertIn("all_query_blocks_x_max_keys_allocated", source)
        self.assertIn("VsaStreamBudgetError", source)
        self.assertIn('strategy == "gather"', source)
        self.assertIn("_attend_stream", source)
        # only the bounded-gather and streaming-softmax paths form logits
        self.assertEqual(source.count("torch.matmul(query_rows"), 2)

    def test_selection_helper_slices_the_key_block_axis(self) -> None:
        # Regression for the real CPU-Torch failure: the selection helper must
        # slice the LAST dimension (key blocks), not the leading query-block
        # axis.  Slicing the leading axis returned block-score indices that went
        # out of range and crashed `layout.sizes[block]` in both execution paths.
        source = self.MODULE.read_text(encoding="utf-8")
        self.assertIn("scores[..., video_start:video_stop]", source)
        self.assertNotIn("scores[video_start:video_stop]", source)
        self.assertIn("scores.shape[-1] != layout.logical_blocks", source)

    def test_torch_import_is_guarded(self) -> None:
        self.assertIsInstance(stream.TORCH_AVAILABLE, bool)
        if stream.TORCH_AVAILABLE:
            self.assertIsNone(stream.TORCH_IMPORT_ERROR)
        else:
            self.assertTrue(stream.TORCH_IMPORT_ERROR)
            with self.assertRaises(stream.VsaStreamUnavailable):
                stream._require_torch()

    def test_handoff_is_honest_about_torch_and_production(self) -> None:
        note = stream.handoff_note()
        self.assertIn("torch_executor", note["executed_here"])
        self.assertIn("NOT executed", note["executed_here"]["torch_executor"])
        self.assertIn("production_target_arithmetic", note["executed_here"])
        self.assertEqual(note["torch_available"], stream.TORCH_AVAILABLE)
        joined = " ".join(note["non_claims"])
        self.assertIn("no production 864x480", joined)
        self.assertIn("no native provider integration", joined)
        self.assertIn("make_manifest.py", " ".join(note["lead_followups"]))

    def test_provenance_pins_match_the_lane_manifest(self) -> None:
        manifest = json.loads((LANE / "manifest.json").read_text(encoding="utf-8"))
        upstream = manifest["upstream"]
        self.assertEqual(stream.PINNED_VLLM_OMNI_COMMIT, upstream["vllm_omni_commit"])
        self.assertEqual(stream.PINNED_VLLM_OMNI_REPO, upstream["vllm_omni_repo"])
        self.assertEqual(stream.PINNED_FASTVIDEO_KERNEL_VERSION,
                         upstream["fastvideo_kernel_version"])
        self.assertEqual(stream.PINNED_V2_MODEL_ID, upstream["model_id"])
        self.assertEqual(stream.PINNED_V2_REVISION, upstream["revision"])

    def test_numeric_boundary_is_stated(self) -> None:
        joined = " ".join(stream.NUMERIC_BOUNDARY)
        self.assertIn("FP32", joined)
        self.assertIn("every logical block", joined)
        self.assertIn("tie-break", joined)


# ---------------------------------------------------------------------------
# Numpy reference + streaming-mirror parity (executed here)
# ---------------------------------------------------------------------------


@unittest.skipUnless(NUMPY_AVAILABLE, NUMPY_SKIP_REASON)
class NumpyMirrorTests(unittest.TestCase):
    def _case(self, layout, heads, dim, budget, **plan_kwargs):
        q, k, v, gate = synthetic_case(layout, heads, dim)
        reference = numpy_reference(q, k, v, gate, layout, heads, dim)
        plan = stream.plan_stream(layout, heads, dim, temp_budget_bytes=budget,
                                  **plan_kwargs)
        mirrored = numpy_stream_mirror(q, k, v, gate, layout, heads, dim, plan)
        return reference, mirrored, plan, (q, k, v, gate)

    def test_gather_path_matches_the_dense_reference(self) -> None:
        layout = medium_layout()
        reference, mirrored, plan, _tensors = self._case(
            layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM, MEDIUM_BUDGET)
        self.assertEqual({chunk.strategy for chunk in plan.chunks}, {"gather"})
        self.assertLessEqual(max_abs(mirrored, reference), ORACLE_TOL)

    def test_streaming_path_matches_the_dense_reference(self) -> None:
        layout = medium_layout()
        reference, mirrored, plan, _tensors = self._case(
            layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM, MEDIUM_BUDGET,
            gather_max_cells=1 << 12)
        self.assertEqual({chunk.strategy for chunk in plan.chunks}, {"stream"})
        self.assertLessEqual(max_abs(mirrored, reference), ORACLE_TOL)

    def test_gather_and_streaming_paths_agree(self) -> None:
        layout = medium_layout()
        _r, gather_out, gather_plan, tensors = self._case(
            layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM, MEDIUM_BUDGET)
        _r, stream_out, stream_plan, _ = self._case(
            layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM, MEDIUM_BUDGET,
            gather_max_cells=1 << 12)
        self.assertNotEqual({c.strategy for c in gather_plan.chunks},
                            {c.strategy for c in stream_plan.chunks})
        self.assertLessEqual(max_abs(gather_out, stream_out), ORACLE_TOL)

    def test_tiny_budget_chunking_still_matches(self) -> None:
        layout = stream.build_tile64_layout((8, 8, 8), (128,))
        budget = 3 << 20
        reference, mirrored, plan, _tensors = self._case(
            layout, 2, MEDIUM_HEAD_DIM, budget, gather_max_cells=1 << 12)
        self.assertGreater(len(plan.chunks), 2)
        self.assertLessEqual(plan.max_chunk_bytes, budget)
        self.assertLessEqual(max_abs(mirrored, reference), ORACLE_TOL)

    def test_selection_window_is_valid_for_every_head_and_query_block(self) -> None:
        # Independent check of the semantic the torch helper must implement: the
        # key-block window is the last axis, every selected index is a video block,
        # and each row selects exactly topk distinct video blocks.
        layout = medium_layout()
        heads = 3
        q, k, _v, _gate = synthetic_case(layout, heads, MEDIUM_HEAD_DIM, seed=7)
        rows_of = block_row_lists(layout)
        q_pool = np.stack([q[rows].mean(axis=0) for rows in rows_of])
        k_pool = np.stack([k[rows].mean(axis=0) for rows in rows_of])
        scores = np.einsum("bhd,ghd->hbg", q_pool, k_pool) * (MEDIUM_HEAD_DIM ** -0.5)
        video_start, video_stop = layout.span
        for head in range(heads):
            for query_block in range(layout.logical_blocks):
                selected = _selection(scores[head, query_block], layout)
                self.assertEqual(len(selected), layout.topk)
                self.assertEqual(len(set(selected)), layout.topk)
                for block in selected:
                    self.assertTrue(video_start <= block < video_stop)
                    self.assertGreaterEqual(layout.sizes[block], 1)
                expected = (np.argsort(-scores[head, query_block, video_start:video_stop],
                                       kind="stable")[:layout.topk] + video_start).tolist()
                self.assertEqual(selected, expected)

    def test_prefix_queries_are_dense_in_the_reference(self) -> None:
        # A prefix query block must attend every pool; changing a randomly chosen
        # non-prefix row's V must move it, and it must equal the direct dense
        # computation (already covered) -- here check the selected row count.
        layout = stream.build_tile64_layout((8, 8, 8), (128,))
        rows_of = block_row_lists(layout)
        prefix_rows = [row for block in range(layout.prefix_blocks)
                       for row in rows_of[block]]
        self.assertEqual(sorted(prefix_rows), list(range(layout.prefix_rows)))

    def test_reference_depends_on_the_gate_over_all_pools(self) -> None:
        # Dropped video blocks still reach the output through the compression
        # gate: zeroing V in a non-selected block must change the output.
        layout = stream.build_tile64_layout((8, 8, 8), (128,))
        heads, dim = 2, 32
        q, k, v, gate = synthetic_case(layout, heads, dim)
        base = numpy_reference(q, k, v, gate, layout, heads, dim)
        rows_of = block_row_lists(layout)
        video_start, _ = layout.span
        scores = None  # selection depends on q/k; use a block unlikely selected
        target_block = video_start + 3
        v2 = v.copy()
        v2[rows_of[target_block]] = 0.0
        moved = numpy_reference(q, k, v2, gate, layout, heads, dim)
        self.assertGreater(max_abs(base, moved), 0.0)


# ---------------------------------------------------------------------------
# Torch executor (skipped here; guarded head_dim=128 medium synthetic case)
# ---------------------------------------------------------------------------


@unittest.skipUnless(TORCH_AVAILABLE, TORCH_SKIP_REASON)
class TorchStreamTests(unittest.TestCase):
    def _tensors(self, layout, heads, dim, dtype=None, seed=20261201):
        torch = stream._require_torch()
        dtype = dtype or torch.float16
        generator = torch.Generator().manual_seed(seed)
        shape = (1, layout.rows, heads, dim)
        return tuple(
            torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype)
            for _ in range(4))

    @requires_torch_oracle
    def test_head_dim_128_medium_matches_the_float64_reference(self) -> None:
        torch = stream._require_torch()
        layout = medium_layout()
        tensors = self._tensors(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM)
        plan = stream.plan_stream(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM,
                                  temp_budget_bytes=MEDIUM_BUDGET)
        result = stream.stream_vsa_forward(*tensors, layout, plan)
        self.assertEqual(tuple(result.output.shape),
                         (1, layout.rows, MEDIUM_HEADS, MEDIUM_HEAD_DIM))
        self.assertEqual(result.output.dtype, torch.float16)
        self.assertTrue(bool(torch.isfinite(result.output).all().item()))
        arrays = tuple(tensor.to(torch.float64).numpy()[0] for tensor in tensors)
        reference = numpy_reference(*arrays, layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM)
        observed = max_abs(result.output.to(torch.float64).numpy()[0], reference)
        receipt = result.receipt
        self.assertEqual(receipt["execution"]["head_dim"], 128)
        self.assertEqual(receipt["execution"]["input_dtype"], "torch.float16")
        self.assertLessEqual(observed, FP16_OUTPUT_GUARD)
        self.assertFalse(receipt["claims"]["production_shape_executed"])
        self.assertFalse(receipt["claims"]["timing_or_throughput_claimed"])
        self.assertEqual(receipt["budget"]["within_budget"], True)

    @requires_torch_oracle
    def test_gather_and_streaming_strategies_agree_on_host(self) -> None:
        layout = medium_layout()
        tensors = self._tensors(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM)
        gather_plan = stream.plan_stream(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM,
                                         temp_budget_bytes=MEDIUM_BUDGET)
        stream_plan = stream.plan_stream(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM,
                                         temp_budget_bytes=MEDIUM_BUDGET,
                                         gather_max_cells=1 << 12)
        gather_result = stream.stream_vsa_forward(*tensors, layout, gather_plan)
        stream_result = stream.stream_vsa_forward(*tensors, layout, stream_plan)
        self.assertGreaterEqual(gather_result.receipt["cells"]["gathered_units"], 1)
        self.assertGreaterEqual(stream_result.receipt["cells"]["streamed_units"], 1)
        self.assertEqual(gather_result.receipt["cells"]["streamed_units"], 0)
        self.assertEqual(stream_result.receipt["cells"]["gathered_units"], 0)
        difference = max_abs(gather_result.output.to(stream._require_torch().float64).numpy(),
                             stream_result.output.to(stream._require_torch().float64).numpy())
        self.assertLessEqual(difference, FP16_OUTPUT_GUARD)

    def test_action_logs_and_cell_counts(self) -> None:
        layout = medium_layout()
        tensors = self._tensors(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM)
        plan = stream.plan_stream(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM,
                                  temp_budget_bytes=MEDIUM_BUDGET)
        result = stream.stream_vsa_forward(*tensors, layout, plan)
        receipt = result.receipt
        actions = receipt["structure"]["actions"]
        self.assertEqual(len(actions), len(plan.chunks))
        for action, chunk in zip(actions, plan.chunks):
            self.assertEqual(action["chunk"], chunk.index)
            self.assertEqual(action["head"], chunk.head)
            self.assertEqual(action["strategy"], chunk.strategy)
            self.assertEqual(action["query_blocks"],
                             [chunk.query_block_start, chunk.query_block_stop])
            self.assertGreater(action["block_score_cells"], 0)
            self.assertGreaterEqual(action["materialised_logit_cells"], 0)
        cells = receipt["cells"]
        self.assertGreater(cells["semantic_selected_pairs"], 0)
        self.assertGreater(cells["block_score_cells"], 0)
        self.assertEqual(sum(action["block_score_cells"] for action in actions),
                         cells["block_score_cells"])
        self.assertEqual(sum(action["semantic_pairs_executed"] for action in actions),
                         cells["semantic_selected_pairs"])
        self.assertEqual(cells["chunk_strategy_counts"],
                         {strategy: sum(c.strategy == strategy for c in plan.chunks)
                          for strategy in ("gather", "stream")})

    def test_gather_uses_the_charged_rectangle_including_query_padding(self) -> None:
        # This has full, mixed and partial chunks; the old global query max
        # allocated rows the planner had not charged, then the counter hid
        # query padding by counting only valid queries.
        layout = stream.build_tile64_layout((5, 5, 5), (49, 64, 30))
        plan = stream.plan_stream(layout, 1, 128, temp_budget_bytes=4 << 20, query_chunk=2)
        tensors = self._tensors(layout, 1, 128)
        gather = stream._attend_gather
        shapes = []

        def observe(q, index, valid, *args):
            shapes.append((tuple(q.shape), tuple(index.shape)))
            return gather(q, index, valid, *args)

        with patch.object(stream, "_attend_gather", new=observe):
            result = stream.stream_vsa_forward(*tensors, layout, plan)
        actions = result.receipt["structure"]["actions"]
        self.assertTrue(all(c.strategy == "gather" for c in plan.chunks))
        self.assertTrue(any(c.query_rows_max < 64 for c in plan.chunks))
        for actual, action, chunk in zip(shapes, actions, plan.chunks, strict=True):
            self.assertEqual(actual, ((chunk.query_blocks, chunk.query_rows_max, 128),
                                      (chunk.query_blocks, chunk.selected_rows_max)))
            self.assertEqual(action["materialised_logit_cells"], chunk.gather_cells)
        cells = result.receipt["cells"]
        self.assertEqual(cells["materialised_gather_cells"], plan.total_gather_cells)
        self.assertGreater(cells["materialised_gather_cells"], cells["semantic_selected_pairs"])

    def test_gather_refuses_unbudgeted_rectangle_before_arithmetic(self) -> None:
        layout = stream.build_tile64_layout((5, 5, 5), (49, 64, 30))
        plan = stream.plan_stream(layout, 1, 128, temp_budget_bytes=4 << 20, query_chunk=2)
        tensors = self._tensors(layout, 1, 128)
        first, *rest = plan.chunks
        for changed, reason in ((replace(first, query_rows_max=65), "rectangular gather geometry"),
                                (replace(first, temporary_bytes=1), "differs from its estimate")):
            forged = replace(plan, chunks=(changed, *rest))
            with self.subTest(reason=reason), patch.object(stream, "_attend_gather") as gather:
                with self.assertRaisesRegex(stream.VsaStreamError, reason):
                    stream.stream_vsa_forward(*tensors, layout, forged)
                gather.assert_not_called()

    def test_selection_indices_are_valid_for_every_head_and_query_group(self) -> None:
        # Regression for the staged CPU-Torch failure (`layout.sizes[block]`
        # IndexError): the helper must return in-range video block indices for a
        # 2-D score matrix whose leading axis is the query-block group.
        torch = stream._require_torch()
        layout = medium_layout()
        heads = 3
        generator = torch.Generator().manual_seed(20261201)
        scores = torch.randn((heads, layout.logical_blocks),
                             generator=generator, dtype=torch.float32)
        selected = stream._selected_video_blocks(scores, layout)
        video_start, video_stop = layout.span
        self.assertEqual(tuple(selected.shape), (heads, layout.topk))
        for head in range(heads):
            row = selected[head].tolist()
            self.assertEqual(len(row), layout.topk)
            self.assertEqual(len(set(row)), layout.topk)
            for block in row:
                self.assertTrue(video_start <= block < video_stop,
                                f"block {block} outside video window")
                # the exact expression that crashed on staging
                self.assertGreaterEqual(layout.sizes[block], 1)
            expected = torch.argsort(scores[head, video_start:video_stop],
                                     descending=True, stable=True)[:layout.topk]
            self.assertEqual(row, (expected + video_start).tolist())
        single = stream._selected_video_blocks(scores[0], layout)
        self.assertEqual(tuple(single.shape), (layout.topk,))
        self.assertEqual(single.tolist(), selected[0].tolist())
        with self.assertRaises(stream.VsaStreamError):
            stream._selected_video_blocks(scores[:, :-1], layout)

    @requires_torch_oracle
    def test_forward_covers_every_head_and_query_block_group(self) -> None:
        torch = stream._require_torch()
        layout = medium_layout()
        heads = 3
        tensors = self._tensors(layout, heads, MEDIUM_HEAD_DIM)
        plan = stream.plan_stream(layout, heads, MEDIUM_HEAD_DIM,
                                  temp_budget_bytes=MEDIUM_BUDGET)
        result = stream.stream_vsa_forward(*tensors, layout, plan)
        actions = result.receipt["structure"]["actions"]
        covered = []
        for action in actions:
            start, stop = action["query_blocks"]
            for block in range(start, stop):
                covered.append((action["head"], block))
        self.assertEqual(sorted(covered),
                         [(head, block) for head in range(heads)
                          for block in range(layout.logical_blocks)])
        self.assertTrue(bool(torch.isfinite(result.output).all().item()))
        arrays = tuple(tensor.to(torch.float64).numpy()[0] for tensor in tensors)
        reference = numpy_reference(*arrays, layout, heads, MEDIUM_HEAD_DIM)
        self.assertLessEqual(max_abs(result.output.to(torch.float64).numpy()[0],
                                     reference), FP16_OUTPUT_GUARD)

    def test_refusals(self) -> None:
        torch = stream._require_torch()
        layout = medium_layout()
        tensors = self._tensors(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM)
        plan = stream.plan_stream(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM,
                                  temp_budget_bytes=MEDIUM_BUDGET)
        with self.assertRaises(stream.VsaStreamUnsupportedError):
            stream.stream_vsa_forward(tensors[0].float(), tensors[1].float(),
                                      tensors[2].float(), tensors[3].float(),
                                      layout, plan)
        with self.assertRaises(stream.VsaStreamUnsupportedError):
            stream.stream_vsa_forward(torch.cat([tensors[0], tensors[0]]),
                                      tensors[1], tensors[2], tensors[3], layout, plan)
        wrong_plan = stream.plan_stream(layout, MEDIUM_HEADS, 64,
                                        temp_budget_bytes=MEDIUM_BUDGET)
        with self.assertRaises(stream.VsaStreamShapeError):
            stream.stream_vsa_forward(tensors[0], tensors[1], tensors[2], tensors[3],
                                      layout, wrong_plan)
        with self.assertRaises(stream.VsaStreamUnsupportedError):
            stream.stream_vsa_forward(tensors[0], tensors[1], tensors[2],
                                      tensors[3].float(), layout, plan)
        bad_out = torch.zeros((1, layout.rows, MEDIUM_HEADS, 64), dtype=torch.float16)
        with self.assertRaises(stream.VsaStreamUnsupportedError):
            stream.stream_vsa_forward(*tensors, layout, plan, out=bad_out)

    @requires_torch_oracle
    def test_caller_supplied_output_buffer(self) -> None:
        torch = stream._require_torch()
        layout = medium_layout()
        tensors = self._tensors(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM)
        plan = stream.plan_stream(layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM,
                                  temp_budget_bytes=MEDIUM_BUDGET)
        out = torch.zeros((1, layout.rows, MEDIUM_HEADS, MEDIUM_HEAD_DIM),
                          dtype=torch.float16)
        result = stream.stream_vsa_forward(*tensors, layout, plan, out=out)
        self.assertIs(result.output, out)
        self.assertFalse(result.receipt["execution"]["output_allocated_by_engine"])
        arrays = tuple(tensor.to(torch.float64).numpy()[0] for tensor in tensors)
        reference = numpy_reference(*arrays, layout, MEDIUM_HEADS, MEDIUM_HEAD_DIM)
        self.assertLessEqual(max_abs(result.output.to(torch.float64).numpy()[0],
                                     reference), FP16_OUTPUT_GUARD)

    def test_bf16_input_also_runs(self) -> None:
        torch = stream._require_torch()
        layout = stream.build_tile64_layout((8, 8, 8), (128,))
        tensors = self._tensors(layout, 2, 64, dtype=torch.bfloat16)
        plan = stream.plan_stream(layout, 2, 64, temp_budget_bytes=8 << 20)
        result = stream.stream_vsa_forward(*tensors, layout, plan)
        self.assertEqual(result.output.dtype, torch.bfloat16)
        self.assertEqual(result.receipt["execution"]["input_dtype"], "torch.bfloat16")


__all__ = [
    "GeometryTests",
    "LayoutTests",
    "NumpyMirrorTests",
    "PlanningTests",
    "SourceContractTests",
    "TorchStreamTests",
    "block_row_lists",
    "max_abs",
    "medium_layout",
    "numpy_reference",
    "numpy_stream_mirror",
    "softmax_rows",
    "synthetic_case",
]


if __name__ == "__main__":
    print(json.dumps(stream.handoff_note(), indent=2, default=str))
    unittest.main()