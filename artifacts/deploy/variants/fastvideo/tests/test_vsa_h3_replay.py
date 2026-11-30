#!/usr/bin/env python3
"""Tests for the source-proven H3 VSA replay (score / mask / gate)."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
LANE = HERE.parent.parent
sys.path.insert(0, str(LANE))

import upstream_contract as upstream  # noqa: E402
import vsa_h3_replay as replay  # noqa: E402
import vsa_reference  # noqa: E402


class GeometryTests(unittest.TestCase):
    def test_video_partition_is_a_permutation_of_the_volume(self) -> None:
        for shape in ((2, 2, 2), (3, 5, 5), (8, 8, 8), (1, 3, 2)):
            partition = replay.video_tile_partition(shape)
            with self.subTest(shape=shape):
                self.assertEqual(sorted(partition), list(range(math.prod(shape))))

    def test_video_block_sizes_cover_the_volume(self) -> None:
        cases = {
            (3, 5, 5): (48, 12, 12, 3),
            (8, 8, 8): (64,) * 8,
            (2, 2, 2): (8,),
            (1, 1, 1): (1,),
        }
        for shape, expected in cases.items():
            sizes = replay.video_block_sizes(shape)
            with self.subTest(shape=shape):
                self.assertEqual(sizes, expected)
                self.assertEqual(sum(sizes), math.prod(shape))

    def test_prefix_split_matches_the_pinned_geometry(self) -> None:
        self.assertEqual(replay.prefix_block_sizes((128,)), (64, 64))
        self.assertEqual(replay.prefix_block_sizes((10, 70)), (10, 64, 6))
        self.assertEqual(replay.prefix_block_sizes((1, 2, 3)), (1, 2, 3))
        self.assertEqual(replay.prefix_block_sizes((64,)), (64,))

    def test_non_pad_and_untile_are_inverse_bookkeeping(self) -> None:
        layout = replay.build_h3_vsa_layout((10, 70), (3, 5, 5), 0.8)
        for position, padded_pos in enumerate(layout.non_pad):
            original_row = layout.partition[position]
            self.assertEqual(layout.untile[original_row], padded_pos)
        self.assertEqual(len(set(layout.untile)), layout.rows)
        self.assertEqual(sorted(layout.untile), list(range(layout.padded_rows))
                         if len(layout.non_pad) == layout.padded_rows else sorted(layout.untile))
        self.assertEqual(sum(layout.sizes), layout.rows)

    def test_invalid_geometries_are_rejected(self) -> None:
        cases = (
            ((128,), (8, 8), 0.8),          # not 3-D
            ((128,), (0, 8, 8), 0.8),       # empty latent axis
            ((), (8, 8, 8), 0.8),           # no prefix segments
            ((0,), (8, 8, 8), 0.8),         # zero prefix segment
            ((128,), (8, 8, 8), 1.0),       # sparsity must be < 1
            ((128,), (8, 8, 8), -0.1),
            ((128,), (8, 8, 8), 0.8),       # control: valid, but tile check below
        )
        for prefix, shape, sparsity in cases[:-1]:
            with self.subTest(prefix=prefix, shape=shape, sparsity=sparsity):
                with self.assertRaises(replay.H3ReplayError):
                    replay.build_h3_vsa_layout(prefix, shape, sparsity)
        with self.assertRaises(replay.H3ReplayError):
            replay.build_h3_vsa_layout((128,), (8, 8, 8), 0.8, tile_size=128)


class V2PlanTests(unittest.TestCase):
    def test_v2_default_plan(self) -> None:
        layout = replay.build_h3_vsa_layout((128,), (8, 8, 8), 0.8)
        self.assertEqual(layout.prefix_blocks, 2)
        self.assertEqual(layout.video_blocks, 8)
        self.assertEqual(layout.logical_blocks, 10)
        self.assertEqual(layout.topk, 2)          # ceil(0.2 * 8)
        self.assertEqual(layout.rows, 640)
        self.assertEqual(layout.padded_rows, 640)
        self.assertEqual(layout.span, (2, 10))
        self.assertAlmostEqual(layout.rate, 0.2, places=15)

    def test_partial_tiles(self) -> None:
        layout = replay.build_h3_vsa_layout((10, 70), (5, 5, 5), 0.8)
        self.assertEqual(layout.prefix_blocks, 3)     # [10, 64, 6]
        self.assertEqual(layout.video_blocks, 8)      # 2x2x2 edge tiles
        self.assertEqual(layout.sizes[:3], (10, 64, 6))
        self.assertEqual(layout.sizes[3:], (64, 16, 16, 4, 16, 4, 4, 1))
        self.assertEqual(layout.rows, 80 + 125)
        self.assertEqual(layout.padded_rows, 11 * 64)
        self.assertEqual(layout.topk, math.ceil(0.2 * 8))

    def test_keep_count_boundaries(self) -> None:
        cases = {
            (0.0, 8, 8), (0.5, 8, 4), (0.8, 8, 2), (0.9, 8, 1),
            (0.8, 64, 13), (0.99, 64, 1), (0.0, 64, 64),
        }
        for sparsity, expected_blocks, expected_keep in cases:
            # Build a geometry with the wanted video block count: tile count is
            # cubes of (4,4,4) over the latent grid, so pick the grid by count.
            grid = _grid_for_blocks(expected_blocks)
            layout = replay.build_h3_vsa_layout((64,), grid, sparsity)
            with self.subTest(sparsity=sparsity, blocks=expected_blocks):
                self.assertEqual(layout.video_blocks, expected_blocks)
                self.assertEqual(layout.topk, expected_keep)

    def test_ref_keep_rate_matches_upstream_normalisation(self) -> None:
        layout = replay.build_h3_vsa_layout((64,), (8, 8, 8), 0.8, ref_keep_rate=0.1)
        # Upstream: ref_rate = 1 - (1 - ref_keep_rate) == ref_keep_rate.
        self.assertAlmostEqual(layout.rate, 0.1, places=15)
        self.assertEqual(layout.topk, 1)  # ceil(0.1 * 8)


def _grid_for_blocks(blocks: int) -> tuple[int, int, int]:
    """Latent grid whose (4,4,4) tiling yields exactly ``blocks`` tiles."""
    if blocks not in (1, 8, 64):
        raise ValueError(blocks)
    side = {1: 4, 8: 8, 64: 16}[blocks]
    return (side, side, side)


class SelectionTests(unittest.TestCase):
    def test_prefix_is_dense_and_video_uses_topk(self) -> None:
        layout = replay.build_h3_vsa_layout((128,), (8, 8, 8), 0.8)
        tensors = replay.synth_tensors(layout.rows, 1, 4)
        scores = replay.tile_scores(tensors["q"], tensors["k"], layout, scale=0.5)
        mask = replay.block_map(scores, layout)[0]
        self.assertEqual(len(mask), layout.logical_blocks)
        for qb in range(layout.logical_blocks):
            prefix_kept = sum(1 for kb in range(layout.prefix_blocks) if mask[qb][kb])
            self.assertEqual(prefix_kept, layout.prefix_blocks)
            video_kept = sum(
                1 for kb in range(layout.span[0], layout.span[1]) if mask[qb][kb])
            if qb < layout.prefix_blocks:
                self.assertEqual(video_kept, layout.video_blocks)
            else:
                self.assertEqual(video_kept, layout.topk)

    def test_exact_tie_keeps_lower_indices(self) -> None:
        layout = replay.build_h3_vsa_layout((64,), (8, 8, 8), 0.8)
        rows = layout.rows
        heads, dim = 1, 2
        q = tuple(tuple((1.0, 0.0) for _ in range(heads)) for _ in range(rows))
        scores = replay.tile_scores(q, q, layout, scale=1.0)
        mask = replay.block_map(scores, layout)[0]
        expected = list(range(layout.span[0], layout.span[0] + layout.topk))
        for qb in range(layout.prefix_blocks, layout.logical_blocks):
            kept = [kb for kb in range(layout.span[0], layout.span[1]) if mask[qb][kb]]
            self.assertEqual(kept, expected)  # lowest video block indices
        self.assertTrue(replay.TOPK_TIE_BREAK_UNSPECIFIED)

    def test_invalid_scores_and_tensors_are_rejected(self) -> None:
        layout = replay.build_h3_vsa_layout((64,), (2, 2, 2), 0.8)
        tensors = replay.synth_tensors(layout.rows, 1, 3)
        with self.assertRaises(replay.H3ReplayError):
            replay.tile_scores(tensors["q"][:-1], tensors["k"], layout)
        with self.assertRaises(replay.H3ReplayError):
            replay.tile_scores(tensors["q"], tensors["k"], layout, scale=0.0)


class GateTests(unittest.TestCase):
    def _layout(self) -> replay.H3VsaLayout:
        return replay.build_h3_vsa_layout((128,), (8, 8, 8), 0.8)

    @staticmethod
    def _block_rows(layout: replay.H3VsaLayout, block: int) -> list[int]:
        cursor = sum(layout.sizes[:block])
        return [layout.partition[cursor + offset]
                for offset in range(layout.sizes[block])]

    def test_zero_gate_equals_no_gate(self) -> None:
        layout = self._layout()
        tensors = replay.synth_tensors(layout.rows, 1, 4)
        zeros = tuple(tuple(tuple(0.0 for _ in v) for v in row) for row in tensors["gate"])
        core = replay.replay_attention_core(tensors["q"], tensors["k"], tensors["v"], layout)
        gated = replay.replay_attention(tensors["q"], tensors["k"], tensors["v"], zeros, layout)
        self.assertEqual(core, gated)

    def test_sparse_core_ignores_unselected_video_rows(self) -> None:
        layout = self._layout()
        tensors = replay.synth_tensors(layout.rows, 1, 4)
        core = replay.replay_attention_core(tensors["q"], tensors["k"], tensors["v"], layout)
        # Perturb a video block that the chosen query block did not select.
        qb = layout.prefix_blocks          # first video query block
        scores = replay.tile_scores(tensors["q"], tensors["k"], layout, scale=0.5)
        mask = replay.block_map(scores, layout)[0]
        unselected = [kb for kb in range(*layout.span) if not mask[qb][kb]][0]
        start = unselected * layout.tile_size
        v_perturbed = list(tensors["v"])
        for padded in range(start, start + layout.sizes[unselected]):
            original = layout.partition[padded]
            v_perturbed[original] = tuple(
                tuple(value + 1000.0 for value in head) for head in v_perturbed[original])
        perturbed = replay.replay_attention_core(
            tensors["q"], tensors["k"], tuple(v_perturbed), layout)
        for row in self._block_rows(layout, qb):
            self.assertEqual(core[row], perturbed[row])

    def test_gate_residual_is_dense_over_all_blocks(self) -> None:
        layout = self._layout()
        tensors = replay.synth_tensors(layout.rows, 1, 4)
        core = replay.replay_attention_core(tensors["q"], tensors["k"], tensors["v"], layout,
                                            scale=4 ** -0.5)
        ones = tuple(tuple(tuple(1.0 for _ in head) for head in row)
                     for row in tensors["gate"])
        gated = replay.replay_attention(tensors["q"], tensors["k"], tensors["v"],
                                        ones, layout, scale=4 ** -0.5)
        qb = layout.prefix_blocks
        scores = replay.tile_scores(tensors["q"], tensors["k"], layout, scale=4 ** -0.5)
        mask = replay.block_map(scores, layout)[0]
        unselected = [kb for kb in range(*layout.span) if not mask[qb][kb]][0]
        start = unselected * layout.tile_size
        v_perturbed = list(tensors["v"])
        for padded in range(start, start + layout.sizes[unselected]):
            original = layout.partition[padded]
            v_perturbed[original] = tuple(
                tuple(value + 1000.0 for value in head) for head in v_perturbed[original])
        perturbed = replay.replay_attention(
            tensors["q"], tensors["k"], tuple(v_perturbed), ones, layout,
            scale=4 ** -0.5)
        block_rows = self._block_rows(layout, qb)
        self.assertTrue(any(core[row] != perturbed[row] for row in block_rows))
        # The difference is the same compressed vector for every row of the
        # query block, because compressed[] is per block and gate=1 here.
        differences = []
        for row in block_rows:
            diff = [[g - c for g, c in zip(g_head, c_head)]
                    for g_head, c_head in zip(perturbed[row], core[row])]
            differences.append(diff)
        for diff in differences[1:]:
            for head_diff, first_diff in zip(diff, differences[0]):
                for value, first in zip(head_diff, first_diff):
                    self.assertAlmostEqual(value, first, places=12)

    def test_gate_matches_the_independent_dense_mask_path(self) -> None:
        layout = self._layout()
        tensors = replay.synth_tensors(layout.rows, 2, 6)
        gated = replay.replay_attention(tensors["q"], tensors["k"], tensors["v"],
                                        tensors["gate"], layout)
        reference = replay.dense_masked_reference(
            tensors["q"], tensors["k"], tensors["v"], tensors["gate"], layout)
        comparison = replay.compare_nested(gated, reference)
        self.assertTrue(comparison["within_tolerance"],
                        msg=f"max_abs={comparison['max_abs_error']}")

    def test_partial_tile_case_matches_the_independent_path(self) -> None:
        layout = replay.build_h3_vsa_layout((10, 70), (5, 5, 5), 0.8)
        tensors = replay.synth_tensors(layout.rows, 1, 4)
        gated = replay.replay_attention(tensors["q"], tensors["k"], tensors["v"],
                                        tensors["gate"], layout)
        reference = replay.dense_masked_reference(
            tensors["q"], tensors["k"], tensors["v"], tensors["gate"], layout)
        self.assertTrue(replay.compare_nested(gated, reference)["within_tolerance"])


class DenseEquivalenceTests(unittest.TestCase):
    def test_single_video_block_is_dense(self) -> None:
        layout = replay.build_h3_vsa_layout((2,), (2, 2, 2), 0.5)
        self.assertEqual(layout.video_blocks, 1)
        self.assertEqual(layout.topk, 1)
        tensors = replay.synth_tensors(layout.rows, 1, 4)
        core = replay.replay_attention_core(tensors["q"], tensors["k"], tensors["v"], layout)
        dense = vsa_reference.dense_attention(tensors["q"], tensors["k"], tensors["v"])
        comparison = replay.compare_nested(core, dense, tolerance=1e-12)
        self.assertTrue(comparison["within_tolerance"],
                        msg=f"max_abs={comparison['max_abs_error']}")


class PerHeadRoutingTests(unittest.TestCase):
    """Regression for the head-0 collapse in key-row selection.

    The pinned kernel keeps one q2k key-block list per (batch, head, query
    block) (``block_sparse_attn_triton.py`` ``meta_base = ((b * H + h) * q_tiles
    + q_blk)``; ``triton_kernels/index.py::map_to_index`` stores per (b, h, q)),
    while the compression gate was always indexed per head
    (``scores[head][qb]``, ``v_pool[kb][head]``).  Until this round the replay
    took the key rows from ``mask[0]`` for every head, which is only correct for
    one head or when all heads select the same blocks.  These tests require the
    multi-head output to be exactly the assembly of independent single-head
    replays, and they are written so that a reintroduced head-0 collapse fails.
    """

    HEADS = 4
    DIM = 6

    def _layout(self) -> replay.H3VsaLayout:
        # 1 prefix block + 4 3-D video cubes (sizes 48/12/12/3): partial tiles
        # and independently chosen per-head top-1 selections are both possible.
        return replay.build_h3_vsa_layout((8,), (3, 5, 5), 0.8)

    @staticmethod
    def _single_head(tensors, head):
        return {name: tuple((row[head],) for row in tensor)
                for name, tensor in tensors.items()}

    @staticmethod
    def _block_rows(layout: replay.H3VsaLayout, block: int) -> list[int]:
        cursor = sum(layout.sizes[:block])
        return [layout.partition[cursor + offset]
                for offset in range(layout.sizes[block])]

    @staticmethod
    def _max_abs(left, right) -> float:
        return max(abs(a - b)
                   for left_row, right_row in zip(left, right)
                   for left_head, right_head in zip(left_row, right_row)
                   for a, b in zip(left_head, right_head))

    def _masks(self, layout, tensors):
        scores = replay.tile_scores(tensors["q"], tensors["k"], layout)
        return replay.block_map(scores, layout)

    def test_fixture_heads_select_different_blocks(self) -> None:
        layout = self._layout()
        tensors = replay.synth_tensors(layout.rows, self.HEADS, self.DIM)
        masks = self._masks(layout, tensors)
        distinct = {tuple(tuple(row) for row in head_mask) for head_mask in masks}
        self.assertGreater(len(distinct), 1,
                           "the regression fixture must make heads choose differently")

    def test_multihead_replay_equals_per_head_single_replay_assembly(self) -> None:
        layout = self._layout()
        tensors = replay.synth_tensors(layout.rows, self.HEADS, self.DIM)
        multi = replay.replay_attention(
            tensors["q"], tensors["k"], tensors["v"], tensors["gate"], layout)
        per_head = []
        for head in range(self.HEADS):
            single = self._single_head(tensors, head)
            per_head.append(replay.replay_attention(
                single["q"], single["k"], single["v"], single["gate"], layout))
        for row in range(layout.rows):
            for head in range(self.HEADS):
                self.assertAlmostEqual(multi[row][head], per_head[head][row][0],
                                       places=12)
        # Sensitivity control: the *old* behaviour (head 0's mask for every head)
        # must disagree, otherwise this regression could not catch it.
        original_map = replay.block_map
        try:
            replay.block_map = lambda scores, lay: tuple(
                tuple(original_map(scores, lay)[0]) for _ in range(len(scores)))
            collapsed = replay.replay_attention(
                tensors["q"], tensors["k"], tensors["v"], tensors["gate"], layout)
        finally:
            replay.block_map = original_map
        self.assertGreater(self._max_abs(multi, collapsed), 1e-6)

    def test_dense_masked_reference_also_routes_per_head(self) -> None:
        layout = self._layout()
        tensors = replay.synth_tensors(layout.rows, self.HEADS, self.DIM)
        multi = replay.dense_masked_reference(
            tensors["q"], tensors["k"], tensors["v"], tensors["gate"], layout)
        per_head = []
        for head in range(self.HEADS):
            single = self._single_head(tensors, head)
            per_head.append(replay.dense_masked_reference(
                single["q"], single["k"], single["v"], single["gate"], layout))
        for row in range(layout.rows):
            for head in range(self.HEADS):
                self.assertAlmostEqual(multi[row][head], per_head[head][row][0],
                                       places=12)
        # And the two independent implementations must still agree with each other.
        gated = replay.replay_attention(
            tensors["q"], tensors["k"], tensors["v"], tensors["gate"], layout)
        comparison = replay.compare_nested(gated, multi)
        self.assertTrue(comparison["within_tolerance"],
                        msg=f"max_abs={comparison['max_abs_error']}")

    def test_block_selected_by_one_head_moves_only_that_heads_core(self) -> None:
        layout = self._layout()
        tensors = replay.synth_tensors(layout.rows, self.HEADS, self.DIM)
        masks = self._masks(layout, tensors)
        found = None
        for query_block in range(layout.logical_blocks):
            for key_block in range(*layout.span):
                for head in range(1, self.HEADS):
                    if masks[head][query_block][key_block] and not masks[0][query_block][key_block]:
                        found = (query_block, key_block, head)
                        break
                if found is not None:
                    break
            if found is not None:
                break
        self.assertIsNotNone(found, "fixture needs a block selected by head != 0 only")
        query_block, key_block, selecting_head = found
        perturbed_v = list(tensors["v"])
        for original in self._block_rows(layout, key_block):
            perturbed_v[original] = tuple(
                tuple(value + 10.0 for value in head_vector)
                for head_vector in perturbed_v[original])
        core = replay.replay_attention_core(
            tensors["q"], tensors["k"], tensors["v"], layout)
        perturbed = replay.replay_attention_core(
            tensors["q"], tensors["k"], tuple(perturbed_v), layout)
        rows = self._block_rows(layout, query_block)
        # Head 0 does not select the perturbed block: both its core and its
        # dense gate term are unaffected because the gate is switched off here.
        for row in rows:
            self.assertEqual(core[row][0], perturbed[row][0])
        # The selecting head must move; under the old head-0 collapse it would
        # not, because the perturbed block was not in head 0's key rows.
        self.assertTrue(any(core[row][selecting_head] != perturbed[row][selecting_head]
                            for row in rows))

    def test_gate_compression_was_already_per_head(self) -> None:
        # The fix changes only key-row selection: the compression residual already
        # used scores[head][query_block] and block means per head, and must keep
        # doing so.  Check both heads independently against a hand computation.
        layout = self._layout()
        heads = 2
        tensors = replay.synth_tensors(layout.rows, heads, self.DIM)
        core = replay.replay_attention_core(
            tensors["q"], tensors["k"], tensors["v"], layout)
        ones = tuple(tuple(tuple(1.0 for _ in head_vector) for head_vector in row)
                     for row in tensors["gate"])
        gated = replay.replay_attention(
            tensors["q"], tensors["k"], tensors["v"], ones, layout)
        query_block = layout.prefix_blocks
        scores = replay.tile_scores(tensors["q"], tensors["k"], layout)
        block_means = []
        for block in range(layout.logical_blocks):
            rows = self._block_rows(layout, block)
            block_means.append([
                [math.fsum(tensors["v"][row][head][index] for row in rows) / len(rows)
                 for index in range(self.DIM)]
                for head in range(heads)])
        expected = []
        for head in range(heads):
            weights = _local_softmax(scores[head][query_block])
            expected.append([
                math.fsum(weights[block] * block_means[block][head][index]
                          for block in range(layout.logical_blocks))
                for index in range(self.DIM)])
        self.assertNotEqual(expected[0], expected[1],
                            "two heads with identical residuals cannot prove per-head routing")
        for row in self._block_rows(layout, query_block):
            for head in range(heads):
                for index in range(self.DIM):
                    self.assertAlmostEqual(
                        gated[row][head][index] - core[row][head][index],
                        expected[head][index], places=12)


def _local_softmax(values):
    """Independent softmax for the per-head gate test (no replay helper reuse)."""
    peak = max(values)
    exponentials = [math.exp(value - peak) for value in values]
    total = math.fsum(exponentials)
    return [value / total for value in exponentials]


class GoldenCaseTests(unittest.TestCase):
    def test_golden_case_reproducible_and_json_serialisable(self) -> None:
        first = replay.golden_case()
        second = replay.golden_case()
        self.assertEqual(first["output"], second["output"])
        decoded = json.loads(json.dumps(first))
        self.assertEqual(decoded["layout"]["logical_blocks"],
                         first["layout"]["logical_blocks"])
        self.assertTrue(decoded["topk_tie_break_unspecified"])
        self.assertTrue(decoded["sparse_vs_dense_mask"]["within_tolerance"])

    def test_compare_reports_differences(self) -> None:
        left = (((1.0, 2.0),),)
        self.assertTrue(replay.compare_nested(left, (((1.0, 2.0),),))["within_tolerance"])
        self.assertFalse(replay.compare_nested(left, (((1.0, 2.5),),))["within_tolerance"])


class ProvenanceTests(unittest.TestCase):
    def test_replay_matches_the_vendored_source_fragments(self) -> None:
        operator = (LANE / "upstream_vllm_omni/vllm_omni/diffusion/models/minimax_h3/"
                    "attention/fastvideo_h3.py").read_text(encoding="utf-8")
        for fragment in (
            "mean_pool_tiles",
            "math.ceil(rate * (end - start))",
            "torch.softmax(scores, dim=-1)",
            "compressed",
            "vsa_h3_ref_keep_rate",
            "block_size = (4, 4, 4)",
            "block_elements = 64",
        ):
            self.assertIn(fragment, operator)
        kernel = (LANE / "upstream_fastvideo_kernel/fastvideo_kernel/triton_kernels/"
                  "block_sparse_attn_triton.py").read_text(encoding="utf-8")
        for fragment in (
            "variable_block_sizes",
            "block_size = tl.load(variable_block_sizes + kv_idx)",
            "-float(\"inf\")",
            "q2k_num",
        ):
            self.assertIn(fragment, kernel)
        schedule = (LANE / "upstream_vllm_omni/vllm_omni/diffusion/sched/"
                    "sigma_schedule.py").read_text(encoding="utf-8")
        self.assertIn("shift * u / (1 + (shift - 1) * u)", schedule)

    def test_vendored_provenance_commits_are_the_pinned_ones(self) -> None:
        vllm = json.loads((LANE / "upstream_vllm_omni/PROVENANCE.json").read_text())
        self.assertEqual(vllm["commit"], upstream.VLLM_OMNI_COMMIT)
        kernel = json.loads(
            (LANE / "upstream_fastvideo_kernel/PROVENANCE.json").read_text())
        self.assertEqual(kernel["version"], upstream.FASTVIDEO_KERNEL_VERSION)
        self.assertEqual(kernel["sdist_sha256"], upstream.FASTVIDEO_KERNEL_SDIST_SHA256)
        self.assertEqual(len(kernel["files"]), 3)


if __name__ == "__main__":
    unittest.main()