#!/usr/bin/env python3
"""Numerical tests for the pure-Python VSA masked-attention reference."""

from __future__ import annotations

import copy
import json
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent.parent))

import vsa_reference as ref  # noqa: E402
import vsa_tiles as tiles  # noqa: E402


def _constant_rows(seq_len: int, heads: int, dim: int, *, value: float = 1.0):
    return tuple(tuple(tuple(value for _ in range(dim)) for _ in range(heads))
                 for _ in range(seq_len))


class FormulaTests(unittest.TestCase):
    def test_hand_computed_masked_softmax(self) -> None:
        # 4 rows, 2 blocks of 2 rows.  Query tile 0 sees key rows 0..1 only;
        # query tile 1 sees key rows 2..3 only.  Constant q/k make the scores
        # equal, so the output is the mean of the selected V rows.
        grid = tiles.TileGrid(4, 2)
        selection = tiles.Selection(grid=grid, allowed=((0,), (1,)))
        q = _constant_rows(4, 1, 2)
        k = _constant_rows(4, 1, 2)
        values = (0.0, 2.0, 10.0, 20.0)
        v = tuple(((value, value),) for value in values)
        output = ref.masked_attention(q, k, v, selection)
        self.assertEqual(output[0], ((1.0, 1.0),))   # mean(0, 2)
        self.assertEqual(output[1], ((1.0, 1.0),))
        self.assertEqual(output[2], ((15.0, 15.0),))  # mean(10, 20)
        self.assertEqual(output[3], ((15.0, 15.0),))

    def test_single_key_attention_is_the_selected_value(self) -> None:
        grid = tiles.TileGrid(2, 1)
        selection = tiles.Selection(grid=grid, allowed=((0,), (0,)), keep=1)
        q = (((0.3, -0.1),), ((0.9, 0.4),))
        k = (((1.0, 0.0),), ((0.0, 1.0),))
        v = (((2.0, 3.0),), ((4.0, 5.0),))
        output = ref.masked_attention(q, k, v, selection)
        self.assertEqual(output[0], ((2.0, 3.0),))
        self.assertEqual(output[1], ((2.0, 3.0),))

    def test_scale_changes_the_distribution_as_expected(self) -> None:
        grid = tiles.TileGrid(2, 2)
        selection = tiles.Selection(grid=grid, allowed=((0,),))
        q = (((1.0, 0.0),), ((1.0, 0.0),))
        k = (((1.0, 0.0),), ((0.0, 1.0),))
        v = (((1.0,),), ((3.0,),))
        wide = ref.masked_attention(q, k, v, selection, scale=1.0,
                                    allow_dense_reference=True)
        narrow = ref.masked_attention(q, k, v, selection, scale=0.5,
                                      allow_dense_reference=True)
        self.assertNotEqual(wide, narrow)
        expected_weights = [math.exp(1.0), math.exp(0.0)]
        total = math.fsum(expected_weights)
        self.assertAlmostEqual(wide[0][0][0],
                               expected_weights[0] / total * 1.0
                               + expected_weights[1] / total * 3.0, places=15)


class DenseEquivalenceTests(unittest.TestCase):
    def test_full_selection_equals_dense_attention_exactly(self) -> None:
        tensors = ref.synth_tensors(64, 1, 4)
        grid = tiles.TileGrid(64, 64)
        selection = tiles.Selection(
            grid=grid, allowed=((0,),), keep=1)
        dense = ref.dense_attention(tensors["q"], tensors["k"], tensors["v"])
        sparse = ref.masked_attention(tensors["q"], tensors["k"], tensors["v"],
                                      selection, allow_dense_reference=True)
        comparison = ref.compare_nested(dense, sparse, tolerance=0.0)
        self.assertEqual(comparison["max_abs_error"], 0.0)
        self.assertTrue(comparison["within_tolerance"])

    def test_sparse_selection_does_not_equal_dense(self) -> None:
        case = ref.golden_case(seq_len=256, heads=1, dim=4, sparsity=0.5)
        grid = tiles.TileGrid(256, 64)
        selection = tiles.Selection(
            grid=grid,
            allowed=tuple(tuple(blocks) for blocks in case["selection"]),
        )
        dense = ref.dense_attention(case["q"], case["k"], case["v"])
        sparse = ref.masked_attention(case["q"], case["k"], case["v"], selection)
        comparison = ref.compare_nested(dense, sparse)
        self.assertFalse(comparison["within_tolerance"])


class ExclusionTests(unittest.TestCase):
    def test_unselected_block_contributes_exactly_zero(self) -> None:
        tensors = ref.synth_tensors(256, 1, 3)
        grid = tiles.TileGrid(256, 64)
        # Every query block keeps key block 0 only: blocks 1..3 are unselected.
        selection = tiles.Selection(grid=grid, allowed=((0,), (0,), (0,), (0,)))
        baseline = ref.masked_attention(tensors["q"], tensors["k"], tensors["v"],
                                        selection)
        perturbed_v = list(tensors["v"])
        for row in range(64, 256):
            head_row = list(perturbed_v[row])
            head_row[0] = tuple(value + 1000.0 for value in head_row[0])
            perturbed_v[row] = tuple(head_row)
        perturbed = ref.masked_attention(tensors["q"], tensors["k"],
                                         tuple(perturbed_v), selection)
        self.assertEqual(baseline, perturbed)

    def test_selected_block_does_change_the_output(self) -> None:
        tensors = ref.synth_tensors(256, 1, 3)
        grid = tiles.TileGrid(256, 64)
        selection = tiles.Selection(grid=grid, allowed=((0,), (0,), (0,), (0,)))
        baseline = ref.masked_attention(tensors["q"], tensors["k"], tensors["v"],
                                        selection)
        perturbed_v = list(tensors["v"])
        head_row = list(perturbed_v[0])
        head_row[0] = tuple(value + 1.0 for value in head_row[0])
        perturbed_v[0] = tuple(head_row)
        perturbed = ref.masked_attention(tensors["q"], tensors["k"],
                                         tuple(perturbed_v), selection)
        self.assertNotEqual(baseline, perturbed)


class DenseGuardTests(unittest.TestCase):
    def test_silent_dense_path_is_refused(self) -> None:
        tensors = ref.synth_tensors(64, 1, 2)
        dense_selection = tiles.Selection(grid=tiles.TileGrid(64, 64),
                                          allowed=((0,),), keep=1)
        with self.assertRaises(tiles.DenseSelectionError):
            ref.masked_attention(tensors["q"], tensors["k"], tensors["v"],
                                 dense_selection)

    def test_shape_and_grid_mismatches_are_refused(self) -> None:
        q = _constant_rows(4, 1, 2)
        selection = tiles.Selection(grid=tiles.TileGrid(4, 2), allowed=((0,), (1,)))
        with self.assertRaises(tiles.TileSelectionError):
            ref.masked_attention(q, q, _constant_rows(3, 1, 2), selection)
        with self.assertRaises(tiles.TileSelectionError):
            ref.masked_attention(q, q, q, tiles.Selection(
                grid=tiles.TileGrid(6, 2), allowed=((0,), (1,), (2,))))
        with self.assertRaises(tiles.TileSelectionError):
            ref.masked_attention(q, q, q, selection, scale=0.0)
        ragged_q = (((1.0,),), ((1.0,), (2.0,)))
        with self.assertRaises(tiles.TileSelectionError):
            ref.masked_attention(ragged_q, ragged_q, ragged_q, selection)


class CrossCheckTests(unittest.TestCase):
    def test_block_path_agrees_with_mask_path(self) -> None:
        case = ref.golden_case()
        comparison = case["block_path_vs_mask_path"]
        self.assertTrue(comparison["within_tolerance"],
                        msg=f"max_abs={comparison['max_abs_error']}")
        self.assertLessEqual(comparison["max_abs_error"], ref.FLOAT_TOLERANCE)

    def test_mask_path_matches_block_path_on_segment_restricted_case(self) -> None:
        layout = tiles.SegmentLayout((128, 128))
        tensors = ref.synth_tensors(256, 1, 4)
        grid = tiles.TileGrid(256, 64)
        selection = tiles.Selection(
            grid=grid,
            allowed=((0, 2), (0, 3), (1, 2), (1, 3)),
            keep=2,
        )
        block_output = ref.masked_attention(
            tensors["q"], tensors["k"], tensors["v"], selection,
            scale=4 ** -0.5, segments=layout)
        mask = ref.mask_from_selection(selection, layout)
        mask_output = ref.masked_attention_mask(
            tensors["q"], tensors["k"], tensors["v"], mask, scale=4 ** -0.5)
        comparison = ref.compare_nested(block_output, mask_output)
        self.assertTrue(comparison["within_tolerance"],
                        msg=f"max_abs={comparison['max_abs_error']}")
        # Every query row must only see keys from its own segment.
        for query_row in range(256):
            segment = layout.segment_of_row(query_row)
            for key_row in range(256):
                if mask[query_row][key_row]:
                    self.assertEqual(layout.segment_of_row(key_row), segment)

    def test_compare_nested_reports_differences(self) -> None:
        left = (((1.0, 2.0),),)
        same = (((1.0, 2.0),),)
        different = (((1.0, 2.5),),)
        self.assertTrue(ref.compare_nested(left, same)["within_tolerance"])
        comparison = ref.compare_nested(left, different)
        self.assertFalse(comparison["within_tolerance"])
        self.assertAlmostEqual(comparison["max_abs_error"], 0.5)

    def test_lcg_is_deterministic_and_bounded(self) -> None:
        first = ref.lcg_values(100)
        self.assertEqual(first, ref.lcg_values(100))
        self.assertNotEqual(first, ref.lcg_values(100, seed=7))
        self.assertTrue(all(-1.0 <= value <= 1.0 for value in first))


class GoldenCaseTests(unittest.TestCase):
    def test_golden_case_is_reproducible_and_json_serialisable(self) -> None:
        first = ref.golden_case(seq_len=128, heads=1, dim=4)
        second = ref.golden_case(seq_len=128, heads=1, dim=4)
        self.assertEqual(first["selection"], second["selection"])
        self.assertEqual(first["output"], second["output"])
        payload = json.dumps(first)
        decoded = json.loads(payload)
        self.assertEqual(decoded["seq_len"], 128)
        self.assertEqual(len(decoded["mask"]), 128)

    def test_golden_case_block_counts(self) -> None:
        case = ref.golden_case(seq_len=256, heads=1, dim=4, sparsity=0.8)
        grid_blocks = 4
        # (1 - 0.8) * 4 = 0.8 -> round-half-up keeps 1 block per query block.
        self.assertEqual(case["keep_blocks"], 1)
        self.assertEqual(set(case["kept_blocks_per_query"]), {1})
        for query_tile, blocks in enumerate(case["selection"]):
            self.assertEqual(len(blocks), 1)
            self.assertTrue(0 <= blocks[0] < grid_blocks)
        self.assertTrue(case["reference_score_unverified"])

    def test_golden_case_output_rows_are_convex_combinations(self) -> None:
        case = ref.golden_case(seq_len=128, heads=1, dim=3)
        components = [component for row in case["v"] for head in row
                      for component in head]
        lower = min(components)
        upper = max(components)
        for row in case["output"]:
            for vector in row:
                for component in vector:
                    self.assertGreaterEqual(component, lower - 1e-12)
                    self.assertLessEqual(component, upper + 1e-12)

    def test_golden_case_tamper_detection(self) -> None:
        case = ref.golden_case(seq_len=128, heads=1, dim=4)
        output = [list(row) for row in case["output"]]
        row = list(output[0])
        head = list(row[0])
        head[0] += 1e-9
        row[0] = tuple(head)
        output[0] = tuple(row)
        comparison = ref.compare_nested(case["output"], output, tolerance=1e-12)
        self.assertFalse(comparison["within_tolerance"])


if __name__ == "__main__":
    unittest.main()