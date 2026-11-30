#!/usr/bin/env python3
"""Tile geometry, selection and segment tests for the FastH3 V2 VSA lane."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent.parent))

import vsa_tiles as tiles  # noqa: E402


class TileGridTests(unittest.TestCase):
    def test_block_count_is_ceil_of_seq_over_tile(self) -> None:
        cases = {
            (4032, 64): 63, (4033, 64): 64, (4096, 64): 64, (64, 64): 1,
            (65, 64): 2, (1, 64): 1, (1, 1): 1, (127, 63): 3,
        }
        for (seq_len, tile_size), expected in cases.items():
            with self.subTest(seq_len=seq_len, tile_size=tile_size):
                self.assertEqual(tiles.TileGrid(seq_len, tile_size).n_tiles, expected)

    def test_partition_covers_every_row_exactly_once(self) -> None:
        for seq_len, tile_size in ((4032, 64), (4000, 64), (128, 64), (7, 3)):
            grid = tiles.TileGrid(seq_len, tile_size)
            self.assertEqual(grid.partition_errors(), [],
                             msg=f"{seq_len}/{tile_size}")
            covered: list[int] = []
            for tile in range(grid.n_tiles):
                start, stop = grid.bounds(tile)
                self.assertLess(stop, start + tile_size + 1)
                covered.extend(range(start, stop))
            self.assertEqual(covered, list(range(seq_len)))

    def test_last_tile_may_be_partial(self) -> None:
        partial = tiles.TileGrid(4000, 64)
        self.assertTrue(partial.last_tile_is_partial())
        self.assertEqual(partial.bounds(62), (3968, 4000))
        self.assertEqual(partial.tile_len(62), 32)
        exact = tiles.TileGrid(4032, 64)
        self.assertFalse(exact.last_tile_is_partial())
        self.assertEqual(exact.bounds(62), (3968, 4032))

    def test_tile_of_row_boundaries(self) -> None:
        grid = tiles.TileGrid(4032, 64)
        self.assertEqual(grid.tile_of_row(0), 0)
        self.assertEqual(grid.tile_of_row(63), 0)
        self.assertEqual(grid.tile_of_row(64), 1)
        self.assertEqual(grid.tile_of_row(4031), 62)
        with self.assertRaises(tiles.TileSelectionError):
            grid.tile_of_row(4032)
        with self.assertRaises(tiles.TileSelectionError):
            grid.tile_of_row(-1)

    def test_invalid_grids_are_rejected(self) -> None:
        for seq_len, tile_size in ((0, 64), (1, 0), (1, -1), (2.5, 64), (True, 64)):
            with self.subTest(seq_len=seq_len, tile_size=tile_size):
                with self.assertRaises(tiles.TileSelectionError):
                    tiles.TileGrid(seq_len, tile_size)


class SelectBlocksTests(unittest.TestCase):
    def test_top_k_is_deterministic_with_lower_index_tie_break(self) -> None:
        self.assertEqual(tiles.select_blocks([1.0, 3.0, 2.0, 2.0, 0.0], 2), (1, 2))
        self.assertEqual(tiles.select_blocks([1.0, 3.0, 2.0, 2.0, 0.0], 3), (1, 2, 3))
        self.assertEqual(tiles.select_blocks([0.5], 1), (0,))

    def test_selection_is_returned_ascending(self) -> None:
        picked = tiles.select_blocks([0.0, 5.0, 1.0, 4.0], 2)
        self.assertEqual(picked, (1, 3))

    def test_invalid_selection_inputs_are_rejected(self) -> None:
        with self.assertRaises(tiles.TileSelectionError):
            tiles.select_blocks([], 1)
        with self.assertRaises(tiles.TileSelectionError):
            tiles.select_blocks([1.0, 2.0], 0)
        with self.assertRaises(tiles.TileSelectionError):
            tiles.select_blocks([1.0, 2.0], 3)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(tiles.TileSelectionError):
                tiles.select_blocks([bad, 1.0], 1)


class SelectionTests(unittest.TestCase):
    def _grid(self) -> tiles.TileGrid:
        return tiles.TileGrid(256, 64)  # 4 blocks

    def test_uniform_selection_validation(self) -> None:
        selection = tiles.Selection(
            grid=self._grid(), allowed=((0, 1), (0, 1), (2, 3), (2, 3)), keep=2)
        self.assertEqual(selection.kept_blocks(), (2, 2, 2, 2))
        self.assertFalse(selection.is_dense())
        self.assertEqual(selection.rows(0), tuple(range(128)))

    def test_ragged_selection_is_allowed_for_segment_purity(self) -> None:
        selection = tiles.Selection(
            grid=self._grid(), allowed=((0, 1), (0,), (2,), (2, 3)))
        self.assertEqual(selection.kept_blocks(), (2, 1, 1, 2))
        self.assertFalse(selection.is_dense())

    def test_selection_validation_errors(self) -> None:
        grid = self._grid()
        with self.assertRaises(tiles.TileSelectionError):
            tiles.Selection(grid=grid, allowed=((0,),))
        with self.assertRaises(tiles.TileSelectionError):
            tiles.Selection(grid=grid, allowed=((), (0,), (0,), (0,)))
        with self.assertRaises(tiles.TileSelectionError):
            tiles.Selection(grid=grid, allowed=((4,), (0,), (0,), (0,)))
        with self.assertRaises(tiles.TileSelectionError):
            tiles.Selection(grid=grid, allowed=((1, 0), (0,), (0,), (0,)))
        with self.assertRaises(tiles.TileSelectionError):
            tiles.Selection(grid=grid, allowed=((0, 0), (0,), (0,), (0,)))
        with self.assertRaises(tiles.TileSelectionError):
            tiles.Selection(grid=grid, allowed=((0, 1), (0,), (0,), (0,)), keep=2)

    def test_row_mask_matches_block_selection(self) -> None:
        selection = tiles.Selection(
            grid=self._grid(), allowed=((0, 1), (1,), (2,), (3,)))
        mask = selection.as_row_mask()
        self.assertEqual(len(mask), 256)
        for query_row in range(256):
            tile = query_row // 64
            expected = set(selection.rows(tile))
            actual = {index for index, keep in enumerate(mask[query_row]) if keep}
            self.assertEqual(actual, expected)
        for query_row in range(0, 64):
            self.assertEqual(mask[query_row], mask[0])

    def test_dense_selection_guard(self) -> None:
        dense = tiles.Selection(grid=self._grid(), allowed=(
            (0, 1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3)))
        self.assertTrue(dense.is_dense())
        with self.assertRaises(tiles.DenseSelectionError):
            dense.assert_not_dense(sparsity=0.8)
        dense.assert_not_dense(sparsity=0.0)

    def test_build_selection_for_4032_rows(self) -> None:
        n_rows, tile_size = 4032, 64
        grid = tiles.TileGrid(n_rows, tile_size)
        scores = [tuple(float(block) for block in range(grid.n_tiles))
                  for _ in range(grid.n_tiles)]
        selection = tiles.build_selection(scores, n_rows, tile_size, 0.8)
        self.assertEqual(grid.n_tiles, 63)
        self.assertEqual(selection.keep, 13)
        self.assertEqual(selection.kept_blocks(), (13,) * 63)
        self.assertFalse(selection.is_dense())
        self.assertLess(len(selection.rows(0)), n_rows)

    def test_build_selection_rejects_dense_degeneration(self) -> None:
        n_rows = 256
        grid = tiles.TileGrid(n_rows, 64)
        scores = [tuple(float(block) for block in range(grid.n_tiles))
                  for _ in range(grid.n_tiles)]
        dense = tiles.build_selection(scores, n_rows, 64, 0.0)
        self.assertTrue(dense.is_dense())
        self.assertEqual(dense.keep, 4)
        sparse = tiles.build_selection(scores, n_rows, 64, 0.8)
        self.assertFalse(sparse.is_dense())
        self.assertEqual(sparse.keep, 1)

    def test_build_selection_rejects_mismatched_scores(self) -> None:
        with self.assertRaises(tiles.TileSelectionError):
            tiles.build_selection([[1.0]], 256, 64, 0.8)


class ReferenceScoreTests(unittest.TestCase):
    def test_scores_shape_and_determinism(self) -> None:
        tensors = __import__("vsa_reference").synth_tensors(256, 2, 4)
        scores = tiles.reference_tile_scores(
            tensors["q"], tensors["k"], scale=4 ** -0.5)
        self.assertEqual(len(scores), 4)
        self.assertTrue(all(len(row) == 4 for row in scores))
        again = tiles.reference_tile_scores(tensors["q"], tensors["k"],
                                           scale=4 ** -0.5)
        self.assertEqual(scores, again)

    def test_reference_score_is_declared_unverified(self) -> None:
        self.assertTrue(tiles.REFERENCE_SCORE_UNVERIFIED)

    def test_mismatched_tensors_are_rejected(self) -> None:
        q = [[[1.0, 0.0]]] * 4
        k = [[[1.0, 0.0]]] * 3
        with self.assertRaises(tiles.TileSelectionError):
            tiles.reference_tile_scores(q, k, scale=1.0)
        with self.assertRaises(tiles.TileSelectionError):
            tiles.reference_tile_scores([], [], scale=1.0)


class SegmentTests(unittest.TestCase):
    def test_segment_boundaries_and_lookup(self) -> None:
        layout = tiles.SegmentLayout((128, 128))
        self.assertEqual(layout.boundaries, (128, 256))
        self.assertEqual(layout.segment_of_row(0), 0)
        self.assertEqual(layout.segment_of_row(127), 0)
        self.assertEqual(layout.segment_of_row(128), 1)
        self.assertEqual(layout.segment_of_row(255), 1)
        self.assertFalse(layout.contains(256))
        with self.assertRaises(tiles.TileSelectionError):
            layout.segment_of_row(256)

    def test_invalid_segment_layout_is_rejected(self) -> None:
        for lengths in ((), (0,), (-1,), (1.5,)):
            with self.subTest(lengths=lengths):
                with self.assertRaises(tiles.TileSelectionError):
                    tiles.SegmentLayout(lengths)  # type: ignore[arg-type]

    def test_restrict_to_segments_keeps_blocks_inside_own_segment(self) -> None:
        layout = tiles.SegmentLayout((128, 128))
        grid = tiles.TileGrid(256, 64)
        selection = tiles.Selection(
            grid=grid, allowed=((0, 2), (0, 3), (1, 2), (1, 3)), keep=2)
        restricted = tiles.restrict_to_segments(selection, layout)
        self.assertEqual(restricted.allowed, ((0,), (0,), (2,), (3,)))
        self.assertEqual(restricted.kept_blocks(), (1, 1, 1, 1))

    def test_restrict_rejects_mismatched_or_empty_segments(self) -> None:
        grid = tiles.TileGrid(256, 64)
        selection = tiles.Selection(grid=grid, allowed=((0,), (1,), (2,), (3,)))
        with self.assertRaises(tiles.TileSelectionError):
            tiles.restrict_to_segments(selection, tiles.SegmentLayout((64, 64)))
        empty = tiles.Selection(
            grid=grid, allowed=((1,), (1,), (1,), (1,)))  # never block 0
        with self.assertRaises(tiles.TileSelectionError):
            tiles.restrict_to_segments(empty, tiles.SegmentLayout((128, 128)))


if __name__ == "__main__":
    unittest.main()