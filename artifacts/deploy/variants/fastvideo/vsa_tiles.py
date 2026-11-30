#!/usr/bin/env python3
"""Tile geometry and deterministic block selection for the FastH3 V2 VSA lane.

WHAT IS VERIFIED HERE
---------------------
Everything in this module is arithmetic on tile indices, so it can be proven and
tested exactly:

* the sequence is partitioned into ``ceil(seq_len / tile_size)`` disjoint,
  non-empty, ordered key/value blocks that cover every row exactly once;
* the block count a query block keeps is ``(1 - sparsity) * n_blocks`` under an
  explicit rounding rule, clamped to ``[1, n_blocks]``;
* a selection is a per-query-block tuple of distinct, ascending, in-range key
  block indices of exactly the expected length;
* the selection is deterministic: equal scores fall back to the lower index.

WHAT IS NOT VERIFIED HERE
-------------------------
The *score* that ranks key blocks.  The trained operator lives in the upstream
file this repository does not vendor
(``vllm_omni/model_executor/models/minimax_h3/attention/fastvideo_h3.py``).
:func:`reference_tile_scores` is a documented reference policy (mean-pooled,
scaled QK between block pairs) used to exercise the selection and attention math
end to end.  It is **not** the upstream trained rule and must never be used as a
correctness oracle for the trained operator; see ``REFERENCE_SCORE_UNVERIFIED``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Sequence

from v2_contract import ContractViolation, keep_blocks

#: The reference score is a stand-in, not the trained FastH3 VSA score.
REFERENCE_SCORE_UNVERIFIED: Final = True

#: Probe value used when a caller asks for a "dense" selection: never allowed.
DENSE_SELECTION_FORBIDDEN: Final = True


class TileSelectionError(ContractViolation):
    """A tile grid or block selection is inconsistent."""


@dataclass(frozen=True)
class TileGrid:
    """An ordered partition of ``seq_len`` rows into ``tile_size`` blocks."""

    seq_len: int
    tile_size: int

    def __post_init__(self) -> None:
        if not isinstance(self.seq_len, int) or isinstance(self.seq_len, bool):
            raise TileSelectionError(f"seq_len must be an int, got {self.seq_len!r}")
        if not isinstance(self.tile_size, int) or isinstance(self.tile_size, bool):
            raise TileSelectionError(f"tile_size must be an int, got {self.tile_size!r}")
        if self.seq_len < 1:
            raise TileSelectionError(f"seq_len must be >= 1, got {self.seq_len}")
        if self.tile_size < 1:
            raise TileSelectionError(f"tile_size must be >= 1, got {self.tile_size}")

    @property
    def n_tiles(self) -> int:
        """Number of blocks: exactly ``ceil(seq_len / tile_size)``."""
        return (self.seq_len + self.tile_size - 1) // self.tile_size

    @property
    def tile_indices(self) -> tuple[int, ...]:
        return tuple(range(self.n_tiles))

    def bounds(self, tile: int) -> tuple[int, int]:
        """Half-open ``[start, stop)`` row range of one block."""
        self._check_tile(tile)
        start = tile * self.tile_size
        return start, min(start + self.tile_size, self.seq_len)

    def rows(self, tile: int) -> range:
        start, stop = self.bounds(tile)
        return range(start, stop)

    def tile_len(self, tile: int) -> int:
        start, stop = self.bounds(tile)
        return stop - start

    def last_tile_is_partial(self) -> bool:
        return self.seq_len % self.tile_size != 0

    def tile_of_row(self, row: int) -> int:
        if not 0 <= row < self.seq_len:
            raise TileSelectionError(f"row {row} outside [0, {self.seq_len})")
        return row // self.tile_size

    def _check_tile(self, tile: int) -> None:
        if not isinstance(tile, int) or isinstance(tile, bool):
            raise TileSelectionError(f"tile index must be an int, got {tile!r}")
        if not 0 <= tile < self.n_tiles:
            raise TileSelectionError(f"tile {tile} outside [0, {self.n_tiles})")

    def partition_errors(self) -> list[str]:
        """Return every way this grid fails to partition the sequence exactly."""
        errors: list[str] = []
        if self.n_tiles < 1:
            errors.append("no tiles")
            return errors
        expected_start = 0
        for tile in range(self.n_tiles):
            start, stop = self.bounds(tile)
            if start != expected_start:
                errors.append(f"tile {tile} starts at {start}, expected {expected_start}")
            if stop <= start:
                errors.append(f"tile {tile} is empty")
            expected_start = stop
        if expected_start != self.seq_len:
            errors.append(f"coverage ends at {expected_start}, expected {self.seq_len}")
        return errors

    def assert_partition(self) -> None:
        errors = self.partition_errors()
        if errors:
            raise TileSelectionError("; ".join(errors))


@dataclass(frozen=True)
class Selection:
    """Per-query-block selection of key/value blocks (possibly ragged)."""

    grid: TileGrid
    allowed: tuple[tuple[int, ...], ...]
    keep: int | None = None

    def __post_init__(self) -> None:
        if self.keep is not None:
            if not isinstance(self.keep, int) or isinstance(self.keep, bool):
                raise TileSelectionError(f"keep must be an int, got {self.keep!r}")
            if not 1 <= self.keep <= self.grid.n_tiles:
                raise TileSelectionError(
                    f"keep={self.keep} outside [1, {self.grid.n_tiles}]")
        if len(self.allowed) != self.grid.n_tiles:
            raise TileSelectionError(
                f"selection covers {len(self.allowed)} query blocks, grid has "
                f"{self.grid.n_tiles}")
        for query_tile, blocks in enumerate(self.allowed):
            self._check_blocks(query_tile, blocks)

    def _check_blocks(self, query_tile: int, blocks: Sequence[int]) -> None:
        if not 1 <= len(blocks) <= self.grid.n_tiles:
            raise TileSelectionError(
                f"query block {query_tile} keeps {len(blocks)} key blocks, "
                f"expected 1..{self.grid.n_tiles}")
        if self.keep is not None and len(blocks) != self.keep:
            raise TileSelectionError(
                f"query block {query_tile} keeps {len(blocks)} key blocks, "
                f"expected the uniform {self.keep}")
        previous = -1
        for block in blocks:
            if not isinstance(block, int) or isinstance(block, bool):
                raise TileSelectionError(
                    f"query block {query_tile} has non-int key block {block!r}")
            if not 0 <= block < self.grid.n_tiles:
                raise TileSelectionError(
                    f"query block {query_tile} selects key block {block} outside "
                    f"[0, {self.grid.n_tiles})")
            if block <= previous:
                raise TileSelectionError(
                    f"query block {query_tile} key blocks must be strictly "
                    f"ascending, got {tuple(blocks)}")
            previous = block

    def rows(self, query_tile: int) -> tuple[int, ...]:
        """The key rows this query block may attend to, ascending."""
        self.grid._check_tile(query_tile)
        rows: list[int] = []
        for block in self.allowed[query_tile]:
            rows.extend(self.grid.rows(block))
        return tuple(rows)

    def as_row_mask(self) -> tuple[tuple[bool, ...], ...]:
        """``[seq_len][seq_len]`` boolean mask built from block membership."""
        grid = self.grid
        mask: list[tuple[bool, ...]] = []
        for query_tile in range(grid.n_tiles):
            allowed_rows = set(self.rows(query_tile))
            row = tuple(index in allowed_rows for index in range(grid.seq_len))
            for _ in grid.rows(query_tile):
                mask.append(row)
        return tuple(mask)

    def kept_blocks(self) -> tuple[int, ...]:
        """Key-block count per query block."""
        return tuple(len(blocks) for blocks in self.allowed)

    def is_dense(self) -> bool:
        return all(len(blocks) == self.grid.n_tiles for blocks in self.allowed)

    def assert_not_dense(self, *, sparsity: float) -> None:
        """Refuse a selection that silently degenerates to dense attention.

        A single-block grid is degenerate rather than a dense substitution: with
        only one block there is nothing to sparsify, so it is allowed.  Counting
        is only meaningful once the grid has at least two blocks.
        """
        if DENSE_SELECTION_FORBIDDEN and self.grid.n_tiles > 1 \
                and self.is_dense() and sparsity > 0.0:
            raise DenseSelectionError(
                f"sparsity={sparsity!r} but query blocks keep all "
                f"{self.grid.n_tiles} key blocks: that is dense attention, which "
                "this lane must not substitute for trained VSA")


class DenseSelectionError(TileSelectionError):
    """The selection degenerates to dense attention."""


def select_blocks(scores: Sequence[float], keep: int) -> tuple[int, ...]:
    """Deterministic top-``keep`` block indices (equal scores keep lower index)."""
    values = [float(score) for score in scores]
    if not values:
        raise TileSelectionError("cannot select from an empty score row")
    if not 1 <= keep <= len(values):
        raise TileSelectionError(f"keep={keep} outside [1, {len(values)}]")
    for score in values:
        if score != score or score in (float("inf"), float("-inf")):
            raise TileSelectionError(f"scores must be finite, got {score!r}")
    order = sorted(range(len(values)), key=lambda index: (-values[index], index))
    return tuple(sorted(order[:keep]))


def build_selection(
    scores: Sequence[Sequence[float]],
    n_rows: int,
    tile_size: int,
    sparsity: float,
) -> Selection:
    """Build a validated selection from per-query-block key-block scores.

    The keep count is the source-proven upstream rule ``ceil((1-sparsity)*n)``
    clamped to ``[1, n]`` (see ``v2_contract.keep_blocks``).
    """
    if len(scores) != (n_rows + tile_size - 1) // tile_size:
        raise TileSelectionError(
            f"score rows {len(scores)} do not match "
            f"ceil({n_rows}/{tile_size}) query blocks")
    grid = TileGrid(n_rows, tile_size)
    keep = keep_blocks(grid.n_tiles, sparsity)
    allowed = tuple(select_blocks(row, keep) for row in scores)
    selection = Selection(grid=grid, allowed=allowed, keep=keep)
    selection.assert_not_dense(sparsity=sparsity)
    return selection


# ---------------------------------------------------------------------------
# Reference score (explicitly not the trained rule)
# ---------------------------------------------------------------------------


def _mean_rows(rows: Sequence[int], tensor: Sequence[Sequence[Sequence[float]]]) -> list[list[float]]:
    """Mean over ``rows`` for each (head, dim) of a ``[seq][heads][dim]`` tensor."""
    first = rows[0]
    heads = len(tensor[first])
    dim = len(tensor[first][0])
    pooled = [[0.0] * dim for _ in range(heads)]
    for row in rows:
        vector_row = tensor[row]
        if len(vector_row) != heads:
            raise TileSelectionError("inconsistent head count across rows")
        for head in range(heads):
            vector = vector_row[head]
            if len(vector) != dim:
                raise TileSelectionError("inconsistent head dim across rows")
            pooled_head = pooled[head]
            for index, value in enumerate(vector):
                pooled_head[index] += value
    scale = 1.0 / len(rows)
    return [[value * scale for value in head] for head in pooled]


def reference_tile_scores(
    q: Sequence[Sequence[Sequence[float]]],
    k: Sequence[Sequence[Sequence[float]]],
    *,
    scale: float,
) -> tuple[tuple[float, ...], ...]:
    """Mean-pooled scaled QK between every (query block, key block) pair.

    REFERENCE ONLY.  The trained FastH3 VSA score is not vendored; this policy
    keeps the reference executable and testable, nothing more.
    """
    if len(q) != len(k):
        raise TileSelectionError(f"q rows {len(q)} != k rows {len(k)}")
    if len(q) < 1:
        raise TileSelectionError("q/k must be non-empty")
    heads = len(q[0])
    if heads < 1 or len(q[0][0]) < 1:
        raise TileSelectionError("q/k rows must carry at least one head of width >= 1")
    tile_size = 64
    grid = TileGrid(len(q), tile_size)
    pooled_q = [_mean_rows(list(grid.rows(tile)), q) for tile in grid.tile_indices]
    pooled_k = [_mean_rows(list(grid.rows(tile)), k) for tile in grid.tile_indices]
    scores: list[tuple[float, ...]] = []
    for query_tile in grid.tile_indices:
        row: list[float] = []
        for key_tile in grid.tile_indices:
            total = 0.0
            for head in range(heads):
                q_head = pooled_q[query_tile][head]
                k_head = pooled_k[key_tile][head]
                dot = 0.0
                for index in range(len(q_head)):
                    dot += q_head[index] * k_head[index]
                total += dot * scale
            row.append(total / heads)
        scores.append(tuple(row))
    return tuple(scores)


@dataclass(frozen=True)
class SegmentLayout:
    """Prefix segment lengths carried as ``vsa_h3_prefix_segments``."""

    lengths: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.lengths:
            raise TileSelectionError("segment layout needs at least one segment")
        for length in self.lengths:
            if not isinstance(length, int) or isinstance(length, bool) or length < 1:
                raise TileSelectionError(f"segment lengths must be positive ints, got {length!r}")

    @property
    def boundaries(self) -> tuple[int, ...]:
        total = 0
        values: list[int] = []
        for length in self.lengths:
            total += length
            values.append(total)
        return tuple(values)

    def segment_of_row(self, row: int) -> int:
        start = 0
        for index, length in enumerate(self.lengths):
            if start <= row < start + length:
                return index
            start += length
        raise TileSelectionError(f"row {row} outside the segment layout")

    def contains(self, row: int) -> bool:
        return 0 <= row < sum(self.lengths)


def restrict_to_segments(
    selection: Selection,
    segments: SegmentLayout,
) -> Selection:
    """Keep only key blocks that belong wholly to the query block's segment.

    The pinned transformer passes ``vsa_h3_prefix_segments`` to the backend and
    describes "segment-pure prefix chunks"; keeping queries inside their own
    segment is the local reading of that.  It is *not* verified against the
    unvendored operator, so the reference exposes it as an explicit option.
    """
    grid = selection.grid
    if grid.seq_len != sum(segments.lengths):
        raise TileSelectionError(
            f"segment lengths sum to {sum(segments.lengths)}, grid has {grid.seq_len} rows")
    allowed: list[tuple[int, ...]] = []
    for query_tile in grid.tile_indices:
        segment = segments.segment_of_row(grid.bounds(query_tile)[0])
        segment_start = 0 if segment == 0 else segments.boundaries[segment - 1]
        segment_stop = segments.boundaries[segment]
        kept = tuple(
            block for block in selection.allowed[query_tile]
            if grid.bounds(block)[0] >= segment_start and grid.bounds(block)[1] <= segment_stop
        )
        if not kept:
            raise TileSelectionError(
                f"query block {query_tile} keeps no key block inside its own segment")
        allowed.append(kept)
    return Selection(grid=grid, allowed=tuple(allowed))


__all__ = [
    "DENSE_SELECTION_FORBIDDEN",
    "DenseSelectionError",
    "REFERENCE_SCORE_UNVERIFIED",
    "SegmentLayout",
    "Selection",
    "TileGrid",
    "TileSelectionError",
    "build_selection",
    "reference_tile_scores",
    "restrict_to_segments",
    "select_blocks",
]