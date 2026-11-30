#!/usr/bin/env python3
"""Executable reference masked attention for the FastH3 V2 VSA lane.

This is the numeric half of the offline lane: given Q/K/V and a block selection,
compute the exact non-causal masked-softmax attention in pure Python, with no
torch/numpy/CANN dependency.  It is the oracle the host-side operator is
compared against once the unvendored trained VSA kernel exists.

Guarantees that are actually tested
-----------------------------------
* exact formula: ``softmax(scale * q @ k^T over allowed keys) @ v`` per head,
  with a numerically stable max subtraction and ``math.fsum`` sums;
* an unselected key block contributes exactly zero: perturbing V rows inside
  unselected blocks leaves the output bit-identical;
* when the selection covers every block the result equals the dense reference;
* a dense selection cannot be passed through the sparse path by accident
  (``allow_dense_reference`` is required, and only for equivalence tests);
* the block path and an independent mask-matrix path agree to 1e-15.

What this is NOT
----------------
The trained FastH3 VSA operator.  The upstream implementation
(``vllm_omni/model_executor/models/minimax_h3/attention/fastvideo_h3.py``) is not
vendored here, so neither its tile score nor its learned compression gate is
reproduced.  This reference carries the block-sparse masked-softmax contract
only; see ``VSA_UNVERIFIED`` in ``upstream_contract``.
"""

from __future__ import annotations

import math
from typing import Final, Sequence

from vsa_tiles import (
    DenseSelectionError,
    Selection,
    SegmentLayout,
    TileGrid,
    TileSelectionError,
)

FLOAT_TOLERANCE: Final = 1e-15


def _check_tensor(tensor: Sequence[Sequence[Sequence[float]]], name: str) -> int:
    if not isinstance(tensor, Sequence) or len(tensor) < 1:
        raise TileSelectionError(f"{name} must be a non-empty [seq][heads][dim] sequence")
    heads = len(tensor[0])
    if heads < 1:
        raise TileSelectionError(f"{name} rows must carry at least one head")
    dim = len(tensor[0][0])
    if dim < 1:
        raise TileSelectionError(f"{name} head vectors must be non-empty")
    for row_index, row in enumerate(tensor):
        if len(row) != heads:
            raise TileSelectionError(f"{name}[{row_index}] has {len(row)} heads, expected {heads}")
        for head_index, vector in enumerate(row):
            if len(vector) != dim:
                raise TileSelectionError(
                    f"{name}[{row_index}][{head_index}] has width {len(vector)}, "
                    f"expected {dim}")
    return heads


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return math.fsum(a * b for a, b in zip(left, right))


def masked_attention(
    q: Sequence[Sequence[Sequence[float]]],
    k: Sequence[Sequence[Sequence[float]]],
    v: Sequence[Sequence[Sequence[float]]],
    selection: Selection,
    *,
    scale: float | None = None,
    segments: SegmentLayout | None = None,
    allow_dense_reference: bool = False,
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """Non-causal block-sparse masked attention over the selected key blocks."""
    heads = _check_tensor(q, "q")
    _check_tensor(k, "k")
    _check_tensor(v, "v")
    seq_len = len(q)
    if len(k) != seq_len or len(v) != seq_len:
        raise TileSelectionError(
            f"q/k/v lengths differ: {len(q)}/{len(k)}/{len(v)}")
    if selection.grid.seq_len != seq_len:
        raise TileSelectionError(
            f"selection grid covers {selection.grid.seq_len} rows, tensors have {seq_len}")
    dim = len(q[0][0])
    if scale is None:
        scale = dim ** -0.5
    if not math.isfinite(scale) or scale == 0.0:
        raise TileSelectionError(f"scale must be a finite non-zero float, got {scale!r}")
    if selection.is_dense():
        if not allow_dense_reference:
            raise DenseSelectionError(
                "the selection covers every key block; the sparse reference must not "
                "be used as a silent dense path (pass allow_dense_reference=True only "
                "for the explicit equivalence test)")
        if not 0 < len(selection.rows(0)) <= seq_len:
            raise TileSelectionError("dense selection does not cover the sequence")

    output: list[list[list[float]]] = [
        [[0.0] * dim for _ in range(heads)] for _ in range(seq_len)
    ]
    for query_row in range(seq_len):
        query_tile = selection.grid.tile_of_row(query_row)
        key_rows = selection.rows(query_tile)
        if segments is not None:
            segment = segments.segment_of_row(query_row)
            key_rows = tuple(
                row for row in key_rows if segments.segment_of_row(row) == segment)
            if not key_rows:
                raise TileSelectionError(
                    f"query row {query_row} keeps no key row inside its segment")
        q_row = q[query_row]
        for head in range(heads):
            q_head = q_row[head]
            scores = [
                scale * _dot(q_head, k[key_row][head]) for key_row in key_rows
            ]
            row_max = max(scores)
            exponentials = [math.exp(score - row_max) for score in scores]
            denominator = math.fsum(exponentials)
            if not denominator > 0.0 or not math.isfinite(denominator):
                raise TileSelectionError(
                    f"row {query_row} head {head} has a degenerate denominator")
            weights = [value / denominator for value in exponentials]
            for key_row, weight in zip(key_rows, weights):
                value = v[key_row][head]
                target = output[query_row][head]
                for index, component in enumerate(value):
                    target[index] += weight * component
    return tuple(tuple(tuple(value for value in head) for head in row) for row in output)


def masked_attention_mask(
    q: Sequence[Sequence[Sequence[float]]],
    k: Sequence[Sequence[Sequence[float]]],
    v: Sequence[Sequence[Sequence[float]]],
    mask: Sequence[Sequence[bool]],
    *,
    scale: float | None = None,
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """Independent mask-matrix implementation used only to cross-check the block path.

    Masked entries are excluded from the softmax denominator and numerator, which
    is the same contract as the block path but computed from a full ``[seq][seq]``
    mask instead of block lists.
    """
    heads = _check_tensor(q, "q")
    _check_tensor(k, "k")
    _check_tensor(v, "v")
    seq_len = len(q)
    if len(mask) != seq_len:
        raise TileSelectionError(f"mask has {len(mask)} rows, expected {seq_len}")
    for row_index, row in enumerate(mask):
        if len(row) != seq_len:
            raise TileSelectionError(
                f"mask row {row_index} has {len(row)} entries, expected {seq_len}")
        if not any(row):
            raise TileSelectionError(f"mask row {row_index} keeps no key")
    dim = len(q[0][0])
    if scale is None:
        scale = dim ** -0.5
    output: list[list[list[float]]] = [
        [[0.0] * dim for _ in range(heads)] for _ in range(seq_len)
    ]
    for query_row in range(seq_len):
        key_rows = [index for index, keep in enumerate(mask[query_row]) if keep]
        for head in range(heads):
            q_head = q[query_row][head]
            scores = [scale * _dot(q_head, k[key_row][head]) for key_row in key_rows]
            row_max = max(scores)
            exponentials = [math.exp(score - row_max) for score in scores]
            denominator = math.fsum(exponentials)
            weights = [value / denominator for value in exponentials]
            target = output[query_row][head]
            for key_row, weight in zip(key_rows, weights):
                value = v[key_row][head]
                for index, component in enumerate(value):
                    target[index] += weight * component
    return tuple(tuple(tuple(value for value in head) for head in row) for row in output)


def mask_from_selection(
    selection: Selection,
    segments: SegmentLayout | None = None,
) -> tuple[tuple[bool, ...], ...]:
    """Boolean ``[seq][seq]`` mask from a selection, optionally segment-pure.

    When ``segments`` is given, key rows that belong to another segment than the
    query row are excluded, exactly as :func:`masked_attention` does.  This keeps
    the independent mask path a faithful cross-check.
    """
    grid = selection.grid
    if segments is not None and sum(segments.lengths) != grid.seq_len:
        raise TileSelectionError(
            f"segment lengths sum to {sum(segments.lengths)}, grid has {grid.seq_len}")
    mask: list[tuple[bool, ...]] = []
    for query_tile in grid.tile_indices:
        rows = set(selection.rows(query_tile))
        for query_row in grid.rows(query_tile):
            if segments is None:
                allowed = rows
            else:
                segment = segments.segment_of_row(query_row)
                allowed = {
                    row for row in rows if segments.segment_of_row(row) == segment
                }
            if not allowed:
                raise TileSelectionError(
                    f"query row {query_row} keeps no key row")
            mask.append(tuple(index in allowed for index in range(grid.seq_len)))
    return tuple(mask)


def dense_attention(
    q: Sequence[Sequence[Sequence[float]]],
    k: Sequence[Sequence[Sequence[float]]],
    v: Sequence[Sequence[Sequence[float]]],
    *,
    scale: float | None = None,
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """Full non-causal attention; the equivalence target for a full selection.

    This is a *reference* for tests only.  The V2 lane never runs it as a
    substitute for the trained VSA operator.
    """
    heads = _check_tensor(q, "q")
    _check_tensor(k, "k")
    _check_tensor(v, "v")
    seq_len = len(q)
    if len(k) != seq_len or len(v) != seq_len:
        raise TileSelectionError("q/k/v lengths differ")
    dim = len(q[0][0])
    if scale is None:
        scale = dim ** -0.5
    output: list[list[list[float]]] = [
        [[0.0] * dim for _ in range(heads)] for _ in range(seq_len)
    ]
    for query_row in range(seq_len):
        for head in range(heads):
            q_head = q[query_row][head]
            scores = [scale * _dot(q_head, k[key_row][head]) for key_row in range(seq_len)]
            row_max = max(scores)
            exponentials = [math.exp(score - row_max) for score in scores]
            denominator = math.fsum(exponentials)
            weights = [value / denominator for value in exponentials]
            target = output[query_row][head]
            for key_row, weight in enumerate(weights):
                value = v[key_row][head]
                for index, component in enumerate(value):
                    target[index] += weight * component
    return tuple(tuple(tuple(value for value in head) for head in row) for row in output)


def compare_nested(
    left: Sequence[Sequence[Sequence[float]]],
    right: Sequence[Sequence[Sequence[float]]],
    *,
    tolerance: float = FLOAT_TOLERANCE,
) -> dict[str, object]:
    """Structural + numeric comparison with per-element margins."""
    if len(left) != len(right):
        raise TileSelectionError(f"row count differs: {len(left)} vs {len(right)}")
    max_abs = 0.0
    elements = 0
    for left_row, right_row in zip(left, right):
        if len(left_row) != len(right_row):
            raise TileSelectionError("head count differs")
        for left_head, right_head in zip(left_row, right_row):
            if len(left_head) != len(right_head):
                raise TileSelectionError("head width differs")
            for left_value, right_value in zip(left_head, right_head):
                max_abs = max(max_abs, abs(left_value - right_value))
                elements += 1
    return {"elements": elements, "max_abs_error": max_abs,
            "within_tolerance": max_abs <= tolerance, "tolerance": tolerance}


def lcg_values(count: int, *, seed: int = 20261201) -> list[float]:
    """Deterministic pseudo-random floats in [-1, 1] (no numpy needed)."""
    state = seed & 0xFFFFFFFF
    values: list[float] = []
    for _ in range(count):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        values.append((state / 0x3FFFFFFF) - 1.0)
    return values


def synth_tensors(
    seq_len: int,
    heads: int,
    dim: int,
    *,
    seed: int = 20261201,
) -> dict[str, tuple[tuple[tuple[float, ...], ...], ...]]:
    """Deterministic q/k/v for reference tests and host golden vectors."""
    count = seq_len * heads * dim

    def build(offset: int) -> tuple[tuple[tuple[float, ...], ...], ...]:
        values = lcg_values(count, seed=seed + offset)
        rows: list[tuple[tuple[float, ...], ...]] = []
        cursor = 0
        for _ in range(seq_len):
            row: list[tuple[float, ...]] = []
            for _ in range(heads):
                row.append(tuple(values[cursor:cursor + dim]))
                cursor += dim
            rows.append(tuple(row))
        return tuple(rows)

    return {"q": build(0), "k": build(1), "v": build(2)}


def golden_case(
    *,
    seq_len: int = 256,
    heads: int = 2,
    dim: int = 8,
    sparsity: float = 0.8,
    tile_size: int = 64,
    segments: SegmentLayout | None = None,
) -> dict[str, object]:
    """A complete reference case: tensors, selection, mask, output, digest.

    The dict is JSON-serialisable so a host can ship it to a comparison script.
    The selection uses :func:`vsa_tiles.reference_tile_scores`, which is an
    explicit stand-in policy (``REFERENCE_SCORE_UNVERIFIED``), not the trained
    FastH3 VSA score.  The exact H3 operator is replayed separately in
    ``vsa_h3_replay``; this module remains the flat-tile masked-softmax oracle.
    """
    from vsa_tiles import build_selection, reference_tile_scores

    tensors = synth_tensors(seq_len, heads, dim)
    grid = TileGrid(seq_len, tile_size)
    scores = reference_tile_scores(tensors["q"], tensors["k"], scale=dim ** -0.5)
    selection = build_selection(scores, seq_len, tile_size, sparsity)
    output = masked_attention(tensors["q"], tensors["k"], tensors["v"], selection,
                              scale=dim ** -0.5, segments=segments)
    mask = mask_from_selection(selection, segments)
    check = compare_nested(
        output,
        masked_attention_mask(tensors["q"], tensors["k"], tensors["v"], mask,
                              scale=dim ** -0.5),
        tolerance=FLOAT_TOLERANCE,
    )
    return {
        "seq_len": seq_len,
        "heads": heads,
        "dim": dim,
        "tile_size": tile_size,
        "sparsity": sparsity,
        "keep_blocks": selection.keep,
        "kept_blocks_per_query": selection.kept_blocks(),
        "selection": [list(blocks) for blocks in selection.allowed],
        "mask": mask,
        "q": tensors["q"],
        "k": tensors["k"],
        "v": tensors["v"],
        "output": output,
        "block_path_vs_mask_path": check,
        "segments": None if segments is None else list(segments.lengths),
        "reference_score_unverified": True,
    }


__all__ = [
    "FLOAT_TOLERANCE",
    "mask_from_selection",
    "compare_nested",
    "dense_attention",
    "golden_case",
    "lcg_values",
    "masked_attention",
    "masked_attention_mask",
    "synth_tensors",
]