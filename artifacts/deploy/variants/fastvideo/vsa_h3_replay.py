#!/usr/bin/env python3
"""Independent replay of the pinned MiniMax-H3 VSA operator (source-proven).

Pinned upstream sources (all downloaded, git-blob-verified and vendored under
``upstream_vllm_omni/`` and ``upstream_fastvideo_kernel/``; see their
PROVENANCE.json files):

* vLLM-Omni @ ``8656334235dcd1c034dc61443fbcf6e3c4550ce3``
  - ``vllm_omni/diffusion/models/minimax_h3/attention/fastvideo_h3.py``
    (``MiniMaxH3VSAImpl``: H3 geometry, tile scores, block map, gate residual)
  - ``vllm_omni/diffusion/attention/backends/fastvideo_vsa.py``
    (``FastVideoVSAImpl``: tiling, gate plumbing, provider resolution)
  - ``vllm_omni/diffusion/attention/ops/block_sparse.py``
    (``mean_pool_tiles``, ``build_prefix_dense_block_map``, dispatch)
  - ``vllm_omni/diffusion/attention/ops/video_tiles.py``
    (3-D tile partition, variable block sizes, non-pad/untile)
* fastvideo-kernel ``0.3.4`` (PyPI sdist sha256
  ``e6c3fb2d4e9615d07ac81de3bc821e3c9224bc21e9d83be734e0cefcb379ef5c``,
  pinned by the vLLM-Omni ``[vsa]`` extra as ``fastvideo-kernel==0.3.4``)
  - ``fastvideo_kernel/block_sparse_attn.py`` (bool block_map -> q2k indices)
  - ``fastvideo_kernel/triton_kernels/block_sparse_attn_triton.py``
    (64x64 block-sparse forward: softmax over the selected blocks' valid rows;
    invalid columns masked to -inf; no other attention mask)

What this module reproduces, exactly
------------------------------------
1. H3 tile geometry at ``vsa_h3_tile_size=64``: prefix segments split into
   64-element blocks, target video tiled as a 3-D ``(4,4,4)`` cube grid, the
   packed row order ``prefix ++ video``, ``non_pad``/``untile`` bookkeeping, and
   the exact row-order restoration after attention.
2. Tile scores: per-block mean pooling (BSHD, FP32 accumulation upstream) of
   Q and K, then ``q_pool @ k_pool^T * softmax_scale`` per head.
3. Block selection, **per head**: for each (head, query block) and region,
   ``count = max(1, min(ceil(rate * n), n))`` with ``rate = 1 - sparsity`` for
   the target region (``vsa_h3_ref_keep_rate`` is ``None`` for V2, so no
   separate reference rate); every query attends all prefix key blocks, and
   every prefix query block attends all key blocks.  The selection is read from
   that head's own tile scores: the pinned kernel indexes its key-block list as
   ``[batch, head, query block]`` (``block_sparse_attn_triton.py``
   ``meta_base = ((b * H + h) * q_tiles + q_blk)``;
   ``triton_kernels/index.py::map_to_index`` stores per ``(b, h, q)``), so heads
   may select different blocks for the same query block.
4. Attention, **per head**: for each query row and head, softmax over that
   head's selected blocks' valid rows only (variable block sizes), non-causal,
   ``head_dim**-0.5`` scale.
5. The learned compression gate, **per head**:
   ``compressed[head][b] = softmax(scores[head][b], dim=-1) @ v_pool[:, head]``
   is a per-(head, query-block) vector; every row in the block adds
   ``gate[row][head] * compressed[head][block]``. That term is dense over *all*
   blocks, including blocks the sparse attention did not select.

Per-head routing history: an earlier revision of this replay took the key rows
from head 0's block mask for every head.  The compression gate was already
indexed per head (``scores[head][qb]``, ``v_pool[kb][head]``), so that defect did
not cancel; any input whose heads select different blocks was replayed against
head 0's selection.  Selection and attention now both index ``mask[head]``, and
the tests pin multi-head output equal to the assembly of independent single-head
replays.

What this module does NOT reproduce
-----------------------------------
Kernel-internal numerics: the Triton forward runs BF16 dot products with an
FP32 accumulator, ``exp2`` softmax with ``log2(e)`` folding, and BF16 ``p`` in
the PV dot; this replay is Python double precision. Mask/selection semantics are
identical, but element-wise agreement with the GPU kernel needs a BF16-emulating
run, not this reference. Provider differences (FlashInfer tile64 vs the Triton
path) are likewise outside the replay. See ``REPLAY_LIMITS``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Sequence

#: Block size the V2 release pins (``vsa_tile_size=64``).
H3_TILE_SIZE: Final = 64

#: The 3-D video tile shape the H3 VSA geometry uses (``block_size=(4,4,4)``).
H3_VIDEO_TILE: Final[tuple[int, int, int]] = (4, 4, 4)

#: Element count of one H3 VSA block / prefix chunk.
H3_BLOCK_ELEMENTS: Final = 64

#: Pinned fastvideo-kernel version required by the upstream vLLM-Omni ``[vsa]``.
FASTVIDEO_KERNEL_VERSION: Final = "0.3.4"

#: torch.topk tie-breaking is not documented by the upstream operator; when tile
#: scores are exactly equal this replay keeps the lower block index. Real runs
#: use BF16 scores, where exact ties are rare but not impossible.
TOPK_TIE_BREAK_UNSPECIFIED: Final = True

REPLAY_LIMITS: Final[tuple[str, ...]] = (
    "double-precision replay, not the BF16/FP32-accumulator Triton kernel",
    "torch.topk tie order is unspecified upstream; replay uses lower index",
    "FlashInfer tile64 and FastVideo Triton providers share the mask semantics "
    "proven from the Python router + kernel source, but their numerics differ",
    "the replay models a single packed document (B=1) with Sq == Skv",
)


class H3ReplayError(ValueError):
    """The requested geometry or tensors violate the pinned H3 VSA contract."""


# ---------------------------------------------------------------------------
# Geometry (video_tiles.py + fastvideo_h3.py::_get_h3_tile_metadata)
# ---------------------------------------------------------------------------


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def video_tile_partition(video_shape: Sequence[int], tile: Sequence[int] = H3_VIDEO_TILE) -> tuple[int, ...]:
    """``get_tile_partition_indices``: flattened video row ids grouped by 3-D tile."""
    _check_shape(video_shape, "video_shape")
    _check_shape(tile, "tile")
    t_size, h_size, w_size = (int(value) for value in video_shape)
    t_tile, h_tile, w_tile = (int(value) for value in tile)
    rows: list[int] = []
    for tile_t in range(_ceil_div(t_size, t_tile)):
        for tile_h in range(_ceil_div(h_size, h_tile)):
            for tile_w in range(_ceil_div(w_size, w_tile)):
                for t in range(tile_t * t_tile, min((tile_t + 1) * t_tile, t_size)):
                    for h in range(tile_h * h_tile, min((tile_h + 1) * h_tile, h_size)):
                        for w in range(tile_w * w_tile, min((tile_w + 1) * w_tile, w_size)):
                            rows.append((t * h_size + h) * w_size + w)
    return tuple(rows)


def video_block_sizes(video_shape: Sequence[int], tile: Sequence[int] = H3_VIDEO_TILE) -> tuple[int, ...]:
    """``construct_variable_block_sizes``: valid rows per 3-D video tile."""
    _check_shape(video_shape, "video_shape")
    _check_shape(tile, "tile")
    sizes_per_axis: list[list[int]] = []
    for dim_len, tile_dim in zip(video_shape, tile):
        dim_len, tile_dim = int(dim_len), int(tile_dim)
        count = _ceil_div(dim_len, tile_dim)
        values = [tile_dim] * count
        remainder = dim_len - (count - 1) * tile_dim
        values[-1] = remainder if remainder > 0 else tile_dim
        sizes_per_axis.append(values)
    sizes: list[int] = []
    for t_val in sizes_per_axis[0]:
        for h_val in sizes_per_axis[1]:
            for w_val in sizes_per_axis[2]:
                sizes.append(t_val * h_val * w_val)
    return tuple(sizes)


def prefix_block_sizes(prefix_segments: Sequence[int], block_elements: int = H3_BLOCK_ELEMENTS) -> tuple[int, ...]:
    """``_get_h3_tile_metadata`` prefix split: 64-element chunks + final remainder."""
    sizes: list[int] = []
    for segment in prefix_segments:
        if not isinstance(segment, int) or isinstance(segment, bool) or segment < 0:
            raise H3ReplayError(f"prefix segments must be nonnegative ints, got {segment!r}")
        if segment == 0:
            continue
        full, remainder = divmod(segment, block_elements)
        sizes.extend([block_elements] * full)
        if remainder:
            sizes.append(remainder)
    return tuple(sizes)


def non_pad_index(block_sizes: Sequence[int], block_elements: int = H3_BLOCK_ELEMENTS) -> tuple[int, ...]:
    """``get_non_pad_index``: padded positions that hold valid rows."""
    positions: list[int] = []
    for block, size in enumerate(block_sizes):
        if not 1 <= size <= block_elements:
            raise H3ReplayError(f"block {block} has invalid size {size}")
        positions.extend(range(block * block_elements, block * block_elements + size))
    return tuple(positions)


def untile_index(partition: Sequence[int], non_pad: Sequence[int]) -> tuple[int, ...]:
    """``non_pad[argsort(partition)]``: padded position of every original row."""
    total = len(partition)
    if sorted(partition) != list(range(total)):
        raise H3ReplayError("partition must be a permutation of the packed rows")
    original_to_padded = [0] * total
    for padded_pos, original_row in enumerate(partition):
        original_to_padded[original_row] = padded_pos
    return tuple(non_pad[original_to_padded[row]] for row in range(total))


def _check_shape(shape: Sequence[int], name: str) -> None:
    if not isinstance(shape, Sequence) or len(shape) < 1:
        raise H3ReplayError(f"{name} must be a non-empty sequence, got {shape!r}")
    for value in shape:
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise H3ReplayError(f"{name} entries must be positive ints, got {shape!r}")


# ---------------------------------------------------------------------------
# Layout plan (fastvideo_h3.py::_forward_h3, tile64 branch)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class H3VsaLayout:
    """The tile64 VSA plan one DiT attention call runs with."""

    prefix_segments: tuple[int, ...]
    video_shape: tuple[int, int, int]
    sparsity: float
    tile_size: int
    ref_keep_rate: float | None
    prefix_blocks: int
    video_blocks: int
    logical_blocks: int
    sizes: tuple[int, ...]
    partition: tuple[int, ...]
    non_pad: tuple[int, ...]
    untile: tuple[int, ...]
    span: tuple[int, int]
    rate: float
    topk: int

    @property
    def prefix_rows(self) -> int:
        return sum(self.prefix_segments)

    @property
    def video_rows(self) -> int:
        return math.prod(self.video_shape)

    @property
    def rows(self) -> int:
        return self.prefix_rows + self.video_rows

    @property
    def padded_rows(self) -> int:
        return self.logical_blocks * self.tile_size

    def receipt(self) -> dict[str, object]:
        return {
            "prefix_segments": list(self.prefix_segments),
            "video_shape": list(self.video_shape),
            "sparsity": self.sparsity,
            "tile_size": self.tile_size,
            "ref_keep_rate": self.ref_keep_rate,
            "prefix_blocks": self.prefix_blocks,
            "video_blocks": self.video_blocks,
            "logical_blocks": self.logical_blocks,
            "sizes": list(self.sizes),
            "span": list(self.span),
            "rate": self.rate,
            "topk": self.topk,
            "rows": self.rows,
            "padded_rows": self.padded_rows,
        }


def build_h3_vsa_layout(
    prefix_segments: Sequence[int],
    video_shape: Sequence[int],
    sparsity: float,
    *,
    tile_size: int = H3_TILE_SIZE,
    ref_keep_rate: float | None = None,
) -> H3VsaLayout:
    """Build and validate the pinned tile64 plan for one attention call."""
    if int(tile_size) != H3_TILE_SIZE:
        raise H3ReplayError(
            f"this replay covers the V2 tile size {H3_TILE_SIZE}; tile {tile_size} "
            "is the Omni P2 multi-region layout, a different operator")
    if not 0.0 <= float(sparsity) < 1.0:
        raise H3ReplayError(f"sparsity must lie in [0, 1), got {sparsity!r}")
    if ref_keep_rate is not None and not 0.0 <= float(ref_keep_rate) <= 1.0:
        raise H3ReplayError(f"ref_keep_rate must lie in [0, 1], got {ref_keep_rate!r}")
    segments = tuple(int(value) for value in prefix_segments)
    if not segments or any(value <= 0 for value in segments):
        raise H3ReplayError(f"prefix segments must be non-empty positive ints, got {segments!r}")
    shape = tuple(int(value) for value in video_shape)
    if len(shape) != 3:
        raise H3ReplayError(f"video_shape must be a 3-D latent grid, got {shape!r}")
    _check_shape(shape, "video_shape")

    prefix_sizes = prefix_block_sizes(segments)
    prefix_len = sum(segments)
    video_partition = video_tile_partition(shape)
    video_sizes = video_block_sizes(shape)
    if len(video_partition) != math.prod(shape):
        raise H3ReplayError("video tile partition does not cover the latent grid")
    if sum(video_sizes) != math.prod(shape):
        raise H3ReplayError("video block sizes do not sum to the latent volume")

    partition = tuple(range(prefix_len)) + tuple(row + prefix_len for row in video_partition)
    sizes = prefix_sizes + video_sizes
    non_pad = non_pad_index(sizes)
    untile = untile_index(partition, non_pad)
    total = prefix_len + math.prod(shape)
    if sum(sizes) != total or len(non_pad) != total or len(untile) != total:
        raise H3ReplayError(
            f"invalid H3 VSA geometry: prefix={segments}, video={shape}, "
            f"sizes_sum={sum(sizes)}, total={total}")

    prefix_blocks = len(prefix_sizes)
    video_blocks = len(video_sizes)
    span = (prefix_blocks, prefix_blocks + video_blocks)
    target_rate = 1.0 - float(sparsity)
    # Upstream: the V2 spec leaves vsa_h3_ref_keep_rate None, so the target rate
    # is used for every region; a non-None value is normalised 1-(1-ref) there.
    rate = target_rate if ref_keep_rate is None else 1.0 - (1.0 - float(ref_keep_rate))
    topk = max(1, min(math.ceil(rate * video_blocks), video_blocks))
    return H3VsaLayout(
        prefix_segments=segments,
        video_shape=shape,
        sparsity=float(sparsity),
        tile_size=int(tile_size),
        ref_keep_rate=None if ref_keep_rate is None else float(ref_keep_rate),
        prefix_blocks=prefix_blocks,
        video_blocks=video_blocks,
        logical_blocks=prefix_blocks + video_blocks,
        sizes=sizes,
        partition=partition,
        non_pad=non_pad,
        untile=untile,
        span=span,
        rate=rate,
        topk=topk,
    )


# ---------------------------------------------------------------------------
# Tile scores and block selection
# ---------------------------------------------------------------------------


def _check_tensor(tensor: Sequence[Sequence[Sequence[float]]], rows: int, name: str) -> tuple[int, int]:
    if len(tensor) != rows:
        raise H3ReplayError(f"{name} has {len(tensor)} rows, expected {rows}")
    heads = len(tensor[0])
    if heads < 1:
        raise H3ReplayError(f"{name} rows must carry at least one head")
    dim = len(tensor[0][0])
    if dim < 1:
        raise H3ReplayError(f"{name} head vectors must be non-empty")
    for row_index, row in enumerate(tensor):
        if len(row) != heads:
            raise H3ReplayError(f"{name}[{row_index}] has {len(row)} heads, expected {heads}")
        for head_index, vector in enumerate(row):
            if len(vector) != dim:
                raise H3ReplayError(
                    f"{name}[{row_index}][{head_index}] has width {len(vector)}, expected {dim}")
    return heads, dim


def _scatter_padded(
    rows: Sequence[Sequence[Sequence[float]]],
    layout: H3VsaLayout,
) -> list[list[list[float]]]:
    """``zeros[padded]; padded[non_pad] = rows[partition]`` with zero padding."""
    heads = len(rows[0])
    dim = len(rows[0][0])
    padded = [[[0.0] * dim for _ in range(heads)] for _ in range(layout.padded_rows)]
    for block_position, padded_pos in enumerate(layout.non_pad):
        padded[padded_pos] = [list(vector) for vector in rows[layout.partition[block_position]]]
    return padded


def _unscatter_padded(
    padded: Sequence[Sequence[Sequence[float]]],
    layout: H3VsaLayout,
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """``output[:, untile]``: restore original packed row order."""
    rows = [
        tuple(tuple(value for value in head) for head in padded[layout.untile[row]])
        for row in range(layout.rows)
    ]
    return tuple(rows)


def mean_pool_tiles(
    padded: Sequence[Sequence[Sequence[float]]],
    layout: H3VsaLayout,
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """Mean over each block's valid rows (FP32 accumulation upstream; double here)."""
    heads = len(padded[0])
    dim = len(padded[0][0])
    pooled: list[list[list[float]]] = []
    for block, size in enumerate(layout.sizes):
        start = block * layout.tile_size
        block_rows = padded[start:start + layout.tile_size][:size]
        head_means: list[list[float]] = []
        for head in range(heads):
            vector = [0.0] * dim
            for row in block_rows:
                for index, value in enumerate(row[head]):
                    vector[index] += value
            head_means.append([value / size for value in vector])
        pooled.append(head_means)
    return tuple(tuple(head) for head in pooled)


def tile_scores(
    q: Sequence[Sequence[Sequence[float]]],
    k: Sequence[Sequence[Sequence[float]]],
    layout: H3VsaLayout,
    *,
    scale: float | None = None,
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """``scores[b, h, qb, kb] = q_pool[b,h,qb,:] @ k_pool[b,h,kb,:] * scale``."""
    heads, dim = _check_tensor(q, layout.rows, "q")
    _check_tensor(k, layout.rows, "k")
    if scale is None:
        scale = dim ** -0.5
    if not math.isfinite(scale) or scale <= 0:
        raise H3ReplayError(f"scale must be finite and positive, got {scale!r}")
    q_pool = mean_pool_tiles(_scatter_padded(q, layout), layout)
    k_pool = mean_pool_tiles(_scatter_padded(k, layout), layout)
    scores: list[list[list[float]]] = []
    for head in range(heads):
        head_scores: list[list[float]] = []
        for qb in range(layout.logical_blocks):
            row: list[float] = []
            for kb in range(layout.logical_blocks):
                dot = math.fsum(
                    a * b for a, b in zip(q_pool[qb][head], k_pool[kb][head]))
                row.append(dot * scale)
            head_scores.append(row)
        scores.append(head_scores)
    return tuple(tuple(row for row in head_scores) for head_scores in scores)


def _spans_and_rates(layout: H3VsaLayout) -> tuple[tuple[int, int], ...]:
    return (layout.span,)


def block_map(
    scores: Sequence[Sequence[Sequence[float]]],
    layout: H3VsaLayout,
) -> tuple[tuple[tuple[bool, ...], ...], ...]:
    """Exact ``_build_h3_region_block_map`` (single batch, [heads, blocks, blocks]).

    The mask is per (head, query block): each head top-k's its own tile scores
    and then gets the shared dense-prefix rule.  It is not reduced across heads.
    """
    heads = len(scores)
    blocks = layout.logical_blocks
    for head_scores in scores:
        if len(head_scores) != blocks or any(len(row) != blocks for row in head_scores):
            raise H3ReplayError(f"scores must be [heads, {blocks}, {blocks}]")
    mask: list[list[list[bool]]] = [
        [[False] * blocks for _ in range(blocks)] for _ in range(heads)]
    spans = _spans_and_rates(layout)
    rates = (layout.rate,) * len(spans)
    for head in range(heads):
        for (start, end), rate in zip(spans, rates):
            count = max(1, min(math.ceil(rate * (end - start)), end - start))
            for qb in range(blocks):
                row = [(scores[head][qb][kb], kb) for kb in range(start, end)]
                order = sorted(row, key=lambda item: (-item[0], item[1]))
                for _, kb in order[:count]:
                    mask[head][qb][kb] = True
        for qb in range(blocks):
            for kb in range(layout.prefix_blocks):
                mask[head][qb][kb] = True
        for qb in range(layout.prefix_blocks):
            for kb in range(blocks):
                mask[head][qb][kb] = True
    return tuple(tuple(tuple(row) for row in head) for head in mask)


# ---------------------------------------------------------------------------
# Attention replay
# ---------------------------------------------------------------------------


def _softmax(scores: Sequence[float]) -> list[float]:
    if not scores:
        raise H3ReplayError("softmax over an empty key set")
    peak = max(scores)
    exponentials = [math.exp(score - peak) for score in scores]
    total = math.fsum(exponentials)
    if not total > 0.0:
        raise H3ReplayError("degenerate softmax denominator")
    return [value / total for value in exponentials]


def _valid_rows_of_block(layout: H3VsaLayout, block: int) -> tuple[int, ...]:
    size = layout.sizes[block]
    start = block * layout.tile_size
    return tuple(range(start, start + size))


def replay_attention(
    q: Sequence[Sequence[Sequence[float]]],
    k: Sequence[Sequence[Sequence[float]]],
    v: Sequence[Sequence[Sequence[float]]],
    gate: Sequence[Sequence[Sequence[float]]] | None,
    layout: H3VsaLayout,
    *,
    scale: float | None = None,
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """Full pinned operator replay: per-head block-sparse attention + gate residual.

    Selection, attention and the compression gate are all indexed per head; see
    the module docstring's per-head routing note.
    """
    heads, dim = _check_tensor(q, layout.rows, "q")
    _check_tensor(k, layout.rows, "k")
    _check_tensor(v, layout.rows, "v")
    if gate is not None:
        _check_tensor(gate, layout.rows, "gate")
    if scale is None:
        scale = dim ** -0.5
    if not math.isfinite(scale) or scale <= 0:
        raise H3ReplayError(f"scale must be finite and positive, got {scale!r}")

    q_pad = _scatter_padded(q, layout)
    k_pad = _scatter_padded(k, layout)
    v_pad = _scatter_padded(v, layout)
    scores = tile_scores(q, k, layout, scale=scale)
    mask = block_map(scores, layout)

    # Gate residual: compressed[qb] = softmax(all block scores) @ v_pool.
    compressed: list[list[list[float]]] | None = None
    v_pool: tuple[tuple[tuple[float, ...], ...], ...] | None = None
    if gate is not None:
        v_pool = mean_pool_tiles(v_pad, layout)
        compressed = [[[0.0] * dim for _ in range(heads)]
                      for _ in range(layout.logical_blocks)]
        for qb in range(layout.logical_blocks):
            for head in range(heads):
                weights = _softmax(scores[head][qb])
                target = compressed[qb][head]
                for kb, weight in enumerate(weights):
                    if weight == 0.0:
                        continue
                    vector = v_pool[kb][head]
                    for index in range(dim):
                        target[index] += weight * vector[index]

    padded_out = [[[0.0] * dim for _ in range(heads)]
                  for _ in range(layout.padded_rows)]
    for query_block in range(layout.logical_blocks):
        # Key rows are selected per (head, query block): mask[head], never
        # mask[0], because the pinned kernel keeps one key-block list per
        # (batch, head, query block) and different heads may select different
        # blocks.  The gate compression above already indexes scores[head].
        for head in range(heads):
            selected = [kb for kb in range(layout.logical_blocks)
                        if mask[head][query_block][kb]]
            key_rows: list[int] = []
            for kb in selected:
                key_rows.extend(_valid_rows_of_block(layout, kb))
            if not key_rows:
                raise H3ReplayError(
                    f"query block {query_block} head {head} selects no key rows")
            for row_offset in range(layout.sizes[query_block]):
                padded_row = query_block * layout.tile_size + row_offset
                query_vector = q_pad[padded_row][head]
                logits = [
                    scale * math.fsum(a * b for a, b in zip(query_vector, k_pad[key][head]))
                    for key in key_rows
                ]
                weights = _softmax(logits)
                target = padded_out[padded_row][head]
                for key, weight in zip(key_rows, weights):
                    value = v_pad[key][head]
                    for index in range(dim):
                        target[index] += weight * value[index]
    if gate is not None and compressed is not None:
        # The residual is added per padded row from that row's gate value;
        # zero-init padding rows carry a zero gate and contribute nothing.
        gate_pad = _scatter_padded(gate, layout)
        for padded_row in range(layout.padded_rows):
            query_block = padded_row // layout.tile_size
            for head in range(heads):
                gate_vector = gate_pad[padded_row][head]
                vector = compressed[query_block][head]
                target = padded_out[padded_row][head]
                for index in range(dim):
                    target[index] += gate_vector[index] * vector[index]
    return _unscatter_padded(padded_out, layout)


def replay_attention_core(
    q: Sequence[Sequence[Sequence[float]]],
    k: Sequence[Sequence[Sequence[float]]],
    v: Sequence[Sequence[Sequence[float]]],
    layout: H3VsaLayout,
    *,
    scale: float | None = None,
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """Sparse attention without the learned gate residual (gate=None path)."""
    return replay_attention(q, k, v, None, layout, scale=scale)


# ---------------------------------------------------------------------------
# Independent dense-mask cross-check
# ---------------------------------------------------------------------------


def dense_masked_reference(
    q: Sequence[Sequence[Sequence[float]]],
    k: Sequence[Sequence[Sequence[float]]],
    v: Sequence[Sequence[Sequence[float]]],
    gate: Sequence[Sequence[Sequence[float]]] | None,
    layout: H3VsaLayout,
    *,
    scale: float | None = None,
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """Same operator from original-row order: per-head row mask + gradient gate term.

    Deliberately does not reuse the padded scatter helpers: it derives each
    head's row mask from ``layout.partition``/``layout.sizes``/``block_map`` and
    computes the compression term from original-row block means, so agreement
    with :func:`replay_attention` is a real cross-check of both.  Like
    :func:`replay_attention`, it indexes the block map by head (never head 0).
    """
    heads, dim = _check_tensor(q, layout.rows, "q")
    _check_tensor(k, layout.rows, "k")
    _check_tensor(v, layout.rows, "v")
    if gate is not None:
        _check_tensor(gate, layout.rows, "gate")
    if scale is None:
        scale = dim ** -0.5
    scores = tile_scores(q, k, layout, scale=scale)
    mask = block_map(scores, layout)

    # Block membership of every original row.  ``partition`` is indexed by the
    # block-order position (== index into ``non_pad``), not by padded position.
    row_to_block = [0] * layout.rows
    cursor = 0
    for block, size in enumerate(layout.sizes):
        for position in range(size):
            row_to_block[layout.partition[cursor + position]] = block
        cursor += size
    block_rows: list[list[int]] = [[] for _ in range(layout.logical_blocks)]
    for row, block in enumerate(row_to_block):
        block_rows[block].append(row)

    block_pool: list[list[list[float]]] = []
    for block, rows in enumerate(block_rows):
        if len(rows) != layout.sizes[block]:
            raise H3ReplayError(f"block {block} row membership mismatch")
        head_means = []
        for head in range(heads):
            vector = [0.0] * dim
            for row in rows:
                for index, value in enumerate(v[row][head]):
                    vector[index] += value
            head_means.append([value / len(rows) for value in vector])
        block_pool.append(head_means)

    output: list[list[list[float]]] = [
        [[0.0] * dim for _ in range(heads)] for _ in range(layout.rows)]
    for query_row in range(layout.rows):
        query_block = row_to_block[query_row]
        for head in range(heads):
            # Per-head key rows (mask[head]); the gate residual below already
            # used scores[head][query_block] and block_pool[kb][head].
            key_rows: list[int] = []
            for kb in range(layout.logical_blocks):
                if mask[head][query_block][kb]:
                    key_rows.extend(block_rows[kb])
            if not key_rows:
                raise H3ReplayError(
                    f"query row {query_row} head {head} selects no key rows")
            logits = [
                scale * math.fsum(a * b for a, b in zip(q[query_row][head], k[key][head]))
                for key in key_rows
            ]
            weights = _softmax(logits)
            target = output[query_row][head]
            for key, weight in zip(key_rows, weights):
                value = v[key][head]
                for index in range(dim):
                    target[index] += weight * value[index]
            if gate is not None:
                block_weights = _softmax(scores[head][query_block])
                residual = [0.0] * dim
                for kb, weight in enumerate(block_weights):
                    if weight == 0.0:
                        continue
                    vector = block_pool[kb][head]
                    for index in range(dim):
                        residual[index] += weight * vector[index]
                for index in range(dim):
                    target[index] += gate[query_row][head][index] * residual[index]
    return tuple(tuple(tuple(value for value in head) for head in row) for row in output)


def compare_nested(
    left: Sequence[Sequence[Sequence[float]]],
    right: Sequence[Sequence[Sequence[float]]],
    *,
    tolerance: float = 1e-12,
) -> dict[str, object]:
    if len(left) != len(right):
        raise H3ReplayError(f"row count differs: {len(left)} vs {len(right)}")
    max_abs = 0.0
    elements = 0
    for left_row, right_row in zip(left, right):
        if len(left_row) != len(right_row):
            raise H3ReplayError("head count differs")
        for left_head, right_head in zip(left_row, right_row):
            if len(left_head) != len(right_head):
                raise H3ReplayError("head width differs")
            for a, b in zip(left_head, right_head):
                max_abs = max(max_abs, abs(a - b))
                elements += 1
    return {"elements": elements, "max_abs_error": max_abs,
            "within_tolerance": max_abs <= tolerance, "tolerance": tolerance}


def synth_tensors(
    rows: int,
    heads: int,
    dim: int,
    *,
    seed: int = 20261201,
) -> dict[str, tuple[tuple[tuple[float, ...], ...], ...]]:
    """Deterministic nested q/k/v/gate tensors (LCG, no numpy)."""
    state = seed & 0xFFFFFFFF

    def draw(count: int) -> list[float]:
        nonlocal state
        values: list[float] = []
        for _ in range(count):
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            values.append((state / 0x3FFFFFFF) - 1.0)
        return values

    def build(count: int) -> tuple[tuple[tuple[float, ...], ...], ...]:
        values = draw(count * heads * dim)
        out: list[tuple[tuple[float, ...], ...]] = []
        cursor = 0
        for _ in range(count):
            row: list[tuple[float, ...]] = []
            for _ in range(heads):
                row.append(tuple(values[cursor:cursor + dim]))
                cursor += dim
            out.append(tuple(row))
        return tuple(out)

    return {"q": build(rows), "k": build(rows), "v": build(rows), "gate": build(rows)}


def golden_case(
    *,
    prefix_segments: Sequence[int] = (128,),
    video_shape: Sequence[int] = (8, 8, 8),
    sparsity: float = 0.8,
    heads: int = 2,
    dim: int = 8,
    seed: int = 20261201,
) -> dict[str, object]:
    """A complete replay case, JSON-serialisable for host comparison."""
    layout = build_h3_vsa_layout(prefix_segments, video_shape, sparsity)
    tensors = synth_tensors(layout.rows, heads, dim, seed=seed)
    output = replay_attention(tensors["q"], tensors["k"], tensors["v"],
                              tensors["gate"], layout, scale=dim ** -0.5)
    check = compare_nested(
        output,
        dense_masked_reference(tensors["q"], tensors["k"], tensors["v"],
                               tensors["gate"], layout, scale=dim ** -0.5))
    core = replay_attention_core(tensors["q"], tensors["k"], tensors["v"],
                                 layout, scale=dim ** -0.5)
    return {
        "layout": layout.receipt(),
        "heads": heads,
        "dim": dim,
        "seed": seed,
        "q": tensors["q"],
        "k": tensors["k"],
        "v": tensors["v"],
        "gate": tensors["gate"],
        "output": output,
        "sparse_core_output": core,
        "sparse_vs_dense_mask": check,
        "topk_tie_break_unspecified": TOPK_TIE_BREAK_UNSPECIFIED,
        "replay_limits": list(REPLAY_LIMITS),
    }


__all__ = [
    "FASTVIDEO_KERNEL_VERSION",
    "H3_BLOCK_ELEMENTS",
    "H3_TILE_SIZE",
    "H3_VIDEO_TILE",
    "H3ReplayError",
    "H3VsaLayout",
    "REPLAY_LIMITS",
    "TOPK_TIE_BREAK_UNSPECIFIED",
    "block_map",
    "build_h3_vsa_layout",
    "compare_nested",
    "dense_masked_reference",
    "golden_case",
    "mean_pool_tiles",
    "non_pad_index",
    "prefix_block_sizes",
    "replay_attention",
    "replay_attention_core",
    "synth_tensors",
    "tile_scores",
    "untile_index",
    "video_block_sizes",
    "video_tile_partition",
]