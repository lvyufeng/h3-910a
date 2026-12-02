#!/usr/bin/env python3
"""Memory-bounded streaming prototype for the pinned FastH3 V2 learned VSA.

Why this file exists
-------------------
``vsa_910a_torch_candidate.py`` is a *diagnostic*: it admits four tiny
whitelisted plans, materialises a ``[heads, query_block_group, max_query_rows,
max_selected_rows]`` logit block per group, and is deliberately unsuitable for a
production DiT call.  R322's live NPU sparse/gate diagnostic only ran at
83/640 packed rows x 2 heads x 32 head-dim, so the learned V2 path has no
large-shape executor at all.  This module is that executor prototype: a real,
runnable torch fallback that keeps its own scratch inside an explicit byte
budget while computing the **exact** pinned operator semantics.

Pinned semantics reproduced (sources in the FastH3 lane's vendored evidence)
-----------------------------------------------------------------------------
* Geometry (``vllm_omni/.../minimax_h3/attention/fastvideo_h3.py``,
  ``ops/video_tiles.py``): prefix segments split into 64-row chunks, the target
  video is tiled as a 3-D ``(4,4,4)`` cube grid, rows pack as ``prefix ++ video``
  and restore through ``non_pad``/``untile``; edge cubes are partial.
* Tile scores (``ops/block_sparse.py::mean_pool_tiles``): per-block mean over
  valid rows with FP32 accumulation, then ``q_pool @ k_pool^T * head_dim**-0.5``.
* Selection (``_build_h3_region_block_map``): per (head, query block),
  ``count = max(1, min(ceil(rate * n_video), n_video))`` with
  ``rate = 1 - vsa_sparsity`` (V2 pins 0.8); every query block keeps all prefix
  key blocks and every prefix query block keeps all key blocks.  This
  prototype uses the same deterministic tie-break as the lane replay (score
  descending, lower block index).
* Sparse attention (``fastvideo-kernel`` Triton forward): softmax over the
  *valid rows* of the selected key blocks only, no other mask.
* Learned gate (``MiniMaxH3VSAImpl``): ``compressed[head][b] =
  softmax(all block scores[head][b]) @ v_pool[head]`` and every row adds
  ``gate[row][head] * compressed[head][query_block]`` -- dense over all pools,
  including blocks the sparse attention dropped.

What is bounded, and how
------------------------
The plan estimates each attention work chunk, not the allocator's peak or the
entire process. Inputs, outputs, persistent layout/pools, and library workspace
are not covered by the per-chunk ceiling:

* block pooling runs one head at a time (``[blocks, head_dim]`` FP32 scratch
  per stream, plus one ``[rows, head_dim]`` FP32 cast at a time);
* the all-block score pass is chunked over query blocks
  (``[query_chunk, blocks]`` FP32 at most);
* sparse attention is processed per (head, query-block chunk) with a
  **bounded selected gather** (selected valid rows padded to the chunk's
  maximum) or, when even one unit does not fit, with an **FP32 streaming
  softmax** over key-row chunks (running max/sum/accumulator, no logits over
  all keys).  There is no dense fallback and no ``[all query blocks, all keys]``
  allocation;
* a plan is built before execution: heads and query blocks are grouped into
  chunks whose estimated temporary bytes fit ``temp_budget_bytes``; the plan
  refuses (``VsaStreamBudgetError``) when the smallest possible unit exceeds
  the budget or when the caller asks for a budget above the hard prototype cap.

Receipts distinguish **semantic selected pairs** (``q_rows * selected_rows``,
what the operator must compute) from **materialised logit cells** (what the
gather path actually computes, including padding within a chunk) and from the
dense ``[heads, blocks, blocks]`` gate score cells that the pinned operator's
all-block compression genuinely requires.  No timing, throughput or device
claim is made here.

Executed vs aimed
-----------------
The 864x480 / 124-frame V2 geometry in :func:`production_target_864x480_124f`
is an **arithmetic aim**: latent_t comes from the pinned shape planner
(``17n+5`` frames -> ``5n+2`` latent t), latent_h/w from the pinned pipeline
(``height // 16``, ``width // 16``), and the video tile comes from
``patch_size=(1,2,2)``.  Its receipt records ``executed: False``.  The verified
production observation available locally is the R76 ``[FA910A]`` line
(``input_N=41792 kernel_N=43776 H=7 D=128``); this module records that reference
and explicitly does *not* claim its own row formula reconciles it.

Non-goals (deliberate, per task scope)
-------------------------------------
No native provider integration, no torch_npu/CANN ops, no AscendC/TBE kernel, no
attention-mask/fp8/quantisation change, no numerical modification of the pinned
operator, no download and no remote call.  This is arithmetic scope only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Mapping, Sequence

# ---------------------------------------------------------------------------
# Provenance (same pins as the FastH3 lane)
# ---------------------------------------------------------------------------

PINNED_VLLM_OMNI_REPO: Final = "vllm-project/vllm-omni"
PINNED_VLLM_OMNI_COMMIT: Final = "8656334235dcd1c034dc61443fbcf6e3c4550ce3"
PINNED_OPERATOR_GIT_BLOB: Final = "1c1af46a829f5fceefa0db8b60f85d0487134b3c"
PINNED_FASTVIDEO_KERNEL_VERSION: Final = "0.3.4"
PINNED_FASTVIDEO_KERNEL_SDIST_SHA256: Final = (
    "e6c3fb2d4e9615d07ac81de3bc821e3c9224bc21e9d83be734e0cefcb379ef5c")
PINNED_V2_MODEL_ID: Final = "FastVideo/FastVideo-FastH3-8-Step-V2"
PINNED_V2_REVISION: Final = "3da2ddfe1954d9cda4c05b643dc0f26007a655c5"

#: V2 ``vsa_tile_size``; tile 128 is the Omni P2 multi-region operator.
H3_TILE_SIZE: Final = 64
H3_VIDEO_TILE: Final[tuple[int, int, int]] = (4, 4, 4)
H3_BLOCK_ELEMENTS: Final = 64
#: V2 pins ``vsa_sparsity=0.8``; the keep rate is ``1 - sparsity``.
V2_SPARSITY: Final = 0.8
#: H3 video VAE spatial compression used by the pinned pipeline
#: (``pipeline_minimax_h3.py``: ``latent_h = conditioning.height // 16``).
SPATIAL_COMPRESSION: Final = 16
#: H3 DiT patch size (``minimax_h3_blocks.py``: ``patch_size=(1, 2, 2)``).
PATCH_SIZE: Final[tuple[int, int, int]] = (1, 2, 2)

#: Pinned frame alignment / video-latent-T formula (``time_request.py``).
FRAME_ALIGN_MODULUS: Final = 17
FRAME_ALIGN_REMAINDER: Final = 5
LATENT_T_STEP: Final = 5
LATENT_T_BASE: Final = 2

#: Verified production observation (R76 on-host generation log, 1344x768 124f
#: FL2VA, 8x910A): ``[FA910A] plan input_N=41792 kernel_N=43776 ...`` and
#: ``B=1 H=7 N=43776 D=128``.  Recorded as *reference*, not as a fitness target.
PRODUCTION_OBSERVATION_R76: Final[dict[str, object]] = {
    "source": "artifacts/diagnostics/round76/generation_complete.log",
    "log_fragments": [
        "[FA910A] plan input_N=41792 kernel_N=43776 key_limit=41769 original_pad=23",
        "[FA910A] core_budget=30 blockDim=30 B=1 H=7 N=43776 D=128 Br=128 Bc=304",
    ],
    "packed_rows_per_rank": 41792,
    "heads_per_rank": 7,
    "head_dim": 128,
    "request": {"height": 768, "width": 1344, "frames": 124, "task": "FL2VA"},
    "note": (
        "heads per rank = 7; whether that is 56 heads under ulysses=8 alone or "
        "112 heads if TP also shards heads is NOT locally proven, so production "
        "head count is an explicit parameter here"),
}

#: Defaults for the aimed production target (both explicit, both overrideable).
DEFAULT_PRODUCTION_HEADS: Final = 56
DEFAULT_PRODUCTION_HEAD_DIM: Final = 128
#: The lane's source-proven example plan uses one 128-row prefix segment; a real
#: call passes ``vsa_h3_prefix_segments`` from the request.
DEFAULT_PREFIX_SEGMENTS: Final[tuple[int, ...]] = (128,)

#: Hard prototype caps.  A budget above the cap is refused (oversized), and the
#: engineered shape caps keep the prototype from being mistaken for a production
#: operator.
MAX_TEMP_BUDGET_BYTES: Final = 1 << 30          # 1 GiB
MIN_TEMP_BUDGET_BYTES: Final = 1 << 20          # 1 MiB
MAX_ADMITTED_ROWS: Final = 1 << 20              # 1,048,576 packed rows
MAX_ADMITTED_BLOCKS: Final = 1 << 14            # 16,384 logical blocks
MAX_ADMITTED_HEADS: Final = 256
MAX_ADMITTED_HEAD_DIM: Final = 256

#: FP32 scratch accounting: every charged temporary is FP32 (4 bytes/element).
SCRATCH_ELEMENT_BYTES: Final = 4
#: Default number of key rows per streaming-softmax step.
DEFAULT_STREAM_KEY_CHUNK: Final = 1024
#: Query blocks per all-block score chunk (gate/selection pass).
DEFAULT_QUERY_CHUNK: Final = 32


class VsaStreamError(ValueError):
    """Base class for stream-engine refusals and contract violations."""


class VsaStreamShapeError(VsaStreamError):
    """Geometry/request shape is outside what this prototype admits."""


class VsaStreamBudgetError(VsaStreamError):
    """The scratch budget cannot hold even the minimal unit (or is oversized)."""


class VsaStreamUnsupportedError(VsaStreamError):
    """A dtype/device/option outside the admitted prototype envelope."""


class VsaStreamUnavailable(RuntimeError):
    """Torch is not importable, so no tensor entry point can run."""


try:  # pragma: no cover - import guard, exercised by the no-torch tests
    import torch as _torch
except Exception as _exc:  # noqa: BLE001 - any import failure means "no torch"
    _torch = None
    TORCH_IMPORT_ERROR: str | None = f"{type(_exc).__name__}: {_exc}"
else:
    TORCH_IMPORT_ERROR = None

TORCH_AVAILABLE: Final = _torch is not None


def _require_torch():
    if _torch is None:
        raise VsaStreamUnavailable(
            "the streaming executor needs torch; import failed with "
            f"{TORCH_IMPORT_ERROR!r}. Geometry and planning helpers stay usable "
            "without it, tensor execution does not.")
    return _torch


# ---------------------------------------------------------------------------
# Shape planning (pinned formulas, pure python)
# ---------------------------------------------------------------------------


def align_frame_count(frame_count: int) -> int:
    """Pinned H3 frame alignment: snap up to ``17n + 5``."""
    if isinstance(frame_count, bool) or not isinstance(frame_count, int):
        raise VsaStreamShapeError(f"frame_count must be an int, got {frame_count!r}")
    if frame_count <= 0:
        raise VsaStreamShapeError(f"frame_count must be positive, got {frame_count}")
    current = frame_count
    while current % FRAME_ALIGN_MODULUS != FRAME_ALIGN_REMAINDER:
        current += 1
    return current


def video_latent_t(frame_count: int) -> int:
    """Pinned video latent T: ``2`` for <=5 frames else ``5*((n-5)//17) + 2``."""
    if isinstance(frame_count, bool) or not isinstance(frame_count, int):
        raise VsaStreamShapeError(f"frame_count must be an int, got {frame_count!r}")
    if frame_count <= 0:
        raise VsaStreamShapeError(f"frame_count must be positive, got {frame_count}")
    if frame_count <= 5:
        return 2
    return ((frame_count - 5) // FRAME_ALIGN_MODULUS) * LATENT_T_STEP + LATENT_T_BASE


def frame_count_from_video_latent_t(latent_t: int) -> int:
    if latent_t == 1:
        return 1
    if latent_t < 2 or (latent_t - LATENT_T_BASE) % LATENT_T_STEP != 0:
        raise VsaStreamShapeError(f"video latent T must be 1 or 5n+2, got {latent_t}")
    return (FRAME_ALIGN_MODULUS * ((latent_t - LATENT_T_BASE) // LATENT_T_STEP)
            + FRAME_ALIGN_REMAINDER)


@dataclass(frozen=True)
class LatentGeometry:
    """Pinned request -> DiT latent geometry for one attention call."""

    height: int
    width: int
    requested_frames: int
    aligned_frames: int
    latent_t: int
    latent_h: int
    latent_w: int
    video_shape: tuple[int, int, int]
    video_rows: int

    def receipt(self) -> dict[str, object]:
        return {
            "height": self.height,
            "width": self.width,
            "requested_frames": self.requested_frames,
            "aligned_frames": self.aligned_frames,
            "latent_t": self.latent_t,
            "latent_h": self.latent_h,
            "latent_w": self.latent_w,
            "video_shape": list(self.video_shape),
            "video_rows": self.video_rows,
            "spatial_compression": SPATIAL_COMPRESSION,
            "patch_size": list(PATCH_SIZE),
            "frame_alignment": f"{FRAME_ALIGN_MODULUS}n+{FRAME_ALIGN_REMAINDER}",
            "latent_t_formula": f"{LATENT_T_STEP}n+{LATENT_T_BASE}",
        }


def latent_geometry(height: int, width: int, frames: int) -> LatentGeometry:
    """Compute the pinned latent geometry (``height//16``, ``width//16``)."""
    for name, value in (("height", height), ("width", width)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise VsaStreamShapeError(f"{name} must be an int, got {value!r}")
        if value <= 0 or value % 32:
            raise VsaStreamShapeError(
                f"{name} must be positive and divisible by 32 (pinned encoder "
                f"canvas), got {value}")
    aligned = align_frame_count(frames)
    latent_t = video_latent_t(aligned)
    latent_h = height // SPATIAL_COMPRESSION
    latent_w = width // SPATIAL_COMPRESSION
    video_shape = (latent_t, latent_h // PATCH_SIZE[1], latent_w // PATCH_SIZE[2])
    if min(video_shape) < 1:
        raise VsaStreamShapeError(f"empty video patch grid {video_shape}")
    return LatentGeometry(
        height=height,
        width=width,
        requested_frames=frames,
        aligned_frames=aligned,
        latent_t=latent_t,
        latent_h=latent_h,
        latent_w=latent_w,
        video_shape=video_shape,
        video_rows=math.prod(video_shape),
    )


# ---------------------------------------------------------------------------
# Exact per-head tile64 layout (same math as the pinned operator)
# ---------------------------------------------------------------------------


def _static_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise VsaStreamShapeError(
            f"{name} must be a static int, got {value!r} of type "
            f"{type(value).__name__}")
    return int(value)


def _positive_shape(shape: Sequence[object], name: str) -> tuple[int, ...]:
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise VsaStreamShapeError(f"{name} must be a sequence of ints, got {shape!r}")
    values = _positive_shape_values(shape, name)
    if not values:
        raise VsaStreamShapeError(f"{name} must be non-empty")
    return values


def _positive_shape_values(shape: Sequence[object], name: str) -> tuple[int, ...]:
    values = tuple(_static_int(value, f"{name}[{index}]")
                   for index, value in enumerate(shape))
    if any(value < 1 for value in values):
        raise VsaStreamShapeError(f"{name} entries must be positive, got {values!r}")
    return values


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def video_tile_partition(
    video_shape: Sequence[object],
    tile: Sequence[object] = H3_VIDEO_TILE,
) -> tuple[int, ...]:
    """``get_tile_partition_indices`` for the 3-D ``(4,4,4)`` cube grid."""
    shape = _positive_shape(video_shape, "video_shape")
    cube = _positive_shape(tile, "tile")
    if len(shape) != 3 or len(cube) != 3:
        raise VsaStreamShapeError(
            f"H3 tile64 geometry needs 3-D video grid and 3-D cube, got {shape}/{cube}")
    t_size, h_size, w_size = shape
    t_tile, h_tile, w_tile = cube
    rows: list[int] = []
    for tile_t in range(_ceil_div(t_size, t_tile)):
        for tile_h in range(_ceil_div(h_size, h_tile)):
            for tile_w in range(_ceil_div(w_size, w_tile)):
                for t in range(tile_t * t_tile, min((tile_t + 1) * t_tile, t_size)):
                    for h in range(tile_h * h_tile, min((tile_h + 1) * h_tile, h_size)):
                        for w in range(tile_w * w_tile, min((tile_w + 1) * w_tile, w_size)):
                            rows.append((t * h_size + h) * w_size + w)
    return tuple(rows)


def video_block_sizes(
    video_shape: Sequence[object],
    tile: Sequence[object] = H3_VIDEO_TILE,
) -> tuple[int, ...]:
    """``construct_variable_block_sizes``: valid rows per 3-D cube."""
    shape = _positive_shape(video_shape, "video_shape")
    cube = _positive_shape(tile, "tile")
    if len(shape) != 3 or len(cube) != 3:
        raise VsaStreamShapeError(
            f"H3 tile64 geometry needs 3-D video grid and 3-D cube, got {shape}/{cube}")
    per_axis: list[list[int]] = []
    for dim_len, tile_dim in zip(shape, cube):
        count = _ceil_div(dim_len, tile_dim)
        values = [tile_dim] * count
        remainder = dim_len - (count - 1) * tile_dim
        values[-1] = remainder if remainder > 0 else tile_dim
        per_axis.append(values)
    sizes: list[int] = []
    for t_val in per_axis[0]:
        for h_val in per_axis[1]:
            for w_val in per_axis[2]:
                sizes.append(t_val * h_val * w_val)
    return tuple(sizes)


def prefix_block_sizes(prefix_segments: Sequence[object]) -> tuple[int, ...]:
    """Prefix split: 64-row chunks plus final remainder per segment."""
    segments = _positive_shape(prefix_segments, "prefix_segments")
    sizes: list[int] = []
    for segment in segments:
        full, remainder = divmod(segment, H3_BLOCK_ELEMENTS)
        sizes.extend([H3_BLOCK_ELEMENTS] * full)
        if remainder:
            sizes.append(remainder)
    return tuple(sizes)


def non_pad_index(block_sizes: Sequence[object]) -> tuple[int, ...]:
    sizes = tuple(_static_int(value, f"block_sizes[{i}]")
                  for i, value in enumerate(block_sizes))
    positions: list[int] = []
    for block, size in enumerate(sizes):
        if not 1 <= size <= H3_BLOCK_ELEMENTS:
            raise VsaStreamShapeError(
                f"block {block} has invalid size {size} for tile {H3_BLOCK_ELEMENTS}")
        start = block * H3_BLOCK_ELEMENTS
        positions.extend(range(start, start + size))
    return tuple(positions)


def untile_index(partition: Sequence[object], non_pad: Sequence[object]) -> tuple[int, ...]:
    order = tuple(_static_int(value, f"partition[{i}]")
                  for i, value in enumerate(partition))
    padded = tuple(_static_int(value, f"non_pad[{i}]")
                   for i, value in enumerate(non_pad))
    total = len(order)
    if len(padded) != total or sorted(order) != list(range(total)):
        raise VsaStreamShapeError("partition must be a permutation with matching non_pad")
    original_to_position = [0] * total
    for position, original in enumerate(order):
        original_to_position[original] = position
    return tuple(padded[original_to_position[row]] for row in range(total))


@dataclass(frozen=True)
class Tile64Layout:
    """Exact V2 tile64 plan for one attention call (packed rows, per head)."""

    prefix_segments: tuple[int, ...]
    video_shape: tuple[int, int, int]
    sparsity: float
    tile_size: int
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

    @property
    def video_selected_rows_bound(self) -> int:
        """Upper bound on selected key rows for a non-prefix query block."""
        return self.prefix_rows + self.topk * self.tile_size

    def ordinal_start(self, block: int) -> int:
        """First valid-row ordinal (``partition`` index) of ``block``."""
        return sum(self.sizes[:block])

    def block_rows(self, block: int) -> tuple[int, ...]:
        """Packed row indices of ``block``."""
        start = self.ordinal_start(block)
        return self.partition[start:start + self.sizes[block]]

    def block_of_row(self) -> tuple[int, ...]:
        """Logical block of every packed row."""
        mapping = [0] * self.rows
        cursor = 0
        for block, size in enumerate(self.sizes):
            for position in range(size):
                mapping[self.partition[cursor + position]] = block
            cursor += size
        return tuple(mapping)

    def receipt(self) -> dict[str, object]:
        return {
            "prefix_segments": list(self.prefix_segments),
            "video_shape": list(self.video_shape),
            "sparsity": self.sparsity,
            "tile_size": self.tile_size,
            "prefix_blocks": self.prefix_blocks,
            "video_blocks": self.video_blocks,
            "logical_blocks": self.logical_blocks,
            "sizes": list(self.sizes),
            "span": list(self.span),
            "rate": self.rate,
            "topk": self.topk,
            "rows": self.rows,
            "prefix_rows": self.prefix_rows,
            "video_rows": self.video_rows,
            "padded_rows": self.padded_rows,
            "video_selected_rows_bound": self.video_selected_rows_bound,
        }


def build_tile64_layout(
    video_shape: Sequence[object],
    prefix_segments: Sequence[object] = DEFAULT_PREFIX_SEGMENTS,
    sparsity: float = V2_SPARSITY,
) -> Tile64Layout:
    """Build the exact V2 tile64 layout, refusing non-V2 tile/config drift."""
    shape = _positive_shape(video_shape, "video_shape")
    if len(shape) != 3:
        raise VsaStreamShapeError(f"video_shape must be 3-D, got {shape!r}")
    segments = _positive_shape(prefix_segments, "prefix_segments")
    if isinstance(sparsity, bool) or not isinstance(sparsity, (int, float)):
        raise VsaStreamShapeError(f"sparsity must be a real number, got {sparsity!r}")
    sparsity_value = float(sparsity)
    if not math.isfinite(sparsity_value) or not 0.0 <= sparsity_value < 1.0:
        raise VsaStreamShapeError(f"sparsity must lie in [0, 1), got {sparsity!r}")

    # Fail fast on absurd shapes before materialising any partition: a
    # (400,400,400) grid would enumerate 64M rows just to be refused.
    estimated_rows = sum(segments) + math.prod(shape)
    estimated_prefix_blocks = sum(
        _ceil_div(segment, H3_BLOCK_ELEMENTS) for segment in segments)
    estimated_video_blocks = math.prod(
        _ceil_div(shape[axis], H3_VIDEO_TILE[axis]) for axis in range(3))
    estimated_blocks = estimated_prefix_blocks + estimated_video_blocks
    if estimated_rows > MAX_ADMITTED_ROWS or estimated_blocks > MAX_ADMITTED_BLOCKS:
        raise VsaStreamShapeError(
            f"shape {shape!r} with prefix {segments!r} would need "
            f"{estimated_rows} rows / {estimated_blocks} blocks, above the "
            f"prototype caps ({MAX_ADMITTED_ROWS} rows, "
            f"{MAX_ADMITTED_BLOCKS} blocks)")

    prefix_sizes = prefix_block_sizes(segments)
    video_partition = video_tile_partition(shape)
    video_sizes = video_block_sizes(shape)
    if len(video_partition) != math.prod(shape) or sum(video_sizes) != math.prod(shape):
        raise VsaStreamShapeError(
            f"video tile geometry does not cover {shape!r}")
    prefix_len = sum(segments)
    partition = (tuple(range(prefix_len))
                 + tuple(row + prefix_len for row in video_partition))
    sizes = prefix_sizes + video_sizes
    non_pad = non_pad_index(sizes)
    untile = untile_index(partition, non_pad)
    total = prefix_len + math.prod(shape)
    if sum(sizes) != total or len(non_pad) != total or len(untile) != total:
        raise VsaStreamShapeError(
            f"inconsistent tile64 layout: prefix={segments}, video={shape}")
    rate = 1.0 - sparsity_value
    video_blocks = len(video_sizes)
    topk = max(1, min(math.ceil(rate * video_blocks), video_blocks))
    layout = Tile64Layout(
        prefix_segments=segments,
        video_shape=shape,
        sparsity=sparsity_value,
        tile_size=H3_TILE_SIZE,
        prefix_blocks=len(prefix_sizes),
        video_blocks=video_blocks,
        logical_blocks=len(sizes),
        sizes=sizes,
        partition=partition,
        non_pad=non_pad,
        untile=untile,
        span=(len(prefix_sizes), len(prefix_sizes) + video_blocks),
        rate=rate,
        topk=topk,
    )
    _check_shape_caps(layout, heads=1, head_dim=1)
    return layout


def _check_shape_caps(layout: Tile64Layout, heads: int, head_dim: int) -> None:
    if layout.rows > MAX_ADMITTED_ROWS:
        raise VsaStreamShapeError(
            f"{layout.rows} packed rows exceeds the prototype cap "
            f"{MAX_ADMITTED_ROWS}")
    if layout.padded_rows > MAX_ADMITTED_ROWS:
        raise VsaStreamShapeError(
            f"{layout.padded_rows} padded rows exceeds the prototype cap "
            f"{MAX_ADMITTED_ROWS}")
    if layout.logical_blocks > MAX_ADMITTED_BLOCKS:
        raise VsaStreamShapeError(
            f"{layout.logical_blocks} logical blocks exceeds the prototype cap "
            f"{MAX_ADMITTED_BLOCKS}")
    if not 1 <= heads <= MAX_ADMITTED_HEADS:
        raise VsaStreamShapeError(
            f"heads must be in [1, {MAX_ADMITTED_HEADS}], got {heads}")
    if not 1 <= head_dim <= MAX_ADMITTED_HEAD_DIM:
        raise VsaStreamShapeError(
            f"head_dim must be in [1, {MAX_ADMITTED_HEAD_DIM}], got {head_dim}")


# ---------------------------------------------------------------------------
# Budget planning (pure python: every temporary is charged before execution)
# ---------------------------------------------------------------------------


#: Allocator/op overhead allowance applied to every scratch estimate.
ESTIMATE_SAFETY_FACTOR: Final = 1.15
#: Bytes of one input element (fp16/bf16 inputs are copied into FP32 scratch).
INPUT_ELEMENT_BYTES: Final = 2


def _gather_chunk_bytes(n_qb: int, query_max: int, selected_max: int,
                        head_dim: int) -> int:
    """Charged FP32 scratch of one bounded-gather chunk.

    Allocations: padded index (int64) + valid mask (bool), query rows (FP32),
    selected K and V (input dtype copy + FP32), two logit-sized FP32 tensors
    (logits and softmax output), and the core output (FP32).
    """
    index = 9 * n_qb * selected_max                      # int64 index + bool mask
    q_rows = 4 * n_qb * query_max * head_dim
    copies = INPUT_ELEMENT_BYTES * 2 * n_qb * selected_max * head_dim
    selected_fp32 = 4 * 2 * n_qb * selected_max * head_dim
    logits_twice = 4 * 2 * n_qb * query_max * selected_max
    core = 4 * n_qb * query_max * head_dim
    total = index + q_rows + copies + selected_fp32 + logits_twice + core
    return int(math.ceil(total * ESTIMATE_SAFETY_FACTOR))


def _stream_unit_bytes(query_rows: int, selected_rows: int, key_chunk: int,
                       head_dim: int) -> int:
    """Charged FP32 scratch of one streaming-softmax unit (sequential chunks)."""
    chunk = max(1, min(key_chunk, selected_rows))
    q_rows = 4 * query_rows * head_dim
    k_v = 2 * (INPUT_ELEMENT_BYTES + 4) * chunk * head_dim
    logits_twice = 4 * 2 * query_rows * chunk
    running = 4 * 3 * query_rows * head_dim + 8 * query_rows
    total = q_rows + k_v + logits_twice + running
    return int(math.ceil(total * ESTIMATE_SAFETY_FACTOR))


@dataclass(frozen=True)
class UnitEstimate:
    """Estimated FP32 scratch for one (head, query block) unit, in bytes."""

    head: int
    query_block: int
    query_rows: int
    selected_rows_bound: int
    selected_class: str
    gather_cells: int
    gather_chunk_bytes: int
    stream_bytes: int


def estimate_unit(layout: Tile64Layout, head: int, query_block: int,
                  head_dim: int, stream_key_chunk: int) -> UnitEstimate:
    """Charge one sparse-attention unit (one chunk wide for the gather path)."""
    query_rows = layout.sizes[query_block]
    # Prefix query blocks keep every key block (dense over all pools); video
    # query blocks keep the prefix plus at most ``topk`` video cubes.  The two
    # classes are costed and chunked separately so the sparse video units never
    # inherit the prefix class's full K width.
    if query_block < layout.prefix_blocks:
        selected_rows = layout.rows
        selected_class = "prefix"
    else:
        selected_rows = layout.video_selected_rows_bound
        selected_class = "video"
    return UnitEstimate(
        head=head,
        query_block=query_block,
        query_rows=query_rows,
        selected_rows_bound=selected_rows,
        selected_class=selected_class,
        gather_cells=query_rows * selected_rows,
        gather_chunk_bytes=_gather_chunk_bytes(1, query_rows, selected_rows, head_dim),
        stream_bytes=_stream_unit_bytes(query_rows, selected_rows,
                                        stream_key_chunk, head_dim),
    )


@dataclass(frozen=True)
class ChunkAction:
    """One planned execution chunk: a head plus a range of query blocks."""

    index: int
    head: int
    query_block_start: int
    query_block_stop: int
    strategy: str
    selected_class: str
    query_rows_max: int
    selected_rows_max: int
    temporary_bytes: int
    semantic_pairs: int
    gather_cells: int
    stream_key_chunk: int

    @property
    def query_blocks(self) -> int:
        return self.query_block_stop - self.query_block_start

    def receipt(self) -> dict[str, object]:
        return {
            "chunk": self.index,
            "head": self.head,
            "query_blocks": [self.query_block_start, self.query_block_stop],
            "query_block_count": self.query_blocks,
            "strategy": self.strategy,
            "selected_class": self.selected_class,
            "query_rows_max": self.query_rows_max,
            "selected_rows_max": self.selected_rows_max,
            "temporary_bytes": self.temporary_bytes,
            "semantic_pairs": self.semantic_pairs,
            "gather_cells": self.gather_cells,
            "stream_key_chunk": self.stream_key_chunk,
        }


@dataclass(frozen=True)
class StreamPlan:
    """Budget-checked execution plan for one streaming attention call."""

    heads: int
    head_dim: int
    temp_budget_bytes: int
    query_chunk: int
    stream_key_chunk: int
    gather_max_cells: int
    chunks: tuple[ChunkAction, ...]
    total_units: int
    head_groups: int
    unit_strategy_counts: Mapping[str, int]
    max_chunk_bytes: int
    total_semantic_pairs: int
    total_gather_cells: int
    block_score_cells: int
    compressed_store_bytes: int
    pooled_store_bytes: int
    output_bytes: int

    def receipt(self) -> dict[str, object]:
        return {
            "heads": self.heads,
            "head_dim": self.head_dim,
            "temp_budget_bytes": self.temp_budget_bytes,
            "query_chunk": self.query_chunk,
            "stream_key_chunk": self.stream_key_chunk,
            "gather_max_cells": self.gather_max_cells,
            "chunks": len(self.chunks),
            "total_units": self.total_units,
            "head_groups": self.head_groups,
            "unit_strategy_counts": dict(self.unit_strategy_counts),
            "max_chunk_bytes": self.max_chunk_bytes,
            "within_budget": self.max_chunk_bytes <= self.temp_budget_bytes,
            "total_semantic_pairs": self.total_semantic_pairs,
            "total_gather_cells": self.total_gather_cells,
            "block_score_cells": self.block_score_cells,
            "compressed_store_bytes": self.compressed_store_bytes,
            "pooled_store_bytes": self.pooled_store_bytes,
            "output_bytes": self.output_bytes,
            "scratch_estimate_note": (
                "every chunk is charged its bounded-gather or streaming-softmax "
                "FP32 scratch times a safety factor; the output tensor is the "
                "operator's result, reported separately and not counted as "
                "scratch"),
            "no_dense_fallback": True,
            "actions": [chunk.receipt() for chunk in self.chunks],
        }


def plan_stream(
    layout: Tile64Layout,
    heads: int,
    head_dim: int,
    *,
    temp_budget_bytes: int,
    query_chunk: int = DEFAULT_QUERY_CHUNK,
    stream_key_chunk: int = DEFAULT_STREAM_KEY_CHUNK,
    gather_max_cells: int = 1 << 21,
    input_element_bytes: int = INPUT_ELEMENT_BYTES,
) -> StreamPlan:
    """Plan chunked execution whose estimated FP32 scratch stays in budget.

    Picks the bounded selected gather when one chunk fits, otherwise the FP32
    streaming-softmax path, and refuses when even the smallest streaming unit
    does not fit. Dense prefix-query units and sparse video-query units are
    chunked separately. ``gather_max_cells`` is the per-unit switch; the
    enclosing chunk is bounded by its rectangular byte estimate.
    """
    heads = _static_int(heads, "heads")
    head_dim = _static_int(head_dim, "head_dim")
    if _static_int(input_element_bytes, "input_element_bytes") != INPUT_ELEMENT_BYTES:
        raise VsaStreamUnsupportedError(
            f"input_element_bytes must be {INPUT_ELEMENT_BYTES} (fp16/bf16)")
    _check_shape_caps(layout, heads, head_dim)
    for name, value in (("temp_budget_bytes", temp_budget_bytes),
                        ("query_chunk", query_chunk),
                        ("stream_key_chunk", stream_key_chunk),
                        ("gather_max_cells", gather_max_cells)):
        value = _static_int(value, name)
        if value < 1:
            raise VsaStreamBudgetError(f"{name} must be positive, got {value}")
    if temp_budget_bytes > MAX_TEMP_BUDGET_BYTES:
        raise VsaStreamBudgetError(
            f"temp_budget_bytes={temp_budget_bytes} exceeds the prototype cap "
            f"{MAX_TEMP_BUDGET_BYTES}; oversized budgets are refused so scratch "
            "cannot be silently materialised outside the engine's accounting")
    if temp_budget_bytes < MIN_TEMP_BUDGET_BYTES:
        raise VsaStreamBudgetError(
            f"temp_budget_bytes={temp_budget_bytes} is below the prototype "
            f"floor {MIN_TEMP_BUDGET_BYTES}")

    chunks: list[ChunkAction] = []
    unit_strategy_counts: dict[str, int] = {"gather": 0, "stream": 0}
    units: list[UnitEstimate] = []
    for head in range(heads):
        for query_block in range(layout.logical_blocks):
            unit = estimate_unit(layout, head, query_block, head_dim, stream_key_chunk)
            fits_gather = (unit.gather_cells <= gather_max_cells
                           and unit.gather_chunk_bytes <= temp_budget_bytes)
            if not fits_gather and unit.stream_bytes > temp_budget_bytes:
                raise VsaStreamBudgetError(
                    f"head {head} query block {query_block} needs at least "
                    f"{unit.stream_bytes} bytes on the streaming path "
                    f"(query_rows={unit.query_rows}, "
                    f"selected_rows_bound={unit.selected_rows_bound}, "
                    f"head_dim={head_dim}) but the budget is "
                    f"{temp_budget_bytes}; refusing to exceed it")
            strategy = "gather" if fits_gather else "stream"
            unit_strategy_counts[strategy] += 1
            units.append(unit)

    current: ChunkAction | None = None
    for unit in units:
        base_strategy = ("gather" if (unit.gather_cells <= gather_max_cells
                                     and unit.gather_chunk_bytes <= temp_budget_bytes)
                         else "stream")
        if base_strategy == "gather":
            joinable = (
                current is not None
                and current.strategy == "gather"
                and current.selected_class == unit.selected_class
                and current.query_block_stop == unit.query_block
                and current.query_blocks < query_chunk
                and _gather_chunk_bytes(
                    current.query_blocks + 1,
                    max(current.query_rows_max, unit.query_rows),
                    max(current.selected_rows_max, unit.selected_rows_bound),
                    head_dim) <= temp_budget_bytes)
        else:
            # streaming processes units sequentially: one more unit costs the
            # max of the two unit estimates, not their sum
            joinable = (
                current is not None
                and current.strategy == "stream"
                and current.selected_class == unit.selected_class
                and current.query_block_stop == unit.query_block
                and current.query_blocks < query_chunk)
        if joinable:
            if base_strategy == "gather":
                temporary = _gather_chunk_bytes(
                    current.query_blocks + 1,
                    max(current.query_rows_max, unit.query_rows),
                    max(current.selected_rows_max, unit.selected_rows_bound),
                    head_dim)
            else:
                temporary = max(current.temporary_bytes, unit.stream_bytes)
            current = ChunkAction(
                index=current.index,
                head=current.head,
                query_block_start=current.query_block_start,
                query_block_stop=unit.query_block + 1,
                strategy=current.strategy,
                selected_class=current.selected_class,
                query_rows_max=max(current.query_rows_max, unit.query_rows),
                selected_rows_max=max(current.selected_rows_max, unit.selected_rows_bound),
                temporary_bytes=temporary,
                semantic_pairs=current.semantic_pairs
                + unit.query_rows * unit.selected_rows_bound,
                gather_cells=((current.query_blocks + 1)
                              * max(current.query_rows_max, unit.query_rows)
                              * max(current.selected_rows_max, unit.selected_rows_bound)
                              if current.strategy == "gather" else 0),
                stream_key_chunk=(0 if current.strategy == "gather"
                                  else stream_key_chunk),
            )
            continue
        if current is not None:
            chunks.append(current)
        temporary = (unit.gather_chunk_bytes if base_strategy == "gather"
                     else unit.stream_bytes)
        current = ChunkAction(
            index=len(chunks),
            head=unit.head,
            query_block_start=unit.query_block,
            query_block_stop=unit.query_block + 1,
            strategy=base_strategy,
            selected_class=unit.selected_class,
            query_rows_max=unit.query_rows,
            selected_rows_max=unit.selected_rows_bound,
            temporary_bytes=temporary,
            semantic_pairs=unit.query_rows * unit.selected_rows_bound,
            gather_cells=unit.gather_cells if base_strategy == "gather" else 0,
            stream_key_chunk=0 if base_strategy == "gather" else stream_key_chunk,
        )
    if current is not None:
        chunks.append(current)

    max_chunk_bytes = max((chunk.temporary_bytes for chunk in chunks), default=0)
    total_pairs = sum(chunk.semantic_pairs for chunk in chunks)
    total_gather_cells = sum(chunk.gather_cells for chunk in chunks)
    blocks = layout.logical_blocks
    return StreamPlan(
        heads=heads,
        head_dim=head_dim,
        temp_budget_bytes=temp_budget_bytes,
        query_chunk=query_chunk,
        stream_key_chunk=stream_key_chunk,
        gather_max_cells=gather_max_cells,
        chunks=tuple(chunks),
        total_units=heads * blocks,
        head_groups=heads,
        unit_strategy_counts=unit_strategy_counts,
        max_chunk_bytes=max_chunk_bytes,
        total_semantic_pairs=total_pairs,
        total_gather_cells=total_gather_cells,
        block_score_cells=heads * blocks * blocks,
        compressed_store_bytes=heads * blocks * head_dim * SCRATCH_ELEMENT_BYTES,
        pooled_store_bytes=heads * blocks * head_dim * SCRATCH_ELEMENT_BYTES,
        output_bytes=(layout.rows * heads * head_dim * INPUT_ELEMENT_BYTES),
    )


# ---------------------------------------------------------------------------
# Production aim (computed, explicitly not executed)
# ---------------------------------------------------------------------------


def production_target_864x480_124f(
    *,
    prefix_segments: Sequence[object] = DEFAULT_PREFIX_SEGMENTS,
    heads: int = DEFAULT_PRODUCTION_HEADS,
    head_dim: int = DEFAULT_PRODUCTION_HEAD_DIM,
    temp_budget_bytes: int = 64 << 20,
    sparsity: float = V2_SPARSITY,
) -> dict[str, object]:
    """Aimed 864x480 / 124f V2 geometry + budget plan (arithmetic only).

    ``executed`` is always ``False``: this is the formula target for the
    production shape, not a measured run.  Every intermediate is reproducible
    from the pinned formulas and the explicit arguments.
    """
    geometry = latent_geometry(480, 864, 124)  # 864x480 = width x height
    layout = build_tile64_layout(geometry.video_shape, prefix_segments, sparsity)
    plan = plan_stream(layout, heads, head_dim, temp_budget_bytes=temp_budget_bytes)
    plan_receipt = plan.receipt()
    return {
        "executed": False,
        "execution_note": (
            "arithmetic aim only: geometry, block counts and scratch estimates "
            "are computed from the pinned formulas; no tensor was allocated or "
            "run at this shape in this workspace"),
        "request": {"height": 480, "width": 864, "frames": 124,
                    "shape_convention": "864x480 means width=864, height=480"},
        "geometry": geometry.receipt(),
        "layout": layout.receipt(),
        "plan": plan_receipt,
        "formula_sources": [
            PINNED_VLLM_OMNI_COMMIT,
            "time_request.py: 17n+5 frame alignment, 5n+2 video latent T",
            "pipeline_minimax_h3.py: latent_h = height // 16, latent_w = width // 16",
            "minimax_h3_blocks.py: patch_size = (1, 2, 2)",
            "fastvideo_h3.py / video_tiles.py: tile64 prefix chunks + (4,4,4) cubes",
        ],
        "production_observation_reference": dict(PRODUCTION_OBSERVATION_R76),
        "row_formula_reconciliation": {
            "formula_1344x768_video_rows": math.prod(
                latent_geometry(1344, 768, 124).video_shape),
            "observed_packed_rows_r76": PRODUCTION_OBSERVATION_R76["packed_rows_per_rank"],
            "reconciled": False,
            "note": (
                "the local formula gives the video patch rows only; the observed "
                "per-rank packed length includes components (prefix/audio/"
                "reference/padding) that are not evidenced locally, so no "
                "reconciliation claim is made"),
        },
        "non_claims": [
            "no tensor execution at 864x480 or 1344x768 in this workspace",
            "no timing, throughput, memory-residency or device claim",
            "no native provider integration or AscendC/TBE kernel",
            "head count 56 is 7 per-rank heads x ulysses 8 from the R76 log and "
            "is an explicit parameter, not a proven total",
        ],
    }


# ---------------------------------------------------------------------------
# Torch streaming executor
# ---------------------------------------------------------------------------

ADMITTED_INPUT_DTYPES: Final[tuple[str, ...]] = ("float16", "bfloat16")
ADMITTED_DEVICE_TYPES: Final[tuple[str, ...]] = ("cpu", "npu", "privateuseone")

NUMERIC_BOUNDARY: Final[tuple[str, ...]] = (
    "sparse attention scores/softmax/PV run in FP32 scratch over output-dtype "
    "inputs; the gather and streaming paths differ only in logit chunking, not "
    "in the values each query row sees",
    "the all-block gate compression is computed per head over every logical "
    "block, matching the pinned operator's dense-over-pools term",
    "the gate residual is cast to the output dtype and applied in that dtype, "
    "matching the pinned compressed.to(output.dtype) order",
    "block selection tie-break here is deterministic (score desc, lower block "
    "index); upstream torch.topk leaves tie order undefined",
    "single packed document (batch == 1); selected rows are always valid rows, "
    "so no attention mask is applied beyond chunk padding",
)


def _plan_layout_matches(plan: StreamPlan, layout: Tile64Layout) -> None:
    if plan.total_units != plan.heads * layout.logical_blocks:
        raise VsaStreamError(
            "plan does not cover every (head, query block) unit of this layout")
    for chunk in plan.chunks:
        if not 0 <= chunk.head < plan.heads:
            raise VsaStreamError(f"chunk {chunk.index} has invalid head")
        if not (0 <= chunk.query_block_start < chunk.query_block_stop
                <= layout.logical_blocks):
            raise VsaStreamError(f"chunk {chunk.index} has invalid query block range")
        if chunk.strategy == "gather":
            start, stop = chunk.query_block_start, chunk.query_block_stop
            query_max = max(layout.sizes[start:stop])
            prefix = stop <= layout.prefix_blocks
            selected_max = layout.rows if prefix else layout.video_selected_rows_bound
            if ((not prefix and start < layout.prefix_blocks)
                    or query_max != chunk.query_rows_max or selected_max != chunk.selected_rows_max
                    or chunk.gather_cells != chunk.query_blocks * query_max * selected_max):
                raise VsaStreamError(f"chunk {chunk.index} has invalid rectangular gather geometry")
            charged = _gather_chunk_bytes(chunk.query_blocks, query_max, selected_max, plan.head_dim)
            if charged != chunk.temporary_bytes or charged > plan.temp_budget_bytes:
                raise VsaStreamBudgetError(f"chunk {chunk.index} gathered rectangle exceeds or differs from its estimate")


def _static_shape(tensor, name: str) -> tuple[int, ...]:
    torch = _require_torch()
    if tensor.layout != torch.strided or tensor.device.type == "meta":
        raise VsaStreamUnsupportedError(f"{name} must be a real strided tensor")
    try:
        shape = tuple(tensor.shape)
    except Exception as exc:  # noqa: BLE001 - symbolic shape environment
        raise VsaStreamShapeError(f"{name} has no readable static shape: {exc}") from exc
    return tuple(_static_int(dim, f"{name}.shape[{i}]") for i, dim in enumerate(shape))


def _validate_inputs(query, key, value, gate, layout: Tile64Layout,
                     plan: StreamPlan) -> tuple[int, int]:
    torch = _require_torch()
    shapes = {name: _static_shape(tensor, name)
              for name, tensor in (("query", query), ("key", key),
                                   ("value", value), ("gate", gate))}
    for name, shape in shapes.items():
        if len(shape) != 4:
            raise VsaStreamUnsupportedError(f"{name} must be [B, rows, H, D], got {shape}")
        if shape[0] != 1:
            raise VsaStreamUnsupportedError(f"{name} batch must be 1, got {shape[0]}")
        if shape[1] != layout.rows:
            raise VsaStreamShapeError(
                f"{name} has {shape[1]} packed rows, layout has {layout.rows}")
    heads, head_dim = shapes["query"][2], shapes["query"][3]
    if (heads, head_dim) != (plan.heads, plan.head_dim):
        raise VsaStreamShapeError(
            f"input is {heads} heads x {head_dim} dim but the plan is "
            f"{plan.heads} x {plan.head_dim}")
    for name, tensor in (("query", query), ("key", key),
                         ("value", value), ("gate", gate)):
        if tensor.shape != query.shape:
            raise VsaStreamShapeError(f"{name} shape differs from query")
        if tensor.dtype not in (torch.float16, torch.bfloat16):
            raise VsaStreamUnsupportedError(
                f"{name} dtype must be one of {list(ADMITTED_INPUT_DTYPES)}, "
                f"got {tensor.dtype}")
        if tensor.device != query.device or tensor.dtype != query.dtype:
            raise VsaStreamUnsupportedError(f"{name} device/dtype must match query")
        if tensor.device.type not in ADMITTED_DEVICE_TYPES:
            raise VsaStreamUnsupportedError(
                f"{name} device type {tensor.device.type!r} is not admitted "
                f"({list(ADMITTED_DEVICE_TYPES)})")
    _plan_layout_matches(plan, layout)
    return heads, head_dim


def _block_pool(tensor, head: int, block_of_row, sizes_f32, blocks: int, device):
    """Per-block mean over valid rows for one head, FP32 accumulation."""
    torch = _require_torch()
    head_dim = tensor.shape[3]
    sums = torch.zeros((blocks, head_dim), dtype=torch.float32, device=device)
    sums.index_add_(0, block_of_row, tensor[0, :, head, :].to(torch.float32))
    return sums / sizes_f32.view(blocks, 1)


def _selected_video_blocks(scores, layout: Tile64Layout):
    """Top-k video key blocks for each query block row of ``scores``.

    ``scores`` is ``[n_query_blocks, logical_blocks]`` (or 1-D for one query
    block): the query-block axis is the leading axis and the **key-block axis is
    the last dimension**, so the video window must be sliced with
    ``scores[..., video_start:video_stop]``.  Returns
    ``[n_query_blocks, topk]`` indices in ``[video_start, video_stop)``.
    """
    torch = _require_torch()
    if scores.ndim not in (1, 2):
        raise VsaStreamError(
            f"scores must be 1-D or [query_blocks, blocks], got {tuple(scores.shape)}")
    video_start, video_stop = layout.span
    if scores.shape[-1] != layout.logical_blocks:
        raise VsaStreamError(
            f"scores last dim must be {layout.logical_blocks} key blocks, "
            f"got {tuple(scores.shape)}")
    order = torch.argsort(scores[..., video_start:video_stop], dim=-1,
                          descending=True, stable=True)[..., :layout.topk]
    selected = order + video_start
    # Defence in depth: the caller indexes ``layout.sizes[block]`` and builds
    # selected-KV row tables from these indices, so an out-of-window value must
    # fail loudly here rather than as an IndexError deep in the executor.
    if selected.numel():
        low = int(selected.min().item())
        high = int(selected.max().item())
        if low < video_start or high >= video_stop:
            raise VsaStreamError(
                f"selection produced block indices in [{low}, {high}] outside the "
                f"video window [{video_start}, {video_stop}); a key-block axis was "
                "probably sliced on the wrong dimension")
    return selected


def _attend_gather(query_rows, key_rows_index, key_rows_valid, key, value, head, scale):
    """Bounded selected gather: copies selected K/V, then one FP32 softmax/PV."""
    torch = _require_torch()
    gathered_k = key[0, key_rows_index, head, :].to(torch.float32)
    gathered_v = value[0, key_rows_index, head, :].to(torch.float32)
    logits = torch.matmul(query_rows, gathered_k.transpose(-2, -1)) * scale
    logits = logits.masked_fill(~key_rows_valid.unsqueeze(1), float("-inf"))
    weights = torch.softmax(logits, dim=-1)
    return torch.matmul(weights, gathered_v)


def _attend_stream(query_rows, key_row_list, key, value, head, scale, key_chunk):
    """FP32 streaming softmax over key-row chunks (running max/sum/accumulator)."""
    torch = _require_torch()
    query_rows = query_rows.unsqueeze(0)  # [1, q_rows, D]
    query_rows = query_rows.to(torch.float32)
    length = query_rows.shape[1]
    head_dim = query_rows.shape[2]
    if not key_row_list:
        raise VsaStreamError(f"head {head} unit selects no key rows")
    index = torch.tensor(key_row_list, dtype=torch.long, device=query_rows.device)
    running_max = torch.full((length,), -float("inf"), dtype=torch.float32,
                             device=query_rows.device)
    running_sum = torch.zeros((length,), dtype=torch.float32,
                              device=query_rows.device)
    accumulator = torch.zeros((length, head_dim), dtype=torch.float32,
                              device=query_rows.device)
    for start in range(0, index.numel(), key_chunk):
        chunk_index = index[start:start + key_chunk]
        chunk_k = key[0, chunk_index, head, :].to(torch.float32)
        chunk_v = value[0, chunk_index, head, :].to(torch.float32)
        logits = torch.matmul(query_rows[0], chunk_k.transpose(0, 1)) * scale
        chunk_max = logits.max(dim=-1).values
        new_max = torch.maximum(running_max, chunk_max)
        alpha = torch.exp(running_max - new_max)
        scaled = torch.exp(logits - new_max.unsqueeze(-1))
        running_sum = running_sum * alpha + scaled.sum(dim=-1)
        accumulator = accumulator * alpha.unsqueeze(-1) + torch.matmul(scaled, chunk_v)
        running_max = new_max
    safe_sum = torch.clamp(running_sum, min=torch.finfo(torch.float32).tiny)
    return accumulator / safe_sum.unsqueeze(-1)


@dataclass(frozen=True)
class StreamResult:
    output: object
    receipt: dict[str, object]


def stream_vsa_forward(query, key, value, gate, layout: Tile64Layout,
                       plan: StreamPlan, *, out=None) -> StreamResult:
    """Execute the pinned V2 operator with budget-bounded FP32 scratch.

    Inputs are ``[1, rows, H, D]`` in the original packed-row order with dtype
    ``float16`` (910A candidate) or ``bfloat16`` (upstream reference).  Returns
    the same shape in the input dtype plus a receipt of executed actions.
    """
    torch = _require_torch()
    heads, head_dim = _validate_inputs(query, key, value, gate, layout, plan)
    device = query.device
    dtype = query.dtype
    rows = layout.rows
    blocks = layout.logical_blocks
    scale = float(head_dim) ** -0.5

    sizes_f32 = torch.tensor(layout.sizes, dtype=torch.float32, device=device)
    block_of_row = torch.tensor(layout.block_of_row(), dtype=torch.long, device=device)
    # Padded table of every block's valid packed rows (budget-charged, 8 B/cell).
    block_rows_table = torch.zeros((blocks, layout.tile_size), dtype=torch.long,
                                   device=device)
    for block in range(blocks):
        block_rows = layout.block_rows(block)
        block_rows_table[block, :len(block_rows)] = torch.tensor(
            block_rows, dtype=torch.long, device=device)
    prefix_row_index = torch.tensor(layout.partition[:layout.prefix_rows],
                                    dtype=torch.long, device=device)
    all_video_blocks = list(range(*layout.span))

    if out is None:
        output = torch.zeros((1, rows, heads, head_dim), dtype=dtype, device=device)
        output_allocated = True
    else:
        if (tuple(out.shape) != (1, rows, heads, head_dim)
                or out.dtype != dtype or out.device != device):
            raise VsaStreamUnsupportedError(
                f"out must be {(1, rows, heads, head_dim)} {dtype} on {device}, "
                f"got {tuple(out.shape)} {out.dtype} on {out.device}")
        output = out
        output_allocated = False
    executed_actions: list[dict[str, object]] = []
    gathered_cells = 0
    semantic_pairs = 0
    block_score_cells = 0
    gathered_units = 0
    streamed_units = 0
    strategy_counts: dict[str, int] = {"gather": 0, "stream": 0}

    for head in range(heads):
        q_pool = _block_pool(query, head, block_of_row, sizes_f32, blocks, device)
        k_pool = _block_pool(key, head, block_of_row, sizes_f32, blocks, device)
        v_pool = _block_pool(value, head, block_of_row, sizes_f32, blocks, device)

        chunks_for_head = [chunk for chunk in plan.chunks if chunk.head == head]
        if not chunks_for_head:  # pragma: no cover - plan covers every unit
            raise VsaStreamError(f"plan has no chunk for head {head}")
        for chunk in chunks_for_head:
            query_start, query_stop = chunk.query_block_start, chunk.query_block_stop
            n_qb = query_stop - query_start
            # All-block score chunk: selection (per head) + gate compression.
            scores = torch.matmul(q_pool[query_start:query_stop], k_pool.T) * scale
            selected_video = _selected_video_blocks(scores, layout)
            block_weights = torch.softmax(scores, dim=-1)
            compressed = torch.matmul(block_weights, v_pool)  # [n_qb, D]
            block_score_cells += int(scores.shape[0] * scores.shape[1])
            action = chunk.receipt()
            action["block_score_cells"] = int(scores.shape[0] * scores.shape[1])
            action["materialised_logit_cells"] = 0
            action["semantic_pairs_executed"] = 0

            if chunk.strategy == "gather":
                selected_rows_max = chunk.selected_rows_max
                index = torch.zeros((n_qb, selected_rows_max), dtype=torch.long,
                                    device=device)
                valid = torch.zeros((n_qb, selected_rows_max), dtype=torch.bool,
                                    device=device)
                index[:, :layout.prefix_rows] = prefix_row_index
                valid[:, :layout.prefix_rows] = True
                for offset in range(n_qb):
                    query_block = query_start + offset
                    if query_block < layout.prefix_blocks:
                        selected = all_video_blocks
                    else:
                        selected = selected_video[offset].tolist()
                    cursor = layout.prefix_rows
                    for block in selected:
                        size = layout.sizes[block]
                        index[offset, cursor:cursor + size] = block_rows_table[block, :size]
                        valid[offset, cursor:cursor + size] = True
                        cursor += size
                # A partial edge chunk is charged for its own maximum query
                # rows, not a 64-row tile elsewhere in the document. Use the
                # same extent for the actual batch matmul and counters.
                query_rows_max = chunk.query_rows_max
                query_rows = torch.zeros((n_qb, query_rows_max, head_dim),
                                         dtype=torch.float32, device=device)
                for offset in range(n_qb):
                    query_block = query_start + offset
                    size = layout.sizes[query_block]
                    rows_here = block_rows_table[query_block, :size]
                    query_rows[offset, :size] = query[0, rows_here, head, :].to(torch.float32)
                core = _attend_gather(query_rows, index, valid, key, value, head, scale)
                compressed_dtype = compressed.to(dtype)
                for offset in range(n_qb):
                    query_block = query_start + offset
                    size = layout.sizes[query_block]
                    rows_here = block_rows_table[query_block, :size]
                    core_dtype = core[offset, :size].to(dtype)
                    residual = (gate[0, rows_here, head, :]
                                * compressed_dtype[offset].unsqueeze(0))
                    output[0, rows_here, head, :] = core_dtype + residual
                    semantic_pairs += int(size * int(valid[offset].sum().item()))
                materialised = n_qb * query_rows_max * selected_rows_max
                gathered_cells += materialised
                action["materialised_logit_cells"] = materialised
                action["semantic_pairs_executed"] = int(
                    sum(int(layout.sizes[query_start + offset])
                        * int(valid[offset].sum().item()) for offset in range(n_qb)))
                action["gather_selected_rows_max"] = selected_rows_max
                action["gather_query_rows_max"] = query_rows_max
                gathered_units += n_qb
                strategy_counts["gather"] += 1
            else:
                for offset in range(n_qb):
                    query_block = query_start + offset
                    size = layout.sizes[query_block]
                    rows_here = block_rows_table[query_block, :size]
                    if query_block < layout.prefix_blocks:
                        key_blocks = list(range(blocks))
                    else:
                        key_blocks = (list(range(layout.prefix_blocks))
                                      + selected_video[offset].tolist())
                    key_row_list: list[int] = []
                    for block in key_blocks:
                        key_row_list.extend(layout.block_rows(block))
                    unit_query = query[0, rows_here, head, :]
                    core = _attend_stream(unit_query, key_row_list, key, value, head,
                                          scale, chunk.stream_key_chunk)
                    core_dtype = core.to(dtype)
                    compressed_dtype = compressed[offset].to(dtype)
                    residual = (gate[0, rows_here, head, :]
                                * compressed_dtype.unsqueeze(0))
                    output[0, rows_here, head, :] = core_dtype + residual
                    pairs = int(size) * len(key_row_list)
                    semantic_pairs += pairs
                    action["materialised_logit_cells"] = int(
                        action["materialised_logit_cells"]) + pairs
                    action["semantic_pairs_executed"] = int(
                        action["semantic_pairs_executed"]) + pairs
                    streamed_units += 1
                strategy_counts["stream"] += 1
            executed_actions.append(action)

    output = output.to(dtype)
    receipt: dict[str, object] = {
        "operator": "MiniMaxH3VSAImpl tile64 streaming prototype",
        "is_pinned_v2_operator": True,
        "provenance": {
            "vllm_omni_repo": PINNED_VLLM_OMNI_REPO,
            "vllm_omni_commit": PINNED_VLLM_OMNI_COMMIT,
            "operator_git_blob": PINNED_OPERATOR_GIT_BLOB,
            "fastvideo_kernel_version": PINNED_FASTVIDEO_KERNEL_VERSION,
            "fastvideo_kernel_sdist_sha256": PINNED_FASTVIDEO_KERNEL_SDIST_SHA256,
            "v2_model_id": PINNED_V2_MODEL_ID,
            "v2_revision": PINNED_V2_REVISION,
        },
        "execution": {
            "engine": "torch",
            "torch_version": str(torch.__version__),
            "device_type": device.type,
            "device": str(device),
            "input_dtype": str(dtype),
            "compute_dtype": "torch.float32",
            "batch": 1,
            "rows": rows,
            "heads": heads,
            "head_dim": head_dim,
            "logical_blocks": blocks,
            "output_shape": [1, rows, heads, head_dim],
            "output_allocated_by_engine": output_allocated,
            "output_bytes": rows * heads * head_dim * INPUT_ELEMENT_BYTES,
        },
        "layout": layout.receipt(),
        "plan": plan.receipt(),
        "budget": {
            "temp_budget_bytes": plan.temp_budget_bytes,
            "max_chunk_bytes": plan.max_chunk_bytes,
            "within_budget": plan.max_chunk_bytes <= plan.temp_budget_bytes,
            "block_rows_table_bytes": blocks * layout.tile_size * 8,
            "pooled_head_bytes": 3 * blocks * head_dim * SCRATCH_ELEMENT_BYTES,
        },
        "cells": {
            "semantic_selected_pairs": semantic_pairs,
            "materialised_gather_cells": gathered_cells,
            "block_score_cells": block_score_cells,
            "gathered_units": gathered_units,
            "streamed_units": streamed_units,
            "chunk_strategy_counts": strategy_counts,
            "note": (
                "semantic_selected_pairs counts q_rows * selected_valid_rows; "
                "materialised_gather_cells counts the logits the gather path "
                "actually computed including its chunk padding, so it can be "
                "larger; block_score_cells is the pinned all-block gate/selection "
                "pass over every pool, which is genuinely dense over blocks"),
        },
        "structure": {
            "dense_fallback_used": False,
            "dense_attention_materialised": False,
            "dense_provider_used": False,
            "all_query_blocks_x_max_keys_allocated": False,
            "prefix_queries_dense_by_rule": True,
            "gate_over_all_pools_per_head": True,
            "actions": executed_actions,
        },
        "numeric_boundary": list(NUMERIC_BOUNDARY),
        "claims": {
            "torch_execution_performed": True,
            "npu_execution_performed": device.type != "cpu",
            "production_shape_executed": False,
            "timing_or_throughput_claimed": False,
            "native_provider_integration_claimed": False,
            "kernel_elementwise_parity_claimed": False,
        },
    }
    return StreamResult(output=output, receipt=receipt)


# ---------------------------------------------------------------------------
# Handoff
# ---------------------------------------------------------------------------

HANDOFF: Final[dict[str, object]] = {
    "scope": "memory-bounded streaming V2 sparse+gate prototype (arithmetic, "
             "no native provider integration)",
    "implemented": [
        "pinned latent geometry (17n+5 frames, 5n+2 video latent T, //16 spatial, "
        "(1,2,2) patch) and exact tile64 per-head layout",
        "budget planner charging every FP32 temporary; chunking over heads and "
        "query blocks; bounded selected gather plus FP32 streaming softmax "
        "fallback; hard refusal when even the minimal unit exceeds the budget",
        "streaming executor with per-head block pooling, chunked all-block gate "
        "compression, per-head top-k selection and compact selected-KV attention",
        "receipts with executed actions, semantic-vs-materialised cell counts, "
        "budget arithmetic and explicit non-claims",
        "864x480/124f arithmetic aim marked executed=False, with the R76 "
        "FA910A production observation recorded but not claimed as reconciled",
    ],
    "not_implemented": [
        "native provider integration / torch_npu ops / AscendC/TBE kernel",
        "batched documents, tile128 multi-region layout, multi-span ref rates",
        "DP/TP/USP collective integration (the prototype is a single-process "
        "attention call)",
        "any production-shape execution in this workspace",
    ],
    "executed_here": {
        "geometry_and_layout": "executed (stdlib)",
        "budget_planning_and_refusals": "executed (stdlib)",
        "production_target_arithmetic": "executed (stdlib), marked executed=False",
        "numpy_mirror_of_the_streaming_math": "executed (numpy 2.3.5)",
        "torch_executor": "NOT executed: no torch in this workspace; the torch "
                          "tests are authored and skipped",
    },
    "host_commands": [
        "python3 -B -m unittest discover -s artifacts/deploy/variants/fastvideo/tests",
        "python3 -B -m unittest artifacts/deploy/variants/fastvideo/tests/"
        "test_vsa_910a_stream_candidate.py -v",
    ],
    "lead_followups": [
        "add vsa_910a_stream_candidate.py and its test file to "
        "make_manifest.py::FILES and regenerate manifest.json (lead-owned)",
        "run the torch tests on the CPU-Torch staging host, including the "
        "head_dim=128 guarded medium case and the streaming-strategy path",
        "only after that: measure a real head_dim=128 attention call and compare "
        "the receipt's cell counts and scratch estimate against measured HBM",
    ],
    "non_claims": [
        "no NPU/CANN execution, no timing, no throughput, no memory-residency claim",
        "no production 864x480/1344x768 execution",
        "no reconciliation of the local row formula with the R76 FA910A N=41792",
        "no native provider integration; nothing wired into vLLM-Omni",
        "no weight tensor was read, downloaded or converted",
    ],
}


def handoff_note() -> dict[str, object]:
    """Return the handoff mapping with environment facts attached."""
    return {
        "scope": HANDOFF["scope"],
        "implemented": list(HANDOFF["implemented"]),
        "not_implemented": list(HANDOFF["not_implemented"]),
        "executed_here": dict(HANDOFF["executed_here"]),
        "host_commands": list(HANDOFF["host_commands"]),
        "lead_followups": list(HANDOFF["lead_followups"]),
        "non_claims": list(HANDOFF["non_claims"]),
        "torch_available": TORCH_AVAILABLE,
        "torch_import_error": TORCH_IMPORT_ERROR,
    }


__all__ = [
    "ADMITTED_DEVICE_TYPES",
    "ADMITTED_INPUT_DTYPES",
    "ChunkAction",
    "DEFAULT_PREFIX_SEGMENTS",
    "DEFAULT_PRODUCTION_HEAD_DIM",
    "DEFAULT_PRODUCTION_HEADS",
    "DEFAULT_QUERY_CHUNK",
    "DEFAULT_STREAM_KEY_CHUNK",
    "FRAME_ALIGN_MODULUS",
    "FRAME_ALIGN_REMAINDER",
    "HANDOFF",
    "H3_BLOCK_ELEMENTS",
    "H3_TILE_SIZE",
    "H3_VIDEO_TILE",
    "LATENT_T_BASE",
    "LATENT_T_STEP",
    "LatentGeometry",
    "MAX_ADMITTED_BLOCKS",
    "MAX_ADMITTED_HEAD_DIM",
    "MAX_ADMITTED_HEADS",
    "MAX_ADMITTED_ROWS",
    "MAX_TEMP_BUDGET_BYTES",
    "MIN_TEMP_BUDGET_BYTES",
    "NUMERIC_BOUNDARY",
    "PATCH_SIZE",
    "PINNED_FASTVIDEO_KERNEL_SDIST_SHA256",
    "PINNED_FASTVIDEO_KERNEL_VERSION",
    "PINNED_OPERATOR_GIT_BLOB",
    "PINNED_V2_MODEL_ID",
    "PINNED_V2_REVISION",
    "PINNED_VLLM_OMNI_COMMIT",
    "PINNED_VLLM_OMNI_REPO",
    "PRODUCTION_OBSERVATION_R76",
    "SCRATCH_ELEMENT_BYTES",
    "SPATIAL_COMPRESSION",
    "StreamPlan",
    "StreamResult",
    "TORCH_AVAILABLE",
    "TORCH_IMPORT_ERROR",
    "Tile64Layout",
    "UnitEstimate",
    "V2_SPARSITY",
    "VsaStreamBudgetError",
    "VsaStreamError",
    "VsaStreamShapeError",
    "VsaStreamUnavailable",
    "VsaStreamUnsupportedError",
    "align_frame_count",
    "build_tile64_layout",
    "estimate_unit",
    "ESTIMATE_SAFETY_FACTOR",
    "frame_count_from_video_latent_t",
    "handoff_note",
    "latent_geometry",
    "non_pad_index",
    "plan_stream",
    "prefix_block_sizes",
    "production_target_864x480_124f",
    "stream_vsa_forward",
    "untile_index",
    "video_block_sizes",
    "video_latent_t",
    "video_tile_partition",
]