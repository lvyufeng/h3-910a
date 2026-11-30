#!/usr/bin/env python3
"""Stand-alone Torch/NPU (Ascend) candidate for the pinned MiniMax-H3 VSA operator.

Operator under test
-------------------
``FastVideo/FastVideo-FastH3-8-Step-V2`` @ ``3da2ddfe1954d9cda4c05b643dc0f26007a655c5``
declares ``attention_backend=VIDEO_SPARSE_ATTN_H3`` / ``vsa_sparsity=0.8`` /
``vsa_tile_size=64``, served by ``FASTVIDEO_VSA``.  The operator mathematics is
pinned from ``vllm-project/vllm-omni`` @
``8656334235dcd1c034dc61443fbcf6e3c4550ce3``:

* ``.../minimax_h3/attention/fastvideo_h3.py`` (git blob ``1c1af46a829f``)
  -- ``MiniMaxH3VSAImpl``: geometry, tile scores, block map, learned gate.
* ``.../attention/ops/block_sparse.py`` -- ``mean_pool_tiles``,
  ``build_prefix_dense_block_map``.
* ``.../attention/ops/video_tiles.py`` -- 3-D tile partition, variable block
  sizes, non-pad/untile bookkeeping.
* ``.../attention/backends/fastvideo_vsa.py`` -- tiling, ``gate_compress``
  plumbing, provider resolution.
* ``fastvideo-kernel==0.3.4`` (PyPI sdist ``sha256=e6c3fb2d...79ef5c``) --
  ``block_sparse_attn_triton.py``: softmax over the *selected* blocks' valid
  rows only, non-selected columns masked to ``-inf``, no other mask.

The source-proven semantics reproduced here (see ``vsa_h3_replay.py`` for the
independent double-precision replay and ``README.md`` sections 4-5):

1. **Geometry** -- each prefix segment splits into 64-element chunks plus a
   final remainder; the target video is tiled as a 3-D ``(4,4,4)`` cube grid;
   rows pack as ``prefix ++ video`` and are restored via
   ``non_pad[argsort(partition)]``.  Edge tiles are partial (fewer than 64
   valid rows) and only their valid rows may ever be touched.
2. **Tile scores** -- per-block mean pooling of Q and K with FP32
   accumulation over valid rows only, then
   ``scores = q_pool @ k_pool^T * head_dim**-0.5`` in FP32.
3. **Selection** -- ``count = max(1, min(ceil(rate*(end-start)), end-start))``
   with ``rate = 1 - sparsity`` (V2 leaves ``vsa_h3_ref_keep_rate=None``), a
   per-query-block top-``count`` over *video* key blocks, then every query
   block keeps all prefix key blocks and every prefix query block keeps all
   key blocks.
4. **Sparse attention** -- for each (head, query block) only the union of the
   *valid rows* of its selected key blocks enters the softmax.  No dense
   pairwise matrix is ever materialised over all rows.  Prefix query blocks are
   dense by the pinned rule, so they are bucketed separately from the sparse
   video query blocks: the video group's K width is at most
   ``prefix_rows + topk * tile`` instead of the full packed row count.  The
   receipt reports the materialised (padded) score cells and the semantic
   selected q-k pairs as separate numbers, so padded cells are never presented
   as sparse work.
5. **All-block mean compression x trained gate** -- V2 additionally adds
   ``gate[row] * (softmax(scores[query_block]) @ v_pool)`` where the
   compression softmax is over **all** logical blocks, including blocks the
   sparse attention did not select.  ``to_gate_compress`` is a required V2
   checkpoint parameter, so this term is part of the operator, not an option.

What this candidate is not
--------------------------
* It is **not** the Triton kernel.  It keeps probabilities in FP32 for the PV
  reduction (optionally rounded to the compute dtype with
  ``round_probabilities_to_dtype=True``) while the kernel keeps BF16 ``p``;
  it computes QK by upcasting to an FP32/fp64 accumulator, which is the exact
  sum of the (fp16/bf16) products modulo accumulation order.  Element-wise
  agreement with the GPU kernel needs a BF16-emulating host run.
* It is **not** the pinned operator's ``forward_npu``, which is plain dense
  attention and drops the learned gate.  This candidate deliberately fails
  closed instead of substituting dense attention.
* It is **not** admitted for arbitrary production shapes.  Only the explicit
  diagnostic plans in :data:`ADMITTED_DIAGNOSTIC_PLANS` are accepted, and only
  ``float16`` (the 910A candidate dtype) or ``bfloat16`` (the upstream
  reference dtype) inputs are accepted.
* No timing, quality, memory or NPU-execution result is claimed.  The receipt
  records only what actually ran.

Torch is imported lazily: the geometry, admission and selection-reference
helpers are stdlib-only so the plan can be audited without torch, and every
tensor entry point raises :class:`VsaCandidateUnavailable` when torch is
missing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Mapping, Sequence

# ---------------------------------------------------------------------------
# Provenance pins (identical to the lane's vendored evidence)
# ---------------------------------------------------------------------------

PINNED_VLLM_OMNI_REPO: Final = "vllm-project/vllm-omni"
PINNED_VLLM_OMNI_COMMIT: Final = "8656334235dcd1c034dc61443fbcf6e3c4550ce3"
PINNED_OPERATOR_GIT_BLOB: Final = "1c1af46a829f5fceefa0db8b60f85d0487134b3c"
PINNED_FASTVIDEO_KERNEL_VERSION: Final = "0.3.4"
PINNED_FASTVIDEO_KERNEL_SDIST_SHA256: Final = (
    "e6c3fb2d4e9615d07ac81de3bc821e3c9224bc21e9d83be734e0cefcb379ef5c")
PINNED_V2_MODEL_ID: Final = "FastVideo/FastVideo-FastH3-8-Step-V2"
PINNED_V2_REVISION: Final = "3da2ddfe1954d9cda4c05b643dc0f26007a655c5"

#: ``vsa_tile_size`` the V2 release pins.  Tile 128 is the Omni P2 multi-region
#: layout (a different operator) and is refused here.
H3_TILE_SIZE: Final = 64
#: The 3-D video tile the tile64 H3 geometry uses.
H3_VIDEO_TILE: Final[tuple[int, int, int]] = (4, 4, 4)
#: Rows per logical block (prefix chunk or video cube).
H3_BLOCK_ELEMENTS: Final = 64

# ---------------------------------------------------------------------------
# Admission (fail closed: only explicitly admitted diagnostic work)
# ---------------------------------------------------------------------------

#: Diagnostic plans this candidate admits.  Each entry is
#: ``(prefix_segments, video_shape, sparsity)``.  The first entry is the lane's
#: source-proven V2 default plan (prefix 128 + 8x8x8 cubes -> 2 prefix blocks,
#: 8 video blocks, ``ceil(0.2*8)=2`` top-k, 640 packed rows).  ``partial-tiles``
#: and ``edge-blocks`` exercise edge cubes whose valid row counts are
#: 64/16/4/1.  ``control-all-blocks-selected`` keeps every block so the sparse
#: path can be compared against the fully-selected limit.
ADMITTED_DIAGNOSTIC_PLANS: Final[Mapping[str, tuple[tuple[int, ...], tuple[int, int, int], float]]] = {
    "v2-default-plan": ((128,), (8, 8, 8), 0.8),
    "partial-tiles": ((10, 70), (5, 5, 5), 0.8),
    "edge-blocks": ((8,), (3, 5, 5), 0.8),
    "control-all-blocks-selected": ((10, 70), (5, 5, 5), 0.0),
}

#: Hard bounds that keep this a diagnostic rather than a production operator.
MAX_DIAGNOSTIC_ROWS: Final = 1024
MAX_DIAGNOSTIC_BLOCKS: Final = 64
MAX_DIAGNOSTIC_HEADS: Final = 8
MAX_DIAGNOSTIC_HEAD_DIM: Final = 64

#: 910A has no native BF16 compute, so the candidate dtype is FP16; BF16 is
#: admitted only as the upstream reference dtype for parity runs.
ADMITTED_INPUT_DTYPES: Final[tuple[str, ...]] = ("float16", "bfloat16")

#: Device kinds this candidate runs on.  CPU is the oracle/parity device; NPU
#: (torch_npu reports ``npu`` or ``privateuseone``) is the target.  Anything
#: else is refused instead of silently producing a differently-backed result.
ADMITTED_DEVICE_TYPES: Final[tuple[str, ...]] = ("cpu", "npu", "privateuseone")

#: Numeric boundaries of this candidate, reported verbatim in every receipt.
NUMERIC_BOUNDARY: Final[tuple[str, ...]] = (
    "QK and PV run with an FP32 (or fp64 on CPU) accumulator over upcast "
    "inputs; this is the exact product sum modulo accumulation order, not the "
    "Triton BF16 dot sequence",
    "probabilities stay FP32 unless round_probabilities_to_dtype=True, which "
    "emulates the kernel's BF16 p; the kernel's BF16 p is the default upstream",
    "the gate residual is computed in the output dtype, matching the pinned "
    "`compressed.to(output.dtype)` + multiply + add order",
    "block selection tie-break here is deterministic (score desc, lower block "
    "index); upstream torch.topk leaves tie order undefined",
    "single packed document only (batch == 1); a batched caller is refused",
)


class VsaCandidateError(ValueError):
    """Base class for every refusal or contract violation."""


class VsaCandidateUnavailable(RuntimeError):
    """Torch is not importable, so no tensor entry point can run."""


class VsaAdmissionError(VsaCandidateError):
    """The requested plan/shape is not an admitted diagnostic configuration."""


class VsaSymbolicInputError(VsaCandidateError):
    """A dimension is symbolic or otherwise not a static int."""


class VsaUnsupportedError(VsaCandidateError):
    """A dtype/device/option outside the explicitly admitted set."""


class VsaNonFiniteError(VsaCandidateError):
    """An input tensor contains NaN or Inf, so the run fails closed."""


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
        raise VsaCandidateUnavailable(
            "this candidate needs torch; import failed with "
            f"{TORCH_IMPORT_ERROR!r}. Geometry/admission helpers stay usable "
            "without it, tensor execution does not.")
    return _torch


# ---------------------------------------------------------------------------
# Geometry (video_tiles.py + fastvideo_h3.py::_get_h3_tile_metadata)
# ---------------------------------------------------------------------------


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _static_int(value: object, name: str) -> int:
    """Return a static int or fail closed on symbolic/unknown values."""
    if isinstance(value, bool):
        raise VsaSymbolicInputError(f"{name} must be an int, got bool {value!r}")
    if type(value) is int:  # noqa: E721 - deliberately excludes SymInt subclasses
        return int(value)
    raise VsaSymbolicInputError(
        f"{name} must be a static int, got {value!r} of type "
        f"{type(value).__name__} (symbolic shapes are not admitted)")


def _check_positive_shape(shape: Sequence[object], name: str) -> tuple[int, ...]:
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise VsaAdmissionError(f"{name} must be a sequence of ints, got {shape!r}")
    values = tuple(_static_int(value, f"{name}[{i}]") for i, value in enumerate(shape))
    if not values:
        raise VsaAdmissionError(f"{name} must be non-empty")
    if any(value < 1 for value in values):
        raise VsaAdmissionError(f"{name} entries must be positive, got {values!r}")
    return values


def video_tile_partition(
    video_shape: Sequence[object],
    tile: Sequence[object] = H3_VIDEO_TILE,
) -> tuple[int, ...]:
    """``get_tile_partition_indices``: flattened video rows grouped by 3-D cube."""
    shape = _check_positive_shape(video_shape, "video_shape")
    cube = _check_positive_shape(tile, "tile")
    if len(shape) != 3 or len(cube) != 3:
        raise VsaAdmissionError(
            f"H3 tile64 geometry needs a 3-D video grid and 3-D cube, got {shape} / {cube}")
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
    """``construct_variable_block_sizes``: valid rows per 3-D cube (edge cubes partial)."""
    shape = _check_positive_shape(video_shape, "video_shape")
    cube = _check_positive_shape(tile, "tile")
    if len(shape) != 3 or len(cube) != 3:
        raise VsaAdmissionError(
            f"H3 tile64 geometry needs a 3-D video grid and 3-D cube, got {shape} / {cube}")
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


def prefix_block_sizes(
    prefix_segments: Sequence[object],
    block_elements: int = H3_BLOCK_ELEMENTS,
) -> tuple[int, ...]:
    """``_get_h3_tile_metadata`` prefix split: 64-element chunks + final remainder."""
    segments = _check_positive_shape(prefix_segments, "prefix_segments")
    block = _static_int(block_elements, "block_elements")
    if block != H3_BLOCK_ELEMENTS:
        raise VsaAdmissionError(
            f"tile64 H3 prefix chunks are {H3_BLOCK_ELEMENTS} rows, got {block}")
    sizes: list[int] = []
    for segment in segments:
        full, remainder = divmod(segment, block)
        sizes.extend([block] * full)
        if remainder:
            sizes.append(remainder)
    return tuple(sizes)


def non_pad_index(
    block_sizes: Sequence[object],
    block_elements: int = H3_BLOCK_ELEMENTS,
) -> tuple[int, ...]:
    """``get_non_pad_index``: padded positions that hold valid rows."""
    sizes = tuple(_static_int(value, f"block_sizes[{i}]")
                  for i, value in enumerate(block_sizes))
    block = _static_int(block_elements, "block_elements")
    positions: list[int] = []
    for block_index, size in enumerate(sizes):
        if not 1 <= size <= block:
            raise VsaAdmissionError(
                f"block {block_index} has invalid size {size} for block {block}")
        positions.extend(range(block_index * block, block_index * block + size))
    return tuple(positions)


def untile_index(
    partition: Sequence[object],
    non_pad: Sequence[object],
) -> tuple[int, ...]:
    """``non_pad[argsort(partition)]``: padded position of every original row."""
    order = tuple(_static_int(value, f"partition[{i}]")
                  for i, value in enumerate(partition))
    padded = tuple(_static_int(value, f"non_pad[{i}]")
                   for i, value in enumerate(non_pad))
    total = len(order)
    if len(padded) != total:
        raise VsaAdmissionError("partition and non_pad must have the same length")
    if sorted(order) != list(range(total)):
        raise VsaAdmissionError("partition must be a permutation of the packed rows")
    original_to_position = [0] * total
    for padded_pos, original_row in enumerate(order):
        original_to_position[original_row] = padded_pos
    return tuple(padded[original_to_position[row]] for row in range(total))


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VsaCandidatePlan:
    """Frozen tile64 VSA plan (mirrors the pinned ``_forward_h3`` tile64 branch)."""

    admission_id: str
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

    @property
    def video_query_max_rows(self) -> int:
        """Upper bound on key rows any video query block may select."""
        return self.prefix_rows + self.topk * self.tile_size

    def receipt(self) -> dict[str, object]:
        return {
            "admission_id": self.admission_id,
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
            "prefix_rows": self.prefix_rows,
            "video_rows": self.video_rows,
            "video_query_max_rows": self.video_query_max_rows,
        }


def _build_plan(
    prefix_segments: Sequence[object],
    video_shape: Sequence[object],
    sparsity: object,
    *,
    tile_size: object = H3_TILE_SIZE,
    ref_keep_rate: object = None,
    admission_id: str | None = None,
) -> VsaCandidatePlan:
    block = _static_int(tile_size, "tile_size")
    if block != H3_TILE_SIZE:
        raise VsaAdmissionError(
            f"this candidate implements the V2 tile {H3_TILE_SIZE}; tile {block} "
            "is the Omni P2 multi-region operator and is a different contract")
    if ref_keep_rate is not None:
        raise VsaUnsupportedError(
            "V2 pins vsa_h3_ref_keep_rate=None; the tile64 single-region path "
            "ignores a supplied reference rate upstream, so it is refused here "
            "instead of being reinterpreted")
    if isinstance(sparsity, bool) or not isinstance(sparsity, (int, float)):
        raise VsaAdmissionError(f"sparsity must be a real number, got {sparsity!r}")
    sparsity_value = float(sparsity)
    if not math.isfinite(sparsity_value) or not 0.0 <= sparsity_value < 1.0:
        raise VsaAdmissionError(f"sparsity must lie in [0, 1), got {sparsity_value!r}")

    segments = _check_positive_shape(prefix_segments, "prefix_segments")
    shape = _check_positive_shape(video_shape, "video_shape")
    if len(shape) != 3:
        raise VsaAdmissionError(f"video_shape must be a 3-D latent grid, got {shape!r}")

    prefix_sizes = prefix_block_sizes(segments, block)
    prefix_len = sum(segments)
    video_partition = video_tile_partition(shape, H3_VIDEO_TILE)
    video_sizes = video_block_sizes(shape, H3_VIDEO_TILE)
    if len(video_partition) != math.prod(shape):
        raise VsaAdmissionError("video tile partition does not cover the latent grid")
    if sum(video_sizes) != math.prod(shape):
        raise VsaAdmissionError("video block sizes do not sum to the latent volume")

    partition = tuple(range(prefix_len)) + tuple(row + prefix_len for row in video_partition)
    sizes = prefix_sizes + video_sizes
    non_pad = non_pad_index(sizes, block)
    untile = untile_index(partition, non_pad)
    total = prefix_len + math.prod(shape)
    if sum(sizes) != total or len(non_pad) != total or len(untile) != total:
        raise VsaAdmissionError(
            f"invalid H3 VSA geometry: prefix={segments}, video={shape}, "
            f"sizes_sum={sum(sizes)}, total={total}")

    prefix_blocks = len(prefix_sizes)
    video_blocks = len(video_sizes)
    rate = 1.0 - sparsity_value
    topk = max(1, min(math.ceil(rate * video_blocks), video_blocks))
    plan = VsaCandidatePlan(
        admission_id=admission_id or "",
        prefix_segments=segments,
        video_shape=shape,
        sparsity=sparsity_value,
        tile_size=block,
        ref_keep_rate=None,
        prefix_blocks=prefix_blocks,
        video_blocks=video_blocks,
        logical_blocks=prefix_blocks + video_blocks,
        sizes=sizes,
        partition=partition,
        non_pad=non_pad,
        untile=untile,
        span=(prefix_blocks, prefix_blocks + video_blocks),
        rate=rate,
        topk=topk,
    )
    _check_diagnostic_bounds(plan)
    return plan


def _check_diagnostic_bounds(plan: VsaCandidatePlan) -> None:
    if plan.rows > MAX_DIAGNOSTIC_ROWS:
        raise VsaAdmissionError(
            f"{plan.rows} packed rows exceeds the diagnostic bound "
            f"{MAX_DIAGNOSTIC_ROWS}")
    if plan.logical_blocks > MAX_DIAGNOSTIC_BLOCKS:
        raise VsaAdmissionError(
            f"{plan.logical_blocks} logical blocks exceeds the diagnostic bound "
            f"{MAX_DIAGNOSTIC_BLOCKS}")
    if plan.padded_rows > MAX_DIAGNOSTIC_ROWS:
        raise VsaAdmissionError(
            f"{plan.padded_rows} padded rows exceeds the diagnostic bound "
            f"{MAX_DIAGNOSTIC_ROWS}")


def admitted_plan_ids() -> tuple[str, ...]:
    """The diagnostic plan ids this candidate admits, in declaration order."""
    return tuple(ADMITTED_DIAGNOSTIC_PLANS)


def build_admitted_plan(plan_id: str) -> VsaCandidatePlan:
    """Build a whitelisted diagnostic plan; anything else fails closed."""
    if not isinstance(plan_id, str) or plan_id not in ADMITTED_DIAGNOSTIC_PLANS:
        raise VsaAdmissionError(
            f"{plan_id!r} is not an admitted diagnostic plan; admitted: "
            f"{list(ADMITTED_DIAGNOSTIC_PLANS)}")
    segments, shape, sparsity = ADMITTED_DIAGNOSTIC_PLANS[plan_id]
    return _build_plan(segments, shape, sparsity, admission_id=plan_id)


def require_admitted_plan(plan: object) -> VsaCandidatePlan:
    """Accept only a plan that came out of :func:`build_admitted_plan`."""
    if not isinstance(plan, VsaCandidatePlan):
        raise VsaAdmissionError(f"plan must be a VsaCandidatePlan, got {type(plan).__name__}")
    if plan.admission_id not in ADMITTED_DIAGNOSTIC_PLANS:
        raise VsaAdmissionError(
            "plan was not built through build_admitted_plan(); unadmitted "
            "plans cannot be executed (diagnostic-only operator)")
    return plan


# ---------------------------------------------------------------------------
# Block selection: stdlib reference (used for audits and torch parity tests)
# ---------------------------------------------------------------------------


def python_block_map(
    scores: Sequence[Sequence[Sequence[float]]],
    plan: VsaCandidatePlan,
) -> tuple[tuple[tuple[bool, ...], ...], ...]:
    """Exact ``_build_h3_region_block_map`` on nested ``[heads][qb][kb]`` scores.

    Deterministic tie-break: score descending, then lower block index, which is
    what a stable descending sort gives.  Upstream ``torch.topk`` leaves tie
    order undefined.
    """
    blocks = plan.logical_blocks
    heads = len(scores)
    if heads < 1:
        raise VsaCandidateError("scores must carry at least one head")
    for head_scores in scores:
        if len(head_scores) != blocks or any(len(row) != blocks for row in head_scores):
            raise VsaCandidateError(f"scores must be [heads, {blocks}, {blocks}]")
    start, end = plan.span
    count = max(1, min(math.ceil(plan.rate * (end - start)), end - start))
    mask: list[list[list[bool]]] = [
        [[False] * blocks for _ in range(blocks)] for _ in range(heads)]
    for head in range(heads):
        for query_block in range(blocks):
            order = sorted(range(start, end),
                           key=lambda kb: (-scores[head][query_block][kb], kb))
            for kb in order[:count]:
                mask[head][query_block][kb] = True
        for query_block in range(blocks):
            for kb in range(plan.prefix_blocks):
                mask[head][query_block][kb] = True
        for query_block in range(plan.prefix_blocks):
            for kb in range(blocks):
                mask[head][query_block][kb] = True
    return tuple(tuple(tuple(row) for row in head) for head in mask)


def python_selected_row_counts(
    block_map: Sequence[Sequence[Sequence[bool]]],
    plan: VsaCandidatePlan,
) -> tuple[tuple[int, ...], ...]:
    """Valid key rows implied by a block map, per ``[head][query_block]``."""
    counts: list[tuple[int, ...]] = []
    for head_mask in block_map:
        if len(head_mask) != plan.logical_blocks:
            raise VsaCandidateError("block map does not cover every query block")
        head_counts: list[int] = []
        for row in head_mask:
            if len(row) != plan.logical_blocks:
                raise VsaCandidateError("block map does not cover every key block")
            head_counts.append(sum(plan.sizes[kb] for kb, keep in enumerate(row) if keep))
        counts.append(tuple(head_counts))
    return tuple(counts)


def query_groups(plan: VsaCandidatePlan) -> tuple[tuple[str, int, int], ...]:
    """Query-block groups for bucketed block-sparse attention.

    Prefix query blocks attend every key block by the pinned rule, so their K
    width is the full packed row count; video query blocks attend only their
    selected blocks (prefix blocks plus at most ``topk`` video blocks).  Running
    them as separate GEMMs stops the video group from inheriting the prefix
    group's width.  Grouping changes only how the attention is batched, never the
    selected key rows or the softmax each query row sees.
    """
    require_admitted_plan(plan)
    return (
        ("prefix_queries", 0, plan.prefix_blocks),
        ("video_queries", plan.prefix_blocks, plan.logical_blocks),
    )


# ---------------------------------------------------------------------------
# Torch tensor helpers
# ---------------------------------------------------------------------------


def _static_tensor_shape(tensor, name: str) -> tuple[int, ...]:
    torch = _require_torch()
    if tensor.layout != torch.strided:
        raise VsaUnsupportedError(
            f"{name} must use the strided layout, got {tensor.layout}")
    if tensor.device.type == "meta":
        raise VsaUnsupportedError(f"{name} is on the meta device; no data to run on")
    try:
        shape = tuple(tensor.shape)
    except Exception as exc:  # noqa: BLE001 - symbolic shape environment
        raise VsaSymbolicInputError(f"{name} has no readable static shape: {exc}") from exc
    return tuple(_static_int(dim, f"{name}.shape[{i}]") for i, dim in enumerate(shape))


def _check_device_type(device_type: str) -> None:
    if device_type not in ADMITTED_DEVICE_TYPES:
        raise VsaUnsupportedError(
            f"device type {device_type!r} is not admitted; this candidate runs "
            f"on {list(ADMITTED_DEVICE_TYPES)}")


def _require_compute_dtype_allowed(compute_dtype, device_type: str):
    """fp32 everywhere; fp64 only on CPU (no fp64 matmul on Ascend)."""
    torch = _require_torch()
    _check_device_type(device_type)
    if compute_dtype not in (torch.float32, torch.float64):
        raise VsaUnsupportedError(
            f"compute dtype must be torch.float32 or torch.float64, got {compute_dtype}")
    if compute_dtype is torch.float64 and device_type != "cpu":
        raise VsaUnsupportedError(
            "fp64 accumulation is admitted only on CPU (the oracle device); "
            "Ascend has no fp64 matmul")
    return compute_dtype


def _validate_operand(tensor, name: str, plan: VsaCandidatePlan) -> tuple[int, int, int]:
    torch = _require_torch()
    shape = _static_tensor_shape(tensor, name)
    if len(shape) != 4:
        raise VsaUnsupportedError(f"{name} must be [B, rows, H, D], got {shape}")
    if shape[0] != 1:
        raise VsaUnsupportedError(
            f"this candidate runs a single packed document; {name} batch is {shape[0]}")
    if shape[1] != plan.rows:
        raise VsaAdmissionError(
            f"{name} has {shape[1]} rows but plan admits {plan.rows}")
    heads, head_dim = shape[2], shape[3]
    if not 1 <= heads <= MAX_DIAGNOSTIC_HEADS:
        raise VsaAdmissionError(
            f"{name} has {heads} heads; diagnostic bound is {MAX_DIAGNOSTIC_HEADS}")
    if not 1 <= head_dim <= MAX_DIAGNOSTIC_HEAD_DIM:
        raise VsaAdmissionError(
            f"{name} head dim {head_dim}; diagnostic bound is "
            f"{MAX_DIAGNOSTIC_HEAD_DIM}")
    if tensor.dtype not in (torch.float16, torch.bfloat16):
        raise VsaUnsupportedError(
            f"{name} dtype must be one of {list(ADMITTED_INPUT_DTYPES)} "
            f"(fp16 candidate / bf16 upstream reference), got {tensor.dtype}")
    if tensor.device.type not in ADMITTED_DEVICE_TYPES:
        raise VsaUnsupportedError(
            f"{name} is on {tensor.device.type!r}; admitted: "
            f"{list(ADMITTED_DEVICE_TYPES)}")
    return heads, head_dim, shape[1]


def _check_finite(tensors: Mapping[str, object]) -> None:
    torch = _require_torch()
    for name, tensor in tensors.items():
        if not bool(torch.isfinite(tensor).all().item()):
            raise VsaNonFiniteError(
                f"{name} contains NaN/Inf; the candidate fails closed instead of "
                "propagating a non-finite VSA result")


def _plan_index_tensors(plan: VsaCandidatePlan, device):
    torch = _require_torch()
    return {
        "partition": torch.tensor(plan.partition, dtype=torch.long, device=device),
        "non_pad": torch.tensor(plan.non_pad, dtype=torch.long, device=device),
        "untile": torch.tensor(plan.untile, dtype=torch.long, device=device),
        "sizes": torch.tensor(plan.sizes, dtype=torch.long, device=device),
        "sizes_f32": torch.tensor(plan.sizes, dtype=torch.float32, device=device),
    }


def _scatter_padded(tensor, plan: VsaCandidatePlan, index):
    """``zeros[padded]; padded[non_pad] = tensor[partition]`` (BSHD)."""
    torch = _require_torch()
    _, _, heads, head_dim = tensor.shape
    padded = torch.zeros((1, plan.padded_rows, heads, head_dim),
                         dtype=tensor.dtype, device=tensor.device)
    padded[0, index["non_pad"]] = tensor[0, index["partition"]]
    return padded


def _mean_pool_tiles(padded, plan: VsaCandidatePlan, index):
    """``mean_pool_tiles``: valid-row mean per block, FP32 accumulation."""
    torch = _require_torch()
    _, padded_rows, heads, head_dim = padded.shape
    blocks = plan.logical_blocks
    if padded_rows != blocks * plan.tile_size:
        raise VsaCandidateError("padded rows do not match the block layout")
    summed = padded.view(1, blocks, plan.tile_size, heads, head_dim).sum(
        dim=2, dtype=torch.float32)
    pooled = summed / index["sizes_f32"].view(1, blocks, 1, 1).clamp_min(1)
    return pooled.permute(0, 2, 1, 3)  # [1, H, blocks, D]


def torch_tile_scores(query, key, plan: VsaCandidatePlan):
    """Pinned tile scores: pool, ``q_pool @ k_pool^T``, ``* head_dim**-0.5``."""
    torch = _require_torch()
    plan = require_admitted_plan(plan)
    heads, head_dim, _ = _validate_operand(query, "query", plan)
    _validate_operand(key, "key", plan)
    if key.shape != query.shape:
        raise VsaAdmissionError("query/key shapes must match")
    if key.device != query.device or key.dtype != query.dtype:
        raise VsaAdmissionError("query/key device and dtype must match")
    index = _plan_index_tensors(plan, query.device)
    q_pool = _mean_pool_tiles(_scatter_padded(query, plan, index), plan, index)
    k_pool = _mean_pool_tiles(_scatter_padded(key, plan, index), plan, index)
    scale = float(head_dim) ** -0.5
    return torch.matmul(q_pool, k_pool.transpose(-2, -1)) * scale


def torch_block_map(scores, plan: VsaCandidatePlan):
    """Deterministic ``_build_h3_region_block_map`` on ``[1, H, blocks, blocks]``."""
    torch = _require_torch()
    plan = require_admitted_plan(plan)
    if scores.ndim != 4 or scores.shape[0] != 1:
        raise VsaCandidateError(f"scores must be [1, H, blocks, blocks], got {tuple(scores.shape)}")
    if scores.shape[2] != plan.logical_blocks or scores.shape[3] != plan.logical_blocks:
        raise VsaCandidateError(
            f"scores must be [1, H, {plan.logical_blocks}, {plan.logical_blocks}]")
    if not scores.is_floating_point():
        raise VsaUnsupportedError("scores must be a floating-point tensor")
    heads = scores.shape[1]
    blocks = plan.logical_blocks
    start, end = plan.span
    count = max(1, min(math.ceil(plan.rate * (end - start)), end - start))
    mask = torch.zeros((heads, blocks, blocks), dtype=torch.bool, device=scores.device)
    window = scores[0, :, :, start:end]
    # Stable descending sort -> exact ties keep the lower block index, which is
    # the deterministic choice this candidate documents (upstream topk is
    # unspecified on ties).
    order = torch.argsort(window, dim=-1, descending=True, stable=True)[..., :count]
    head_ids = torch.arange(heads, device=scores.device).view(heads, 1, 1).expand_as(order)
    query_ids = (torch.arange(blocks, device=scores.device).view(1, blocks, 1)
                 .expand_as(order))
    mask[head_ids, query_ids, order + start] = True
    mask[..., : plan.prefix_blocks] = True
    mask[:, : plan.prefix_blocks, :] = True
    return mask


# ---------------------------------------------------------------------------
# Forward
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VsaForwardResult:
    """Torch output plus the receipt of what actually ran."""

    output: object
    receipt: dict[str, object]


def _forward_impl(
    query,
    key,
    value,
    gate_compress,
    plan: VsaCandidatePlan,
    *,
    compute_dtype=None,
    round_probabilities_to_dtype: bool = False,
    require_finite: bool = True,
    apply_gate: bool,
):
    torch = _require_torch()
    plan = require_admitted_plan(plan)
    if not isinstance(round_probabilities_to_dtype, bool):
        raise VsaUnsupportedError("round_probabilities_to_dtype must be a bool")
    heads, head_dim, rows = _validate_operand(query, "query", plan)
    _validate_operand(key, "key", plan)
    _validate_operand(value, "value", plan)
    for name, tensor in (("key", key), ("value", value)):
        if tensor.shape != query.shape:
            raise VsaAdmissionError(f"query/{name} shapes must match")
        if tensor.device != query.device or tensor.dtype != query.dtype:
            raise VsaAdmissionError(f"query/{name} device and dtype must match")
    if apply_gate:
        if gate_compress is None:
            raise VsaUnsupportedError(
                "V2 requires the trained gate_compress payload; use "
                "vsa_h3_sparse_only_forward() for the explicitly diagnostic "
                "no-gate variant")
        _validate_operand(gate_compress, "gate_compress", plan)
        if gate_compress.shape != query.shape:
            raise VsaAdmissionError(
                "gate_compress must be supplied at the valid packed-row order with "
                f"shape {tuple(query.shape)}, got {tuple(gate_compress.shape)}")
        if gate_compress.device != query.device or gate_compress.dtype != query.dtype:
            raise VsaAdmissionError("gate_compress device and dtype must match query")
    else:
        if gate_compress is not None:
            raise VsaUnsupportedError(
                "the sparse-only diagnostic entry does not accept a gate payload")
        gate_compress = None

    device = query.device
    _check_device_type(device.type)
    if compute_dtype is None:
        compute_dtype = torch.float32
    compute_dtype = _require_compute_dtype_allowed(compute_dtype, device.type)

    inputs = {"query": query, "key": key, "value": value}
    if gate_compress is not None:
        inputs["gate_compress"] = gate_compress
    if require_finite:
        _check_finite(inputs)

    dtype = query.dtype
    index = _plan_index_tensors(plan, device)
    padded = plan.padded_rows
    blocks = plan.logical_blocks
    tile = plan.tile_size

    q_pad = _scatter_padded(query, plan, index)
    k_pad = _scatter_padded(key, plan, index)
    v_pad = _scatter_padded(value, plan, index)
    scores = torch_tile_scores(query, key, plan)
    block_mask = torch_block_map(scores, plan)  # [H, blocks, blocks]

    # Row-level selection: only the valid rows of selected key blocks.
    row_ids = torch.arange(padded, dtype=torch.long, device=device)
    row_block = torch.div(row_ids, tile, rounding_mode="floor")
    row_valid = (row_ids % tile) < index["sizes"][row_block]
    selected_rows = block_mask[:, :, row_block] & row_valid.view(1, 1, padded)
    rows_per_query = selected_rows.sum(-1)  # [H, blocks]
    if int(rows_per_query.min().item()) < 1:
        raise VsaCandidateError(
            "every query block must select at least one valid key row")
    # ---- block-sparse attention, bucketed by query-block group -------------
    # Prefix query blocks attend every key row (dense by construction) and video
    # query blocks attend only their selected blocks.  Separate GEMMs keep the
    # video group's K width at ``prefix_rows + topk * tile`` instead of the full
    # packed row count; this changes batching only, not the selected key rows or
    # the softmax each row sees.  The receipt reports materialised padded cells
    # separately from semantic selected pairs so neither is mistaken for the
    # other in a sparsity or throughput claim.
    q_h = q_pad[0].permute(1, 0, 2)  # [H, padded, D]
    k_h = k_pad[0].permute(1, 0, 2)
    v_h = v_pad[0].permute(1, 0, 2)
    head_index = torch.arange(heads, dtype=torch.long, device=device)[:, None, None]
    scale = float(head_dim) ** -0.5
    core_padded = torch.zeros((heads, padded, head_dim), dtype=dtype, device=device)
    padded_work: dict[str, dict[str, object]] = {}
    total_logit_cells = 0

    for group_name, first_block, last_block in query_groups(plan):
        group_blocks = last_block - first_block
        group_counts = rows_per_query[:, first_block:last_block]  # [H, n_g]
        group_max_rows = int(group_counts.max().item())
        group_sizes = index["sizes"][first_block:last_block]
        group_max_query_rows = int(group_sizes.max().item())

        # Only the valid rows of the selected blocks, compacted per query block.
        group_rows = selected_rows[:, first_block:last_block, :]  # [H, n_g, padded]
        group_position = group_rows.to(torch.int64).cumsum(-1) - 1
        group_gather = torch.zeros((heads, group_blocks, group_max_rows),
                                    dtype=torch.long, device=device)
        gathered_head, gathered_query, gathered_row = group_rows.nonzero(as_tuple=True)
        group_gather[gathered_head, gathered_query,
                     group_position[gathered_head, gathered_query, gathered_row]] = gathered_row
        group_key_valid = (
            torch.arange(group_max_rows, dtype=torch.long, device=device).view(
                1, 1, group_max_rows) < group_counts.unsqueeze(-1))

        # Query rows of this group (partial edge blocks masked out).
        group_query_grid = (
            torch.arange(first_block, last_block, dtype=torch.long,
                         device=device).view(group_blocks, 1) * tile
            + torch.arange(group_max_query_rows, dtype=torch.long,
                           device=device).view(1, -1))
        group_query_valid = (
            torch.arange(group_max_query_rows, dtype=torch.long, device=device).view(1, -1)
            < group_sizes.view(group_blocks, 1))
        group_query_grid_safe = torch.where(group_query_valid, group_query_grid,
                                            torch.zeros_like(group_query_grid))

        logits = torch.einsum(
            "hbqd,hbrd->hbqr",
            q_h[:, group_query_grid_safe].to(compute_dtype),
            k_h[head_index, group_gather].to(compute_dtype)) * scale
        # group_key_valid is [H, n_g, pad]; broadcast it over the query-row axis.
        logits = logits.masked_fill(~group_key_valid.unsqueeze(2), float("-inf"))
        probabilities = torch.softmax(logits, dim=-1)
        if round_probabilities_to_dtype:
            probabilities = probabilities.to(dtype).to(compute_dtype)
        core = torch.einsum("hbqr,hbrd->hbqd", probabilities,
                            v_h[head_index, group_gather].to(compute_dtype)).to(dtype)

        # 2-D query validity -> (query_block, row_offset); the head axis stays a
        # broadcast dimension instead of being collapsed into the index tuple.
        scatter_query, scatter_position = group_query_valid.nonzero(as_tuple=True)
        core_padded[:, group_query_grid[scatter_query, scatter_position]] = core[
            :, scatter_query, scatter_position]

        logit_cells = heads * group_blocks * group_max_query_rows * group_max_rows
        total_logit_cells += logit_cells
        padded_work[group_name] = {
            "query_blocks": int(group_blocks),
            "key_rows_padded_width": int(group_max_rows),
            "query_rows_padded_width": int(group_max_query_rows),
            "logits_shape": [heads, group_blocks, group_max_query_rows, group_max_rows],
            "padded_logit_cells": int(logit_cells),
            "semantic_selected_pairs": int(
                (group_counts * group_sizes.view(1, group_blocks)).sum().item()),
        }

    if apply_gate:
        v_pool = _mean_pool_tiles(v_pad, plan, index)
        compressed = torch.matmul(torch.softmax(scores, dim=-1), v_pool)
        # pinned: permute to [B, blocks, H, D], cast to the output dtype, then
        # multiply by the per-row gate and add -- all in the output dtype.
        compressed_blocks = compressed[0].permute(1, 0, 2).to(dtype)  # [blocks, H, D]
        gate_h = _scatter_padded(gate_compress, plan, index)[0].permute(1, 0, 2)
        residual = compressed_blocks[row_block].permute(1, 0, 2) * gate_h
        core_padded = core_padded + residual

    output = core_padded.permute(1, 0, 2).unsqueeze(0)[:, index["untile"]].contiguous()

    query_rows_used = rows_per_query[:, plan.prefix_blocks:]
    video_max_used = int(query_rows_used.max().item())
    bound = plan.video_query_max_rows
    if video_max_used > bound:
        raise VsaCandidateError(
            f"selected {video_max_used} key rows for a video query block, above "
            f"the structural bound {bound}; block map and sizes disagree")
    selected_blocks = block_mask.sum(-1)
    total_rows = plan.rows
    sparse_fraction = 1.0 - (video_max_used / total_rows)
    sizes_t = torch.tensor(plan.sizes, dtype=torch.long, device=device)
    selected_pairs = int((rows_per_query * sizes_t.view(1, blocks)).sum().item())
    dense_pairs = heads * total_rows * total_rows
    padded_pair_fraction = (total_logit_cells / dense_pairs) if dense_pairs else 0.0
    padded_key_width_max = max(
        int(group["key_rows_padded_width"]) for group in padded_work.values())

    receipt: dict[str, object] = {
        "operator": "MiniMaxH3VSAImpl tile64 (torch/npu candidate)",
        "is_pinned_v2_operator": bool(apply_gate),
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
            "compute_dtype": str(compute_dtype),
            "round_probabilities_to_dtype": bool(round_probabilities_to_dtype),
            "require_finite": bool(require_finite),
            "batch": 1,
            "rows": rows,
            "heads": heads,
            "head_dim": head_dim,
            "padded_rows": padded,
            "output_shape": [1, rows, heads, head_dim],
        },
        "plan": plan.receipt(),
        "selection": {
            "tie_break": "score descending, then lower block index (stable sort)",
            "upstream_tie_break": "torch.topk, undefined on exact ties",
            "selected_block_count_min": int(selected_blocks.min().item()),
            "selected_block_count_max": int(selected_blocks.max().item()),
            "selected_key_rows_min": int(rows_per_query.min().item()),
            "selected_key_rows_max": int(rows_per_query.max().item()),
            "video_query_selected_rows_max": video_max_used,
            "video_query_selected_rows_bound": bound,
            "total_rows": total_rows,
            "video_query_sparse_row_fraction": sparse_fraction,
            "all_blocks_selected_for_every_query": bool((selected_blocks == blocks).all().item()),
            "key_rows_padded_width_max": padded_key_width_max,
            "selected_qk_pairs": selected_pairs,
            "semantic_selected_pairs": selected_pairs,
            "dense_qk_pairs": dense_pairs,
            "selected_pair_fraction": (selected_pairs / dense_pairs) if dense_pairs else 0.0,
            "padded_logit_cells": total_logit_cells,
            "padded_pair_fraction": padded_pair_fraction,
        },
        "padded_work": {
            "note": (
                "padded_logit_cells counts every computed score cell including "
                "masked-out padding; semantic_selected_pairs counts only the "
                "selected valid q-k row pairs. The two are reported separately "
                "so a padded-cell count is never presented as sparse work."),
            "groups": padded_work,
            "total_padded_logit_cells": total_logit_cells,
            "dense_logit_cells_if_materialised": dense_pairs,
            "padded_pair_fraction": padded_pair_fraction,
            "bucketing": "dense prefix query blocks and sparse video query blocks "
                         "run as separate GEMMs; within a group each query block's "
                         "K width is that group's maximum, not the global maximum",
        },
        "structure": {
            "dense_attention_materialised": False,
            "dense_provider_used": False,
            "gate_applied": bool(apply_gate),
            "gate_compression_over_all_blocks": bool(apply_gate),
            "prefix_dense_queries_and_keys": True,
            "partial_tile_rows_pooled_by_valid_size": True,
        },
        "numeric_boundary": list(NUMERIC_BOUNDARY),
        "claims": {
            "torch_execution_performed": True,
            "npu_execution_performed": device.type != "cpu",
            "kernel_elementwise_parity_claimed": False,
            "latency_or_memory_claimed": False,
            "production_integration_claimed": False,
        },
    }
    return VsaForwardResult(output=output, receipt=receipt)


def vsa_h3_forward(
    query,
    key,
    value,
    gate_compress,
    plan: VsaCandidatePlan,
    *,
    compute_dtype=None,
    round_probabilities_to_dtype: bool = False,
    require_finite: bool = True,
) -> VsaForwardResult:
    """Pinned V2 operator: sparse block attention + all-block gate residual.

    ``query``/``key``/``value``/``gate_compress`` are ``[1, rows, H, D]`` in the
    original packed-row order (``prefix ++ video``) with dtype ``float16`` (the
    910A candidate dtype) or ``bfloat16`` (the upstream reference dtype).
    ``gate_compress`` is the valid-prefix slice of the upstream V2
    ``to_gate_compress`` payload.
    """
    return _forward_impl(
        query, key, value, gate_compress, plan,
        compute_dtype=compute_dtype,
        round_probabilities_to_dtype=round_probabilities_to_dtype,
        require_finite=require_finite,
        apply_gate=True,
    )


def vsa_h3_sparse_only_forward(
    query,
    key,
    value,
    plan: VsaCandidatePlan,
    *,
    compute_dtype=None,
    round_probabilities_to_dtype: bool = False,
    require_finite: bool = True,
) -> VsaForwardResult:
    """Explicitly diagnostic no-gate variant: this is **not** the V2 operator.

    V2 requires ``to_gate_compress``; the no-gate path exists only so the
    dropped-block V invariant (sparse term ignores non-selected blocks) can be
    tested against the gate residue that V2 adds.
    """
    return _forward_impl(
        query, key, value, None, plan,
        compute_dtype=compute_dtype,
        round_probabilities_to_dtype=round_probabilities_to_dtype,
        require_finite=require_finite,
        apply_gate=False,
    )


# ---------------------------------------------------------------------------
# Handoff (in-module, because this round's write scope is these two files)
# ---------------------------------------------------------------------------

HANDOFF: Final[dict[str, object]] = {
    "scope": "FastH3 V2 pinned tile64 VSA operator, stand-alone torch candidate",
    "implemented": [
        "tile64 geometry (prefix 64-chunks + 3-D (4,4,4) video cubes, pack/unpack)",
        "FP32 tile scores from valid-row mean pooling",
        "deterministic per-query-block top-k selection with dense prefix rules",
        "sparse attention over selected blocks' valid rows only (no dense matrix)",
        "prefix/video query-block bucketing so the sparse video GEMM does not "
        "inherit the dense prefix group's K width, with padded-cell vs semantic "
        "selected-pair accounting in the receipt",
        "all-block softmax compression x trained per-row gate residual",
        "FP16 candidate and BF16 reference dtype execution paths",
        "fail-closed admission: whitelisted diagnostic plans only, B==1, "
        "fp16/bf16 only, cpu/npu/privateuseone only, finite inputs required",
        "JSON receipt of the executed run (selection counts, bounds, flags)",
    ],
    "not_implemented": [
        "AscendC/TBE kernel and torch_npu-specific ops (this is the torch-level "
        "candidate the kernel must match)",
        "tile128 Omni P2 multi-region layout, multi-span reference rates, "
        "batched documents, packed-padding restore",
        "Triton-kernel element-wise numeric equivalence",
    ],
    "executed_here": {
        "stdlib_geometry_and_admission": "executed (no torch needed)",
        "numpy_float64_dense_oracle_vs_lane_replay": "executed with numpy 2.3.5 "
            "(single-head and multi-head cross-check vs replay_attention and "
            "dense_masked_reference; the lane replays were corrected to per-head "
            "selection in the same round and are now required to match)",
        "numpy_mirror_of_this_bookkeeping_vs_float64_oracle": "executed: "
            "<=5.6e-16 max abs for all four admitted plans (padded scatter, "
            "valid-row gather, masked softmax, all-block gate, untile)",
        "torch_candidate_parity": "NOT executed: no torch in this workspace; the "
                                  "torch tests are authored and skipped",
    },
    "findings": [
        "the pinned kernel routes block selection per (batch, head, query block): "
        "block_sparse_attn_triton.py meta_base = ((b*H + h)*q_tiles + q_blk), "
        "index.py map_to_index stores per (b,h,q), block_map is [B,H,Q,KV]",
        "the pinned kernel contract was not matched by the lane replay: until "
        "this round vsa_h3_replay.replay_attention / dense_masked_reference took "
        "key rows from mask[0] for every head (the gate compression was already "
        "per head), so they were only correct for one head or identical per-head "
        "selections. both replays now index mask[head]; "
        "tests/test_vsa_h3_replay.py::PerHeadRoutingTests and this file's "
        "HeadRoutingTests require multi-head parity with the per-head float64 "
        "oracle and fail on a head-0 regression",
        "the V2 learned gate keeps dropped blocks reachable: perturbing V of a "
        "non-selected block leaves the sparse core bit-identical but still moves "
        "the output through the all-block compression residual",
    ],
    "host_commands": [
        "python3 -B -m unittest discover -s artifacts/deploy/variants/fastvideo/tests",
        "python3 -B -m unittest artifacts/deploy/variants/fastvideo/tests/"
        "test_vsa_910a_torch_candidate.py -v",
    ],
    "lead_followups": [
        "add vsa_910a_torch_candidate.py and tests/test_vsa_910a_torch_candidate.py "
        "to make_manifest.py::FILES and regenerate manifest.json (outside this "
        "round's write scope)",
        "run the torch parity tests where torch exists (CPU torch is enough)",
        "only after host parity passes: consider a torch_npu run and an "
        "AscendC/TBE kernel, then compare against this receipt",
    ],
    "non_claims": [
        "no NPU/CANN execution, no timing, no memory number, no quality result",
        "no production or service change; nothing wired into vLLM-Omni",
        "no claim that this equals the Triton kernel element-wise",
        "no claim about the lane replay beyond its now per-head selection and "
        "the multi-head parity tests",
        "no weight tensor was read, downloaded or converted",
    ],
}


def handoff_note() -> dict[str, object]:
    """Return the handoff mapping (deep-ish copy for callers to annotate)."""
    return {
        "scope": HANDOFF["scope"],
        "implemented": list(HANDOFF["implemented"]),
        "not_implemented": list(HANDOFF["not_implemented"]),
        "findings": list(HANDOFF["findings"]),
        "executed_here": dict(HANDOFF["executed_here"]),
        "host_commands": list(HANDOFF["host_commands"]),
        "lead_followups": list(HANDOFF["lead_followups"]),
        "non_claims": list(HANDOFF["non_claims"]),
        "torch_available": TORCH_AVAILABLE,
        "torch_import_error": TORCH_IMPORT_ERROR,
    }


__all__ = [
    "ADMITTED_DIAGNOSTIC_PLANS",
    "ADMITTED_DEVICE_TYPES",
    "ADMITTED_INPUT_DTYPES",
    "H3_BLOCK_ELEMENTS",
    "H3_TILE_SIZE",
    "H3_VIDEO_TILE",
    "HANDOFF",
    "MAX_DIAGNOSTIC_BLOCKS",
    "MAX_DIAGNOSTIC_HEAD_DIM",
    "MAX_DIAGNOSTIC_HEADS",
    "MAX_DIAGNOSTIC_ROWS",
    "NUMERIC_BOUNDARY",
    "PINNED_FASTVIDEO_KERNEL_SDIST_SHA256",
    "PINNED_FASTVIDEO_KERNEL_VERSION",
    "PINNED_OPERATOR_GIT_BLOB",
    "PINNED_V2_MODEL_ID",
    "PINNED_V2_REVISION",
    "PINNED_VLLM_OMNI_COMMIT",
    "PINNED_VLLM_OMNI_REPO",
    "TORCH_AVAILABLE",
    "TORCH_IMPORT_ERROR",
    "VsaAdmissionError",
    "VsaCandidateError",
    "VsaCandidatePlan",
    "VsaCandidateUnavailable",
    "VsaForwardResult",
    "VsaNonFiniteError",
    "VsaSymbolicInputError",
    "VsaUnsupportedError",
    "admitted_plan_ids",
    "build_admitted_plan",
    "handoff_note",
    "non_pad_index",
    "prefix_block_sizes",
    "python_block_map",
    "python_selected_row_counts",
    "query_groups",
    "require_admitted_plan",
    "torch_block_map",
    "torch_tile_scores",
    "untile_index",
    "video_block_sizes",
    "video_tile_partition",
    "vsa_h3_forward",
    "vsa_h3_sparse_only_forward",
]