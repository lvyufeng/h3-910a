#!/usr/bin/env python3
"""Tests for the stand-alone torch/NPU VSA candidate (pinned FastH3 V2 operator).

What actually executes here
--------------------------
This workspace has **no torch** and its system interpreter has no numpy, so the
suite is layered:

* stdlib tests (geometry, admission, fail-closed rules, the stdlib selection
  reference, pinned-kernel source contracts) always run;
* numpy float64 oracle tests run wherever numpy is importable (they also
  cross-check the oracle against the lane's two independent stdlib
  implementations, ``vsa_h3_replay.replay_attention`` and
  ``.dense_masked_reference``; that cross-check is single-head *and* multi-head
  now that both replays route selection per head);
* torch tests are authored and skipped when torch is missing.  They are the
  CPU parity gate for the FP16 candidate versus the BF16 reference and the
  float64 oracle.

Head routing: kernel contract, prior defect, and what these tests now require
---------------------------------------------------------------------------
The pinned kernel routes **per (batch, head, query block)**:
``fastvideo_kernel/triton_kernels/block_sparse_attn_triton.py`` builds
``meta_base = ((b * H + h) * q_tiles + q_blk)`` and
``triton_kernels/index.py::map_to_index`` stores indices per ``(b, h, q)``,
while ``block_sparse_attn.py`` documents ``block_map`` as ``[B,H,Q,KV]`` and the
pinned ``_build_h3_region_block_map`` top-k's along the last dim of
``scores[B,H,Q,KV]``.  A previous revision of ``vsa_h3_replay.py`` took key rows
from ``mask[0]`` for every head (its compression gate was already per head), so
it agreed with the kernel only with one head or when all heads selected the
same blocks.  That is fixed: both ``replay_attention`` and
``dense_masked_reference`` index ``mask[head]``, and the tests below now
*require* the lane replay to match the per-head float64 oracle on inputs whose
heads select different blocks (a head-0 regression fails them), while
``tests/test_vsa_h3_replay.py::PerHeadRoutingTests`` pins the same invariant
inside the lane.
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
LANE = HERE.parent.parent
sys.path.insert(0, str(LANE))

import vsa_910a_torch_candidate as cand  # noqa: E402
import vsa_h3_replay as replay  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised by the system interpreter
    np = None
    NUMPY_IMPORT_ERROR = "numpy is not importable"
else:
    NUMPY_IMPORT_ERROR = None

NUMPY_AVAILABLE = np is not None
TORCH_AVAILABLE = cand.TORCH_AVAILABLE
TORCH_SKIP_REASON = (
    f"torch is not importable here ({cand.TORCH_IMPORT_ERROR}); the FP16/BF16 "
    "parity gate runs on a host that has torch")
NUMPY_SKIP_REASON = f"numpy is not importable here ({NUMPY_IMPORT_ERROR})"
TORCH_ORACLE_SKIP_REASON = (
    "this torch test needs the numpy float64 oracle; "
    f"numpy is not importable here ({NUMPY_IMPORT_ERROR})")
requires_torch_oracle = unittest.skipUnless(
    TORCH_AVAILABLE and NUMPY_AVAILABLE, TORCH_ORACLE_SKIP_REASON)

PLAN_IDS = cand.admitted_plan_ids()

#: Numeric tolerances.  ``ORACLE_TOL`` applies between float64 implementations;
#: the FP16/BF16 output bounds are *guards against structural errors*, with the
#: measured value reported in every receipt -- they are not calibration.
ORACLE_TOL = 1e-10
FP16_OUTPUT_GUARD = 2e-2
BF16_OUTPUT_GUARD = 2e-1


# ---------------------------------------------------------------------------
# Independent geometry + float64 dense-row-mask oracle (numpy)
# ---------------------------------------------------------------------------


def independent_geometry(prefix_segments, video_shape, cube=4, block=64):
    """Re-derive the pinned tile64 geometry without importing the candidate.

    Returns ``(sizes, partition, ordinal_starts)`` where ``partition`` is the
    original latent row for each *valid row ordinal* (the order
    ``non_pad[idx] = partition[idx]`` the upstream scatter uses).
    """
    sizes = []
    for segment in prefix_segments:
        full, remainder = divmod(segment, block)
        sizes.extend([block] * full)
        if remainder:
            sizes.append(remainder)
    prefix_len = sum(prefix_segments)
    partition = list(range(prefix_len))

    per_axis = []
    for dim in video_shape:
        count = (dim + cube - 1) // cube
        values = [cube] * count
        remainder = dim - (count - 1) * cube
        values[-1] = remainder if remainder > 0 else cube
        per_axis.append(values)
    for t_val in per_axis[0]:
        for h_val in per_axis[1]:
            for w_val in per_axis[2]:
                sizes.append(t_val * h_val * w_val)
    for t0 in range(0, video_shape[0], cube):
        for h0 in range(0, video_shape[1], cube):
            for w0 in range(0, video_shape[2], cube):
                for t in range(t0, min(t0 + cube, video_shape[0])):
                    for h in range(h0, min(h0 + cube, video_shape[1])):
                        for w in range(w0, min(w0 + cube, video_shape[2])):
                            partition.append(
                                prefix_len + (t * video_shape[1] + h) * video_shape[2] + w)
    starts = [0]
    for size in sizes:
        starts.append(starts[-1] + size)
    return tuple(sizes), tuple(partition), tuple(starts)


def block_rows(sizes, partition, starts):
    """Original rows of every logical block, in the pinned packed order."""
    return [list(partition[starts[b]:starts[b + 1]]) for b in range(len(sizes))]


def select_blocks(scores, prefix_blocks, rate):
    """Per-head deterministic block map from ``[H, B, B]`` float64 scores."""
    heads, blocks, _ = scores.shape
    start, end = prefix_blocks, blocks
    count = max(1, min(math.ceil(rate * (end - start)), end - start))
    selection = np.zeros((heads, blocks, blocks), dtype=bool)
    for head in range(heads):
        for qb in range(blocks):
            order = np.argsort(-scores[head, qb, start:end], kind="stable")[:count] + start
            selection[head, qb, order] = True
        selection[head, :, :prefix_blocks] = True
        selection[head, :prefix_blocks, :] = True
    return selection


def oracle_forward(q, k, v, gate, sizes, partition, starts, prefix_blocks, rate,
                   selection=None):
    """Dense-row-mask float64 oracle for the pinned operator.

    Deliberately does not use the candidate's padded scatter/gather: it works
    on original rows, builds each query block's key-row list from the block
    map, and computes a full per-row softmax over exactly those rows.  The gate
    compression term is dense over all blocks.

    Returns ``(output, selection, scores)``.
    """
    rows, heads, dim = q.shape
    blocks = len(sizes)
    rows_of = block_rows(sizes, partition, starts)
    q_pool = np.stack([q[rows_of[b]].mean(axis=0) for b in range(blocks)])
    k_pool = np.stack([k[rows_of[b]].mean(axis=0) for b in range(blocks)])
    v_pool = np.stack([v[rows_of[b]].mean(axis=0) for b in range(blocks)])
    scale = float(dim) ** -0.5
    scores = np.einsum("bhd,ghd->hbg", q_pool, k_pool) * scale
    if selection is None:
        selection = select_blocks(scores, prefix_blocks, rate)
    else:
        selection = np.asarray(selection, dtype=bool)
        if selection.shape != (heads, blocks, blocks):
            raise AssertionError(
                f"forced selection must be {(heads, blocks, blocks)}, got {selection.shape}")

    output = np.zeros((rows, heads, dim), dtype=np.float64)
    for head in range(heads):
        for qb in range(blocks):
            rows_here = np.asarray(rows_of[qb], dtype=np.int64)
            keys = [rows_of[kb] for kb in range(blocks) if selection[head, qb, kb]]
            if not keys:
                raise AssertionError(f"query block {qb} selects no key rows")
            key_rows = np.asarray([row for group in keys for row in group], dtype=np.int64)
            logits = q[rows_here, head, :] @ k[key_rows, head, :].T * scale
            shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
            weights = shifted / shifted.sum(axis=1, keepdims=True)
            core = weights @ v[key_rows, head, :]
            if gate is None:
                output[rows_here, head] = core
                continue
            block_weights = np.exp(scores[head, qb] - scores[head, qb].max())
            block_weights /= block_weights.sum()
            residual = np.einsum("b,bd->d", block_weights, v_pool[:, head, :])
            output[rows_here, head] = core + gate[rows_here, head] * residual
    return output, selection, scores


def max_abs(left, right):
    return float(np.abs(np.asarray(left) - np.asarray(right)).max())


def synth(plan, heads, dim, seed=20261201):
    """Deterministic float64 q/k/v/gate for a plan (numpy default_rng)."""
    rng = np.random.default_rng(seed)
    shape = (plan.rows, heads, dim)
    return tuple(rng.standard_normal(shape) for _ in range(4))


def lane_replay_inputs(plan, arrays):
    """Convert oracle arrays to the nested lists ``vsa_h3_replay`` expects."""
    return [array.tolist() for array in arrays]


def with_plan(plan_id):
    return cand.build_admitted_plan(plan_id)


# ---------------------------------------------------------------------------
# Geometry / admission (stdlib, always runs)
# ---------------------------------------------------------------------------


class AdmissionTests(unittest.TestCase):
    def test_admitted_plan_set_is_explicit_and_ordered(self) -> None:
        self.assertEqual(
            PLAN_IDS,
            ("v2-default-plan", "partial-tiles", "edge-blocks",
             "control-all-blocks-selected"))
        self.assertEqual(cand.ADMITTED_INPUT_DTYPES, ("float16", "bfloat16"))
        self.assertEqual(cand.ADMITTED_DEVICE_TYPES, ("cpu", "npu", "privateuseone"))

    def test_default_plan_matches_pinned_v2_receipt(self) -> None:
        plan = with_plan("v2-default-plan")
        receipt = plan.receipt()
        self.assertEqual(receipt["prefix_blocks"], 2)
        self.assertEqual(receipt["video_blocks"], 8)
        self.assertEqual(receipt["topk"], 2)
        self.assertAlmostEqual(receipt["rate"], 0.2, places=12)
        self.assertEqual(receipt["rows"], 640)
        self.assertEqual(receipt["padded_rows"], 640)
        self.assertEqual(receipt["span"], [2, 10])
        self.assertEqual(receipt["sizes"][:2], [64, 64])
        self.assertEqual(receipt["video_query_max_rows"], 128 + 128)

    def test_partial_tile_plan_has_edge_cubes(self) -> None:
        plan = with_plan("partial-tiles")
        self.assertEqual(plan.prefix_blocks, 3)
        self.assertEqual(plan.video_blocks, 8)
        self.assertEqual(plan.sizes[:3], (10, 64, 6))
        self.assertEqual(plan.sizes[3:], (64, 16, 16, 4, 16, 4, 4, 1))
        self.assertEqual(plan.rows, 80 + 125)
        self.assertEqual(plan.padded_rows, 11 * 64)
        self.assertEqual(plan.topk, 2)

    def test_edge_block_plan_covers_volume_with_partial_tiles(self) -> None:
        plan = with_plan("edge-blocks")
        self.assertEqual(plan.video_block_sizes if hasattr(plan, "video_block_sizes")
                         else plan.sizes[plan.prefix_blocks:], (48, 12, 12, 3))
        self.assertEqual(sum(plan.sizes[plan.prefix_blocks:]), 3 * 5 * 5)
        self.assertEqual(plan.topk, 1)

    def test_control_plan_selects_every_block(self) -> None:
        plan = with_plan("control-all-blocks-selected")
        self.assertEqual(plan.topk, plan.video_blocks)
        scores = [[[0.0] * plan.logical_blocks for _ in range(plan.logical_blocks)]]
        selection = cand.python_block_map(scores, plan)
        self.assertTrue(all(all(row) for row in selection[0]))

    def test_plans_match_source_proven_replay_layout(self) -> None:
        for plan_id in PLAN_IDS:
            plan = with_plan(plan_id)
            layout = replay.build_h3_vsa_layout(
                plan.prefix_segments, plan.video_shape, plan.sparsity,
                tile_size=plan.tile_size, ref_keep_rate=None)
            with self.subTest(plan=plan_id):
                self.assertEqual(tuple(layout.sizes), plan.sizes)
                self.assertEqual(tuple(layout.partition), plan.partition)
                self.assertEqual(tuple(layout.non_pad), plan.non_pad)
                self.assertEqual(tuple(layout.untile), plan.untile)
                self.assertEqual(tuple(layout.span), plan.span)
                self.assertEqual(layout.topk, plan.topk)
                self.assertEqual(layout.rows, plan.rows)
                self.assertEqual(layout.padded_rows, plan.padded_rows)

    def test_plan_geometry_matches_independent_derivation(self) -> None:
        for plan_id in PLAN_IDS:
            plan = with_plan(plan_id)
            sizes, partition, _ = independent_geometry(
                plan.prefix_segments, plan.video_shape)
            with self.subTest(plan=plan_id):
                self.assertEqual(sizes, plan.sizes)
                self.assertEqual(partition, plan.partition)

    def test_unadmitted_plan_id_is_refused(self) -> None:
        for bad in ("nope", "", "V2-default-plan", None, 3):
            with self.assertRaises(cand.VsaAdmissionError):
                cand.build_admitted_plan(bad)

    def test_arbitrary_shape_builds_but_cannot_be_executed(self) -> None:
        # ``_build_plan`` is the internal geometry builder; execution is gated by
        # the whitelist, not by shape plausibility.
        plan = cand._build_plan((64,), (8, 8, 8), 0.8)
        self.assertEqual(plan.rows, 576)
        with self.assertRaises(cand.VsaAdmissionError):
            cand.require_admitted_plan(plan)
        # Structurally invalid geometry is refused at build time.
        with self.assertRaises(cand.VsaAdmissionError):
            cand._build_plan((128,), (4, 4), 0.8)
        with self.assertRaises(cand.VsaAdmissionError):
            cand._build_plan((0,), (8, 8, 8), 0.8)

    def test_tile128_is_refused(self) -> None:
        with self.assertRaises(cand.VsaAdmissionError) as caught:
            cand._build_plan((128,), (8, 8, 8), 0.8, tile_size=128)
        self.assertIn("tile 128", str(caught.exception))

    def test_ref_keep_rate_is_refused(self) -> None:
        with self.assertRaises(cand.VsaUnsupportedError):
            cand._build_plan((128,), (8, 8, 8), 0.8, ref_keep_rate=0.5)

    def test_sparsity_bounds_are_refused(self) -> None:
        for bad in (1.0, 1, -0.1, float("nan"), float("inf"), True, "0.8", None):
            with self.subTest(sparsity=bad):
                with self.assertRaises(cand.VsaAdmissionError):
                    cand._build_plan((128,), (8, 8, 8), bad)

    def test_oversized_plan_hits_diagnostic_bounds(self) -> None:
        with self.assertRaises(cand.VsaAdmissionError):
            cand._build_plan((4096,), (8, 8, 8), 0.8)

    def test_require_admitted_plan_rejects_unadmitted_and_foreign(self) -> None:
        unadmitted = cand._build_plan((128,), (8, 8, 8), 0.8)
        self.assertEqual(unadmitted.admission_id, "")
        with self.assertRaises(cand.VsaAdmissionError):
            cand.require_admitted_plan(unadmitted)
        with self.assertRaises(cand.VsaAdmissionError):
            cand.require_admitted_plan({"prefix_segments": (128,)})

    def test_query_groups_split_dense_prefix_from_sparse_video(self) -> None:
        for plan_id in PLAN_IDS:
            plan = with_plan(plan_id)
            groups = cand.query_groups(plan)
            with self.subTest(plan=plan_id):
                self.assertEqual(groups, (
                    ("prefix_queries", 0, plan.prefix_blocks),
                    ("video_queries", plan.prefix_blocks, plan.logical_blocks)))
                covered = []
                for _name, first, last in groups:
                    self.assertLess(first, last)
                    covered.extend(range(first, last))
                self.assertEqual(sorted(covered), list(range(plan.logical_blocks)))

    def test_symbolic_int_is_refused(self) -> None:
        class FakeSymInt:
            __slots__ = ("node",)

        with self.assertRaises(cand.VsaSymbolicInputError):
            cand._build_plan((FakeSymInt(),), (8, 8, 8), 0.8)
        with self.assertRaises(cand.VsaSymbolicInputError):
            cand.video_tile_partition((8, FakeSymInt(), 8))
        with self.assertRaises(cand.VsaSymbolicInputError):
            cand._static_int(True, "x")


class SelectionReferenceTests(unittest.TestCase):
    def test_python_block_map_matches_replay_block_map(self) -> None:
        for plan_id in PLAN_IDS:
            plan = with_plan(plan_id)
            layout = replay.build_h3_vsa_layout(
                plan.prefix_segments, plan.video_shape, plan.sparsity,
                tile_size=plan.tile_size, ref_keep_rate=None)
            tensors = replay.synth_tensors(plan.rows, 3, 5)
            lane_scores = replay.tile_scores(tensors["q"], tensors["k"], layout)
            candidate_map = cand.python_block_map(lane_scores, plan)
            lane_map = replay.block_map(lane_scores, layout)
            with self.subTest(plan=plan_id):
                self.assertEqual(candidate_map, lane_map)

    def test_python_selected_row_counts_match_sizes(self) -> None:
        plan = with_plan("partial-tiles")
        tensors = replay.synth_tensors(plan.rows, 2, 4)
        layout = replay.build_h3_vsa_layout(
            plan.prefix_segments, plan.video_shape, plan.sparsity)
        lane_scores = replay.tile_scores(tensors["q"], tensors["k"], layout)
        selection = cand.python_block_map(lane_scores, plan)
        counts = cand.python_selected_row_counts(selection, plan)
        for head in range(2):
            for qb in range(plan.logical_blocks):
                expected = sum(plan.sizes[kb] for kb in range(plan.logical_blocks)
                               if selection[head][qb][kb])
                self.assertEqual(counts[head][qb], expected)

    def test_prefix_queries_and_keys_stay_dense(self) -> None:
        plan = with_plan("partial-tiles")
        tensors = replay.synth_tensors(plan.rows, 2, 4)
        layout = replay.build_h3_vsa_layout(
            plan.prefix_segments, plan.video_shape, plan.sparsity)
        selection = cand.python_block_map(
            replay.tile_scores(tensors["q"], tensors["k"], layout), plan)
        for head in range(2):
            for qb in range(plan.prefix_blocks):
                self.assertTrue(all(selection[head][qb]))
            for qb in range(plan.logical_blocks):
                for kb in range(plan.prefix_blocks):
                    self.assertTrue(selection[head][qb][kb])

    def test_topk_count_follows_the_pinned_rate(self) -> None:
        plan = with_plan("partial-tiles")
        start, end = plan.span
        count = max(1, min(math.ceil(plan.rate * (end - start)), end - start))
        self.assertEqual(count, 2)
        # A strictly decreasing score row selects exactly ``count`` video blocks.
        scores = [[[0.0] * plan.logical_blocks for _ in range(plan.logical_blocks)]]
        for kb in range(start, end):
            scores[0][0][kb] = float(end - kb)
        selection = cand.python_block_map(scores, plan)
        video_query = plan.prefix_blocks
        self.assertEqual(sum(selection[0][video_query][start:end]), count)
        self.assertEqual(
            [kb for kb in range(start, end) if selection[0][video_query][kb]],
            [start, start + 1])

    def test_exact_ties_prefer_the_lower_block_index(self) -> None:
        plan = with_plan("partial-tiles")
        blocks = plan.logical_blocks
        scores = [[[0.5] * blocks for _ in range(blocks)]]
        selection = cand.python_block_map(scores, plan)
        start, _ = plan.span
        video_query = plan.prefix_blocks
        self.assertEqual(
            [kb for kb in range(start, blocks) if selection[0][video_query][kb]],
            [start, start + 1])

    def test_bad_score_shapes_are_refused(self) -> None:
        plan = with_plan("edge-blocks")
        blocks = plan.logical_blocks
        with self.assertRaises(cand.VsaCandidateError):
            cand.python_block_map([], plan)
        with self.assertRaises(cand.VsaCandidateError):
            cand.python_block_map([[[0.0] * blocks]], plan)
        with self.assertRaises(cand.VsaCandidateError):
            cand.python_selected_row_counts([[[True] * blocks]], plan)


class SourceContractTests(unittest.TestCase):
    """Source-level guarantees that need neither torch nor numpy."""

    MODULE = Path(cand.__file__)

    def test_candidate_imports_no_dense_attention_or_network_symbols(self) -> None:
        source = self.MODULE.read_text(encoding="utf-8")
        forbidden = ("scaled_dot_product_attention", "flash_attn",
                     "npu_fusion_attention", "sdpa_kernel", "F.sdpa",
                     "import requests", "import urllib", "import socket",
                     "import subprocess", "import http")
        for token in forbidden:
            with self.subTest(token=token):
                self.assertNotIn(token, source)

    def test_query_row_scatter_uses_the_2d_nonzero_form(self) -> None:
        source = self.MODULE.read_text(encoding="utf-8")
        # Regression for the 3-tuple unpack of a 2-D boolean mask (query_valid /
        # group_query_valid are [blocks, max_query_rows], so nonzero() returns
        # two tensors).  The head axis must stay a broadcast dimension.
        self.assertNotIn("q_head, q_query, q_position = query_valid.nonzero", source)
        self.assertIn("scatter_query, scatter_position = group_query_valid.nonzero", source)
        self.assertIn(
            "core_padded[:, group_query_grid[scatter_query, scatter_position]] = core[",
            source)
        self.assertIn("bucketed by query-block group", source)

    def test_torch_import_is_guarded_and_reported(self) -> None:
        self.assertIsInstance(cand.TORCH_AVAILABLE, bool)
        if cand.TORCH_AVAILABLE:
            self.assertIsNone(cand.TORCH_IMPORT_ERROR)
        else:
            self.assertTrue(cand.TORCH_IMPORT_ERROR)
            with self.assertRaises(cand.VsaCandidateUnavailable):
                cand._require_torch()

    def test_provenance_pins_match_the_lane_manifest(self) -> None:
        manifest = json.loads((LANE / "manifest.json").read_text(encoding="utf-8"))
        upstream = manifest["upstream"]
        self.assertEqual(cand.PINNED_VLLM_OMNI_COMMIT, upstream["vllm_omni_commit"])
        self.assertEqual(cand.PINNED_VLLM_OMNI_REPO, upstream["vllm_omni_repo"])
        self.assertEqual(cand.PINNED_FASTVIDEO_KERNEL_VERSION,
                         upstream["fastvideo_kernel_version"])
        self.assertEqual(cand.PINNED_FASTVIDEO_KERNEL_SDIST_SHA256,
                         upstream["fastvideo_kernel_sdist_sha256"])
        self.assertEqual(cand.PINNED_V2_MODEL_ID, upstream["model_id"])
        self.assertEqual(cand.PINNED_V2_REVISION, upstream["revision"])

    def test_vendored_operator_source_matches_the_pinned_blob_note(self) -> None:
        provenance = json.loads(
            (LANE / "upstream_vllm_omni" / "PROVENANCE.json").read_text(encoding="utf-8"))
        records = {record["path"]: record for record in provenance["files"]}
        key = "vllm_omni/diffusion/models/minimax_h3/attention/fastvideo_h3.py"
        self.assertIn(key, records)
        self.assertTrue(records[key]["git_blob_sha1"].startswith(cand.PINNED_OPERATOR_GIT_BLOB[:12]))

    def test_pinned_kernel_routes_selection_per_head(self) -> None:
        fh3 = (LANE / "upstream_vllm_omni" / "vllm_omni" / "diffusion" / "models"
               / "minimax_h3" / "attention" / "fastvideo_h3.py").read_text(encoding="utf-8")
        kernel = (LANE / "upstream_fastvideo_kernel" / "fastvideo_kernel"
                  / "triton_kernels" / "block_sparse_attn_triton.py").read_text(encoding="utf-8")
        index = (LANE / "upstream_fastvideo_kernel" / "fastvideo_kernel"
                 / "triton_kernels" / "index.py").read_text(encoding="utf-8")
        shim = (LANE / "upstream_fastvideo_kernel" / "fastvideo_kernel"
                / "block_sparse_attn.py").read_text(encoding="utf-8")
        # scores are [B,H,Q,KV]; topk runs on the last dim -> per (b, h, query block)
        self.assertIn("scores[..., start:end].topk(count, dim=-1)", fh3)
        # the Triton forward looks its key-block list up per (batch, head, q-block)
        self.assertIn("meta_base = ((b * H + h) * q_tiles + q_blk)", kernel)
        # and the mask->index pass stores per (b, h, q) strides
        self.assertIn("h * index_h_stride", index)
        self.assertIn("block_map must be [B,H,Q,KV]", shim)

    def test_lane_replay_selects_key_rows_per_head(self) -> None:
        source = (LANE / "vsa_h3_replay.py").read_text(encoding="utf-8")
        # Both implementations must index the block map by head.  Two sites:
        # replay_attention's per-query-block key rows and the dense reference's
        # per-query-row key rows.
        self.assertEqual(source.count("if mask[head][query_block][kb]"), 2)
        # The collapsed construct that was removed must not come back.
        self.assertNotIn("if mask[0][query_block][kb]", source)

    def test_numeric_boundary_states_the_unverified_kernel_parity(self) -> None:
        joined = " ".join(cand.NUMERIC_BOUNDARY)
        self.assertIn("Triton", joined)
        self.assertIn("tie-break", joined)
        self.assertIn("gate residual", joined)

    def test_handoff_is_honest_about_unexecuted_torch_parity(self) -> None:
        note = cand.handoff_note()
        self.assertIn("torch_candidate_parity", note["executed_here"])
        self.assertIn("NOT executed", note["executed_here"]["torch_candidate_parity"])
        self.assertIn("make_manifest.py", " ".join(note["lead_followups"]))
        self.assertIn("no NPU/CANN execution", " ".join(note["non_claims"]))
        self.assertEqual(note["torch_available"], cand.TORCH_AVAILABLE)
        self.assertEqual(len(note["findings"]), 3)
        self.assertTrue(any("per (batch, head, query block)" in finding
                            for finding in note["findings"]))


# ---------------------------------------------------------------------------
# numpy float64 oracle (runs whenever numpy is importable)
# ---------------------------------------------------------------------------


@unittest.skipUnless(NUMPY_AVAILABLE, NUMPY_SKIP_REASON)
class NumpyOracleTests(unittest.TestCase):
    HEADS = 2
    DIM = 8

    def _oracle(self, plan, heads=None, dim=None, seed=20261201):
        heads = heads or self.HEADS
        dim = dim or self.DIM
        sizes, partition, starts = independent_geometry(
            plan.prefix_segments, plan.video_shape)
        q, k, v, gate = synth(plan, heads, dim, seed=seed)
        output, selection, scores = oracle_forward(
            q, k, v, gate, sizes, partition, starts,
            plan.prefix_blocks, plan.rate)
        return dict(q=q, k=k, v=v, gate=gate, output=output, selection=selection,
                    scores=scores, sizes=sizes, partition=partition, starts=starts)

    def test_oracle_matches_source_proven_replay_on_multi_head(self) -> None:
        # Multi-head is now a required match: both replays route selection per
        # head, so this cross-implementation check of geometry, selection,
        # sparse softmax and the gate formula is no longer limited to one head.
        for plan_id in PLAN_IDS:
            plan = with_plan(plan_id)
            layout = replay.build_h3_vsa_layout(
                plan.prefix_segments, plan.video_shape, plan.sparsity,
                tile_size=plan.tile_size, ref_keep_rate=None)
            data = self._oracle(plan, heads=3, dim=6)
            q, k, v, gate = lane_replay_inputs(
                plan, (data["q"], data["k"], data["v"], data["gate"]))
            from_replay = np.asarray(
                replay.replay_attention(q, k, v, gate, layout), dtype=np.float64)
            from_dense_ref = np.asarray(
                replay.dense_masked_reference(q, k, v, gate, layout), dtype=np.float64)
            with self.subTest(plan=plan_id):
                self.assertLessEqual(max_abs(data["output"], from_replay), ORACLE_TOL)
                self.assertLessEqual(max_abs(data["output"], from_dense_ref), ORACLE_TOL)

    def test_oracle_selection_matches_candidate_and_replay(self) -> None:
        for plan_id in PLAN_IDS:
            plan = with_plan(plan_id)
            layout = replay.build_h3_vsa_layout(
                plan.prefix_segments, plan.video_shape, plan.sparsity)
            data = self._oracle(plan)
            candidate_map = np.asarray(
                cand.python_block_map(data["scores"].tolist(), plan), dtype=bool)
            lane_map = np.asarray(
                replay.block_map(data["scores"].tolist(), layout), dtype=bool)
            with self.subTest(plan=plan_id):
                self.assertTrue(np.array_equal(candidate_map, data["selection"]))
                self.assertTrue(np.array_equal(lane_map, data["selection"]))

    def test_partial_tile_block_means_divide_by_valid_rows(self) -> None:
        plan = with_plan("partial-tiles")
        data = self._oracle(plan)
        rows_of = block_rows(data["sizes"], data["partition"], data["starts"])
        v = data["v"]
        for block, rows in enumerate(rows_of):
            if data["sizes"][block] == plan.tile_size:
                continue
            mean_over_valid = v[rows].mean(axis=0)
            down_by_tile = v[rows].sum(axis=0) / plan.tile_size
            with self.subTest(block=block, size=data["sizes"][block]):
                self.assertTrue(np.allclose(mean_over_valid, v[rows].mean(axis=0)))
                self.assertGreater(
                    float(np.abs(mean_over_valid - down_by_tile).max()), 1e-6,
                    "a partial tile must not divide by the full tile size")

    def test_partial_tiles_cover_every_row_exactly_once(self) -> None:
        plan = with_plan("partial-tiles")
        data = self._oracle(plan)
        rows_of = block_rows(data["sizes"], data["partition"], data["starts"])
        self.assertEqual(sum(len(rows) for rows in rows_of), plan.rows)
        self.assertEqual(sorted(row for rows in rows_of for row in rows),
                         list(range(plan.rows)))

    def test_padding_slots_are_never_part_of_a_block(self) -> None:
        plan = with_plan("partial-tiles")
        data = self._oracle(plan)
        # The padded row space is larger than the real rows, and block row lists
        # hold exactly sizes[b] entries: nothing can read a padding slot.
        self.assertGreater(plan.padded_rows, plan.rows)
        rows_of = block_rows(data["sizes"], data["partition"], data["starts"])
        for block in range(plan.logical_blocks):
            self.assertEqual(len(rows_of[block]), plan.sizes[block])

    def test_dropped_block_does_not_enter_the_sparse_core(self) -> None:
        plan = with_plan("partial-tiles")
        data = self._oracle(plan)
        sizes, partition, starts = data["sizes"], data["partition"], data["starts"]
        rows_of = block_rows(sizes, partition, starts)
        selection = data["selection"]
        # Pick a video block that at least one (head, query block) does NOT select.
        for perturbed in range(plan.prefix_blocks, plan.logical_blocks):
            if any(not selection[head, qb, perturbed]
                   for head in range(self.HEADS)
                   for qb in range(plan.logical_blocks)):
                break
        else:  # pragma: no cover - defensive
            self.skipTest("every video block is selected everywhere in this plan")

        delta = 3.5
        v_perturbed = data["v"].copy()
        v_perturbed[rows_of[perturbed]] += delta
        base, _, _ = oracle_forward(data["q"], data["k"], data["v"], None, sizes,
                                    partition, starts, plan.prefix_blocks, plan.rate)
        moved, _, _ = oracle_forward(data["q"], data["k"], v_perturbed, None, sizes,
                                     partition, starts, plan.prefix_blocks, plan.rate)
        checked_dropped = 0
        checked_kept = 0
        for head in range(self.HEADS):
            for qb in range(plan.logical_blocks):
                rows_here = np.asarray(rows_of[qb], dtype=np.int64)
                difference = float(np.abs(
                    moved[rows_here, head] - base[rows_here, head]).max())
                if selection[head, qb, perturbed]:
                    checked_kept += 1
                    self.assertGreater(difference, 1e-6)
                else:
                    checked_dropped += 1
                    self.assertEqual(difference, 0.0,
                                     "a non-selected key block must not move the core")
        self.assertGreater(checked_dropped, 0)
        self.assertGreater(checked_kept, 0)

    def test_dropped_block_value_only_enters_through_the_gate_residue(self) -> None:
        plan = with_plan("partial-tiles")
        data = self._oracle(plan)
        sizes, partition, starts = data["sizes"], data["partition"], data["starts"]
        rows_of = block_rows(sizes, partition, starts)
        selection, scores = data["selection"], data["scores"]
        for perturbed in range(plan.prefix_blocks, plan.logical_blocks):
            if any(not selection[head, qb, perturbed]
                   for head in range(self.HEADS)
                   for qb in range(plan.logical_blocks)):
                break
        else:  # pragma: no cover - defensive
            self.skipTest("every video block is selected everywhere in this plan")

        delta = 4.0
        v_perturbed = data["v"].copy()
        v_perturbed[rows_of[perturbed]] += delta
        before, _, _ = oracle_forward(data["q"], data["k"], data["v"], data["gate"],
                                      sizes, partition, starts,
                                      plan.prefix_blocks, plan.rate)
        after, _, _ = oracle_forward(data["q"], data["k"], v_perturbed, data["gate"],
                                     sizes, partition, starts,
                                     plan.prefix_blocks, plan.rate)
        # mean over the perturbed block changed by exactly delta
        v_pool_before = data["v"][rows_of[perturbed]].mean(axis=0)
        v_pool_after = v_perturbed[rows_of[perturbed]].mean(axis=0)
        v_pool_delta = v_pool_after - v_pool_before
        checked_dropped = 0
        checked_kept = 0
        for head in range(self.HEADS):
            for qb in range(plan.logical_blocks):
                rows_here = np.asarray(rows_of[qb], dtype=np.int64)
                weights = np.exp(scores[head, qb] - scores[head, qb].max())
                weights /= weights.sum()
                predicted_residue = (data["gate"][rows_here, head]
                                     * weights[perturbed] * v_pool_delta[head])
                observed = after[rows_here, head] - before[rows_here, head]
                if selection[head, qb, perturbed]:
                    # The block is selected: its values enter the sparse core
                    # *and* the dense gate compression.
                    checked_kept += 1
                    self.assertGreater(max_abs(observed, predicted_residue), 1e-6)
                else:
                    # Not selected: the sparse core cannot see it, so the whole
                    # observed change must equal the gate residue exactly.
                    checked_dropped += 1
                    self.assertLessEqual(max_abs(observed, predicted_residue),
                                         ORACLE_TOL)
        self.assertGreater(checked_dropped, 0)
        self.assertGreater(checked_kept, 0)

    def test_zero_gate_reproduces_the_sparse_only_output(self) -> None:
        plan = with_plan("partial-tiles")
        data = self._oracle(plan)
        zeros = np.zeros_like(data["gate"])
        gated, _, _ = oracle_forward(data["q"], data["k"], data["v"], zeros,
                                     data["sizes"], data["partition"], data["starts"],
                                     plan.prefix_blocks, plan.rate)
        ungated, _, _ = oracle_forward(data["q"], data["k"], data["v"], None,
                                       data["sizes"], data["partition"], data["starts"],
                                       plan.prefix_blocks, plan.rate)
        self.assertEqual(max_abs(gated, ungated), 0.0)

    def test_gate_rows_with_zero_weight_leave_the_output_untouched(self) -> None:
        plan = with_plan("edge-blocks")
        data = self._oracle(plan)
        gate = data["gate"].copy()
        gate[::3] = 0.0
        gated, _, _ = oracle_forward(data["q"], data["k"], data["v"], gate,
                                     data["sizes"], data["partition"], data["starts"],
                                     plan.prefix_blocks, plan.rate)
        ungated, _, _ = oracle_forward(data["q"], data["k"], data["v"], None,
                                       data["sizes"], data["partition"], data["starts"],
                                       plan.prefix_blocks, plan.rate)
        zero_rows = np.arange(gate.shape[0])[::3]
        self.assertEqual(max_abs(gated[zero_rows], ungated[zero_rows]), 0.0)

    def test_selection_is_per_head_and_heads_can_diverge(self) -> None:
        plan = with_plan("edge-blocks")
        data = self._oracle(plan, heads=4)
        selection = data["selection"]
        divergent = [head for head in range(1, 4)
                     if not np.array_equal(selection[head], selection[0])]
        self.assertTrue(divergent, "test fixture must make heads select differently")
        per_head, _, _ = oracle_forward(
            data["q"], data["k"], data["v"], data["gate"], data["sizes"],
            data["partition"], data["starts"], plan.prefix_blocks, plan.rate)
        collapsed, _, _ = oracle_forward(
            data["q"], data["k"], data["v"], data["gate"], data["sizes"],
            data["partition"], data["starts"], plan.prefix_blocks, plan.rate,
            selection=np.repeat(selection[:1], 4, axis=0))
        self.assertGreater(max_abs(per_head, collapsed), 1e-6)


@unittest.skipUnless(NUMPY_AVAILABLE, NUMPY_SKIP_REASON)
class HeadRoutingTests(unittest.TestCase):
    """Required multi-head parity: the lane replays must match the per-head oracle.

    The fixtures are chosen so the heads really select different blocks; the test
    asserts that a head-0-collapsed reference differs by more than 1e-6, so it
    cannot pass vacuously and would fail if ``vsa_h3_replay.py`` regressed to
    ``mask[0]``.
    """

    def _divergent_fixture(self):
        plan = with_plan("edge-blocks")
        layout = replay.build_h3_vsa_layout(
            plan.prefix_segments, plan.video_shape, plan.sparsity)
        heads, dim = 4, 6
        sizes, partition, starts = independent_geometry(
            plan.prefix_segments, plan.video_shape)
        q, k, v, gate = synth(plan, heads, dim)
        per_head, selection, _ = oracle_forward(
            q, k, v, gate, sizes, partition, starts, plan.prefix_blocks, plan.rate)
        collapsed, _, _ = oracle_forward(
            q, k, v, gate, sizes, partition, starts, plan.prefix_blocks, plan.rate,
            selection=np.repeat(selection[:1], heads, axis=0))
        self.assertGreater(max_abs(per_head, collapsed), 1e-6)
        return plan, layout, (q, k, v, gate), per_head, collapsed

    def test_lane_replay_matches_the_per_head_oracle(self) -> None:
        plan, layout, tensors, per_head, collapsed = self._divergent_fixture()
        lane = np.asarray(replay.replay_attention(
            *lane_replay_inputs(plan, tensors), layout), dtype=np.float64)
        self.assertLessEqual(max_abs(lane, per_head), ORACLE_TOL)
        # And the collapse is now measurably wrong, so this is a real requirement.
        self.assertGreater(max_abs(lane, collapsed), 1e-6)

    def test_dense_masked_reference_matches_the_per_head_oracle(self) -> None:
        plan, layout, tensors, per_head, collapsed = self._divergent_fixture()
        dense = np.asarray(replay.dense_masked_reference(
            *lane_replay_inputs(plan, tensors), layout), dtype=np.float64)
        self.assertLessEqual(max_abs(dense, per_head), ORACLE_TOL)
        self.assertGreater(max_abs(dense, collapsed), 1e-6)
        gated = np.asarray(replay.replay_attention(
            *lane_replay_inputs(plan, tensors), layout), dtype=np.float64)
        self.assertLessEqual(max_abs(gated, dense), ORACLE_TOL)

    def test_lane_replay_agrees_with_per_head_oracle_when_heads_are_identical(self) -> None:
        plan = with_plan("partial-tiles")
        layout = replay.build_h3_vsa_layout(
            plan.prefix_segments, plan.video_shape, plan.sparsity)
        # Duplicating one head's q/k/v makes every head select the same blocks.
        sizes, partition, starts = independent_geometry(
            plan.prefix_segments, plan.video_shape)
        q1, k1, v1, g1 = synth(plan, 1, 5)
        q = np.repeat(q1, 3, axis=1)
        k = np.repeat(k1, 3, axis=1)
        v = np.repeat(v1, 3, axis=1)
        gate = np.repeat(g1, 3, axis=1)
        per_head, _, _ = oracle_forward(
            q, k, v, gate, sizes, partition, starts, plan.prefix_blocks, plan.rate)
        lane = np.asarray(replay.replay_attention(*lane_replay_inputs(
            plan, (q, k, v, gate)), layout), dtype=np.float64)
        self.assertLessEqual(max_abs(per_head, lane), ORACLE_TOL)


# ---------------------------------------------------------------------------
# numpy mirror of the candidate's padded-space bookkeeping (runs here)
# ---------------------------------------------------------------------------


@unittest.skipUnless(NUMPY_AVAILABLE, NUMPY_SKIP_REASON)
class AlgorithmRehearsalTests(unittest.TestCase):
    """Execute the candidate's *index bookkeeping* with numpy, against the oracle.

    This does not import or execute the torch operator.  It mirrors the
    candidate's *semantic* steps -- padded scatter, valid-row-only gather,
    masked softmax, scatter back, all-block gate residual, untile -- using the
    plan constants the candidate itself publishes (``sizes``, ``partition``,
    ``non_pad``, ``untile``, ``span``, ``topk``), so a drift between the
    candidate's plan and the oracle's independent geometry, or between the
    padded-space bookkeeping and the original-row oracle, is caught here even on
    a host without torch.  The implementation additionally buckets the dense
    prefix query blocks and the sparse video query blocks into separate GEMMs;
    that changes batching only, not the key rows or the softmax each row sees,
    so this single-GEMM mirror is still the semantic reference.
    """

    HEADS = 2
    DIM = 8

    def _rehearse(self, plan_id):
        plan = with_plan(plan_id)
        sizes = np.asarray(plan.sizes)
        tile, blocks = plan.tile_size, plan.logical_blocks
        padded, rows = plan.padded_rows, plan.rows
        non_pad = np.asarray(plan.non_pad)
        partition = np.asarray(plan.partition)
        untile = np.asarray(plan.untile)
        q, k, v, gate = synth(plan, self.HEADS, self.DIM, seed=7)

        def scatter(original):
            out = np.zeros((1, padded, self.HEADS, self.DIM))
            out[0, non_pad] = original[partition]
            return out

        def pool(x):
            summed = x.reshape(1, blocks, tile, self.HEADS, self.DIM).sum(
                axis=2, dtype=np.float64)
            divided = summed / np.clip(sizes.astype(np.float64), 1, None).reshape(
                1, blocks, 1, 1)
            return divided.transpose(0, 2, 1, 3)

        q_pad, k_pad, v_pad = scatter(q), scatter(k), scatter(v)
        scores = np.matmul(pool(q_pad), pool(k_pad).transpose(0, 1, 3, 2))
        scores = scores * float(self.DIM) ** -0.5
        start, end = plan.span
        count = max(1, min(math.ceil(plan.rate * (end - start)), end - start))
        mask = np.zeros((self.HEADS, blocks, blocks), dtype=bool)
        for head in range(self.HEADS):
            order = np.argsort(-scores[0, head, :, start:end], axis=-1,
                               kind="stable")[:, :count] + start
            np.put_along_axis(mask[head], order, True, axis=-1)
            mask[head, :, :plan.prefix_blocks] = True
            mask[head, :plan.prefix_blocks, :] = True

        sizes_i, partition_i, starts = independent_geometry(
            plan.prefix_segments, plan.video_shape)
        reference, _, scores_ref = oracle_forward(
            q, k, v, gate, sizes_i, partition_i, starts,
            plan.prefix_blocks, plan.rate)
        self.assertEqual(tuple(sizes_i), plan.sizes)
        self.assertTrue(np.array_equal(np.asarray(partition_i), partition))
        self.assertTrue(np.array_equal(mask, self._reference_selection(
            scores_ref, plan)))
        self.assertLessEqual(max_abs(scores_ref, scores[0]), 1e-12)

        row_ids = np.arange(padded)
        row_block = row_ids // tile
        row_offset = row_ids % tile
        row_valid = row_offset < sizes[row_block]
        starts_arr = np.asarray(starts)
        original_of_padded = np.full(padded, -1, dtype=np.int64)
        original_of_padded[row_valid] = partition[
            starts_arr[row_block[row_valid]] + row_offset[row_valid]]

        selected_rows = mask[:, :, row_block] & row_valid.reshape(1, 1, padded)
        rows_per_query = selected_rows.sum(-1)
        max_rows = int(rows_per_query.max())
        position = selected_rows.astype(np.int64).cumsum(-1) - 1
        gather = np.zeros((self.HEADS, blocks, max_rows), dtype=np.int64)
        sel_head, sel_query, sel_row = np.nonzero(selected_rows)
        gather[sel_head, sel_query, position[sel_head, sel_query, sel_row]] = sel_row
        key_valid = (np.arange(max_rows).reshape(1, 1, max_rows)
                     < rows_per_query[..., None])

        rows_of = block_rows(sizes_i, partition_i, starts)
        for head in range(self.HEADS):
            for qb in range(blocks):
                expected = sorted(row for kb in range(blocks) if mask[head, qb, kb]
                                  for row in rows_of[kb])
                kept = int(rows_per_query[head, qb])
                got = sorted(int(original_of_padded[position])
                             for position in gather[head, qb, :kept])
                self.assertEqual(got, expected)
                self.assertTrue(bool(key_valid[head, qb, :kept].all()))

        max_query_rows = int(sizes.max())
        query_grid = (np.arange(blocks).reshape(blocks, 1) * tile
                      + np.arange(max_query_rows).reshape(1, -1))
        query_valid = np.arange(max_query_rows).reshape(1, -1) < sizes.reshape(blocks, 1)
        for qb in range(blocks):
            got = sorted(int(original_of_padded[query_grid[qb, p]])
                         for p in range(max_query_rows) if query_valid[qb, p])
            self.assertEqual(got, sorted(rows_of[qb]))

        q_h = q_pad[0].transpose(1, 0, 2)
        k_h = k_pad[0].transpose(1, 0, 2)
        v_h = v_pad[0].transpose(1, 0, 2)
        head_index = np.arange(self.HEADS)[:, None, None]
        logits = np.where(
            key_valid[:, :, None, :],
            np.einsum("hbqd,hbrd->hbqr", q_h[:, query_grid],
                      k_h[head_index, gather]) * float(self.DIM) ** -0.5,
            -np.inf)
        probabilities = np.exp(logits - logits.max(-1, keepdims=True))
        probabilities /= probabilities.sum(-1, keepdims=True)
        core = np.einsum("hbqr,hbrd->hbqd", probabilities,
                         v_h[head_index, gather])
        core_padded = np.zeros((self.HEADS, padded, self.DIM))
        query_block, query_position = np.nonzero(query_valid)
        core_padded[:, query_grid[query_block, query_position]] = core[
            :, query_block, query_position]
        weights = np.exp(scores - scores.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        compressed = np.matmul(weights, pool(v_pad))[0].transpose(1, 0, 2)
        gate_h = scatter(gate)[0].transpose(1, 0, 2)
        padded_out = core_padded + compressed[row_block].transpose(1, 0, 2) * gate_h
        output = padded_out.transpose(1, 0, 2)[untile]
        return output, reference

    @staticmethod
    def _reference_selection(scores, plan):
        heads, blocks, _ = scores.shape
        start, end = plan.span
        count = max(1, min(math.ceil(plan.rate * (end - start)), end - start))
        selection = np.zeros((heads, blocks, blocks), dtype=bool)
        for head in range(heads):
            for qb in range(blocks):
                order = np.argsort(-scores[head, qb, start:end],
                                   kind="stable")[:count] + start
                selection[head, qb, order] = True
            selection[head, :, :plan.prefix_blocks] = True
            selection[head, :plan.prefix_blocks, :] = True
        return selection

    def test_numpy_mirror_of_the_candidate_bookkeeping_matches_oracle(self) -> None:
        for plan_id in PLAN_IDS:
            with self.subTest(plan=plan_id):
                output, reference = self._rehearse(plan_id)
                self.assertLessEqual(max_abs(output, reference), 1e-12)


# ---------------------------------------------------------------------------
# torch FP16 candidate vs BF16 reference vs float64 oracle (skipped here)
# ---------------------------------------------------------------------------


@unittest.skipUnless(TORCH_AVAILABLE, TORCH_SKIP_REASON)
class TorchCandidateTests(unittest.TestCase):
    HEADS = 2
    DIM = 8

    def _torch_tensors(self, plan, dtype, heads=None, dim=None, seed=20261201):
        torch = cand._require_torch()
        heads = heads or self.HEADS
        dim = dim or self.DIM
        generator = torch.Generator().manual_seed(seed)
        shape = (1, plan.rows, heads, dim)
        q, k, v, gate = (
            torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype)
            for _ in range(4))
        return q, k, v, gate

    def _oracle_for(self, plan, tensors, heads=None, dim=None):
        heads = heads or self.HEADS
        dim = dim or self.DIM
        sizes, partition, starts = independent_geometry(
            plan.prefix_segments, plan.video_shape)
        arrays = tuple(tensor.to(cand._require_torch().float64).numpy()[0]
                       for tensor in tensors)
        output, selection, scores = oracle_forward(
            *arrays, sizes, partition, starts, plan.prefix_blocks, plan.rate)
        return dict(output=output, selection=selection, scores=scores,
                    sizes=sizes, partition=partition, starts=starts,
                    arrays=arrays)

    @requires_torch_oracle
    def test_fp16_candidate_matches_float64_oracle_within_guard(self) -> None:
        for plan_id in PLAN_IDS:
            plan = with_plan(plan_id)
            tensors = self._torch_tensors(plan, cand._require_torch().float16)
            oracle = self._oracle_for(plan, tensors)
            result = cand.vsa_h3_forward(*tensors, plan)
            observed = max_abs(result.output.double().numpy()[0], oracle["output"])
            receipt = result.receipt
            with self.subTest(plan=plan_id):
                self.assertEqual(receipt["execution"]["input_dtype"], "torch.float16")
                self.assertLessEqual(observed, FP16_OUTPUT_GUARD)
                self.assertGreaterEqual(observed, 0.0)
                self.assertEqual(receipt["execution"]["compute_dtype"], "torch.float32")

    @requires_torch_oracle
    def test_bf16_reference_matches_float64_oracle_within_guard(self) -> None:
        plan = with_plan("partial-tiles")
        tensors = self._torch_tensors(plan, cand._require_torch().bfloat16)
        oracle = self._oracle_for(plan, tensors)
        result = cand.vsa_h3_forward(*tensors, plan)
        observed = max_abs(result.output.double().numpy()[0], oracle["output"])
        self.assertLessEqual(observed, BF16_OUTPUT_GUARD)
        self.assertEqual(result.receipt["execution"]["input_dtype"], "torch.bfloat16")

    def test_fp16_and_bf16_difference_is_measured_and_receipted(self) -> None:
        torch = cand._require_torch()
        plan = with_plan("partial-tiles")
        fp16 = cand.vsa_h3_forward(
            *self._torch_tensors(plan, torch.float16), plan)
        bf16 = cand.vsa_h3_forward(
            *self._torch_tensors(plan, torch.bfloat16), plan)
        difference = max_abs(fp16.output.double().numpy()[0],
                             bf16.output.double().numpy()[0])
        self.assertLessEqual(difference, BF16_OUTPUT_GUARD)
        receipt = {"fp16_vs_bf16_max_abs": difference,
                   "fp16_sha256_scope": "torch execution receipt",
                   "note": "FP16 is the 910A candidate; BF16 is the upstream "
                           "reference dtype and is not native 910A compute"}
        self.assertIn("910A", receipt["note"])

    @requires_torch_oracle
    def test_tile_scores_and_block_map_match_the_oracle(self) -> None:
        torch = cand._require_torch()
        plan = with_plan("partial-tiles")
        q, k, _v, _gate = self._torch_tensors(plan, torch.float16)
        oracle = self._oracle_for(plan, (q, k, _v, _gate))
        scores = cand.torch_tile_scores(q, k, plan).double().numpy()[0]
        self.assertLessEqual(max_abs(scores, oracle["scores"]), 1e-6)
        selection = cand.torch_block_map(
            cand.torch_tile_scores(q, k, plan), plan).numpy()
        self.assertTrue(np.array_equal(selection, oracle["selection"]))

    def test_forward_preserves_each_head_axis(self) -> None:
        # Regression for the 2-D ``query_valid.nonzero()`` unpack: a forward call
        # used to raise before producing any output.  It also pins that the row
        # scatter broadcasts over heads instead of mixing them: identical heads
        # must give identical head outputs, distinct heads must not.
        torch = cand._require_torch()
        plan = with_plan("edge-blocks")
        q, k, v, gate = self._torch_tensors(plan, torch.float16, heads=3, dim=6)
        result = cand.vsa_h3_forward(q, k, v, gate, plan)
        output = result.output
        self.assertEqual(tuple(output.shape), (1, plan.rows, 3, 6))
        self.assertTrue(bool(torch.isfinite(output).all().item()))
        replicates = [q[:, :, :1, :].repeat(1, 1, 3, 1),
                      k[:, :, :1, :].repeat(1, 1, 3, 1),
                      v[:, :, :1, :].repeat(1, 1, 3, 1),
                      gate[:, :, :1, :].repeat(1, 1, 3, 1)]
        tied = cand.vsa_h3_forward(*replicates, plan).output
        for head in range(1, 3):
            self.assertTrue(bool(torch.equal(tied[:, :, 0, :], tied[:, :, head, :])),
                            "identical heads must not be mixed by the row scatter")
        for head in range(1, 3):
            self.assertFalse(bool(torch.equal(output[:, :, 0, :], output[:, :, head, :])),
                             "distinct heads must not be collapsed to head 0")
        self.assertEqual(result.receipt["execution"]["heads"], 3)

    def test_padded_work_is_separate_from_semantic_selected_pairs(self) -> None:
        torch = cand._require_torch()
        plan = with_plan("partial-tiles")
        tensors = self._torch_tensors(plan, torch.float16)
        result = cand.vsa_h3_forward(*tensors, plan)
        receipt = result.receipt
        work = receipt["padded_work"]
        groups = work["groups"]
        selection = receipt["selection"]
        self.assertEqual(set(groups), {"prefix_queries", "video_queries"})
        prefix, video = groups["prefix_queries"], groups["video_queries"]
        # The dense prefix group legitimately sees every row; the sparse video
        # group must not inherit that K width.
        self.assertEqual(prefix["key_rows_padded_width"], plan.rows)
        self.assertLess(video["key_rows_padded_width"], plan.rows)
        self.assertLessEqual(video["key_rows_padded_width"], plan.video_query_max_rows)
        self.assertEqual(video["logits_shape"],
                         [self.HEADS, plan.video_blocks,
                          video["query_rows_padded_width"],
                          video["key_rows_padded_width"]])
        self.assertEqual(work["total_padded_logit_cells"],
                         sum(group["padded_logit_cells"] for group in groups.values()))
        self.assertEqual(selection["padded_logit_cells"], work["total_padded_logit_cells"])
        self.assertEqual(selection["semantic_selected_pairs"], selection["selected_qk_pairs"])
        self.assertEqual(sum(group["semantic_selected_pairs"] for group in groups.values()),
                         selection["selected_qk_pairs"])
        self.assertEqual(work["dense_logit_cells_if_materialised"],
                         selection["dense_qk_pairs"])
        self.assertAlmostEqual(
            work["padded_pair_fraction"],
            work["total_padded_logit_cells"] / selection["dense_qk_pairs"], places=12)
        self.assertIn("masked-out padding", work["note"])
        self.assertIn("separate GEMMs", work["bucketing"])
        # Honest accounting, not a throughput claim: padded cells are reported as
        # their own number and are allowed to exceed the semantic pair count.
        self.assertGreater(work["total_padded_logit_cells"], 0)

    def test_sparse_bound_and_dropped_rows_are_reported(self) -> None:
        torch = cand._require_torch()
        plan = with_plan("partial-tiles")
        q, k, v, gate = self._torch_tensors(plan, torch.float16)
        result = cand.vsa_h3_forward(q, k, v, gate, plan)
        selection = result.receipt["selection"]
        self.assertFalse(result.receipt["structure"]["dense_attention_materialised"])
        self.assertFalse(result.receipt["structure"]["dense_provider_used"])
        self.assertTrue(result.receipt["structure"]["gate_applied"])
        self.assertLessEqual(selection["video_query_selected_rows_max"],
                             selection["video_query_selected_rows_bound"])
        self.assertLess(selection["video_query_selected_rows_max"],
                        selection["total_rows"])
        self.assertAlmostEqual(
            selection["video_query_sparse_row_fraction"],
            1.0 - selection["video_query_selected_rows_max"] / selection["total_rows"],
            places=12)

    @requires_torch_oracle
    def test_dropped_block_value_only_enters_through_the_gate_in_torch(self) -> None:
        torch = cand._require_torch()
        plan = with_plan("partial-tiles")
        q, k, v, gate = self._torch_tensors(plan, torch.float16)
        oracle = self._oracle_for(plan, (q, k, v, gate))
        rows_of = block_rows(oracle["sizes"], oracle["partition"], oracle["starts"])
        selection = oracle["selection"]
        for perturbed in range(plan.prefix_blocks, plan.logical_blocks):
            if any(not selection[head, qb, perturbed]
                   for head in range(self.HEADS)
                   for qb in range(plan.logical_blocks)):
                break
        else:  # pragma: no cover - defensive
            self.skipTest("no dropped video block in this plan")
        v2 = v.clone()
        v2[0, rows_of[perturbed]] += 3.0
        core_before = cand.vsa_h3_sparse_only_forward(q, k, v, plan).output
        core_after = cand.vsa_h3_sparse_only_forward(q, k, v2, plan).output
        gated_before = cand.vsa_h3_forward(q, k, v, gate, plan).output
        gated_after = cand.vsa_h3_forward(q, k, v2, gate, plan).output
        for head in range(self.HEADS):
            for qb in range(plan.logical_blocks):
                rows_here = rows_of[qb]
                core_delta = max_abs(core_after[0, rows_here, head],
                                     core_before[0, rows_here, head])
                if selection[head, qb, perturbed]:
                    self.assertGreater(core_delta, 0.0)
                else:
                    self.assertEqual(core_delta, 0.0)
                    gate_delta = max_abs(gated_after[0, rows_here, head],
                                         gated_before[0, rows_here, head])
                    self.assertGreater(gate_delta, 0.0,
                                       "the V2 gate must still see a dropped block")

    def test_v2_entry_requires_the_trained_gate(self) -> None:
        torch = cand._require_torch()
        plan = with_plan("edge-blocks")
        q, k, v, _gate = self._torch_tensors(plan, torch.float16)
        with self.assertRaises(cand.VsaUnsupportedError):
            cand.vsa_h3_forward(q, k, v, None, plan)
        result = cand.vsa_h3_sparse_only_forward(q, k, v, plan)
        self.assertFalse(result.receipt["is_pinned_v2_operator"])
        self.assertFalse(result.receipt["structure"]["gate_applied"])

    def test_fp32_batch_and_non_finite_inputs_are_refused(self) -> None:
        torch = cand._require_torch()
        plan = with_plan("edge-blocks")
        q, k, v, gate = self._torch_tensors(plan, torch.float16)
        with self.assertRaises(cand.VsaUnsupportedError):
            cand.vsa_h3_forward(q.float(), k.float(), v.float(), gate.float(), plan)
        with self.assertRaises(cand.VsaUnsupportedError):
            cand.vsa_h3_forward(torch.cat([q, q]), k, v, gate, plan)
        bad = q.clone()
        bad[0, 0, 0, 0] = float("nan")
        with self.assertRaises(cand.VsaNonFiniteError):
            cand.vsa_h3_forward(bad, k, v, gate, plan)

    def test_unadmitted_plan_and_bad_gate_shape_are_refused(self) -> None:
        torch = cand._require_torch()
        plan = with_plan("edge-blocks")
        q, k, v, gate = self._torch_tensors(plan, torch.float16)
        unadmitted = cand._build_plan((128,), (8, 8, 8), 0.8)
        with self.assertRaises(cand.VsaAdmissionError):
            cand.vsa_h3_forward(q, k, v, gate, unadmitted)
        with self.assertRaises(cand.VsaAdmissionError):
            cand.vsa_h3_forward(q, k, v, gate[:1, :-1], plan)

    def test_fp64_compute_is_cpu_only(self) -> None:
        torch = cand._require_torch()
        self.assertIs(cand._require_compute_dtype_allowed(torch.float64, "cpu"),
                      torch.float64)
        with self.assertRaises(cand.VsaUnsupportedError):
            cand._require_compute_dtype_allowed(torch.float64, "npu")
        with self.assertRaises(cand.VsaUnsupportedError):
            cand._require_compute_dtype_allowed(torch.float16, "cpu")
        with self.assertRaises(cand.VsaUnsupportedError):
            cand._check_device_type("xla")

    def test_probability_rounding_flag_is_explicit_and_bounded(self) -> None:
        torch = cand._require_torch()
        plan = with_plan("partial-tiles")
        tensors = self._torch_tensors(plan, torch.float16)
        exact = cand.vsa_h3_forward(*tensors, plan)
        rounded = cand.vsa_h3_forward(
            *tensors, plan, round_probabilities_to_dtype=True)
        self.assertFalse(exact.receipt["execution"]["round_probabilities_to_dtype"])
        self.assertTrue(rounded.receipt["execution"]["round_probabilities_to_dtype"])
        difference = max_abs(exact.output.double().numpy()[0],
                             rounded.output.double().numpy()[0])
        self.assertLessEqual(difference, FP16_OUTPUT_GUARD)
        self.assertIn("BF16 p", " ".join(cand.NUMERIC_BOUNDARY))

    def test_receipt_records_only_executed_facts(self) -> None:
        torch = cand._require_torch()
        plan = with_plan("v2-default-plan")
        tensors = self._torch_tensors(plan, torch.float16)
        receipt = cand.vsa_h3_forward(*tensors, plan).receipt
        claims = receipt["claims"]
        execution = receipt["execution"]
        self.assertTrue(claims["torch_execution_performed"])
        self.assertEqual(claims["npu_execution_performed"],
                         execution["device_type"] != "cpu")
        self.assertFalse(claims["kernel_elementwise_parity_claimed"])
        self.assertFalse(claims["latency_or_memory_claimed"])
        self.assertFalse(claims["production_integration_claimed"])
        self.assertEqual(receipt["plan"]["admission_id"], "v2-default-plan")
        self.assertEqual(receipt["execution"]["padded_rows"], plan.padded_rows)
        self.assertEqual(receipt["execution"]["rows"], plan.rows)
        self.assertEqual(execution["output_shape"],
                         [1, plan.rows, self.HEADS, self.DIM])


__all__ = [
    "AdmissionTests",
    "AlgorithmRehearsalTests",
    "HeadRoutingTests",
    "NumpyOracleTests",
    "SelectionReferenceTests",
    "SourceContractTests",
    "TorchCandidateTests",
    "block_rows",
    "independent_geometry",
    "max_abs",
    "oracle_forward",
    "select_blocks",
    "synth",
]


if __name__ == "__main__":
    print(json.dumps(cand.handoff_note(), indent=2, default=str))
    unittest.main()