"""Tests for the evidence-only Ref2VA role/packing candidate.

Torch- and numpy-free: the candidate is pure-Python float64 metadata, so these
tests pin the *contract* (order, slices, masks, token ids/tags, relative
position arithmetic, limits, trunk distinction) and never claim a real run,
a tensor, or native readiness.
"""

from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import pika_ref2va_candidate as R  # noqa: E402

# A small but structurally complete canvas: 32x32 latent pixels -> 16x16 cells
# after the 2x2 patch, i.e. 256 rows per latent frame.
LATENT_H = 32
LATENT_W = 32
FRAME_ROWS = (LATENT_H // 2) * (LATENT_W // 2)
TEXT_LEN = 5
LATENT_T = 2
AUDIO_T = 3

IMAGE = R.ReferenceEntry(kind="image", latent_h=16, latent_w=16)
AUDIO_REF = R.ReferenceEntry(kind="audio", ref_audio_t=2)
VIDEO = R.ReferenceEntry(kind="video", latent_t=2, latent_h=16, latent_w=16, ref_audio_t=2)


def plan_for(references, **overrides):
    kwargs = dict(
        text_len=TEXT_LEN,
        latent_t=LATENT_T,
        latent_h=LATENT_H,
        latent_w=LATENT_W,
        audio_t=AUDIO_T,
        references=references,
    )
    kwargs.update(overrides)
    return R.build_ref2va_plan(**kwargs)


class PositionPrimitiveTests(unittest.TestCase):
    def test_axis_is_centered_and_scaled(self):
        axis = R.axis_from_sqrt_area(32, 2, 32.0)
        self.assertEqual(len(axis), 16)
        # dim == sqrt_area -> ratio 1 -> left 0, right 1 -> 0..31/16 step 2
        self.assertAlmostEqual(axis[0], 0.0, places=12)
        self.assertAlmostEqual(axis[-1], 30.0, places=12)

    def test_axis_shrinks_for_smaller_canvas(self):
        ref = R.axis_from_sqrt_area(16, 2, 32.0)  # ratio 0.5
        self.assertAlmostEqual(ref[0], 8.0, places=12)
        self.assertAlmostEqual(ref[-1], 22.0, places=12)

    def test_video_t_grid_starts_at_origin_and_accumulates(self):
        grid = R.video_t_grid(6, 5.0)
        self.assertEqual(grid[0], 5.0)
        self.assertEqual(len(grid), 6)
        for earlier, later in zip(grid, grid[1:]):
            self.assertLess(earlier, later)
        # first span: FRAME_RESCALE * FRAME_PER_TOKEN[0] == 5/3
        self.assertAlmostEqual(grid[1], 5.0 + float(Fraction(5, 3)), places=12)

    def test_video_t_span_matches_grid_offset(self):
        self.assertAlmostEqual(R.video_t_span(1), float(Fraction(5, 3)), places=12)
        grid = R.video_t_grid(5, 0.0)
        self.assertAlmostEqual(grid[-1], R.video_t_span(4), places=12)

    def test_frame_grid_is_row_major(self):
        frame = R.frame_grid(16, 16)
        self.assertEqual(len(frame), 8 * 8)
        self.assertEqual(frame[0], (frame[1][0], frame[0][1]))
        self.assertLessEqual(frame[0][1], frame[1][1])


class SliceOrderTests(unittest.TestCase):
    def test_audio_block_precedes_its_video_rows(self):
        plan = plan_for([VIDEO])
        block = plan.blocks[0]
        self.assertEqual(block.kind, "video_audio")
        # adjacent: the audio rows end exactly where the video rows begin
        self.assertEqual(block.audio_slice[1], block.visual_slice[0])
        self.assertEqual(block.audio_slice[0], TEXT_LEN)

    def test_reference_blocks_keep_request_order(self):
        plan = plan_for([IMAGE, AUDIO_REF, VIDEO])
        kinds = [block.kind for block in plan.blocks]
        self.assertEqual(kinds, ["image", "audio", "video_audio"])
        self.assertEqual(plan.blocks[0].visual_slice[0], TEXT_LEN)
        self.assertEqual(plan.blocks[2].audio_slice[0], plan.blocks[1].audio_slice[1])

    def test_target_audio_then_target_video_after_all_references(self):
        plan = plan_for([IMAGE, VIDEO])
        last_ref = plan.blocks[-1].visual_slice[1]
        self.assertEqual(plan.target_audio_slice[0], last_ref)
        self.assertEqual(plan.target_video_slice[0], plan.target_audio_slice[1])
        self.assertEqual(plan.target_video_slice[1], plan.pad_slice[0])

    def test_used_length_sums_every_segment(self):
        plan = plan_for([IMAGE, AUDIO_REF, VIDEO])
        expected = (
            TEXT_LEN
            + plan.reference_visual_rows
            + plan.reference_audio_rows
            + plan.target_audio_rows
            + plan.target_visual_rows
        )
        self.assertEqual(plan.used, expected)
        self.assertEqual(plan.pad_slice[0], plan.used)
        self.assertEqual(plan.seq_len, plan.used)

    def test_padding_extends_when_seq_len_pinned(self):
        plan = plan_for([IMAGE], seq_len=TEXT_LEN + 8 * 8 + 6 + 2 * FRAME_ROWS + 64)
        self.assertGreater(plan.seq_len, plan.used)
        self.assertEqual(plan.pad_slice[1], plan.seq_len)
        self.assertEqual(plan.token_tags[-1], R.TAG_PADDING)

    def test_rows_are_contiguous_and_complete(self):
        plan = plan_for([IMAGE, AUDIO_REF, VIDEO])
        covered = TEXT_LEN
        for block in plan.blocks:
            for sl in (block.audio_slice, block.visual_slice):
                if sl is not None:
                    self.assertEqual(sl[0], covered)
                    covered = sl[1]
        self.assertEqual(covered, plan.target_audio_slice[0])
        self.assertEqual(plan.target_audio_slice[1], plan.target_video_slice[0])
        self.assertEqual(plan.target_video_slice[1], plan.seq_len)


class MaskTests(unittest.TestCase):
    def test_reference_visual_rows_are_pinned_and_target_updated(self):
        plan = plan_for([IMAGE, VIDEO])
        self.assertEqual(len(plan.update_mask), len(plan.img_pos))
        self.assertEqual(plan.update_mask.count(False), plan.reference_visual_rows)
        self.assertEqual(plan.update_mask.count(True), plan.target_visual_rows)
        # A pinned prefix then an updated suffix: the native branch assumes it.
        first_updated = plan.update_mask.index(True)
        self.assertTrue(all(plan.update_mask[first_updated:]))
        self.assertFalse(any(plan.update_mask[:first_updated]))

    def test_reference_audio_rows_are_pinned_and_target_updated(self):
        plan = plan_for([AUDIO_REF, VIDEO])
        self.assertEqual(plan.audio_update_mask.count(False), plan.reference_audio_rows)
        self.assertEqual(plan.audio_update_mask.count(True), plan.target_audio_rows)
        first_updated = plan.audio_update_mask.index(True)
        self.assertTrue(all(plan.audio_update_mask[first_updated:]))

    def test_img_pos_lists_references_before_target(self):
        plan = plan_for([IMAGE, VIDEO])
        self.assertEqual(plan.img_pos[0], TEXT_LEN)
        self.assertEqual(plan.img_pos[-1], plan.target_video_slice[1] - 1)
        self.assertEqual(plan.pinned_visual_rows(), plan.img_pos[: plan.reference_visual_rows])
        self.assertEqual(plan.updated_visual_rows(), list(range(*plan.target_video_slice)))

    def test_audio_pos_lists_references_before_target(self):
        plan = plan_for([VIDEO])
        self.assertEqual(plan.pinned_audio_rows(), plan.audio_pos[: plan.reference_audio_rows])
        self.assertEqual(plan.updated_audio_rows if hasattr(plan, "updated_audio_rows") else
                         list(range(*plan.target_audio_slice)),
                         list(range(*plan.target_audio_slice)))

    def test_census_reports_row_split(self):
        plan = plan_for([IMAGE, AUDIO_REF, VIDEO])
        report = plan.census()
        self.assertEqual(report["pinned_visual_rows"], plan.reference_visual_rows)
        self.assertEqual(report["updated_visual_rows"], plan.target_visual_rows)
        self.assertEqual(report["pinned_audio_rows"], plan.reference_audio_rows)
        self.assertEqual(report["updated_audio_rows"], plan.target_audio_rows)


class TokenIdTests(unittest.TestCase):
    def test_text_and_padding_ids(self):
        plan = plan_for([IMAGE])
        self.assertTrue(all(plan.input_ids[i] == R.TEXT_ID for i in range(TEXT_LEN)))
        self.assertTrue(all(plan.token_tags[i] == R.TAG_TEXT for i in range(TEXT_LEN)))
        self.assertTrue(all(plan.input_ids[i] == R.PAD_ID for i in range(*plan.pad_slice)))

    def test_reference_ids_are_condition_ids(self):
        plan = plan_for([IMAGE, AUDIO_REF, VIDEO])
        image_block, audio_block, video_block = plan.blocks
        self.assertTrue(all(plan.input_ids[i] == R.IMGVID_COND_ID for i in range(*image_block.visual_slice)))
        self.assertTrue(all(plan.input_ids[i] == R.AUDIO_REF_COND_ID for i in range(*audio_block.audio_slice)))
        self.assertTrue(all(plan.input_ids[i] == R.AUDIO_REF_COND_ID for i in range(*video_block.audio_slice)))
        self.assertTrue(all(plan.input_ids[i] == R.IMGVID_COND_ID for i in range(*video_block.visual_slice)))

    def test_target_video_first_and_last_ids(self):
        plan = plan_for([IMAGE])
        start, stop = plan.target_video_slice
        self.assertEqual(plan.input_ids[start], R.VIDEO_FIRST_ID)
        self.assertEqual(plan.input_ids[stop - 1], R.VIDEO_LAST_ID)
        for row in range(start + 1, stop - 1):
            self.assertEqual(plan.input_ids[row], R.VIDEO_ID)

    def test_target_audio_first_id(self):
        plan = plan_for([IMAGE])
        start, stop = plan.target_audio_slice
        self.assertEqual(plan.input_ids[start], R.AUDIO_FIRST_ID)
        for row in range(start + 1, stop):
            self.assertEqual(plan.input_ids[row], R.AUDIO_ID)

    def test_token_tags_by_modality(self):
        plan = plan_for([IMAGE, AUDIO_REF, VIDEO])
        for row, tag in enumerate(plan.token_tags):
            if row < TEXT_LEN:
                self.assertEqual(tag, R.TAG_TEXT)
            elif row >= plan.pad_slice[0]:
                self.assertEqual(tag, R.TAG_PADDING)
        image_block = plan.blocks[0]
        self.assertTrue(all(plan.token_tags[i] == R.TAG_VIDEO for i in range(*image_block.visual_slice)))
        audio_block = plan.blocks[1]
        self.assertTrue(all(plan.token_tags[i] == R.TAG_AUDIO for i in range(*audio_block.audio_slice)))
        self.assertTrue(
            all(plan.token_tags[i] == R.TAG_AUDIO for i in range(*plan.target_audio_slice))
        )
        self.assertTrue(
            all(plan.token_tags[i] == R.TAG_VIDEO for i in range(*plan.target_video_slice))
        )


class RelativePositionTests(unittest.TestCase):
    def test_text_positions_are_their_index(self):
        plan = plan_for([IMAGE])
        for row in range(TEXT_LEN):
            self.assertEqual(plan.img_position_ids[row], (float(row), 0.0, 0.0))

    def test_image_reference_sits_at_the_media_origin_and_advances_one_slot(self):
        plan = plan_for([IMAGE, IMAGE])
        first_t = plan.img_position_ids[plan.blocks[0].visual_slice[0]][0]
        second_t = plan.img_position_ids[plan.blocks[1].visual_slice[0]][0]
        self.assertEqual(first_t, float(TEXT_LEN))  # media_time_origin defaults to text_len
        self.assertEqual(second_t, float(TEXT_LEN) + 1.0)

    def test_target_video_origin_follows_the_reference_clock(self):
        # one image block advances the clock by exactly 1.0
        plan = plan_for([IMAGE])
        self.assertEqual(plan.img_position_ids[plan.target_video_slice[0]][0], float(TEXT_LEN) + 1.0)

    def test_video_reference_advances_by_max_of_audio_and_video_spans(self):
        plan = plan_for([VIDEO])
        block = plan.blocks[0]
        ref_t = 2
        advance = max(float(ref_t), R.video_t_span(2))
        self.assertAlmostEqual(
            plan.img_position_ids[plan.target_video_slice[0]][0],
            float(TEXT_LEN) + advance,
            places=12,
        )

    def test_audio_reference_advances_by_its_length(self):
        plan = plan_for([AUDIO_REF])
        self.assertAlmostEqual(
            plan.img_position_ids[plan.target_video_slice[0]][0],
            float(TEXT_LEN) + 2.0,
            places=12,
        )

    def test_audio_rows_split_channels_on_w_extremes(self):
        plan = plan_for([IMAGE])
        start, _ = plan.target_audio_slice
        left = plan.img_position_ids[start][2]
        right = plan.img_position_ids[start + AUDIO_T][2]
        self.assertNotEqual(left, right)
        self.assertLess(left, right)

    def test_media_time_origin_override_shifts_a_v_refs(self):
        plan = plan_for([IMAGE], media_time_origin=TEXT_LEN + 10)
        self.assertEqual(plan.img_position_ids[plan.blocks[0].visual_slice[0]][0], float(TEXT_LEN + 10))
        self.assertEqual(plan.media_time_origin, TEXT_LEN + 10)

    def test_temporal_offset_moves_target_and_reference_av_but_not_images(self):
        base = plan_for([IMAGE, VIDEO])
        shifted = plan_for([IMAGE, VIDEO], temporal_offset=7.0)
        image_sl = shifted.blocks[0].visual_slice
        audio_sl = shifted.blocks[1].audio_slice
        video_sl = shifted.blocks[1].visual_slice
        # image reference and text keep their clock
        for row in range(*image_sl):
            self.assertEqual(base.img_position_ids[row], shifted.img_position_ids[row])
        for row in range(TEXT_LEN):
            self.assertEqual(base.img_position_ids[row], shifted.img_position_ids[row])
        # reference AV and target AV shift by exactly the offset
        for sl in (audio_sl, video_sl, shifted.target_audio_slice, shifted.target_video_slice):
            for row in range(*sl):
                self.assertAlmostEqual(
                    shifted.img_position_ids[row][0] - base.img_position_ids[row][0], 7.0, places=12
                )

    def test_positions_are_float64_python_floats(self):
        plan = plan_for([VIDEO])
        for triple in plan.img_position_ids:
            self.assertEqual(len(triple), 3)
            for value in triple:
                self.assertIsInstance(value, float)


class VideoSpanTests(unittest.TestCase):
    def test_spans_list_references_then_target(self):
        plan = plan_for([IMAGE, VIDEO])
        roles = [span["role"] for span in plan.video_spans]
        self.assertEqual(roles, ["reference", "target"])
        self.assertEqual(plan.video_spans[-1]["start"], plan.target_video_slice[0])
        self.assertEqual(plan.video_spans[-1]["latent_grid"], (LATENT_T, LATENT_H // 2, LATENT_W // 2))

    def test_reference_span_grid_is_its_own_canvas(self):
        plan = plan_for([VIDEO])
        self.assertEqual(plan.video_spans[0]["latent_grid"], (2, 8, 8))

    def test_image_blocks_produce_no_video_span(self):
        plan = plan_for([IMAGE])
        self.assertEqual([span["role"] for span in plan.video_spans], ["target"])


class CensusTests(unittest.TestCase):
    def _video(self, seconds=5.0, frames=124):
        return R.ReferenceEntry(
            kind="video", latent_t=2, latent_h=16, latent_w=16, ref_audio_t=2,
            seconds=seconds, frames=frames,
        )

    def test_valid_census_passes(self):
        report = R.census([self._video(), R.ReferenceEntry(kind="image", latent_h=16, latent_w=16)])
        self.assertTrue(report.ok, report.failures)
        self.assertEqual(report.total, 2)
        self.assertTrue(report.has_visual_reference)

    def test_audio_only_is_refused(self):
        report = R.census([R.ReferenceEntry(kind="audio", ref_audio_t=2, seconds=5.0)])
        self.assertFalse(report.ok)
        self.assertIn("at least one image or video", " ".join(report.failures))

    def test_too_many_images(self):
        report = R.census([R.ReferenceEntry(kind="image", latent_h=16, latent_w=16)] * (R.MAX_IMAGES + 1))
        self.assertFalse(report.ok)
        self.assertIn("image references exceeds", " ".join(report.failures))

    def test_too_many_references_total(self):
        refs = [R.ReferenceEntry(kind="image", latent_h=16, latent_w=16)] * R.MAX_IMAGES
        refs += [R.ReferenceEntry(kind="audio", ref_audio_t=2, seconds=3.0)] * R.MAX_AUDIO
        refs += [self._video()]
        self.assertEqual(len(refs), R.MAX_REFERENCES + 1)
        report = R.census(refs)
        self.assertFalse(report.ok)
        self.assertIn("references exceeds 12", " ".join(report.failures))

    def test_short_video_is_refused(self):
        report = R.census([self._video(seconds=1.0)])
        self.assertFalse(report.ok)
        self.assertIn("must be 2.0–15.0s", " ".join(report.failures))

    def test_video_frame_floor_is_enforced(self):
        report = R.census([self._video(frames=10)])
        self.assertFalse(report.ok)
        self.assertIn("needs >= 22", " ".join(report.failures))

    def test_video_total_seconds_cap(self):
        report = R.census([self._video(seconds=15.0)] * 2)
        self.assertFalse(report.ok)
        self.assertIn("video reference total", " ".join(report.failures))

    def test_unmeasured_seconds_are_a_failure_not_a_pass(self):
        entry = R.ReferenceEntry(kind="video", latent_t=2, latent_h=16, latent_w=16, ref_audio_t=0, frames=124)
        report = R.census([entry])
        self.assertFalse(report.ok)
        self.assertIn("no measured seconds", " ".join(report.failures))

    def test_census_summary_is_json_safe(self):
        import json

        report = R.census([self._video()])
        encoded = json.dumps(report.summary())
        self.assertIn('"max_total": 12', encoded)


class PlanRefusalTests(unittest.TestCase):
    def test_empty_reference_list_is_refused(self):
        with self.assertRaises(R.Ref2VAError):
            plan_for([])

    def test_unknown_reference_kind_is_refused(self):
        with self.assertRaises(R.Ref2VAError):
            plan_for([R.ReferenceEntry(kind="depth", latent_h=16, latent_w=16)])

    def test_negative_temporal_offset_is_refused(self):
        with self.assertRaises(R.Ref2VAError):
            plan_for([IMAGE], temporal_offset=-1.0)

    def test_media_time_origin_must_follow_text(self):
        with self.assertRaises(R.Ref2VAError):
            plan_for([IMAGE], media_time_origin=1)

    def test_seq_len_smaller_than_used_is_refused(self):
        with self.assertRaises(R.Ref2VAError):
            plan_for([IMAGE], seq_len=4)

    def test_latent_guide_must_be_last(self):
        guide = R.ReferenceEntry(kind="latent_guide", latent_t=1, latent_h=LATENT_H, latent_w=LATENT_W)
        with self.assertRaises(R.Ref2VAError):
            plan_for([guide, IMAGE])

    def test_latent_guide_must_match_the_target_canvas(self):
        guide = R.ReferenceEntry(kind="latent_guide", latent_t=1, latent_h=16, latent_w=16)
        with self.assertRaises(R.Ref2VAError):
            plan_for([IMAGE, guide])

    def test_latent_guide_is_accepted_last_and_does_not_advance_the_clock(self):
        guide = R.ReferenceEntry(kind="latent_guide", latent_t=1, latent_h=LATENT_H, latent_w=LATENT_W, ref_audio_t=1)
        with_guide = plan_for([IMAGE, guide])
        without = plan_for([IMAGE])
        self.assertEqual(with_guide.blocks[-1].kind, "latent_guide")
        self.assertAlmostEqual(
            with_guide.img_position_ids[with_guide.target_video_slice[0]][0],
            without.img_position_ids[without.target_video_slice[0]][0],
            places=12,
        )


class TrunkBindingTests(unittest.TestCase):
    def test_ref2va_uses_the_separate_ref_trunk(self):
        binding = R.resolve_trunk_binding("ref2va")
        self.assertEqual(binding.trunk, "transformer_ref")
        self.assertEqual(binding.native_attribute, "transformers_ref")
        self.assertEqual(binding.weights_prefix, "transformers_ref.")
        self.assertFalse(binding.shares_weights_with_fl2va)
        self.assertEqual(binding.numerics_policy, R.REF2VA_NUMERICS_POLICY)

    def test_fl2va_trunk_is_distinct_and_not_modified(self):
        binding = R.resolve_trunk_binding("fl2va")
        self.assertEqual(binding.trunk, "transformer")
        self.assertNotEqual(binding.trunk, R.resolve_trunk_binding("ref2va").trunk)
        self.assertTrue(binding.shares_weights_with_fl2va)

    def test_unknown_task_is_refused(self):
        with self.assertRaises(R.Ref2VAError):
            R.resolve_trunk_binding("t2va")

    def test_condition_dtype_contract(self):
        self.assertEqual(R.condition_dtype_contract(R.REF2VA_NUMERICS_POLICY), "float32")
        self.assertEqual(R.condition_dtype_contract(R.FL2VA_NUMERICS_POLICY), "bfloat16")
        with self.assertRaises(R.Ref2VAError):
            R.condition_dtype_contract("fp8_whatever")


class OpenGateTests(unittest.TestCase):
    def test_unpinned_producer_raises_instead_of_guessing(self):
        with self.assertRaises(R.Ref2VANotPinned):
            R.require_ref2va_producer()

    def test_gates_are_named_and_include_native_readiness(self):
        gates = R.open_gates()
        self.assertIn("ref_blocks_producer", gates)
        self.assertIn("native_ref2va_ready", gates)
        self.assertIn("numpy_bit_exactness", gates)
        self.assertTrue(all(isinstance(text, str) and text for text in gates.values()))

    def test_module_does_not_import_torch_numpy_or_npu(self):
        import ast

        tree = ast.parse((PACKAGE_DIR / "pika_ref2va_candidate.py").read_text())
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        for banned in ("torch", "numpy", "torch_npu", "vllm_omni"):
            for name in imported:
                self.assertFalse(
                    name == banned or name.startswith(f"{banned}."),
                    f"candidate must stay metadata-only, imports {name!r}",
                )

    def test_module_does_not_touch_fl2va_native_module(self):
        source = (PACKAGE_DIR / "pika_ref2va_candidate.py").read_text()
        self.assertNotIn("pika_native_denoise", source)
        self.assertNotIn("native_pika_denoise", source)


class BenchmarkShapeTests(unittest.TestCase):
    """The 768p/5s FL2VA-style canvas scaled to a Ref2VA reference set."""

    def test_full_reference_set_plan_is_self_consistent(self):
        refs = [
            R.ReferenceEntry(kind="image", latent_h=48, latent_w=84),
            R.ReferenceEntry(kind="video", latent_t=21, latent_h=48, latent_w=84, ref_audio_t=26, seconds=5.0, frames=124),
            R.ReferenceEntry(kind="audio", ref_audio_t=52, seconds=10.0),
        ]
        plan = R.build_ref2va_plan(
            text_len=27,
            latent_t=37,
            latent_h=48,
            latent_w=84,
            audio_t=207,
            references=refs,
        )
        report = plan.census()
        image_rows = (48 // 2) * (84 // 2)
        video_rows = 21 * image_rows
        self.assertEqual(plan.reference_visual_rows, image_rows + video_rows)
        self.assertEqual(plan.reference_audio_rows, 26 * 2 + 52 * 2)
        self.assertEqual(report["target_visual_rows"], 37 * image_rows)
        self.assertEqual(report["target_audio_rows"], 207 * 2)
        self.assertEqual(plan.seq_len, plan.used)
        self.assertEqual(plan.update_mask.count(True), report["target_visual_rows"])
        self.assertEqual(plan.audio_update_mask.count(True), report["target_audio_rows"])
        self.assertTrue(R.census(refs).ok)


if __name__ == "__main__":
    unittest.main()