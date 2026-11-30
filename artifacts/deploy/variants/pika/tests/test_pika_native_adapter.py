"""Tests for the native vLLM-Omni packed-forward adapter.

No torch here, so the callback's torch path is not executed. What *is* tested is
the part that has to be right before it may touch an NPU: the row algebra, the
native keyword contract, and every fail-closed boundary.
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import pika_geometry as G  # noqa: E402
import pika_native_adapter as A  # noqa: E402
import pika_packing as P  # noqa: E402

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


def _layout(*, tags=8, frames=4, lh=6, lw=8, audio=5, anchors=("first",)):
    return P.build_packed_sequence(
        [1] * tags, num_latent_frames=frames, latent_height=lh, latent_width=lw,
        num_audio_latents=audio, keyframe_anchors=anchors,
    )


class GeometryFitTests(unittest.TestCase):
    def test_reproduces_the_lead_verified_latent_shape(self):
        # The run reported as verified on CPU torch: [1, 37, 24, 30, 54].
        height, width = G.resolve_canvas_size(16, 9, short_edge=480)
        self.assertEqual((height, width), (480, 864))
        geo = G.resolve_request_geometry(
            num_frames=124, num_text_tokens=2043, height=height, width=width
        )
        self.assertEqual(geo["num_latent_frames"], 37)
        self.assertEqual((geo["latent_height"], geo["latent_width"]), (30, 54))
        self.assertEqual(geo["rows_per_frame"], 15 * 27)

    def test_row_widths_match_the_native_buffers(self):
        self.assertEqual(A.VIDEO_ROW_WIDTH, G.VIDEO_LATENT_CHANNELS * G.PATCH_SIZE[0] * G.PATCH_SIZE[1] * G.PATCH_SIZE[2])
        self.assertEqual(A.VIDEO_ROW_WIDTH, 96)
        self.assertEqual(A.AUDIO_ROW_WIDTH, G.AUDIO_LATENT_CHANNELS)
        self.assertEqual(A.AUDIO_ROW_WIDTH, 32)


class NativePlanTests(unittest.TestCase):
    def test_partitions_cover_the_sequence_exactly(self):
        plan = A.plan_native_request(_layout(), video_timestep=0.67, audio_timestep=0.89,
                                     condition_video_timestep=0.999)
        covered = sorted(plan.text_indices + plan.video_indices + plan.audio_indices)
        self.assertEqual(covered, list(range(plan.seq_len)))
        self.assertEqual(plan.seq_len, plan.text_len + plan.num_video_rows + plan.num_audio_rows)

    def test_condition_rows_precede_target_rows_in_img_pos(self):
        layout = _layout()
        plan = A.plan_native_request(layout, video_timestep=0.5, audio_timestep=0.5,
                                     condition_video_timestep=0.999)
        # The native forward gathers at img_pos then masks, so condition rows must
        # be the prefix of that vector.
        self.assertEqual(plan.video_indices[: plan.condition_video_rows],
                         list(layout.video_indices[: layout.num_condition_video_rows]))
        mask = plan.update_mask()
        self.assertEqual(mask[: plan.condition_video_rows], [False] * plan.condition_video_rows)
        self.assertTrue(all(mask[plan.condition_video_rows:]))

    def test_video_row_start_is_the_pre_video_prefix(self):
        plan = A.plan_native_request(_layout(), video_timestep=0.5, audio_timestep=0.5,
                                     condition_video_timestep=0.999)
        self.assertEqual(plan.video_row_start, plan.text_len + plan.condition_video_rows + plan.num_audio_rows)
        self.assertEqual(plan.video_row_start, plan.video_indices[plan.condition_video_rows])

    def test_inverse_indices_and_unique_timesteps_agree(self):
        plan = A.plan_native_request(_layout(), video_timestep=0.6, audio_timestep=0.3,
                                     condition_video_timestep=0.999)
        self.assertEqual(plan.unique_timesteps, sorted(plan.unique_timesteps))
        for index in plan.inverse_indices:
            self.assertLess(index, len(plan.unique_timesteps))
        # Text rows inherit the video clean time.
        text_value = plan.unique_timesteps[plan.inverse_indices[plan.text_indices[0]]]
        video_value = plan.unique_timesteps[plan.inverse_indices[plan.video_indices[-1]]]
        self.assertAlmostEqual(text_value, video_value, places=6)

    def test_anchor_floor_is_applied_once(self):
        # Late enough that t_video alone would exceed the floor.
        plan = A.plan_native_request(_layout(), video_timestep=0.9995, audio_timestep=0.5,
                                     condition_video_timestep=max(0.9995, A.G.KEYFRAME_NOISE_AUG))
        cond = plan.unique_timesteps[plan.inverse_indices[plan.video_indices[0]]]
        self.assertAlmostEqual(cond, 0.9995, places=6)

    def test_target_row_count_must_match_the_latent_grid(self):
        layout = _layout()
        plan = A.plan_native_request(layout, video_timestep=0.5, audio_timestep=0.5,
                                     condition_video_timestep=0.999)
        self.assertEqual(
            plan.target_video_rows,
            plan.latent_grid[0] * (plan.latent_grid[1] // 2) * (plan.latent_grid[2] // 2),
        )

    def test_validate_rejects_incomplete_coverage(self):
        plan = A.plan_native_request(_layout(), video_timestep=0.5, audio_timestep=0.5,
                                     condition_video_timestep=0.999)
        plan.audio_indices = plan.audio_indices[:-1]
        with self.assertRaises(A.NativeAdapterError):
            plan.validate()

    def test_validate_rejects_inverse_index_overflow(self):
        plan = A.plan_native_request(_layout(), video_timestep=0.5, audio_timestep=0.5,
                                     condition_video_timestep=0.999)
        plan.inverse_indices[0] = 99
        with self.assertRaises(A.NativeAdapterError):
            plan.validate()


class NativeContractTests(unittest.TestCase):
    def test_emitted_kwargs_are_a_subset_of_the_native_contract(self):
        self.assertTrue(A.NATIVE_EMITTED_KWARGS <= A.NATIVE_SUPPORTED_KWARGS)
        # Every emitted key must appear in the documented table.
        documented = {row["kwarg"] for row in A.native_contract_table()}
        self.assertTrue(A.NATIVE_EMITTED_KWARGS <= documented)

    def test_table_covers_all_eighteen_native_kwargs(self):
        table = A.native_contract_table()
        self.assertEqual(len(table), 18)
        self.assertEqual({row["kwarg"] for row in table}, set(A.NATIVE_SUPPORTED_KWARGS))

    def test_optional_native_kwargs_are_deliberately_omitted(self):
        optional = A.NATIVE_SUPPORTED_KWARGS - A.NATIVE_EMITTED_KWARGS
        self.assertEqual(optional, {"rope_table", "update_audio_mask"})

    def test_scatter_semantics_are_documented(self):
        described = A.NATIVE_SUPPORTED_KWARGS
        self.assertIn("img_pos_info", described)
        self.assertIn("img_pos_for_infer_output_info", described)
        table = {row["kwarg"]: row for row in A.native_contract_table()}
        self.assertIn("scattered", table["x"]["source"])
        self.assertIn("scattered", table["audio_x"]["source"])

    def test_no_fabricated_predictions(self):
        tree = ast.parse((PACKAGE_DIR / "pika_native_adapter.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NativeOmniPackedCallback")
        model_calls = [
            n for n in ast.walk(cls)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "model"
        ]
        self.assertEqual(len(model_calls), 1)
        self.assertEqual(ast.unparse(model_calls[0].func), "self.model")


class FailClosedTests(unittest.TestCase):
    def test_callback_refuses_without_torch(self):
        from unittest.mock import patch

        with patch.dict(sys.modules, {'torch': None}), self.assertRaises(A.NativeAdapterError) as raised:
            A.NativeOmniPackedCallback(lambda **_: (None, None), layout=_layout(),
                                       prompt_embeds=_FakeEmbeddings(8))
        self.assertIn("torch", str(raised.exception).lower())

    def test_callback_refuses_missing_condition_rows(self):
        with self.assertRaises(A.NativeAdapterError) as raised:
            A.NativeOmniPackedCallback(
                lambda **_: (None, None), layout=_layout(), prompt_embeds=_FakeEmbeddings(8),
                torch_module=_FakeTorch(),
            )
        self.assertIn("condition video rows", str(raised.exception))

    def test_callback_refuses_prompt_row_mismatch(self):
        with self.assertRaises(A.NativeAdapterError):
            A.NativeOmniPackedCallback(
                lambda **_: (None, None), layout=_layout(), prompt_embeds=_FakeEmbeddings(7),
                torch_module=_FakeTorch(),
            )

    def test_plan_emitting_unknown_kwarg_is_impossible(self):
        # Guards the handoff against someone adding a diffusers-style key later.
        for forbidden in ("hidden_states", "audio_hidden_states", "encoder_hidden_states",
                          "timestep", "timestep_indices", "position_ids", "video_indices"):
            self.assertNotIn(forbidden, A.NATIVE_SUPPORTED_KWARGS)

    def test_ref2va_fails_closed_with_exact_reasons(self):
        with self.assertRaises(A.Ref2VANotWired) as raised:
            A.require_ref2va_support("ref2va")
        message = str(raised.exception)
        for expected in ("build_ref2va_packed_sequence", "transformer_ref", "fp32_conditioning_v1",
                         "audio_update_mask", "G2"):
            self.assertIn(expected, message)

    def test_fl2va_is_not_blocked_by_the_ref2va_guard(self):
        A.require_ref2va_support("fl2va")  # must not raise

    def test_missing_protocol_names_the_real_blockers(self):
        missing = " ".join(A.missing_protocol()).lower()
        for expected in ("torch", "vllm_omni", "weights", "adapter", "encoder", "tp2"):
            self.assertIn(expected, missing)


class _FakeTorch:
    float32 = "f32"
    float64 = "f64"
    long = "long"
    bool = "bool"
    int32 = "int32"


class _FakeEmbeddings:
    """Minimal stand-in used only to reach the constructor's validation."""

    def __init__(self, rows):
        self.shape = (rows, 5120)
        self.device = "cpu"


if __name__ == "__main__":
    unittest.main(verbosity=2)

class NativePackedIngestionTests(unittest.TestCase):
    """The native emitter's dict is authoritative; the port is only a fallback."""

    def _native_packed_from_layout(self, layout):
        return {
            "seq_len": layout.sequence_length,
            "img_pos": layout.video_indices,
            "audio_pos": layout.audio_indices,
            "text_pos": layout.text_indices,
            "update_mask": [False] * layout.num_condition_video_rows
            + [True] * (len(layout.video_indices) - layout.num_condition_video_rows),
            "cu_seqlens": [0, layout.sequence_length],
            "img_position_ids": [[t, h, w] for t, h, w in layout.position_ids],
            "token_tags": layout.token_tags,
            "latent_grid": [
                layout.geometry["num_latent_frames"],
                layout.geometry["latent_height"],
                layout.geometry["latent_width"],
            ],
        }

    def test_ingests_a_native_packed_dict_and_agrees_with_the_port(self):
        layout = _layout()
        ported = A.plan_native_request(layout, video_timestep=0.6, audio_timestep=0.3,
                                       condition_video_timestep=0.999)
        native = A.plan_from_native_packed(
            self._native_packed_from_layout(layout),
            unique_timesteps=ported.unique_timesteps,
            inverse_indices=ported.inverse_indices,
        )
        report = A.compare_ported_and_native_plan(ported, native)
        self.assertTrue(report["order_agrees"], report)
        self.assertEqual(native.condition_video_rows, ported.condition_video_rows)
        self.assertEqual(native.video_row_start, ported.video_row_start)

    def test_detects_an_order_mismatch_instead_of_assuming_equality(self):
        layout = _layout()
        packed = self._native_packed_from_layout(layout)
        # Native places audio before video; simulate a different native order.
        packed["img_pos"] = list(packed["img_pos"])
        packed["audio_pos"] = list(packed["audio_pos"])
        ported = A.plan_native_request(layout, video_timestep=0.5, audio_timestep=0.5,
                                       condition_video_timestep=0.999)
        native = A.plan_from_native_packed(packed, unique_timesteps=ported.unique_timesteps,
                                           inverse_indices=ported.inverse_indices)
        native.video_indices = native.video_indices[::-1]
        report = A.compare_ported_and_native_plan(ported, native)
        self.assertFalse(report["order_agrees"])
        self.assertIn("native packed dict", report["advice"])

    def test_missing_keys_are_reported(self):
        with self.assertRaises(A.NativeAdapterError) as raised:
            A.plan_from_native_packed({"seq_len": 10}, unique_timesteps=[0.5], inverse_indices=[0] * 10)
        self.assertIn("missing", str(raised.exception))

    def test_latent_grid_can_come_from_video_spans(self):
        layout = _layout()
        packed = self._native_packed_from_layout(layout)
        packed.pop("latent_grid")
        packed["video_spans"] = [
            {"start": layout.text_indices[-1] + 1, "latent_grid": [1, 6, 8], "role": "condition"},
            {"start": layout.video_indices[-1], "latent_grid": [4, 6, 8], "role": "target"},
        ]
        ported = A.plan_native_request(layout, video_timestep=0.5, audio_timestep=0.5,
                                       condition_video_timestep=0.999)
        native = A.plan_from_native_packed(packed, unique_timesteps=ported.unique_timesteps,
                                           inverse_indices=ported.inverse_indices)
        self.assertEqual(native.latent_grid, (4, 6, 8))
