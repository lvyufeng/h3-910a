"""Exercise the isolated Larry comparison with synthetic CPU decoders only."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

if __package__:
    from . import larry_audio_vae_comparison as c
else:
    import larry_audio_vae_comparison as c

try:
    import torch
except ImportError:
    torch = None


class FixedAudioContractTests(unittest.TestCase):
    def test_fixture_reference_is_exact_independent_widening_and_keeps_signed_zero(self):
        half, wide = c.fixtures()
        self.assertEqual((len(half), len(wide)), (26496, 52992))
        self.assertEqual(struct.unpack_from("<2H", half), (0, 0x8000))
        self.assertEqual(struct.unpack_from("<2I", wide), (0, 0x80000000))
        self.assertEqual(hashlib.sha256(wide).hexdigest(),
                         "bed592cef7e3301be282c0fce1d087b0f8d5db18c8d4fa7236453a4885818c59")
        self.assertEqual(list(struct.iter_unpack("<e", half)), list(struct.iter_unpack("<f", wide)))

    def test_changed_half_bytes_are_not_a_reference(self):
        half, _ = c.fixtures()
        with patch.object(c.projection, "fixture_half_bytes", return_value=b"\0" * len(half)):
            with self.assertRaisesRegex(ValueError, "fixture differs"):
                c.fixtures()

    def test_geometry_from_byte_pinned_32khz_dac_not_16khz(self):
        root = Path(__file__).resolve().parents[3]
        raw = (root / "diagnostics/round137/native_sources/dac_audio_vae.py").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "ec04939602d4710d039e83f558a7572547669652f7fa967e3de0a3b6c48cfd48")
        node, = [n for n in ast.walk(ast.parse(raw)) if isinstance(n, ast.If)
                 and ast.unparse(n.test) == "sample_rate == 32000"]
        # Only the geometry knobs are literals: num_mels and width come
        # from the constructor, so never evaluate the whole config as code.
        cfg = node.body[0].value
        config = {key.value: ast.literal_eval(value)
                  for key, value in zip(cfg.keys, cfg.values, strict=True)
                  if key.value in {"upsample_rates", "upsample_kernel_sizes", "use_tanh_at_final"}}
        self.assertEqual(tuple(config["upsample_rates"]), c.UPSAMPLE_STRIDES)
        length = c.LATENT_SHAPE[-1]
        for stride, kernel in zip(c.UPSAMPLE_STRIDES, config["upsample_kernel_sizes"], strict=True):
            length = (length - 1) * stride - 2 * ((kernel - stride) // 2) + kernel
        self.assertEqual((1, 2, length), c.WAVEFORM_SHAPE)
        self.assertEqual(length, 165_600)
        self.assertIs(config["use_tanh_at_final"], False)

    def test_plan_cannot_masquerade_as_publisher_or_precision_acceptance(self):
        plan = c.describe()
        self.assertEqual(plan["waveform_shape"], (1, 2, 165_600))
        self.assertEqual(plan["sample_rate"], 32_000)
        self.assertIs(plan["native_reference_is_publisher_decoder"], False)
        self.assertIs(plan["synthetic_not_a_real_terminal_latent"], True)
        self.assertIs(plan["precision_accepted"], False)
        self.assertNotIn("trials", plan)
        json.dumps(plan, allow_nan=False)


@unittest.skipIf(torch is None, "requires the already staged CPU torch")
class CpuComparisonTests(unittest.TestCase):
    class SyntheticVae:
        sample_rate = 32_000

        def __init__(self, alter=None):
            self.inputs = []
            self.alter = alter

        def decode_latent(self, z):
            self.inputs.append(z)
            self.assert_fp32_inference(z)
            # Deliberately not a DAC/BigVGAN: two distinct values expand into
            # the exact raw waveform shape so the receipt sees real F32 words.
            wave = z[:, 0, 2].view(1, 2, 1).expand(c.WAVEFORM_SHAPE).clone()
            return wave if self.alter is None else self.alter(len(self.inputs), z, wave)

        @staticmethod
        def assert_fp32_inference(z):
            if z.dtype != torch.float32 or not torch.is_inference_mode_enabled():
                raise AssertionError("the unchanged decoder must only see inference-mode FP32")

    def setUp(self):
        self.device = torch.device("cpu")
        self.events = []
        self.report = {}

    def run_case(self, vae, **kwargs):
        options = dict(torch=torch, device=self.device, require_math=lambda: False, input_format=lambda _: 2,
                       synchronize=lambda: self.events.append("sync"), reset_peak=lambda: self.events.append("reset"),
                       read_peak=lambda: (5312, 8192), report=self.report)
        return c.run_comparison(vae, **(options | kwargs))

    def test_exact_lanes_complete_without_accepting_precision_and_export_only_summaries(self):
        vae = self.SyntheticVae()
        report = self.run_case(vae)
        self.assertIs(report, self.report)
        self.assertEqual([(r["name"], r["route"]) for r in report["trials"]], list(c.LANES))
        self.assertEqual(self.events.count("reset"), 4)
        self.assertIs(vae.inputs[0], vae.inputs[3])
        self.assertIsNot(vae.inputs[0], vae.inputs[1])
        self.assertIsNot(vae.inputs[1], vae.inputs[2])
        self.assertIs(report["structure_passed"], True)
        self.assertIs(report["strict_repeat_passed"], True)
        self.assertIs(report["exact_against_native_reference"], True)
        self.assertEqual(report["disposition"], "strict_match_on_synthetic_fixture")
        self.assertIs(report["precision_accepted"], False)
        self.assertEqual(len(report["same_route"]), 2)
        self.assertEqual(len(report["cross_route"]), 4)
        self.assertTrue(all(r["words"] == 331200 and r["word_mismatches"] == 0
                            for r in report["same_route"] + report["cross_route"]))
        self.assertEqual([r["first_decode_in_process"] for r in report["trials"]], [True, False, False, False])
        for row in report["trials"]:
            self.assertIs(row["actual_npu_amp_before_decode"], False)  # CPU flag stub, not an NPU result.
            self.assertIs(row["actual_npu_amp_after_decode"], False)
            self.assertIs(row["input_unchanged"], True)
            self.assertEqual(row["input_layout"], {"stride": (6624, 207, 1), "storage_format": 2})
            self.assertEqual(row["process_allocator_peak"], {"allocated_bytes": 5312, "reserved_bytes": 8192})
        self.assertEqual([r["widen_and_sync_wall_s"] is None for r in report["trials"]], [True, False, False, True])
        json.dumps(report, allow_nan=False)

    def test_within_route_drift_is_not_a_tolerance_or_an_attribution(self):
        def swap(call, _z, wave):
            wave[0, 1, -1] = call
            return wave
        report = self.run_case(self.SyntheticVae(swap))
        self.assertIs(report["structure_passed"], True)
        self.assertIs(report["strict_repeat_passed"], False)
        self.assertEqual([r["word_mismatches"] for r in report["same_route"]], [1, 1])
        self.assertEqual(report["disposition"], "not_repeatable_no_attribution")
        self.assertIs(report["precision_accepted"], False)

    def test_repeatable_cross_route_signed_zero_difference_is_not_accepted(self):
        def zeros(call, _z, wave):
            wave[0, 0, 0] = -0.0 if call in (2, 3) else 0.0
            return wave
        report = self.run_case(self.SyntheticVae(zeros))
        self.assertIs(report["strict_repeat_passed"], True)
        self.assertIs(report["exact_against_native_reference"], False)
        self.assertEqual([r["word_mismatches"] for r in report["cross_route"]], [1] * 4)
        self.assertEqual([r["max_abs"] for r in report["cross_route"]], [0.0] * 4)
        self.assertEqual(report["disposition"], "cross_route_difference_no_precision_acceptance")
        self.assertIs(report["precision_accepted"], False)

    def test_wrong_rate_or_ambiguous_amp_never_enters_decoder(self):
        vae = self.SyntheticVae()
        vae.sample_rate = 44100
        with self.assertRaisesRegex(ValueError, "sample rate"):
            self.run_case(vae)
        vae.sample_rate = 32000
        for value in (None, True, 0):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "AMP"):
                self.run_case(vae, require_math=lambda: value, report={})
        self.assertEqual(vae.inputs, [])

    def test_post_decode_amp_change_is_not_completed(self):
        vae = self.SyntheticVae()
        with self.assertRaisesRegex(ValueError, "AMP"):
            self.run_case(vae, require_math=lambda: bool(vae.inputs))
        self.assertEqual(len(vae.inputs), 1)
        self.assertEqual(self.report["trials"][0]["status"], "output_gate")
        self.assertNotIn("output_sha256", self.report["trials"][0])

    def test_distinct_dense_storage_format_for_cast_is_not_repaired(self):
        vae = self.SyntheticVae()
        formats = iter((2, 2, 2, 2, 2, 0))
        with self.assertRaisesRegex(ValueError, "layout differ"):
            self.run_case(vae, input_format=lambda _: next(formats))
        self.assertEqual(len(vae.inputs), 1)
        self.assertEqual(self.report["trials"][1]["status"], "input_gate")
        self.assertFalse(self.report["structure_passed"])

    def test_truncation_wrong_dtype_noncontiguous_and_nonfinite_rejected(self):
        def nonfinite(_i, _z, wave):
            wave[0, 1, -1] = float("nan")
            return wave
        cases = ((lambda _i, _z, w: w[..., :-1], "shape"),
                 (lambda _i, _z, w: w.half(), "dtype"),
                 (lambda _i, _z, w: w[..., :1].expand_as(w), "layout"),
                 (nonfinite, "finite"))
        for alter, reason in cases:
            with self.subTest(reason=reason):
                receipt = {}
                with self.assertRaisesRegex(ValueError, reason):
                    self.run_case(self.SyntheticVae(alter), report=receipt)
                self.assertEqual(len(receipt["trials"]), 1)
                self.assertEqual(receipt["trials"][0]["status"], "output_gate")
                self.assertIs(receipt["comparison_complete"], False)
                self.assertIsNone(receipt["exact_against_native_reference"])

    def test_live_input_mutation_fails_before_presenting_valid_waveform(self):
        def mutate(_i, z, wave):
            z[0, 0, 0] = 1.0
            return wave
        with self.assertRaisesRegex(ValueError, "mutated"):
            self.run_case(self.SyntheticVae(mutate))
        self.assertFalse(self.report["structure_passed"])
        self.assertNotIn("output_sha256", self.report["trials"][0])

    def test_partial_synchronous_failure_keeps_completed_row_and_no_result_claim(self):
        def fail(call, _z, wave):
            if call == 2:
                raise RuntimeError("synthetic failure")
            return wave
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            self.run_case(self.SyntheticVae(fail))
        self.assertEqual([r["status"] for r in self.report["trials"]], ["completed_and_synchronized", "decoding"])
        self.assertNotIn("cross_route", self.report)
        self.assertIs(self.report["precision_accepted"], False)
        with self.assertRaisesRegex(ValueError, "fresh comparison"):
            self.run_case(self.SyntheticVae())


if __name__ == "__main__":
    unittest.main()
