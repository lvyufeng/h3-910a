"""Real-array tests for the Pika tensor runtime (NumPy backend, no torch needed).

These execute the actual six-step algorithm on real float32/float16 ndarrays:
seeding topology, draw order and count, FP32 noise, single cast, and the
terminal-clean-prediction rule. They do **not** claim torch RNG equality.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import pika_contract as contract  # noqa: E402
import pika_scheduler as scheduler  # noqa: E402
import pika_tensor_runtime as runtime  # noqa: E402

np = runtime.__dict__.get("np")  # intentionally absent; imported lazily below
try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

VIDEO_SHAPE = (1, 3, 2, 2, 2)
AUDIO_SHAPE = (1, 5, 4)


def backend() -> runtime.NumpyBackend:
    return runtime.NumpyBackend()


def dependent_generator(scale: float = 0.5):
    """Prediction that depends on its input, so the noise stream actually matters."""

    def generator_fn(**kwargs):
        video = kwargs["noisy_image_or_video"]
        audio = kwargs["noisy_audio"]
        return (video * _np.float32(scale), audio * _np.float32(scale))

    return generator_fn


def constant_generator(value: float = 0.25):
    """Generator returning a constant so x0 conversion is checkable by hand."""

    def generator_fn(**kwargs):
        return (
            _np.full(VIDEO_SHAPE, value, dtype=_np.float32),
            _np.full(AUDIO_SHAPE, value, dtype=_np.float32),
        )

    return generator_fn


@unittest.skipIf(_np is None, "numpy unavailable; tensor tests need a real array backend")
class SeedingTopologyTests(unittest.TestCase):
    def test_initial_noise_shapes_and_dtype(self):
        b = backend()
        video, audio = runtime.make_initial_noise(b, video_shape=VIDEO_SHAPE, audio_shape=AUDIO_SHAPE, seed=42)
        self.assertEqual(tuple(video.shape), VIDEO_SHAPE)
        self.assertEqual(tuple(audio.shape), AUDIO_SHAPE)
        # Noise is FP32 by contract, independent of the latent dtype.
        self.assertEqual(video.dtype, _np.float32)
        self.assertEqual(audio.dtype, _np.float32)

    def test_same_seed_reproduces_identical_noise(self):
        b = backend()
        a = runtime.make_initial_noise(b, video_shape=VIDEO_SHAPE, audio_shape=AUDIO_SHAPE, seed=7)
        c = runtime.make_initial_noise(b, video_shape=VIDEO_SHAPE, audio_shape=AUDIO_SHAPE, seed=7)
        self.assertTrue(_np.array_equal(a[0], c[0]))
        self.assertTrue(_np.array_equal(a[1], c[1]))

    def test_different_seed_changes_noise(self):
        b = backend()
        a = runtime.make_initial_noise(b, video_shape=VIDEO_SHAPE, audio_shape=AUDIO_SHAPE, seed=7)
        c = runtime.make_initial_noise(b, video_shape=VIDEO_SHAPE, audio_shape=AUDIO_SHAPE, seed=8)
        self.assertFalse(_np.array_equal(a[0], c[0]))

    def test_audio_is_drawn_after_video_from_the_same_stream(self):
        # Upstream draws video then audio from ONE generator. If audio were drawn
        # from a fresh generator it would equal the first draw of the video shape
        # prefix; instead it must be a continuation.
        b = backend()
        generator = b.generator(11)
        video = b.randn(VIDEO_SHAPE, generator)
        audio = b.randn(AUDIO_SHAPE, generator)
        fresh = b.generator(11)
        video_again = b.randn(VIDEO_SHAPE, fresh)
        # First draw of a fresh same-seed stream == the video draw (that is the
        # reproducibility property), and the second sequential draw must differ
        # from that first draw — i.e. audio really is a continuation.
        first_draw = b.randn(AUDIO_SHAPE, b.generator(11))
        self.assertTrue(_np.array_equal(video, video_again))
        self.assertFalse(_np.array_equal(audio, first_draw))

    def test_renoise_generator_is_seed_plus_one_and_independent(self):
        b = backend()
        seeded_same = b.generator(21)
        seeded_plus_one = b.generator(22)
        self.assertFalse(_np.array_equal(b.randn((8,), seeded_same), b.randn((8,), seeded_plus_one)))
        # make_renoise_generator must use seed+1, not seed.
        g = runtime.make_renoise_generator(b, 21)
        expected = b.generator(22)
        self.assertTrue(_np.array_equal(b.randn((4,), g), b.randn((4,), expected)))

    def test_offset_constants_are_pinned(self):
        self.assertEqual(runtime.INITIAL_SEED_OFFSET, 0)
        self.assertEqual(runtime.RENOISE_SEED_OFFSET, 1)
        self.assertEqual(runtime.AUGMENTATION_SEED_OFFSET, 7919)
        self.assertEqual(runtime.NOISE_DTYPE, "float32")


@unittest.skipIf(_np is None, "numpy unavailable")
class SampleArithmeticTests(unittest.TestCase):
    def _sample(self, *, seed=3, video_dtype="float32", audio_dtype="float32", value=0.25):
        schedule = runtime.schedule_for(contract.FL2VA)
        b = backend()
        return runtime.sample_fl2va(
            backend=b,
            generator_fn=constant_generator(value),
            partition=contract.FL2VA,
            seed=seed,
            video_shape=VIDEO_SHAPE,
            audio_shape=AUDIO_SHAPE,
            video_dtype=video_dtype,
            audio_dtype=audio_dtype,
        ), schedule

    def test_six_calls_and_ten_draws(self):
        result, schedule = self._sample()
        self.assertEqual(result.generator_calls, 6)
        self.assertEqual(result.renoise_draws, 10)
        self.assertEqual(len(result.records), 6)
        self.assertEqual(schedule.num_steps, 6)

    def test_released_latent_stream_is_fp32(self):
        # The released sampler keeps latents in FP32 even though the transformer
        # is BF16: initial noise is FP32, the wrapper casts x0 back to the input
        # latents' dtype, and the ladder ends with .float().
        self.assertEqual(runtime.RELEASED_LATENT_DTYPE, "float32")
        result, _ = self._sample()
        self.assertEqual(result.video.dtype, _np.float32)
        self.assertEqual(result.audio.dtype, _np.float32)
        self.assertEqual(result.video_dtype, "float32")

    def test_fp16_latents_are_a_declared_deviation_not_the_default(self):
        result, _ = self._sample(video_dtype="float16", audio_dtype="float16")
        # The re-noising blend honours the requested dtype...
        self.assertEqual(result.video_dtype, "float16")
        # ...but this is not the released path, so it must be labelled.
        self.assertNotEqual(result.video_dtype, runtime.RELEASED_LATENT_DTYPE)

    def test_output_is_finite(self):
        result, _ = self._sample()
        b = backend()
        self.assertTrue(b.is_finite(result.video))
        self.assertTrue(b.is_finite(result.audio))

    def test_terminal_output_is_the_generator_prediction_not_renoised(self):
        # With a constant predictor and a terminal sigma > 0, a re-noise to 0
        # would return exactly the predictor; being the prediction also returns
        # it, so instead assert the terminal record is marked and unrenoised and
        # that the last call used the last non-zero knot.
        result, schedule = self._sample()
        self.assertTrue(result.records[-1].terminal)
        self.assertIsNone(result.records[-1].renoise_to_video_sigma)
        self.assertAlmostEqual(result.records[-1].sigma_video, schedule.eval_sigmas[0][-1], places=6)

    def test_noise_draws_match_two_per_renoising_step(self):
        # 5 re-noising transitions x (video+audio) = 10, and the terminal step
        # draws none.
        result, _ = self._sample()
        self.assertEqual(result.renoise_draws, 2 * (6 - 1))

    def _seed_sample(self, seed: int):
        return runtime.sample_fl2va(
            backend=backend(),
            generator_fn=dependent_generator(),
            partition=contract.FL2VA,
            seed=seed,
            video_shape=VIDEO_SHAPE,
            audio_shape=AUDIO_SHAPE,
        )

    def test_same_seed_same_sample(self):
        first = self._seed_sample(seed=5)
        second = self._seed_sample(seed=5)
        self.assertTrue(_np.array_equal(first.video, second.video))
        self.assertTrue(_np.array_equal(first.audio, second.audio))

    def test_different_seed_different_sample(self):
        first = self._seed_sample(seed=5)
        second = self._seed_sample(seed=6)
        self.assertFalse(_np.array_equal(first.video, second.video))
        self.assertFalse(_np.array_equal(first.audio, second.audio))

    def test_summary_records_scope(self):
        result, _ = self._sample()
        summary = result.summary()
        self.assertEqual(summary["num_eval_steps"], 6)
        self.assertEqual(summary["terminal_index"], 5)
        self.assertEqual(summary["noise_version"], "pika-flex-noise-v1")
        self.assertEqual(summary["backend"], "numpy")
        # Must be explicit that this is not a torch byte-level run.
        self.assertTrue(any("not torch" in note or "RNG is not torch" in note for note in summary["notes"]))

    def test_shifted_renoising_uses_next_knot(self):
        result, schedule = self._sample()
        for index, record in enumerate(result.records[:-1]):
            self.assertEqual(record.renoise_to_video_sigma, schedule.video_ladder[index + 1])
            self.assertEqual(record.renoise_to_audio_sigma, schedule.audio_ladder[index + 1])


@unittest.skipIf(_np is None, "numpy unavailable")
class BackendContractTests(unittest.TestCase):
    def test_affine_computes_in_fp32_then_casts(self):
        b = backend()
        x0 = _np.array([1.0, 2.0], dtype=_np.float16)
        eps = _np.array([0.5, 0.5], dtype=_np.float16)
        out = b.affine(x0, eps, 0.5, 0.5, "float16")
        self.assertEqual(out.dtype, _np.float16)
        self.assertTrue(_np.allclose(out.astype(_np.float32), [0.75, 1.25]))

    def test_affine_rejects_shape_mismatch(self):
        b = backend()
        with self.assertRaises(ValueError):
            b.affine(_np.zeros((2,)), _np.zeros((3,)), 0.5, 0.5, "float32")

    def test_float16_intermediate_is_not_used_for_the_blend(self):
        # a and b round apart in fp16 but are distinguishable in fp32; the blend
        # must be computed in fp32, so a fp32-only difference must survive.
        b = backend()
        x0 = _np.array([1.0], dtype=_np.float32)
        eps = _np.array([1.0 + 2.0**-13], dtype=_np.float32)
        out32 = b.affine(x0, eps, 0.5, 0.5, "float32")
        self.assertNotEqual(float(out32[0]), 1.0)

    def test_bfloat16_unsupported_on_numpy_is_explicit(self):
        b = backend()
        with self.assertRaises(runtime.RuntimeUnavailable) as raised:
            b.astype(_np.zeros((1,), dtype=_np.float32), "bfloat16")
        message = str(raised.exception)
        self.assertIn("bfloat16", message)
        self.assertIn("torch", message)

    def test_torch_backend_unavailable_is_explicit(self):
        with patch.dict(sys.modules, {'torch': None}), self.assertRaises(runtime.RuntimeUnavailable) as raised:
            runtime.TorchBackend()
        self.assertIn("torch", str(raised.exception))

    def test_unknown_backend_rejected(self):
        with self.assertRaises(runtime.RuntimeUnavailable):
            runtime.get_backend(prefer="opencl")

    def test_narrow_rows_drops_leading_condition_rows(self):
        b = backend()
        rows = _np.arange(12, dtype=_np.float32).reshape(1, 4, 3)
        out = b.narrow_rows(rows, 1)
        self.assertEqual(tuple(out.shape), (1, 3, 3))
        self.assertTrue(_np.array_equal(out[0, 0], [3.0, 4.0, 5.0]))


@unittest.skipIf(_np is None, "numpy unavailable")
class PartitionBoundaryTests(unittest.TestCase):
    def test_ref2va_not_claimed_by_this_runtime(self):
        with self.assertRaises(runtime.RuntimeUnavailable) as raised:
            runtime.sample_fl2va(
                backend=backend(),
                generator_fn=constant_generator(),
                partition=contract.REF2VA,
                seed=1,
                video_shape=VIDEO_SHAPE,
                audio_shape=AUDIO_SHAPE,
            )
        self.assertIn("ref2va", str(raised.exception))

    def test_schedule_comes_from_the_pinned_manifest(self):
        schedule = runtime.schedule_for(contract.FL2VA)
        manifest = contract.load_manifest(contract.FL2VA)
        self.assertEqual(schedule.base_knots, [float(k) for k in manifest["sampling"]["knots"]])
        self.assertEqual(schedule.video_shift, manifest["sampling"]["video_shift"])

    def test_availability_report_lists_missing_parts(self):
        with patch.dict(sys.modules, {'torch': None}):
            report = runtime.availability_report()
        self.assertIn("missing", report)
        joined = " ".join(report["missing"]).lower()
        for expected in ("lora", "text encoder", "vae", "packing"):
            self.assertIn(expected, joined)
        self.assertFalse(report["backends"]["torch"]["available"])

    def test_initial_noise_shape_mismatch_rejected(self):
        b = backend()
        with self.assertRaises(ValueError):
            runtime.sample_fl2va(
                backend=b,
                generator_fn=constant_generator(),
                seed=1,
                video_shape=VIDEO_SHAPE,
                audio_shape=AUDIO_SHAPE,
                initial_noise=(
                    _np.zeros((1, 1, 1, 1, 1), dtype=_np.float32),
                    _np.zeros(AUDIO_SHAPE, dtype=_np.float32),
                ),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)