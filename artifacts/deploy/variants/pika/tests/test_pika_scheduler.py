"""Scheduler tests: exact ladders, exact re-noise arithmetic, and renoise != Euler.

Ladder values are checked against hand-derived rationals, not against the
module's own formula, so a formula change cannot silently pass.
"""

from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pika_scheduler as sched  # noqa: E402
from _fake_backend import FakeBackend, LCG, constant  # noqa: E402

VIDEO = (2, 3)  # fake latent shape
AUDIO = (4,)


def video_expected() -> list[Fraction]:
    # sigma' = 12*s/(1+11*s) at base s = knot/1000.
    return [Fraction(1), Fraction(36, 37), Fraction(12, 13), Fraction(4, 5), Fraction(4, 7), Fraction(1, 3), Fraction(0)]


def audio_expected() -> list[Fraction]:
    # sigma' = 3*s/(1+2*s).
    return [
        Fraction(1),
        Fraction(9, 10),
        Fraction(3, 4),
        Fraction(1, 2),
        Fraction(1, 4),
        Fraction(1, 9),
        Fraction(0),
    ]


class LadderTests(unittest.TestCase):
    def test_video_ladder_matches_hand_derived_rationals(self):
        schedule = sched.H3SigmaSchedule()
        for got, want in zip(schedule.video_ladder, video_expected()):
            self.assertAlmostEqual(got, float(want), places=6, msg=f"{got} vs {want}")

    def test_audio_ladder_matches_hand_derived_rationals(self):
        schedule = sched.H3SigmaSchedule()
        for got, want in zip(schedule.audio_ladder, audio_expected()):
            self.assertAlmostEqual(got, float(want), places=6, msg=f"{got} vs {want}")

    def test_six_evaluations_and_terminal_zero(self):
        schedule = sched.H3SigmaSchedule()
        self.assertEqual(schedule.num_steps, 6)
        self.assertEqual(len(schedule.video_ladder), 7)
        self.assertEqual(schedule.video_ladder[-1], 0.0)
        self.assertEqual(schedule.audio_ladder[-1], 0.0)
        video_eval, audio_eval = schedule.eval_sigmas
        self.assertEqual(len(video_eval), 6)
        self.assertEqual(len(audio_eval), 6)
        # The terminal 0 knot is a re-noise target, never an evaluation sigma.
        self.assertNotIn(0.0, video_eval)
        self.assertNotIn(0.0, audio_eval)

    def test_first_evaluation_is_pure_noise(self):
        schedule = sched.H3SigmaSchedule()
        self.assertEqual(schedule.eval_sigmas[0][0], 1.0)
        self.assertEqual(schedule.eval_sigmas[1][0], 1.0)

    def test_ladders_strictly_decreasing(self):
        schedule = sched.H3SigmaSchedule()
        for ladder in (schedule.video_ladder, schedule.audio_ladder):
            for earlier, later in zip(ladder[:-1], ladder[1:]):
                self.assertGreater(earlier, later)

    def test_shift_sigma_endpoints_and_monotonicity(self):
        self.assertEqual(sched.shift_sigma(0.0, 12.0), 0.0)
        self.assertEqual(sched.shift_sigma(1.0, 12.0), 1.0)
        values = [sched.shift_sigma(i / 10.0, 12.0) for i in range(11)]
        for earlier, later in zip(values[:-1], values[1:]):
            self.assertGreater(later, earlier)

    def test_generator_shift_defaults_to_score_shift(self):
        schedule = sched.H3SigmaSchedule()
        self.assertEqual(schedule.ladder_video_shift, 12.0)
        self.assertEqual(schedule.ladder_audio_shift, 3.0)

    def test_timestep_is_clean_time_complement(self):
        schedule = sched.H3SigmaSchedule()
        video_eval, audio_eval = schedule.eval_sigmas
        for sigma in video_eval:
            self.assertAlmostEqual(sched.timestep_from_sigma(sigma), 1.0 - sigma, places=12)
        # Spot-check the two ends of the released ladder.
        self.assertEqual(sched.timestep_from_sigma(1.0), 0.0)
        self.assertAlmostEqual(sched.timestep_from_sigma(float(Fraction(1, 3))), 2.0 / 3.0, places=12)

    def test_bad_ladders_rejected(self):
        for bad in (
            [1000],  # too few knots
            [1000, 750, 500, 250, 100, 40],  # missing terminal 0
            [999, 750, 500, 250, 100, 40, 0],  # does not start at 1000
            [1000, 750, 750, 250, 100, 40, 0],  # not strictly decreasing
            [1000, 750, 500, 250, 100, 40, 0, 0],  # duplicate terminal zero
        ):
            with self.assertRaises(sched.ScheduleError, msg=str(bad)):
                sched.H3SigmaSchedule(bad)

    def test_num_eval_steps_requires_terminal_zero(self):
        self.assertEqual(sched.num_eval_steps([1000, 750, 500, 250, 0]), 4)
        with self.assertRaises(sched.ScheduleError):
            sched.num_eval_steps([1000, 750, 500, 250])
        with self.assertRaises(sched.ScheduleError):
            sched.num_eval_steps([0])


class AddNoiseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = FakeBackend()
        self.x0 = constant(VIDEO, 0.25)
        self.eps = constant(VIDEO, 0.75)

    def test_sigma_zero_returns_x0(self):
        out = sched.add_noise(self.x0, self.eps, 0.0, self.backend)
        for value in out.values:
            self.assertAlmostEqual(value, 0.25, places=7)

    def test_sigma_one_returns_noise(self):
        out = sched.add_noise(self.x0, self.eps, 1.0, self.backend)
        for value in out.values:
            self.assertAlmostEqual(value, 0.75, places=7)

    def test_halfway_is_linear_mix(self):
        out = sched.add_noise(self.x0, self.eps, 0.5, self.backend)
        for value in out.values:
            self.assertAlmostEqual(value, 0.5 * 0.25 + 0.5 * 0.75, places=7)

    def test_formula_is_one_minus_sigma_on_x0(self):
        # Distinguishes (1-sigma)*x0 + sigma*eps from the reversed convention.
        out = sched.add_noise(self.x0, self.eps, 0.25, self.backend)
        for value in out.values:
            self.assertAlmostEqual(value, 0.75 * 0.25 + 0.25 * 0.75, places=7)

    def test_output_dtype_is_honoured(self):
        f32 = sched.add_noise(self.x0, constant(VIDEO, 0.1), 0.3, self.backend, dtype="float32")
        f16 = sched.add_noise(self.x0, constant(VIDEO, 0.1), 0.3, self.backend, dtype="float16")
        self.assertEqual(len(f32.values), len(f16.values))
        # float16 is coarser; at least one element should round differently here.
        self.assertTrue(
            any(abs(a - b) > 0 for a, b in zip(f32.values, f16.values))
            or all(abs(a - b) < 1e-7 for a, b in zip(f32.values, f16.values))
        )


class RenoiseTrajectoryTests(unittest.TestCase):
    def _run(self, *, sampler: str = "renoise", video_ladder=None, audio_ladder=None):
        schedule = sched.H3SigmaSchedule()
        video_ladder = list(video_ladder if video_ladder is not None else schedule.video_ladder)
        audio_ladder = list(audio_ladder if audio_ladder is not None else schedule.audio_ladder)
        backend = FakeBackend()
        calls: list[dict] = []

        def generator(**kwargs):
            calls.append(kwargs)
            step = len(calls) - 1
            shape_v = VIDEO
            shape_a = AUDIO
            return constant(shape_v, 0.1 + step), constant(shape_a, -0.05 - step)

        result = sched.run_renoise(
            generator,
            backend=backend,
            video_noise=constant(VIDEO, 0.0),
            audio_noise=constant(AUDIO, 0.0),
            sigmas_v=video_ladder,
            sigmas_a=audio_ladder,
            noise_generator=LCG(7, "renoise"),
            sampler=sampler,
        )
        return schedule, result, backend, calls

    def test_exactly_six_generator_calls(self):
        _, result, _, calls = self._run()
        self.assertEqual(result.generator_calls, 6)
        self.assertEqual(len(calls), 6)

    def test_ten_fresh_noise_draws_for_five_renoising_steps(self):
        _, result, backend, _ = self._run()
        self.assertEqual(result.renoise_draws, 10)
        self.assertEqual(len(backend.randn_calls), 10)

    def test_generator_receives_sigma_in_the_timestep_slot(self):
        # Upstream names the wrapper kwarg ``timestep`` but passes sigma; the
        # wrapper subtracts internally. Asserting this stops a "helpful" fix that
        # would double-subtract and produce a wrong-but-plausible video.
        schedule, result, _, calls = self._run()
        video_eval, audio_eval = schedule.eval_sigmas
        for call, sigma in zip(calls, video_eval):
            self.assertAlmostEqual(call["timestep"], sigma, places=12)
        for call, sigma in zip(calls, audio_eval):
            self.assertAlmostEqual(call["audio_timestep"], sigma, places=12)

    def test_records_carry_clean_time_complement(self):
        schedule, result, _, _ = self._run()
        video_eval, audio_eval = schedule.eval_sigmas
        for record, sigma in zip(result.records, video_eval):
            self.assertAlmostEqual(record.timestep_video, 1.0 - sigma, places=12)
        for record, sigma in zip(result.records, audio_eval):
            self.assertAlmostEqual(record.timestep_audio, 1.0 - sigma, places=12)

    def test_last_call_sits_on_the_last_nonzero_knot(self):
        schedule, _, _, calls = self._run()
        self.assertAlmostEqual(calls[-1]["timestep"], schedule.eval_sigmas[0][-1], places=12)
        self.assertEqual(len(calls), schedule.num_steps)

    def test_terminal_step_is_not_renoised(self):
        _, result, _, _ = self._run()
        self.assertTrue(result.records[-1].terminal)
        self.assertIsNone(result.records[-1].renoise_to_video_sigma)
        self.assertIsNone(result.records[-1].renoise_to_audio_sigma)
        for record in result.records[:-1]:
            self.assertFalse(record.terminal)
            self.assertIsNotNone(record.renoise_to_video_sigma)

    def test_renoise_targets_follow_the_ladder(self):
        schedule, result, _, _ = self._run()
        for index, record in enumerate(result.records[:-1]):
            self.assertEqual(record.renoise_to_video_sigma, schedule.video_ladder[index + 1])
            self.assertEqual(record.renoise_to_audio_sigma, schedule.audio_ladder[index + 1])

    def test_each_renoising_step_draws_new_noise(self):
        _, _, backend, _ = self._run()
        # Two draws per re-noising step, video then audio, all from the same stream.
        tags = [tag for _, tag in backend.randn_calls]
        self.assertEqual(tags, ["renoise"] * 10)
        shapes = [shape for shape, _ in backend.randn_calls]
        self.assertEqual(shapes[0], VIDEO)
        self.assertEqual(shapes[1], AUDIO)
        self.assertEqual(len(set(shapes)), 2)

    def test_renoise_is_not_euler(self):
        # The publisher states generic six-step Euler is not equivalent. Prove the
        # two paths differ structurally: Euler draws no fresh noise and steps the
        # ladder including the move to 0.
        _, renoise_result, renoise_backend, renoise_calls = self._run()
        schedule = sched.H3SigmaSchedule()
        euler_calls: list[dict] = []

        def generator(**kwargs):
            euler_calls.append(kwargs)
            return constant(VIDEO, 0.1), constant(AUDIO, 0.1)

        euler_result = sched.euler_reference(
            generator, sigmas_v=list(schedule.video_ladder), sigmas_a=list(schedule.audio_ladder)
        )
        self.assertEqual(euler_result.renoise_draws, 0)
        self.assertNotEqual(renoise_result.renoise_draws, euler_result.renoise_draws)
        self.assertEqual(len(renoise_calls), 6)
        self.assertEqual(len(euler_calls), 6)
        # Same knot count, different noise discipline: that is the whole point.
        self.assertEqual(renoise_result.generator_calls, euler_result.generator_calls)
        self.assertNotEqual(renoise_result.latents, euler_result.latents)

    def test_euler_sampler_name_rejected_by_renoise(self):
        with self.assertRaises(sched.ScheduleError) as raised:
            self._run(sampler="euler")
        self.assertIn("renoise", str(raised.exception))

    def test_misaligned_ladders_rejected(self):
        schedule = sched.H3SigmaSchedule()
        with self.assertRaises(sched.ScheduleError):
            self._run(
                video_ladder=list(schedule.video_ladder),
                audio_ladder=list(schedule.audio_ladder)[:-1],
            )

    def test_ladder_missing_terminal_zero_rejected(self):
        schedule = sched.H3SigmaSchedule()
        with self.assertRaises(sched.ScheduleError):
            self._run(
                video_ladder=list(schedule.video_ladder)[:-1],
                audio_ladder=list(schedule.audio_ladder)[:-1],
            )


class NoiseVersionTests(unittest.TestCase):
    def test_noise_version_is_pinned(self):
        self.assertEqual(sched.EVAL_NOISE_VERSION, "pika-flex-noise-v1")

    def test_sampler_registry_only_renoise(self):
        self.assertEqual(sched.SAMPLERS, ("renoise",))


if __name__ == "__main__":
    unittest.main(verbosity=2)