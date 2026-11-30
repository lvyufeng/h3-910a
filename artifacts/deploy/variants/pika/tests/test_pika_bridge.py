"""Bridge tests: released wrapper semantics, precision islands, and fail-closed seams.

Uses the NumPy backend for real array math. Nothing here needs torch, weights or
an accelerator.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import pika_bridge as bridge  # noqa: E402
import pika_contract as contract  # noqa: E402
import pika_scheduler as scheduler  # noqa: E402
import pika_tensor_runtime as runtime  # noqa: E402

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

VIDEO_SHAPE = (1, 2, 4, 2, 2)
AUDIO_SHAPE = (1, 3, 4)
N_COND_V = 2
N_COND_A = 1


def backend() -> runtime.NumpyBackend:
    return runtime.NumpyBackend()


def toy_dit(video_value: float = 0.5, audio_value: float = -0.25, include_condition_rows: bool = True):
    """DiT stand-in returning velocity rows (optionally with condition rows)."""

    def forward(*, hidden_states, audio_hidden_states, encoder_hidden_states=None, timestep=None,
                timestep_indices=None, **kwargs):
        # One feature per packed row, so the row count equals the external numel.
        # This is a stand-in for the released packing order, not a claim about it.
        video_target_rows = int(_np.prod(VIDEO_SHAPE[1:]))
        audio_target_rows = int(_np.prod(AUDIO_SHAPE[1:]))
        v_rows = N_COND_V + (video_target_rows if include_condition_rows else 0)
        a_rows = N_COND_A + (audio_target_rows if include_condition_rows else 0)
        video = _np.full((1, v_rows, 1), video_value, dtype=_np.float32)
        audio = _np.full((1, a_rows, 1), audio_value, dtype=_np.float32)
        return video, audio

    return forward


def make_bridge(*, include_condition_rows: bool = True, latent_dtype: str = "float32",
                strict_precision: bool = False, **kwargs):
    # rows -> external is a documented stand-in for packing.py's unpack helper:
    # the toy DiT returns a constant per row, so reshaping is exact.
    def rows_to_external(rows, reference):
        return rows.reshape(reference.shape).astype(reference.dtype)

    return bridge.PikaH3Bridge(
        toy_dit(include_condition_rows=include_condition_rows),
        backend=backend(),
        partition=contract.FL2VA,
        latent_dtype=latent_dtype,
        n_condition_video_rows=N_COND_V if include_condition_rows else 0,
        n_condition_audio_rows=N_COND_A if include_condition_rows else 0,
        strict_precision=strict_precision,
        rows_to_external=rows_to_external,
        **kwargs,
    )


@unittest.skipIf(_np is None, "numpy unavailable")
class RoleTimestepTests(unittest.TestCase):
    def test_text_and_targets_inherit_their_modality_clean_time(self):
        roles = bridge.role_timesteps(0.5, 0.25)
        self.assertAlmostEqual(roles.text, 0.5)
        self.assertAlmostEqual(roles.target_video, 0.5)
        self.assertAlmostEqual(roles.target_audio, 0.75)

    def test_condition_video_is_pinned_at_least_0999(self):
        # Early steps: the target is still very noisy, so the 0.999 floor wins.
        early = bridge.role_timesteps(1.0, 1.0)
        self.assertAlmostEqual(early.condition_video, 0.999)
        # Mid step: t_video = 0.6667 < 0.999, floor still wins.
        mid = bridge.role_timesteps(1 / 3, 1 / 9)
        self.assertAlmostEqual(mid.condition_video, 0.999)
        # Very late step: t_video = 0.9995 > floor, so the target value wins.
        late = bridge.role_timesteps(0.0005, 0.0005)
        self.assertAlmostEqual(late.condition_video, 0.9995)

    def test_condition_audio_is_clean(self):
        for sigma in (1.0, 0.5, 0.0):
            self.assertEqual(bridge.role_timesteps(sigma, sigma).condition_audio, 1.0)

    def test_anchor_noise_aug_constant_is_pinned(self):
        self.assertEqual(bridge.KEYFRAME_NOISE_AUG, 0.999)


@unittest.skipIf(_np is None, "numpy unavailable")
class RowTimestepAssemblyTests(unittest.TestCase):
    def _roles(self, total):
        # Deliberately interleaved to prove ordering is caller-owned.
        return {
            bridge.ROLE_TEXT: list(range(0, 2)),
            bridge.ROLE_TARGET_VIDEO: list(range(2, 2 + (total - 3))),
            bridge.ROLE_CONDITION_VIDEO: [total - 1],
        }

    def test_builds_unique_table_and_indices(self):
        rows = bridge.assemble_row_timesteps(
            self._roles(6), video_sigma=1 / 3, audio_sigma=1 / 9, total_rows=6
        )
        self.assertEqual(len(rows.indices), 6)
        # text and target_video share 1-sigma, so they collapse to one unique value.
        self.assertIn(bridge.KEYFRAME_NOISE_AUG, rows.unique_values)
        self.assertEqual(rows.indices[-1], rows.unique_values.index(bridge.KEYFRAME_NOISE_AUG))
        for index in rows.indices:
            self.assertLess(index, len(rows.unique_values))

    def test_missing_rows_rejected(self):
        roles = self._roles(6)
        roles[bridge.ROLE_TARGET_VIDEO] = [2, 3]  # leaves rows 4,5 uncovered
        with self.assertRaises(bridge.BridgeError) as raised:
            bridge.assemble_row_timesteps(roles, video_sigma=0.5, audio_sigma=0.5, total_rows=6)
        self.assertIn("document has 6", str(raised.exception))

    def test_duplicate_assignment_rejected(self):
        roles = self._roles(6)
        roles[bridge.ROLE_CONDITION_VIDEO] = [2]  # collides with target_video
        with self.assertRaises(bridge.BridgeError) as raised:
            bridge.assemble_row_timesteps(roles, video_sigma=0.5, audio_sigma=0.5, total_rows=6)
        self.assertIn("assigned to both", str(raised.exception))

    def test_row_count_disagreement_rejected(self):
        with self.assertRaises(bridge.BridgeError):
            bridge.assemble_row_timesteps(self._roles(6), video_sigma=0.5, audio_sigma=0.5, total_rows=9)

    def test_unknown_role_rejected(self):
        roles = self._roles(6)
        roles["latents"] = []
        with self.assertRaises(bridge.BridgeError) as raised:
            bridge.assemble_row_timesteps(roles, video_sigma=0.5, audio_sigma=0.5, total_rows=6)
        self.assertIn("unknown row roles", str(raised.exception))

    def test_out_of_range_index_rejected(self):
        roles = self._roles(6)
        roles[bridge.ROLE_TEXT] = [0, 99]
        with self.assertRaises(bridge.BridgeError):
            bridge.assemble_row_timesteps(roles, video_sigma=0.5, audio_sigma=0.5, total_rows=6)


@unittest.skipIf(_np is None, "numpy unavailable")
class X0ConversionTests(unittest.TestCase):
    def test_x0_equals_x_t_plus_sigma_times_v(self):
        b = backend()
        x_t = _np.ones((1, 2, 3), dtype=_np.float32)
        v = _np.full((1, 2, 3), 2.0, dtype=_np.float32)
        for sigma in (0.0, 0.25, 1.0):
            out = bridge.velocity_to_x0(x_t, v, sigma, b, dtype="float32")
            self.assertTrue(_np.allclose(out, 1.0 + sigma * 2.0))

    def test_sign_is_plus_not_minus(self):
        # v = x0 - eps, so x0 = x_t + sigma*v. A minus here is a silent sign flip.
        b = backend()
        x_t = _np.zeros((1,), dtype=_np.float32)
        v = _np.ones((1,), dtype=_np.float32)
        out = bridge.velocity_to_x0(x_t, v, 0.5, b, dtype="float32")
        self.assertGreater(float(out[0]), 0.0)

    def test_dtype_cast_applied(self):
        b = backend()
        x_t = _np.zeros((1,), dtype=_np.float32)
        v = _np.full((1,), 0.1, dtype=_np.float32)
        out = bridge.velocity_to_x0(x_t, v, 1.0, b, dtype="float16")
        self.assertEqual(out.dtype, _np.float16)

    def test_shape_mismatch_rejected(self):
        b = backend()
        with self.assertRaises(bridge.BridgeError):
            bridge.velocity_to_x0(_np.zeros((1, 2)), _np.zeros((1, 3)), 0.5, b, dtype="float32")


@unittest.skipIf(_np is None, "numpy unavailable")
class AnchorNoiseTests(unittest.TestCase):
    def test_anchor_formula_uses_clean_time_weights(self):
        # t is CLEAN time: x = t*x0 + (1-t)*eps. At t=0.999 the anchor is almost
        # fully clean with a marginal noise term -- the opposite of "almost pure
        # noise". Getting this backwards is the classic anchor bug.
        b = backend()
        latents = _np.ones((64,), dtype=_np.float32)
        eps = b.randn((64,), b.generator(0), dtype="float32")
        out = bridge.noise_condition_latents(latents, backend=b, generator=b.generator(0), t=0.999, dtype="float32")
        expected = 0.999 * 1.0 + 0.001 * eps
        self.assertTrue(_np.allclose(out, expected, atol=1e-6))
        # Dominated by x0 (0.999), so it must sit near 1.0, not near the noise.
        self.assertLess(float(_np.abs(out - 0.999).max()), 0.02)

    def test_anchor_at_t_zero_is_noise_and_t_one_is_clean(self):
        b = backend()
        latents = _np.full((16,), 3.0, dtype=_np.float32)
        eps = b.randn((16,), b.generator(1), dtype="float32")
        at_zero = bridge.noise_condition_latents(latents, backend=b, generator=b.generator(1), t=0.0, dtype="float32")
        self.assertTrue(_np.allclose(at_zero, eps))
        at_one = bridge.noise_condition_latents(latents, backend=b, generator=b.generator(1), t=1.0, dtype="float32")
        self.assertTrue(_np.allclose(at_one, 3.0))

    def test_out_of_range_t_rejected(self):
        b = backend()
        for t in (-0.1, 1.1):
            with self.assertRaises(bridge.BridgeError):
                bridge.noise_condition_latents(_np.ones((2,)), backend=b, t=t, dtype="float32")

    def test_anchor_noise_is_cached_across_steps(self):
        b = backend()
        bridge_obj = make_bridge()
        latents = _np.ones((1, 1, 4, 2, 2), dtype=_np.float32)
        first = bridge_obj.noise_anchor(latents, generator=b.generator(5))
        second = bridge_obj.noise_anchor(latents, generator=b.generator(99))
        # Same anchor, different generator: the cached tensor must be reused, so
        # every step sees the SAME noised anchor.
        self.assertTrue(_np.array_equal(first, second))
        bridge_obj.reset_anchor_cache()
        third = bridge_obj.noise_anchor(latents, generator=b.generator(99))
        self.assertFalse(_np.array_equal(first, third))


@unittest.skipIf(_np is None, "numpy unavailable")
class ScalarSigmaTests(unittest.TestCase):
    def test_accepts_0d_and_uniform_rows(self):
        b = backend()
        self.assertAlmostEqual(bridge.scalar_sigma(_np.float32(0.25), b, "t"), 0.25)
        self.assertAlmostEqual(bridge.scalar_sigma(_np.full((1,), 0.25, dtype=_np.float32), b, "t"), 0.25)
        self.assertAlmostEqual(
            bridge.scalar_sigma(_np.full((1, 4), 0.25, dtype=_np.float32), b, "t"), 0.25
        )

    def test_batch_size_two_rejected(self):
        b = backend()
        with self.assertRaises(bridge.BridgeError) as raised:
            bridge.scalar_sigma(_np.zeros((2,), dtype=_np.float32), b, "t")
        self.assertIn("batch must be 1", str(raised.exception))

    def test_non_uniform_rows_rejected(self):
        b = backend()
        with self.assertRaises(bridge.BridgeError) as raised:
            bridge.scalar_sigma(_np.array([[0.1, 0.2]], dtype=_np.float32), b, "t")
        self.assertIn("one timestep per modality", str(raised.exception))


@unittest.skipIf(_np is None, "numpy unavailable")
class PrecisionTests(unittest.TestCase):
    def test_fp32_policy_matches_fp32_stack(self):
        plan = bridge.resolve_precision("fp32_conditioning_v1", stack_latent_dtype="float32")
        self.assertTrue(plan.matches_release)
        self.assertIsNone(plan.deviation)

    def test_bf16_policy_against_fp16_stack_is_a_declared_deviation(self):
        plan = bridge.resolve_precision("bf16_conditioning_v1", stack_latent_dtype="float16")
        self.assertFalse(plan.matches_release)
        self.assertEqual(plan.policy_latent_dtype, "bfloat16")
        self.assertEqual(plan.stack_latent_dtype, "float16")
        text = plan.deviation.lower()
        self.assertIn("measured comparison", text)
        self.assertIn("explicit decision", text)

    def test_strict_precision_refuses_instead_of_deviating(self):
        with self.assertRaises(bridge.BridgeError) as raised:
            bridge.resolve_precision("bf16_conditioning_v1", stack_latent_dtype="float16", strict=True)
        self.assertIn("strict precision", str(raised.exception))

    def test_unknown_policy_rejected(self):
        with self.assertRaises(bridge.BridgeError):
            bridge.resolve_precision("fp16_conditioning_v9", stack_latent_dtype="float16")

    def test_fl2va_bridge_picks_bf16_policy_from_manifest(self):
        bridge_obj = make_bridge(latent_dtype="float32")
        self.assertEqual(bridge_obj.policy, "bf16_conditioning_v1")
        self.assertFalse(bridge_obj.precision.matches_release)  # bf16 policy vs fp32 latents

    def test_apply_precision_under_fp32_policy_keeps_latents_fp32(self):
        b = backend()
        plan = bridge.resolve_precision(
            "fp32_conditioning_v1", stack_latent_dtype="float32", prompt_dtype="float16"
        )
        conditioning = {
            "prompt_embeds": _np.zeros((1, 4, 8), dtype=_np.float16),
            "text_token_tags": _np.zeros((1, 4), dtype=_np.int64),
            "keyframes": [{"anchor": "first", "latents": _np.zeros((1, 1, 4, 2, 2), dtype=_np.float16)}],
        }
        out = bridge.apply_conditioning_precision(conditioning, plan, b)
        self.assertEqual(out["prompt_embeds"].dtype, _np.float16)  # prompt dtype is caller-set
        self.assertEqual(out["keyframes"][0]["latents"].dtype, _np.float32)  # latents promoted
        self.assertEqual(out["text_token_tags"].dtype, _np.int64)  # metadata untouched

    def test_apply_precision_under_bf16_policy_is_blocked_by_numpy(self):
        # NumPy cannot represent bfloat16. That is a real local limitation, and it
        # must surface as an explicit error rather than a silent float32 stand-in.
        b = backend()
        plan = bridge.resolve_precision("bf16_conditioning_v1", stack_latent_dtype="bfloat16")
        with self.assertRaises(runtime.RuntimeUnavailable) as raised:
            bridge.apply_conditioning_precision({"prompt_embeds": _np.zeros((1, 2), dtype=_np.float32)}, plan, b)
        self.assertIn("bfloat16", str(raised.exception))


@unittest.skipIf(_np is None, "numpy unavailable")
class BridgeForwardTests(unittest.TestCase):
    def _call(self, *, bridge_obj=None, video_shape=VIDEO_SHAPE, sigma=0.5, audio_sigma=0.25,
              freeze_video=None, freeze_audio=None):
        bridge_obj = bridge_obj or make_bridge()
        video = _np.zeros(video_shape, dtype=_np.float32)
        audio = _np.zeros(AUDIO_SHAPE, dtype=_np.float32)
        return bridge_obj(
            noisy_image_or_video=video,
            noisy_audio=audio,
            timestep=_np.float32(sigma),
            audio_timestep=_np.float32(audio_sigma),
            frozen_video_latents=freeze_video,
            frozen_audio_latents=freeze_audio,
        )

    def test_returns_external_shaped_x0_with_plus_sigma_v(self):
        result = self._call(sigma=0.5, audio_sigma=0.25)
        self.assertEqual(tuple(result.video_x0.shape), VIDEO_SHAPE)
        self.assertEqual(tuple(result.audio_x0.shape), AUDIO_SHAPE)
        # x_t = 0, v = 0.5 -> x0 = 0.5*0.5 = 0.25
        self.assertTrue(_np.allclose(result.video_x0, 0.5 * 0.5))
        # audio v = -0.25, sigma 0.25 -> -0.0625
        self.assertTrue(_np.allclose(result.audio_x0, 0.25 * -0.25))

    def test_sigmas_are_reported_back(self):
        result = self._call(sigma=0.3, audio_sigma=0.7)
        self.assertAlmostEqual(result.sigma_video, 0.3)
        self.assertAlmostEqual(result.sigma_audio, 0.7)

    def test_no_rows_to_external_with_packed_rows_fails_closed(self):
        bridge_obj = bridge.PikaH3Bridge(
            toy_dit(),
            backend=backend(),
            partition=contract.FL2VA,
            latent_dtype="float32",
            n_condition_video_rows=N_COND_V,
            n_condition_audio_rows=N_COND_A,
            # rows_to_external deliberately omitted
        )
        with self.assertRaises(bridge.BridgeError) as raised:
            self._call(bridge_obj=bridge_obj)
        message = str(raised.exception)
        self.assertIn("packing.py", message)
        self.assertIn("rows_to_external", message)

    def test_external_shaped_velocity_needs_no_conversion(self):
        def external_dit(**kwargs):
            return _np.full(VIDEO_SHAPE, 0.5, dtype=_np.float32), _np.full(AUDIO_SHAPE, -0.25, dtype=_np.float32)

        bridge_obj = bridge.PikaH3Bridge(external_dit, backend=backend(), partition=contract.FL2VA,
                                         latent_dtype="float32")
        result = self._call(bridge_obj=bridge_obj)
        self.assertTrue(_np.allclose(result.video_x0, 0.25))

    def test_frozen_branch_passes_through(self):
        frozen = _np.full(VIDEO_SHAPE, 7.0, dtype=_np.float32)
        result = self._call(freeze_video=frozen)
        self.assertTrue(_np.array_equal(result.video_x0, frozen))
        self.assertTrue(any("frozen" in note for note in result.notes))

    def test_4d_latents_rejected_with_diagnosis(self):
        with self.assertRaises(bridge.BridgeError) as raised:
            self._call(video_shape=(1, 8, 3))
        self.assertIn("packed-row", str(raised.exception))

    def test_ref2va_partition_refused(self):
        with self.assertRaises(bridge.BridgeError) as raised:
            bridge.PikaH3Bridge(toy_dit(), backend=backend(), partition=contract.REF2VA, latent_dtype="float32")
        self.assertIn("fl2va", str(raised.exception))

    def test_negative_condition_rows_rejected(self):
        with self.assertRaises(bridge.BridgeError):
            bridge.PikaH3Bridge(toy_dit(), backend=backend(), partition=contract.FL2VA,
                                latent_dtype="float32", n_condition_video_rows=-1)

    def test_describe_states_it_does_not_own_row_order(self):
        described = make_bridge().describe()
        self.assertFalse(described["owns_row_order"])
        self.assertIn("packing.py", described["row_order_note"])
        self.assertEqual(described["policy"], "bf16_conditioning_v1")


@unittest.skipIf(_np is None, "numpy unavailable")
class EndToEndWiringTests(unittest.TestCase):
    def test_bridge_plus_runtime_produces_a_six_step_sample(self):
        bridge_obj = make_bridge()
        calls: list[dict] = []
        inner = bridge_obj.dit_forward

        def counting_dit(**kwargs):
            calls.append(kwargs)
            return inner(**kwargs)

        bridge_obj.dit_forward = counting_dit
        result = runtime.sample_fl2va(
            backend=backend(),
            generator_fn=bridge_obj.as_generator(),
            partition=contract.FL2VA,
            seed=17,
            video_shape=VIDEO_SHAPE,
            audio_shape=AUDIO_SHAPE,
        )
        self.assertEqual(result.generator_calls, 6)
        self.assertEqual(len(calls), 6)
        self.assertEqual(result.renoise_draws, 10)
        self.assertEqual(tuple(result.video.shape), VIDEO_SHAPE)
        self.assertEqual(tuple(result.audio.shape), AUDIO_SHAPE)
        self.assertTrue(backend().is_finite(result.video))
        self.assertTrue(backend().is_finite(result.audio))

    def test_only_the_last_step_is_evaluated_at_the_terminal_knot(self):
        bridge_obj = make_bridge()
        seen: list[float] = []
        inner = bridge_obj.dit_forward  # capture before replacing, or this recurses

        def recording_dit(**kwargs):
            # The DiT is fed clean times (role_timesteps), not sigmas.
            seen.append(float(kwargs["role_timesteps"]["target_video"]))
            return inner(**kwargs)

        bridge_obj.dit_forward = recording_dit
        schedule = runtime.schedule_for(contract.FL2VA)
        runtime.sample_fl2va(
            backend=backend(),
            generator_fn=bridge_obj.as_generator(),
            seed=3,
            video_shape=VIDEO_SHAPE,
            audio_shape=AUDIO_SHAPE,
        )
        # Clean time = 1 - sigma, at exactly the six evaluation sigmas.
        for got, sigma in zip(seen, schedule.eval_sigmas[0]):
            self.assertAlmostEqual(got, 1.0 - sigma, places=5)
        self.assertEqual(len(seen), 6)
        self.assertAlmostEqual(seen[-1], 1.0 - schedule.eval_sigmas[0][-1], places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)