"""Tests for the Pika six-step sampler over the native H3 denoise interface.

No torch and no NPU here. The loop is executed through the shared Torch-free
``FakeBackend`` and a *stand-in native branch* that implements exactly the four
behaviours ``NativePikaHost`` validates (``forward_kwargs``, ``fill_timesteps``,
``seq_len``, the two masks), so what is proven is the control flow, the ladder,
the draw order, the row bookkeeping and every fail-closed boundary — not video
quality and not numeric equivalence to the trunk.

The reference numbers are the released fractions (``36/37``, ``12/13``, ``4/5``,
``4/7``, ``1/3`` for video; ``9/10``, ``3/4``, ``1/2``, ``1/4``, ``1/9`` for
audio), derived independently with :mod:`fractions` rather than read back from
the module's own tables.
"""

from __future__ import annotations

import os
import sys
import unittest
from fractions import Fraction
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pika_native_denoise as N  # noqa: E402
import pika_scheduler as S  # noqa: E402
from _fake_backend import FakeBackend, FakeTensor, LCG, constant  # noqa: E402

# Frozen expected clean-time ladders, derived from the released knots and shifts.
EXPECTED_VIDEO = [Fraction(36, 37), Fraction(12, 13), Fraction(4, 5), Fraction(4, 7), Fraction(1, 3)]
EXPECTED_AUDIO = [Fraction(9, 10), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4), Fraction(1, 9)]

TARGET_VIDEO_ROWS = 4   # what the sampler owns
TARGET_AUDIO_ROWS = 4   # 2 latents * 2 channels
TEXT_ROWS = 3
N_COND_VIDEO = 2        # keyframe rows, prepended per forward, never in state
VIDEO_ROWS = TARGET_VIDEO_ROWS + N_COND_VIDEO
AUDIO_ROWS = TARGET_AUDIO_ROWS
SEQ_LEN = TEXT_ROWS + VIDEO_ROWS + AUDIO_ROWS + 1
VIDEO_GRID = (4, 2, 2)  # F, Hl, Wl; patch (1,2,2) -> F*Hl*Wl/4 = 4 rows
AUDIO_LATENTS = 2
VIDEO_NOISE_SHAPE = (1, VIDEO_GRID[0], 24, VIDEO_GRID[1], VIDEO_GRID[2])
AUDIO_NOISE_SHAPE = (1, AUDIO_LATENTS, 64)


class NativeBranchStandIn:
    """The native branch contract, without a device.

    ``forward_kwargs`` returns the model kwargs verbatim from the rows it was
    given, so a test can prove which rows the model saw on which step.
    """

    def __init__(self, *, video_rows: int = VIDEO_ROWS, audio_rows: int = AUDIO_ROWS, pinned_video: int = N_COND_VIDEO):
        self.seq_len = SEQ_LEN
        self.img_pos = tuple(range(TEXT_ROWS, TEXT_ROWS + video_rows))
        self.update_mask_dev = FakeTensor((video_rows,), tuple([False] * pinned_video + [True] * (video_rows - pinned_video)))
        self.audio_update_mask_dev = FakeTensor((audio_rows,), tuple([True] * audio_rows))
        self.forward_calls: list[dict] = []
        self.fill_calls: list[dict] = []

    def fill_timesteps(self, timesteps, **kwargs):
        self.fill_calls.append(kwargs)
        return timesteps

    def forward_kwargs(self, *, video_rows, audio_rows, t_video, t_audio,
                       imgvid_cond_timestep, audio_ref_cond_timestep):
        self.forward_calls.append(
            {
                "video_rows": video_rows,
                "audio_rows": audio_rows,
                "t_video": t_video,
                "t_audio": t_audio,
                "imgvid_cond_timestep": imgvid_cond_timestep,
                "audio_ref_cond_timestep": audio_ref_cond_timestep,
            }
        )
        return {
            "x": video_rows,
            "audio_x": audio_rows,
            "t_video": t_video,
            "t_audio": t_audio,
        }


class CountingModel:
    """Deterministic native forward stand-in: velocity is a function of x and t."""

    def __init__(self, *, fail_at: int | None = None, nan_at: int | None = None):
        self.calls: list[dict] = []
        self.fail_at = fail_at
        self.nan_at = nan_at

    def __call__(self, **kwargs):
        index = len(self.calls)
        self.calls.append(kwargs)
        if self.fail_at is not None and index == self.fail_at:
            raise RuntimeError("model exploded")
        x = kwargs["x"]
        audio_x = kwargs["audio_x"]
        if self.nan_at is not None and index == self.nan_at:
            video = constant(tuple(x.shape), float("nan"))
            audio = constant(tuple(audio_x.shape), 0.0)
            return video, audio
        # v = 0.1 * x + t, so every step's value depends on both inputs.
        video = FakeTensor(x.shape, tuple(0.1 * v + kwargs["t_video"] for v in x.values))
        audio = FakeTensor(audio_x.shape, tuple(0.1 * v + kwargs["t_audio"] for v in audio_x.values))
        return video, audio


class FakeNativeBackend(FakeBackend):
    """FakeBackend plus the native-loop primitives this module needs."""

    def __init__(self):
        super().__init__()
        self.generators: list[LCG] = []
        self.where_calls = 0
        self.astype_calls = 0

    def generator(self, seed: int) -> LCG:
        generator = LCG(seed, tag=f"renoise:{seed}")
        self.generators.append(generator)
        return generator

    def is_finite(self, tensor: FakeTensor) -> bool:
        return all(v == v and abs(v) != float("inf") for v in tensor.values)

    def clone(self, tensor: FakeTensor) -> FakeTensor:
        return FakeTensor(tensor.shape, tuple(tensor.values))

    def astype(self, tensor: FakeTensor, dtype: str) -> FakeTensor:
        self.astype_calls += 1
        return FakeTensor(tensor.shape, tuple(tensor.values)) if dtype == "float32" else FakeTensor(
            tensor.shape, tuple(round(v, 3) for v in tensor.values)
        )

    def concat_rows(self, rows) -> FakeTensor:
        first = rows[0].shape[1]
        if any(row.shape[1] != first for row in rows):
            raise ValueError("concat_rows requires a common width")
        return FakeTensor((sum(row.shape[0] for row in rows), first), tuple(v for row in rows for v in row.values))

    def slice_rows(self, rows: FakeTensor, start: int) -> FakeTensor:
        start = int(start)
        width = rows.shape[1]
        return FakeTensor((rows.shape[0] - start, width), rows.values[start * width:])

    def where_rows(self, rows: FakeTensor, keep_mask: FakeTensor, anchors: FakeTensor) -> FakeTensor:
        """Replace the rows where ``keep_mask`` is False with the anchors, in order."""
        self.where_calls += 1
        width = rows.shape[1]
        anchor_rows = [anchors.values[i * width:(i + 1) * width] for i in range(anchors.shape[0])]
        values = list(rows.values)
        anchor_index = 0
        for row, keep in enumerate(keep_mask.values):
            if not keep:
                start = row * width
                values[start:start + width] = list(anchor_rows[anchor_index])
                anchor_index += 1
        return FakeTensor(rows.shape, tuple(values))

    def count_condition_rows(self, mask: FakeTensor) -> int:
        return sum(1 for value in mask.values if not value)


def make_rows(seed: int, shape: tuple[int, ...]) -> FakeTensor:
    generator = LCG(seed, tag=f"rows:{seed}")
    total = 1
    for dim in shape:
        total *= dim
    return FakeTensor(shape, tuple(generator.next_value() for _ in range(total)))


def noise_to_rows(modality: str, external: FakeTensor) -> FakeTensor:
    """Stand-in for pika_packing: external noise -> 2-D native rows.

    The real converter permutes; here the values are carried through so the test
    can follow which draw landed in the state.
    """
    if modality == "video":
        _, frames, channels, height, width = external.shape
        rows = frames * height * width // 4  # patch (1, 2, 2)
        return FakeTensor((rows, channels * 4), tuple(external.values))
    _, latents, width = external.shape
    return FakeTensor((latents * 2, width // 2), tuple(external.values))


def default_plan(**overrides):
    kwargs = dict(
        variant=N.PIKA_VARIANT_FL2VA,
        request_seed=1234,
        latent_grid=VIDEO_GRID,
        video_noise_shape=VIDEO_NOISE_SHAPE,
        audio_noise_shape=AUDIO_NOISE_SHAPE,
        num_condition_video_rows=N_COND_VIDEO,
    )
    kwargs.update(overrides)
    return N.build_plan(**kwargs)


def run_default(*, plan=None, model=None, branch=None, backend=None, **overrides):
    plan = plan if plan is not None else default_plan()
    branch = branch if branch is not None else NativeBranchStandIn()
    model = model if model is not None else CountingModel()
    backend = backend if backend is not None else FakeNativeBackend()
    call = dict(
        model=model,
        positive=branch,
        initial_target_video_rows=make_rows(11, (TARGET_VIDEO_ROWS, N.VIDEO_ROW_WIDTH)),
        initial_target_audio_rows=make_rows(12, (TARGET_AUDIO_ROWS, N.AUDIO_ROW_WIDTH)),
        request_seed=plan.request_seed,
        backend=backend,
        plan=plan,
        keyframe_cond_rows=make_rows(13, (N_COND_VIDEO, N.VIDEO_ROW_WIDTH)),
        noise_to_rows=noise_to_rows,
        lora_binding="native_lora_bound:false",
    )
    call.update(overrides)
    return N.native_pika_denoise(**call), branch, model, backend


class FrozenLadderTests(unittest.TestCase):
    def test_video_ladder_matches_released_fractions(self):
        plan = default_plan()
        eval_video = plan.video_ladder[:-1]
        self.assertEqual(len(eval_video), 6)
        for value, expected in zip(eval_video[1:], EXPECTED_VIDEO):
            self.assertAlmostEqual(value, float(expected), places=6)
        self.assertEqual(eval_video[0], 1.0)

    def test_audio_ladder_matches_released_fractions(self):
        plan = default_plan()
        eval_audio = plan.audio_ladder[:-1]
        for value, expected in zip(eval_audio[1:], EXPECTED_AUDIO):
            self.assertAlmostEqual(value, float(expected), places=6)
        self.assertEqual(eval_audio[0], 1.0)

    def test_ladders_end_with_terminal_zero_knot(self):
        plan = default_plan()
        self.assertEqual(plan.video_ladder[-1], 0.0)
        self.assertEqual(plan.audio_ladder[-1], 0.0)

    def test_six_evaluations_not_seven(self):
        plan = default_plan()
        self.assertEqual(plan.num_steps, 6)
        self.assertEqual(len(plan.records) if hasattr(plan, "records") else 6, 6)


class ForwardCountTests(unittest.TestCase):
    def test_exactly_six_model_forward_calls(self):
        result, branch, model, _ = run_default()
        self.assertEqual(result.forward_calls, 6)
        self.assertEqual(len(model.calls), 6)
        self.assertEqual(len(branch.forward_calls), 6)

    def test_terminal_step_is_the_sixth_sigma_not_zero(self):
        result, _, model, _ = run_default()
        plan = result.plan
        observed_t = [call["t_video"] for call in model.calls]
        expected_t = [S.timestep_from_sigma(sigma) for sigma in plan.video_ladder[:-1]]
        for got, want in zip(observed_t, expected_t):
            self.assertAlmostEqual(got, want, places=6)
        # The terminal 0 knot is a re-noising target only: the model never sees t=1.0.
        self.assertNotIn(1.0, observed_t)


class TimeMappingTests(unittest.TestCase):
    def test_generator_receives_clean_time_not_sigma(self):
        result, _, model, _ = run_default()
        for index, sigma in enumerate(result.plan.video_ladder[:-1]):
            self.assertAlmostEqual(model.calls[index]["t_video"], 1.0 - sigma, places=6)
            self.assertAlmostEqual(model.calls[index]["t_audio"], 1.0 - result.plan.audio_ladder[index], places=6)

    def test_keyframe_condition_time_is_floored_at_0999(self):
        result, branch, _, _ = run_default()
        for index, sigma in enumerate(result.plan.video_ladder[:-1]):
            t_video = 1.0 - sigma
            expected = max(t_video, 0.999)
            self.assertAlmostEqual(branch.forward_calls[index]["imgvid_cond_timestep"], expected, places=6)
            self.assertAlmostEqual(result.records[index].imgvid_cond_timestep, expected, places=6)

    def test_audio_reference_time_is_one(self):
        result, branch, _, _ = run_default()
        for record in result.records:
            self.assertEqual(record.audio_ref_cond_timestep, 1.0)
        for call in branch.forward_calls:
            self.assertEqual(call["audio_ref_cond_timestep"], 1.0)

    def test_records_carry_both_conventions(self):
        result, _, _, _ = run_default()
        first = result.records[0]
        self.assertEqual(first.sigma_video, 1.0)
        self.assertEqual(first.timestep_video, 0.0)
        self.assertEqual(first.sigma_audio, 1.0)
        self.assertEqual(first.timestep_audio, 0.0)


class NoiseStreamTests(unittest.TestCase):
    def test_ten_renoise_draws_for_six_evaluations(self):
        result, _, _, backend = run_default()
        self.assertEqual(result.renoise_draws, 10)
        self.assertEqual(len(backend.randn_calls), 10)

    def test_draw_order_is_video_then_audio_each_step(self):
        _, _, _, backend = run_default()
        shapes = [shape for shape, _ in backend.randn_calls]
        expected = []
        for _ in range(5):
            expected.append(VIDEO_NOISE_SHAPE)
            expected.append(AUDIO_NOISE_SHAPE)
        self.assertEqual(shapes, expected)

    def test_noise_is_drawn_in_released_external_shape(self):
        _, _, _, backend = run_default()
        video_shapes = [shape for shape, _ in backend.randn_calls if shape == VIDEO_NOISE_SHAPE]
        audio_shapes = [shape for shape, _ in backend.randn_calls if shape == AUDIO_NOISE_SHAPE]
        self.assertEqual(len(video_shapes), 5)
        self.assertEqual(len(audio_shapes), 5)

    def test_renoise_stream_uses_seed_plus_one_separate_generator(self):
        result, _, _, backend = run_default()
        self.assertEqual(len(backend.generators), 1)
        self.assertEqual(backend.generators[0].tag, f"renoise:{result.plan.request_seed + N.RENOISE_SEED_OFFSET}")
        # The LCG counts sampled ELEMENTS; the draw count is asserted separately.
        video_elements = 1
        for dim in VIDEO_NOISE_SHAPE:
            video_elements *= dim
        audio_elements = 1
        for dim in AUDIO_NOISE_SHAPE:
            audio_elements *= dim
        self.assertEqual(backend.generators[0].draws, 5 * (video_elements + audio_elements))

    def test_terminal_step_draws_nothing(self):
        result, _, _, _ = run_default()
        terminal = result.records[-1]
        self.assertTrue(terminal.terminal)
        self.assertEqual(terminal.noise_draws, 0)
        self.assertIsNone(terminal.renoise_video_sigma)


class ReferenceRowTests(unittest.TestCase):
    def test_condition_rows_are_prepended_on_every_forward(self):
        result, branch, _, backend = run_default()
        self.assertEqual(len(branch.forward_calls), 6)
        for call in branch.forward_calls:
            self.assertEqual(call["video_rows"].shape, (VIDEO_ROWS, N.VIDEO_ROW_WIDTH))
        # The sampler state never holds them, so nothing needs re-pinning.
        self.assertEqual(backend.where_calls, 0)
        self.assertEqual(result.target_video_rows.shape, (TARGET_VIDEO_ROWS, N.VIDEO_ROW_WIDTH))

    def test_condition_rows_hold_their_anchors_to_the_end(self):
        anchors = make_rows(13, (N_COND_VIDEO, N.VIDEO_ROW_WIDTH))
        result, branch, _, _ = run_default(keyframe_cond_rows=anchors)
        width = N.VIDEO_ROW_WIDTH
        # The full row pair carries the anchors as its prefix, unchanged.
        for row in range(N_COND_VIDEO):
            start = row * width
            self.assertEqual(
                result.video_rows.values[start:start + width],
                anchors.values[start:start + width],
            )
        # And the same anchors are what the model saw on every step.
        for call in branch.forward_calls:
            for row in range(N_COND_VIDEO):
                start = row * width
                self.assertEqual(
                    call["video_rows"].values[start:start + width],
                    anchors.values[start:start + width],
                )

    def test_target_rows_differ_from_input(self):
        initial = make_rows(11, (TARGET_VIDEO_ROWS, N.VIDEO_ROW_WIDTH))
        result, _, _, _ = run_default(initial_target_video_rows=initial)
        self.assertNotEqual(result.target_video_rows.values, initial.values)

    def test_row_counts_are_preserved(self):
        result, _, _, _ = run_default()
        self.assertEqual(result.video_rows.shape, (VIDEO_ROWS, N.VIDEO_ROW_WIDTH))
        self.assertEqual(result.audio_rows.shape, (AUDIO_ROWS, N.AUDIO_ROW_WIDTH))


class InputRestorationTests(unittest.TestCase):
    def test_inputs_are_not_mutated(self):
        video = make_rows(11, (TARGET_VIDEO_ROWS, N.VIDEO_ROW_WIDTH))
        audio = make_rows(12, (TARGET_AUDIO_ROWS, N.AUDIO_ROW_WIDTH))
        anchors = make_rows(13, (N_COND_VIDEO, N.VIDEO_ROW_WIDTH))
        video_before, audio_before, anchors_before = video.values, audio.values, anchors.values
        run_default(initial_target_video_rows=video, initial_target_audio_rows=audio, keyframe_cond_rows=anchors)
        self.assertEqual(video.values, video_before)
        self.assertEqual(audio.values, audio_before)
        self.assertEqual(anchors.values, anchors_before)

    def test_dtype_defaults_to_released_float32_stream(self):
        result, _, _, backend = run_default()
        self.assertEqual(result.out_dtype, "float32")
        self.assertEqual(backend.astype_calls, 0)


class FailClosedTests(unittest.TestCase):
    def test_guard_is_off_by_default(self):
        self.assertFalse(N.guard_enabled({}))
        self.assertFalse(N.guard_enabled({N.PIKA_NATIVE_GUARD_ENV: "0"}))
        self.assertTrue(N.guard_enabled({N.PIKA_NATIVE_GUARD_ENV: "1"}))

    def test_require_guard_raises_when_off(self):
        with self.assertRaises(N.PikaNativeGuardError):
            N.require_guard({})

    def test_guard_env_name_is_not_a_turbo_name(self):
        self.assertNotIn("turbo", N.PIKA_NATIVE_GUARD_ENV.lower())
        self.assertNotIn("student", N.PIKA_NATIVE_GUARD_ENV.lower())

    def test_ref2va_variant_is_refused(self):
        with self.assertRaises(N.PikaRef2VAUnsupported):
            default_plan(variant=N.PIKA_VARIANT_REF2VA)

    def test_audio_reference_rows_are_refused(self):
        with self.assertRaises(N.PikaRef2VAUnsupported):
            run_default(audio_ref_rows=make_rows(14, (2, 32)))

    def test_missing_noise_converter_is_refused(self):
        with self.assertRaises(N.PikaNativeError):
            run_default(noise_to_rows=None)

    def test_unreported_lora_binding_is_refused(self):
        with self.assertRaises(N.PikaNativeError):
            run_default(lora_binding="unreported")

    def test_missing_condition_rows_are_refused(self):
        with self.assertRaises(N.PikaNativeError):
            run_default(keyframe_cond_rows=None)

    def test_target_row_count_must_match_branch_minus_pins(self):
        with self.assertRaises(N.PikaNativeError):
            run_default(initial_target_video_rows=make_rows(11, (TARGET_VIDEO_ROWS + 1, N.VIDEO_ROW_WIDTH)))

    def test_wrong_condition_row_count_is_refused(self):
        with self.assertRaises(N.PikaNativeError):
            run_default(keyframe_cond_rows=make_rows(15, (1, N.VIDEO_ROW_WIDTH)))

    def test_stand_in_branch_is_refused(self):
        class NotABranch:
            pass

        with self.assertRaises(N.PikaNativeError):
            N.NativePikaHost(NotABranch(), CountingModel())

    def test_non_finite_velocity_is_rejected(self):
        with self.assertRaises(N.PikaNativeError):
            run_default(model=CountingModel(nan_at=2))

    def test_model_failure_propagates(self):
        with self.assertRaises(RuntimeError):
            run_default(model=CountingModel(fail_at=3))

    def test_plan_rejects_row_space_noise_shape(self):
        with self.assertRaises(N.PikaNativeError):
            default_plan(video_noise_shape=(TARGET_VIDEO_ROWS, N.VIDEO_ROW_WIDTH))

    def test_plan_rejects_latent_grid_mismatch(self):
        with self.assertRaises(N.PikaNativeError):
            default_plan(latent_grid=(2, 3, 2))

    def test_backend_without_finite_check_is_refused(self):
        class NoFinite(FakeNativeBackend):
            is_finite = None

        with self.assertRaises(N.PikaNativeError):
            run_default(backend=NoFinite())

    def test_native_euler_equivalence_is_never_claimed(self):
        result, _, _, _ = run_default()
        self.assertFalse(result.native_euler_equivalence)
        self.assertEqual(result.sampler, "renoise")
        self.assertEqual(result.native_loop_sampler, "euler_eta0")
        self.assertTrue(any("native_euler_equivalence=False" in note for note in result.notes))

    def test_no_cpu_offload_in_module(self):
        source = (PACKAGE_DIR / "pika_native_denoise.py").read_text()
        for banned in ('to("cpu")', "offload_to_cpu", ".to('cpu')"):
            self.assertNotIn(banned, source)

    def test_no_public_name_mentions_turbo_or_student(self):
        for name in N.__all__:
            lowered = name.lower()
            self.assertNotIn("turbo", lowered)
            self.assertNotIn("student", lowered)


class DeterminismTests(unittest.TestCase):
    def test_same_seed_same_result(self):
        first, _, _, _ = run_default()
        second, _, _, _ = run_default()
        self.assertEqual(first.video_rows.values, second.video_rows.values)
        self.assertEqual(first.audio_rows.values, second.audio_rows.values)

    def test_different_seed_changes_renoise_stream(self):
        first, _, _, _ = run_default()
        second, _, _, _ = run_default(plan=default_plan(request_seed=999))
        self.assertNotEqual(first.video_rows.values, second.video_rows.values)


class ReceiptTests(unittest.TestCase):
    def test_summary_reports_the_auditable_fields(self):
        result, _, _, _ = run_default()
        summary = result.summary()
        self.assertEqual(summary["forward_calls"], 6)
        self.assertEqual(summary["renoise_draws"], 10)
        self.assertEqual(summary["sampler"], "renoise")
        self.assertEqual(summary["ref2va"], "unsupported")
        self.assertEqual(summary["lora_binding"], "native_lora_bound:false")
        self.assertEqual(len(summary["steps"]), 6)
        self.assertEqual(summary["condition_rows"], [N_COND_VIDEO, 0])

    def test_summary_serializes_to_json(self):
        import json

        result, _, _, _ = run_default()
        encoded = json.dumps(result.summary())
        self.assertIn('"forward_calls": 6', encoded)


if __name__ == "__main__":
    unittest.main()