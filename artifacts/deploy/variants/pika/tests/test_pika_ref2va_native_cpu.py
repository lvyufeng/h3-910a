"""Exact CPU checks for Pika's single-image handoff through public Omni."""
from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pika_omni_cpu_sources as omni
import pika_ref2va_candidate as ref
import pika_ref2va_cpu as release
import pika_ref2va_native_cpu as native
from test_pika_ref2va_cpu import SEED, np, oracle_anchor, oracle_audio_rows, oracle_positions, oracle_video_rows, torch


def _velocity(shape, step, divisor):
    field = torch.arange(int(np.prod(shape)), dtype=torch.float32).reshape(shape)
    return ((field % divisor - 7.0) * ((step + 1) / 19.0)).bfloat16()


def _independent_trajectory(grid, audio_t, seed):
    """Pika on external shapes: FP64 ladder, then the exact FP32/BF16 math."""
    f, h, w = grid
    vs, aus = (1, f, 24, h, w), (1, audio_t, 64)
    knots = torch.tensor([1000, 750, 500, 250, 100, 40, 0], dtype=torch.float64) / 1000
    sigmas_v, sigmas_a = ((shift * knots / (1 + (shift - 1) * knots)).float() for shift in (12, 3))
    initial, renoise = (torch.Generator(device="cpu").manual_seed(s) for s in (seed, seed + 1))
    v, a = (torch.randn(shape, dtype=torch.float32, generator=initial) for shape in (vs, aus))
    steps = []
    for i, (sv, sa) in enumerate(zip(sigmas_v[:-1], sigmas_a[:-1], strict=True)):
        vv, av = _velocity(vs, i, 17), _velocity(aus, i, 13)
        steps.append((float(sv), float(sa), v, a, vv, av))
        vx, ax = v + sv * vv.float(), a + sa * av.float()
        if i < 5:
            nv, na = sigmas_v[i + 1], sigmas_a[i + 1]
            v = (1 - nv) * vx + nv * torch.randn(vs, dtype=torch.float32, generator=renoise)
            a = (1 - na) * ax + na * torch.randn(aus, dtype=torch.float32, generator=renoise)
    return steps, (vx, ax)


@unittest.skipIf(torch is None, "CPU Torch and NumPy required for public Ref2VA branch oracle")
class NativeSingleImageCPU(unittest.TestCase):
    def setUp(self):
        # A noncontiguous encoded FP32 image on a different grid than target.
        self.image = ((torch.arange(24 * 4 * 6, dtype=torch.float32) % 71) / 67).reshape(1, 1, 24, 6, 4).transpose(-1, -2)
        self.tags = torch.tensor([1, 0, 1])
        self.prompt = ((torch.arange(3 * 5120, dtype=torch.float32).reshape(3, 5120) % 131 - 65) / 64).bfloat16()
        self.grid, self.audio_t = (7, 4, 8), 3
        self.inputs = dict(task="ref2va", references=[{"kind": "image", "video_latents": self.image}],
                           text_token_tags=self.tags, prompt_embeds=self.prompt, target_latent_grid=self.grid,
                           target_audio_latents=self.audio_t, seed=SEED)

    def assert_bits(self, got, expected):
        self.assertEqual((got.shape, got.dtype, got.device), (expected.shape, expected.dtype, expected.device))
        self.assertTrue(torch.equal(got.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))

    @staticmethod
    def zeros(step):
        m = step.model_inputs
        return (torch.zeros_like(m["x"][0, m["img_pos_info"]["position_ids"]]),
                torch.zeros_like(m["audio_x"][0, m["audio_pos_info"]["position_ids"]]))

    @staticmethod
    def external_zeros(step):
        return torch.zeros_like(step.model_inputs["hidden_states"]), torch.zeros_like(step.model_inputs["audio_hidden_states"])

    def run_native(self, **options):
        return native.run_cpu_native_single_image_ref2va(**(self.inputs | {"velocity_fixture": self.zeros} | options))

    def test_every_scatter_and_dual_clock_and_terminal_match_independent_and_external_paths(self):
        text, image, audio, video = 3, 6, 6, 56
        a0, v0, used, seq = 9, 15, 71, 128
        vr = torch.cat((torch.arange(text, a0), torch.arange(v0, used)))
        ar, tr = torch.arange(a0, v0), torch.arange(text)
        anchor = oracle_anchor(self.image, SEED)
        positions = torch.zeros(seq, 3, dtype=torch.float64)
        positions[:used] = oracle_positions(text, (4, 6), self.grid, self.audio_t)
        tags = torch.full((seq,), -1)
        tags[tr], tags[text:a0], tags[ar], tags[v0:used] = self.tags, 0, 2, 0
        mask = torch.tensor([False] * image + [True] * video)
        expected_inputs, terminal = _independent_trajectory(self.grid, self.audio_t, SEED)
        external_steps = []

        def velocities(index):
            vv, av = expected_inputs[index][-2:]
            # Pika Ref2VA drops the predicted reference prefix, even a NaN.
            return (torch.cat((torch.full_like(anchor, float("nan"), dtype=torch.bfloat16), oracle_video_rows(vv)), dim=1),
                    oracle_audio_rows(av))

        def external_fixture(step):
            external_steps.append(step)
            return velocities(step.index)

        external = release.run_cpu_single_image_ref2va(**self.inputs, velocity_fixture=external_fixture)
        rng_before = torch.random.get_rng_state().clone()
        original_inputs = tuple(x.clone() for x in (self.image, self.prompt, self.tags))
        calls, draws = [], []

        def verify(step):
            i = len(calls)
            self.assertEqual(step.index, i)
            calls.append(i)
            sv, sa, v, a, *_ = expected_inputs[i]
            want_v = torch.zeros(1, seq, 96, dtype=torch.float32)
            want_a = torch.zeros(1, seq, 32, dtype=torch.float32)
            want_v[:, vr] = torch.cat((anchor, oracle_video_rows(v)), dim=1)
            want_a[:, ar] = oracle_audio_rows(a)
            times = torch.full((seq,), 1.0 - sv, dtype=torch.float32)
            times[text:a0], times[ar] = .999, 1.0 - sa
            unique, inverse = torch.unique(times, sorted=True, return_inverse=True)
            m, ext = step.model_inputs, external_steps[i]
            self.assertEqual((step.sigma_video, step.sigma_audio), (sv, sa))
            for got, want in ((m["x"], want_v), (m["audio_x"], want_a), (m["img_position_ids"][0], positions),
                              (m["token_tags"], tags), (m["prompt_embeds"], self.prompt),
                              (m["unique_timesteps"], unique), (m["inverse_indices"], inverse), (step.row_timesteps, times),
                              (m["update_mask"], mask), (step.audio_update_mask, torch.ones(audio, dtype=torch.bool))):
                self.assert_bits(got, want)
            for name, index in (("img_pos_info", vr), ("img_pos_for_infer_output_info", vr),
                                ("audio_pos_info", ar), ("text_pos_info", tr)):
                self.assert_bits(m[name]["position_ids"], index)
            # The vision-tagged text row stays out of both media scatters.
            self.assertEqual((m["token_tags"][1].item(), step.row_timesteps[1].item()), (0, times[v0].item()))
            self.assertFalse(m["skip_mask_out_condition"])
            packed, refiner = m["packed_seq_params"], m["refiner_packed_seq_params"]
            self.assert_bits(packed["cu_seqlens_q"], torch.tensor([0, used, seq], dtype=torch.int32))
            self.assertEqual((packed["max_seqlen_q"], packed["num_requests"], packed["vsa_prefix_segments"]),
                             (used, 1, (text, image, audio)))
            self.assert_bits(refiner["cu_seqlens_q"], torch.tensor([0, text, text], dtype=torch.int32))
            self.assertEqual(refiner["max_seqlen_q"], text)
            layout = m["video_token_layout"]
            self.assertEqual(layout.used_len, used)
            self.assertEqual([(s.start, s.latent_grid, s.role) for s in layout.video_spans], [(v0, (7, 2, 4), "target")])
            e = ext.model_inputs
            for got, want in ((m["x"][:, vr], e["hidden_states"]), (m["audio_x"][:, ar], e["audio_hidden_states"]),
                              (m["img_position_ids"][0, :used], e["position_ids"]), (m["token_tags"][:used], e["token_tags"]),
                              (m["update_mask"], ext.video_update_mask), (step.audio_update_mask, ext.audio_update_mask),
                              (step.row_timesteps[:used], e["timestep"][e["timestep_indices"]])):
                self.assert_bits(got, want)
            for key in ("x", "audio_x", "img_position_ids", "token_tags", "prompt_embeds", "update_mask"):
                m[key].zero_()  # callback mutations cannot poison the fixed branch or Pika x_t
            packed["cu_seqlens_q"].zero_()
            m["img_pos_info"]["position_ids"].zero_()
            step.audio_update_mask.zero_()
            return tuple(value[0] for value in velocities(i))

        real_randn = torch.randn

        def trace(shape, **kwargs):
            draws.append((tuple(shape), kwargs["generator"], kwargs.get("device"), kwargs["dtype"]))
            return real_randn(shape, **kwargs)

        with patch.object(torch, "randn", side_effect=trace):
            result = self.run_native(velocity_fixture=verify)
        self.assertEqual(calls, list(range(6)))
        self.assertEqual((result.used_len, result.seq_len, result.omni_revision), (used, seq, omni.OMNI_REVISION))
        self.assertEqual((result.trajectory.generator_calls, result.trajectory.renoise_draws), (6, 10))
        self.assertEqual((result.augmentation_seed, result.augmentation_draws, result.initial_target_draws), (SEED + 7919, 1, 2))
        self.assertEqual(result.trajectory.records, external.trajectory.records)
        self.assertEqual([record.terminal for record in result.trajectory.records], [False] * 5 + [True])
        vs, aus = terminal[0].shape, terminal[1].shape
        self.assertEqual([(x, g.initial_seed(), d, dt) for x, g, d, dt in draws],
                         [(tuple(self.image.shape), SEED + 7919, "cpu", torch.float32),
                          (vs, SEED, "cpu", torch.float32), (aus, SEED, "cpu", torch.float32)]
                         + [(vs, SEED + 1, "cpu", torch.float32), (aus, SEED + 1, "cpu", torch.float32)] * 5)
        self.assertEqual(len({id(g) for _, g, _, _ in draws}), 3)
        self.assert_bits(torch.random.get_rng_state(), rng_before)
        for got, expected, old in zip(result.trajectory.latents, terminal, external.trajectory.latents, strict=True):
            self.assert_bits(got, expected)
            self.assert_bits(got, old)
        for got, old in zip((self.image, self.prompt, self.tags), original_inputs, strict=True):
            self.assert_bits(got, old)

    def test_explicit_padding_under_ambient_meta_does_not_change_targets(self):
        default = self.run_native()
        sizes = []

        def inspect(step):
            m = step.model_inputs
            sizes.append(m["x"].shape[1])
            used = 71
            self.assert_bits(m["token_tags"][used:], torch.full((121,), -1))
            for value in (m["x"], m["audio_x"], m["img_position_ids"]):
                self.assert_bits(value[:, used:], torch.zeros_like(value[:, used:]))
            self.assert_bits(step.row_timesteps[used:], torch.full((121,), 1 - step.sigma_video))
            return self.zeros(step)

        with torch.device("meta"):
            extended = self.run_native(pad_seq_len=192, prompt_embeds=self.prompt[None], velocity_fixture=inspect)
            self.assertEqual(torch.empty(1).device.type, "meta")
        self.assertEqual((extended.used_len, extended.seq_len, sizes), (71, 192, [192] * 6))
        for got, expected in zip(extended.trajectory.latents, default.trajectory.latents, strict=True):
            self.assert_bits(got, expected)

    def test_rare_ref_and_target_grids_match_numpy_without_changing_legacy_default(self):
        h, w = 46, 254
        image = torch.zeros(1, 1, 24, h, w, dtype=torch.float32)
        grid = (2, h, w)
        args = self.inputs | dict(references=[{"kind": "image", "video_latents": image}], target_latent_grid=grid)
        expected = oracle_positions(3, (h, w), grid, 3)
        external_steps, checked = [], []

        def old(step):
            external_steps.append(step.model_inputs["position_ids"])
            return self.external_zeros(step)

        legacy = release.run_cpu_single_image_ref2va(**args, velocity_fixture=old)
        old_words = external_steps[0].view(torch.int64)
        wrong = old_words != expected.view(torch.int64)
        # libm pow can vary: retain legacy behavior, test exact new coordinates
        # on any host, and check the full known discriminator where it occurs.
        if (11684 ** 0.5).hex() == "0x1.b05ec632536fap+6":
            self.assertEqual((int(wrong.sum()), wrong.numel()), (2286, 26316))
            a0, v0 = 2924, 2930
            self.assertEqual((int(wrong[3:a0].sum()), int(wrong[a0:v0].sum()), int(wrong[v0:].sum())), (762, 0, 1524))
            self.assertEqual(float((external_steps[0] - expected).abs().max()), 1.7763568394002505e-15)
        for step in external_steps[1:]:
            self.assert_bits(step, external_steps[0])

        def compare(step):
            actual = step.model_inputs["img_position_ids"][0]
            self.assert_bits(actual[:8772], expected)
            self.assert_bits(actual[8772:], torch.zeros_like(actual[8772:]))
            checked.append(step.index)
            return self.zeros(step)

        got = self.run_native(**args, velocity_fixture=compare)
        self.assertEqual((got.used_len, got.seq_len, checked), (8772, 8832, list(range(6))))
        # Zero velocities deliberately do not depend on the changed positions;
        # this terminal comparison is not invariance of a weighted Ref2VA DiT.
        for actual, old_value in zip(got.trajectory.latents, legacy.trajectory.latents, strict=True):
            self.assert_bits(actual, old_value)

    def test_sqrt_opt_in_refuses_non_single_image_plans(self):
        img, audio = ref.ReferenceEntry("image", latent_h=4, latent_w=6), ref.ReferenceEntry("audio", ref_audio_t=3)
        for refs in ((img, img), (img, audio), (audio,)):
            with self.subTest(refs=refs), self.assertRaisesRegex(ref.Ref2VAError, "scoped to one image"):
                ref.build_ref2va_plan(text_len=3, latent_t=7, latent_h=4, latent_w=8, audio_t=3, references=refs,
                                      single_image_publisher_sqrt=True)

    def test_bad_task_reference_shape_dtype_and_padding_before_noise(self):
        for changes, reason in (
            ({"task": "fl2va"}, "exact Ref2VA"),
            ({"references": self.inputs["references"] * 2}, "one image reference"),
            ({"references": [{"kind": "image", "video_latents": self.image, "_noised_rows": self.image}]}, "pre-noised rows"),
            ({"references": [{"kind": "image", "video_latents": self.image.bfloat16()}]}, "dtype torch.float32"),
            ({"references": [{"kind": "image", "video_latents": torch.empty_like(self.image, device="meta")}]}, "CPU strided"),
            ({"prompt_embeds": self.prompt.float()}, "dtype torch.bfloat16"),
            ({"text_token_tags": torch.tensor([1, 2, 1])}, "VIDEO/TEXT"),
            ({"target_latent_grid": (7, 4, 9)}, "2x2 patch"),
            ({"pad_seq_len": 64}, "cover used rows"),
            ({"pad_seq_len": 129}, "align to 64"),
            ({"pad_seq_len": 65_600}, "CPU row budget"),
        ):
            with self.subTest(changes=tuple(changes)), patch.object(torch, "randn") as draw:
                with self.assertRaisesRegex(ref.Ref2VAError, reason):
                    self.run_native(**changes)
                draw.assert_not_called()

    def test_same_count_wrong_masks_and_coordinate_word_refused_before_noise(self):
        pack, branch, pin = native._load_omni_cpu(torch)

        def interleave(packed):
            packed["update_mask"][0] = True
            packed["update_mask"][6] = False

        def change_coordinate(packed):
            packed["img_position_ids"].view(torch.int64)[3, 1] ^= 1

        for edit, name in (
            (interleave, "update_mask"),
            (lambda p: p["audio_update_mask"].__setitem__(0, False), "audio_update_mask"),
            (lambda p: p["cu_seqlens"].__setitem__(1, 70), "cu_seqlens"),
            (change_coordinate, "img_position_ids"),
        ):
            def corrupt(**kwargs):
                packed = pack(**kwargs)
                edit(packed)
                return packed

            with self.subTest(field=name), patch.object(native, "_load_omni_cpu", return_value=(corrupt, branch, pin)):
                with patch.object(torch, "randn") as draw, self.assertRaisesRegex(ref.Ref2VAError, name):
                    self.run_native()
                draw.assert_not_called()

    def test_source_drift_on_each_file_is_refused_before_noise(self):
        original_open = Path.open
        for name in (omni.PACKER, omni.BRANCH, omni.LAYOUT_TYPES):
            path, data = omni.verified_source(name)
            corrupt = bytes([data[0] ^ 1]) + data[1:]

            def open_fixture(current, *args, **kwargs):
                return io.BytesIO(corrupt) if current == path else original_open(current, *args, **kwargs)

            with self.subTest(file=name), patch.object(Path, "open", new=open_fixture), patch.object(torch, "randn") as draw:
                with self.assertRaisesRegex(ref.Ref2VAError, "source drift.*" + name):
                    self.run_native()
                draw.assert_not_called()

    def test_only_compact_real_velocity_pair_and_finite_targets(self):
        for adapt, reason in (
            (lambda v, a: (v[6:], a), "full image-prefix"),
            (lambda v, a: (v, a.to(torch.int32)), "full image-prefix"),
            (lambda v, a: (v, torch.empty_like(a, device="meta")), "CPU strided"),
            (lambda v, a: (v, a.fill_(float("inf"))), "target predictions must be finite"),
            (lambda v, a: (v.fill_(float("nan")), a), "target predictions must be finite"),
            (lambda v, a: v, "return a pair"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ref.Ref2VAError, reason):
                self.run_native(velocity_fixture=lambda s: adapt(*self.zeros(s)))


if __name__ == "__main__":
    unittest.main()
