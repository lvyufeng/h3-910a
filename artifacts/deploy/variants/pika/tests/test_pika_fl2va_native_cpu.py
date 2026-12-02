"""Compare published Omni CPU branch inputs and original Pika re-noise to the FL2VA oracle."""
from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import mock_open, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pika_fl2va_cpu as release
import pika_fl2va_native_cpu as probe
import pika_native_denoise as native
import pika_omni_cpu_sources as omni
from test_pika_fl2va_cpu import _anchor_oracle, _audio_rows, _positions, _video_rows, np, torch


class OmniSourcePinTests(unittest.TestCase):
    def test_files_match_full_public_source_pins(self):
        self.assertEqual(probe.OMNI_REVISION, "8656334235dcd1c034dc61443fbcf6e3c4550ce3")
        for name in (omni.PACKER, omni.BRANCH, omni.LAYOUT_TYPES):
            with self.subTest(file=name):
                omni.verified_source(name)

    def test_same_length_source_drift_is_rejected_before_parsing(self):
        path, data = omni.verified_source(omni.PACKER)
        other = bytes([data[0] ^ 1]) + data[1:]
        with patch.object(Path, "open", mock_open(read_data=other)) as fake, patch.object(
            omni.ast, "parse", side_effect=AssertionError("unverified source reached parser"),
        ), self.assertRaisesRegex(omni.OmniSourceError, f"source drift.*{probe.OMNI_REVISION}"):
            omni.selected_defs(omni.PACKER, "minimax_h3_packed_sequence", {})
        fake.assert_called_once_with("rb")
        self.assertEqual(path.name, "packed_sequence.py")


@unittest.skipIf(torch is None, "CPU Torch and NumPy required for source-pinned FL2VA regression")
class NativeFirstLastCPU(unittest.TestCase):
    def setUp(self):
        self.seed = 4259
        f, h, w = self.grid = (17, 4, 6)
        self.t = 3
        self.tags = torch.tensor([1, 0, 1, 0, 0, 1])
        self.l = self.tags.numel()
        self.c, self.a, self.v = 2 * (h // 2) * (w // 2), 2 * self.t, f * (h // 2) * (w // 2)
        words = torch.arange(24 * h * w, dtype=torch.float32)
        first = ((words % 29 - 15) / 23).reshape(1, 1, 24, w, h).transpose(-1, -2)
        last = ((words % 37 + 2) / 31).reshape(1, 1, 24, h, w).flip(-1)
        self.anchors = (first, last)
        self.prompt = ((torch.arange(self.l * 5120).reshape(self.l, 5120) % 137 - 68).float() / 65).bfloat16()
        self.inputs = dict(
            task="fl2va", keyframes=tuple({"anchor": k, "latents": x} for k, x in zip(("first", "last"), self.anchors)),
            text_token_tags=self.tags, prompt_embeds=self.prompt, target_latent_grid=self.grid,
            target_audio_latents=self.t, seed=self.seed,
        )

    def assert_bits(self, got, want):
        self.assertEqual((got.shape, got.dtype, got.device), (want.shape, want.dtype, want.device))
        self.assertTrue(torch.equal(got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8)))

    def run_native(self, **options):
        return probe.run_cpu_native_first_last_fl2va(**(self.inputs | {"frame_count": 56, "velocity_fixture": self.zeros} | options))

    @staticmethod
    def zeros(step):
        m = step.model_inputs
        return torch.zeros_like(m["x"][0, m["img_pos_info"]["position_ids"]]), torch.zeros_like(
            m["audio_x"][0, m["audio_pos_info"]["position_ids"]],
        )

    def test_every_scatter_and_clock_and_terminal_match_independent_and_external_paths(self):
        f, h, w = self.grid
        l, c, a, v = self.l, self.c, self.a, self.v
        a0, v0 = l + c, l + c + a
        used, padded = l + c + a + v, 128
        # Build roles, padded document, and the entire expected trajectory
        # independently of the Omni packer and both Pika sampling adapters.
        vis = torch.cat((torch.arange(l, a0), torch.arange(v0, used)))
        ais, tis = torch.arange(a0, v0), torch.arange(l)
        update = torch.arange(c + v) >= c
        a_update = torch.ones(a, dtype=torch.bool)
        tags = torch.cat((self.tags, torch.zeros(c, dtype=torch.long), torch.full((a,), 2),
                          torch.zeros(v, dtype=torch.long), torch.full((padded - used,), -1)))
        positions = _positions(l, f, h, w, self.t)
        padded_positions = torch.cat((positions, torch.zeros(padded - used, 3, dtype=torch.float64)))[None]
        anchor_rows, _ = _anchor_oracle(self.anchors, self.seed)
        vs, axs = (1, f, 24, h, w), (1, self.t, 64)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        x_v, x_a = (torch.randn(s, generator=g, dtype=torch.float32) for s in (vs, axs))
        ladder = torch.tensor([1000, 750, 500, 250, 100, 40, 0], dtype=torch.float64) / 1000
        sv, sa = ((shift * ladder / (1.0 + (shift - 1.0) * ladder)).float() for shift in (12, 3))
        noise = torch.Generator(device="cpu").manual_seed(self.seed + 1)
        expected = []
        for i in range(6):
            vel_v = (((torch.arange(math.prod(vs)).reshape(vs) % 19 - 9).float() / 37) + i / 8).bfloat16()
            vel_a = (((torch.arange(math.prod(axs)).reshape(axs) % 17 - 8).float() / 23) - i / 16).bfloat16()
            # Deliberately big *finite* condition velocities. Including these
            # in any x0 update would change both native condition blocks.
            full_vel = torch.cat((torch.full((1, c, 96), 900 + i, dtype=torch.bfloat16), _video_rows(vel_v)), dim=1)
            expected.append((torch.cat((anchor_rows, _video_rows(x_v)), dim=1), _audio_rows(x_a), full_vel, _audio_rows(vel_a)))
            x0_v, x0_a = x_v + sv[i] * vel_v.float(), x_a + sa[i] * vel_a.float()
            if i < 5:
                x_v = (1 - sv[i + 1]) * x0_v + sv[i + 1] * torch.randn(vs, generator=noise, dtype=torch.float32)
                x_a = (1 - sa[i + 1]) * x0_a + sa[i + 1] * torch.randn(axs, generator=noise, dtype=torch.float32)

        external_observed = []

        def external_velocity(step):
            external_observed.append(step)
            return expected[step.index][2:]

        external = release.run_cpu_first_last_fl2va(**self.inputs, velocity_fixture=external_velocity)
        native_calls = []

        def predict(step):
            i = step.index
            native_calls.append(i)
            self.assertEqual((step.sigma_video, step.sigma_audio), (float(sv[i]), float(sa[i])))
            m = step.model_inputs
            self.assertEqual(set(m), {
                "x", "audio_x", "img_position_ids", "unique_timesteps", "inverse_indices", "update_mask", "token_tags",
                "skip_mask_out_condition", "prompt_embeds", "img_pos_info", "audio_pos_info", "text_pos_info",
                "img_pos_for_infer_output_info", "packed_seq_params", "refiner_packed_seq_params", "video_token_layout",
            })
            self.assertIs(m["skip_mask_out_condition"], False)
            yv, ya, vv, av = expected[i]
            want_v, want_a = torch.zeros(1, padded, 96), torch.zeros(1, padded, 32)
            want_v[:, vis], want_a[:, ais] = yv, ya
            self.assert_bits(m["x"], want_v)
            self.assert_bits(m["audio_x"], want_a)
            self.assert_bits(m["img_position_ids"], padded_positions)
            self.assert_bits(m["update_mask"], update)
            self.assert_bits(step.audio_update_mask, a_update)
            self.assert_bits(m["token_tags"], tags)
            self.assert_bits(m["prompt_embeds"], self.prompt)
            for key, index in (("img_pos_info", vis), ("img_pos_for_infer_output_info", vis),
                               ("audio_pos_info", ais), ("text_pos_info", tis)):
                self.assert_bits(m[key]["position_ids"], index)
            # A vision-tagged prompt stays a text-role row; neither scatter
            # inserts media state there and the row inherits the video clock.
            self.assertTrue(torch.all(m["x"][0, tis[self.tags == 0]] == 0))
            seq_params, text_params = m["packed_seq_params"], m["refiner_packed_seq_params"]
            self.assert_bits(seq_params["cu_seqlens_q"], torch.tensor([0, used, padded], dtype=torch.int32))
            self.assertEqual((seq_params["max_seqlen_q"], seq_params["num_requests"]), (used, 1))
            self.assertEqual(seq_params["vsa_prefix_segments"], (1, 1, 1, 2, 1, c, a))
            self.assert_bits(text_params["cu_seqlens_q"], torch.tensor([0, l, l], dtype=torch.int32))
            self.assertEqual(text_params["max_seqlen_q"], l)
            layout = m["video_token_layout"]
            self.assertEqual((layout.used_len, layout.prefix_len, layout.latent_grid), (used, None, None))
            span, = layout.video_spans
            self.assertEqual((span.start, span.latent_grid, span.role, span.length), (v0, (f, h // 2, w // 2), "target", v))
            clocks = torch.full((padded,), 1.0 - float(sv[i]), dtype=torch.float32)
            clocks[l:a0], clocks[a0:v0] = 0.999, 1.0 - float(sa[i])
            ts, idx = clocks.unique(sorted=True, return_inverse=True)
            self.assert_bits(step.row_timesteps, clocks)
            self.assert_bits(m["unique_timesteps"], ts)
            self.assert_bits(m["inverse_indices"], idx)
            reference = external_observed[i]
            r = reference.model_inputs
            self.assert_bits(m["x"][:, vis], r["hidden_states"])
            self.assert_bits(m["audio_x"][:, ais], r["audio_hidden_states"])
            self.assert_bits(m["img_position_ids"][0, :used], r["position_ids"])
            self.assert_bits(m["token_tags"][:used], r["token_tags"])
            self.assert_bits(step.row_timesteps[:used], r["timestep"][r["timestep_indices"]])
            self.assert_bits(m["update_mask"], reference.video_update_mask)
            self.assert_bits(step.audio_update_mask, reference.audio_update_mask)
            # The actual branch reuses static metadata; the probe must not
            # let a synthetic callback mutate it or any future input.
            m["x"].zero_()
            m["audio_x"].zero_()
            m["img_position_ids"].zero_()
            m["prompt_embeds"].zero_()
            m["token_tags"].zero_()
            m["img_pos_info"]["position_ids"].zero_()
            m["packed_seq_params"]["cu_seqlens_q"].zero_()
            m["update_mask"].logical_not_()
            step.row_timesteps.zero_()
            step.audio_update_mask.logical_not_()
            return vv[0], av[0]

        rng_before = torch.random.get_rng_state().clone()
        python_before, numpy_before = random.getstate(), np.random.get_state()
        originals = [x.clone() for x in (*self.anchors, self.prompt, self.tags)]
        draws, randn = [], torch.randn

        def trace(shape, **kwargs):
            draws.append((tuple(shape), kwargs["generator"], kwargs["dtype"], kwargs["device"]))
            return randn(shape, **kwargs)

        with patch.object(torch, "randn", side_effect=trace):
            got = self.run_native(velocity_fixture=predict)
        self.assertEqual(native_calls, list(range(6)))
        self.assertEqual((got.used_len, got.seq_len, got.augmentation_seed), (used, padded, self.seed + 7919))
        self.assertEqual((got.denoise.forward_calls, got.denoise.renoise_draws, got.denoise.out_dtype), (6, 10, "float32"))
        self.assertEqual([item.noise_draws for item in got.denoise.records], [2] * 5 + [0])
        self.assertIs(got.denoise.records[-1].terminal, True)
        self.assertEqual([r.sigma_video for r in got.denoise.records], sv[:6].tolist())
        self.assertEqual([r.sigma_audio for r in got.denoise.records], sa[:6].tolist())
        self.assertEqual([r.imgvid_cond_timestep for r in got.denoise.records], [0.999] * 6)
        self.assert_bits(got.denoise.video_rows[:c], anchor_rows[0])
        self.assert_bits(got.denoise.video_rows[c:], _video_rows(x0_v)[0])
        self.assert_bits(got.denoise.audio_rows, _audio_rows(x0_a)[0])
        for value, left, right in zip(got.terminal_latents, (x0_v, x0_a), external.trajectory.latents, strict=True):
            self.assert_bits(value, left)
            self.assert_bits(value, right)
        self.assertEqual([(s, gen.initial_seed(), d, dev) for s, gen, d, dev in draws],
                         [(vs, self.seed, torch.float32, "cpu"), (axs, self.seed, torch.float32, "cpu")]
                         + [(tuple(self.anchors[0].shape), self.seed + 7919, torch.float32, "cpu")] * 2
                         + [(vs, self.seed + 1, torch.float32, "cpu"), (axs, self.seed + 1, torch.float32, "cpu")] * 5)
        self.assertEqual(len({id(entry[1]) for entry in draws}), 3)
        self.assert_bits(torch.random.get_rng_state(), rng_before)
        self.assertEqual(random.getstate(), python_before)
        now = np.random.get_state()
        self.assertEqual((now[0], *now[2:]), (numpy_before[0], *numpy_before[2:]))
        np.testing.assert_array_equal(now[1], numpy_before[1])
        for actual, before in zip((*self.anchors, self.prompt, self.tags), originals, strict=True):
            self.assert_bits(actual, before)

    def test_native_positions_match_numpy_and_external_on_rare_asymmetric_grid(self):
        # Task-9 discriminator: area ** 0.5 loses an FP64 word on this area.
        # Match the used prefix bytewise, and do not fold pad into the oracle.
        f, h, w, t = 2, 46, 254, 1
        args = self.inputs | dict(
            target_latent_grid=(f, h, w), target_audio_latents=t,
            keyframes=tuple({"anchor": key, "latents": torch.zeros(1, 1, 24, h, w, dtype=torch.float32)}
                            for key in ("first", "last")),
        )
        external = release.run_cpu_first_last_fl2va(**args, velocity_fixture=lambda step: (
            torch.zeros_like(step.model_inputs["hidden_states"]), torch.zeros_like(step.model_inputs["audio_hidden_states"]),
        ))
        want = _positions(self.l, f, h, w, t)
        self.assert_bits(torch.tensor(external.layout.position_ids, dtype=torch.float64), want)
        calls = []

        def compare(step):
            actual = step.model_inputs["img_position_ids"][0]
            self.assert_bits(actual[:len(want)], want)
            self.assert_bits(actual[len(want):], torch.zeros_like(actual[len(want):]))
            calls.append(step.index)
            return self.zeros(step)

        got = probe.run_cpu_native_first_last_fl2va(**args, frame_count=5, velocity_fixture=compare)
        self.assertEqual((got.used_len, got.seq_len), (11692, 11712))
        self.assertEqual(calls, list(range(6)))
        for actual, expected in zip(got.terminal_latents, external.trajectory.latents, strict=True):
            self.assert_bits(actual, expected)

    def test_explicit_aligned_padding_does_not_move_the_used_prefix(self):
        sizes = []

        def predict(step):
            x, tags = step.model_inputs["x"], step.model_inputs["token_tags"]
            sizes.append(x.shape[1])
            self.assertEqual(x.device.type, "cpu")
            self.assertTrue(torch.equal(tags[126:], tags.new_full((66,), -1)))
            self.assertTrue(bool((x[:, 126:] == 0).all()))
            return self.zeros(step)

        default = self.run_native()
        with torch.device("meta"):
            extended = self.run_native(pad_seq_len=192, velocity_fixture=predict)
        self.assertEqual(sizes, [192] * 6)
        self.assertEqual((extended.seq_len, extended.used_len), (192, 126))
        for current, expected in zip(extended.terminal_latents, default.terminal_latents, strict=True):
            self.assert_bits(current, expected)

    def test_bad_length_signatures_other_tasks_and_non_cpu_inputs_rejected_before_noise(self):
        first, last = self.inputs["keyframes"]
        for updated, reason in (
            (dict(task="ref2va"), "exact FL2VA"), (dict(task="t2va"), "exact FL2VA"),
            (dict(keyframes=(last, first)), "first, last"),
            (dict(keyframes=(first | {"_noised_rows": first["latents"]}, last)), "pre-noised rows"),
            (dict(keyframes=({"kind": "image", "video_latents": first["latents"]}, last)), "no references"),
            (dict(frame_count=1), "frame_count >= 2"), (dict(target_latent_grid=(1, 4, 6)), "two video latents"),
            (dict(pad_seq_len=64), "cover used rows"), (dict(pad_seq_len=129), "align to 64"),
            (dict(pad_seq_len=65_600), "CPU row budget"),
            (dict(prompt_embeds=torch.empty_like(self.prompt, device="meta")), "CPU strided"),
        ):
            with self.subTest(change=tuple(updated)), patch.object(torch, "randn") as draws, self.assertRaisesRegex(
                release.CPUFL2VAError, reason,
            ):
                self.run_native(**updated)
            draws.assert_not_called()

    def test_rejects_same_count_interleaved_mask_and_mixed_packed_rows_before_noise(self):
        real_pack, branch, init = probe._load_omni_cpu(torch)

        def corrupt(changes):
            def pack(**kwargs):
                packed = real_pack(**kwargs)
                changes(packed)
                return packed
            return pack

        def interleave(packed):
            packed["update_mask"][0], packed["update_mask"][self.c] = True, False

        for mutate, reason in (
            (interleave, "exact condition prefix"),
            (lambda p: p.update(audio_update_mask=torch.ones(self.a, dtype=torch.bool)), "packed schema"),
            (lambda p: p["cu_seqlens"].__setitem__(1, 125), "cu_seqlens"),
        ):
            with self.subTest(reason=reason), patch.object(probe, "_load_omni_cpu", return_value=(corrupt(mutate), branch, init)), patch.object(
                torch, "randn",
            ) as draws, self.assertRaisesRegex(release.CPUFL2VAError, reason):
                self.run_native()
            draws.assert_not_called()

    def test_compact_velocity_shape_and_cpu_device_required(self):
        def target_only(step):
            v, a = self.zeros(step)
            return v[self.c:], a

        def non_cpu(step):
            v, a = self.zeros(step)
            return v, torch.empty_like(a, device="meta")

        for fixture, reason in ((target_only, "full row shape"), (non_cpu, "CPU strided")):
            with self.subTest(fixture=fixture.__name__), self.assertRaisesRegex(release.CPUFL2VAError, reason):
                self.run_native(velocity_fixture=fixture)

    def test_native_all_velocity_finite_gate_is_stricter_than_the_publisher(self):
        def bad_prefix(step):
            v, a = self.zeros(step)
            v[:self.c].fill_(float("nan"))
            return v, a

        with self.assertRaisesRegex(native.PikaNativeError, "non-finite video velocity at step 0"):
            self.run_native(velocity_fixture=bad_prefix)

        def publisher_velocity(step):
            m = step.model_inputs
            v, a = torch.zeros_like(m["hidden_states"]), torch.zeros_like(m["audio_hidden_states"])
            v[:, :self.c].fill_(float("nan"))
            return v, a

        external = release.run_cpu_first_last_fl2va(**self.inputs, velocity_fixture=publisher_velocity)
        self.assertEqual((external.trajectory.generator_calls, external.trajectory.renoise_draws), (6, 10))
        for value in external.trajectory.latents:
            self.assertTrue(bool(torch.isfinite(value).all()))


if __name__ == "__main__":
    unittest.main()
