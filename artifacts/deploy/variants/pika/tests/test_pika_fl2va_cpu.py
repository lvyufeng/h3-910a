"""Independent CPU oracle for the published Pika FL2VA first/last boundary.

Reproduce the pinned source arithmetic with raw Torch/NumPy and explicit
per-cell packing; do not use the adapter's packing, RNG or scheduler as the
expected-value generator. No checkpoint/model, runtime worker or media input.
"""
from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pika_contract as contract
import pika_fl2va_cpu as cpu
import pika_model_runtime as model_runtime

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None

SEED = 324


def _video_rows(x):
    _, f, _, h, w = x.shape
    return torch.stack([x[0, frame, :, y:y + 2, z:z + 2].reshape(-1)
                        for frame in range(f) for y in range(0, h, 2) for z in range(0, w, 2)])[None]


def _audio_rows(x):
    return torch.cat((x[..., :32], x[..., 32:]), dim=1)


def _positions(l, frames, h, w, audio_t):
    # Diffusers 3a2f35d4 before_denoise.py: distinct pairwise last-anchor
    # sum vs sequential video cumsum; audio is stereo channel-major.
    def axis(dim):
        ratio = dim / np.sqrt(h * w)
        start = (1.0 - ratio) / 2.0
        return np.linspace(start, start + ratio, dim // 2, endpoint=False) * 32

    yh, xw = axis(h), axis(w)
    spans = np.full(frames, 5.0 / 3.0, dtype=np.float64)
    for index in range(1, 5):
        spans[index::5] *= 4
    last = float(l) + float(np.sum(spans)) - 5.0 / 3.0
    times = float(l) + torch.cat((torch.zeros(1, dtype=torch.float64), torch.from_numpy(spans[:-1]).cumsum(0)))
    return torch.tensor(
        [[t, 0, 0] for t in range(l)]
        + [[t, y, x] for t in (float(l), last) for y in yh for x in xw]
        + [[l + t, 0, x] for x in (xw[0], xw[-1]) for t in range(audio_t)]
        + [[t, y, x] for t in times.tolist() for y in yh for x in xw], dtype=torch.float64,
    )


def _anchor_oracle(latents, seed):
    # evaluation.py: publisher first/last use consecutive default-stream draws
    # inside a fork; our private-generator implementation must match on CPU.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 7919)
        eps = [torch.randn(x.shape, device="cpu", dtype=torch.float32) for x in latents]
    rows = [_video_rows(0.999 * x.bfloat16().float() + (1.0 - 0.999) * n) for x, n in zip(latents, eps, strict=True)]
    return torch.cat(rows, dim=1), eps


@unittest.skipIf(torch is None, "CPU Torch and NumPy required for FL2VA oracles")
class FirstLastCPU(unittest.TestCase):
    def setUp(self):
        a = torch.arange(24 * 4 * 6, dtype=torch.float32).reshape(1, 1, 24, 6, 4)
        first = ((a % 93 - 42) / 57).transpose(-1, -2)
        last = ((a.reshape(1, 1, 24, 4, 6) % 89 - 25) / 71).flip(-1)
        prompt = (torch.arange(6 * 5120, dtype=torch.float32).reshape(6, 5120) % 37 / 32).bfloat16()
        self.inputs = dict(task="fl2va", keyframes=[{"anchor": "first", "latents": first}, {"anchor": "last", "latents": last}],
                           text_token_tags=torch.tensor([1, 0, 1, 0, 0, 1]), prompt_embeds=prompt,
                           target_latent_grid=(17, 4, 6), target_audio_latents=3, seed=SEED)

    def assert_bits(self, actual, expected):
        self.assertEqual((actual.shape, actual.dtype, actual.device), (expected.shape, expected.dtype, expected.device))
        self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))

    def test_first_last_every_packed_step_and_terminal_match_publisher_oracle(self):
        frames, h, w = self.inputs["target_latent_grid"]
        audio_t = self.inputs["target_audio_latents"]
        text = self.inputs["text_token_tags"]
        ln = text.numel()
        vs, aas = (1, frames, 24, h, w), (1, audio_t, 64)
        rpf = (h // 2) * (w // 2)
        n_cond, n_video, n_audio = 2 * rpf, rpf * frames, 2 * audio_t
        a_start = ln + n_cond
        v_start = a_start + n_audio
        total = v_start + n_video
        vi = torch.cat((torch.arange(ln, a_start), torch.arange(v_start, total)))
        ai = torch.arange(a_start, v_start)
        anchors = tuple(k["latents"] for k in self.inputs["keyframes"])
        expected_prefix, eps = _anchor_oracle(anchors, SEED)
        initial = torch.Generator(device="cpu").manual_seed(SEED)
        renoise = torch.Generator(device="cpu").manual_seed(SEED + 1)
        v = torch.randn(vs, dtype=torch.float32, generator=initial)
        a = torch.randn(aas, dtype=torch.float32, generator=initial)
        ladder = torch.tensor([1000, 750, 500, 250, 100, 40, 0], dtype=torch.float64) / 1000
        sv, sa = ((shift * ladder / (1 + (shift - 1) * ladder)).float() for shift in (12, 3))
        positions = _positions(ln, frames, h, w, audio_t)
        tags = torch.cat((text, torch.zeros(n_cond, dtype=torch.long), torch.full((n_audio,), 2),
                          torch.zeros(n_video, dtype=torch.long)))
        v_mask = torch.tensor([False] * n_cond + [True] * n_video)
        a_mask = torch.ones(n_audio, dtype=torch.bool)

        def external_velocity(shape, step, modulus):
            values = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
            # Nonuniform, reduced-dtype predictions check conversion and
            # order; the independent scheduler performs x0 math in FP32.
            return (((values % modulus) - 6) * (0.125 + step / 32)).bfloat16()

        trajectory = []
        for index in range(6):
            vv = external_velocity(vs, index, 17)
            av = external_velocity(aas, index, 13)
            trajectory.append((v, a, vv, av))
            vx = v + sv[index] * vv.float()
            ax = a + sa[index] * av.float()
            if index < 5:
                s_v, s_a = sv[index + 1], sa[index + 1]
                v = (1 - s_v) * vx + s_v * torch.randn(vs, dtype=torch.float32, generator=renoise)
                a = (1 - s_a) * ax + s_a * torch.randn(aas, dtype=torch.float32, generator=renoise)

        # These alternatives must actually disagree on the selected fixture.
        wrong_pure_fp32 = torch.cat([_video_rows(0.999 * x + (1.0 - 0.999) * n)
                                     for x, n in zip(anchors, eps, strict=True)], dim=1)
        wrong_post_bf16 = expected_prefix.bfloat16().float()
        wrong_second_draw = _video_rows(0.999 * anchors[1].bfloat16().float() + (1.0 - 0.999) * eps[0])
        self.assertFalse(torch.equal(expected_prefix, wrong_pure_fp32))
        self.assertFalse(torch.equal(expected_prefix, wrong_post_bf16))
        self.assertFalse(torch.equal(expected_prefix[:, rpf:], wrong_second_draw))
        calls = []

        def velocity(step):
            i = len(calls)
            self.assertEqual((step.index, step.sigma_video, step.sigma_audio), (i, float(sv[i]), float(sa[i])))
            calls.append(i)
            v_in, a_in, vv, av = trajectory[i]
            model = step.model_inputs
            self.assertEqual(set(model), {"hidden_states", "audio_hidden_states", "encoder_hidden_states", "timestep",
                                         "timestep_indices", "token_tags", "position_ids", "video_indices",
                                         "audio_indices", "text_indices", "return_dict"})
            self.assertIs(model["return_dict"], False)
            self.assert_bits(model["hidden_states"], torch.cat((expected_prefix, _video_rows(v_in)), dim=1))
            self.assert_bits(model["audio_hidden_states"], _audio_rows(a_in))
            self.assert_bits(model["encoder_hidden_states"][0], self.inputs["prompt_embeds"])
            self.assert_bits(model["position_ids"], positions)
            self.assert_bits(model["video_indices"], vi)
            self.assert_bits(model["audio_indices"], ai)
            self.assert_bits(model["text_indices"], torch.arange(ln))
            self.assert_bits(model["token_tags"], tags)
            self.assert_bits(step.video_update_mask, v_mask)
            self.assert_bits(step.audio_update_mask, a_mask)
            times = torch.full((total,), 1.0 - float(sv[i]), dtype=torch.float32)
            times[ln:a_start] = max(0.999, 1.0 - float(sv[i]))
            times[ai] = 1.0 - float(sa[i])
            ts, ix = torch.unique(times, sorted=True, return_inverse=True)
            self.assert_bits(model["timestep"], ts)
            self.assert_bits(model["timestep_indices"], ix)
            for name in ("hidden_states", "audio_hidden_states", "encoder_hidden_states"):
                model[name].fill_(float("nan"))
            for name in ("position_ids", "token_tags", "timestep", "timestep_indices", "text_indices"):
                model[name].zero_()
            step.video_update_mask.logical_not_()
            step.audio_update_mask.logical_not_()
            # NaNs in the discarded prefix test that only targets take part
            # in x0 construction and subsequent re-noise.
            prefix = torch.full((1, n_cond, 96), float("nan"), dtype=torch.bfloat16)
            return torch.cat((prefix, _video_rows(vv)), dim=1), _audio_rows(av)

        # Track device/dtype, draw sizes, generator reuse and no global RNG
        # mutation by the probe (not including the independent oracle above).
        original_rng = torch.random.get_rng_state().clone()
        original_python, original_numpy = random.getstate(), np.random.get_state()
        input_words = [x.clone() for x in (*anchors, self.inputs["prompt_embeds"], text)]
        real_randn = torch.randn
        draws = []

        def trace(shape, **kwargs):
            draws.append((tuple(shape), kwargs["generator"], kwargs["dtype"], kwargs.get("device")))
            return real_randn(shape, **kwargs)

        with patch.object(torch, "randn", side_effect=trace), patch.object(
                model_runtime, "prepare_fl2va_document", side_effect=AssertionError("legacy preparation must not run")):
            result = cpu.run_cpu_first_last_fl2va(**self.inputs, velocity_fixture=velocity)
        self.assertEqual(calls, list(range(6)))
        self.assertEqual((result.trajectory.generator_calls, result.trajectory.renoise_draws), (6, 10))
        self.assertEqual((result.augmentation_seed, result.augmentation_draws, result.initial_target_draws), (SEED + 7919, 2, 2))
        self.assertEqual([r.terminal for r in result.trajectory.records], [False] * 5 + [True])
        self.assertTrue(all(r.sigma_video > 0 and r.sigma_audio > 0 for r in result.trajectory.records))
        self.assertEqual([(shape, g.initial_seed(), dtype, dev) for shape, g, dtype, dev in draws],
                         [(vs, SEED, torch.float32, "cpu"), (aas, SEED, torch.float32, "cpu")]
                         + [(tuple(anchors[0].shape), SEED + 7919, torch.float32, "cpu")] * 2
                         + [(vs, SEED + 1, torch.float32, "cpu"), (aas, SEED + 1, torch.float32, "cpu")] * 5)
        self.assertEqual(len({id(g) for _, g, _, _ in draws}), 3)
        self.assertIs(draws[2][1], draws[3][1])
        self.assert_bits(result.trajectory.latents[0], vx)
        self.assert_bits(result.trajectory.latents[1], ax)
        self.assertEqual(result.layout.num_condition_video_rows, n_cond)
        self.assertEqual(result.layout.num_condition_audio_rows, 0)
        for current, original in zip((*anchors, self.inputs["prompt_embeds"], text), input_words, strict=True):
            self.assert_bits(current, original)
        self.assert_bits(torch.random.get_rng_state(), original_rng)
        self.assertEqual(random.getstate(), original_python)
        next_numpy = np.random.get_state()
        self.assertEqual(original_numpy[0], next_numpy[0])
        np.testing.assert_array_equal(original_numpy[1], next_numpy[1])
        self.assertEqual(original_numpy[2:], next_numpy[2:])

    @staticmethod
    def zeros(step):
        m = step.model_inputs
        return torch.zeros_like(m["hidden_states"]), torch.zeros_like(m["audio_hidden_states"])

    def assert_invalid_before_noise(self, reason, **updates):
        with patch.object(torch, "randn") as draws, self.assertRaisesRegex(cpu.CPUFL2VAError, reason):
            cpu.run_cpu_first_last_fl2va(**(self.inputs | {"velocity_fixture": self.zeros} | updates))
        draws.assert_not_called()

    def test_rejects_other_tasks_wrong_manifest_and_keyframe_order_or_role(self):
        first, last = self.inputs["keyframes"]
        for task in ("t2va", "i2va", "l2va", "ref2va"):
            with self.subTest(task=task):
                self.assert_invalid_before_noise("exact FL2VA", task=task)
        with patch.object(torch, "randn") as draws, self.assertRaises(contract.ContractError):
            cpu.run_cpu_first_last_fl2va(**self.inputs, velocity_fixture=self.zeros,
                                        manifest=contract.load_manifest("ref2va"))
        draws.assert_not_called()
        for seq in ((), [first], [last, first], [first, first], [first, last, last],
                    [first | {"_noised_rows": first["latents"]}, last],
                    [{"kind": "image", "video_latents": first["latents"]}, last]):
            with self.subTest(seq_len=len(seq)):
                self.assert_invalid_before_noise("first, last", keyframes=seq)

    def test_rejects_other_latent_dtypes_malformed_latents_and_nonfinite_policy_cast(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        k, last = self.inputs["keyframes"]
        x = k["latents"]
        fake_cpu = FakeTensorMode().from_tensor(x)
        self.assertEqual(fake_cpu.device.type, "cpu")
        invalid = [(x.bfloat16(), "dtype torch.float32"), (x.half(), "dtype torch.float32"),
                   (x.numpy(), "CPU strided"), (x.to_sparse(), "CPU strided"), (fake_cpu, "CPU strided"),
                   (torch.empty(x.shape, device="meta"), "CPU strided"), (x[0], "external shape"),
                   (x.transpose(-1, -2), "target grid"), (x.expand(2, -1, -1, -1, -1), "external shape"),
                   (torch.full_like(x, float("nan")), "must be finite"),
                   (torch.full_like(x, torch.finfo(torch.float32).max), "after the BF16 policy cast")]
        for i, (value, reason) in enumerate(invalid):
            with self.subTest(case=i):
                self.assert_invalid_before_noise(reason, keyframes=[k | {"latents": value}, last])

    def test_rejects_bad_geometry_prompt_tags_and_seed(self):
        for reason, updates in (
            ("positive", {"target_latent_grid": (2, 4, 0)}),
            ("2x2 patch", {"target_latent_grid": (3, 4, 5)}),
            ("packed-row budget", {"target_latent_grid": (cpu.MAX_CPU_PACKED_ROWS, 4, 6)}),
            ("positive", {"target_audio_latents": True}),
            ("prompt-row budget", {"text_token_tags": torch.zeros(cpu.MAX_CPU_PROMPT_ROWS + 1, dtype=torch.long)}),
            ("publisher text-token limit", {"text_token_tags": torch.ones(2049, dtype=torch.long)}),
            ("video/text tags", {"text_token_tags": torch.tensor([1, 2, 1, 1, 1, 1])}),
            ("dtype torch.bfloat16", {"prompt_embeds": self.inputs["prompt_embeds"].float()}),
            ("same text rows", {"prompt_embeds": self.inputs["prompt_embeds"][:2]}),
            ("must be finite", {"prompt_embeds": torch.full_like(self.inputs["prompt_embeds"], float("inf"))}),
            ("unsigned integer seed", {"seed": True}),
            ("unsigned integer seed", {"seed": -1}),
            ("room for seed", {"seed": (1 << 64) - 7919}),
        ):
            with self.subTest(change=tuple(updates)):
                self.assert_invalid_before_noise(reason, **updates)

    def test_publisher_sqrt_matches_fp64_layout_on_rare_bounded_grid(self):
        # On the CPU test platform 11684**0.5 is one ulp below np.sqrt(11684).
        # The complete packed FP64 grid must match the publisher, not the old
        # layout helper's power expression (which remains the default there).
        h, w = 46, 254
        anchors = tuple({"anchor": role, "latents": torch.zeros((1, 1, 24, h, w), dtype=torch.float32)}
                        for role in ("first", "last"))
        tags = self.inputs["text_token_tags"]
        expected = _positions(tags.numel(), 2, h, w, 1)
        calls = []

        def compare_positions(step):
            actual = step.model_inputs["position_ids"]
            self.assert_bits(actual, expected)
            calls.append(step.index)
            return self.zeros(step)

        cpu.run_cpu_first_last_fl2va(**(self.inputs | dict(
            keyframes=anchors, target_latent_grid=(2, h, w), target_audio_latents=1,
            velocity_fixture=compare_positions,
        )))
        self.assertEqual(calls, list(range(6)))

    def test_non_cpu_default_and_one_audio_latent_cannot_poison_state(self):
        # A single audio row per channel can be a view in the packer. The
        # explicit CPU inputs and independent callback copy must protect x0.
        def mutate(step):
            v, a = self.zeros(step)
            for item in step.model_inputs.values():
                if torch.is_tensor(item):
                    self.assertEqual(item.device.type, "cpu")
                    item.zero_()
            return v, a

        args = self.inputs | {"target_audio_latents": 1, "prompt_embeds": self.inputs["prompt_embeds"].unsqueeze(0)}
        baseline = cpu.run_cpu_first_last_fl2va(**args, velocity_fixture=self.zeros)
        with torch.device("meta"):
            checked = cpu.run_cpu_first_last_fl2va(**args, velocity_fixture=mutate)
        for got, expected in zip(checked.trajectory.latents, baseline.trajectory.latents, strict=True):
            self.assert_bits(got, expected)

    def test_velocity_must_be_full_pair_floating_cpu_and_finite_on_targets(self):
        def bad_shape(s):
            v, a = self.zeros(s)
            return v[:, s.video_update_mask], a

        def non_cpu(s):
            v, a = self.zeros(s)
            return v, torch.empty(a.shape, device="meta")

        def bad_dtype(s):
            v, a = self.zeros(s)
            return v, a.long()

        def bad_target(s):
            v, a = self.zeros(s)
            return v, a.fill_(float("inf"))

        for fixture, error, reason in (
            (bad_shape, cpu.CPUFL2VAError, "full row shape"),
            (non_cpu, cpu.CPUFL2VAError, "CPU strided"),
            (bad_dtype, cpu.CPUFL2VAError, "must be floating"),
            (lambda _: None, cpu.CPUFL2VAError, "return a pair"),
            (bad_target, model_runtime.RuntimeWiringError, "non-finite velocity"),
        ):
            with self.subTest(callback=fixture.__name__), self.assertRaisesRegex(error, reason):
                cpu.run_cpu_first_last_fl2va(**self.inputs, velocity_fixture=fixture)


if __name__ == "__main__":
    unittest.main()
