"""Offline Torch/NumPy oracles for the single-image Pika publisher seam.

Oracles are local reproductions of the cited pinned operations, not calls to
our production helpers or a private checkpoint. No GPU, VAE or DiT is loaded.
"""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pika_contract as contract
import pika_ref2va_cpu as cpu
from pika_ref2va_candidate import Ref2VAError

try:
    import numpy as np
    import torch
except ImportError:
    np = None
    torch = None


SEED = 141


def oracle_video_rows(x):
    # Explicit per-cell indexing, independent of our reshape/permute helpers.
    _, frames, _, h, w = x.shape
    return torch.stack([x[0, f, :, i:i+2, j:j+2].reshape(-1)
                        for f in range(frames) for i in range(0, h, 2) for j in range(0, w, 2)])[None]


def oracle_audio_rows(x):
    return torch.cat((x[..., :32], x[..., 32:]), dim=1)


def oracle_anchor(x, seed):
    # evaluation.py:24-46 + wrapper.py:80-94 (Pika f961d7ed): the first
    # default-stream FP32 external-layout draw inside the augmentation scope.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 7919)
        eps = torch.randn(x.shape, dtype=torch.float32, device="cpu")
    return oracle_video_rows(.999 * x + (1.0 - .999) * eps)


def oracle_positions(text_len, reference_hw, target_geometry, audio_t):
    # Diffusers 3a2f35d4 before_denoise.py:76-132, 627-721:
    # np.linspace on FP64 grid; temporal cumsum BEFORE adding the origin.
    def frame_grid(h, w):
        area = np.sqrt(h * w)
        axes = []
        for dim in (h, w):
            ratio = dim / area
            start = (1 - ratio) / 2
            axes.append(np.linspace(start, start + ratio, dim // 2, endpoint=False) * 32)
        yy, xx = np.meshgrid(*axes, indexing="ij")
        return np.stack([yy.ravel(), xx.ravel()], axis=-1), axes[1]

    ref_grid, _ = frame_grid(*reference_hw)
    frames, h, w = target_geometry
    target_grid, width = frame_grid(h, w)
    spans = torch.tensor([(5. / 3.) * (1, 4, 4, 4, 4)[i % 5] for i in range(frames)], dtype=torch.float64)
    origin = float(text_len + 1)
    frame_times = origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])
    return torch.tensor(
        [[i, 0, 0] for i in range(text_len)]
        + [[text_len, y, x] for y, x in ref_grid]
        + [[origin + i, 0, x] for x in (width[0], width[-1]) for i in range(audio_t)]
        + [[t, y, x] for t in frame_times.tolist() for y, x in target_grid], dtype=torch.float64)


@unittest.skipIf(torch is None, "CPU Torch and NumPy required for the publisher oracles")
class SingleImageTorchTests(unittest.TestCase):
    def setUp(self):
        self.image = ((torch.arange(24 * 4 * 6, dtype=torch.float32).reshape(1, 1, 24, 6, 4) % 71) / 67).transpose(-1, -2)
        self.fixture = dict(task="ref2va", references=[{"kind": "image", "video_latents": self.image}],
                            text_token_tags=torch.tensor([1, 0, 1]),
                            prompt_embeds=torch.zeros(3, 5120, dtype=torch.bfloat16),
                            target_latent_grid=(7, 4, 8), target_audio_latents=3, seed=SEED)

    def assert_bits(self, observed, expected):
        self.assertEqual((observed.shape, observed.dtype, observed.device), (expected.shape, expected.dtype, expected.device))
        self.assertTrue(torch.equal(observed.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))

    def good_velocity(self, step):
        return (torch.zeros_like(step.model_inputs['hidden_states']),
                torch.zeros_like(step.model_inputs['audio_hidden_states']))

    def test_anchor_matches_seeded_first_external_draw_not_packed_draw(self):
        states = (torch.random.get_rng_state().clone(), random.getstate(), np.random.get_state())
        image = self.image.clone()
        anchor = cpu.prepare_cpu_image_anchor(self.image, seed=SEED)
        self.assert_bits(anchor, oracle_anchor(self.image, SEED))
        self.assert_bits(image, self.image)
        self.assert_bits(torch.random.get_rng_state(), states[0])
        self.assertEqual(random.getstate(), states[1])
        next_np_state = np.random.get_state()
        self.assertEqual(states[2][0], next_np_state[0])
        np.testing.assert_array_equal(states[2][1], next_np_state[1])
        self.assertEqual(states[2][2:], next_np_state[2:])
        wrong_eps = torch.randn(anchor.shape, dtype=torch.float32, generator=torch.Generator().manual_seed(SEED + 7919))
        self.assertFalse(torch.equal(anchor, .999 * oracle_video_rows(self.image) + (1. - .999) * wrong_eps))
        self.assertFalse(torch.equal(anchor, cpu.prepare_cpu_image_anchor(self.image, seed=SEED + 1)))

    def test_six_step_media_states_and_layout_match_independent_oracles(self):
        frames, h, w = self.fixture['target_latent_grid']
        a_t = self.fixture['target_audio_latents']
        text = self.fixture['text_token_tags']
        anchor = oracle_anchor(self.image, SEED)
        n = anchor.shape[1]
        vn, an = frames * h * w // 4, 2 * a_t
        audio_start = text.numel() + n
        video_start = audio_start + an
        v_index = torch.tensor(list(range(text.numel(), audio_start)) + list(range(video_start, video_start + vn)))
        a_index = torch.arange(audio_start, video_start)
        target_positions = oracle_positions(text.numel(), self.image.shape[-2:], (frames, h, w), a_t)
        # Use the publisher's Float64 arithmetic, then FP32 ladder cast.
        base = torch.tensor([1000, 750, 500, 250, 100, 40, 0], dtype=torch.float64) / 1000
        sigmas_v, sigmas_a = ((s * base) / (1 + (s - 1) * base) for s in (12, 3))
        sigmas_v, sigmas_a = sigmas_v.float(), sigmas_a.float()
        v_shape = (1, frames, 24, h, w)
        a_shape = (1, a_t, 64)
        calls = []

        def velocity(label, step, shape):
            # Nonconstant external predictions exercise output gather order and
            # the inversion, not merely a uniform tensor passed through both.
            volume = int(np.prod(shape))
            return (torch.arange(volume, dtype=torch.float32).reshape(shape) % (17 if label == 'video' else 13) - 6) * (.125 + step / 16)

        trajectory = []
        g0 = torch.Generator().manual_seed(SEED)
        rn = torch.Generator().manual_seed(SEED + 1)
        v, a = (torch.randn(shape, dtype=torch.float32, generator=g0) for shape in (v_shape, a_shape))
        for i in range(6):
            trajectory.append((v, a))
            vx = v + sigmas_v[i] * velocity('video', i, v_shape)
            ax = a + sigmas_a[i] * velocity('audio', i, a_shape)
            if i < 5:
                sv, sa = sigmas_v[i + 1], sigmas_a[i + 1]
                v = (1 - sv) * vx + sv * torch.randn(v_shape, dtype=torch.float32, generator=rn)
                a = (1 - sa) * ax + sa * torch.randn(a_shape, dtype=torch.float32, generator=rn)

        def fake_velocity(step):
            i = len(calls)
            self.assertEqual(step.index, i)
            calls.append(i)
            v_in, a_in = trajectory[i]
            model = step.model_inputs
            self.assertEqual(step.sigma_video, float(sigmas_v[i]))
            self.assertEqual(step.sigma_audio, float(sigmas_a[i]))
            self.assert_bits(model['hidden_states'], torch.cat((anchor, oracle_video_rows(v_in)), dim=1))
            self.assert_bits(model['audio_hidden_states'], oracle_audio_rows(a_in))
            self.assert_bits(model['encoder_hidden_states'][0], self.fixture['prompt_embeds'])
            self.assert_bits(model['video_indices'], v_index)
            self.assert_bits(model['audio_indices'], a_index)
            self.assert_bits(model['text_indices'], torch.arange(text.numel()))
            self.assert_bits(model['token_tags'], torch.cat((text, torch.zeros(n, dtype=torch.long),
                                                            torch.full((an,), 2), torch.zeros(vn, dtype=torch.long))))
            self.assert_bits(model['position_ids'], target_positions)
            self.assert_bits(step.video_update_mask, torch.tensor([False] * n + [True] * vn))
            self.assert_bits(step.audio_update_mask, torch.ones(an, dtype=torch.bool))
            values = torch.full((video_start + vn,), 1.0 - float(sigmas_v[i]), dtype=torch.float32)
            values[v_index[:n]] = .999
            values[a_index] = 1.0 - float(sigmas_a[i])
            unique, inverse = torch.unique(values, sorted=True, return_inverse=True)
            self.assert_bits(model['timestep'], unique)
            self.assert_bits(model['timestep_indices'], inverse)
            # Try to corrupt the callback's view. Its image prefix and layout
            # copies must not write into the cached anchor or any future inputs.
            model['hidden_states'].fill_(float('nan'))
            model['audio_hidden_states'].fill_(float('nan'))
            model['encoder_hidden_states'].fill_(float('nan'))
            model['position_ids'].zero_()
            model['token_tags'].zero_()
            step.video_update_mask.logical_not_()
            full_v = torch.cat((torch.full_like(anchor, float('nan')), oracle_video_rows(velocity('video', i, v_shape))), dim=1)
            return full_v, oracle_audio_rows(velocity('audio', i, a_shape))

        true_randn = torch.randn
        draw_log = []

        def traced_randn(shape, **kwargs):
            draw_log.append((tuple(shape), kwargs['generator'].initial_seed(), kwargs['dtype'], kwargs.get('device')))
            return true_randn(shape, **kwargs)

        with patch.object(torch, 'randn', side_effect=traced_randn):
            result = cpu.run_cpu_single_image_ref2va(**self.fixture, velocity_fixture=fake_velocity)
        self.assertEqual(calls, list(range(6)))
        self.assertEqual((result.trajectory.generator_calls, result.trajectory.renoise_draws), (6, 10))
        self.assertEqual((result.augmentation_seed, result.augmentation_draws, result.initial_target_draws), (SEED + 7919, 1, 2))
        self.assertEqual(draw_log, [(tuple(self.image.shape), SEED + 7919, torch.float32, 'cpu'),
                                    (v_shape, SEED, torch.float32, 'cpu'), (a_shape, SEED, torch.float32, 'cpu')]
                         + [(v_shape, SEED + 1, torch.float32, 'cpu'), (a_shape, SEED + 1, torch.float32, 'cpu')] * 5)
        self.assertEqual([x.terminal for x in result.trajectory.records], [False] * 5 + [True])
        self.assert_bits(result.trajectory.latents[0], vx)
        self.assert_bits(result.trajectory.latents[1], ax)

    def test_rejects_other_tasks_wrong_manifest_and_pre_noised_or_mixed_references(self):
        data = dict(self.fixture, velocity_fixture=self.good_velocity)
        other_manifest = contract.load_manifest('fl2va')
        with self.assertRaises(contract.ContractError):
            cpu.run_cpu_single_image_ref2va(**data, manifest=other_manifest)
        for updates in ({'task': 'fl2va'}, {'references': []}, {'references': self.fixture['references'] * 2},
                        {'references': [{'kind': 'audio', 'audio_latents': self.image}]},
                        {'references': [{'kind': 'video', 'video_latents': self.image}]},
                        {'references': [{'kind': 'image', 'video_latents': self.image, '_noised_rows': self.image}]},
                        {'references': [{'anchor': 'first', 'latents': self.image}]}):
            with self.subTest(updates=list(updates)), self.assertRaises(Ref2VAError):
                cpu.run_cpu_single_image_ref2va(**(data | updates))

    def test_rejects_forged_latent_precision_shape_seed_and_device(self):
        nan = self.image.clone()
        nan[0, 0, 0, 0, 0] = float('nan')
        for x in (self.image.half(), self.image.bfloat16(), self.image.transpose(1, 2), self.image[..., :3], nan,
                  self.image.expand(1, 2, -1, -1, -1), torch.empty(tuple(self.image.shape), device='meta')):
            with self.subTest(shape=tuple(x.shape), dtype=x.dtype, device=x.device), self.assertRaises(Ref2VAError):
                cpu.prepare_cpu_image_anchor(x, seed=SEED)
        for seed in (True, -1, 1 << 64, (1 << 64) - 7919):
            with self.subTest(seed=seed), self.assertRaises(Ref2VAError):
                cpu.prepare_cpu_image_anchor(self.image, seed=seed)

    def test_is_cpu_even_under_non_cpu_torch_default_device(self):
        def fixture(step):
            for value in (*step.model_inputs.values(), step.video_update_mask, step.audio_update_mask):
                if torch.is_tensor(value):
                    self.assertEqual(value.device.type, 'cpu')
            return self.good_velocity(step)

        # Meta is an allocation canary, not a GPU/NPU operation.
        with torch.device('meta'):
            result = cpu.run_cpu_single_image_ref2va(**self.fixture, velocity_fixture=fixture)
        self.assertTrue(all(x.device.type == 'cpu' for x in result.trajectory.latents))

    def test_rejects_bad_prompt_or_geometry_before_sampling(self):
        data = dict(self.fixture, velocity_fixture=self.good_velocity)
        for change in ({'text_token_tags': torch.tensor([1, 2, 1])}, {'prompt_embeds': self.fixture['prompt_embeds'].float()},
                       {'text_token_tags': torch.ones(cpu.MAX_CPU_PROMPT_ROWS + 1, dtype=torch.long)},
                       {'target_latent_grid': (7, 3, 4)}, {'target_latent_grid': (cpu.MAX_CPU_PACKED_ROWS, 4, 4)},
                       {'target_audio_latents': True}):
            with self.subTest(change=list(change)), self.assertRaises(Ref2VAError), patch.object(torch, 'randn') as draws:
                cpu.run_cpu_single_image_ref2va(**(data | change))
            draws.assert_not_called()

    def test_rejects_target_only_video_velocity_and_non_finite_target(self):
        def bad_shape(step):
            v, a = self.good_velocity(step)
            return v[:, ~step.video_update_mask], a

        with self.assertRaisesRegex(Ref2VAError, 'fixture must return full'):
            cpu.run_cpu_single_image_ref2va(**self.fixture, velocity_fixture=bad_shape)

        def bad_audio(step):
            v, a = self.good_velocity(step)
            return v, a.fill_(float('inf'))

        with self.assertRaisesRegex(Ref2VAError, 'target predictions must be finite'):
            cpu.run_cpu_single_image_ref2va(**self.fixture, velocity_fixture=bad_audio)


if __name__ == '__main__':
    unittest.main()
