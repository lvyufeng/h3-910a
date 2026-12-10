"""Offline C70 admission, software NZ layout, and independent math tests."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import c58_decode_fa as c58, c64_fenced_decode_fa as c64
from . import c70_fenced_decoder_fa as c70, fa_plain_scratch as plain

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None


class Evidence(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent
        self.raw = (self.root / 'ts58_c64_20261210.json').read_bytes()

    def test_fenced_not_layout_identity_bound(self):
        artifact, rows = c70.prior_control(self.raw)
        self.assertEqual(artifact['object_sha256'], c64.OBJ_SHA)
        self.assertEqual(set(rows), set(c58.CASES))
        self.assertEqual(c70.BUDGET, 420)
        self.assertEqual(c70.MARGIN, 550)
        self.assertEqual(c70.COMMENT, '7581257942')
        self.assertEqual(c70.C64_SOURCE, c64._sha((self.root / 'c64_fenced_decode_fa.py').read_bytes()))
        self.assertEqual(c70.DECODE_SOURCE, c64._sha((self.root / 'decode_av.py').read_bytes()))
        with self.assertRaisesRegex(ValueError, 'registered C64'):
            c70.prior_control(self.raw + b' ')

    def test_different_pad_geometry_never_enters_from_prior(self):
        r = json.loads(self.raw)
        r['replay_artifact']['key_seq_limit'] -= 1
        bad = json.dumps(r).encode()
        with patch.object(c70, 'PRIOR_SHA', c64._sha(bad)), self.assertRaisesRegex(ValueError, 'wrong C64'):
            c70.prior_control(bad)

    def test_unqualified_c64_native_output_does_not_clear_gate(self):
        r = json.loads(self.raw)
        r['legs']['raw_both']['uniform']['raw_to_reported_word_differences'] = 1
        bad = json.dumps(r).encode()
        with patch.object(c70, 'PRIOR_SHA', c64._sha(bad)), self.assertRaisesRegex(ValueError, 'incomplete C64'):
            c70.prior_control(bad)

    def test_new_allocation_must_match_all_old_values(self):
        _, cases = c70.prior_control(self.raw)
        twin = json.loads(json.dumps(cases))
        self.assertTrue(c70.repeat_exact({'cases': cases}, {'cases': twin}))
        twin['poison_tail']['raw_l']['sha256'] = 'different'
        self.assertFalse(c70.repeat_exact({'cases': cases}, {'cases': twin}))


@unittest.skipIf(torch is None, 'CPU fixture needs Torch and NumPy')
class LayoutAndMath(unittest.TestCase):
    # Only a local evidence facade; no NPU tensor or runtime is imported.
    def meta_facade(self):
        facade = SimpleNamespace(device=lambda _: torch.device('cpu'), empty=torch.empty, float16=torch.float16,
                                 float32=torch.float32, strided=torch.strided)
        npu = SimpleNamespace(get_npu_format=lambda _: plain.ND_FORMAT)
        return facade, npu

    def test_d64_and_d128_exact_flat_backing_and_nz_word_offset(self):
        for d in (64, 128):
            with self.subTest(d=d):
                g = c58.Geometry(rows=48, live=39, heads=2, dim=d)
                t, npu = self.meta_facade()
                s = plain.PlainScratch.allocate(t, npu, g)
                proof = s.prove(t, npu)
                self.assertEqual(tuple(proof), plain.NAMES)
                for k in plain.NAMES:
                    self.assertEqual(s.bases[k].data_ptr(), s.views[k].data_ptr())
                    self.assertEqual(s.bases[k].nbytes, proof[k]['storage_bytes'])
                    self.assertEqual(s.bases[k].ndim, 1)
                x = np.arange(int(np.prod(g.shape)), dtype=np.uint16).reshape(g.shape).view(np.float16)
                x[0, 1, 16, 19] = -0.
                c64.copy_to_nz(torch.from_numpy(x), s.views['v'], g)
                actual = s.bases['v'].numpy().view(np.uint16)
                for h, r, j in ((0, 0, 0), (1, 16, 19), (0, 31, d-1), (1, 39, 33), (1, 47, 15)):
                    off = (((h*(d//16) + j//16)*(g.rows//16) + r//16)*16 + r%16)*16 + j%16
                    self.assertEqual(actual[off], x.view(np.uint16)[0, h, r, j])
                y = c64.torch_unpack(s.views['v'], g).numpy()
                np.testing.assert_array_equal(y.view(np.uint16), x.view(np.uint16))
        self.assertEqual(plain.packet_shapes(c58.Geometry(12992, 12990, 56, 128))['o'], (1, 56, 8, 812, 16, 16))

    def test_equal_logical_shape_does_not_accept_detached_or_reformatted_view(self):
        t, npu = self.meta_facade()
        g = c58.Geometry(rows=32, live=23, heads=2, dim=64)
        s = plain.PlainScratch.allocate(t, npu, g)
        original_view = s.views['o']
        s.views['o'] = original_view.clone()
        with self.assertRaisesRegex(ValueError, 'pointer changed: o'):
            s.prove(t, npu)
        s.views['o'] = original_view
        npu.get_npu_format = lambda x: 29 if x is original_view else plain.ND_FORMAT
        with self.assertRaisesRegex(ValueError, 'format.*o'):
            s.prove(t, npu)
        npu.get_npu_format = lambda x: plain.ND_FORMAT
        s.bases['k'], s.views['k'] = s.bases['q'], s.views['q']
        with self.assertRaisesRegex(ValueError, 'overlapping.*k'):
            s.prove(t, npu)

    def test_independent_vector_oracle_matches_separate_dense_keys_only(self):
        rng = np.random.default_rng(41)
        shape = (1, 3, 48, 64)
        live = 39
        a = [rng.normal(size=shape).astype(np.float16) for _ in range(3)]
        a[1][:, :, live:] = 16.
        a[2][:, :, live:] = -31.
        q, k, v = [torch.from_numpy(x) for x in a]
        anchors = ((0, 0), (1, 16), (2, 38))
        got = c70.vector_reference(torch, q, k, v, anchors=anchors, true_keys=live).numpy()
        # Independent FP64 dense equation, neither reuse live slices from torch
        # nor impose C58's analytic output populations on arbitrary operands.
        scaled = (a[0].astype(np.float64) / 8).astype(np.float16).astype(np.float64)
        logit = scaled @ a[1][:, :, :live].astype(np.float64).swapaxes(-1, -2)
        p = np.exp(logit - logit.max(axis=-1, keepdims=True))
        score = (p / p.sum(axis=-1, keepdims=True)) @ a[2][:, :, :live].astype(np.float64)
        expected = np.stack([score[0, h, i] for h, i in anchors])
        np.testing.assert_allclose(got, expected, atol=2e-7, rtol=0.)
        alternative = c70.vector_reference(torch, q, k, v, anchors=anchors, true_keys=shape[2]).numpy()
        self.assertGreater(float(np.max(np.abs(alternative - expected))), 1.)
        metrics = c70.row_metrics(torch, torch.from_numpy(got).half(), torch.from_numpy(got))
        self.assertTrue(metrics['passed'])
        self.assertGreater(metrics['mean_squared_error'], 0.)
        self.assertFalse(c70.row_metrics(torch, torch.zeros_like(torch.from_numpy(got)).half(), torch.from_numpy(got))['passed'])

    def test_frozen_tile_does_not_depend_on_global_rng_or_media(self):
        actual = c70.frozen_latent(np)
        self.assertEqual(actual.shape, (1, 24, 7, 16, 16))
        self.assertEqual(actual.dtype, np.dtype('<f4'))
        self.assertEqual(c64._sha(actual), c70.LATENT_SHA)
        self.assertLessEqual(float(np.abs(actual).max()), 1.5)
        self.assertEqual(c70.MAX_ABS, c58.ABS_ORACLE_LIMIT)


if __name__ == '__main__':
    unittest.main()
