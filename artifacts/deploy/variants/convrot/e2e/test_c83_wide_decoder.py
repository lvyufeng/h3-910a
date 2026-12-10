"""C83 CPU checks; no model weights, accelerator, or remote access."""
from pathlib import Path
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

from . import c70_fenced_decoder_fa as previous, c83_wide_decoder as c83

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None

HERE = Path(__file__).resolve().parent


class Admission(unittest.TestCase):
    def test_c77_exact_receipt_and_original_failed_absolute_cap(self):
        replay = previous
        pin = c83.pin
        a, prior = replay.prior_control((HERE / 'ts58_c64_20261210.json').read_bytes())
        old = pin.rejected_control(replay, (HERE / 'ts58_c70_20261210.json').read_bytes(), a, prior)
        raw = (HERE / 'ts58_c77_20261210.json').read_bytes()
        report = c83.c77_control(replay, raw, a, prior, old)
        self.assertGreater(report['max_abs'], c83.ABS)
        self.assertLess(report['max_row_relative_rmse'], c83.RRMSE)
        self.assertEqual(report['fenced_synthetic_passes'], 2)
        with self.assertRaisesRegex(ValueError, 'exact C77'):
            c83.c77_control(replay, raw + b' ', a, prior, old)
        tampered = json.loads(raw)
        tampered['actual_first_attention']['raw_calls']['clean']['oracle_error']['absolute_limit'] = .006
        b = json.dumps(tampered).encode()
        with patch.object(c83, 'C77_RECEIPT', c83.sha(b)), self.assertRaisesRegex(ValueError, 'fixed-threshold'):
            c83.c77_control(replay, b, a, prior, old)

    def test_fresh_case_registration_has_no_old_entry_authorization(self):
        files = sorted(c83.MANIFEST)
        table = {'c83': ('c83_wide_decoder', 420, 550, [])}
        key = SimpleNamespace(CASES=table, COMMENT='1', files={'c83': files}.__getitem__,
                              parent={'c83': c83.PARENT}.__getitem__, comment={'c83': '9991234'}.__getitem__)
        self.assertEqual(c83.case_registration(key), '9991234')
        key.comment = {'c83': c83.C77_COMMENT}.__getitem__
        with self.assertRaisesRegex(ValueError, 'distinct C83'):
            c83.case_registration(key)


@unittest.skipIf(torch is None, 'Torch and NumPy required for offline math')
class FixedMath(unittest.TestCase):
    def test_half_floor_matches_enumerated_finite_grid(self):
        rng = np.random.default_rng(83)
        e = np.arange(-25, 16, dtype=np.int32)
        edge = np.exp2(e).astype(np.float32)
        x = np.concatenate((edge, np.nextafter(edge, -np.inf, dtype=np.float32),
                            np.nextafter(edge, np.inf, dtype=np.float32),
                            np.ldexp(rng.uniform(.9, 1.9, 4096).astype(np.float32), rng.integers(-25, 17, 4096)),
                            np.array([100000., -70000., 65504., 65520., 0., -0., 4.001953125, 8.00390625], np.float32)))
        x = np.concatenate((x, -x)).astype(np.float32)
        grid = np.arange(0x7c00, dtype=np.uint16).view(np.float16).astype(np.float64)
        mag = np.abs(x.astype(np.float64))
        hi = np.searchsorted(grid, mag).clip(0, len(grid)-1)
        lo = (hi-1).clip(0, len(grid)-1)
        expected = np.minimum(np.abs(mag - grid[hi]), np.abs(mag - grid[lo])).astype(np.float32)
        np.testing.assert_array_equal(c83.half_floor(torch, torch.from_numpy(x)).numpy(), expected)
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            c83.half_floor(torch, torch.tensor([float('inf')], dtype=torch.float32))

    def test_unattainable_floor_remains_a_strict_rejection_not_exemption(self):
        ref = torch.tensor([[8.00390625, 4.001953125, 8.0, -8.00390625]], dtype=torch.float32)
        nearest = ref.half()
        baseline = nearest.clone()
        baseline[0, 2] = 8.0078125
        floor = c83.half_floor(torch, ref)
        ideal = c83.metrics(torch, previous, nearest, ref, floor)
        actual = c83.metrics(torch, previous, baseline, ref, floor)
        self.assertEqual((ideal['abs_violations'], ideal['nearest_half_floor_above_cap'],
                          ideal['abs_violations_where_half_could_pass']), (2, 2, 0))
        self.assertEqual((actual['abs_violations'], actual['nearest_half_floor_above_cap'],
                          actual['abs_violations_where_half_could_pass']), (3, 2, 1))
        self.assertFalse(actual['passed'])
        self.assertFalse(ideal['passed'])
        self.assertEqual(ideal['absolute_limit'], previous.MAX_ABS)
        self.assertEqual(ideal['candidate_not_nearest_half_count'], 0)

    @staticmethod
    def wide_cpu(t, a, b):
        assert a.dtype == b.dtype == t.float16 and a.ndim == b.ndim == 2
        assert all(n % 16 == 0 for n in (*a.shape, *b.shape))
        return a.float() @ b.float()

    def test_wide_tiles_match_independent_fp64_and_exact_ignore_poison(self):
        rng = np.random.default_rng(42)
        native = [rng.normal(size=(1, 2, 48, 64)).astype(np.float16) for _ in range(3)]
        live = 39
        q, k, v = [torch.from_numpy(x) for x in native]
        pk, pv = k.clone(), v.clone()
        pk[:,:,live:] = 64.
        pv[:,:,live:] = -29.
        args = dict(true_keys=live, authorize=lambda: True, mm=self.wide_cpu)
        row = {}
        with patch.object(c83, 'TILE', 16):
            out = c83.wide_attention(torch, q, k, v, row=row, **args)
            poison = c83.wide_attention(torch, q, pk, pv, row={}, **args)
        self.assertTrue(torch.equal(out.view(torch.int16), poison.view(torch.int16)))
        self.assertEqual((row['query_rows'], row['wide_mm_calls'], row['zero_cube_alignment_columns']), (78, 18, 9))
        scaled = (native[0][:,:,:live].astype(np.float64) / 8).astype(np.float16).astype(np.float64)
        dk, dv = [x[:,:,:live].astype(np.float64) for x in native[1:]]
        raw = scaled @ dk.swapaxes(-1, -2)
        p = np.exp(raw - raw.max(axis=-1, keepdims=True))
        reference = (p / p.sum(axis=-1, keepdims=True)) @ dv
        np.testing.assert_allclose(out.numpy(), reference, rtol=0, atol=c83.ABS)
        anchors = ((0,0), (1,16), (1,38))
        independent = c83.tree_reference(torch, q, k, v, anchors, live).numpy()
        np.testing.assert_allclose(independent, [reference[0,h,i] for h,i in anchors], rtol=0, atol=2e-7)
        with self.assertRaisesRegex(ValueError, 'lease expired before dense head'):
            c83.wide_attention(torch, q, k, v, row={}, **{**args, 'authorize': lambda: False})

    def test_wide_odd_boundary_all_analytic_modes(self):
        c58 = previous.c58
        g = c58.Geometry(48, 39, 2, 64)
        reference = None
        for name in c58.CASES:
            with self.subTest(case=name):
                inputs = [torch.from_numpy(x) for x in c58.fixture(np, name, g)]
                out = c83.wide_attention(torch, *inputs, true_keys=g.live, authorize=lambda: True, row={}, mm=self.wide_cpu)
                padded = np.zeros(g.shape, dtype=np.float16)
                padded[:,:,:g.live] = out.numpy()
                live = c58.inspect_output(np, name, padded, {}, g)
                if name == 'boundary':
                    reference = live.copy()
                elif name in ('poison_tail', 'boundary_repeat'):
                    self.assertEqual(c58._changed_half_words(np, reference, live), 0)
                elif name == 'boundary_neutral':
                    self.assertGreater(c58.boundary_effect(np, reference, live, g)['positive_query_min_abs_delta'], .65)


if __name__ == '__main__':
    unittest.main()
