"""Offline tests for the C123 layer-49 certificate analysis. No device, no weights.

The analysis module is pure arithmetic over pinned receipts. These tests pin the
inputs and check the derived claims, including that a tampered receipt is refused
rather than silently re-derived.
"""
import hashlib
import json
import unittest
from pathlib import Path

from . import analyze_c123_certificate as a

E = Path(__file__).resolve().parent


class Analysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = a.analyze(a.load())

    def test_inputs_are_the_pinned_originals(self):
        for name, h in {**a.RECEIPTS, **a.SOURCES}.items():
            self.assertEqual(hashlib.sha256((E / name).read_bytes()).hexdigest(), h, name)
        self.assertEqual(a.LIMIT_QK, 16384)
        self.assertEqual((a.D, a.TILE, a.UNIT, a.OPS), (128, 1024, 1 << 24, 272))
        self.assertEqual((a.N, a.LIVE, a.HEADS), (12992, 12990, 56))

    def test_exact_bound_reproduces_the_receipts(self):
        for step, site in self.out['layer49_sites'].items():
            n = site['max_product_sum_units2']
            self.assertAlmostEqual(site['cube_upper'], float(a.cube_bound(n)), places=9, msg=step)
            self.assertEqual(site['certifies'], a.cube_bound(n) <= a.LIMIT_QK, step)
        # The largest certifying product sum is an exact integer threshold.
        nmax = a.largest_certifying_n()
        self.assertLessEqual(a.cube_bound(nmax), a.LIMIT_QK)
        self.assertGreater(a.cube_bound(nmax + 1), a.LIMIT_QK)

    def test_refusal_is_one_layer_and_monotone(self):
        s0, s1, s2 = (self.out['layer49_sites'][k] for k in ('step0', 'step1', 'step2'))
        self.assertTrue(s0['certifies'] and s1['certifies'])
        self.assertFalse(s2['certifies'])
        self.assertLess(s0['max_product_sum_units2'], s1['max_product_sum_units2'])
        self.assertLess(s1['max_product_sum_units2'], s2['max_product_sum_units2'])
        self.assertGreater(self.out['growth']['step1_over_step0'], 1.09)
        self.assertGreater(self.out['growth']['step2_over_step1'], 1.11)

    def test_every_other_layer_keeps_a_large_margin(self):
        o = self.out['other_layers']
        self.assertGreater(o['margin_factor_below_limit'], 4.0)
        self.assertGreater(o['layer49_over_worst_other'], 4.0)
        self.assertEqual(o['worst_layer_index'], 3)
        # Only three sites carry a large live-key maximum, and 49 is the largest.
        outliers = o['live_k_max_outliers_above_64_step1']
        self.assertEqual([x['layer'] for x in outliers], [49, 45, 48])
        self.assertEqual(outliers[0]['live_k_max'], 376.0)

    def test_tiling_closed_less_than_half_the_gap(self):
        t = self.out['tiling_effect_at_refused_site']
        self.assertGreater(t['measured_tiling_gain_fraction'], 0.0)
        self.assertLess(t['measured_tiling_gain_fraction'], t['reduction_still_needed_fraction'])
        self.assertGreater(t['needed_over_measured_gain'], 1.5)

    def test_cost_model_reproduces_the_recorded_d2h_bytes(self):
        c = self.out['refinement_cost_model']
        self.assertTrue(c['matches_receipt'])
        self.assertEqual(c['receipt_extra_extrema_d2h_bytes'], 25600)
        # Finer partitions cost more host traffic, never less.
        ladder = c['ladder']
        self.assertEqual([r['tile_rows'] for r in ladder], [1024, 512, 256, 128, 64, 32, 16])
        costs = [r['refined_head_extra_d2h_bytes'] for r in ladder]
        self.assertEqual(costs, sorted(costs))
        self.assertEqual(ladder[0]['refined_head_extra_d2h_bytes'], (13 + 13) * 128 * 4)

    def test_projection_is_labelled_planning_only(self):
        fp = self.out['forward_projection_planning_only']
        self.assertIn('NOT a prediction', fp['warning'])
        for step, v in fp['projected_cube_upper'].items():
            self.assertGreater(v, a.LIMIT_QK, step)
        # Nothing here may be presented as a measurement.
        self.assertIn('no new execution', self.out['kind'])

    def test_ruled_out_remedies_are_recorded(self):
        d = self.out['decision']
        joined = ' '.join(d['explicitly_ruled_out'])
        self.assertIn('dense', joined)
        self.assertIn('loosening', joined)
        self.assertIn('cost model, not a measurement', joined)
        self.assertIn('separately reviewed', d['next_control'])
        self.assertIn('must not relax 16384', d['next_control'])

    def test_a_tampered_receipt_is_refused(self):
        data = a.load()
        data['walk-2.json']['layers'][49]['domain']['max_product_sum_units2'] = '1'
        with self.assertRaises(ValueError):
            a.analyze(data)
        data = a.load()
        data['walk-2.json']['layers'][49]['domain']['certified'] = True
        with self.assertRaises(ValueError):
            a.analyze(data)
        data = a.load()
        data['ts58_c123_20261210.json']['error'] = 'something else'
        with self.assertRaises(ValueError):
            a.analyze(data)


if __name__ == '__main__':
    unittest.main()
