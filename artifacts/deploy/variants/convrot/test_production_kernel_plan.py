"""Offline checks for the production projection shape and tile plan."""
import json
from pathlib import Path
import unittest

if __package__:
    from . import production_kernel_plan as plan
else:
    import production_kernel_plan as plan

HERE = Path(__file__).resolve().parent


class Shapes(unittest.TestCase):
    def test_four_kinds_reproduce_the_audited_totals_exactly(self):
        total = sum(k * n for k, n in plan.KINDS.values()) * plan.COPIES_PER_KIND
        self.assertEqual(total, plan.AUDITED_I8_ELEMENTS)
        self.assertEqual(sum(k * n for k, n in plan.KINDS.values()),
                         plan.AUDITED_BLOCK_ELEMENTS)
        self.assertEqual(plan.KINDS['qkv'], (5376, 21504))
        self.assertEqual(set(plan.KINDS), {'qkv', 'out', 'mlp_up', 'mlp_down'})

    def test_every_kind_matches_the_test_kernel_alignment(self):
        report = plan.alignment_report()
        for kind, row in report.items():
            with self.subTest(kind=kind):
                self.assertTrue(row['k_multiple_of_c0'])
                self.assertTrue(row['n_multiple_of_panel'])
        self.assertEqual(plan.PANEL, 64)
        self.assertEqual(plan.C0, 32)
        self.assertEqual(plan.N0, 16)
        self.assertEqual(plan.CORES, 24)

    def test_shapes_are_distinct_and_share_one_hidden_size(self):
        self.assertEqual({k for k, _ in plan.KINDS.values()}, {5376, 7168, 14336})
        self.assertEqual({n for _, n in plan.KINDS.values()}, {5376, 21504, 28672})
        self.assertEqual(plan.HIDDEN, 5376)
        self.assertEqual(plan.ATTENTION_WIDTH, 7168)
        self.assertEqual(plan.FFN, 14336)
        self.assertEqual(plan.KINDS['out'], (7168, 5376))
        self.assertEqual(plan.KINDS['mlp_up'], (5376, 28672))
        self.assertEqual(plan.KINDS['qkv'], (5376, 3 * 7168))


class Traffic(unittest.TestCase):
    def test_weight_passes_round_up_on_a_partial_tile(self):
        self.assertEqual(plan.weight_passes(20000, 512), 40)
        self.assertEqual(plan.weight_passes(20000, 256), 79)
        self.assertEqual(plan.weight_passes(20480, 512), 40)
        self.assertEqual(plan.weight_passes(16, 16), 1)
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                plan.weight_passes(bad, 256)
            with self.assertRaises(ValueError):
                plan.weight_passes(1000, bad)

    def test_traffic_scales_with_passes(self):
        one = plan.weight_traffic_gb(20000, 20000)
        self.assertAlmostEqual(float(one), 19.267584, places=6)
        self.assertAlmostEqual(float(plan.weight_traffic_gb(20000, 10000)
                                     / plan.weight_traffic_gb(20000, 20000)), 2.0, places=9)

    def test_minimum_tile_straddles_the_compute_floor(self):
        for tokens in (8000, 20000, 30000):
            tile = plan.minimum_tile_for_compute_bound(tokens)
            self.assertEqual(tile, 256)
            self.assertLessEqual(plan.weight_traffic_s(tokens, tile),
                                 plan.compute_floor_s(tokens))
            if tile > 1:
                self.assertGreater(plan.weight_traffic_s(tokens, tile // 2),
                                   plan.compute_floor_s(tokens))

    def test_sixteen_row_kernel_is_not_a_production_tile(self):
        verdict = plan.test_kernel_viability(20000)
        self.assertFalse(verdict['usable'])
        self.assertEqual(verdict['passes'], 1250)
        self.assertAlmostEqual(verdict['traffic_over_compute'], 13.33, places=2)
        self.assertGreater(verdict['traffic_s'], 10)

    def test_tile_policy_covers_every_scenario(self):
        rows = plan.tile_policy()
        self.assertEqual([row['tokens'] for row in rows], list(plan.TOKENS_SCENARIOS))
        for row in rows:
            self.assertEqual(row['minimum_tile_for_compute_bound'], 256)
            self.assertFalse(plan.test_kernel_viability(row['tokens'])['usable'])


class Receipt(unittest.TestCase):
    def test_committed_receipt_reproduces(self):
        committed = json.loads((HERE / 'production_kernel_plan_20261208.json').read_text())
        self.assertEqual(committed, plan.production_kernel_plan_receipt())
        self.assertTrue(committed['derivation']['exact'])
        self.assertEqual(committed['derivation']['reproduced_block_elements'], 385_351_680)
        self.assertEqual(len(committed['open_inputs']), 3)
        self.assertTrue(any('no kernel was generated' in line
                            for line in committed['not_claimable']))

    def test_receipt_names_the_test_artifact_and_its_purpose(self):
        receipt = plan.production_kernel_plan_receipt()
        self.assertEqual(receipt['test_kernel']['shape_mkn'], [16, 5376, 21504])
        self.assertIn('not a production tile', receipt['test_kernel']['note'])


if __name__ == '__main__':
    unittest.main()