"""Offline checks for the K-chunked L1 plan."""
import json
from pathlib import Path
import unittest

if __package__:
    from . import production_l1_plan as plan
else:
    import production_l1_plan as plan

HERE = Path(__file__).resolve().parent


class Bytes(unittest.TestCase):
    def test_formula_and_errors(self):
        self.assertEqual(plan.l1_bytes(16, 5376), 16 * 5376 + 64 * 5376)
        self.assertEqual(plan.l1_bytes(16, 5376), 430_080)
        self.assertEqual(plan.l1_bytes(256, 256), 256 * 256 + 64 * 256)
        for bad in ((0, 256), (256, 0), (-1, 16)):
            with self.assertRaises(ValueError):
                plan.l1_bytes(*bad)

    def test_proven_datapoint_is_the_b05_local_footprint(self):
        self.assertEqual(plan.B05_PROVEN_L1_BYTES,
                         plan.B05_X_L1_BYTES + plan.B05_W_L1_BYTES)
        self.assertEqual(plan.B05_PROVEN_L1_BYTES, 430_080)
        self.assertEqual(plan.l1_bytes(plan.B05_M, plan.B05_K), plan.B05_PROVEN_L1_BYTES)
        self.assertEqual(plan.B05_X_L1_BYTES, plan.B05_M * plan.B05_K)
        self.assertEqual(plan.B05_W_L1_BYTES, plan.B05_PANEL * plan.B05_K)

    def test_k_chunk_must_divide_k(self):
        self.assertEqual(plan.k_iterations(5376, 256), 21)
        self.assertEqual(plan.k_iterations(7168, 256), 28)
        self.assertEqual(plan.k_iterations(14336, 256), 56)
        with self.assertRaises(ValueError):
            plan.k_iterations(5376, 512)      # 10.5 chunks
        with self.assertRaises(ValueError):
            plan.k_iterations(5376, 0)


class Scheduling(unittest.TestCase):
    def test_every_production_tile_fits_the_proven_budget(self):
        for name, K in plan.SHAPES.items():
            for M in plan.M_TILES:
                with self.subTest(shape=name, M=M):
                    row = plan.schedule(M, K)
                    self.assertTrue(row['fits'])
                    self.assertLessEqual(row['l1_bytes'], plan.B05_PROVEN_L1_BYTES)
                    self.assertEqual(row['k_iterations'] * row['k_chunk'], K)
                    self.assertEqual(row['l1_bytes'], plan.l1_bytes(M, row['k_chunk']))

    def test_larger_tiles_choose_smaller_chunks(self):
        K = plan.SHAPES['qkv']
        chunks = [plan.schedule(M, K)['k_chunk'] for M in plan.M_TILES]
        self.assertEqual(chunks, sorted(chunks, reverse=True))

    def test_known_choices_for_the_256_and_512_tiles(self):
        expected = {('qkv', 256): 1344, ('out', 256): 896,
                    ('mlp_up', 256): 1344, ('mlp_down', 256): 896,
                    ('qkv', 512): 384, ('out', 512): 512,
                    ('mlp_up', 512): 384, ('mlp_down', 512): 512}
        for (shape, M), chunk in expected.items():
            with self.subTest(shape=shape, M=M):
                self.assertEqual(plan.schedule(M, plan.SHAPES[shape])['k_chunk'], chunk)

    def test_unproven_budgets_only_ever_relax_the_constraint(self):
        table = plan.budget_table()
        self.assertTrue(table)
        for entry in table:
            proven = entry['per_target_budget']['proven_b05']['smallest_fitting_k_chunk']
            half = entry['per_target_budget']['512k_assumption']['smallest_fitting_k_chunk']
            full = entry['per_target_budget']['1m_assumption']['smallest_fitting_k_chunk']
            self.assertIsNotNone(proven)
            self.assertLessEqual(half, proven)     # smaller chunk = easier budget
            self.assertLessEqual(full, half)

    def test_no_fit_is_reported_rather_than_faked(self):
        with self.assertRaises(ValueError):
            plan.schedule(4096, plan.SHAPES['mlp_down'], budget=64)


class Receipt(unittest.TestCase):
    def test_committed_receipt_reproduces(self):
        committed = json.loads((HERE / 'production_l1_plan_20261208.json').read_text())
        self.assertEqual(committed, plan.l1_plan_receipt())
        rows = committed['plan_within_the_proven_budget']
        self.assertEqual(len(rows), 16)
        self.assertTrue(all(row['within_proven_b05_budget'] for row in rows))
        self.assertEqual(len(committed['open_items']), 3)
        self.assertEqual(len(committed['not_claimable']), 3)
        self.assertEqual(committed['verified_datapoint']['proven_l1_bytes'], 430_080)

    def test_receipt_states_the_unproven_capacity(self):
        receipt = plan.l1_plan_receipt()
        self.assertIn('was never measured', ' '.join(receipt['open_items']))
        self.assertIn('not_claimable', receipt)
        self.assertIn('no kernel was generated', ' '.join(receipt['not_claimable']))


if __name__ == '__main__':
    unittest.main()