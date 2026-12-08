"""Offline checks for the projection roofline floors."""
import json
from pathlib import Path
import unittest

if __package__:
    from . import roofline_floor as roof
else:
    import roofline_floor as roof

HERE = Path(__file__).resolve().parent


class Floors(unittest.TestCase):
    def test_weight_reads_are_negligible_compared_with_compute(self):
        read_4090 = float(roof.weight_read_s('rtx4090', 1))
        self.assertAlmostEqual(read_4090, 19_267_584_000 / 1.008e12, places=9)
        self.assertLess(read_4090, 0.02)
        self.assertGreater(float(roof.compute_s('rtx4090', 20_000, 1)), 1.0)
        self.assertAlmostEqual(float(roof.clip_floor_s('rtx4090', 20_000)), 58.3336, places=3)
        self.assertAlmostEqual(float(roof.clip_floor_s('ascend910a', 20_000)), 75.264, places=3)

    def test_forward_floor_is_the_larger_of_the_two_bounds(self):
        for tokens in (1, 8_000, 20_000, 30_000):
            memory = roof.Fraction(19_267_584_000) / roof._bytes_per_second('ascend910a')
            compute = roof.Fraction(2 * tokens * 19_267_584_000) / roof.Fraction(512 * 10 ** 12)
            self.assertEqual(roof.forward_floor_s('ascend910a', tokens), max(memory, compute))

    def test_peak_floor_ratio_is_the_vendor_throughput_ratio(self):
        ratio = roof.clip_floor_s('ascend910a', 20_000) / roof.clip_floor_s('rtx4090', 20_000)
        self.assertAlmostEqual(float(ratio), 660.6 / 512.0, places=9)
        self.assertAlmostEqual(float(ratio), 1.290234375, places=9)

    def test_implied_utilization_matches_the_floor_over_the_reference(self):
        self.assertAlmostEqual(float(roof.implied_utilization('rtx4090', 20_000, 150.0)),
                               58.3336 / 150.0, places=5)
        self.assertAlmostEqual(float(roof.implied_utilization('ascend910a', 20_000, 150.0)),
                               0.50176, places=5)
        self.assertGreater(float(roof.implied_utilization('rtx4090', 20_000, 100.0)),
                           float(roof.implied_utilization('rtx4090', 20_000, 150.0)))

    def test_parity_utilization_reports_tops_and_share(self):
        result = roof.parity_utilization(20_000, 150.0)
        self.assertEqual(result['required_tops'], 256.90112)
        self.assertEqual(result['required_fraction_of_vendor_peak'], 0.50176)
        self.assertEqual(result['device'], 'ascend910a')
        with self.assertRaises(ValueError):
            roof.parity_utilization(20_000, 0)

    def test_floors_table_is_monotone_and_labels_the_memory_bound(self):
        rows = roof.floors_table()
        self.assertEqual([row['tokens'] for row in rows], [8_000, 12_000, 16_000, 20_000, 30_000])
        for key in ('rtx4090_clip_floor_s', 'ascend910a_clip_floor_s'):
            values = [row[key] for row in rows]
            self.assertEqual(values, sorted(values))
        for row in rows:
            self.assertAlmostEqual(row['ratio_910a_over_4090'], 1.290234375, places=9)
            self.assertLess(row['memory_floor_per_forward_s'], 0.02)

    def test_bad_inputs_are_refused(self):
        with self.assertRaises(ValueError):
            roof.clip_floor_s('not-a-device', 20_000)
        with self.assertRaises(ValueError):
            roof.compute_s('rtx4090', 0)
        with self.assertRaises(ValueError):
            roof.implied_utilization('rtx4090', 20_000, 0)


class Receipt(unittest.TestCase):
    def test_committed_receipt_reproduces(self):
        committed = json.loads((HERE / 'roofline_floor_20261208.json').read_text())
        self.assertEqual(committed, roof.roofline_receipt())
        self.assertEqual(committed['inputs']['projection_weight_bytes'], 19_267_584_000)
        self.assertEqual(committed['inputs']['forwards_per_clip'], 50)
        self.assertTrue(all('not measured' in spec['source']
                            for spec in committed['inputs']['devices'].values()))
        self.assertLess(committed['memory_floor']['per_forward_s']['rtx4090'], 0.02)
        self.assertAlmostEqual(committed['reference_check']['implied_utilization']
                               ['rtx4090_at_20k_tokens'], 0.3889, places=4)
        self.assertAlmostEqual(committed['reference_check']['implied_utilization']
                               ['ascend910a_at_20k_tokens'], 0.50176, places=5)
        self.assertTrue(any('no measured performance' in line
                            for line in committed['not_claimable']))
        self.assertEqual(len(committed['unknown_inputs']), 4)

    def test_receipt_scope_excludes_non_projection_work(self):
        receipt = roof.roofline_receipt()
        self.assertIn('excludes attention', receipt['scope'])
        self.assertIn('norms', receipt['scope'])


if __name__ == '__main__':
    unittest.main()