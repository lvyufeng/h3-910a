"""Offline checks for the per-card HBM budget. Bytes only; nothing is measured."""
import json
from pathlib import Path
import unittest

if __package__:
    from . import hbm_budget as hbm
else:
    import hbm_budget as hbm

HERE = Path(__file__).resolve().parent


class Activations(unittest.TestCase):
    def test_named_tensors_are_exact(self):
        tensors = hbm.activation_tensors()
        tokens = hbm.TOKENS
        self.assertEqual(tokens, 11_378)
        self.assertEqual(tensors['hidden'], tokens * 5376 * 2)
        self.assertEqual(tensors['qkv'], tokens * 21504 * 2)
        self.assertEqual(tensors['attention_out'], tokens * 7168 * 2)
        self.assertEqual(tensors['mlp_wide'], tokens * 28672 * 2)
        self.assertEqual(tensors['attention_scores'], 56 * tokens * 128 * 2)
        self.assertEqual(tensors['hidden'], 122_336_256)
        self.assertEqual(tensors['mlp_wide'], 652_460_032)

    def test_temporary_allowance_multiplies_the_sum(self):
        base = sum(hbm.activation_tensors().values())
        self.assertEqual(hbm.activation_bytes(), int(base * 1.5))
        self.assertEqual(hbm.activation_bytes(temporary_factor=1), base)
        with self.assertRaises(ValueError):
            hbm.activation_bytes(temporary_factor=0.5)

    def test_fp32_activations_are_bigger(self):
        self.assertEqual(hbm.activation_bytes(dtype_bytes=4), 2 * hbm.activation_bytes())
        with self.assertRaises(ValueError):
            hbm.activation_bytes(tokens=0)


class Budget(unittest.TestCase):
    def test_ascend_card_holds_the_whole_dit(self):
        entry = hbm.budget('ascend910a')
        self.assertTrue(entry['fits_all_resident'])
        self.assertEqual(entry['weights_bytes'], 20_970_284_192)
        self.assertEqual(entry['capacity_bytes'], 32_000_000_000)
        self.assertEqual(entry['footprint_bytes'],
                         entry['weights_bytes'] + entry['activations_bytes'] + entry['reserved_bytes'])
        self.assertEqual(entry['margin_bytes'], 6_644_158_816)
        self.assertAlmostEqual(entry['fill_fraction'], 0.79237, places=5)

    def test_a_4090_cannot_hold_it_which_is_why_it_streams(self):
        entry = hbm.budget('rtx4090')
        self.assertFalse(entry['fits_all_resident'])
        self.assertEqual(entry['capacity_bytes'], 24_000_000_000)
        self.assertLess(entry['margin_bytes'], 0)
        self.assertEqual(hbm.budget('ascend910a')['footprint_bytes'], entry['footprint_bytes'])

    def test_fp32_path_still_fits_the_910a(self):
        entry = hbm.budget('ascend910a', dtype_bytes=4)
        self.assertTrue(entry['fits_all_resident'])
        self.assertGreater(entry['margin_bytes'], 0)
        self.assertLess(entry['margin_bytes'], hbm.budget('ascend910a')['margin_bytes'])

    def test_unknown_device_is_refused(self):
        with self.assertRaises(ValueError):
            hbm.budget('some-gpu')
        with self.assertRaises(ValueError):
            hbm.all_resident_footprint('some-gpu')


class Streaming(unittest.TestCase):
    def test_streamed_traffic_uses_the_pinned_layout_numbers(self):
        streamed = hbm.streamed_traffic_per_clip()
        self.assertEqual(streamed['streamed_per_forward'], 15_494_380_800)
        self.assertEqual(streamed['streamed_per_clip'], 774_719_040_000)
        self.assertEqual(streamed['resident_footprint'], 5_475_903_392)
        self.assertEqual(hbm.streamed_traffic_per_clip(50)['streamed_per_clip'], 0)

    def test_stream_time_scales_with_bandwidth(self):
        per_clip = 774_719_040_000
        self.assertAlmostEqual(float(hbm.stream_time_s(12, per_clip)), 64.55992, places=5)
        self.assertAlmostEqual(float(hbm.stream_time_s(25, per_clip)), 30.9887616, places=5)
        with self.assertRaises(ValueError):
            hbm.stream_time_s(0, per_clip)

    def test_options_table_states_both_recipes(self):
        table = hbm.options_table()
        self.assertEqual([row['pcie_gbps'] for row in table['rows']], [8, 12, 16, 25])
        for row in table['rows']:
            self.assertGreater(row['streamed_s_per_clip'], 0)
            self.assertEqual(row['all_resident_s_per_clip'], 0.0)
        self.assertTrue(table['all_resident']['fits_all_resident'])
        self.assertFalse(table['streamed']['resident_footprint'] == 0)


class Receipt(unittest.TestCase):
    def test_committed_receipt_reproduces(self):
        committed = json.loads((HERE / 'hbm_budget_20261208.json').read_text())
        self.assertEqual(committed, hbm.hbm_budget_receipt())
        self.assertTrue(committed['ascend910a_all_resident']['fits_all_resident'])
        self.assertFalse(committed['rtx4090_all_resident']['fits_all_resident'])
        self.assertEqual(committed['streaming_option']['streamed_per_clip'], 774_719_040_000)
        self.assertEqual(len(committed['unknown_inputs']), 4)
        self.assertEqual(len(committed['not_claimable']), 3)

    def test_receipt_never_turns_bytes_into_a_timing(self):
        receipt = hbm.hbm_budget_receipt()
        text = ' '.join(receipt['not_claimable']).lower()
        self.assertIn('no measurement', text)
        self.assertIn('no timing', text)


if __name__ == '__main__':
    unittest.main()