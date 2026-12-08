"""Offline checks for the bandwidth/throughput requirement model."""
import json
from pathlib import Path
import unittest

if __package__:
    from . import capacity_model as model
else:
    import capacity_model as model

HERE = Path(__file__).resolve().parent


class Payload(unittest.TestCase):
    def test_payload_split_matches_the_audited_receipt(self):
        baseline = json.loads((HERE / 'ts133_baseline_20261207.json').read_text())
        self.assertEqual(model.DIT_PAYLOAD, baseline['dit']['payload_bytes_by_dtype'])
        self.assertEqual(model.DIT_FILE_BYTES, baseline['dit']['original_host_hashed_bytes'])
        self.assertEqual(model.HEADER_BYTES, baseline['dit']['header_bytes'])
        self.assertEqual(model.HEADER_FRAMING + model.PAYLOAD_TOTAL, model.DIT_FILE_BYTES)
        kinds = baseline['dit']['quantized_projection_copies_per_kind']
        self.assertEqual(kinds, model.BLOCKS)
        self.assertEqual(model.PROJECTIONS_PER_BLOCK, 4)
        self.assertEqual(model.I8_COPIES, 4 * kinds)
        self.assertEqual(model.I8_COPIES, model.BLOCKS * model.PROJECTIONS_PER_BLOCK)
        self.assertEqual(model.I8_COPIES, 200)

    def test_projection_and_block_sizes_are_exact_integers(self):
        self.assertEqual(model.projection_bytes(), 96_337_920)
        self.assertEqual(model.block_bytes(), 385_351_680)
        self.assertEqual(model.stream_bytes_per_forward(), 15_414_067_200)
        self.assertEqual(model.stream_bytes_per_forward(), model.block_bytes() * 40)
        self.assertEqual(model.stream_bytes_bounds()[0], 15_414_067_200)
        self.assertEqual(model.stream_bytes_bounds()[1],
                         15_414_067_200 + model.PAYLOAD_TOTAL - 19_267_584_000)

    def test_recipe_is_ten_resident_and_forty_streamed(self):
        self.assertEqual(model.RESIDENT_BLOCKS + model.STREAMED_BLOCKS, model.BLOCKS)
        self.assertEqual(model.STREAMED_BLOCKS, 40)
        self.assertEqual(model.FORWARDS_PER_CLIP, 50)


class Timing(unittest.TestCase):
    def test_stream_seconds_scale_inversely_with_bandwidth(self):
        fast = model.stream_seconds(25)
        slow = model.stream_seconds(12.5)
        self.assertAlmostEqual(float(slow), 2 * float(fast), places=6)
        self.assertAlmostEqual(float(model.stream_seconds(25, forwards=1)),
                               float(model.stream_seconds(25)) / 50, places=9)
        self.assertGreater(float(model.stream_seconds(25, upper_bound=True)),
                           float(model.stream_seconds(25)))

    def test_required_bandwidth_inverts_the_stream_time(self):
        for rate in (8, 12, 16, 20, 25):
            self.assertAlmostEqual(float(model.required_gbps(model.stream_seconds(rate))),
                                   rate, places=6)
        self.assertAlmostEqual(float(model.required_gbps(100, overlap=0.5)),
                               float(model.required_gbps(200)), places=9)
        self.assertEqual(float(model.required_gbps(100, overlap=1.0)), 0.0)
        self.assertGreater(float(model.required_gbps(100, upper_bound=True)),
                           float(model.required_gbps(100)))

    def test_required_bandwidth_rejects_bad_inputs(self):
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                model.required_gbps(bad)
        for overlap in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                model.required_gbps(100, overlap=overlap)

    def test_fleet_rate_is_eight_lanes(self):
        self.assertEqual(model.clips_per_hour(150), model.Fraction(8 * 3600) / 150)
        self.assertAlmostEqual(float(model.clips_per_hour(150)), 192.0, places=9)
        self.assertEqual(float(model.required_clip_time(192)), 150.0)
        self.assertAlmostEqual(float(model.clips_per_hour(model.required_clip_time(120))), 120.0)

    def test_sensitivity_table_is_monotone_and_consistent(self):
        table = model.sensitivity()
        self.assertEqual([row['gbps'] for row in table], [8, 12, 16, 20, 25])
        for key in ('lower_bound_s_per_clip', 'upper_bound_s_per_clip'):
            times = [row[key] for row in table]
            self.assertEqual(times, sorted(times, reverse=True))
        for row in table:
            self.assertAlmostEqual(row['lower_bound_s_per_clip'],
                                   row['lower_bound_s_per_forward'] * 50, places=6)
            self.assertGreater(row['upper_bound_s_per_clip'], row['lower_bound_s_per_clip'])

    def test_parity_requirements_restate_the_reference_without_claiming_it(self):
        receipt = model.parity_requirements(150)
        self.assertEqual(receipt['required_clip_s_for_rate_parity'], 150.0)
        self.assertEqual(receipt['required_clip_s_for_p95_parity'], 150.0)
        self.assertAlmostEqual(receipt['required_exposed_stream_gbps_lower_bound'],
                               float(model.required_gbps(150)), places=6)
        self.assertEqual(receipt['streamed_bytes_per_clip_lower_bound'], 15_414_067_200 * 50)
        self.assertGreater(receipt['streamed_bytes_per_clip_upper_bound'],
                           receipt['streamed_bytes_per_clip_lower_bound'])
        with self.assertRaises(ValueError):
            model.parity_requirements(0)


class Compute(unittest.TestCase):
    def test_macs_per_token_is_the_audited_i8_element_count(self):
        self.assertEqual(model.macs_per_token_forward(), 19_267_584_000)
        self.assertEqual(model.macs_per_token_forward(), model.DIT_PAYLOAD['I8'])
        self.assertEqual(model.clip_macs(1000), 1000 * 19_267_584_000 * 50)

    def test_required_throughput_shrinks_with_the_clip_budget(self):
        self.assertAlmostEqual(float(model.required_tops(20000, 150)), 2_569.0112e11, places=3)
        self.assertAlmostEqual(float(model.required_tops(20000, 300)),
                               float(model.required_tops(20000, 150)) / 2, places=3)
        self.assertAlmostEqual(float(model.compute_s_per_forward(20000, 2_569.0112e11)), 3.0,
                               places=6)
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                model.required_tops(bad, 150)
            with self.assertRaises(ValueError):
                model.compute_s_per_forward(20000, bad)

    def test_overlap_bound_names_the_binding_stage(self):
        # 25 GB/s streams one forward in 0.62 s; 20k tokens at 512 TOPS computes in 1.51 s.
        stream_bound = model.overlap_requirements(20000, 25, 5.12e14, 150)
        self.assertEqual(stream_bound['binding_stage'], 'compute')
        self.assertAlmostEqual(stream_bound['compute_s_per_forward'], 1.505, places=3)
        self.assertTrue(stream_bound['fits_target'])
        slow_link = model.overlap_requirements(20000, 4, 5.12e14, 150)
        self.assertEqual(slow_link['binding_stage'], 'stream')
        self.assertFalse(slow_link['fits_target'])
        with self.assertRaises(ValueError):
            model.overlap_requirements(20000, 0, 5.12e14, 150)

    def test_parity_requirements_expose_the_per_token_condition(self):
        receipt = model.parity_requirements(150)
        self.assertIsNone(receipt['required_tops_at_measured_tokens'])
        self.assertAlmostEqual(receipt['required_tops_per_1000_tokens'],
                               float(model.required_tops(1000, 150)), places=3)
        self.assertAlmostEqual(receipt['per_forward_budget_s'], 3.0, places=9)
        self.assertAlmostEqual(receipt['required_stream_gbps_with_perfect_overlap'],
                               15_414_067_200 / 1e9 / 3.0, places=6)
        measured = model.parity_requirements(150, tokens=20000)
        self.assertAlmostEqual(measured['required_tops_at_measured_tokens'],
                               float(model.required_tops(20000, 150)), places=3)


class Receipt(unittest.TestCase):
    def test_committed_receipt_reproduces(self):
        committed = json.loads((HERE / 'capacity_requirements_20261208.json').read_text())
        self.assertEqual(committed, model.requirements_receipt())
        self.assertEqual(committed['streaming']['bytes_per_forward_lower_bound'], 15_414_067_200)
        self.assertEqual(committed['streaming']['bytes_per_clip_lower_bound'], 770_703_360_000)
        self.assertEqual(committed['dit']['block_bytes'], 385_351_680)
        self.assertEqual(committed['dit']['projection_bytes'], 96_337_920)
        self.assertEqual(len(committed['unknown_inputs_required_before_any_verdict']), 7)
        self.assertTrue(any('no throughput' in line for line in committed['not_claimable']))

    def test_receipt_names_the_baseline_and_the_absence_of_measurement(self):
        receipt = model.requirements_receipt()
        self.assertIn('ts133_baseline_20261207.json', receipt['derived_from'])
        self.assertIn('no 910A measurement', receipt['derived_from'])
        self.assertTrue(receipt['offloaded_components']['bytes_not_included_in_dit_numbers'])
        self.assertEqual(receipt['lanes'], 8)


if __name__ == '__main__':
    unittest.main()