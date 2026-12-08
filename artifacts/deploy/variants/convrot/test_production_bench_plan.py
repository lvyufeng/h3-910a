"""Offline checks for the production benchmark plan."""
import json
from pathlib import Path
import unittest

if __package__:
    from . import production_bench_plan as bench
    from . import production_i8_core as core
    from . import production_i8_chunked as chunked
    from . import production_l1_plan as l1plan
else:
    import production_bench_plan as bench
    import production_i8_core as core
    import production_i8_chunked as chunked
    import production_l1_plan as l1plan

HERE = Path(__file__).resolve().parent


class Geometry(unittest.TestCase):
    def test_all_four_shapes_plan_at_the_production_tile(self):
        for shape, (k, n, blocks) in bench.SHAPES.items():
            entry = bench.plan(shape, 256)
            with self.subTest(shape=shape):
                self.assertEqual(entry['geometry']['m'], 256)
                self.assertEqual(entry['geometry']['k'], k)
                self.assertEqual(entry['geometry']['n'], n)
                self.assertEqual(entry['geometry']['blocks'], blocks)
                expected_chunk = l1plan.schedule(256, k)['k_chunk']
                self.assertEqual(entry['geometry']['k_chunk'], expected_chunk)
                self.assertEqual(entry['geometry']['k_chunks'] * expected_chunk, k)
                self.assertEqual(entry['geometry']['panels'] * 64, n)
                self.assertEqual(entry['geometry']['steps'] * blocks,
                                 entry['geometry']['panels'])

    def test_gm_and_local_bytes_match_the_sources(self):
        for shape, (k, n, blocks) in bench.SHAPES.items():
            entry = bench.plan(shape, 256)
            geometry = core.derive(256, k, n, blocks)
            with self.subTest(shape=shape):
                self.assertEqual(entry['gm_bytes']['x'], geometry['x_bytes'])
                self.assertEqual(entry['gm_bytes']['w'], n * k)
                self.assertEqual(entry['gm_bytes']['y'], geometry['y_bytes'])
                self.assertEqual(entry['local_bytes']['l1_total'],
                                 entry['local_bytes']['l1_activation'] +
                                 entry['local_bytes']['l1_weight'])
                self.assertLessEqual(entry['local_bytes']['l1_total'],
                                     entry['local_bytes']['proven_budget'])
                self.assertEqual(entry['local_bytes']['proven_budget'],
                                 l1plan.B05_PROVEN_L1_BYTES)

    def test_kernel_name_carries_the_chunk(self):
        entry = bench.plan('out', 256)
        self.assertEqual(entry['geometry']['kernel_name'],
                         chunked.describe_chunked(256, 7168, 5376, 21,
                                                  entry['geometry']['k_chunk'])['kernel_name'])
        self.assertIn('_kc', entry['geometry']['kernel_name'])

    def test_infeasible_combinations_are_refused(self):
        cases = ((lambda: bench.plan('nope', 256), 'unknown_shape'),
                 (lambda: bench.plan('qkv', 250), 'bad_m'),
                 (lambda: bench.plan('qkv', 256, k_chunk=512), 'bad_k_chunk'),
                 (lambda: bench.plan('qkv', 256, warmup=-1), 'bad_warmup'),
                 (lambda: bench.plan('qkv', 256, measure=0), 'bad_measure'),
                 (lambda: bench.plan('qkv', 256, card='some-gpu'), 'unknown_card'),
                 (lambda: bench.plan('mlp_down', 512, k_chunk=896), 'chunk_exceeds_proven_l1'))
        for call, code in cases:
            with self.subTest(code=code), self.assertRaisesRegex(bench.PlanError, code):
                call()


class Work(unittest.TestCase):
    def test_integer_work_is_exact(self):
        entry = bench.plan('qkv', 256, measure=10)
        self.assertEqual(entry['work']['integer_multiply_adds_per_launch'],
                         256 * 5376 * 21504)
        self.assertEqual(entry['work']['integer_multiply_adds_per_measure'],
                         10 * 256 * 5376 * 21504)
        self.assertEqual(entry['work']['host_pack_bytes']['weights'], 21504 * 5376)
        self.assertEqual(entry['work']['host_pack_bytes']['output'], 256 * 21504 * 4)

    def test_activation_and_weight_reads_follow_the_chunk_split(self):
        entry = bench.plan('qkv', 256)
        self.assertEqual(entry['work']['weight_reads_per_core'],
                         entry['geometry']['steps'])
        self.assertEqual(entry['work']['activation_reads_per_core'],
                         entry['geometry']['steps'] * entry['geometry']['k_chunks'])

    def test_sustained_tops_and_peak_fraction(self):
        adds = 256 * 5376 * 21504
        tops = bench.tops_from_median(adds, 1.0)
        self.assertEqual(tops, 2 * adds)
        self.assertAlmostEqual(bench.peak_fraction(tops, 'ascend910a'),
                               2 * adds / 512_000_000_000_000, places=12)
        with self.assertRaisesRegex(bench.PlanError, 'non_positive_time'):
            bench.tops_from_median(adds, 0)
        with self.assertRaisesRegex(bench.PlanError, 'unknown_card'):
            bench.peak_fraction(tops, 'some-gpu')


class Verification(unittest.TestCase):
    def test_verification_slice_is_bounded_and_reachable(self):
        for shape in bench.SHAPES:
            entry = bench.plan(shape, 256)
            with self.subTest(shape=shape):
                self.assertEqual(len(entry['verification']['rows']), bench.VERIFY_ROWS)
                self.assertEqual(len(entry['verification']['panels']), bench.VERIFY_PANELS)
                self.assertEqual(len(entry['verification']['columns']),
                                 bench.VERIFY_PANELS * core.PANEL)
                self.assertEqual(entry['verification']['integer_products'],
                                 bench.VERIFY_ROWS * bench.VERIFY_PANELS * core.PANEL *
                                 entry['geometry']['k'])
                self.assertIn('contract defect', entry['verification']['rule'])

    def test_verification_slice_is_much_smaller_than_the_full_problem(self):
        entry = bench.plan('qkv', 256)
        full = entry['work']['integer_multiply_adds_per_launch']
        self.assertLess(entry['verification']['integer_products'], full // 100)


class Receipt(unittest.TestCase):
    def test_committed_receipt_reproduces(self):
        committed = json.loads((HERE / 'production_bench_plan_20261208.json').read_text())
        self.assertEqual(committed, bench.plan_receipt())
        self.assertEqual(len(committed['plans']), 4)
        for entry in committed['plans']:
            self.assertTrue(entry['not_compiled'])
            self.assertFalse(entry['device_validated'])
            self.assertFalse(entry['performance_measured'])

    def test_every_plan_states_pass_and_abort_conditions(self):
        for entry in bench.plan_receipt()['plans']:
            self.assertEqual(len(entry['pass_conditions']), 4)
            self.assertEqual(len(entry['abort_conditions']), 4)


if __name__ == '__main__':
    unittest.main()