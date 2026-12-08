"""Offline checks for the benchmark orchestration, driven by a simulated backend."""
import json
import unittest

if __package__:
    from . import production_bench_run as runner
    from . import production_bench_plan as bench
else:
    import production_bench_run as runner
    import production_bench_plan as bench


class SimulatedBackend(runner.Backend):
    """Computes the verification slice from the oracle; never touches a device."""

    def __init__(self, times, corrupt=False, fail_on=None):
        self.times = list(times)
        self.corrupt = corrupt
        self.fail_on = fail_on
        self.prepared = False
        self.launches = 0
        self.closed = False
        self.expected = None

    def prepare(self, plan):
        self.prepared = True
        self.plan = plan
        m, k, n = plan['geometry']['m'], plan['geometry']['k'], plan['geometry']['n']
        activation = runner.synthetic_activation(m, k)
        self.expected = runner.oracle_slice(activation,
                                            plan['verification']['rows'],
                                            plan['verification']['columns'])

    def launch(self):
        if self.fail_on is not None and self.launches == self.fail_on:
            raise RuntimeError('device launch failed')
        self.launches += 1
        return self.times.pop(0) if self.times else 0.001

    def readback_slice(self, plan, rows, columns):
        values = [list(row) for row in self.expected]
        if self.corrupt:
            values[0][0] += 1
        return values

    def close(self):
        self.closed = True


TIMES = [0.5, 0.4, 0.45, 0.42]


def small_plan():
    """The same plan schema with tiny geometry, so orchestration tests stay fast."""
    plan = bench.plan('out', 64)
    plan = dict(plan)
    plan['geometry'] = dict(plan['geometry'], m=8, k=64, k_chunk=64, k_chunks=1)
    plan['verification'] = dict(plan['verification'], integer_products=4 * 4 * 64 * 64)
    return plan


class PassingRun(unittest.TestCase):
    def plan(self):
        return small_plan()

    def test_passed_receipt_reports_tops_and_peak_fraction(self):
        plan = self.plan()
        backend = SimulatedBackend(TIMES * 2)
        receipt = runner.run_benchmark(plan, backend)
        self.assertEqual(receipt['status'], 'passed')
        self.assertTrue(receipt['verification']['exact'])
        self.assertEqual(receipt['verification']['evaluated'],
                         len(plan['verification']['rows']) * len(plan['verification']['columns']))
        self.assertEqual(receipt['timing']['count'],
                         plan['measurement']['measured_launches'])
        adds = plan['work']['integer_multiply_adds_per_launch']
        self.assertAlmostEqual(receipt['tops']['sustained_tops'],
                               2 * adds / receipt['timing']['median_s'])
        self.assertAlmostEqual(receipt['tops']['fraction_of_card_peak'],
                               2 * adds / receipt['timing']['median_s'] / bench.TOP_SHAPE['ascend910a'])
        self.assertTrue(runner.receipt_is_success(receipt))
        self.assertTrue(backend.closed)

    def test_warmup_launches_are_not_measured(self):
        plan = self.plan()
        backend = SimulatedBackend([9.0] * 3 + TIMES * 2)
        receipt = runner.run_benchmark(plan, backend)
        self.assertEqual(backend.launches,
                         plan['measurement']['warmup_launches'] +
                         plan['measurement']['measured_launches'])
        self.assertEqual(receipt['timing']['count'],
                         plan['measurement']['measured_launches'])
        self.assertEqual(receipt['timing']['max_s'], max(TIMES[:2]))

    def test_receipt_is_json_serialisable_and_fail_closed_by_default(self):
        receipt = runner.run_benchmark(self.plan(), SimulatedBackend(TIMES * 2))
        encoded = runner.dump(receipt)
        self.assertEqual(json.loads(encoded)['status'], 'passed')
        self.assertEqual(len(receipt['not_claimable']), 2)


class FailingRuns(unittest.TestCase):
    def test_a_corrupted_slice_fails_closed(self):
        plan = small_plan()
        receipt = runner.run_benchmark(plan, SimulatedBackend(TIMES * 2, corrupt=True))
        self.assertEqual(receipt['status'], 'verification_mismatch')
        self.assertFalse(receipt['verification']['exact'])
        self.assertGreaterEqual(receipt['verification']['mismatched'], 1)
        self.assertEqual(receipt['abort_reason'], 'verification_mismatch')
        self.assertFalse(runner.receipt_is_success(receipt))
        self.assertNotIn('pass_conditions', receipt)

    def test_a_backend_error_aborts_with_the_reason(self):
        plan = small_plan()
        receipt = runner.run_benchmark(plan, SimulatedBackend(TIMES * 2, fail_on=2))
        self.assertEqual(receipt['status'], 'aborted')
        self.assertEqual(receipt['abort_reason'], 'backend_error')
        self.assertIn('RuntimeError', receipt['backend_error'])
        self.assertFalse(runner.receipt_is_success(receipt))

    def test_non_plan_input_never_runs(self):
        with self.assertRaisesRegex(runner.BenchError, 'not_a_plan'):
            runner.run_benchmark({'schema': 'something-else'}, SimulatedBackend(TIMES))


class Operands(unittest.TestCase):
    def test_synthetic_operands_are_deterministic_and_in_i8_range(self):
        first = runner.synthetic_activation(3, 8, seed=5)
        second = runner.synthetic_activation(3, 8, seed=5)
        self.assertEqual(first, second)
        self.assertNotEqual(first, runner.synthetic_activation(3, 8, seed=6))
        for row in first:
            for value in row:
                self.assertTrue(-128 <= value <= 127)
        self.assertEqual(runner.synthetic_weight_row(0, 6), runner.synthetic_weight_row(0, 6))
        self.assertNotEqual(runner.synthetic_weight_row(0, 6), runner.synthetic_weight_row(1, 6))
        for value in runner.synthetic_weight_row(3, 8):
            self.assertTrue(-128 <= value <= 127)

    def test_oracle_slice_rejects_out_of_range(self):
        activation = runner.synthetic_activation(2, 4)
        expected = runner.oracle_slice(activation, [0], [0, 1])
        self.assertEqual(len(expected), 1)
        self.assertEqual(len(expected[0]), 2)
        with self.assertRaisesRegex(runner.BenchError, 'row_out_of_range'):
            runner.oracle_slice(activation, [5], [0])
        with self.assertRaisesRegex(runner.BenchError, 'bad_weight_row_request'):
            runner.synthetic_weight_row(-1, 4)

    def test_statistics_require_positive_measurements(self):
        stats = runner.statistics_of([0.3, 0.1, 0.2])
        self.assertEqual(stats['median_s'], 0.2)
        self.assertEqual(stats['min_s'], 0.1)
        self.assertEqual(stats['max_s'], 0.3)
        with self.assertRaisesRegex(runner.BenchError, 'no_measurements'):
            runner.statistics_of([])
        with self.assertRaisesRegex(runner.BenchError, 'non_positive_time'):
            runner.statistics_of([0])

    def test_default_backend_is_not_implemented_here(self):
        with self.assertRaises(NotImplementedError):
            runner.Backend().prepare({})


if __name__ == '__main__':
    unittest.main()