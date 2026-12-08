"""Offline checks for the joined two-contract projection model and its stations."""
import json
from pathlib import Path
import unittest

if __package__:
    from . import ck_projection_model as model
else:
    import ck_projection_model as model

HERE = Path(__file__).resolve().parent


class Pipeline(unittest.TestCase):
    def test_synthetic_case_is_deterministic_and_shape_correct(self):
        rows, weight, scales = model.synthetic_case()
        first = model.manifest(rows, weight, scales)
        second = model.manifest([list(row) for row in rows], [list(row) for row in weight],
                                list(scales))
        self.assertEqual(first['stations'], second['stations'])
        self.assertEqual(first['shape'], {'m': 2, 'n': 8, 'k': 256})
        self.assertEqual(len(first['values']['acc']), 2)
        self.assertEqual(len(first['values']['acc'][0]), 8)

    def test_manifest_digests_are_hex_and_cover_every_station(self):
        rows, weight, scales = model.synthetic_case()
        stations = model.manifest(rows, weight, scales)['stations']
        self.assertEqual(set(stations), set(model.STATIONS))
        for name, value in stations.items():
            self.assertRegex(value, r'^[0-9a-f]{64}$', name)

    def test_identical_manifests_compare_equal(self):
        rows, weight, scales = model.synthetic_case()
        report = model.compare(model.manifest(rows, weight, scales),
                               model.manifest(rows, weight, scales))
        self.assertTrue(report['all_equal'])
        self.assertEqual(report['activation_contract'], model.CK_CONTRACT)

    def test_contract_mismatch_is_refused_before_any_station_is_judged(self):
        rows, weight, scales = model.synthetic_case()
        ck = model.manifest(rows, weight, scales, model.CK_CONTRACT)
        diag = model.manifest(rows, weight, scales, model.DIAGNOSTIC_CONTRACT)
        with self.assertRaisesRegex(model.StationError, 'activation_contracts_differ'):
            model.compare(ck, diag)
        with self.assertRaises(model.StationError):
            model.quantize_rows(rows, 'some-other-contract')

    def test_contract_choice_changes_the_accumulator_on_identical_floats(self):
        rows, weight, scales = model.synthetic_case()
        ck = model.manifest(rows, weight, scales, model.CK_CONTRACT)
        diag = model.manifest(rows, weight, scales, model.DIAGNOSTIC_CONTRACT)
        self.assertEqual(ck['stations']['float_input'], diag['stations']['float_input'])
        self.assertNotEqual(ck['stations']['activation_i8'], diag['stations']['activation_i8'])
        delta = model.difference_statistics(ck['values']['acc'], diag['values']['acc'])
        self.assertGreater(delta['differing'], 0)
        self.assertLessEqual(delta['differing'], delta['compared'])

    def test_epilogue_is_applied_to_the_accumulator_that_was_computed(self):
        rows, weight, scales = model.synthetic_case()
        result = model.manifest(rows, weight, scales)
        acc, x_scales = result['values']['acc'], result['values']['x_scales']
        expected = [[model.epi.finalize(value, x_scales[m], scales[n])
                     for n, value in enumerate(acc[m])] for m in range(len(acc))]
        self.assertEqual(result['values']['out'], expected)
        self.assertEqual(result['stations']['output'], model.digest(model.output_bytes(expected)))

    def test_difference_statistics_are_exact(self):
        report = model.difference_statistics([[1, 2, 3]], [[1, 2, 5]])
        self.assertEqual(report, {'compared': 3, 'differing': 1, 'max_abs_difference': 2,
                                  'exact': False})
        with self.assertRaisesRegex(model.StationError, 'matrix_shape_mismatch'):
            model.difference_statistics([[1]], [[1, 2]])


class ManifestGuards(unittest.TestCase):
    def broken(self):
        rows, weight, scales = model.synthetic_case()
        good = model.manifest(rows, weight, scales)
        return good, dict(good)

    def test_missing_or_extra_station_is_refused(self):
        good, bad = self.broken()
        for mutate in ('drop', 'add', 'shape'):
            altered = json.loads(json.dumps(good))
            if mutate == 'drop':
                altered['stations'].pop('output')
            elif mutate == 'add':
                altered['stations']['extra'] = '0' * 64
            else:
                altered['shape'] = {'m': 2, 'n': 8, 'k': 512}
            with self.subTest(mutate=mutate), self.assertRaises(model.StationError):
                model.compare(altered, good)

    def test_malformed_digest_is_refused(self):
        good, _ = self.broken()
        altered = json.loads(json.dumps(good))
        altered['stations']['accumulator_i32'] = 'not-a-digest'
        with self.assertRaisesRegex(model.StationError, 'station_digest_shape'):
            model.compare(altered, good)

    def test_wrong_schema_is_refused(self):
        good, _ = self.broken()
        altered = json.loads(json.dumps(good))
        altered['schema'] = 'something/else'
        with self.assertRaisesRegex(model.StationError, 'not_a_station_manifest'):
            model.compare(altered, good)


class Receipt(unittest.TestCase):
    def test_committed_receipt_reproduces(self):
        committed = json.loads((HERE / 'ck_projection_model_20261208.json').read_text())
        self.assertEqual(committed, model.joint_receipt())
        self.assertTrue(committed['self_consistency']['all_stations_equal'])
        delta = committed['contract_delta_on_identical_floats']['accumulator_i32']
        self.assertGreater(delta['differing'], 0)
        self.assertFalse(delta['exact'])

    def test_receipt_is_deterministic_and_changes_with_the_contract(self):
        first = model.joint_receipt()
        self.assertEqual(first, model.joint_receipt())
        rows, weight, scales = model.synthetic_case()
        ck = model.manifest(rows, weight, scales, model.CK_CONTRACT)['stations']
        diag = model.manifest(rows, weight, scales, model.DIAGNOSTIC_CONTRACT)['stations']
        self.assertEqual(ck['float_input'], diag['float_input'])
        self.assertEqual(ck['activation_i8'] != diag['activation_i8'], True)


if __name__ == '__main__':
    unittest.main()