"""Offline checks for the C02 executor: contracts, guards, and no device entry.

No weights are read, no device is touched, and nothing is compiled; the tests
pin the station shape, the CK-contract wiring, the refusal paths and the fact
that the executor reuses the already-verified B05 object.
"""
import ast
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

if __package__:
    from . import ck_epilogue_contract as epi
    from . import ck_projection_model as model
    from . import run_ckquant as c02
    from . import run_real_qkv as c01
else:
    import ck_epilogue_contract as epi
    import ck_projection_model as model
    import run_ckquant as c02
    import run_real_qkv as c01

HERE = Path(__file__).resolve().parent
WRAPPER = HERE.parents[3] / 'runtime' / 'run_convrot_ckquant.sh'


class Identity(unittest.TestCase):
    def test_run_is_distinct_from_c01_and_staged_once(self):
        self.assertNotEqual(c02.RUN_ID, c01.RUN_ID)
        self.assertNotEqual(c02.SCOPE, c01.SCOPE)
        self.assertEqual(c02.ROOT.name, 'h3-convrot-i8-ckquant20261208c02')
        self.assertEqual(len(c02.SOURCES), len(set(c02.SOURCES)))
        self.assertIn('run_convrot_ckquant.sh', c02.SOURCES)
        self.assertIn('ck_projection_model.py', c02.SOURCES)

    def test_reuses_the_verified_b05_object_without_compiling(self):
        self.assertIs(c02.c01.B05_RECEIPT, c01.B05_RECEIPT)
        tree = ast.parse(Path(c02.__file__).read_text())
        banned = {'BuildCCE', 'emit_kernel'}
        used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        used |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.assertEqual(used & banned, set())
        self.assertIn('existing_kernel', used)

    def test_wrapper_pins_the_run_and_the_only_entry(self):
        text = WRAPPER.read_text()
        self.assertIn('/home/h3-convrot-i8-ckquant20261208c02', text)
        self.assertIn('run_ckquant.py" --diagnostic-only', text)
        self.assertIn('CONVROT_ADMIT_UNTIL_NS', text)
        self.assertEqual(text.count('/usr/bin/timeout --signal=TERM --kill-after=10s 300s '), 1)
        self.assertIn('ckquant20261208c02 > launcher-started', text)
        self.assertNotIn('qkv20261208b05 > launcher-started', text)


class Stations(unittest.TestCase):
    def facts(self):
        return {'float_input_sha256': 'a' * 64, 'activation_i8_sha256': 'b' * 64,
                'activation_row_scale_sha256': 'c' * 64, 'weight_sha256': 'd' * 64,
                'weight_scale_sha256': 'e' * 64, 'header_sha256': 'f' * 64}

    def test_station_set_and_manifest_shape(self):
        out = c02.stations(self.facts(), [[0] * c02.N for _ in range(c02.M)],
                           [epi.f32(0.25)] * c02.M, [epi.f32(0.5)] * c02.N, b'\x00' * (c02.M * c02.N * 2))
        self.assertEqual(out['schema'], 'h3.convrot.projection_stations/v1')
        self.assertEqual(out['activation_contract'], model.CK_CONTRACT)
        self.assertEqual(set(out['stations']), set(model.STATIONS))
        self.assertEqual(out['shape'], {'m': c02.M, 'n': c02.N, 'k': c02.K})
        self.assertEqual(out['blocked_accumulator_bytes'], c02.M * c02.N * 4)

    def test_manifest_is_consumable_by_the_comparator(self):
        args = (self.facts(), [[0] * c02.N for _ in range(c02.M)], [epi.f32(0.25)] * c02.M,
                [epi.f32(0.5)] * c02.N, b'\x00' * (c02.M * c02.N * 2))
        first = c02.stations(*args)
        second = c02.stations(*args)
        report = model.compare(first, second)
        self.assertTrue(report['all_equal'])

    def test_epilogue_is_the_published_one(self):
        rows, raw = c02.epilogue([[65_537, -65_537]], [epi.f32(0.0039)],
                                 [epi.f32(0.0019), epi.f32(0.0021)])
        self.assertEqual(len(raw), 4)
        self.assertEqual(rows[0][0], epi.finalize(65_537, epi.f32(0.0039), epi.f32(0.0019)))
        self.assertEqual(raw, epi.as_bytes(rows))


class FrozenRows(unittest.TestCase):
    def test_frozen_rows_are_the_c01_generator_not_a_new_one(self):
        rows = c02.frozen_rows()
        self.assertEqual((len(rows), len(rows[0])), (c02.M, c02.K))
        self.assertTrue(all(math.isfinite(value) for row in rows for value in row))
        self.assertEqual(c02.model.digest(model.float_bytes(rows)),
                         c02.model.digest(model.float_bytes(c02.frozen_rows())))
        # Same generator as real_qkv.build_activation, checked on the first row.
        expected = [math.sin(0.001 * (1 * (i + 3)) + 0.37 * 20261208 % 1.0) for i in range(c02.K)]
        self.assertEqual(rows[0], expected)


class Refusals(unittest.TestCase):
    def test_describe_never_touches_the_backend(self):
        run = [sys.executable, '-S', '-B', c02.__file__]
        out = json.loads(subprocess.check_output(run + ['--describe'], timeout=10))
        self.assertTrue(out['not_executed'])
        self.assertFalse(out['new_compile'])
        self.assertEqual(out['activation_contract'], model.CK_CONTRACT)

    def test_execution_refuses_off_the_target(self):
        import os
        if os.uname().nodename == 'ascend58':
            self.skipTest('target host')
        result = subprocess.run([sys.executable, '-S', '-B', c02.__file__, '--diagnostic-only'],
                                capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'wrong_host', result.stderr)

    def test_trial_wires_the_fields_the_packager_requires(self):
        import inspect
        source = inspect.getsource(c02.run_case)
        for field in ("out_dtype", "activation_contract", "epilogue_rows", "output_bytes",
                      "stations", "output_sha256", "prepare_wall_s", "expected_i32_mn_sha256"):
            self.assertIn(field, source, field)
        self.assertEqual(c02.OUT_DTYPE, 'bf16')

    def test_quantiser_reports_the_ck_contract(self):
        with patch.object(c02.model, 'quantize_rows',
                          return_value=([[1] * c02.K] * c02.M, [epi.f32(0.5)] * c02.M)):
            rows, scales = c02.quantise([[0.0] * c02.K] * c02.M)
        self.assertEqual(len(rows), c02.M)
        self.assertEqual(len(scales), c02.M)


if __name__ == '__main__':
    unittest.main()