"""CPU-only C77 checks using archived receipts and isolated fake SDK bytes."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import tempfile
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .. import run_i8_micro as common
from . import c70_fenced_decoder_fa as old, c77_decoder_source_pin as c77, decode_av as decoder

HERE = Path(__file__).resolve().parent
# Standard hashlib result for exactly this tiny fake fixture. Its penultimate
# group has the same two-character defect structure as the real expected pin.
SDK_BYTES = b'# isolated SDK fixture 1\n'
SHA = 'bc5d161fdf9cd7193ea78389e4057119f316c6fc3ffa9997967f19a01a5c3785'
SHORT = 'bc5d161fdf9cd7193ea78389e4057119f316c6fc3ffa9997967f19a01a5785'
COMMENT = '9999999876543210'  # fake case-table and handoff value, not a registration


class Evidence(unittest.TestCase):
    def test_real_guard_pin_and_frozen_source_bytes(self):
        tree = ast.parse((HERE / 'round43_guard.py').read_text(encoding='utf-8'))
        pin = next(n.value.value for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(k, ast.Name) and k.id == 'CANN' for k in n.targets))
        self.assertEqual(pin, c77.FULL_CANN)
        self.assertEqual((len(decoder.CANN_SHA), decoder.CANN_SHA), (62, c77.BAD_CANN))
        self.assertEqual((len(pin), pin), (64, c77.BAD_CANN[:-3] + 'c3' + c77.BAD_CANN[-3:]))
        other = {
            'fa910a.py': HERE.parent / 'fa910a.py',
            'vae_decode_r124.py': HERE.parents[3] / 'diagnostics/round124/NPU_vae_before124.py',
            'component-identities-323.json': HERE.parents[1] / 'fastvideo/release_metadata/component-identities-323.json',
        }
        def mapped(path, maximum, *, private):
            self.assertEqual(path, c77.ROOT / path.name)
            self.assertTrue(private)
            raw = other.get(path.name, HERE / path.name).read_bytes()
            self.assertLessEqual(len(raw), maximum)
            return raw
        with patch.object(c77, 'SOURCE_PINS', dict(c77.SOURCE_PINS, **{'decode_av.py': '0' * 64})):
            with self.assertRaisesRegex(ValueError, 'source identity changed'):
                c77._frozen_sources(SimpleNamespace(read_small=mapped))
        self.assertEqual(c77._frozen_sources(SimpleNamespace(read_small=mapped)), c77.SOURCE_PINS)

    def test_rejected_historical_native_receipt_checks_all_twelve_cases(self):
        artifact, prior = old.prior_control((HERE / 'ts58_c64_20261210.json').read_bytes())
        raw = (HERE / 'ts58_c70_20261210.json').read_bytes()
        got = c77.rejected_control(old, raw, artifact, prior)
        self.assertEqual((got['receipt_sha256'], got['synthetic_passes'], got['cases_per_pass'],
                          got['model_weights_loaded']), (c77.C70_RECEIPT, 2, 6, False))
        self.assertEqual(got['error'], 'unexpected source SHA: set_env.sh')
        with self.assertRaisesRegex(ValueError, 'exact C70 rejection'):
            c77.rejected_control(old, raw + b' ', artifact, prior)
        for mutate, expected in (
            (lambda r: r.update(model_weights_loaded=True), 'isolated SDK pin failure'),
            (lambda r: r['repeat_synthetic']['cases'].pop('boundary'), 'original six-case gates'),
            (lambda r: r['first_synthetic']['cases']['uniform']['fence_trace'].update(pre_torch_fence=False),
             'incomplete physical or unchanged analytic gate'),
        ):
            r = json.loads(raw)
            mutate(r)
            mutated = json.dumps(r).encode()
            with patch.object(c77, 'C70_RECEIPT', c77._sha(mutated)), self.assertRaisesRegex(ValueError, expected):
                c77.rejected_control(old, mutated, artifact, prior)

    def test_fresh_registration_does_not_look_up_c70(self):
        files = sorted(c77.MANIFEST)
        table = {'c77': ('c77_decoder_source_pin', 420, 550, [])}
        case = SimpleNamespace(CASES=table, COMMENT='1', files={'c77': files}.__getitem__,
                               parent={'c77': c77.PARENT}.__getitem__, comment={'c77': COMMENT}.__getitem__)
        self.assertEqual(c77.registration(case), COMMENT)
        self.assertEqual((len(files), len(set(files))), (23, 23))
        self.assertIn('c70_fenced_decoder_fa.py', files)  # source, not old launch permission
        for p, comment, fl in ((old.PARENT, COMMENT, files), (c77.PARENT, old.COMMENT, files),
                               (c77.PARENT, COMMENT, files[:-1]), (c77.PARENT, COMMENT, files + files[:1])):
            candidate = SimpleNamespace(**{**vars(case), 'parent': {'c77': p}.__getitem__,
                                           'comment': {'c77': comment}.__getitem__, 'files': {'c77': fl}.__getitem__})
            with self.subTest(parent=p, comment=comment, count=len(fl)), self.assertRaisesRegex(ValueError, 'distinct C77'):
                c77.registration(candidate)


class TemporaryPin(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.root = tmp / 'c77'
        self.sdk = tmp / 'sdk'
        self.root.mkdir(mode=0o700)
        self.sdk.mkdir(mode=0o700)
        self.env = self.sdk / 'set_env.sh'
        self.env.write_bytes(SDK_BYTES)
        home = {'HF_HOME': 'hf', 'HF_MODULES_CACHE': 'hf_modules', 'TMPDIR': 'tmp',
                'ASCEND_CACHE_PATH': 'cann', 'ASCEND_WORK_PATH': 'cann'}
        for name in set(home.values()):
            (self.root / name).mkdir(mode=0o700)
        values = dict(ASCEND_RT_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      TORCH_COMPILE_DISABLE='1', TORCH_DEVICE_BACKEND_AUTOLOAD='0')
        values.update({k: str(self.root / v) for k, v in home.items()})
        stack.enter_context(patch.dict(os.environ, values, clear=True))
        stack.enter_context(patch.object(decoder.os, 'uname', return_value=SimpleNamespace(sysname='Linux', machine='aarch64')))
        stack.enter_context(patch.object(decoder.socket, 'gethostname', return_value='ascend58'))
        stack.enter_context(patch.object(decoder.sys, 'dont_write_bytecode', True))
        stack.enter_context(patch.object(Path, 'cwd', return_value=self.root))
        stack.enter_context(patch.object(decoder, '__file__', str(self.root / 'decode_av.py')))
        stack.enter_context(patch.multiple(decoder, CANN_ENV=self.env, CANN_SHA=SHORT))
        stack.enter_context(patch.multiple(c77, ROOT=self.root, CANN_ENV=self.env, FULL_CANN=SHA, BAD_CANN=SHORT))
        self.c = SimpleNamespace(SDK=self.sdk, read_small=common.read_small)
        self.guards = SimpleNamespace(CANN=SHA)
        self.replay = SimpleNamespace(ROOT=c77.C70_ROOT, d=decoder)
        self.gate = dict(run_id=c77.RUN, scope='convrot_ts58_card0_c77',
                         start_comment='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-' + COMMENT,
                         lease={'note': '#30:' + c77.PARENT}, cann_env_sha256=SHA)
        self.write_gate()
        self.assertEqual(c77._sha(SDK_BYTES), SHA)

    def write_gate(self):
        path = self.root / 'execution-gate.json'
        path.write_text(json.dumps(self.gate), encoding='utf-8')
        path.chmod(0o600)

    def scope(self, report, auth=lambda: True):
        return c77._private_pin(self.c, self.guards, self.replay, auth, COMMENT, report)

    def assert_not_installed(self):
        self.assertEqual(self.replay.ROOT, c77.C70_ROOT)
        self.assertEqual(decoder.CANN_SHA, SHORT)

    def test_existing_target_rejects_old_pin_then_rehashes_exact_bytes_with_new_pin(self):
        funcs = decoder._target, decoder._small, decoder._runtime
        with self.assertRaisesRegex(decoder.DecodeRefused, 'unexpected source SHA: set_env.sh'):
            decoder._target(self.root, lambda: True)
        report = {}
        with self.scope(report):
            self.assertEqual(self.replay.ROOT, self.root)
            self.assertEqual(decoder.CANN_SHA, SHA)
            self.assertEqual(decoder._target(self.root, lambda: True), self.root)
            self.assertEqual(funcs, (decoder._target, decoder._small, decoder._runtime))
            self.assertEqual(self.env.read_bytes(), SDK_BYTES)
        self.assert_not_installed()
        self.assertTrue(report['private_pin_correction']['restored'])

    def test_same_length_sdk_drift_cannot_install_override(self):
        self.env.write_bytes(SDK_BYTES.replace(b' 1\n', b' 2\n'))
        report = {}
        with self.assertRaisesRegex(ValueError, 'fresh CANN bytes'), self.scope(report):
            self.fail('modified SDK bytes admitted')
        self.assert_not_installed()
        self.assertEqual(report, {})

    def test_guard_handoff_or_lease_mismatch_never_switches_pin(self):
        for label in ('guard', 'handoff', 'lease'):
            with self.subTest(label=label):
                auth = lambda: label != 'lease'
                self.guards.CANN = '0' * 64 if label == 'guard' else SHA
                self.gate['cann_env_sha256'] = SHORT if label == 'handoff' else SHA
                self.write_gate()
                with self.assertRaises(ValueError), self.scope({}, auth):
                    self.fail('mismatched authorization admitted')
                self.assert_not_installed()

    def test_untouched_target_still_refuses_lease_and_isolation_errors(self):
        report = {}
        with self.scope(report):
            with self.assertRaisesRegex(decoder.DecodeRefused, 'fresh named single-card lease'):
                decoder._target(self.root, lambda: False)
            with patch.dict(os.environ, {'LD_PRELOAD': '/bad/module.so'}):
                with self.assertRaisesRegex(decoder.DecodeRefused, 'wrong worker/device/offline'):
                    decoder._target(self.root, lambda: True)
        self.assert_not_installed()

    def test_binding_restores_after_failure_and_late_sdk_drift_is_rejected(self):
        report = {}
        with self.assertRaisesRegex(RuntimeError, 'new native failure'), self.scope(report):
            raise RuntimeError('new native failure')
        self.assert_not_installed()
        self.assertTrue(report['private_pin_correction']['restored'])
        report = {}
        with self.assertRaisesRegex(ValueError, 'fresh CANN bytes'), self.scope(report):
            self.env.write_bytes(SDK_BYTES + b'\n')
        self.assert_not_installed()
        self.assertTrue(report['private_pin_correction']['restored'])

    def test_wrong_old_constant_never_changes_private_bindings(self):
        with patch.object(decoder, 'CANN_SHA', SHA):
            with self.assertRaisesRegex(ValueError, 'exact truncated historical'), self.scope({}):
                self.fail('already corrected source must not be silently patched')
            self.assertEqual(self.replay.ROOT, c77.C70_ROOT)
            self.assertEqual(decoder.CANN_SHA, SHA)


if __name__ == '__main__':
    unittest.main()
