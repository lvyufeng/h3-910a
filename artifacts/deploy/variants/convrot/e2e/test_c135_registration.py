"""Offline registration checks for C135 and the recorded C134 gate-negative."""
import hashlib
import json
from pathlib import Path
import unittest

if __package__:
    from . import c135_cases as case, c135_launch_plan as plan, c135_worker as worker
    from . import c134_cases as old_case, c134_worker as old_worker, c134_guard as old_guard
    from . import c134_refined_certificate as cert, c135_guard as guard, round43_cases as registry
else:
    import c135_cases as case
    import c135_launch_plan as plan
    import c135_worker as worker
    import c134_cases as old_case
    import c134_worker as old_worker
    import c134_guard as old_guard
    import c134_refined_certificate as cert
    import c135_guard as guard
    import round43_cases as registry

HERE = Path(__file__).resolve().parent
C134_GATE = 'c4c6ef159afe18b906956379fbe6cbe938911e968248d8a1e3def2e33bb4257f'
C134_RECEIPT = '8fb1f6bcad355ef44ef5740c73e7690919e143599b67ca0e4f1dc5db77217782'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Registration(unittest.TestCase):
    def test_manifest_is_frozen_c124_plus_five_c130_files(self):
        inherited = tuple(registry.files('c124'))
        manifest = case.manifest()
        self.assertEqual(len(inherited), 93)
        self.assertEqual(manifest, tuple(dict.fromkeys(inherited + case.NEW_FILES)))
        self.assertEqual(set(manifest) - set(inherited), set(case.NEW_FILES))
        self.assertEqual(case.RUN, 'e2e20261210c135')
        self.assertEqual(case.SCOPE, 'convrot_ts58_card0_c135')
        self.assertEqual((case.SECONDS, case.MARGIN, case.ENTRY), (2100, 2240, 'c135_worker'))
        self.assertEqual(case.comment(), '7763342774')
        self.assertEqual(case.parent(), case.RUN)

    def test_inherited_count_bug_is_fixed_and_old_bug_is_documented(self):
        # C135 uses NEW_FILES: exactly 93 inherited C124 files; the worker is the one new file
        # not self-pinned and is checked separately against the gate source hash.
        self.assertEqual(len(set(case.manifest()) - set(case.NEW_FILES)), 93)
        self.assertEqual(set(case.NEW_FILES) - set(worker.NEW_PINS), {'c135_worker.py'})
        self.assertEqual(len(worker.NEW_PINS), 4)
        # The frozen C134 worker subtracted NEW_PINS instead, producing 94 and failing its gate.
        self.assertEqual(len(set(old_case.manifest()) - set(old_worker.NEW_PINS)), 94)
        self.assertEqual(set(old_case.NEW_FILES) - set(old_worker.NEW_PINS), {'c134_worker.py'})

    def test_c135_worker_hashes_gate_manifest_and_itself(self):
        text = (HERE / 'c135_worker.py').read_text()
        self.assertIn("inherited = set(cases.manifest()) - set(cases.NEW_FILES)", text)
        self.assertIn("set(cases.NEW_FILES) - set(NEW_PINS) == {Path(__file__).name}", text)
        self.assertIn("changed C135 worker", text)
        self.assertIn("wrong C134 manifest", text)
        self.assertIn("C134_GATE = '" + C134_GATE + "'", text)
        self.assertIn("C134_RECEIPT = '" + C134_RECEIPT + "'", text)

    def test_controller_plan_locks_every_new_file_and_inherits_c124(self):
        sources, metadata, env = plan.prepare(registry, HERE)
        self.assertEqual(len(sources), 98)
        self.assertEqual(set(sources), set(case.manifest()))
        self.assertEqual(len(metadata), 12)
        self.assertEqual(metadata - {'c135-admission.json'},
                         {n for n in registry.files('c124') if n.endswith('.json')})
        for name, pin in plan.PINS.items():
            self.assertEqual(sha(HERE / name), pin, name)
            self.assertEqual(sources[name], pin, name)
        self.assertEqual(sha(HERE / 'c135-admission.json'), worker.ADMISSION_SHA)
        self.assertIn('VLLM_OMNI_910A_TE_DTYPE=fp16', env)
        self.assertIn('H3_C96_RECEIPT_SHA256=', env)

    def test_worker_pins_match_the_five_new_files(self):
        self.assertEqual(set(worker.NEW_PINS), set(case.NEW_FILES) - {'c135_worker.py'})
        for name, pin in worker.NEW_PINS.items():
            self.assertEqual(sha(HERE / name), pin, name)
        self.assertEqual(worker.ADMISSION_SHA, plan.PINS['c135-admission.json'])
        for name in ('c135_cases.py', 'c135_worker.py', 'c135_guard.py',
                     'c134_refined_certificate.py'):
            self.assertEqual(plan.PINS[name], sha(HERE / name), name)

    def test_admission_bytes_are_exactly_the_worker_plan(self):
        raw = (json.dumps(worker.PLAN, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
        self.assertEqual((HERE / 'c135-admission.json').read_bytes(), raw)
        self.assertEqual(worker.PLAN['scope'], 'c135-refined-domain-four-step-continuation')
        self.assertEqual(worker.PLAN['c134_gate_negative'],
                         dict(gate=C134_GATE, receipt=C134_RECEIPT, error='wrong C134 manifest'))
        self.assertEqual(worker.PLAN['c124_original']['walks'][1],
                         'bd6032078d69d17dce07ad5b7096b31b278102cbaa0b61186eac669cfccd6221')
        self.assertEqual(worker.PLAN['c123_original']['walks'], list(worker.site.OLD_WALKS))

    def test_recorded_c134_gate_negative_matches_constants(self):
        gate_raw = (HERE / 'c134_readback_20261216/execution-gate.json').read_bytes()
        receipt_raw = (HERE / 'c134_readback_20261216/receipt.json').read_bytes()
        self.assertEqual(hashlib.sha256(gate_raw).hexdigest(), C134_GATE)
        self.assertEqual(hashlib.sha256(receipt_raw).hexdigest(), C134_RECEIPT)
        self.assertEqual(receipt_raw, (HERE / 'ts58_c134_20261210.json').read_bytes())
        self.assertEqual(sha(HERE / 'c134_readback_20261216/private-error.txt'),
                         '2ae54527a0542afcae097a17b8b89bdf08c78f6f0d0f801ee7ce9abde291858f')
        gate = json.loads(gate_raw)
        self.assertEqual((gate['run_id'], gate['scope']), ('e2e20261210c134', 'convrot_ts58_card0_c134'))
        self.assertEqual(gate['start_comment'],
                         'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7759210978')
        self.assertEqual(gate['lease']['note'], '#30:e2e20261210c134')
        self.assertEqual(len(gate['sources']), 98)
        self.assertEqual(gate['sources']['c134_worker.py'],
                         sha(HERE / 'c134_worker.py'))
        r = json.loads(receipt_raw)
        self.assertEqual((r['run_id'], r['completed'], r['phase'], r['error']),
                         ('e2e20261210c134', False, 'gate', 'wrong C134 manifest'))
        self.assertEqual((r['actual_positive_model_returns'], r['sampler_updates'],
                          r['completed_clips'], r['steps']), (0, 0, 0, []))
        self.assertLess(r['wall_s'], 1.0)

    def test_guard_module_binds_c135_constants(self):
        self.assertEqual(guard.cases, case)
        self.assertEqual(old_guard.cases, old_case)
        self.assertEqual(guard.CANN, 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12')
        self.assertEqual(Path(guard.__file__).name, 'c135_guard.py')
        self.assertEqual(Path(cert.__file__).name, 'c134_refined_certificate.py')


if __name__ == '__main__':
    unittest.main()
