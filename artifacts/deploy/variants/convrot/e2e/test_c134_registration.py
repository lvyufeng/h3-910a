"""Offline registration checks for C134. No network, device or launch authority."""
import hashlib
import json
from pathlib import Path
import unittest

if __package__:
    from . import c134_cases as case, c134_launch_plan as plan, c134_worker as worker
    from . import c134_refined_certificate as cert, c134_guard as guard, round43_cases as registry
else:
    import c134_cases as case
    import c134_launch_plan as plan
    import c134_worker as worker
    import c134_refined_certificate as cert
    import c134_guard as guard
    import round43_cases as registry

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Registration(unittest.TestCase):
    def test_manifest_is_the_frozen_c124_set_plus_five_files(self):
        inherited = tuple(registry.files('c124'))
        manifest = case.manifest()
        self.assertEqual(len(inherited), 93)
        self.assertEqual(manifest, tuple(dict.fromkeys(inherited + case.NEW_FILES)))
        self.assertEqual(len(manifest), 98)
        self.assertEqual(set(manifest) - set(inherited), set(case.NEW_FILES))
        self.assertEqual(case.RUN, 'e2e20261210c134')
        self.assertEqual(case.SCOPE, 'convrot_ts58_card0_c134')
        self.assertEqual((case.SECONDS, case.MARGIN, case.ENTRY), (2100, 2240, 'c134_worker'))
        self.assertEqual(case.comment(), '7759210978')
        self.assertEqual(case.parent(), case.RUN)

    def test_controller_plan_locks_every_new_file_and_inherits_c124(self):
        sources, metadata, env = plan.prepare(registry, HERE)
        self.assertEqual(len(sources), 98)
        self.assertEqual(set(sources), set(case.manifest()))
        self.assertEqual(len(metadata), 12)
        self.assertEqual(metadata - {'c134-admission.json'},
                         {n for n in registry.files('c124') if n.endswith('.json')})
        for name, pin in plan.PINS.items():
            self.assertEqual(sha(HERE / name), pin, name)
            self.assertEqual(sources[name], pin, name)
        self.assertEqual(sha(HERE / 'c134-admission.json'),
                         worker.ADMISSION_SHA)
        self.assertIn('VLLM_OMNI_910A_TE_DTYPE=fp16', env)
        self.assertIn('H3_C96_RECEIPT_SHA256=', env)

    def test_worker_pins_match_the_five_new_files(self):
        self.assertEqual(set(worker.NEW_PINS), set(case.NEW_FILES) - {'c134_worker.py'})
        for name, pin in worker.NEW_PINS.items():
            self.assertEqual(sha(HERE / name), pin, name)
        self.assertEqual(worker.ADMISSION_SHA, plan.PINS['c134-admission.json'])
        self.assertEqual(plan.PINS['c134_cases.py'], sha(HERE / 'c134_cases.py'))
        self.assertEqual(plan.PINS['c134_worker.py'], sha(HERE / 'c134_worker.py'))
        self.assertEqual(plan.PINS['c134_guard.py'], sha(HERE / 'c134_guard.py'))
        self.assertEqual(plan.PINS['c134_refined_certificate.py'], sha(HERE / 'c134_refined_certificate.py'))

    def test_admission_bytes_are_exactly_the_worker_plan(self):
        raw = (json.dumps(worker.PLAN, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
        self.assertEqual((HERE / 'c134-admission.json').read_bytes(), raw)
        self.assertEqual(worker.PLAN['c124_original'], dict(
            gate='3cc8352564646c40927717b4af7884faa7612cab87b42d6b330700efde9fc195',
            receipt='39f03cf173f7091b52f115b63ffa256968b2990bfd3900541a2d979331d90ca5',
            walks=['98a7c3b48381729270f716863e26294ec77f4d22e1d29c416e272292f17725ad',
                   'bd6032078d69d17dce07ad5b7096b31b278102cbaa0b61186eac669cfccd6221',
                   '1bc7b874ebb31f2c7daac2f6861e270942b8c0b648ae445bfe64258cc7a748f8']))
        self.assertEqual(worker.PLAN['c123_original']['walks'], list(worker.site.OLD_WALKS))

    def test_guard_module_binds_c134_constants_and_is_separate_from_round43_guard(self):
        self.assertEqual(guard.cases, case)
        self.assertEqual(guard.CANN, 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12')
        self.assertEqual(Path(guard.__file__).name, 'c134_guard.py')
        self.assertEqual(Path(cert.__file__).name, 'c134_refined_certificate.py')


if __name__ == '__main__':
    unittest.main()
