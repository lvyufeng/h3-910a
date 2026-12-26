"""Registration checks for C141/C142; no device or network."""
import hashlib
import importlib
import json
import unittest
from pathlib import Path

E = Path(__file__).resolve().parent


def sha(name):
    return hashlib.sha256((E / name).read_bytes()).hexdigest()


class Registration(unittest.TestCase):
    def test_manifests(self):
        for key in ('c141', 'c142', 'c143'):
            cases = importlib.import_module(key + '_cases')
            m = cases.manifest()
            self.assertEqual(len(m), 113)
            self.assertEqual(len(set(m)), 113)
            self.assertEqual(len([n for n in m if n.endswith('.json')]), 14)
            self.assertIn('c140_worker.py', m)
            self.assertIn('c141_lean_runtime.py', m)
            self.assertIn(key + '_worker.py', m)
            self.assertIn(key + '-admission.json', m)

    def test_worker_pins(self):
        for key in ('c141', 'c142', 'c143'):
            worker = importlib.import_module(key + '_worker')
            for name, pin in worker.NEW_PINS.items():
                self.assertEqual(sha(name), pin, name)
            adm = (E / (key + '-admission.json')).read_bytes()
            self.assertEqual(hashlib.sha256(adm).hexdigest(), worker.ADMISSION_SHA)
            self.assertEqual(worker.PLAN, json.loads(adm))

    def test_launch_plan(self):
        import round43_cases as registry
        for key in ('c141', 'c142', 'c143'):
            plan = importlib.import_module(key + '_launch_plan')
            cases = importlib.import_module(key + '_cases')
            for name, pin in plan.PINS.items():
                self.assertEqual(sha(name), pin, name)
            sources, metadata, env = plan.prepare(registry, E)
            self.assertEqual(len(sources), 113)
            self.assertEqual(len(metadata), 14)
            self.assertIn(key + '_worker.py', sources)
            self.assertIn('c141_lean_runtime.py', sources)
            self.assertIsInstance(env, str)
            self.assertNotEqual(cases.comment(), 'PENDING_COMMENT')

    def test_c140_pins(self):
        import c141_lean_runtime as runtime
        for name, pin in (('ts58_c140_20261210.json', runtime.C140_RECEIPT),
                          ('c140_readback_20261224/execution-gate.json', runtime.C140_GATE)):
            self.assertEqual(sha(name), pin)


if __name__ == '__main__':
    unittest.main()
