"""Verify four-step packaging against the LIVE registry and fixed original bytes.

No device, no launch, no lease. The real round43_cases registration is used, so
this fails if the preregistered comment, parent, budget or manifest drifts.
"""
from pathlib import Path
from unittest.mock import patch
import unittest
from . import c123_launch_plan as plan, round43_cases as registry

E = Path(plan.__file__).resolve().parent


class Controller(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pin = plan.source.sha((E / plan.WORKER).read_bytes())
        cls.manifest, cls.json_files, cls.env = plan.prepare(registry, E, cls.pin)

    def test_live_registration_is_bound(self):
        self.assertEqual(registry.CASES['c123'][:3], ('c123_native_prefix', 2100, 2240))
        self.assertEqual(registry.parent('c123'), 'e2e20261210c123')
        self.assertEqual(registry.comment('c123'), '7612130145')
        # The preregistration must be this case's own, never a prior case's.
        self.assertNotIn(registry.comment('c123'), {registry.comment(k) for k in registry.CASES if k != 'c123'})
        self.assertEqual(len(registry.files('c123')), 90)
        self.assertEqual(len(set(registry.files('c123'))), 90)
        self.assertEqual(set(self.manifest), set(registry.files('c123')))

    def test_source_and_two_update_parent_are_bound(self):
        self.assertEqual(len(self.manifest), 90)
        self.assertEqual(self.manifest[plan.PLAN], plan.PLAN_SHA)
        self.assertEqual(self.manifest[plan.WORKER], self.pin)
        self.assertEqual(self.manifest['c121_request_fused_steps.py'], plan.C121_WORKER)
        self.assertIn(plan.PLAN, self.json_files)
        self.assertEqual(len(self.json_files), 11)
        self.assertEqual(len(self.env.split()), 16)
        # Every staged name must be a .py or an explicitly allowed JSON document.
        for name in self.manifest:
            self.assertTrue(name.endswith('.py') or name in self.json_files, name)
        # Every file must resolve to a real bounded source on this controller.
        for name, digest in self.manifest.items():
            raw = plan.source._read(plan.source.source_path(E, name), 131072)
            self.assertEqual(plan.source.sha(raw), digest, name)

    def test_refuses_changed_parent_worker_or_plan(self):
        with patch.object(plan, 'C121', '0' * 64), self.assertRaisesRegex(ValueError, 'wrong C123 source or plan'):
            plan.prepare(registry, E, self.pin)
        with self.assertRaisesRegex(ValueError, 'wrong C123 source or plan'):
            plan.prepare(registry, E, '0' * 64)

    def test_refuses_a_non_distinct_or_wrongly_parented_registration(self):
        # Capture the unpatched callables first: a patched name would recurse.
        parent, comment, files = registry.parent, registry.comment, registry.files
        with patch.object(registry, 'parent', side_effect=lambda k: 'old-parent' if k == 'c123' else parent(k)), \
             self.assertRaisesRegex(ValueError, 'distinct preregistration'):
            plan.prepare(registry, E, self.pin)
        # A malformed C123 comment reaches C123's own guard, since it no longer
        # collides with any earlier case's distinctness check.
        with patch.object(registry, 'comment', side_effect=lambda k: '7612-130145' if k == 'c123' else comment(k)), \
             self.assertRaisesRegex(ValueError, 'distinct preregistration'):
            plan.prepare(registry, E, self.pin)
        # Reusing a prior case's comment is refused too, one layer earlier, by the
        # inherited C121 distinctness rule. Never admitted either way.
        with patch.object(registry, 'comment', side_effect=lambda k: comment('c121') if k == 'c123' else comment(k)), \
             self.assertRaisesRegex(ValueError, 'incorrect C121 registration'):
            plan.prepare(registry, E, self.pin)
        with patch.object(registry, 'files', side_effect=lambda k: files('c121') if k == 'c123' else files(k)), \
             self.assertRaisesRegex(ValueError, 'wrong persistent-store manifest'):
            plan.prepare(registry, E, self.pin)


if __name__ == '__main__':
    unittest.main()
