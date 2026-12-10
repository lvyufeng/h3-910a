"""Negative transport checks for the separately owned recovery manifest, offline only."""
from pathlib import Path
import unittest
from unittest.mock import patch
from . import c121_launch_plan as plan, round43_cases as registry

class Closure(unittest.TestCase):
    def test_unregistered_or_wrong_historical_sources_do_not_admit(self):
        class Fake:
            CASES={**registry.CASES,'c121':('c121_request_fused_steps',2100,2240,[])}
            def __init__(self):self.omit=False
            def files(self,key):
                if key!='c121':return registry.files(key)
                names=set(registry.files('c119'))|set(registry.files('c113'))|{plan.WORKER,'c121-admission.json'}
                return tuple(sorted(names-({'c119-admission.json'} if self.omit else set())))
            def comment(self,k):return '1788222111' if k=='c121' else registry.comment(k)
            def parent(self,k):return ('e2e20261210c121' if k=='c121' else registry.parent(k))
        r=Fake();e=Path(plan.__file__).resolve().parent;worker=plan.source.sha((e/plan.WORKER).read_bytes());m,h,env=plan.prepare(r,e,worker);self.assertEqual(len(m),88);self.assertEqual(m['c121-admission.json'],plan.ADMISSION);self.assertEqual(set(m)-set(registry.files('c119'))-set(registry.files('c113')),{plan.WORKER,'c121-admission.json'});self.assertIn('c113-admission.json',h);self.assertEqual(env,plan.source.extras(e))
        with self.assertRaisesRegex(ValueError,'changed inherited code'):plan.prepare(r,e,'f'*64)
        with patch.object(plan,'FIXED','0'*64),self.assertRaisesRegex(ValueError,'changed inherited code'):plan.prepare(r,e,worker)
        r.omit=True
        with self.assertRaisesRegex(ValueError,'exact case union'):plan.prepare(r,e,worker)

if __name__=='__main__':unittest.main()
