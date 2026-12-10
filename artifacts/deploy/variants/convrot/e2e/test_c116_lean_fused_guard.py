"""Controller-only guard contract tests; no fabricated parent or device execution."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from . import c116_lean_fused_guard as m
HERE=Path(__file__).resolve().parent

class GuardExperiment(unittest.TestCase):
    def test_gate_requires_separate_successful_c113_not_scanner_or_single_site(self):
        for k in ('c93','c100','c109'):
            b=(HERE/('ts58_'+k+'_20261210.json')).read_bytes()
            with self.assertRaisesRegex(ValueError,'HOLD'):m.accepted113(b,m.core.h(b),{}, {})
        for wrong in (m.FIXED,m.parent.PINS,m.FIXED|{'c113_receipt':m.FIXED['c109_receipt'],'c113_gate':m.FIXED['c109_gate']}):
            b=m.prev.encode(wrong)
            with self.assertRaisesRegex(ValueError,'HOLD'):m.review(b,m.core.h(b))
        for n,pin in m.FROZEN.items():self.assertEqual(m.core.h((HERE/n).read_bytes()),pin,n)
        self.assertEqual(len(m.PHASES),7);self.assertEqual((m.LIMIT,m.MARGIN),(1500,1640));self.assertEqual(set(m.PHASES[1:]),{'original_1','original_2','fast_1','fast_2','restored_1','restored_2'})

    def test_c93_physically_qualified_and_dual_readback_strict(self):
        raw=(HERE/'ts58_c93_20261210.json').read_bytes();z=m.core.original(raw,m.guards.SCAN_PINS['c93_receipt']);m.guards.check_c93(z)
        self.assertEqual(z['c90_object'],m.FIXED['guard_object']);self.assertEqual(z['c90_metadata'],m.FIXED['guard_metadata']);self.assertFalse(z['witness_verdict']['scan_mismatches'])
        import torch as t
        q=t.tensor([2.],dtype=t.float16);k=q+1;v=q+2;scaled=(q*m.core.raw.q65.SCALE).contiguous();d={'method':'global','cube_upper':100,'certified':True};op=SimpleNamespace(guard=lambda:True);scan=SimpleNamespace(calls=0)
        def old(_op,_q,_k,_v,pad,row):row['domain']=dict(d);return scaled
        def fast(*args):scan.calls+=1;return scaled,dict(d)
        with patch.object(m.parent,'domain',side_effect=old) as a,patch.object(m.guards,'checked_domain',side_effect=fast) as b:
            for mode in m.PHASES:
                with self.subTest(mode=mode):self.assertTrue(t.equal(m.select(t,op,scan,q,k,v,2,mode,d,{}),scaled))
            self.assertEqual(scan.calls,3);self.assertEqual((a.call_count,b.call_count),(5,3))
            with self.assertRaisesRegex(ValueError,'wrong guard hits or C113'):m.select(t,op,scan,q,k,v,2,'fast_1',d|{'cube_upper':999},{})
        def wrong(*args):scan.calls+=1;return scaled+1,dict(d)
        with patch.object(m.parent,'domain',side_effect=old),patch.object(m.guards,'checked_domain',side_effect=wrong):
            with self.assertRaisesRegex(ValueError,'scaled query words'):m.select(t,op,scan,q,k,v,2,m.PHASES[0],d,{})

    def test_missing_timing_or_p95_not_inferred(self):
        z=json.loads((HERE/'ts58_c93_20261210.json').read_bytes())
        for bad in ({},z['block_aba'],{'dual_guard_warmup':z['real_guard_proof']}):
            with self.assertRaisesRegex(ValueError,'incomplete predeclared A/B/A'):m.summarize(bad,{})

    def test_local_primary_receipt_if_available_requires_positive_external_pin(self):
        # Do NOT take the SHA from this file itself as permission. This optional
        # observation is only a rejection test, not a source of registration pins.
        p=HERE/'ts58_c113_20261210.json'
        if p.exists():
            with self.assertRaises(ValueError):m.accepted113(p.read_bytes(),m.parent.PINS['c100_receipt'],{}, {})

if __name__=='__main__':unittest.main()
