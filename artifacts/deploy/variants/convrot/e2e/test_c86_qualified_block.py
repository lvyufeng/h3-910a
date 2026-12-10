"""C86 offline measurements/identity contract tests; no NPU or timing claims."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from . import c86_qualified_block as m

class QualifiedBlock(unittest.TestCase):
    def test_current_object_gate_and_independent_C79_receipt(self):
        src=Path(__file__).parent/'ts58_c79_20261210.json';r=m.checks.original(src.read_bytes(),m.PINS['c79_receipt']);fa_hash=m.checks.check_c79(r,m.PINS);self.assertEqual(fa_hash,'e8c371fecf4ef1e3868e011bbd8aa5f2b54f74093a6a1b0ec9c797e1842fa88e');self.assertEqual(r['cases'][m.raw.CASES[-1]]['control']['clean']['sample']['violations'],10)
        for k in ('c79_object','c79_metadata'):
            with self.assertRaises(ValueError):m.checks.check_c79(r,m.PINS|{k:'a'*64})
        with self.assertRaises(ValueError):m.checks.original(src.read_bytes(),m.PINS['c79_gate'])

    def test_never_return_quarantined_values(self):
        self.assertEqual(m.returning_backend('C79_corrected'),'C79_corrected')
        for label in ('C75_control','C75_restored','C57','C79','unknown'):
            with self.assertRaisesRegex(ValueError,'rejected FA'):m.returning_backend(label)
        w=object.__new__(m.WrappedFA)
        for label in ('C75_control','C75_restored'):
            with self.assertRaisesRegex(ValueError,'rejected FA'):w.checked_call(label,None,None,None,2,for_block=True)

    def test_clock_cannot_attribute_another_block_or_raw_bracket(self):
        g=m.intervals(9,10,12,18,20,outer=(7,25));self.assertEqual([g[k] for k in ('domain_and_scale_ns','nd_to_nz_and_init_ns','raw_launch_and_fences_ns','nz_to_nd_and_fence_ns','wrapper_ns','rest_of_block_ns','block_ns')],[1,2,6,2,11,7,18]);self.assertLessEqual(g['raw_launch_and_fences_ns'],g['wrapper_ns']);self.assertLessEqual(g['wrapper_ns'],g['block_ns'])
        for outer in ((11,25),(7,18),(25,7)):
            with self.assertRaises(ValueError):m.intervals(9,10,12,18,20,outer=outer)
        for vals in ((9,8,12,18,20),(9,10,12,12,20),(9,10,12,18,16)):
            with self.assertRaises(ValueError):m.intervals(*vals)

    def test_median_breakdown_selects_one_call_at_full_52_kernel_scope(self):
        data=[{'timing':m.intervals(10,11,12,n,n+2,outer=(0,b))} for n,b in [(16,100),(80,90),(44,110)]];s=m.summary(data,block=True);self.assertEqual(s['median_sample_index'],0);self.assertAlmostEqual(s['median_s'],100e-9);self.assertAlmostEqual(s['raw_s_same_sample'],4e-9);self.assertNotEqual(s['raw_s_same_sample'],32e-9);self.assertEqual(m.checks.KERNEL_ORDER,('qkv',)*13+('out','fc1','fc2')*13)
        with self.assertRaisesRegex(ValueError,'three'):m.summary(data[:2],block=True)

if __name__=='__main__':unittest.main()
