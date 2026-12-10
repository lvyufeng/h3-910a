"""Offline numerical controls for short attention; no model or target work."""
import hashlib
from pathlib import Path
import unittest
from . import c78_short_refiner as s


def mm(t,x,y):return t.mm(x.float(),y.float())


class ShortRefinerTests(unittest.TestCase):
    def test_control_excludes_downstream_echo_as_gate(self):
        root=Path(__file__).parent;r=(root/'ts58_c73_20261210.json').read_bytes();env={'H3_C73_RECEIPT_SHA256':s.P73};v=s.control(r,env);self.assertFalse(v['admitted_sampled_only']);self.assertEqual(len(s.old.ANCHORS),13)
        for name in ('wide_global_attention.py','c73_refiner_oracle.py'):self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),s.PINS[name])
        with self.assertRaises(ValueError):s.control(r+b' ',env)
    def test_fixed_odd_axis_and_row_sum_of_noncontiguous(self):
        import torch as t
        x=t.tensor([[1.,3.,7.,11.,-5.],[2.,8.,4.,1.,-3.]],dtype=t.float32);self.assertTrue(t.equal(s.tree(t,x,1),t.tensor([17.,12.])));self.assertTrue(t.equal(s.tree(t,x.T,0),s.tree(t,x,1)))
        with self.assertRaises(ValueError):s.tree(t,x.half(),1)
    def test_signed_cancellation_tiny_term_and_tail(self):
        import torch as t
        e=t.tensor([[.5+2.**-13,.5-2.**-13,0.]],dtype=t.float32);v=t.tensor([[4096.],[-4096.],[0.]],dtype=t.float16);a,b,d=s._pv(t,e,v,mm);self.assertEqual(float(d),1.);self.assertEqual(float(a),1.);self.assertEqual(float(b),0.)
        e=t.tensor([[1.,2.**-31]],dtype=t.float32);v=t.tensor([[0.],[-32768.]],dtype=t.float16);a,b,d=s._pv(t,e,v,mm);self.assertEqual(float(a),-2.**-16)
    def test_all_keys_nonuniform_actual_math_excludes_poison_and_repeats(self):
        import torch as t, numpy as np
        gen=t.Generator().manual_seed(78573);q=t.randn((1,2,144,128),generator=gen).half();k=t.randn(q.shape,generator=gen).half();v=t.randn(q.shape,generator=gen).half();live=141;anc=((0,0),(0,129),(1,130),(1,140));rr={};a=s._full(t,q,k,v,live=live,mm=mm,auth=lambda:True,report=rr);b=s._full(t,q,k,v,live=live,mm=mm,auth=lambda:True,report={});self.assertTrue(t.equal(a.view(t.int16),b.view(t.int16)));ks=k.clone();vs=v.clone();ks[:,:,live:]=16000.;vs[:,:,live:]=-32000.;p=s._full(t,q,ks,vs,live=live,mm=mm,auth=lambda:True,report={});self.assertTrue(t.equal(a.view(t.int16),p.view(t.int16)));self.assertEqual(rr['wide_mm_calls'],12)
        y=t.stack([a[0,h,i] for h,i in anc]).float().numpy();tree=s.exact_rows(t,q,k,v,anc,live).numpy();legacy=s.old.rows(t,q,k,v,anc,live).numpy();self.assertTrue(s.old.stats(np,y,tree)['passed']);self.assertTrue(s.old.stats(np,y,legacy)['passed']);self.assertLess(float(np.abs(tree-legacy).max()),1e-5)
        v[:,:,live-1]+=20.;changed=s._full(t,q,k,v,live=live,mm=mm,auth=lambda:True,report={});self.assertFalse(t.equal(changed[:,:,:live],a[:,:,:live]))
    def test_all_rows_report_and_explicit_auth(self):
        import torch as t
        q=t.zeros((1,1,16,128),dtype=t.float16);v=t.full_like(q,3.);r={};y=s._full(t,q,q,v,live=14,mm=mm,auth=lambda:True,report=r);self.assertTrue(t.all(y==3.));self.assertEqual(r['query_rows'],16);self.assertEqual(r['min_denom'],14.)
        with self.assertRaisesRegex(ValueError,'lease'):s._full(t,q,q,v,live=14,mm=mm,auth=lambda:False,report={})

if __name__=='__main__':unittest.main()
