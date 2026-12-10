"""CPU-only checks against actual C92 negative and independent small-bank maths."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import torch
from . import c100_tail_precision as m

HERE=Path(__file__).parent

def mm(t,a,b):return a.float()@b.float()

class Dense(unittest.TestCase):
    def test_global_max_masked_tail_and_all_output_words(self):
        g=torch.Generator().manual_seed(745);q=torch.randn((1,3,49,128),generator=g).half()*.1;k=torch.randn(q.shape,generator=g).half();v=torch.randn(q.shape,generator=g).half();l=39
        k[0,:,33,0]+=9.;q[0,:,::2,0]+=1.25;v[0,:,33]+=2.;opts=dict(qt=16,kt=16,mm=mm);r={};z=m._dense(torch,q,k,v,l,lambda:True,r,**opts)
        # Separate float64 reference in tests; no split mass or partial PV code.
        gold=((q.double()@k[:,:,:l,:].double().transpose(-1,-2)).softmax(-1)@v[:,:,:l,:].double()).half();self.assertTrue(torch.allclose(z.float(),gold.float(),atol=.002,rtol=.005));self.assertEqual(tuple(z.shape),(1,3,49,128));self.assertEqual((r['submitted_queries'],r['wide_mm_calls']),(147,3*3*4*3))
        k[:,:,l:,:].fill_(64.);v[:,:,l:,:].fill_(127.);r2={};repeat=m._dense(torch,q,k,v,l,lambda:True,r2,**opts);self.assertTrue(torch.equal(z.view(torch.int16),repeat.view(torch.int16)));self.assertEqual(r,r2)
    def test_signed_low_half_tail_cancellation_and_global_normalization(self):
        # Deliberate opposing values in different key chunks; coefficients would
        # be identical if prematurely rounded to one Half, output incorrectly 0.
        qs=torch.zeros((16,128),dtype=torch.float16);qs[:,0]=1.;k=torch.zeros((32,128),dtype=torch.float16);k[0,0]=2.**-13;k[16,0]=-2.**-13
        v=torch.zeros_like(k);v[0].fill_(4096.);v[16].fill_(-4096.);chunks=m._chunks(torch,k,v,32,16)
        y,den,ratio=m._tile(torch,qs,chunks,mm);want=((qs.double()@k.double().T).softmax(1)@v.double());self.assertGreater(float(y.min()),.02);self.assertTrue(torch.allclose(y.double(),want,atol=1e-4,rtol=1e-3));self.assertEqual(den.shape,(16,));self.assertLessEqual(float(ratio.max()),m.wide.COEFF_L1_REL)
    def test_tree_order_and_refuse_partial(self):
        parts=[torch.tensor(x,dtype=torch.float32) for x in (2.**24,1.,-2.**24,1.,4.)];self.assertEqual(m.pair_tree(parts),((parts[0]+parts[1])+(parts[2]+parts[3]))+parts[4]);x=torch.zeros((1,1,32,128),dtype=torch.float16)
        with self.assertRaisesRegex(ValueError,'expired'):m._dense(torch,x,x,x,30,lambda:False,{},qt=16,kt=16,mm=mm)
    def test_improvement_requires_all_components_not_two_patched_values(self):
        g=np.zeros((26,128),'f');bad=g.astype('f2');bad[2,4]=.02;bad[8,1]=-.04
        ok=np.full_like(bad,.0001);self.assertEqual([z['channel'] for z in m.improvement(np,bad,ok,g)],[4,1]);ok[4,75]=.003
        with self.assertRaisesRegex(ValueError,'no genuine improvement'):m.improvement(np,bad,ok,g)

class ImmutableEvidence(unittest.TestCase):
    def test_actual_two_word_reject_and_exact_prefix(self):
        c89=m.base.prior((HERE/'ts58_c89_20261210.json').read_bytes());blob=(HERE/'ts58_c92_20261210.json').read_bytes();r=m.prior(blob,c89);row=r['walks']['first']['layers'][45];self.assertEqual(row['oracle']['violations'],2);self.assertTrue(row['domain']['certified']);self.assertNotIn('output_sha256',row)
        with self.assertRaisesRegex(ValueError,'changed original'):m.prior(blob+b' ',c89)
        self.assertEqual(m.core.h((HERE/'c92_certified_domain.py').read_bytes()),m.C92_RUNNER)
    def test_failed_probe_not_returned_even_if_unexpectedly_passed(self):
        with patch.object(m.base._Primary,'call',return_value=object()),self.assertRaisesRegex(ValueError,'unexpectedly passed'):
            m.quarantine(None,{'input_sha256':m.base.STOP},None,None,None,{})
        with patch.object(m.base._Primary,'call',side_effect=ValueError('unknown')),self.assertRaisesRegex(ValueError,'specific C92'):
            m.quarantine(None,{'input_sha256':m.base.STOP},None,None,None,{})
    def test_admission_not_derived_from_target(self):
        p=m.PINS;b=m.prev.encode(p);self.assertEqual(m.review(b,m.core.h(b)),p);self.assertEqual(len(p),10)
        for key in p:
            b=m.prev.encode({k:v for k,v in p.items() if k!=key})
            with self.assertRaisesRegex(ValueError,'ten exact'):m.review(b,m.core.h(b))
        with self.assertRaisesRegex(ValueError,'unbound'):m.review(b,m.PINS['c92_receipt'])
        with self.assertRaisesRegex(ValueError,'wrong C100 case'):m.registration(SimpleNamespace(CASES={}))

if __name__=='__main__':unittest.main()
