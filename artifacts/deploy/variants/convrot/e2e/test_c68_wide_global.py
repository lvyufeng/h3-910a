"""Offline mathematical tests only. Mock wide cube accumulation on CPU; not fallback."""
from pathlib import Path
import unittest
from unittest.mock import Mock
import numpy as np
import torch as t
from . import c68_wide_global as gate,wide_global_attention as w

def mm(t,a,b):return a.float()@b.float()

class TestWide(unittest.TestCase):
    def test_frozen_rejection_not_self_gold(self):
        raw=(Path(__file__).parent/'ts58_c65_20261210.json').read_bytes();r=gate.prior(raw);self.assertFalse(r['oracle_passed']);self.assertTrue(r['C55_self_hash_match']);self.assertEqual(r['cases'][gate.KEY]['published_clean']['violations'],647)
        with self.assertRaises(ValueError):gate.prior(raw+b' ')

    def test_cube_witnesses_signed_tiny(self):
        self.assertEqual(w.witness(t,'cpu',mm=mm)['cancellation'],1.);api=Mock();a=Mock();b=Mock();a.dtype=b.dtype=api.float16;a.device=b.device='npu:0';a.shape=(16,128);b.shape=(128,16);z=api.mm.return_value;z.dtype=api.float32;z.device='npu:0';z.shape=(16,16);self.assertIs(w._mm(api,a,b),z);api.mm.assert_called_once_with(a,b,out_dtype=api.float32)

    def test_limb_error_normal_and_floor(self):
        g=t.Generator().manual_seed(29);e=t.cat((t.rand(16384,generator=g),t.logspace(-45,0,16384,base=10),t.tensor([0.,.5+2.**-13,.5-2.**-13,2.**-29,2.**-41,1.])));hi,lo,err=w.limbs(t,e);self.assertEqual((hi.dtype,lo.dtype),(t.float16,t.float16));self.assertTrue(bool(((lo==0)|(lo.abs()>=2.**-14)).all()));self.assertTrue(bool(((hi==0)|(hi.abs()>=2.**-14)).all()));ex=e.double()-hi.double()/w.S1-lo.double()/w.S2;self.assertTrue(t.equal(ex,err.double()));self.assertTrue(bool((ex.abs()<=e.double()*(2.**-22)+2.**-41).all()));self.assertTrue(bool((lo<0).any()))

    def test_weighted_numerator_vs_strict_float_reference(self):
        gen=t.Generator().manual_seed(1068);e=t.randn(16,16384,generator=gen);e=(e-e.amax(1,keepdim=True)).exp();v=(t.rand(16384,32,generator=gen)-.5).half();y,r,den=w.pv(t,e,v,mm);want=e.double()@v.double()/e.double().sum(1,keepdim=True);self.assertTrue(t.allclose(y.double(),want,atol=1e-6,rtol=1e-5));self.assertLess(r.max(),w.COEFF_L1_REL)

    def test_coverage_sample_and_tail(self):
        ranges=w._indices(None);self.assertEqual(sum(j-i for h,rs in ranges for i,j in rs),w.H*w.N);self.assertEqual(ranges[-1][-1][-1],(12800,12992));self.assertEqual(sum(len(rs) for h,rs in w._indices(gate.o.ANCHORS)),12)
        for q in ([],[(0,0)]*2,[(0,w.N)]):
            with self.assertRaises(ValueError):w._indices(q)

if __name__=='__main__':unittest.main()
