"""Offline oracle discrimination tests; no host, card, build, or model GEMM."""
import unittest
from unittest.mock import Mock
import numpy as np
import torch
from . import c65_global_fa_oracle as f

class IndependentFA(unittest.TestCase):
    def test_fp16_q_scaling_full_keys_and_mask(self):
        t=torch; q=t.tensor([[[[4.,0.],[-4.,0.],[3.,0.],[3.,0.]]]],dtype=t.float16);k=t.tensor([[[[-2.,0.],[3.,0.],[8.,0.],[100.,100.]]]],dtype=t.float16);v=t.tensor([[[[-.5,1.],[1.25,2.],[-1.5,3.],[100.,100.]]]],dtype=t.float16);anchors=((0,0),(0,1),(0,3));y=f.reference_rows(t,q,k,v,anchors=anchors,live=3,scale=f.SCALE).numpy();expected=[]
        for _,i in anchors:
            w=np.exp(np.array([-2.,3.,8.])*float(np.float16(float(q[0,0,i,0])*f.SCALE)));expected.append(np.average([[-.5,1.],[1.25,2.],[-1.5,3.]],axis=0,weights=w))
        np.testing.assert_allclose(y,expected,rtol=2e-6); v[0,0,-1].fill_(-200.);np.testing.assert_array_equal(y,f.reference_rows(t,q,k,v,anchors=anchors,live=3,scale=f.SCALE).numpy())

    def test_closed_formula_discriminates_zero_output_and_last_key(self):
        self.assertEqual((len(f.ANCHORS),f.ANCHORS[-1],f.GROUP%224),(12,(55,12991),0));ref=f.analytic(np,'uniform');self.assertTrue(f.metrics(np,ref,ref,'synthetic')['passed']);self.assertFalse(f.metrics(np,np.zeros_like(ref),ref,'synthetic')['passed'])
        zero_last=((f.GROUP*(-.5)+(f.L-f.GROUP-1)*1.25)/f.L);self.assertGreater(ref[0,0]-zero_last,0.019)
        unequal=f.analytic(np,'two_pop');self.assertFalse(np.allclose(ref,unequal));last=f.analytic(np,'last_valid');self.assertGreater(abs(last[0,0]-last[1,0]),.1)

    def test_nonfinite_and_real_component_gate(self):
        a=np.ones((12,128),'f4');b=a.copy();b[3,9]=float('inf');self.assertFalse(f.metrics(np,b,a,'real')['passed']);b[3,9]=1.008;self.assertEqual(f.metrics(np,b,a,'real')['violations'],1)

    def test_fences_and_same_raw_dispatch(self):
        fake=Mock(); ng=Mock();lib=fake._lib.return_value; lib.fa910a_launch.return_value=0;lib.fa910a_sync.return_value=0; original=fake._lib
        for name in f.MODES:
            ng.reset_mock();lib.reset_mock();proof={'launches':0}
            with f.fences(fake,ng,name=='fenced',proof):fake._lib().fa910a_launch(123,(f.prev.FA_NAME+'__kernel0').encode(),32,1,2,3,4,5,6)
            self.assertIs(fake._lib,original);self.assertEqual(proof['launches'],1);self.assertEqual(ng.synchronize.call_count,int(name=='fenced'));self.assertEqual(lib.fa910a_sync.call_count,int(name=='fenced'));lib.fa910a_launch.assert_called_once()

if __name__=='__main__':unittest.main()
