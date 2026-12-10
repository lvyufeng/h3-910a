"""C81 fixed-order math, strict scope and complete word comparison; CPU only."""
from pathlib import Path
import unittest
import numpy as np
import torch as t
from . import c81_deterministic_primary as f

class TestDeterministicPrimary(unittest.TestCase):
    def test_chunked_is_exact_c74_pair_tree(self):
        gen=t.Generator().manual_seed(81)
        for n in (1,13,64,255,256,257,1301,12990):
            e=t.rand((3,n),generator=gen);u=t.rand((3,n),generator=gen)*1e-7
            for chunk in (16,128,256):
                den,err=f.tree_sums(t,e,u,chunk);self.assertTrue(t.equal(den[:,0],f.fp.tree(t,e,1)));self.assertTrue(t.equal(err[:,0],f.fp.tree(t,u,1)))
        with self.assertRaises(ValueError):f.tree_sums(t,e,u,17)
        with self.assertRaises(ValueError):f.tree_sums(t,e.half(),u,16)

    def test_word_diff_ulp_signzero_and_domains(self):
        for dtype,ud,one in [('<f2','<u2',0x3c00),('<f4','<u4',0x3f800000)]:
            sign=1<<(np.dtype(ud).itemsize*8-1)
            a=np.array([sign|one,sign,0,one,one+1,sign|one],dtype=ud).view(dtype).reshape(1,3,2);b=a.copy();u=b.view(ud);u[0,0,0]+=1;u[0,0,1]=0;u[0,2,0]+=3
            r=f.compare_arrays(np,a,b,2,device_arrays=False);self.assertEqual(r['regions']['live']['different'],2);self.assertEqual(r['regions']['pad']['different'],1);self.assertEqual(r['regions']['live']['max_ulp'],1);self.assertEqual(r['regions']['pad']['max_ulp'],3);self.assertFalse(r['all_words_match'])
            self.assertTrue(f.compare_arrays(np,a,a,2,device_arrays=False)['all_words_match']);z=a.copy();z[0,0,0]=np.nan;self.assertFalse(f.compare_arrays(np,z,z,2,device_arrays=False)['all_words_match'])

    def test_pv_cancellation_and_coefficient_guard(self):
        # A one-limb method gives exactly zero here.
        e=t.zeros((4,16));e[:,0]=.5+2**-13;e[:,1]=.5-2**-13;v=t.zeros((16,3),dtype=t.float16);v[0]=4096;v[1]=-4096
        got,ratio,den=f.pv(t,e,v,lambda t,a,b:a.float()@b.float());self.assertTrue((got==1).all());self.assertTrue((ratio==0).all());self.assertTrue((den==1).all())

    def test_failed_c74_is_reference_evidence_not_new_golden(self):
        raw=(Path(__file__).parent/'ts58_c74_20261210.json').read_bytes();r=f.prior(raw);self.assertFalse(r['completed']);self.assertNotEqual(r['real_passes']['first']['all_fp16_attention_sha256'],r['real_passes']['warm']['all_fp16_attention_sha256']);self.assertEqual(f.LEGS,('clean_first','clean_repeat','poison_tail'))
        with self.assertRaises(ValueError):f.prior(raw+b' ')

if __name__=='__main__':unittest.main()
