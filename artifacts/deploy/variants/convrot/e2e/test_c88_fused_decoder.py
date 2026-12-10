"""Offline C88 checks. No TIK installation, weights, or accelerator access."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import math
import unittest

import numpy as np
import torch

from . import c70_fenced_decoder_fa as original
from . import c88_fused_decoder as a, c88_tik_decoder as k

HERE = Path(__file__).resolve().parent
ARCHIVED_TIK = HERE.parents[3]/'diagnostics/910a-core-audit/source/tik_ops_utils.py'


def receipt(stem):
    return (HERE/f'ts58_{stem}_20261210.json').read_bytes()


def fp32_online(scores, values, *, round_scores=False, split_p=False):
    """Small independent NumPy statement model, not a TIK emulator."""
    scores, values = scores.astype(np.float32),values.astype(np.float32)
    if k.N != len(scores) or k.N != len(values):
        raise AssertionError('fixture requires all 15 physical key tiles')
    mass = np.float32(0.)
    wide_out = np.zeros(values.shape[1],np.float32)
    old_shift = None
    for lo in range(0,k.N,k.BC):
        z = scores[lo:lo+k.BC].copy()
        true = min(k.BC,k.LIVE-lo)
        z[true:] = -65504.
        z_half = z.astype(np.float16).astype(np.float32)
        shift = z_half.max()
        if old_shift is None:
            alpha = np.float32(0.)
        else:
            shift = np.maximum(old_shift,shift)
            alpha = np.exp(old_shift-shift)
        e = np.exp((z_half if round_scores else z)-shift)
        e[true:] = 0.
        p = e.astype(np.float16).astype(np.float32)
        local = (p[:,None]*values[lo:lo+k.BC]).sum(0,dtype=np.float32)
        if split_p:
            residual = (e-p).astype(np.float16).astype(np.float32)
            local += (residual[:,None]*values[lo:lo+k.BC]).sum(0,dtype=np.float32)
        wide_out = alpha*wide_out + local
        mass = alpha*mass + e.sum(dtype=np.float32)
        old_shift = shift
    return wide_out/mass, np.log(mass)+old_shift


class SourceAndInputs(unittest.TestCase):
    def test_fixed_receipts_and_strict_one_word_history(self):
        art,prior = original.prior_control(receipt('c64'))
        c70 = a.pin.rejected_control(original,receipt('c70'),art,prior)
        c77 = a.c83.c77_control(original,receipt('c77'),art,prior,c70)
        h79,h83=receipt('c79'),receipt('c83')
        result=a.historical(original,h79,h83,art,prior,c77)
        self.assertEqual((result['c83_poison_changed_words'],result['c83_checked_live_words']),(1,3680256))
        self.assertGreater(result['c77_published_abs'],a.ABS)
        self.assertLessEqual(result['c83_nearest_half_floor'],a.ABS)
        for x,y in ((h79+b' ',h83),(h79,h83+b' ')):
            with self.assertRaisesRegex(ValueError,'pinned C79/C83'):
                a.historical(original,x,y,art,prior,c77)

    def test_registration_and_non_native_build_fail_closed(self):
        table={'c88': ('c88_fused_decoder',420,550,[])}
        cached = NS(CASES=table, COMMENT='1',files=lambda _:tuple(a.MANIFEST),parent=lambda _:a.PARENT,comment=lambda _:'1234')
        self.assertEqual(a.registration(cached),'1234')
        self.assertEqual(len(a.MANIFEST),28)
        with patch.object(cached,'files',lambda _:('c88_tik_decoder.py',)), self.assertRaisesRegex(ValueError,'fresh C88/C85'):
            a.registration(cached)
        with patch.object(cached,'comment',lambda _:'7582428427'), self.assertRaisesRegex(ValueError,'fresh C88/C85'):
            a.registration(cached)
        with patch.object(cached,'CASES',{}), self.assertRaisesRegex(ValueError,'source-only'):
            a.registration(cached)
        with patch.object(k.os,'uname',lambda: NS(sysname='Linux',machine='x86_64',nodename='controller')):
            with self.assertRaisesRegex(ValueError,'requires the admitted private C88'):
                k.build(None,None,Path.cwd(),lambda:True,None,{})

    def test_exact_wide_and_reciprocal_source_patches(self):
        raw=(HERE.parent/'flash_attention_fwd_v1.py').read_bytes()
        fixed=k.c79.changed_forward(raw)
        self.assertEqual(k.sha(fixed),k.C79_PATCHED_FWD)
        self.assertEqual(fixed.count(b'precision_type=FP32')-raw.count(b'precision_type=FP32'),3)
        self.assertEqual(k.sha(k.reciprocal_source(ARCHIVED_TIK.read_bytes())),k.C75_PATCHED_REC)
        with self.assertRaisesRegex(ValueError,'unrecognized reciprocal'):
            k.reciprocal_source(ARCHIVED_TIK.read_bytes()+b' ')

    def test_unaligned_physical_tail_audits_all_251904_words(self):
        raw=torch.zeros(original.G.shape,dtype=torch.float16)
        nz=torch.from_numpy(original.c64.expected_nz(np,raw.numpy()))
        self.assertEqual(a._check_tail(torch,nz,raw),(251904,0))
        changes=((0,0,0,1797//16,1797%16,0),(0,7,2,1808//16,1808%16,10),(0,31,3,119,15,15))
        for i,index in enumerate(changes,1):
            nz[index]=i
            self.assertEqual(a._check_tail(torch,nz,raw),(251904,i))
        nz[0,0,0,1796//16,1796%16,0] = 5.  # last valid word is NOT part of the tail
        self.assertEqual(a._check_tail(torch,nz,raw),(251904,3))

    def test_tail_emits_only_one_5_of_128_partial_boundary(self):
        class DryIf:
            def __init__(self, active): self.active=active
            def __enter__(self): tik.active=self.active
            def __exit__(self,*_): tik.active=True
        class DryFor:
            def __enter__(self): return slice(None)
            def __exit__(self,*_): pass
        class NpScore:
            def __getitem__(self,ix):
                return NS(set_as=lambda val: cells.__setitem__(ix,val) if tik.active else None)
            def reshape(self,shape):
                self.flat=cells.reshape(shape)
                return self
        cells=np.zeros((8,64,16),np.float32)
        score=NpScore()
        calls=[]
        def vector(mask,start,value,reps,block_stride,repeat_stride):
            # DryFor applies all symbolic query rows. Here NumPy applies the
            # recorded contiguous 64-lane FP32 repeats at the chosen flat index.
            if tik.active:
                calls.append((mask,start,value,reps,block_stride,repeat_stride))
                cells.reshape(-1)[start:start+reps*64]=value
        class Flat:
            def __getitem__(self,i): return i
        score.reshape=lambda _:Flat()
        tik=NS(active=True,if_scope=DryIf,for_range=lambda lo,hi: DryFor(),vector_dup=vector)
        k.mask_tail(tik,score,13,-65504.)
        self.assertEqual(np.count_nonzero(cells),0)
        k.mask_tail(tik,score,14,-65504.)
        self.assertEqual(calls,[(64,1024,-65504.,112,1,8)])
        logical=cells.transpose(1,0,2).reshape(64,128)
        self.assertTrue((logical[:,:5]==0).all())
        self.assertTrue((logical[:,5:]==-65504.).all())
        k.mask_tail(tik,score,14,0.)
        self.assertEqual(np.count_nonzero(cells),0)


class MathAndReadout(unittest.TestCase):
    def test_fp32_shift_and_exp_ignore_poison_in_15th_tile(self):
        # Two distinct FP32 logits become the same Half, so using the shift
        # estimate as scores is observably wrong even on this tiny row test.
        z=np.tile([32.002,32.014],k.N//2).astype('float32')
        v=np.tile([[-8.,1.25],[8.,-.75]],(k.N//2,1)).astype('float32')
        z32=z[:k.LIVE].astype('float64')
        e=np.exp(z32-z32.max())
        g=(e[:,None]*v[:k.LIVE]).sum(0)/e.sum()
        out,lse=fp32_online(z,v)
        narrow,_=fp32_online(z,v,round_scores=True)
        self.assertTrue(np.allclose(out,g,atol=a.ABS,rtol=0.))
        self.assertFalse(np.allclose(narrow,g,atol=a.ABS,rtol=0.))
        self.assertAlmostEqual(float(lse),float(np.log(e.sum())+z32.max()),places=5)
        z[k.LIVE:]=1e9
        v[k.LIVE:]=65000.
        poisoned,lse_poison=fp32_online(z,v)
        np.testing.assert_array_equal(poisoned.view(np.int32),out.view(np.int32))
        self.assertEqual(lse_poison,lse)
        self.assertLess(math.exp(8.),65504.)

    def test_reachable_d64_half_p_can_fail_strict_absolute_gate(self):
        q = np.zeros(k.D,np.float16)
        q[:2] = 8.
        keys = np.zeros((k.N,k.D),np.float16)
        keys[:,0] = 32.
        keys[:,1] = np.tile([.002,.014],k.N//2)
        # Half Q scaled once and multiplied by Half K, accumulated in FP32.
        z = (keys.astype(np.float32)*(q*a.SCALE).astype(np.float32)).sum(1,dtype=np.float32)
        v = np.tile([[-12.,1.25],[12.,-.75]],(k.N//2,1)).astype(np.float16)
        wide,_ = fp32_online(z,v)
        split,_ = fp32_online(z,v,split_p=True)  # diagnostic only; not a native candidate
        ref_z = z[:k.LIVE].astype(np.float64)
        e = np.exp(ref_z-ref_z.max())
        ref = (e[:,None]*v[:k.LIVE].astype(np.float64)).sum(0)/e.sum()
        grid = np.arange(0x7c00,dtype=np.uint16).view(np.float16).astype(np.float64)
        floor = np.abs(np.abs(ref[:,None])-grid[None]).min(1)
        err = np.abs(wide.astype(np.float16).astype(np.float64)-ref)
        self.assertAlmostEqual(float(err[0]),.00227846678,places=9)
        self.assertAlmostEqual(float(floor[0]),.0000201659986,places=10)
        self.assertGreater(float(err.max()),a.ABS)
        self.assertLess(float(floor.max()),a.ABS)
        split_half = split.astype(np.float16).astype(np.float64)
        self.assertEqual(split_half[0],.0653076171875)
        self.assertAlmostEqual(float(abs(split_half[0]-ref[0])),float(floor[0]),places=13)

    def test_six_fixtures_have_independent_attention_and_lse_checks(self):
        for name in original.c58.CASES:
            q,key,val=original.c58.fixture(np,name)
            out=original.c58.analytic_expected(np,name)
            ell=a._fixture_lse(np,original,name)
            for h,i in ((0,0),(13,108),(31,1796),(0,1808),(31,1919)):
                z=((q[0,h,i].astype('float32')*a.SCALE).astype(np.float16).astype('float32')*key[0,h].astype('float32')).sum(-1)
                y,l=fp32_online(z,val[0,h])
                self.assertAlmostEqual(float(l),float(ell[h,i]),places=5)
                if i<k.LIVE:
                    np.testing.assert_allclose(y,out[h,(h+i)%2],atol=a.ABS,rtol=0.)

    def test_full_word_check_sees_one_unsampled_half_and_lse_bit(self):
        out=torch.ones(original.G.shape,dtype=torch.float16)
        ell=torch.ones((1,a.H,a.N),dtype=torch.float32)
        first,zero=a._bits_compare(torch,out,ell,None)
        self.assertEqual((first[0].numel(),first[1].numel(),zero),(3680256,61440,(0,0)))
        out[0,5,1808,7]=-1.  # padded output not counted in live O comparison
        self.assertEqual(a._bits_compare(torch,out,ell,first)[1],(0,0))
        out[0,3,177,5]=1.0009765625
        ell.view(torch.int32)[0,13,1797]+=1
        self.assertEqual(a._bits_compare(torch,out,ell,first)[1],(1,1))
        self.assertEqual(a.ABS,2.**-9)
        self.assertEqual(a.RRMSE,.02)

    def test_timing_is_exactly_three_clean_verified_words_or_no_result(self):
        counter=[]
        out=torch.ones((1,a.H,a.N,a.D),dtype=torch.float16)
        ell=torch.ones((1,a.H,a.N),dtype=torch.float32)
        first,_=a._bits_compare(torch,out,ell,None)
        r=NS(t=torch,prime_output=lambda: counter.append('prime'),unpack=lambda: out)
        def tick(row, *, prepacked_timing):
            self.assertTrue(prepacked_timing)
            counter.append('raw')
            return .001*len(counter)
        r.raw=tick
        with patch.object(a,'_coverage',return_value=(out[:,:,:a.LIVE],ell)):
            samples=a._timed_clean(r,first)
            self.assertEqual(counter,['prime','raw']*3)
            self.assertEqual(samples['samples_s'],[.002,.004,.006])
            out[0,0,1796,-1]=2.
            with self.assertRaisesRegex(ValueError,'timing call changed'):
                a._timed_clean(r,first)


if __name__=='__main__':
    unittest.main()
