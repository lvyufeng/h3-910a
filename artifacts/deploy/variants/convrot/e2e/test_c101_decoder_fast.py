"""C101 layout, arithmetic and admission regressions; CPU/mocks only."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import c101_decoder_fast as a, c70_fenced_decoder_fa as original

HERE=Path(__file__).resolve().parent


def mm(t,x,y):
    assert x.dtype==y.dtype==t.float16 and x.is_contiguous() and y.is_contiguous()
    assert all(z%16==0 for z in (*x.shape,*y.shape))
    return x.float()@y.float()


class Math(unittest.TestCase):
    def test_pack_exactly_matches_c95_per_chunk_hi_then_lo_including_partial_tail(self):
        hi=(torch.arange(16*517)%1024).view(16,517).half()
        lo=-hi
        packed=a._pack_limbs(torch,hi,lo)
        self.assertTrue(packed.is_contiguous())
        self.assertEqual(tuple(packed.shape),(3,32,256))
        for chunk in range(3):
            j=chunk*256
            x=torch.cat((hi[:,j:j+256],lo[:,j:j+256]),0)
            x=torch.nn.functional.pad(x,(0,256-x.shape[1]))
            self.assertTrue(torch.equal(x.view(torch.int16),packed[chunk].view(torch.int16)))

    def test_reachable_single_half_p_negative_and_candidate_half_floor(self):
        row={}
        a._reachable(torch,np,torch.device('cpu'),lambda:True,row,mm=mm)
        self.assertGreater(row['c95_one_half_p_and_split_control']['single_half_p_abs'],a.ABS)
        self.assertLessEqual(row['max_abs'],a.ABS)
        self.assertAlmostEqual(row['first_component_floor'],.000020166,places=8)
        self.assertTrue(row['reaches_first_component_floor'])

    def test_larger_query_tiles_keep_full_keys_and_match_c95_and_fp64(self):
        rng=np.random.default_rng(101)
        live=1033
        q,k,v=[torch.from_numpy(rng.normal(size=(1,1,1056,a.D)).astype(np.float16)) for _ in range(3)]
        row,old={},{}
        x,l=a._core(torch,q,k,v,live=live,authorize=lambda:True,row=row,mm=mm)
        y,j=a.base._split_core(torch,q,k,v,live=live,authorize=lambda:True,row=old,mm=mm)
        m=(q[:,:,:live]*a.SCALE).numpy().astype(np.float64)@k[:,:,:live].numpy().astype(np.float64).swapaxes(-1,-2)
        top=m.max(-1,keepdims=True)
        e=np.exp(m-top)
        ref=(e/e.sum(-1,keepdims=True))@v[:,:,:live].numpy().astype(np.float64)
        np.testing.assert_allclose(x.numpy(),ref,rtol=0,atol=a.ABS)
        self.assertTrue(torch.equal(x.view(torch.int16),y.view(torch.int16)))
        self.assertTrue(torch.equal(l.view(torch.int32),j.view(torch.int32)))
        self.assertEqual((row['query_rows'],row['qk_cube_calls'],row['pv_cube_calls']),(1033,2,10))
        self.assertEqual((old['qk_cube_calls'],old['pv_cube_calls']),(5,25))
        first,_=a.base._words(torch,x,l,None)
        for i in range(3):
            if i==1:
                k[:,:,live:]=48.; v[:,:,live:]=-127.
            if i==2:
                k[:,:,live:]=0.; v[:,:,live:]=0.
            p,z=a._core(torch,q,k,v,live=live,authorize=lambda:True,row={},mm=mm)
            self.assertEqual(a.base._words(torch,p,z,first)[1],(0,0))

    def test_all_original_analytic_cases_keep_fixed_cap(self):
        g=original.c58.Geometry(a.N,a.LIVE,1,a.D)
        clean=None
        for name in original.c58.CASES:
            with self.subTest(name=name):
                qkv=[torch.from_numpy(x) for x in original.c58.fixture(np,name,g)]
                row={}
                o,l=a._core(torch,*qkv,live=g.live,authorize=lambda:True,row=row,mm=mm)
                pad=np.zeros(g.shape,np.float16)
                pad[:,:,:g.live]=o.numpy()
                original.c58.inspect_output(np,name,pad,row,g)
                self.assertEqual(row['tolerance_abs'],2**-9)
                self.assertEqual((row['qk_cube_calls'],row['pv_cube_calls']),(2,16))
                if name=='boundary':
                    clean,_=a.base._words(torch,o,l,None)
                elif name in ('poison_tail','boundary_repeat'):
                    self.assertEqual(a.base._words(torch,o,l,clean)[1],(0,0))


class Admission(unittest.TestCase):
    def test_frozen_c95_genuine_first_receipt_and_tamper(self):
        def read(stem):
            return (HERE/f'ts58_{stem}_20261210.json').read_bytes()
        artifact,prior=original.prior_control(read('c64'))
        x70=a.pin.rejected_control(original,read('c70'),artifact,prior)
        x77=a.c83.c77_control(original,read('c77'),artifact,prior,x70)
        h=a.old.historical(original,read('c79'),read('c83'),artifact,prior,x77)
        r=a.history(original,read('c95'),artifact,prior,h)
        self.assertTrue(r['timing_not_used_as_baseline'])
        self.assertEqual(r['actual_live_half_words'],3680256)
        with self.assertRaisesRegex(ValueError,'frozen genuine C95'):
            a.history(original,read('c95')+b' ',artifact,prior,h)

    def test_fresh_private_registration_fails_closed(self):
        args=dict(CASES={'c101':('c101_decoder_fast',420,550,[])},COMMENT='11',
                  files=lambda _:tuple(a.MANIFEST),parent=lambda _:a.PARENT,comment=lambda _:'12')
        self.assertEqual(a.registration(SimpleNamespace(**args)),'12')
        self.assertEqual(len(a.MANIFEST),30)
        for fix in (dict(parent=lambda _:'e2e20261210c100'),dict(comment=lambda _:'7585513318'),dict(files=lambda _:tuple(a.base.MANIFEST))):
            with self.assertRaisesRegex(ValueError,'C101 source manifest'):
                a.registration(SimpleNamespace(**(args|fix)))

    def test_three_paired_triples_check_each_result_and_keep_raw_separate(self):
        events=[]
        qkv=(None,None,None)
        x=torch.ones((1,2,3,64),dtype=torch.float16)
        ell=torch.ones((1,2,3),dtype=torch.float32)
        t=SimpleNamespace(npu=SimpleNamespace(synchronize=lambda:None),device=lambda name:name,int16=torch.int16,int32=torch.int32)
        first,_=a.base._words(t,x.transpose(1,2),ell,None)
        r=SimpleNamespace(_padded=lambda *x:qkv)
        def op(tag):
            def f(*args):
                events.append(tag)
                return x,ell
            return f
        row={}
        with patch.object(a.base,'attention',op('base')), patch.object(a,'attention',op('fast')), patch.object(a,'_score',return_value=True) as score:
            a._paired(r,t,qkv,lambda:True,first,(),row)
        self.assertEqual(events,['base','fast','base']*3)
        self.assertEqual(score.call_count,9)
        self.assertEqual(len(row['trials']),3)
        self.assertIsNone(row['raw_kernel_timing'])
        bad={}
        x[0,0,2,63]=2.
        with patch.object(a.base,'attention',op('base')), patch.object(a,'attention',op('fast')),patch.object(a,'_score',return_value=True):
            with self.assertRaisesRegex(ValueError,'timed C101 output changed'):
                a._paired(r,t,qkv,lambda:True,first,(),bad)
        self.assertEqual(bad,{})


if __name__=='__main__':
    unittest.main()
