"""Offline C95 math and admission tests, never card/weights/TIK evidence."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch as t

from . import c95_decoder_split as a, c70_fenced_decoder_fa as original


def cpu_mm(t, lhs, rhs):
    assert lhs.dtype==rhs.dtype==t.float16
    assert lhs.is_contiguous() and rhs.is_contiguous() and all(x%16==0 for x in (*lhs.shape,*rhs.shape))
    return lhs.float()@rhs.float()


class Split(unittest.TestCase):
    def test_reachable_half_p_rejects_but_split_reaches_nearest(self):
        r={}
        a._reachable_on_device(t,np,t.device('cpu'),lambda:True,r,mm=cpu_mm)
        self.assertGreater(r['single_half_p_abs'],a.ABS)
        self.assertLess(r['split_p_abs'],a.ABS)
        self.assertAlmostEqual(r['single_half_p_abs'],.00227847,places=7)
        self.assertAlmostEqual(r['first_component_nearest_half_error'],.000020166,places=8)
        self.assertTrue(r['split_reaches_first_component_grid_floor'])
        self.assertEqual((r['cube_pv_chunks'],r['compared_half_words']),(8,1024))

    def test_all_keys_chunk_order_and_odd_tail_against_independent_dense(self):
        rng=np.random.default_rng(95)
        q,k,v=[t.from_numpy(rng.normal(size=(1,2,272,a.D)).astype(np.float16)) for _ in range(3)]
        live=261
        calls=[]
        def count(t,x,y):
            calls.append((tuple(x.shape),tuple(y.shape)))
            return cpu_mm(t,x,y)
        row={}
        out,lse=a._split_core(t,q,k,v,live=live,authorize=lambda:True,row=row,mm=count)
        s=(q[:,:,:live]*a.SCALE).numpy().astype(np.float64)@k[:,:,:live].numpy().astype(np.float64).swapaxes(-1,-2)
        m=s.max(-1,keepdims=True)
        e=np.exp(s-m)
        den=e.sum(-1,keepdims=True)
        want=(e/den)@v[:,:,:live].numpy().astype(np.float64)
        np.testing.assert_allclose(out.numpy(),want,rtol=0,atol=a.ABS)
        np.testing.assert_allclose(lse.numpy(),(m+np.log(den))[...,0],rtol=0,atol=2e-6)
        self.assertEqual((row['query_rows'],row['qk_cube_calls'],row['pv_cube_calls']),(522,4,8))
        self.assertTrue(all(lhs[-1] in (a.D,a.K_CHUNK) for lhs,_ in calls))
        first,_=a._words(t,out,lse,None)
        for mode in ('duplicate','poison','restored'):
            if mode=='poison':
                k[:,:,live:]=48.; v[:,:,live:]=-127.
            elif mode=='restored':
                k[:,:,live:]=0.; v[:,:,live:]=0.
            x,l=a._split_core(t,q,k,v,live=live,authorize=lambda:True,row={},mm=cpu_mm)
            self.assertEqual(a._words(t,x,l,first)[1],(0,0))
        native=a.attention
        with self.assertRaisesRegex(ValueError,'unadmitted'), patch.object(a.wide,'_runtime',side_effect=ValueError('unadmitted runtime')):
            native(t,q,k,v,lambda:True,{})

    def test_six_analytic_controls_remain_at_original_cap(self):
        g=original.c58.Geometry(a.N,a.LIVE,1,a.D)
        pristine=None
        for name in original.c58.CASES:
            with self.subTest(name=name):
                q,k,v=(t.from_numpy(x) for x in original.c58.fixture(np,name,g))
                o,l=a._split_core(t,q,k,v,live=g.live,authorize=lambda:True,row={},mm=cpu_mm)
                pad=np.zeros(g.shape,np.float16)
                pad[:,:,:g.live]=o.numpy()
                report={}
                original.c58.inspect_output(np,name,pad,report,g)
                self.assertEqual(report['tolerance_abs'],2**-9)
                if name=='boundary':
                    pristine,_=a._words(t,o,l,None)
                elif name in ('poison_tail','boundary_repeat'):
                    self.assertEqual(a._words(t,o,l,pristine)[1],(0,0))

    def test_case_and_full_word_gate_fail_closed(self):
        args=dict(CASES={'c95':('c95_decoder_split',420,550,[])},COMMENT='1',files=lambda _:tuple(a.MANIFEST),
                  parent=lambda _:a.PARENT,comment=lambda _:'1234')
        self.assertEqual(a.registration(SimpleNamespace(**args)),'1234')
        self.assertEqual((len(a.MANIFEST),a.WORDS,a.RRMSE),(29,3680256,.02))
        for fix in (dict(parent=lambda _:a.old.PARENT),dict(comment=lambda _:'7582428427'),dict(files=lambda _:tuple(a.old.MANIFEST))):
            with self.assertRaisesRegex(ValueError,'C95 manifest'):
                a.registration(SimpleNamespace(**(args|fix)))
        o=t.ones((1,a.H,a.LIVE,a.D),dtype=t.float16)
        l=t.ones((1,a.H,a.LIVE),dtype=t.float32)
        bank,_=a._words(t,o,l,None)
        o[0,13,1796,-1]=1.0009765625
        l.view(t.int32)[0,3,243]+=1
        self.assertEqual(a._words(t,o,l,bank)[1],(1,1))


if __name__=='__main__':
    unittest.main()
