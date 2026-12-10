"""Offline only: physical offsets, synthetic fixture/oracle math and untouched tiles."""
import json,math
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from . import c71_raw_primary as m

class RawPrimary(unittest.TestCase):
    def test_pinned_prerequisites_and_negative_probe_binding(self):
        p=Path(__file__).parent;raw=lambda i:(p/f'ts58_c{i}_20261210.json').read_bytes();m.prereqs(raw(64),raw(65))
        for a,b in ((raw(64)+b' ',raw(65)),(raw(64),raw(65)+b' ')):
            with self.assertRaisesRegex(ValueError,'SHA'):m.prereqs(a,b)
        self.assertEqual(m.q65.RRMSE,.02);self.assertTrue(m.CASES[-1]=='block0_real_projection_fixture')

    def test_physical_offsets_agree_with_independent_nd_layout(self):
        heads,n,d=3,64,32;x=np.arange(heads*n*d,dtype=np.uint16).reshape(heads,n,d);packed=np.zeros((heads,d//16,n//16,16,16),dtype=x.dtype)
        for group in range(d//16):
            for tile in range(n//16):packed[:,group,tile]=x[:,tile*16:(tile+1)*16,group*16:(group+1)*16]
        for h in range(heads):
            for i in range(n):
                np.testing.assert_array_equal(np.concatenate([packed.ravel()[m.nz_index(h,i,j,rows=n,width=d):m.nz_index(h,i,j,rows=n,width=d)+16] for j in range(0,d,16)]),x[h,i])
        for bad in [(0,64,0),(0,0,32),(-1,0,0)]:
            with self.assertRaises(ValueError):m.nz_index(*bad,rows=n,width=d)

    def test_chunked_synthetic_inputs_and_lse_match_population_equations(self):
        for case in m.CASES[:3]:
            f=m.q65.analytic(np,case);ls=m.analytic_lse(np,case);expected_l=[]
            for h in (0,1):
                def read(name,poison=False):return m.host_head(np,case,h,name,poison).transpose(1,2,0,3).reshape(m.N,m.D)
                q,k,v=read('q'),read('k'),read('v');i=m.q65.ANCHORS[h][1]
                z=k[:m.L,0].astype(np.float64)*float(q[i,0]);p=np.exp(z-z.max());expected=(p[:,None]*v[:m.L].astype(np.float64)).sum(0)/p.sum()
                self.assertTrue(np.allclose(expected,f[h],rtol=1e-6,atol=1e-7));self.assertAlmostEqual(float(ls[h]),float(z.max()+np.log(p.sum())),places=5)
                self.assertTrue(np.all(read('k',True)[m.L:]==64));self.assertTrue(np.all(read('v',True)[m.L:]==127));self.assertTrue(np.array_equal(v[:m.L],read('v',True)[:m.L]))
        wrong=m.analytic_lse(np,'uniform')*0;self.assertGreater(m.compare_lse(np,wrong,m.analytic_lse(np,'uniform'))['violations'],0)

    def test_coverage_is_per_actual_Q_tile_not_sparse_assumption(self):
        import torch as t
        H,N,D,br=2,96,32,32;l=t.zeros((1,H,N));o=t.zeros((1,H,D//16,N//16,16,16)).half()
        o[0,1,:,2:4].fill_(m.OSENT);l[0,1,32:64].fill_(m.LSENT);o[0,0,0,0,0,0]=m.OSENT;l[0,0,1]=float('nan')
        with patch.multiple(m,H=H,N=N,D=D,BR=br):r=m.scan(t,np,{'o':o,'l':l})
        self.assertEqual(r['o']['fully_untouched_tiles'],1);self.assertEqual(r['o']['partially_sentinel_tiles'],1);self.assertEqual(r['o']['first_16_untouched_head_tile_indices'],[[1,1]]);self.assertEqual(r['l']['nonfinite_tiles'],1);self.assertEqual(r['l']['fully_untouched_tiles'],1)

    def test_pre_and_post_fence_order_matches_c64_raw(self):
        import ctypes
        log=[];stream=16;operand=(1,b'k',32,10,20,30,40,50)
        class Lib:
            def fa910a_sync(self,s):log.append(('acl',s.value));return 0
            def fa910a_launch(self,*a):log.append(('launch',a[-1].value));return 0
        trace={};w=m.f64.FenceBridge(Lib(),lambda:log.append('torch'),operand,stream,before=True,after=True,trace=trace);w.fa910a_launch(*operand,ctypes.c_void_p(stream));self.assertEqual(log,['torch',('acl',16),('launch',16),('acl',16)]);self.assertEqual(trace['pre_raw_stream_sync_rc'],trace['post_raw_stream_sync_rc'])

if __name__=='__main__':unittest.main()
