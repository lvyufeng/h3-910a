"""CPU fixtures only: independently validate oracle math and fail-closed scores."""
import hashlib,json,math,unittest
from pathlib import Path
from . import c73_refiner_oracle as c

class RefinerOracle(unittest.TestCase):
    def test_exact_prior_readback_and_config(self):
        d=Path(__file__).parent;raw67=(d/'ts58_c67_20261210.json').read_bytes();raw65=(d/'ts58_c65_20261210.json').read_bytes();env={'H3_C67_RECEIPT_SHA256':c.P67,'H3_C65_RECEIPT_SHA256':c.P65};r=c.admit(raw67,raw65,env);self.assertEqual(r['refiner']['input_rows_sha256'],c.HIDDEN)
        with self.assertRaises(ValueError):c.admit(raw67,raw65+b' ',env)
        self.assertEqual(len(set(c.ANCHORS)),13);self.assertTrue(all(0<=a<56 and 0<=b<734 for a,b in c.ANCHORS));self.assertEqual(c.STEM,'b1_h56_n736_d128_br32_bc32_c32_k734_v3')

    def test_independent_all_keys_last_key_not_dropped(self):
        import torch as t
        # Single populated feature; scalar reference uses Python math not GEMM.
        q=t.zeros((1,2,12,128),dtype=t.float16);k=t.zeros_like(q);v=t.zeros_like(q);q[:,:,:,0]=8;k[:,:,8,0]=2;v[:,:,8,:]=64;v[:,:,9:,:]=3000;k[:,:,9:,:]=10
        anchors=((0,0),(1,8));x=c.rows(t,q,k,v,anchors,9);raw=float(t.tensor(8*c.SCALE,dtype=t.float16));want=64*math.exp(2*raw)/(8+math.exp(2*raw));self.assertTrue(t.allclose(x,t.full_like(x,want),atol=2e-6,rtol=1e-6));self.assertTrue(t.equal(c.rows(t,q,k,v,anchors,9),x))
        v[:,:,9:,:]=-999;self.assertTrue(t.equal(c.rows(t,q,k,v,anchors,9),x));v[:,:,8,:]=0;self.assertTrue(t.all(c.rows(t,q,k,v,anchors,9)==0))

    def test_constant_population_and_echo_not_accuracy(self):
        import torch as t
        import numpy as np
        q=t.zeros((1,1,8,128),dtype=t.float16);k=t.ones_like(q);v=t.zeros_like(q);v[:,:,:3]=-1;v[:,:,3:6]=3;v[:,:,6:]=-65504
        x=c.rows(t,q,k,v,((0,0),(0,5)),6).numpy();self.assertTrue(c.stats(np,x,np.ones_like(x))['passed']);bad=x*0;self.assertTrue(np.array_equal(bad,bad.copy()));self.assertFalse(c.stats(np,bad,x)['passed']);self.assertFalse(c.stats(np,x,x+np.nan)['passed'])

    def test_absolute_component_and_relative_row_gates(self):
        import numpy as np
        ref=np.full((13,128),.011);p=c.stats(np,ref+.0019,ref);self.assertFalse(p['passed']);self.assertEqual(p['violations'],0);self.assertEqual(p['bad_row_rrmse'],13)
        a=ref.copy();a[2,127]=17;v=c.stats(np,a,ref);self.assertEqual((v['worst_anchor_index'],v['worst_channel'],v['violations']),(2,127,1));self.assertFalse(v['passed'])

if __name__=='__main__': unittest.main()
