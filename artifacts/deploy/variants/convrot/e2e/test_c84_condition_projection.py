"""CPU-only projection fixtures; no weights, accelerator, framework changes or installs."""
import hashlib,math,struct,unittest
from pathlib import Path
from . import c84_condition_projection as c

class ProjectionTests(unittest.TestCase):
    def test_actual_conditional_receipt_gate(self):
        d=Path(__file__).parent;r=(d/'ts58_c78_20261210.json').read_bytes();x=c.prior(r,{'H3_C78_RECEIPT_SHA256':c.P78});self.assertFalse(x['completed']);self.assertEqual(x['passes']['first']['refiner']['stations']['condition_projection']['bf16_words_sha256'],'98a337b3679e044744fe6fff8ffd913b1475566167f6dd42bba8cf63be820309')
        with self.assertRaises(ValueError):c.prior(r+b' ',{'H3_C78_RECEIPT_SHA256':c.P78})
        self.assertEqual(len(c.A),37);self.assertEqual(len(set(c.A)),37);self.assertTrue(all(0<=r<c.M and 0<=col<c.N for r,col in c.A)); self.assertEqual({col//c.NT for _,col in c.A},set(range(c.N//c.NT)))
    def test_rne_midpoints_and_signs(self):
        self.assertEqual(c._scalar_bf16(0.),0);self.assertEqual(c._scalar_bf16(-0.),0x8000);up=1+2**-8;self.assertEqual(c._scalar_bf16(up),0x3f80);self.assertEqual(c._scalar_bf16(math.nextafter(up,math.inf)),0x3f81);self.assertEqual(c._scalar_bf16(-up),0xbf80);self.assertEqual(c._scalar_bf16(1+3.*2**-8),0x3f82)
        self.assertEqual(c._scalar_bf16(2.**-126),0x80);self.assertEqual(c._scalar_bf16(2.**-133),1)
    def test_errorfree_full_k_not_rounded_f32_sum(self):
        import torch as t
        x=t.ones(5120,dtype=t.float32);w=t.zeros_like(x);w[:5]=t.tensor([2.**25,1.,-2.**25,.125,2.**-7]);bias=t.tensor(-.5);expected=math.fsum(w.tolist()+[bias.item()]);r=c.independent(t,x,w,bias);self.assertLessEqual(abs(r['center']-expected),r['radius']);self.assertTrue(r['unambiguous']);self.assertEqual(r['nearest_word'],c._scalar_bf16(expected));self.assertTrue(c.judge(r,expected,r['nearest_word'])['passed']);self.assertFalse(c.judge(r,expected,r['nearest_word']+1)['passed'])
    def test_sliced_k_bounds_exact_transport_and_streaming_tree(self):
        import torch as t
        g=t.Generator().manual_seed(8312);x=t.randint(-4,5,(7,529),generator=g).half();w=t.randint(-4,5,(9,529),generator=g).half();calls=[]
        def cube(t,x,y):calls.append(x.shape[1]);return t.mm(x.float(),y.float())
        a,count=c.sliced(t,[(x,-1)],[(w,2)],7,9,529,cube,x.float());self.assertTrue(t.equal(a,2*(x.float()@w.float().T)));self.assertEqual((calls,count),([256,256,17],3));self.assertTrue(t.equal(c.sliced(t,[(x,-1)],[],7,9,529,cube,x.float())[0],t.zeros_like(a)))
        z=[]
        for u in [1.,2.,3.,4.,5.]:c.push(z,u)
        self.assertEqual(c.finish(z),15.)
    def test_unambiguous_word_and_wide_bounds_both_required(self):
        ref=dict(center=8.,radius=0.,absolute_product_sum=10.,coarse_f32=8.,nearest_word=0x4100,unambiguous=True);self.assertTrue(c.judge(ref,8.,0x4100)['passed']);self.assertFalse(c.judge(ref,8.25,0x4100)['passed']);self.assertFalse(c.judge(dict(ref,unambiguous=False),8.,0x4100)['passed'])

if __name__=='__main__':unittest.main()
