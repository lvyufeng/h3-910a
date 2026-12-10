"""C44 contract checks on the controller. Synthetic tiny matrices only, no model
weights, backend installation, device, model forward, or launches.
"""
from unittest import TestCase, mock
import unittest
import torch
from . import dit_io as d


class HeadContracts(TestCase):
    def test_payload_mixed_dtypes_and_halfword_expansion(self):
        self.assertEqual(len(d.PINS),12)
        self.assertEqual([k for k,v in d.PINS.items() if v[0]=='BF16'],['final_layer.norm.weight'])
        self.assertEqual({k for k,v in d.PINS.items() if v[0]=='F16'},{'final_layer.adaln_proj.linear.'+s for s in ('weight','bias')})
        self.assertTrue(all(len(v[2])==64 for v in d.PINS.values()))
        raw=torch.tensor([-32768,0,16256,-16512,0x3f81,0x0040],dtype=torch.int16)
        self.assertTrue(torch.equal(d._expand_words(torch,raw).view(torch.int32),(raw.to(torch.int32)<<16)))

    def test_tiled_fp32_linear_resists_half_precision_and_crosses_tile(self):
        # Second row differs below an FP16 (or TF32) ulp. 129 output channels
        # crosses the tiled write boundary. No CPU GEMM is used for this test.
        x=torch.tensor([[1.,-1.],[1.+2.**-16,-1.]],dtype=torch.float32)
        w=torch.full((129,2),65536.); b=torch.arange(129,dtype=torch.float32)
        self.assertTrue(torch.equal(d._linear(torch,x,w,b),torch.stack((b,b+1))))
        with self.assertRaises(ValueError): d._linear(torch,x.half(),w,b)
        # Compare the K8 direct path against a 1-sparse known exact dot product.
        w=torch.arange(48,dtype=torch.float32).reshape(6,8); b=torch.arange(6,dtype=torch.float32)
        x=torch.zeros((2,8)); x[0,2]=-.5; x[1,6]=4
        self.assertTrue(torch.equal(d._linear(torch,x,w,b),torch.stack((b-.5*w[:,2],b+4*w[:,6]))))

    def test_clock_lerp_and_row_map(self):
        t=torch.arange(1025,dtype=torch.float32)[:,None].repeat(1,8)
        self.assertTrue(torch.equal(d._curve(torch,t,(0.,.500244140625,1.))[:,0],torch.tensor([0.,512.25,1024.])))
        self.assertEqual(d.Layout(2,2,2,4,6).spans,((0,2,0),(2,4,2),(4,6,1),(6,10,0),(10,16,0)))
        for counts in [(0,2,2,4,0), (2,2,2,4,-3),(True,2,2,4,6)]:
            with self.assertRaises(ValueError): d.Layout(*counts)
        for times in [(0.,1.), (float('nan'),1.,0.),(1.,-1.,0.)]:
            with self.assertRaises(ValueError): d._curve(torch,t,times)

    def test_io_shapes_reference_and_target_row_selection(self):
        # CPU-only fixture explicitly overrides runtime guards. Real heads can
        # only be loaded through the live, authorized 910A path.
        layout=d.Layout(1,2,2,3,1); x=torch.arange(72,dtype=torch.float32).reshape(9,8)/16
        z=torch.zeros; H=8
        A={'adaln_t_table':z(1025,8),'final_layer.norm.weight':torch.ones(H),
           'final_layer.adaln_proj.linear.weight':z(16,8),'final_layer.adaln_proj.linear.bias':z(16)}
        # independent formula: t=1 shifts lanes by 2 while t=0 remains untouched.
        A['adaln_t_table'][:,0]=torch.arange(1025,dtype=torch.float32)/1024
        A['final_layer.adaln_proj.linear.weight'][:8,0]=2.
        for name,width in [('video_patch_proj',96),('audio_patch_proj',32)]:
            w=z(H,width); w[:,3]=torch.arange(H,dtype=torch.float32); A[name+'.weight']=w;A[name+'.bias']=torch.ones(H)
        for name,n in [('final_layer.audio_out',32),('final_layer.video_out',96)]:
            w=z(n,H);w[:,3]=torch.arange(n,dtype=torch.float32);A[name+'.weight']=w;A[name+'.bias']=z(n)
        with mock.patch.object(d,'H',H):
            s=object.__new__(d.DiTIO); s._t=torch; s._a=A; s.device=torch.device('cpu'); s._entry=lambda:None
            media=[torch.arange(n,dtype=torch.float32)[:,None].repeat(1,k)+i for i,(n,k) in enumerate([(2,96),(2,32),(3,96)],start=1)]
            emb=s.embed(layout,x[:1],*media);expect=[x[:1]]
            for inp in media:expect.append(inp[:,3:4]*torch.arange(H)[None,:]+1.)
            expect.append(z(1,H));self.assertTrue(torch.equal(emb,torch.cat(expect).bfloat16().float()))
            vid,aud=s.finish(layout,x,(0.,1.,.5));ref=(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)).bfloat16().float()
            self.assertTrue(torch.equal(vid,ref[5:8,3:4]*torch.arange(96)[None,:]))
            self.assertTrue(torch.equal(aud,(ref[3:5,3:4]+2.).bfloat16().float()*torch.arange(32)[None,:]))
            with self.assertRaisesRegex(ValueError,'expanded BF16'): s.finish(layout,(x+2**-18).contiguous(),(0.,1.,.5))

    def test_denied_gate_never_reads_or_stages(self):
        with mock.patch.object(d.bp,'_require_host') as probe:
            for bad in (None, lambda:False, lambda:1):
                with self.assertRaises(ValueError): d.load_heads(None,None,authorize=bad)
                probe.assert_not_called()

if __name__=='__main__':unittest.main()
