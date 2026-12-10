"""Text-refiner diagnostics: local metadata and tiny algebra fixtures only."""
from unittest import TestCase, mock
import math
import unittest
import torch
from . import text_refiner as r


class Refiner(TestCase):
    def test_not_int8_dit_or_native_fp16_schema(self):
        start=r.bp.pins.HEADER_SIZE+8; table={}
        for n,shape in r.schema().items():
            end=start+2*math.prod(shape);table[n]=dict(dtype='BF16',shape=list(shape),begin=start,end=end);start=end
        self.assertEqual(len(r.check_schema(table)),19);self.assertEqual(sum(len(v)==2 for v in r.schema().values()),9)
        for bad in ('token_refiner.blocks.2.norm1.weight','condition_proj.comfy_quant'):
            with self.assertRaises(ValueError): r.check_schema({**table,bad:table['condition_proj.bias']})
        for dt in ('F16','I8','F32'):
            key='token_refiner.blocks.0.attn.qkv_proj.weight'
            with self.assertRaises(ValueError):r.check_schema({**table,key:{**table[key],'dtype':dt}})

    def test_exponent_band_roundtrip_and_scalar_dot(self):
        # One unscaled half conversion would erase 2**-43 and overflow 2**22.
        a=torch.tensor([[2.**22,2.**-43,0.],[-2.**22,2.**-43,0.],[0.,0.,0.]])
        b=torch.tensor([[2.**-20,2.**45,0.],[2.**-22,-2.**43,0.]])
        xp=r._bands(torch,a);wp=r._bands(torch,b);self.assertEqual((len(xp),len(wp)),(2,2))
        for original,parts in ((a,xp),(b,wp)):
            self.assertTrue(torch.equal(sum(p.float()*2.**e for p,e in parts),original))
            for p,e in parts:self.assertTrue(bool(((p==0)|(p.abs()>=2**-14)).all()))
        # Offline tiny fixture uses vector products rather than GEMM. The target
        # implementation must pass both hardware-wide witnesses separately.
        def oracle(x,wt): return (x.float()[:,None,:]*wt.t().float()[None,:,:]).sum(-1)
        y=r._part_product(torch,xp,wp,3,2,a,oracle);self.assertTrue(torch.equal(y,torch.tensor([[8.,0.],[0.,-2.],[0.,0.]])))
        self.assertTrue(torch.equal(r._part_product(torch,[],wp,3,2,a,oracle),torch.zeros((3,2))))
        with self.assertRaisesRegex(ValueError,'wide cube'):r._part_product(torch,xp,wp,3,2,a,lambda x,w:oracle(x,w).half())

    def test_bad_floats_fail_closed_not_silently_truncated(self):
        for x in ([float('nan')],[float('inf')],[1.+2**-18],[2.**-125],[2.**126]):
            with self.subTest(x=x),self.assertRaises(ValueError):r._bands(torch,torch.tensor([x]))

    def test_swiglu_two_roundings_and_norm(self):
        fc=torch.tensor([[.75,1.5]]);self.assertEqual(r._swiglu(torch,fc).view(torch.int32).item()>>16,0x3f43)
        # Stable on CPU; large values would overflow the squared half-input path.
        x=torch.tensor([[256.,0.],[0.,-256.]]);w=torch.tensor([.5,-2.]);independent=torch.tensor([[math.sqrt(2)*.5,0.],[0.,2*math.sqrt(2)]]).bfloat16().float()
        self.assertTrue(torch.equal(r._rms(torch,x,w),independent))

    def test_refiner_attends_live_prefix_and_checks_tail(self):
        # Mask/packing fixture only; no claim for the target FA kernel.
        q=torch.zeros((3,2,4));v=torch.arange(24,dtype=torch.float32).reshape(3,2,4);seen=[]
        def uniform(q,k,v,n_pad):
            seen.append(n_pad);n=q.shape[2]-n_pad;return v[:,:,:n,:].float().mean(dim=2,keepdim=True).half().expand_as(q).clone()
        g={};y=r._attention(torch,q,q,v,uniform,g);self.assertEqual(seen,[13,13]);self.assertTrue(g['poisoned_tail_exact']);self.assertTrue(torch.equal(y,v.mean(0).reshape(1,-1).expand(3,-1)))
        def bad(q,k,v,n_pad):return v.float().mean(dim=2,keepdim=True).half().expand_as(q).clone()
        with self.assertRaisesRegex(ValueError,'mask-tail'):r._attention(torch,q,q,v,bad,{})
        with self.assertRaisesRegex(ValueError,'overflow|range'):r._attention(torch,q,q,v*2**18,uniform,{})

    def test_lease_required_before_any_device_or_tensor_read(self):
        with mock.patch.object(r.bp,'_runtime_guard') as rt:
            for auth in (None, lambda:1, lambda:False):
                with self.assertRaises(ValueError):r.refine(None,None,None,authorize=auth,attention=None,report={})
            rt.assert_not_called()

if __name__=='__main__':unittest.main()
