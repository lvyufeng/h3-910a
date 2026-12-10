"""Offline attention contract tests. CPU score MM is an injected test double, not a runtime fallback."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from . import encoder_wide_attention as w


def cpu_wide(t,q,kt):return t.mm(q.float(),kt.float())


class AttentionTests(unittest.TestCase):
    def test_cpu_precision_witnesses(self):
        import torch as t
        r=w._witnesses(t,t.device('cpu'),cpu_wide);self.assertTrue(r['full_and_causal_gqa_exact']);self.assertEqual(r['pv_cancellation'],1.);self.assertEqual(r['qk_width_72'],65536.25)
        with self.assertRaisesRegex(ValueError,'wide QK exactness'):w._witnesses(t,t.device('cpu'),lambda t,q,k:cpu_wide(t,q,k).half().float())
        with self.assertRaisesRegex(ValueError,'backend did not return wide'):w._witnesses(t,t.device('cpu'),lambda t,q,k:cpu_wide(t,q,k).half())

    def test_native_mm_binding_no_implicit_dtype_or_fallback(self):
        api=Mock();a,b=object(),object();w._cube(api,a,b);api.mm.assert_called_once_with(a,b,out_dtype=api.float32)
        api.mm.side_effect=NotImplementedError('unsupported wide cube')
        with self.assertRaises(NotImplementedError):w._cube(api,a,b)

    def test_pv_rejects_lowered_probabilities_and_exposes_loss(self):
        import torch as t
        p=t.tensor([[.5+2**-13,.5-2**-13]],dtype=t.float32);v=t.tensor([[4096.],[-4096.]],dtype=t.float16)
        self.assertEqual(w._pv(t,p,v).item(),1);self.assertEqual(w._pv(t,p.half().float(),v).item(),0)
        with self.assertRaisesRegex(ValueError,'FP32 PV'):w._pv(t,p.half(),v)
        with self.assertRaisesRegex(ValueError,'FP32 PV'):w._pv(t,p,v.float())

    def test_independent_full_and_gqa_double_oracle_and_ceil_tile(self):
        import torch as t
        gen=t.Generator().manual_seed(320116);q=t.randn((1,4,45,12),generator=gen).half();k=t.randn((1,2,45,12),generator=gen).half();v=t.randn((1,2,45,12),generator=gen).half()
        for causal in (False,True):
            x=w._attention(t,q,k,v,causal=causal,mm=cpu_wide);ref=[]
            # Independent row/head double reference, uses sliced prefix rather than a mask.
            for h in range(4):
                ys=[]
                for i in range(45):
                    k1=k[0,h//2,:(i+1 if causal else 45)].double();v1=v[0,h//2,:k1.shape[0]].double();sc=(k1*q[0,h,i].double()).sum(dim=-1)/12**.5;weights=(sc-sc.max()).exp();ys.append((weights[:,None]*v1).sum(dim=0)/weights.sum())
                ref.append(t.stack(ys))
            self.assertEqual(x.dtype,t.float16);self.assertEqual(x.shape,q.shape);t.testing.assert_close(x.double(),t.stack(ref)[None],rtol=6e-4,atol=3e-5)
        vv=v.clone();vv[:,:,35:]+=500;y=w._attention(t,q,k,v,causal=True,mm=cpu_wide);changed=w._attention(t,q,k,vv,causal=True,mm=cpu_wide);self.assertTrue(t.equal(y[:,:,:35],changed[:,:,:35]));self.assertFalse(t.equal(y[:,:,35:],changed[:,:,35:]))

    def test_whole_image_and_causal_call_boundaries(self):
        t=SimpleNamespace(float16='half');dev='card0';x=lambda shape:SimpleNamespace(device=dev,dtype='half',shape=shape);v=x((1,16,1400,72));too_big=x((1,16,2800,72));q=x((1,64,734,128));k=x((1,8,734,128));s=dict(vision_done=0,text_done=0)
        w._call_contract('vision',v,v,v,t,dev,s)
        with self.assertRaises(ValueError):w._call_contract('vision',too_big,too_big,too_big,t,dev,s)
        with self.assertRaises(ValueError):w._call_contract('text',q,k,k,t,dev,s)
        s['vision_done']=54;w._call_contract('text',q,k,k,t,dev,s)
        with self.assertRaises(ValueError):w._call_contract('vision',v,v,v,t,dev,s)
        with self.assertRaises(ValueError):w._call_contract('text',q,q,q,t,dev,s)
        s['text_done']=50
        with self.assertRaises(ValueError):w._call_contract('text',q,k,k,t,dev,s)

    def test_no_unauthorized_attachment_or_device_work(self):
        probe=Mock(side_effect=AssertionError('must not run'))
        with patch.object(w,'_witnesses',probe),self.assertRaisesRegex(ValueError,'authorization'):
            with w.attach(None,None,authorize=lambda:False,report={}):pass
        probe.assert_not_called()

if __name__=='__main__':unittest.main()
