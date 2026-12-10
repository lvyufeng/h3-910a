"""Host-only tests. No GPU, model weights, SGLang install, HTTP, or compilation."""
import hashlib
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch
try:
    import torch
except ImportError:
    torch=None
from . import sgl_schedule as s

REQ='a'*64

@unittest.skipIf(torch is None,'requires an existing CPU PyTorch, no install attempted')
class Schedule(unittest.TestCase):
    def test_regular_stock_plan(self):
        r=s.source_plan(torch,request_sha256=REQ)
        self.assertEqual((r['requested_steps'],r['nominal_intervals'],r['effective_nfe']), (50,50,None))
        with self.assertRaises(ValueError): s.parse_receipt(r,expected_request_sha256=REQ)
        tables=s.parse_receipt(r,expected_request_sha256=REQ,require_dense=False,allow_prediction=True)
        self.assertEqual((len(tables['video']),len(tables['audio'])),(51,51)); self.assertNotEqual(tables['video'][1],tables['audio'][1])
        for k,d in [('video','9f5aed90908ca1571d5d00365722d83dbf5b37c02c7e9782ec6bfb9c32361f53'),('audio','acef7cee872f06e6f2a8f88c092e9d5b827ea91f33ed2f9c37636b61aa5b5643')]:
            self.assertEqual(hashlib.sha256(bytes.fromhex(r[k+'_f32le'])).hexdigest(),d)
        self.assertEqual(r['tables_sha256'],'b2ff4856f76579c84e18d5a6b322d2e2735ac2801e79da35331669537d577545')
        for dirty in [dict(r,video_f32le=r['audio_f32le']),dict(r,requested_steps=0),dict(r,dit_sha256='f'*64),dict(r,request_sha256='f'*64),dict(r,nominal_intervals=49)]:
            with self.subTest(dirty=dirty['tables_sha256']),self.assertRaises(ValueError): s.parse_receipt(dirty,expected_request_sha256=REQ,require_dense=False,allow_prediction=True)

    def test_euler_raw_velocity_sign_and_anchors(self):
        seq=[1.,.75,.25,0.]; t=s.make_step_table(torch,seq,device='cpu')
        a=torch.tensor([99.,2.,-3.]); v=torch.tensor([4.,1.]); prev=a.clone()
        for i in range(3):
            # Independent expression retaining the provider's separate FP32 stations.
            x=prev[1:].clone(); den=x+(1-(torch.tensor(1-seq[i],dtype=torch.float32)))*v
            ratio=torch.tensor(seq[i+1],dtype=torch.float32)/seq[i]
            prev[1:]=x*ratio+(1.-ratio)*den
            s.update_target_(torch,a[1:],v,t,i);self.assertTrue(torch.equal(a.view(torch.int32),prev.view(torch.int32)))
        self.assertEqual(a[0].item(),99.);self.assertEqual(a[1].item(),6.);self.assertTrue(torch.equal(v,torch.tensor([4.,1.])))
        tiny=2.**-26;t=s.make_step_table(torch,[1.,tiny,0.],device='cpu');self.assertEqual(t.sigma_t[1].item(),0.)
        with self.assertRaises(ValueError):s.make_step_table(torch,[1.,0.,0.],device='cpu')

    def capture_fixture(self,mode='ok',audit=True,attest=True):
        class Model(torch.nn.Module):
            def __init__(self):super().__init__();self.blocks=torch.nn.ModuleList(torch.nn.Identity() for _ in range(50));self.final_layer=SimpleNamespace(_pdd_heads=None)
            def forward(self,x):
                for i,b in enumerate(self.blocks):
                    if mode=='skip' and i==0:continue
                    x=b(x)
                return x,x
        m=Model(); batch=dict(sigmas_video=[1.,.75,0.],sigmas_audio=[1.,.5,0.], model=m,positive=SimpleNamespace(video_target_start=1,audio_target_start=0),keyframe_cond_rows=torch.ones(1),rollout_ctx=None,imgvid_cond_noise_aug_for_inference=.999,audio_cond_noise_aug_for_inference=1.,model_forward=lambda m,k,i: m(**k))
        def loop(**kwargs):
            for i in range(2):
                if mode=='boom':raise RuntimeError('simulate failed request')
                a,b=kwargs['model_forward'](m,{'x':torch.ones(1)},i)
                kwargs['on_step'](i,a,b)
            return a,b
        try:
            with patch.object(s,'_validate_sources'):
                return s.capture_native_loop(loop,batch,request_sha256=REQ,requested_steps=2,asset_sha256=s.DIT,audit_dense=audit,dense_eager_verified=attest)[1]
        finally:
            self.assertTrue(all(not b._forward_hooks for b in m.blocks))

    def test_actual_count_not_progress_count(self):
        good=self.capture_fixture();self.assertEqual(good['effective_nfe'],2)
        self.assertEqual(s.parse_receipt(good,expected_request_sha256=REQ),{'video':[1.,.75,0.],'audio':[1.,.5,0.]})
        for options in [dict(mode='skip'),dict(audit=False),dict(attest=False)]:
            r=self.capture_fixture(**options); self.assertEqual(r['completed_steps'],2); self.assertIsNone(r['effective_nfe'])
            with self.assertRaises(ValueError):s.parse_receipt(r,expected_request_sha256=REQ)
        with self.assertRaises(RuntimeError):self.capture_fixture(mode='boom')

    def test_refuse_malformed_sigma_words(self):
        for v in [[1.,float('nan'),0.],[1.,-.5,0.],[1.,1.,0.],[1.,.1234567890123456,0.],[.75,0.],[1.],[1.,.5]]:
            with self.assertRaises(ValueError):s.make_step_table(torch,v,device='cpu')
        r=s.source_plan(torch,request_sha256=REQ)
        for bad in ['',r['video_f32le'].upper(), '00fe']:
            with self.assertRaises(ValueError):s.parse_receipt(dict(r,video_f32le=bad),expected_request_sha256=REQ,require_dense=False,allow_prediction=True)
