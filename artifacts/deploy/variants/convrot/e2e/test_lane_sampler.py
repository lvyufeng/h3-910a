"""Offline CPU orchestration/RNG tests only. No hardware, weight or model call."""
import copy
import math
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
try:
    import torch as t
except ImportError:
    t=None
from . import lane_sampler as l

REQ='b'*64

@unittest.skipIf(t is None,'local CPU torch required; no install')
class Sampler(unittest.TestCase):
    def test_release_cpu_draw_shapes_layout_and_anchor_reseed(self):
        # Distinct clean rows reveal a swapped first/last pair. Verify using a
        # different packing expression from the module's permute/reshape.
        clean=t.cat((t.zeros(350,96),t.full((350,96),.125))); saved=clean.clone()
        def draw(sh):return t.randn(sh,generator=t.Generator().manual_seed(42))
        def pack(x):
            b,c,p,h,w=x.shape
            return t.einsum('nctrhpwq->nthwcrpq',x.reshape(b,c,p,1,h//2,2,w//2,2)).reshape(-1,96).contiguous()
        v,a,h,p=l.native_noise(t,clean,seed=None,imgvid_cond_noise_aug=.999,device='cpu')
        self.assertTrue(t.equal(v,pack(draw((1,24,32,28,50)))))
        self.assertTrue(t.equal(a,draw((356,32))))
        aug=t.tensor(.999); expected=pack(draw((1,24,34,28,50))[:,:,:1]); self.assertTrue(t.equal(h,t.cat([aug*rows+(1.-aug)*expected for rows in clean.chunk(2)])))
        self.assertFalse(t.equal(expected,v[:350]));self.assertTrue(t.equal(clean,saved)); self.assertEqual(p['independent_generators'],4)
        # Each supported Torch release may differ; compare to its own generator,
        # not a static platform fingerprint as a substitute for comparison.
        v2,a2,h2,p2=l.native_noise(t,clean,seed=42,imgvid_cond_noise_aug=1.,device='cpu')
        self.assertEqual(p2['independent_generators'],2); self.assertTrue(t.equal(v2,v) and t.equal(a2,a) and t.equal(h2,clean))
        with self.assertRaises(ValueError):l.native_noise(t,clean[:350],seed=42,imgvid_cond_noise_aug=1.,device='cpu')

    def test_plan_and_admission_do_not_turn_prediction_into_capture(self):
        r=l.schedule_lib.source_plan(t,request_sha256=REQ)
        self.assertEqual(len(l._plan(r,REQ,'diagnostic_first_two_intervals',.999)['video']),51)
        for mode in ['matched_full','full','prefix']:
            with self.assertRaises(ValueError):l._plan(r,REQ,mode,.999)
        with self.assertRaises(ValueError):l._plan(l.schedule_lib.source_plan(t,requested_steps=2,request_sha256=REQ),REQ,'diagnostic_first_two_intervals',.999)
        with self.assertRaisesRegex(ValueError,'time budget'):l.Budget(time.monotonic()+2000,150.,10.).check(50,lambda:True)
        with self.assertRaisesRegex(ValueError,'authorization'):l.Budget(time.monotonic()+500,150.).check(2,lambda:False)

    def _tiny(self,mode='diagnostic_first_two_intervals',badstep=None):
        # Replace the device facade and individual real-kernel entry ONLY in
        # tests. The exported sampler has no injectable model/CPU use path.
        from . import c51_long as c
        class TorchCPUFixture:
            npu=NS(device_count=lambda:1,current_device=lambda:0,get_device_name=lambda i:'Ascend910A',synchronize=lambda:None)
            def __getattr__(self,name):return getattr(t,name)
            def device(self,unused):return t.device('cpu')
        class Engine:stack_ok=True;closed=False;failed=False
        class IO:pass
        tp=TorchCPUFixture();p=NS(layout=NS(n=1024,pad=10,audio=1,video=2,text=1)); pos=t.randn((1024,3));p.receipt=lambda:{'fp32_position_sha256':l._sha(pos)}; ref=t.ones(1,5376);v=t.zeros(2,96);a=t.zeros(1,32);anc=t.ones(1,96)
        r=l.schedule_lib.source_plan(t,request_sha256=REQ); self.last_report={}; count=0
        noise={'video_sha256':l._sha(v),'audio_sha256':l._sha(a),'anchor_sha256':l._sha(anc),'clean_cond_sha256':l._sha(anc)}
        seen=[]
        def step(torch,eng,io,p,position,refined,anchor,audio,video,tv,ta,aug,step_r,*,verify):
            nonlocal count
            # Show that state evolves, anchor stays pinned, exact dual model
            # clocks used and ranges do not truncate/replan a 2-boundary run.
            seen.append((tv,ta,aug,video.clone()));self.assertTrue(verify and t.equal(anchor,t.ones_like(anc)))
            vv=t.full_like(video,1.);aa=t.full_like(audio,-1.);clocks=tuple(map(l.schedule_lib._f32,(tv,ta,max(tv,aug))))
            h=lambda j:f'{(count+1)*1000+j:064x}'
            layers=[dict(index=j,audited=True,previous_live_sha256=h(j),live_output_sha256=h(j+1)) for j in range(50)]
            step_r.update(phase='returned_raw_positive_logits',final_live_words_sha256=h(50),head_role_times=clocks,model_clock_rows=tuple(sorted(set(clocks))),
                          backbone=dict(layers=layers,depth=50,global_attention_calls=50,m=1024,ntiles=1,valid_keys=1014,projection_tile_calls=dict.fromkeys(c.lb.OPS,50)))
            for k,x in [('video',vv),('audio',aa)]:step_r[k+'_logits']=dict(finite=True,dtype='FP32',shape=list(x.shape),sha256=l._sha(x))
            if count==1 and badstep is not None:
                if badstep=='repeat':layers[0]['previous_live_sha256']=f'{1000:064x}'
                if badstep=='skip':layers.pop(9)
                if badstep=='tamper':step_r['audio_logits']['sha256']='0'*64
                if badstep=='clock':step_r['head_role_times']=tuple(reversed(clocks))
                if badstep=='anchor':anchor.add_(1)
            count+=1;return vv,aa
        budgets=l.Budget(time.monotonic()+20000,150.)
        with patch.object(c.lb,'_Engine',Engine),patch.object(c.dit,'DiTIO',IO),patch.object(c,'check_plan'),patch.object(c,'full_step',side_effect=step),patch.object(l,'native_noise',return_value=(v,a,anc,noise)),t.inference_mode():
            vr,ar=l.run_sampler(tp,Engine(),IO(),p,pos,ref,anc,schedule=r,request_sha256=REQ,seed=42,imgvid_cond_noise_aug=.999,mode=mode,budget=budgets,authorize=lambda:True,report=self.last_report)
        self.assertEqual(len(seen),count);self.assertEqual(seen[0][:2],(0.,0.));self.assertNotEqual(seen[1][0],seen[1][1]);self.assertFalse(t.equal(seen[0][3],seen[1][3])); return vr,ar

    def test_prefix_is_not_terminal_and_full_requires_all_returns(self):
        self._tiny();r=self.last_report;self.assertEqual((r['nfe'],r['updates']),(2,2));self.assertFalse(r['terminal_denoise'] or r['full_clip'] or r['parity_4090']);self.assertGreater(r['next_sigma_video'],0.)
        v,a=self._tiny(mode='diagnostic_full');r=self.last_report;self.assertEqual(r['nfe'],50);self.assertTrue(r['terminal_denoise']);self.assertFalse(r['full_clip']);self.assertEqual(r['next_sigma_video'],0.);self.assertEqual(l._sha(v),r['final_video_rows_sha256']);self.assertEqual(l._sha(a),r['final_audio_rows_sha256'])

    def test_fail_closed_no_partial_success(self):
        for bad in ['repeat','skip','tamper','clock','anchor']:
            with self.subTest(bad=bad),self.assertRaises(ValueError):self._tiny(badstep=bad)
            r=self.last_report;self.assertEqual(r['attempted_steps'],2);self.assertEqual(r['updates'],1);self.assertFalse(r['completed'] or r['terminal_denoise'])
