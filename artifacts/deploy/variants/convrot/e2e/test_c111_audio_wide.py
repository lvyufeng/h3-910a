"""Offline arithmetic/route contracts only; never load checkpoint or use CANN."""
import json,hashlib,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch as t
from . import c111_audio_wide as m

DEV=t.device('cpu')
def cube(t,a,w):
    assert a.dtype==w.dtype==t.float16 and a.shape[1]<=256 and a.shape[1]%16==a.shape[0]%16==w.shape[1]%16==0
    return a.float()@w.float()

class CorrectedAudio(unittest.TestCase):
    def test_prior_no_native_call_and_all_controls(self):
        b=(Path(__file__).parent/'ts58_c106_20261210.json').read_bytes();self.assertEqual(m.prior(b),dict(receipt=m.P106,errors=1,returned_wrong=15));self.assertRaises(ValueError,m.prior,b+b' ');r={}
        with patch.object(t.nn.functional,'conv1d',side_effect=AssertionError('native forbidden')),patch.object(t.nn.functional,'conv_transpose1d',side_effect=AssertionError('native forbidden')):
            m.check_controls(t,DEV,cube,lambda:True,r)
        rows=[z for w in r['candidate_controls'].values() for z in w.values()];self.assertEqual(len(rows),16);self.assertTrue(all(v['passed'] and v['wrong_values']==0 and v['checked_values']==1088 for v in rows))

    def test_wide_dilated_strided_grouped_edge_and_output_padding(self):
        for tr,s,g,p,d,op,ci,co,kw,n in [(False,2,2,3,3,0,10,14,5,23),(True,3,2,6,2,1,6,10,5,18),(True,3,2,8,1,2,6,10,5,18),(True,1,1,2,2,0,5,9,3,8),(False,1,1,3,1,0,65,7,7,15)]:
            with self.subTest(tr=tr,s=s,g=g):
                x=((t.arange(2*ci*n).reshape(2,ci,n)%31)-15).float()/16;wshape=(ci,co//g,kw) if tr else (co,ci//g,kw);w=((t.arange(t.Size(wshape).numel()).reshape(wshape)%13)-6).float()/32;b=t.arange(co).float()/64
                z={};y=m.projection(t,x,w,b,s,p,d,tr,op,g,dev=DEV,cube=cube,auth=lambda:True,stats=z);fn=t.nn.functional.conv_transpose1d if tr else t.nn.functional.conv1d;gold=fn(x,w,b,stride=s,padding=p,dilation=d,groups=g,**({'output_padding':op} if tr else {}));self.assertTrue(t.equal(y,gold));self.assertEqual(z['kind'],'signed_limb_wide_cube');self.assertGreater(z['contractions'],0);self.assertLessEqual(z['max_actual_k'],256)
                layer=NS(weight=w,bias=b,groups=g,stride=(s,),padding=(p,),dilation=(d,),padding_mode='zeros');self.assertEqual(m.base.sample_layer(t,layer,x,y,tr)['violations'],0)
                if ci*kw//g>256:self.assertEqual(z['max_actual_k'],256)

    def test_functional_depthwise_filters_no_cube_and_no_atomic_scatter(self):
        x=t.linspace(-1.,1.,42).reshape(2,3,7);w=t.arange(12).float().reshape(3,1,4)/32
        for tr in (False,True):
            stats={};y=m.projection(t,x,w,None,2,1,2,tr,0,3,dev=DEV,cube=None,auth=lambda:True,stats=stats);fn=t.nn.functional.conv_transpose1d if tr else t.nn.functional.conv1d;gold=fn(x,w,stride=2,padding=1,dilation=2,groups=3);t.testing.assert_close(y,gold,rtol=1e-6,atol=1e-7);self.assertEqual((stats['kind'],stats['contractions']),('fir_fp32_tree',0))
        self.assertRaises(ValueError,m.projection,t,x,w,None,2,1,2,tr,0,3,dev=DEV,cube=None,auth=lambda:False,stats={})

    def test_decode_route_reaches_corrected_dispatch_and_records_failure_boundary(self):
        # No pretrained model, only tiny synthetic layers arranged under a
        # release-sized inventory. Stop in the first real convolution route to
        # demonstrate no underlying native op and retain its geometry.
        class Small(t.nn.Module):
            def __init__(self):
                super().__init__();self.dec_in_proj=t.nn.Conv1d(2,2,1);self.decoder=t.nn.ModuleList(t.nn.Conv1d(2,2,1) for _ in range(135))
            def forward(self,x):return self.dec_in_proj(x)
        model=NS(model=Small());r={};events={};x=t.full((2,2,5),1.)
        with self.assertRaisesRegex(RuntimeError,'cut at simulated cube boundary'):
            def cut(*args):raise RuntimeError('cut at simulated cube boundary')
            with m.routing(t,model,DEV,cut,lambda:True,r,'cold_audited',lambda name,v:events.update({name:v}),True):model.model(x)
        self.assertEqual(r['ledger']['conv'],0);self.assertEqual(r['active']['module'],'dec_in_proj');self.assertEqual(r['active']['x'],[2,2,5]);self.assertIn('site-000-start',events)

    def test_no_unsafe_whole_K_and_no_nonfinite_or_expired_fallback(self):
        x=t.ones((2,10,8));w=t.ones((4,10,1));b=t.zeros(4);x[0,0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'nonfinite'):m.projection(t,x,w,b,1,0,1,False,0,1,dev=DEV,cube=cube,auth=lambda:True,stats={})
        x.fill_(1.)
        with self.assertRaisesRegex(ValueError,'deadline'):m.projection(t,x,w,b,1,0,1,False,0,1,dev=DEV,cube=cube,auth=lambda:False,stats={})
        for n,h in m.SRC.items():
            if n in ('component-identities-323.json','vae_decode_r124.py'):continue
            self.assertEqual(hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest(),h)

if __name__=='__main__':unittest.main()
