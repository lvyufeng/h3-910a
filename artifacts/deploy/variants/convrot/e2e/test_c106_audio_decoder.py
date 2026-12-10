"""CPU-only synthetic algebra and receipt tests, no model load, no device claim."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch
import torch as t
from . import c106_audio_decoder as a

class AudioComponent(unittest.TestCase):
    def test_component_manifest_and_local_wrapper(self):
        p=Path(__file__).resolve();roles=p.parents[2]/'fastvideo/release_metadata/component-identities-323.json';ids=a.av._role_objects(roles);audio={k:r for k,r in ids.items() if k.startswith('audio_vae/')};self.assertEqual(len(audio),13);self.assertEqual(audio['audio_vae/model.safetensors'],{'algorithm':'sha256','digest':a.WEIGHT,'bytes':605429308});wrapper=p.parents[4]/'diagnostics/round124/NPU_vae_before124.py';self.assertEqual(hashlib.sha256(wrapper.read_bytes()).hexdigest(),a.av.WRAPPER_SHA);self.assertEqual(hashlib.sha256(Path(a.av.__file__).read_bytes()).hexdigest(),a.DEC_SRC)
        source=N(CASES={'c106':('c106_audio_decoder',300,420)},parent=lambda k:a.PARENT,files=lambda k:tuple(a.MANIFEST));a.registration(source);source.files=lambda k:tuple(a.MANIFEST-{'vae_decode_r124.py'});self.assertRaises(ValueError,a.registration,source)

    def test_witness_each_family_sensitive_to_narrow_inputs(self):
        dev=t.device('cpu');f=t.nn.functional
        for tr in (False,True):
            name='conv_transpose1d' if tr else 'conv1d';orig=getattr(f,name)
            def narrow(x,w,*xs,**kw):return orig(x.half().float(),w.half().float(),*xs,**kw)
            for g in (1,2):
                for role in ('activation','weight','range','tiny'):
                    with self.subTest(tr=tr,g=g,role=role):
                        row=a.witness(t,dev,tr,role,g);self.assertTrue(row['passed']);self.assertEqual(row['checked_values'],1088)
                        with patch.object(f,name,side_effect=narrow):self.assertFalse(a.witness(t,dev,tr,role,g)['passed'])

    def test_complete_conv_and_transpose_reference_no_model(self):
        x=((t.arange(2*6*14,dtype=t.float32).reshape(2,6,14)%23)-11)/8
        for tr,g,s,p,d in ((False,2,2,7,3),(True,3,5,2,2),(True,1,2,4,1)):
            with self.subTest(tr=tr,g=g):
                cls=t.nn.ConvTranspose1d if tr else t.nn.Conv1d;layer=cls(6,6,5,stride=s,padding=p,dilation=d,groups=g)
                with t.no_grad():
                    layer.weight.copy_(((t.arange(layer.weight.numel()).reshape_as(layer.weight)%15)-7)/16);layer.bias.copy_(t.arange(6)/32);y=layer(x);self.assertEqual(a.sample_layer(t,layer,x,y,tr)['violations'],0);bad=y.clone();bad[0,0,0]+=0.5;self.assertGreater(a.sample_layer(t,layer,x,bad,tr)['violations'],0)
                for oi in (0,y.shape[2]//2,y.shape[2]-1):
                    if tr:oracle={(i,j) for i in range(x.shape[2]) for j in range(5) if oi==i*s+j*d-p}
                    else:oracle={(i,j) for i in range(x.shape[2]) for j in range(5) if i==oi*s+j*d-p}
                    self.assertEqual(set(a.tap_indices(x.shape[2],oi,5,s,p,d,tr)),oracle)

    def test_stereo_fixture_is_pinned_and_not_a_terminal_latent(self):
        x=a.fixture(t,t.device('cpu'));self.assertEqual(tuple(x.shape),a.SHAPE);self.assertEqual(a.digest(t,x),a.LATENT);self.assertFalse(t.equal(x[0],x[1]));self.assertEqual(tuple(a.PCM),(1,2,142400));self.assertEqual(a.SHAPE[-1]*800,a.PCM[-1])

    def test_native_pcm_hash_and_silence_copy_length_range_guards(self):
        dev=t.device('cpu');n=t.arange(a.PCM[-1]);y=t.stack(((n%29-14)/32,(n%19-9)/32))[None].contiguous();r=a.pcm_summary(t,y,dev);self.assertEqual(r['samples_per_channel'],142400);self.assertNotEqual(r['channels'][0]['sha256'],r['channels'][1]['sha256']);sw=a.pcm_summary(t,y.flip((1,)),dev);self.assertEqual([v['sha256'] for v in r['channels']][::-1],[v['sha256'] for v in sw['channels']]);self.assertEqual(r,a.pcm_summary(t,y.clone(),dev))
        for z in (y.half(),y[:,:,:-1],y[:,[0,0],:].contiguous(),y*0,y*6):self.assertRaises(ValueError,a.pcm_summary,t,z,dev)
        bad=y.clone();bad[0,1,3]=float('nan');self.assertRaises(ValueError,a.pcm_summary,t,bad,dev)

if __name__=='__main__':unittest.main()
