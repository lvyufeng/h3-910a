"""CPU/stdlib fixtures: no torch, vLLM, model, network or host inspection."""
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch

from . import c108_native_request as c


SOURCE = b'''class MiniMaxH3Pipeline:
    def _initial_noise(self, *, seed, latent_t, latent_h, latent_w, audio_t):
        video = torch.randn(1, 24, latent_t, latent_h, latent_w,
                            generator=torch.Generator(device='cpu').manual_seed(seed), dtype=torch.float32)
        packed = minimax_h3_patchify_video_latent(video, patch_size=(1,2,2))
        audio = torch.randn(audio_t*2, 32, generator=torch.Generator(device='cpu').manual_seed(seed), dtype=torch.float32)
        return packed, audio
'''
GEO = dict(seed=20261210, latent_t=32, latent_h=28, latent_w=50, audio_t=178)
FIXTURE_REQUEST = {**c.PROFILE, 'prompt_sha256':c._sha(c.C31_PROMPT.encode()), 'input_files_sha256':c.C31_IMAGES,
                   'historical_client_ledger_sha256':c.C31_LEDGER, 'anchor_indices':[0,-1]}
PIN = c._sha(c._json(FIXTURE_REQUEST))


def fake_meta(torch, x, *, dtype=None, shape=None, place=None):
    c.need(x.dtype == dtype and x.shape == shape and x.device == place, 'wrong fixture tensor')
    return dict(words_sha256=c._sha(x.key.encode()), shape=list(x.shape))


class Offline(unittest.TestCase):
    def test_exact_noise_method_body_invoked_and_not_reimplemented(self):
        calls = []
        def generator(device):
            self.assertEqual(device,'cpu')
            return SimpleNamespace(manual_seed=lambda seed: calls.append(('seed',seed)) or seed)
        def rand(*shape, generator, dtype):
            calls.append(('draw',shape, generator, dtype))
            return SimpleNamespace(shape=shape, dtype=dtype, device='cpu', key='video' if len(shape)==5 else 'audio')
        def patchify(x, patch_size):
            self.assertEqual((x.key,patch_size),('video',(1,2,2)))
            calls.append(('patch',x.shape))
            return SimpleNamespace(shape=(11200,96), dtype=x.dtype, device=x.device, key='patched')
        torch = SimpleNamespace(Generator=generator,randn=rand,float32='f32')
        seen = {}
        with patch.object(c,'_metadata',fake_meta):
            fn = c._noise_body(Path('/not-a-real-worker/pipeline_minimax_h3.py'), SOURCE, torch,
                               c._patch_observer(torch,patchify,seen,lambda:True))
            (v,a), r = c._capture_noise(torch,lambda:fn(None,**GEO),seen,GEO)
        self.assertEqual([e[0] for e in calls],['seed','draw','patch','seed','draw'])
        self.assertEqual((r['video_before_patch']['shape'],r['audio_noise']['shape']),([1,24,32,28,50],[356,32]))
        self.assertEqual((v.key,a.key),('patched','audio'))
        for text in (SOURCE.replace(b'return packed, audio',b'return self.model(packed), audio'),
                     SOURCE.replace(b'torch.randn', b'torch.load'), SOURCE.replace(b'def _initial_noise',b'@oops\n    def _initial_noise')):
            with self.assertRaises(ValueError):
                c._noise_body(Path('/fixture.py'),text,torch,patchify)

    def test_original_schedule_calls_and_no_runtime_claim(self):
        time = SimpleNamespace(minimax_h3_time_shift_sigmas=Mock(side_effect=([1.,.75,0.],[1.,.5,0.])),
                               MINIMAX_H3_SHAPE_PLANNER=SimpleNamespace(video_latent_t=lambda n:32,audio_latent_t=lambda n:178))
        packed = SimpleNamespace(minimax_h3_patchify_video_latent=lambda v,**k:v)
        pins = {'p':'fixture-only'}
        files = {'time_request.py':('time',b''),'packed_tokens.py':('pack',b''),'pipeline_minimax_h3.py':('pipe',SOURCE)}
        torch = SimpleNamespace(__version__='test-only',device=lambda _:nullcontext(),inference_mode=nullcontext)
        with ExitStack() as st:
            for name,new in (('_host',lambda _:None),('_audit_paths',lambda *a,**k:(pins,files)),
                             ('_module',lambda name,f:time if f=='time' else packed),('_fn',lambda fn,*_:fn),
                             ('_noise_body',lambda *a:None),('_capture_noise',lambda *a:(None,{'fixture':True}))):
                st.enter_context(patch.object(c,name,new))
            out=c.observe_host_setup(torch,observed_request=FIXTURE_REQUEST,request_pin=PIN,
                                     packed_tokens_pin=c._sha(b'dummy'),authorized=lambda:True)
        self.assertEqual([x.kwargs for x in time.minimax_h3_time_shift_sigmas.call_args_list],
                         [dict(num_steps=50,shift_scale=x,base_schedule=None) for x in (12.,3.)])
        self.assertEqual(out['tables']['video']['f32le'],struct.pack('<fff',1.,.75,0.).hex())
        self.assertEqual(out['tables']['audio']['f32le'],struct.pack('<fff',1.,.5,0.).hex())
        self.assertFalse(out['original_request_dispatched'] or out['model_loaded_here'] or out['original_native_anchor_pack'])
        self.assertIsNone(out['first_role_clocks']); self.assertIsNone(out['effective_nfe'])
        self.assertEqual(out['model_forward_calls'],0)

    def test_exact_request_prompt_and_seed_not_reused_from_other_suite(self):
        c._bind_request(FIXTURE_REQUEST,PIN)
        for k,v in (('seed',1200),('prompt_sha256',c._sha(b'seascape')),('anchor_indices',[-1,0]),
                    ('frames',124),('historical_client_ledger_sha256',c._sha(b'other-job'))):
            x=deepcopy(FIXTURE_REQUEST);x[k]=v
            with self.subTest(k=k), self.assertRaises(ValueError):
                c._bind_request(x,PIN)
        with self.assertRaises(ValueError):
            c._bind_request(FIXTURE_REQUEST,c._sha(b'forged'))
        before=Mock()
        with patch.object(c,'_host',before), self.assertRaises(ValueError):
            c.observe_host_setup(None,observed_request=FIXTURE_REQUEST,request_pin=PIN,
                                 packed_tokens_pin=c._sha(b'dummy'),authorized=lambda:False)
        before.assert_not_called()

    def test_pins_and_exact_words(self):
        with tempfile.TemporaryDirectory(prefix='c108-fixture-') as td:
            root=Path(td)
            file=root/'source.py'; file.write_bytes(SOURCE)
            self.assertEqual(c._file(root,'source.py',c._sha(SOURCE)),(file,SOURCE))
            with self.assertRaises(ValueError):
                c._file(root,'source.py',c._sha(b'other'))
            (root/'linked.py').symlink_to(file)
            with self.assertRaises(ValueError):
                c._file(root,'linked.py',c._sha(SOURCE))
        for x in ([0.75,0.0],[1.0,0.7,0.0],[1.0,1.0,0.0],[1.0,float('nan'),0.0],[1.0,.5]):
            with self.subTest(x=x), self.assertRaises(ValueError):
                c._sigmas(x)
        self.assertEqual(c._sigmas([1.0,.25,0.0])['intervals'],2)


if __name__=='__main__':
    unittest.main()
