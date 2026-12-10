"""Standard-library offline fixtures only. Never run an accelerator or load H3."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import struct
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from . import c98_sampler_trace as trace


ROOT = Path(__file__).resolve().parent
HEX = lambda words: struct.pack('<' + 'f'*len(words), *words).hex()
SHA = lambda label: sha256(label.encode()).hexdigest()
REQ, INSTALL, EXEC = map(SHA, ('fixture-request', 'fixture-install', 'fixture-execution'))
GPU = 'fake:0'
SCALES = dict(video=[1., .75, .125, 0.], audio=[1., .5, .0625, 0.])
RUNTIME = dict(sglang='0.5.23', torch='2.14.1+cu130', device='NVIDIA GeForce RTX 4090',
               dit_source_sha256=trace.DIT_SOURCE, dit_release_revision=trace.MODEL_RELEASE,
               install_receipt_sha256=INSTALL, execution_receipt_sha256=EXEC)


class Tensor:
    def __init__(self, data, *, device=GPU, dtype='float32', ndim=1, width=None):
        self.data, self.device, self.dtype, self.ndim = data, device, dtype, ndim
        self.shape = (1, width) if ndim == 2 else (len(data),)
        self.counts = None

    def detach(self):
        return self

    def clone(self):
        ret = Tensor(self.data.copy(), device=self.device, dtype=self.dtype)
        ret.counts = self.counts
        return ret

    def cpu(self):
        if self.counts is not None:
            assert self.counts.get('drains') == 1 and self.counts.get('returned') is True
            self.counts['readbacks'] = self.counts.get('readbacks', 0)+1
        return self

    def tolist(self):
        return self.data.copy()

    def numel(self):
        return self.shape[-1]

    def is_floating_point(self):
        return self.dtype == 'float32'


class Module:
    def __init__(self, body=lambda **k: object()):
        self.body = body
        self.pre = []
        self.post = []

    def register_forward_pre_hook(self, hook, *, with_kwargs=False):
        assert with_kwargs
        self.pre.append(hook)
        return SimpleNamespace(remove=lambda: self.pre.remove(hook))

    def register_forward_hook(self, hook):
        self.post.append(hook)
        return SimpleNamespace(remove=lambda: self.post.remove(hook))

    def __call__(self, *args, **kwargs):
        for hook in self.pre:
            assert hook(self, args, kwargs) is None
        x = self.body(*args, **kwargs)
        for hook in self.post:
            assert hook(self, args, x) is None
        return x


class Branch:
    __slots__ = ('mode', 'counters')
    video_target_start = 700
    audio_target_start = 0

    def __init__(self, mode, counters):
        self.mode = mode
        self.counters = counters

    def forward_kwargs(self, *, t_video, t_audio, imgvid_cond_timestep, audio_ref_cond_timestep):
        rows = sorted(set((t_video, t_audio, imgvid_cond_timestep)))
        if self.mode == 'wrong_model_times':
            rows = [0.125]
        tensor = Tensor(list(struct.unpack('<'+'f'*len(rows), bytes.fromhex(HEX(rows)))))
        tensor.counts = self.counters
        return {'unique_timesteps': tensor}


class Fixture:
    def __init__(self, mode='ok'):
        self.mode = mode
        self.original_branch = Branch.forward_kwargs
        self.counters = dict(drains=0, original_progress=[], original_runs=[], original_loop_calls=0)
        self.kw = dict(sigmas_video=SCALES['video'].copy(), sigmas_audio=SCALES['audio'].copy(),
                       positive=Branch(mode, self.counters), model=Module(self.model_body), device=GPU,
                       keyframe_cond_rows=object(), imgvid_cond_noise_aug_for_inference=.999,
                       audio_cond_noise_aug_for_inference=1., rollout_ctx=None,
                       model_forward=self.runner, on_step=lambda i, v, a: self.counters['original_progress'].append(i))
        self.model = self.kw['model']
        self.model.blocks = [Module() for _ in range(50)]
        self.model.final_layer = Module()
        self.model.final_layer._pdd_heads = None
        self.result = (Tensor([], ndim=2, width=96), Tensor([], ndim=2, width=32))
        self.torch = SimpleNamespace(float32='float32', cuda=SimpleNamespace(synchronize=self.drain))

    def drain(self, device):
        assert device == GPU and self.counters.get('returned')
        self.counters['drains'] += 1

    def model_body(self, **_kwargs):
        parts = list(self.model.blocks)
        if self.mode == 'skipped':
            parts.pop(5)
        elif self.mode == 'reordered':
            parts[5:7] = parts[5:7][::-1]
        elif self.mode == 'duplicate':
            parts.insert(5, parts[4])
        for p in parts:
            p()
        if self.mode != 'no_final':
            self.model.final_layer()
        return self.result if self.mode != 'one_stream' else (self.result[0],)

    def runner(self, m, fk, step):
        assert m is self.model
        self.counters['original_runs'].append(step)
        if self.mode == 'cached':
            return self.result
        if self.mode == 'boom':
            raise RuntimeError('intentional test error')
        return m(**fk)

    def loop(self, *, model, positive, model_forward, on_step, sigmas_video, sigmas_audio, device,
             keyframe_cond_rows, imgvid_cond_noise_aug_for_inference, audio_cond_noise_aug_for_inference,
             rollout_ctx=None):
        self.counters['original_loop_calls'] += 1
        for i, (v, a) in enumerate(zip(sigmas_video[:-1], sigmas_audio[:-1])):
            video, audio = 1.-v, 1.-a
            if self.mode == 'wrong_branch_times':
                audio = video
            b = Branch(self.mode, self.counters) if self.mode == 'wrong_branch_instance' else positive
            fk = b.forward_kwargs(t_video=video, t_audio=audio, imgvid_cond_timestep=max(video,.999),
                                  audio_ref_cond_timestep=max(audio,1.0))
            if self.mode == 'wrong_kwargs':
                fk = dict(fk)
            result = model_forward(model, fk, i)
            if self.mode in ('no_update', 'early_return') and i == 0:
                break
            on_step(i, *result)
            if self.mode == 'duplicate_update':
                on_step(i, *result)
        if self.mode == 'mutated_sigma':
            sigmas_audio[1] = .375
        self.counters['returned'] = True
        return self.result

    def capture(self, check=lambda: True, original_loop=None):
        try:
            return trace._observe_loop(original_loop or self.loop, self.kw, torch=self.torch, authorized=check,
                                       request_sha=REQ, requested_steps=50, run_device=GPU)
        finally:
            assert Branch.forward_kwargs is self.original_branch
            assert all(not m.pre and not m.post for m in [self.model, self.model.final_layer, *self.model.blocks])


class Offline(unittest.TestCase):
    def make_trace(self):
        f = Fixture()
        outputs, sigmas, aug, rows = f.capture()
        self.assertIs(outputs, f.result)
        # Nonuniform, independently chosen fixture ladders, not runtime tables.
        self.assertEqual(sigmas['video_f32le'], '0000803f0000403f0000003e00000000')
        self.assertEqual(sigmas['audio_f32le'], '0000803f0000003f0000803d00000000')
        self.assertEqual([r['target_t'] for r in rows], [[0., 0.], [.25,.5], [.875,.9375]])
        self.assertEqual(f.counters, dict(drains=1, original_progress=[0,1,2], original_runs=[0,1,2],
                                         original_loop_calls=1, readbacks=3, returned=True))
        self.assertEqual([r['blocks'] for r in rows], [list(range(50))]*3)
        return trace._make_receipt(sigmas, aug, rows, runtime=RUNTIME)

    def test_observation_same_outputs_order_and_no_guessed_nfe(self):
        body = self.make_trace()
        legacy, fields = trace.validate_trace(body, request_sha=REQ, install_receipt_sha256=INSTALL,
                                              execution_receipt_sha256=EXEC)
        self.assertEqual((legacy['requested_steps'], fields['nfe'], body['model_returns']), (50,3,3))
        self.assertEqual(body['clock_words']['audio_step_table_f32le'], '000000000000003f0000703f')
        self.assertEqual(set(fields), {'audio_steps','video_steps','nfe','audio_sigma_sha256',
                         'video_sigma_sha256','audio_step_table_sha256','video_step_table_sha256','forward_sequence_sha256'})
        self.assertFalse(body['kernel_launch_counts_proven'] or body['complete_av_proven'] or body['benchmark_timing'])

    def test_refuse_partial_wrong_clock_and_fake_forward(self):
        for mode in ('wrong_model_times','wrong_branch_times','wrong_branch_instance','wrong_kwargs',
                     'skipped','reordered','duplicate','no_final','one_stream','cached','boom',
                     'no_update','early_return','duplicate_update','mutated_sigma'):
            with self.subTest(mode=mode), self.assertRaises((ValueError, RuntimeError)):
                Fixture(mode).capture()
        for kw in ({'rollout_ctx':object()}, {'pdd_plan':object()}, {'audio_edit':object()},
                   {'negative':object()}, {'keyframe_cond_rows':None}, {'device':'cpu'},
                   {'imgvid_cond_noise_aug_for_inference':1.}, {'sigmas_video':[1.,1.,0.]}):
            f = Fixture()
            f.kw.update(kw)
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                f.capture()
        f = Fixture()
        checks = iter([True, False])
        with self.assertRaises(ValueError):
            f.capture(lambda: next(checks))

    def test_count_or_table_tampering_and_prediction_rejected(self):
        body = self.make_trace()
        for k, sub, value in (
            ('legacy_schedule','kind','source_prediction'), ('legacy_schedule','effective_nfe',50),
            ('clock_words','audio_step_table_f32le',body['clock_words']['video_step_table_f32le']),
            ('clock_words','model_unique_t_f32le',['00000000']*3), ('clock_words','video_branch_t_f64le','0'*48),
            ('acceptance_schedule_fields','nfe',50), ('acceptance_schedule_fields','forward_sequence_sha256',SHA('wrong')),
            ('runtime','install_receipt_sha256',SHA('wrong')),
        ):
            x = deepcopy(body)
            x[k][sub] = value
            with self.subTest(key=sub), self.assertRaises(ValueError):
                trace.validate_trace(x, request_sha=REQ, install_receipt_sha256=INSTALL, execution_receipt_sha256=EXEC)

    def test_resolved_request_digest(self):
        r = deepcopy(trace._BUCKET)
        r.update(seed=1200, prompt_sha256=SHA('q'), first_frame_sha256=SHA('begin'), last_frame_sha256=SHA('end'))
        actual = trace.request_sha256(r)
        self.assertEqual(trace.request_sha256(dict(reversed(list(r.items())))), actual)
        self.assertNotEqual(trace.request_sha256(dict(r, seed=1201)), actual)
        self.assertNotEqual(trace.request_sha256(dict(r, first_frame_sha256=r['last_frame_sha256'],
                                                       last_frame_sha256=r['first_frame_sha256'])), actual)
        for x in (dict(r, anchor_indices=[False,-1]), dict(r, video_flow_shift=12), dict(r, prompt='raw text'),
                  dict(r, audio_aug=0.0), dict(r, frames=124), dict(r, seed=True)):
            with self.assertRaises(ValueError):
                trace.request_sha256(x)

    def test_module_alias_and_pins_gate_in_private_directory(self):
        mod_a = trace.SGL_ROOT+'.denoise_loop'
        mod_b = trace.SGL_ROOT+'.stages.denoising'
        with tempfile.TemporaryDirectory(prefix='c98-test-') as td:
            p = Path(td)
            (p/'stages').mkdir()
            pins = {}
            for name in trace.sgl.PINS:
                raw = b'# a synthetic fixture only\n' if name != 'denoise_loop.py' else (
                    b'def minimax_h3_denoise_loop(*, model, positive, sigmas_video, sigmas_audio, '
                    b'model_forward, on_step, device, keyframe_cond_rows, imgvid_cond_noise_aug_for_inference, '
                    b'audio_cond_noise_aug_for_inference):\n    raise RuntimeError("not a live loop")\n')
                (p/name).write_bytes(raw)
                pins[name] = sha256(raw).hexdigest()
            a, b = ModuleType(mod_a), ModuleType(mod_b)
            a.__file__, b.__file__ = str(p/'denoise_loop.py'), str(p/'stages'/'denoising.py')
            exact = (p/'denoise_loop.py').read_bytes()
            exec(compile(exact, a.__file__, 'exec'), vars(a))
            b.minimax_h3_denoise_loop = a.minimax_h3_denoise_loop
            with patch.dict(sys.modules, {mod_a:a, mod_b:b}), patch.object(trace.sgl, 'PINS', pins):
                self.assertIs(trace._verify_sgl(b,a)[0], b.minimax_h3_denoise_loop)
                with self.assertRaises(ValueError):
                    trace._verify_sgl(b,ModuleType(mod_a))
                with patch.object(b,'minimax_h3_denoise_loop',lambda:None), self.assertRaises(ValueError):
                    trace._verify_sgl(b,a)
                (p/'stages'/'timestep_preparation.py').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'SHA mismatch'):
                    trace._verify_sgl(b,a)

    def test_worker_no_publish_or_retry_on_zero_multiple_or_failed_invocation(self):
        r = dict(trace._BUCKET, seed=1200, prompt_sha256=SHA('x'), first_frame_sha256=SHA('f'), last_frame_sha256=SHA('l'))
        digest = trace.request_sha256(r)
        for mode in ('zero', 'multiple', 'boom', 'wrong_req', 'caller_failed', 'ok'):
            f = Fixture('boom' if mode == 'boom' else 'ok')
            stage = SimpleNamespace(minimax_h3_denoise_loop=f.loop)
            f.torch.device = lambda _: GPU
            f.torch.__version__ = RUNTIME['torch']
            guard = trace.trace_one_request(stage, object(), torch=f.torch, authorized=lambda:True,
                       observed_request=lambda:dict(r, seed=1201) if mode=='wrong_req' else r,
                       expected_request_sha256=digest, install_receipt_sha256=INSTALL,
                       execution_receipt_sha256=EXEC, asset_sha256=trace.sgl.DIT)
            with self.subTest(mode=mode), patch.object(trace, '_rtx4090'), patch.object(trace, '_native_objects'), \
                 patch.object(trace, '_verify_sgl', return_value=(f.loop, None)):
                def invoke():
                    with guard as published:
                        if mode!='zero':
                            self.assertIs(stage.minimax_h3_denoise_loop(**f.kw), f.result)
                        if mode=='multiple':
                            stage.minimax_h3_denoise_loop(**f.kw)
                        if mode=='caller_failed':
                            raise RuntimeError('throw after the loop')
                        self.assertEqual(published, {})
                    self.assertEqual(published['schema'], trace.SCHEMA)
                if mode == 'ok':
                    invoke()
                else:
                    with self.assertRaises((ValueError, RuntimeError)):
                        invoke()
                self.assertEqual(stage.minimax_h3_denoise_loop, f.loop)
                self.assertEqual(f.counters['original_loop_calls'], int(mode not in ('zero','wrong_req')))
                self.assertIs(Branch.forward_kwargs, f.original_branch)

    def test_cpu_only_scheduler_api_is_not_4090_or_model_execution(self):
        module_name = 'diffusers.schedulers.scheduling_minimax_h3'
        a = ModuleType(module_name)
        d = ModuleType('diffusers')
        d.__version__ = '0.42.0'
        source = b'''class MiniMaxH3Scheduler:
    def __init__(self, shift):
        self.shift = shift
    def set_timesteps(self, num_inference_steps, device):
        assert num_inference_steps == 50 and device == 'cpu'
        self.sigmas = Fake([1., {12.: .75, 3.: .5}[self.shift], 0.], device=CPU)
        self.timesteps = Fake([0., {12.: .25, 3.: .5}[self.shift]], device=CPU)
'''
        with tempfile.TemporaryDirectory(prefix='c98-test-') as td:
            path = Path(td)/'scheduling_minimax_h3.py'
            path.write_bytes(source)
            a.__file__ = str(path)
            vars(a).update(Fake=Tensor, CPU=SimpleNamespace(type='cpu'))
            exec(compile(source, a.__file__, 'exec'), vars(a))
            with patch.dict(sys.modules, {module_name:a, 'diffusers':d}):
                kw = dict(torch=SimpleNamespace(__version__='fixture-torch',float32='float32'),
                          installed_source_sha256=sha256(source).hexdigest(), authorized=lambda:True)
                result = trace.read_diffusers_scheduler_setup(a.MiniMaxH3Scheduler, **kw)
                self.assertEqual(result['streams']['video']['sigma_f32le'], HEX([1., .75, 0.]))
                self.assertEqual(result['streams']['audio']['timestep_f32le'], HEX([0., .5]))
                self.assertIsNone(result['effective_nfe'])
                self.assertFalse(result['model_call_observed'])
                self.assertNotEqual(result['schema'],trace.SCHEMA)
                with self.assertRaises(ValueError):
                    trace.read_diffusers_scheduler_setup(a.MiniMaxH3Scheduler, **dict(kw, installed_source_sha256=SHA('wrong')))


if __name__ == '__main__':
    unittest.main()
