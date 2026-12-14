"""C130: nested ABI fixture for the corrected 4090 observation path. No tensor library, device or model."""
import copy
import struct
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from . import c130_observer as obs, c125_reference as ref
from . import test_c125_observer as base
from . import test_c98_sampler_trace as fixture

DEV, F, B, H, L = base.DEV, base.F, base.B, base.H, base.L
Tensor = base.Tensor


class Scalar:
    """A 0-dim float32 tensor stand-in; only shape/dtype/device/value matter."""

    def __init__(self, value):
        self.shape, self.dtype, self.device, self.value = (), F, DEV, value

    def numel(self):
        return 1

    def data_ptr(self):
        return id(self)

    def is_contiguous(self):
        return True

    def is_floating_point(self):
        return True

    def __float__(self):
        return float(self.value)


def native_scalars(sig, i):
    """Independent restatement of denoise_loop.py:532-558 for one step."""
    def f32(v):
        return struct.unpack('<f', struct.pack('<f', v))[0]
    s, n = sig[i], sig[i + 1]
    step_t = f32(1.0 - s)
    ratio = f32(f32(n) / f32(s))
    return f32(1.0 - step_t), ratio, f32(1.0 - ratio)


class Worker:
    """Only the two pinned GPUWorker entry points, with the real single-request branch shape."""

    def __init__(self, owner):
        self.owner = owner

    def execute_forward(self, batch, return_req=False, defer_finalize=False):
        o = self.owner
        if len(batch) > 1:
            return self._execute_forward_batch(batch)
        req = batch[0] if o.fault != 'wrong_req' else NS(is_warmup=False, extra={})

        def forward():
            if getattr(o, 'witness', False) and o.fault != 'no_text':
                o.text(req)
            return o.stage(req)

        return self._execute_forward_common(req, forward_fn=forward, log_reqs=[req],
                                            return_req=return_req, save_output_paths=lambda ob: None,
                                            error_context='request', defer_finalize=defer_finalize)

    def _execute_forward_batch(self, batch):
        return self.owner.stage(batch[0])

    def _execute_forward_common(self, req, forward_fn, log_reqs, return_req, save_output_paths, error_context,
                                defer_finalize=False):
        return forward_fn()


class NativeABI(base.ABI):
    """C125 fixture plus the worker entry, stage transformer identity and the native update call."""

    def __init__(self, fault=''):
        super().__init__(fault)
        self.worker = Worker(self)
        self.transformer = NS(model=self)
        self.transformer_2 = None
        self.batch.extra = {}
        if fault == 'prewarm':
            self.batch.extra['server_internal_prewarm'] = True
        if fault == 'second_transformer':
            self.transformer_2 = NS(model=self)
        if fault == 'model_swap':
            self.transformer = NS(model=NS())
        self.watched = {getattr(NativeABI, name).__code__: name for name in
                        ('stage', 'loop', 'plan', 'pack', 'runner', 'model', 'block', 'final',
                         'apply', 'op', 'cuda', 'update')}
        self.watched[Worker.execute_forward.__code__] = 'worker'
        self.watched[Worker._execute_forward_common.__code__] = 'worker_common'

    def dispatch(self, batch):
        if self.fault == 'no_worker':
            return self.stage(batch)
        if self.fault == 'grouped':
            return self.worker.execute_forward([batch, NS(is_warmup=False, extra={})])
        if self.fault == 'return_req':
            return self.worker.execute_forward([batch], return_req=True)
        if self.fault == 'defer':
            return self.worker.execute_forward([batch], defer_finalize=True)
        return self.worker.execute_forward([batch])

    def loop(self, model, positive, device, keyframe_cond_rows, model_forward, sigmas_video, sigmas_audio,
             audio_ref_rows=None, rollout_ctx=None, attn_metadata=None,
             imgvid_cond_noise_aug_for_inference=.999, audio_cond_noise_aug_for_inference=1.,
             initial_video_rows=None, initial_audio_rows=None):
        plans = [positive.plan(1. - v, 1. - a, .999, 1.) for v, a in zip(sigmas_video[:-1], sigmas_audio[:-1])]
        video_rows, audio_rows = Tensor((11900, 96)), Tensor((356, 32))
        video_target, audio_target = Tensor((11200, 96)), Tensor((356, 32))
        video_denoised_scratch, audio_denoised_scratch = Tensor((11200, 96)), Tensor((356, 32))
        video_target_slice, audio_target_slice = slice(700, None), slice(0, None)
        for i, triple in enumerate(plans):
            if self.fault == 'skip' and i == 1:
                break
            fk = positive.pack(plans[1] if self.fault == 'wrongplan' else triple)
            model_forward(model, fk, i, self.batch)
            mv_video_t, mv_audio_t = Tensor((11200, 96)), Tensor((356, 32))
            for role, sig, state, velocity, scratch in (
                    ('video', sigmas_video, video_target, mv_video_t, video_denoised_scratch),
                    ('audio', sigmas_audio, audio_target, mv_audio_t, audio_denoised_scratch)):
                if role == 'audio' and self.fault == 'no_audio':
                    continue
                sigma_t, ratio, one_minus = native_scalars(sig, i)
                # Step 49 is one of the two video steps where sigma_t differs from sigma_curr.
                if self.fault == 'scalar' and role == 'video' and i == 49:
                    sigma_t = sig[i]
                if self.fault == 'alias_update' and role == 'video':
                    state = velocity = mv_video_t
                if self.fault == 'not_target' and role == 'video':
                    state = Tensor((11200, 96))
                self.update(state=state, velocity=velocity, sigma_t=Scalar(sigma_t), sigma_curr=sig[i],
                            sigma_ratio=Scalar(ratio), one_minus_sigma_ratio=Scalar(one_minus),
                            denoised_scratch=scratch)
        return video_rows, audio_rows

    def update(self, *, state, velocity, sigma_t, sigma_curr, sigma_ratio, one_minus_sigma_ratio,
               denoised_scratch):
        if self.fault == 'update_raise':
            raise RuntimeError('update failed')


class WTensor(Tensor):
    """Witness tensor stand-in carrying an explicit byte payload, so every digest is checkable by hand."""

    def __init__(self, shape, dtype, payload, device=DEV):
        super().__init__(shape, dtype, None, device)
        self.payload = payload

    def to(self, *args, **kwargs):
        return self

    def contiguous(self):
        return self

    def view(self, dtype):
        return WTensor(self.shape, dtype, self.payload, self.device)

    def numpy(self):
        return NS(tobytes=lambda: self.payload)

    def __getitem__(self, key):
        return WTensor(self.shape, self.dtype, self.payload + b'|' + repr(key).encode(), self.device)


class WitnessABI(NativeABI):
    """NativeABI plus the text stage, batch extras, packed branch state and a block input tensor."""

    def __init__(self, fault='', witness=True):
        super().__init__(fault)
        self.witness = witness
        self.t.int16, self.t.uint8, self.t.bool = 'int16', 'uint8', 'bool'
        self.video_target_slice, self.audio_target_slice = slice(700, None), slice(0, None)
        self.img_pos = WTensor((11900,), L, b'img_pos')
        self.audio_pos = WTensor((356,), L, b'audio_pos')
        self.update_mask = WTensor((11900,), 'bool', b'update_mask')
        self.block_token_tags = WTensor((12000 if fault == 'bad_pad' else 12992,), L, b'block_tags')
        self.static_kwargs = dict(
            prompt_embeds=WTensor((734, 5376), F if fault == 'fp32_refined' else B, b'refined'),
            img_position_ids=WTensor((1, 12992, 3), F, b'positions'),
            packed_seq_params=dict(cu_seqlens_q_host=(0, 12990, obs.M)))
        self.pos_ids = WTensor((734,), L, b'input_ids')
        self.pos_tags = WTensor((734,), L, b'presentation_tags')
        self.front_dtype = F if fault == 'fp32_front' else B
        if fault == 'no_extra':
            self.batch.extra = {}
        else:
            self.batch.extra = {obs.KEYFRAME_ROWS_KEY: dict(
                rows=WTensor((700, 96), F, b'clean'),
                keyframes=[dict(rows=WTensor((350, 96), F, b'clean_first'), frame_index=0,
                                resolved_frame_index=0),
                           dict(rows=WTensor((350, 96), F, b'clean_last'), frame_index=-1,
                                resolved_frame_index=106)],
                semantic_frame_indices=[0, -1], pixel_frame_indices=[0, 106], frame_count=107,
                latent_h=28, latent_w=50)}
        self.watched = {getattr(WitnessABI, name).__code__: name for name in
                        ('stage', 'loop', 'plan', 'pack', 'runner', 'model', 'block', 'final',
                         'apply', 'op', 'cuda', 'update')}
        self.watched[Worker.execute_forward.__code__] = 'worker'
        self.watched[Worker._execute_forward_common.__code__] = 'worker_common'
        if witness:
            self.watched[WitnessABI.text.__code__] = 'text'

    def text(self, batch):
        pos_ids, pos_tags = self.pos_ids, self.pos_tags
        image_token_counts = [350, 350]
        return {'positive': {'hidden_states': None, 'text_len': int(pos_ids.shape[0]),
                             'text_token_tags': pos_tags}}

    def stage(self, batch):
        self.loop(self, self, DEV, WTensor((700, 96), F, b'anchor'), self.runner, *self.sigmas,
                  initial_video_rows=WTensor((11900, 96), F, b'video_rows'),
                  initial_audio_rows=WTensor((356, 32), F, b'audio_rows'))

    def model(self, **kwargs):
        front = WTensor((obs.M, 5376), self.front_dtype, b'live_front')
        for b in self.blocks:
            WitnessABI.block(b, front, None if self.fault == 'wrong_block_map'
                             else kwargs['block_combined_indices'])
        WitnessABI.final(self.final_layer)
        return Tensor((11200, 96)), Tensor((356, 32))

    def block(self, x, combined_indices, ulysses_active=False, ring_active=False,
              subblock_sparse_query_block_mask=None):
        f = self.fixture
        f.column(self.attn.qkv_proj)
        f.row(self.attn.out_proj)
        f.column(self.mlp.fc1)
        if f.fault != 'no_fc2':
            f.row(self.mlp.fc2)
        return Tensor((obs.M, 5376), B)


def _run(case, f, mode='', permit=lambda: True, witness=False):
    req, _ = ref.reference()
    case.output = None
    with patch.object(obs, '_bindings', return_value=(f.watched, f.callers)), \
         patch.object(ref, 'ingress', return_value=req):
        with obs.observe_one_request(torch=f.t, batch=f.batch, observed_inputs=lambda batch: {},
                                     authorized=permit, asset_sha256=obs.c98.sgl.DIT,
                                     install_sha256=fixture.INSTALL, execution_sha256=fixture.EXEC,
                                     witness=witness) as receipt:
            case.output = receipt
            if mode != 'missing':
                f.dispatch(f.batch)
            case.assertFalse(receipt)
            if mode == 'repeat':
                f.dispatch(f.batch)
            if mode == 'late':
                raise RuntimeError('caller failed')
    return receipt


class Scalars(unittest.TestCase):
    def test_pinned_sigma_arithmetic_anchor(self):
        _, r = ref.reference()
        video = ref.c98.sgl._decode(r['native_tables']['video']['f32le'])
        audio = ref.c98.sgl._decode(r['native_tables']['audio']['f32le'])
        self.assertEqual(obs.expected_update_scalars(video, 49)[0], 0.19672131538391113)
        self.assertEqual(obs.expected_update_scalars(audio, 49)[0], 0.05769228935241699)
        # The recomputed step_t round trip is not the raw sigma: this is the C125 blind spot.
        self.assertNotEqual(struct.pack('<f', obs.expected_update_scalars(video, 49)[0]),
                            struct.pack('<f', video[49]))
        self.assertEqual(obs.expected_update_scalars(video, 0), native_scalars(video, 0))
        self.assertEqual(obs.expected_update_scalars(audio, 38), native_scalars(audio, 38))

    def test_float32_division_guard(self):
        self.assertTrue(obs._is_fp32_midpoint(1.0 + 2.0 ** -24))
        self.assertFalse(obs._is_fp32_midpoint(0.1))
        self.assertFalse(obs._is_fp32_midpoint(1.5))
        self.assertEqual(obs._f32_div(0.5, 0.25), 2.0)

    def test_update_words_and_missing_local(self):
        _, r = ref.reference()
        video = ref.c98.sgl._decode(r['native_tables']['video']['f32le'])
        sigma_t, ratio, one_minus = obs.expected_update_scalars(video, 49)
        good = dict(sigma_t=Scalar(sigma_t), sigma_ratio=Scalar(ratio), one_minus_sigma_ratio=Scalar(one_minus))
        self.assertEqual(obs._update_words(good, video, 49),
                         struct.pack('<fff', sigma_t, ratio, one_minus).hex())
        for key, wrong in (('sigma_t', video[49]), ('sigma_ratio', 1.0), ('one_minus_sigma_ratio', 0.0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                obs._update_words(dict(good, **{key: Scalar(wrong)}), video, 49)
        with self.assertRaises(ValueError):
            obs._local({}, 'state')

    def test_bindings_import_pinned_modules_before_resolving(self):
        seen = []

        class Stop(Exception):
            pass

        def fake_import(name):
            seen.append(name)
            raise Stop(name)

        torch = NS()
        with patch.dict(sys.modules, {'torch': torch}), \
             patch.object(obs, 'import_module', fake_import), \
             patch.object(obs, 'version', lambda name: '0.5.23' if name == 'sglang' else '0.2.42'), \
             patch.dict(obs.os.environ, {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}), \
             patch.object(obs.c98, '_rtx4090', lambda t: None):
            with self.assertRaises(Stop):
                obs._bindings(torch)
        self.assertEqual(seen, [obs.WORKER])
        for pin in (obs.WORKER_PIN, obs.STAGE_BASE_PIN):
            self.assertRegex(pin, r'^[0-9a-f]{64}$')


class Observe(unittest.TestCase):
    def run_case(self, f, mode='', permit=lambda: True):
        return _run(self, f, mode, permit)

    def tearDown(self):
        self.assertIsNone(sys.getprofile())

    def test_full_nested_fixture_only(self):
        f = NativeABI()
        result = self.run_case(f)
        self.assertEqual((f.drain_count, f.calls), (1, 10000))
        self.assertEqual(result['schema'], obs.SCHEMA)
        self.assertEqual(result['serialized_ck_returns'], f.calls)
        self.assertEqual(result['worker_binding'], dict(requests=1, return_req=False, defer_finalize=False,
                                                       internal_prewarm=False, grouped=False,
                                                       model_is_stage_transformer=True, transformer_2=None))
        self.assertEqual(len(result['update_scalars_f32le']), 2400)
        words = bytes.fromhex(result['update_scalars_f32le'])
        self.assertEqual(result['update_scalars_sha256'], ref.digest(words))
        values = struct.unpack('<%df' % (len(words) // 4), words)
        self.assertEqual(values[:3], native_scalars(f.sigmas[0], 0))
        self.assertEqual(values[3:6], native_scalars(f.sigmas[1], 0))
        self.assertEqual(values[-6:-3], native_scalars(f.sigmas[0], 49))
        self.assertEqual(values[-3:], native_scalars(f.sigmas[1], 49))
        self.assertEqual(result['c98_trace']['model_returns'], 50)
        self.assertEqual(result['c98_trace']['sampler_updates'], 50)
        self.assertFalse(result['input_witnesses_captured'])
        self.assertIsNone(result['parity'])
        self.assertFalse(any(result[k] for k in ('benchmark_timing', 'kernel_launch_counts_proven',
                                                'complete_av_proven', 'c104_complete')))
        for key, value in (('model_returns', 1), ('kernel_launch_counts_proven', True)):
            trace = copy.deepcopy(result['c98_trace'])
            trace[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                ref.reconcile(trace, install_sha256=fixture.INSTALL, execution_sha256=fixture.EXEC)

    def reject(self, f, **kw):
        with self.assertRaises((ValueError, RuntimeError)):
            self.run_case(f, **kw)
        self.assertFalse(self.output)
        self.assertIsNone(sys.getprofile())

    def test_new_admission_rejections(self):
        for fault in ('grouped', 'prewarm', 'return_req', 'defer', 'wrong_req', 'no_worker',
                      'second_transformer', 'model_swap', 'alias_update', 'not_target', 'scalar'):
            with self.subTest(fault=fault):
                f = NativeABI(fault)
                self.reject(f)
                if fault in ('grouped', 'prewarm', 'return_req', 'defer', 'wrong_req', 'no_worker',
                             'second_transformer', 'model_swap'):
                    self.assertEqual(f.calls, 0)
        for mode in ('missing', 'repeat', 'late'):
            with self.subTest(mode=mode):
                self.reject(NativeABI(), mode=mode)

    def test_inherited_projection_and_clock_rejections(self):
        for fault in ('no_op', 'no_cuda', 'no_fc2', 'extra_op', 'substitute', 'no_rotation', 'skip', 'cached',
                      'wrongplan', 'no_audio', 'raise', 'update_raise', 'inverse', 'wrong_block_map',
                      'bad_combined', 'bad_tag'):
            with self.subTest(fault=fault):
                self.reject(NativeABI(fault))
        for fault in ('alias', 'shard', 'jit', 'cpu', 'scale', 'weight', 'warmup', 'sigma', 'group'):
            f = NativeABI()
            q = f.blocks[0].attn.qkv_proj
            if fault == 'alias':
                f.blocks[1].attn.qkv_proj = q
            elif fault == 'shard':
                q.tp_size = 2
            elif fault == 'jit':
                q.quant_method.is_checkpoint_serialized = False
            elif fault == 'cpu':
                q.weight.device = 'cpu'
            elif fault == 'scale':
                q.weight_scale.dtype = B
            elif fault == 'weight':
                q.weight.dtype = H
            elif fault == 'warmup':
                f.batch.is_warmup = True
            elif fault == 'sigma':
                f.sigmas[1][1] = f.sigmas[0][1]
            else:
                q.quant_method.group_size = 128
            with self.subTest(fault=fault):
                self.reject(f)
                self.assertEqual(f.calls, 0)

    def test_expiry_and_conflicting_profiler(self):
        f = NativeABI()
        self.reject(f, permit=lambda: False)
        self.assertEqual(f.calls, 0)
        original = lambda *args: None
        try:
            sys.setprofile(original)
            with self.assertRaisesRegex(ValueError, 'already instrumented'):
                self.run_case(NativeABI())
            self.assertIs(sys.getprofile(), original)
        finally:
            sys.setprofile(None)


class Witness(unittest.TestCase):
    def tearDown(self):
        self.assertIsNone(sys.getprofile())

    def test_digest_only_witness(self):
        f = WitnessABI()
        result = _run(self, f, witness=True)
        w = result['input_witnesses']
        self.assertTrue(result['input_witnesses_captured'])
        self.assertEqual(set(w), obs.WITNESS_KEYS)
        self.assertEqual(w['input_ids_sha256'], ref.digest(b'input_ids'))
        self.assertEqual(w['presentation_tags_sha256'], ref.digest(b'presentation_tags'))
        self.assertEqual(w['image_token_counts'], [350, 350])
        self.assertEqual(w['text_len'], 734)
        self.assertEqual(w['clean_cond_sha256'], ref.digest(b'clean'))
        self.assertEqual(w['clean_first_sha256'], ref.digest(b'clean_first'))
        self.assertEqual(w['clean_last_sha256'], ref.digest(b'clean_last'))
        self.assertEqual(w['semantic_frame_indices'], [0, -1])
        self.assertEqual(w['pixel_frame_indices'], [0, 106])
        self.assertEqual(w['frame_count'], 107)
        self.assertEqual(w['video_sha256'], ref.digest(b'video_rows|slice(700, None, None)'))
        self.assertEqual(w['audio_sha256'], ref.digest(b'audio_rows|slice(0, None, None)'))
        self.assertEqual(w['anchor_sha256'], ref.digest(b'anchor'))
        self.assertEqual(w['refined_bf16_words_sha256'], ref.digest(b'refined'))
        self.assertEqual(w['fp32_position_sha256'], ref.digest(b'positions|0'))
        self.assertEqual(w['img_pos_sha256'], ref.digest(b'img_pos'))
        self.assertEqual(w['audio_pos_sha256'], ref.digest(b'audio_pos'))
        self.assertEqual(w['update_mask_sha256'], ref.digest(b'update_mask'))
        self.assertEqual(w['target_video_pos_sha256'], ref.digest(b'img_pos|slice(700, None, None)'))
        self.assertEqual(w['packed_tags_clamped_sha256'], ref.digest(b'block_tags'))
        self.assertEqual(w['pad_rows'], 2)
        self.assertEqual(w['live_front_bf16_words_sha256'],
                         ref.digest(b'live_front|slice(None, 12990, None)'))
        self.assertEqual(result['c98_trace']['model_returns'], 50)
        self.assertIsNone(result['parity'])
        self.assertFalse(result['complete_av_proven'])

    def test_witness_is_opt_in(self):
        result = _run(self, WitnessABI(witness=False))
        self.assertFalse(result['input_witnesses_captured'])
        self.assertIsNone(result['input_witnesses'])

    def test_witness_rejections(self):
        for fault in ('no_text', 'no_extra', 'fp32_refined', 'fp32_front', 'bad_pad'):
            with self.subTest(fault=fault):
                with self.assertRaises((ValueError, RuntimeError)):
                    _run(self, WitnessABI(fault), witness=True)
                self.assertFalse(self.output)
                self.assertIsNone(sys.getprofile())


if __name__ == '__main__':
    unittest.main()
