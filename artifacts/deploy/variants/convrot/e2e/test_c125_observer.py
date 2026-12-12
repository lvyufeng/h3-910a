"""C125: actual archive checks plus in-memory ABI fixtures, never CUDA receipts."""
import copy
import json
import math
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from . import c125_observer as obs, c125_reference as ref
from . import test_c98_sampler_trace as fixture


class Records(unittest.TestCase):
    def test_inventory_keeps_scopes_disjoint(self):
        report = ref.audit()
        self.assertEqual(json.loads((ref.ROOT/'c125_audit.json').read_bytes()), report)
        history = report['historical_status_only']
        self.assertEqual(history['completed_statuses'], 24)
        self.assertEqual(history['other_lane_overlap_count'], 24)
        self.assertEqual(history['wave_submit_spread_s'], [.020461, 138.643036, 268.180701])
        self.assertEqual(history['matching_seed_count'], 0)
        self.assertAlmostEqual(history['status_median_s'], 331.6205)
        self.assertEqual(history['status_nearest_rank_p95_s'], 410.059)
        self.assertEqual(history['eight_lane_statuses_per_hour'], 75.823661)
        self.assertFalse(report['archive']['matches_declared_sha256'])
        self.assertIsNone(report['archive']['explanation'])
        self.assertIsNone(history['actual_nfe'])
        self.assertIsNone(report['ts58_prefix']['generation_nfe'])
        self.assertEqual(report['ts58_prefix']['returns'], 2)
        self.assertEqual(len(report['ts58_prefix']['ingress_f32le']), 3)
        self.assertIsNone(report['paired_service_result'])
        self.assertIsNone(report['ts133_isolated_trace'])
        self.assertIsNone(report['parity'])
        self.assertFalse(report['new_hardware_work'])

    def test_presentation_digest_and_installed_provider_pins(self):
        request, _ = ref.reference()
        for name, pin in [('ts58_c47_20261210.json', '281ea18a11fff3c22bb30691d0bcea3f27bc6e9a02ca1b985fbd26c3c1a48ff5'),
                          ('ts58_c55_20261210.json', '36f2761fbbe9f924ba5dd2a17dd8e294ca97957ccfcc55a13f0ee2391ca0c45e')]:
            data, _ = ref._record(ref.ROOT/name, pin)
            doc = data['tokenizer']
            self.assertEqual(doc['token_tags_sha256'], obs.PRESENTATION_TAGS)
            self.assertEqual(doc['prompt_sha256'], request['prompt_sha256'])
            for role in ('first', 'last'):
                self.assertEqual(doc['input_files_sha256'][role], request[role+'_frame_sha256'])
        base, _ = ref._record(ref.ROOT.parent/'ts133_baseline_20261207.json', ref.BASE)
        self.assertEqual(obs.PINS[obs.CK], base['runtime']['sglang_kitchen_dispatch_sha256'])
        self.assertEqual(obs.PINS[obs.CONFIG], base['runtime']['sglang_quant_config_sha256'])
        self.assertEqual(obs.PINS[obs.CUDA], base['runtime']['installed_kitchen_cuda_adapter_sha256'])

    def test_rejects_bad_rows_or_aggregate(self):
        base = ref.ROOT.parent
        d = json.loads((base/'ts133_benchmark_raw_20261209.json').read_bytes())
        a = json.loads((base/'ts133_benchmark_20261209.json').read_bytes())
        for key, value in [('job_id', d['results'][1]['job_id']), ('wall_s', 0.), ('seed', 20261210),
                           ('inference_time_s', 0.), ('status', 'failed'), ('wave', 1)]:
            rows = copy.deepcopy(d['results'])
            rows[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                ref.history(rows, d['summary'], a, 20261210)
        with self.assertRaises(ValueError):
            ref._record(base/'ts133_benchmark_raw_20261209.json', a['evidence']['sha256'])

    def test_ingress_requires_original_bytes(self):
        request, _ = ref.reference()
        profile = dict(ref.c98._BUCKET, seed=20261210)
        test_args = dict(profile=profile, prompt='fixture', first=b'f', last=b'l')
        with self.assertRaises(ValueError):
            ref.ingress(**test_args)
        req = dict(profile, prompt_sha256=ref.digest(b'fixture'), first_frame_sha256=ref.digest(b'f'),
                   last_frame_sha256=ref.digest(b'l'))
        with patch.object(ref, 'SGL_REQUEST', ref.c98.request_sha256(req)):
            self.assertEqual(ref.ingress(**test_args), req)
            for change in (dict(last=b'new encoding'), dict(first=b'l', last=b'f'), dict(prompt='other'),
                           dict(profile=dict(profile, seed=1200)), dict(last=request['last_frame_sha256'])):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    ref.ingress(**{**test_args, **change})

    def test_legacy_fixture_and_wrong_table_are_not_a_match(self):
        with patch.object(fixture, 'REQ', ref.SGL_REQUEST):
            short = fixture.Offline().make_trace()
        with self.assertRaisesRegex(ValueError, 'sigma drift'):
            ref.reconcile(short, install_sha256=fixture.INSTALL, execution_sha256=fixture.EXEC)
        _, r = ref.reference()
        s = {k+'_f32le': v['f32le'] for k, v in r['native_tables'].items()}
        for key in s:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'sigma drift'):
                ref.compare_tables({**s, key: s[key][:-16] + '00'*8}, r)


# Shapes and integer identity only. No tensor library, device, or numerical model.
DEV = 'fixture:0'
F, H, B, I, L = 'float', 'half', 'bf16', 'int8', 'int64'


class Tensor:
    def __init__(self, shape, dtype=F, data=None, device=DEV):
        self.shape, self.dtype, self.data, self.device = shape, dtype, data, device
        self.ndim = len(shape)

    def numel(self): return math.prod(self.shape)
    def data_ptr(self): return id(self)
    def detach(self): return self
    def clone(self): return Tensor(self.shape, self.dtype, self.data.copy(), self.device)
    def cpu(self): return self
    def tolist(self): return self.data.copy()
    def is_contiguous(self): return True
    def is_floating_point(self): return self.dtype in (F, H, B)


class ABI:
    """Execute actual nested CPython call/return profiling, not a prebuilt event list."""
    def __init__(self, fault=''):
        self.fault = fault
        self.batch = NS(enable_spectrum=False, is_warmup=False)
        self._cache_dit_enabled = False
        self.seq_len, self.video_target_start, self.audio_target_start = obs.M, 700, 0
        self.training, self._resolved_attention_backend = False, NS(name='FA')
        self.final_layer = NS(_pdd_heads=None)
        self.blocks = []
        for _ in range(50):
            group = [NS(weight=Tensor((n, k), I), weight_scale=Tensor((n, 1)), tp_size=1, tp_rank=0,
                        bias=None, quant_method=NS(is_checkpoint_serialized=True, group_size=256))
                     for n, k in ref.PROJECTIONS.values()]
            self.blocks.append(NS(attn=NS(qkv_proj=group[0], out_proj=group[1]), mlp=NS(fc1=group[2], fc2=group[3])))
        self.batch.fixture = self
        for block in self.blocks:
            block.fixture = self
            for layer in (block.attn.qkv_proj, block.attn.out_proj, block.mlp.fc1, block.mlp.fc2):
                layer.quant_method.fixture = self
        self.drain_count = self.calls = 0
        gpu = NS(synchronize=self.drain, get_device_name=lambda _: fixture.RUNTIME['device'],
                 current_device=lambda: 0, device_count=lambda: 1, is_current_stream_capturing=lambda: False)
        self.t = NS(cuda=gpu, device=lambda _: DEV, __version__=fixture.RUNTIME['torch'],
                    float32=F, int8=I, bfloat16=B, int64=L, int32='i32')
        _, r = ref.reference()
        self.sigmas = [ref.c98.sgl._decode(r['native_tables'][k]['f32le']) for k in ('video', 'audio')]
        self.watched = {getattr(ABI, name).__code__: name for name in
                        ('stage', 'loop', 'plan', 'pack', 'runner', 'model', 'block', 'final',
                         'apply', 'op', 'cuda', 'update')}
        self.callers = (self.column.__code__, self.row.__code__)

    def drain(self, device):
        assert device == DEV and sys.getprofile() is None
        self.drain_count += 1
        if self.fault == 'async': raise RuntimeError('async error')

    def stage(self, batch):
        self.loop(self, self, DEV, Tensor((700, 96)), self.runner, *self.sigmas)

    def loop(self, model, positive, device, keyframe_cond_rows, model_forward, sigmas_video, sigmas_audio,
             audio_ref_rows=None, rollout_ctx=None, attn_metadata=None,
             imgvid_cond_noise_aug_for_inference=.999, audio_cond_noise_aug_for_inference=1.):
        plans = [positive.plan(1.-v, 1.-a, .999, 1.) for v, a in zip(sigmas_video[:-1], sigmas_audio[:-1])]
        for i, triple in enumerate(plans):
            if self.fault == 'skip' and i == 1: break
            fk = positive.pack(plans[1] if self.fault == 'wrongplan' else triple)
            v, a = model_forward(model, fk, i, self.batch)
            self.update(v, v, sigmas_video[i])
            if self.fault != 'no_audio': self.update(a, a, sigmas_audio[i])
        return Tensor((11900, 96)), Tensor((356, 32))

    def plan(self, t_video, t_audio, imgvid_cond_timestep, audio_ref_cond_timestep):
        v, a, img = map(ref.c98.sgl._f32, (t_video, t_audio, imgvid_cond_timestep))
        unique = sorted({v, a, img})
        slots = [unique.index(v)]*734 + [unique.index(img)]*700 + [unique.index(a)]*356 + [unique.index(v)]*11202
        if self.fault == 'inverse': slots[-1] = unique.index(img)
        tags = [1]*6 + [0]*352 + [1]*6 + [0]*352 + [1]*18 + [0]*700 + [2]*356 + [0]*11202
        combined = [3*i + tag for i, tag in zip(slots, tags)]
        if self.fault == 'bad_combined': combined[1434] += 1
        if self.fault == 'bad_tag': combined[358] -= 1
        return Tensor((len(unique),), data=unique), Tensor((obs.M,), L, slots), Tensor((obs.M,), L, combined)

    def pack(self, step_timesteps):
        u, i, b = step_timesteps
        return dict(unique_timesteps=u, inverse_indices=i, block_combined_indices=b, skip_mask_out_condition=True,
                    packed_seq_params={'cu_seqlens_q_host': (0, 12990, obs.M)}, x=Tensor((1, obs.M, 96)),
                    audio_x=Tensor((1, obs.M, 32)))

    def runner(self, model, call_kwargs, step_index, batch, attn_metadata=None, build_vsa_h3_step_metadata=None):
        if self.fault == 'cached': return Tensor((11200, 96)), Tensor((356, 32))
        return model.model(**call_kwargs)

    def model(self, **kwargs):
        for b in self.blocks:
            ABI.block(b, None if self.fault == 'wrong_block_map' else kwargs['block_combined_indices'])
        ABI.final(self.final_layer)
        return Tensor((11200, 96)), Tensor((356, 32))

    def final(self):
        return Tensor((obs.M, 96)), Tensor((obs.M, 32))

    def block(self, combined_indices, ulysses_active=False, ring_active=False, subblock_sparse_query_block_mask=None):
        f = self.fixture
        f.column(self.attn.qkv_proj)
        f.row(self.attn.out_proj)
        f.column(self.mlp.fc1)
        if f.fault != 'no_fc2': f.row(self.mlp.fc2)
        return Tensor((obs.M, 5376), B)

    def column(self, layer):
        ABI.apply(layer.quant_method, layer, Tensor((obs.M, layer.weight.shape[1]), B))

    def row(self, layer):
        ABI.apply(layer.quant_method, layer, Tensor((obs.M, layer.weight.shape[1]), B))

    def apply(self, layer, x, bias=None):
        f = self.fixture
        if f.fault == 'no_op': return x
        out = f.op(x, layer.weight, layer.weight_scale, bias, 2, f.fault != 'no_rotation', 256)
        if f.fault == 'extra_op': f.op(x, layer.weight, layer.weight_scale, bias, 2, True, 256)
        return Tensor(out.shape, B) if f.fault == 'substitute' else out

    def op(self, x, weight, weight_scale, bias, output_dtype_code, convrot, convrot_groupsize,
           input_act=None, input_act_weight=None, input_act_eps=0., residual=None, residual_scale=None,
           weight_tiled=False):
        if self.fault == 'no_cuda': return x
        return self.cuda(x, weight, weight_scale, bias, B, convrot, convrot_groupsize)

    def cuda(self, x, weight, weight_scale, bias, out_dtype, convrot, convrot_groupsize,
             input_act=None, input_act_weight=None, input_act_eps=0., residual=None, residual_scale=None):
        if self.fault == 'raise': raise RuntimeError('adapter failed')
        self.calls += 1
        x_qdata, x_scale = Tensor(x.shape, I), Tensor((obs.M, 1))
        used_cutlass = self.calls % 4 != 0
        shape = (obs.M, weight.shape[0])
        if not used_cutlass: out_int32 = Tensor(shape, 'i32')
        return Tensor(shape, out_dtype)

    def update(self, state, velocity, sigma_curr):
        if self.fault == 'update_raise': raise RuntimeError('update failed')


class Observe(unittest.TestCase):
    def run_case(self, f, mode='', permit=lambda: True):
        req, _ = ref.reference()
        self.output = None
        with patch.object(obs, '_bindings', return_value=(f.watched, f.callers)), patch.object(ref, 'ingress', return_value=req):
            with obs.observe_one_request(torch=f.t, batch=f.batch, observed_inputs=lambda batch: {}, authorized=permit,
                                        asset_sha256=obs.c98.sgl.DIT, install_sha256=fixture.INSTALL,
                                        execution_sha256=fixture.EXEC) as receipt:
                self.output = receipt
                if mode != 'missing': f.stage(f.batch)
                self.assertFalse(receipt)
                if mode == 'repeat': f.stage(f.batch)
                if mode == 'late': raise RuntimeError('caller failed')
        return receipt

    def tearDown(self):
        self.assertIsNone(sys.getprofile())

    def test_full_nested_fixture_only(self):
        f = ABI()
        result = self.run_case(f)
        self.assertEqual((f.drain_count, f.calls), (1, 10000))
        self.assertEqual(result['serialized_ck_returns'], f.calls)
        self.assertEqual(len(result['block_combined_i64le_sha256']), 50)
        self.assertNotEqual(result['block_combined_i64le_sha256'][0], result['block_combined_i64le_sha256'][1])
        self.assertEqual(result['adapter_routes_by_step'], ['KKKB'*50]*50)
        self.assertEqual((result['cutlass_returns'], result['cublas_returns']), (7500, 2500))
        self.assertEqual(result['c98_trace']['model_returns'], 50)
        self.assertEqual(result['c98_trace']['sampler_updates'], 50)
        self.assertIsNone(result['c123_generation_nfe'])
        self.assertIsNone(result['parity'])
        self.assertFalse(any(result[k] for k in ('benchmark_timing','kernel_launch_counts_proven','complete_av_proven','c104_complete')))
        for k in ('model_returns', 'kernel_launch_counts_proven'):
            trace = copy.deepcopy(result['c98_trace'])
            trace[k] = 1
            with self.assertRaises(ValueError):
                ref.reconcile(trace, install_sha256=fixture.INSTALL, execution_sha256=fixture.EXEC)
        with self.assertRaises(ValueError):
            ref.reconcile(result['c98_trace'], install_sha256=fixture.EXEC, execution_sha256=fixture.INSTALL)

    def reject(self, f, **kw):
        with self.assertRaises((ValueError, RuntimeError)):
            self.run_case(f, **kw)
        self.assertFalse(self.output)
        self.assertIsNone(sys.getprofile())

    def test_loss_of_observability(self):
        for fault in ('no_op','no_cuda','no_fc2','extra_op','substitute','no_rotation','skip','cached',
                      'wrongplan','no_audio','raise','update_raise','inverse','async','wrong_block_map',
                      'bad_combined','bad_tag'):
            with self.subTest(fault=fault): self.reject(ABI(fault))
        for mode in ('missing', 'repeat', 'late'):
            with self.subTest(mode=mode): self.reject(ABI(), mode=mode)

    def test_placement_and_provider_rejections(self):
        for fault in ('alias', 'shard', 'jit', 'cpu', 'scale', 'weight', 'warmup', 'cached', 'sigma', 'group'):
            f = ABI()
            q = f.blocks[0].attn.qkv_proj
            if fault == 'alias': f.blocks[1].attn.qkv_proj = q
            elif fault == 'shard': q.tp_size = 2
            elif fault == 'jit': q.quant_method.is_checkpoint_serialized = False
            elif fault == 'cpu': q.weight.device = 'cpu'
            elif fault == 'scale': q.weight_scale.dtype = B
            elif fault == 'weight': q.weight.dtype = H
            elif fault == 'warmup': f.batch.is_warmup = True
            elif fault == 'cached': f._cache_dit_enabled = True
            elif fault == 'sigma': f.sigmas[1][1] = f.sigmas[0][1]
            else: q.quant_method.group_size = 128
            with self.subTest(fault=fault): self.reject(f)
            self.assertEqual(f.calls, 0)

    def test_expiry_and_conflicting_profiler(self):
        f = ABI()
        self.reject(f, permit=lambda: False)
        self.assertEqual(f.calls, 0)
        self.reject(f, permit=lambda: f.calls < 200)
        self.assertEqual(f.calls, 200)
        original = lambda *args: None
        try:
            sys.setprofile(original)
            with self.assertRaisesRegex(ValueError, 'already instrumented'): self.run_case(ABI())
            self.assertIs(sys.getprofile(), original)
        finally:
            sys.setprofile(None)


if __name__ == '__main__':
    unittest.main()
