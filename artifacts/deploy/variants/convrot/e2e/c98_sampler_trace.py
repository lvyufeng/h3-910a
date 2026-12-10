"""C98 opt-in observational hook; no model loader, import-time hooks, or CLI.

Use only in a separately authorized private worker, for one native FL2VA
request. `authorized` and `observed_request` are supplied by that worker's
reviewed launch/ingress guard, not an environment flag, HTTP field, or this
module. See c98_sampler_trace.md for the worker/source/receipt boundaries.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import struct
import sys
import threading

if __package__:
    from . import sgl_schedule as sgl
else:
    import sgl_schedule as sgl

SGL_ROOT = 'sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3'
DIT_MODULE = 'sglang.multimodal_gen.runtime.models.dits.minimax_h3'
DIT_SOURCE = 'f7c0db68ebe4ae17cfe791a3421a28c9561a6ddcd915c6df359667106e091086'
MODEL_RELEASE = '4b53a35191437de05370da548e59aeabe2a5a09a'
LOOP = 'minimax_h3_denoise_loop'
ALGORITHM = 'sglang-native-rf-x0-euler-eta0-dual-clock-positive-fl2va'
SCHEMA = 'h3.c98_sgl_sampler_trace/v1'
_MODES = ('video', 'audio')
_ROLES = ('t_video', 't_audio', 'imgvid_cond_timestep', 'audio_ref_cond_timestep')
_DEPTH = tuple(range(50))
_BUCKET = dict(task='fl2va', width=800, height=448, frames=107, fps=24,
               anchor_indices=[0, -1], requested_steps=50, video_flow_shift=12.0,
               audio_flow_shift=3.0, imgvid_aug=0.999, audio_aug=1.0)


def _need(ok, why):
    if not ok:
        raise ValueError(why)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(value):
    return sgl._is_sha(value) and len(set(value)) > 1


def _canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                       allow_nan=False) + '\n').encode('ascii')


def request_sha256(request):
    """Bind the resolved bucket and actual first/last image-byte hashes, not URLs."""
    _need(type(request) is dict and set(request) == set(_BUCKET) | {
        'seed', 'prompt_sha256', 'first_frame_sha256', 'last_frame_sha256'
    }, 'wrong resolved request fields')
    _need(all(type(request[k]) is type(v) and request[k] == v for k, v in _BUCKET.items())
          and all(type(i) is int for i in request['anchor_indices']), 'not the C98 primary bucket')
    _need(type(request['seed']) is int and 0 <= request['seed'] < 2**63, 'bad seed')
    _need(all(_digest(request[k]) for k in ('prompt_sha256', 'first_frame_sha256', 'last_frame_sha256')),
          'missing prompt/anchor byte identity')
    return _sha(_canonical(request))


def _verify_files(root, pins):
    root = Path(root).resolve(strict=True)
    for name, digest in pins.items():
        path = root / name
        _need(_digest(digest) and path.resolve(strict=True) == path and path.is_file()
              and 0 < path.stat().st_size <= 2**20, 'missing/excess/symlink source: ' + name)
        _need(_sha(path.read_bytes()) == digest, 'source SHA mismatch: ' + name)
    return root


def _verify_module(mod, name):
    _need(mod.__name__ == name and sys.modules.get(name) is mod, 'not the loaded module: ' + name)
    path = Path(mod.__file__)
    _need(path.is_absolute() and path.resolve(strict=True) == path, 'source is not a regular local module path')
    return path


def _verify_function(fn, mod, path, name):
    target = inspect.unwrap(fn)
    _need(inspect.isfunction(target) and target.__name__ == name and target.__globals__ is vars(mod)
          and Path(target.__code__.co_filename).resolve(strict=True) == path, 'unexpected implementation: ' + name)
    return target


def _verify_sgl(stage, native):
    path = _verify_module(native, SGL_ROOT + '.denoise_loop')
    stage_path = _verify_module(stage, SGL_ROOT + '.stages.denoising')
    _need(path.name == 'denoise_loop.py' and stage_path == path.parent / 'stages/denoising.py', 'stage/loop roots differ')
    _verify_files(path.parent, sgl.PINS)
    loop = getattr(native, LOOP)
    _verify_function(loop, native, path, LOOP)
    names = inspect.signature(loop).parameters
    _need({'model', 'positive', 'sigmas_video', 'sigmas_audio', 'model_forward', 'on_step', 'device',
           'keyframe_cond_rows', 'imgvid_cond_noise_aug_for_inference',
           'audio_cond_noise_aug_for_inference'} <= names.keys(), 'changed or opaque native loop ABI')
    _need(loop is getattr(stage, LOOP), 'stage does not refer to the pinned native loop')
    return loop, path


def _native_objects(native, loop_path, model, branch):
    branch_type = type(branch)
    _need(branch_type.__module__ == native.__name__ and vars(native).get(branch_type.__name__) is branch_type,
          'not a pinned native FL2VA branch type')
    _verify_function(branch.forward_kwargs.__func__, native, loop_path, 'forward_kwargs')
    model_mod = sys.modules[DIT_MODULE]
    model_path = _verify_module(model_mod, DIT_MODULE)
    _need(type(model).__module__ == DIT_MODULE and model_path.name == 'minimax_h3.py', 'not the stock DiT type')
    _verify_files(model_path.parent, {model_path.name: DIT_SOURCE})
    _verify_function(model.forward.__func__, model_mod, model_path, 'forward')
    _need(not any(hasattr(m, '_orig_mod') or getattr(m, '_compiled_call_impl', None) is not None
                  for m in (model, model.final_layer, *model.blocks)), 'compiled/wrapped DiT not admitted')


def _permit(authorized):
    _need(callable(authorized) and authorized() is True, 'private worker/request lease or deadline not verified')


def _rtx4090(torch):
    _need(str(torch.__version__) == '2.14.1+cu130' and torch.cuda.device_count() == 1
          and torch.cuda.current_device() == 0 and torch.cuda.get_device_name(0) == 'NVIDIA GeForce RTX 4090',
          'requires the pinned CUDA runtime and exactly one visible RTX 4090')
    _need(not torch.cuda.is_current_stream_capturing(), 'CUDA graph capture is not admitted')


def _clock_words(values, code):
    _need(type(values) in (list, tuple) and 0 < len(values) <= 51
          and all(type(x) is float and math.isfinite(x) and 0.0 <= x <= 1.0 for x in values), 'bad clock values')
    return struct.pack('<' + code*len(values), *values).hex()


def _same_device(observed, expected):
    return observed == expected or (getattr(observed, 'type', None) == 'cuda' and observed.index is None
                                    and getattr(expected, 'type', None) == 'cuda' and expected.index == 0)


def _cuda_rows(value, device, widths):
    _need(isinstance(value, (tuple, list)) and len(value) == 2, 'not a coupled video/audio model return')
    for row, width in zip(value, widths):
        _need(row.device == device and row.ndim >= 2 and row.shape[-1] == width
              and row.numel() > 0 and row.is_floating_point(), 'missing on-device video/audio output')


def _observe_loop(loop, kw, *, torch, authorized, request_sha, requested_steps, run_device):
    """Internal capture mechanics. This returns no runtime provenance by itself."""
    model, branch, runner = (kw[k] for k in ('model', 'positive', 'model_forward'))
    _need(callable(runner) and all(kw.get(k) is None for k in (
        'rollout_ctx', 'pdd_plan', 'video_edit', 'audio_edit', 'audio_ref_rows', 'negative'
    )), 'rollout/PDD/edit/reference-audio/negative branch unsupported')
    _need(model.final_layer._pdd_heads is None and branch.video_target_start > 0
          and branch.audio_target_start == 0 and kw['keyframe_cond_rows'] is not None,
          'wrong branch, no keyframe anchors, or fused PDD heads')
    _need(_same_device(kw['device'], run_device), 'loop device differs from admitted device')
    sigmas = [kw[k] for k in ('sigmas_video', 'sigmas_audio')]
    sigma = sgl._document(*sigmas, request_sha, requested_steps)
    n = sigma['nominal_intervals']
    _need(1 <= n <= requested_steps <= 50, 'unbounded/non-regular denoise schedule')
    aug = [float(kw[k]) for k in ('imgvid_cond_noise_aug_for_inference', 'audio_cond_noise_aug_for_inference')]
    _need(aug == [_BUCKET['imgvid_aug'], _BUCKET['audio_aug']], 'condition augmentation differs from C98 request')
    _clock_words(aug, 'd')
    blocks = list(model.blocks)
    _need(len(blocks) == 50 and len(set(map(id, blocks))) == 50, 'need 50 distinct DiT blocks')
    branch_type = type(branch)
    original_method = branch_type.__dict__['forward_kwargs']
    branch_signature = inspect.signature(original_method)
    after = kw.get('on_step')
    records, updates = [], []
    pending = active = None

    def read_branch(instance, *args, **keys):
        nonlocal pending
        _need(instance is branch and pending is None and active is None and len(records) == len(updates) < n,
              'wrong, duplicate or out-of-order positive branch call')
        bound = branch_signature.bind(instance, *args, **keys)
        bound.apply_defaults()
        times = [bound.arguments[k] for k in _ROLES]
        _clock_words(times, 'd')
        fk = original_method(instance, *args, **keys)
        pending = (fk, times)
        return fk

    def forward(model_arg, fk, step):
        nonlocal pending, active
        _permit(authorized)
        _need(model_arg is model and pending is not None and fk is pending[0] and active is None
              and type(step) is int and step == len(records) == len(updates) < n, 'unexpected model runner call')
        frame = dict(index=step, branch_t=pending[1], model_pre=0, model_post=0, blocks=[], final=0)
        active, pending = frame, None
        try:
            output = runner(model_arg, fk, step)
            _cuda_rows(output, run_device, (96, 32))
            _need(frame['model_pre'] == frame['model_post'] == frame['final'] == 1
                  and tuple(frame['blocks']) == _DEPTH, 'unobserved/skipped/reordered real DiT forward')
            records.append(frame)
            return output
        finally:
            active = None

    def model_pre(m, args, kwargs):
        _need(active is not None and m is model and active['model_pre'] == 0 and not args,
              'unscoped/non-keyword or repeated model invocation')
        clocks = kwargs['unique_timesteps']
        _need(clocks.device == run_device and clocks.dtype == torch.float32 and clocks.ndim == 1
              and 1 <= clocks.numel() <= 4, 'unexpected DiT packed timestep tensor')
        # Preserve only the clock tensor (<=16 B/step), never activations. No host read here.
        active['model_t'] = clocks.detach().clone()
        active['model_pre'] += 1

    def model_post(m, _args, output):
        _need(active is not None and m is model and active['model_pre'] == 1 and active['final'] == 1
              and active['model_post'] == 0, 'unexpected model return')
        _cuda_rows(output, run_device, (96, 32))
        active['model_post'] += 1

    def block_return(i):
        def observe(m, _args, output):
            _need(active is not None and active['model_pre'] == 1 and active['final'] == 0
                  and len(active['blocks']) == i and m is blocks[i] and output is not None,
                  'unscoped/skipped/reordered/repeated block')
            active['blocks'].append(i)
        return observe

    def final_return(m, _args, output):
        _need(active is not None and m is model.final_layer and active['model_pre'] == 1
              and active['final'] == 0 and tuple(active['blocks']) == _DEPTH and output is not None,
              'missing or out-of-order final layer')
        active['final'] += 1

    def finished(step, video, audio):
        _need(active is None and pending is None and type(step) is int and step == len(updates) == len(records)-1,
              'step callback before returned DiT or duplicate callback')
        if after is not None:
            after(step, video, audio)
        updates.append(step)

    _permit(authorized)
    with ExitStack() as cleanup:
        branch_type.forward_kwargs = read_branch
        cleanup.callback(setattr, branch_type, 'forward_kwargs', original_method)
        cleanup.callback(model.register_forward_pre_hook(model_pre, with_kwargs=True).remove)
        cleanup.callback(model.register_forward_hook(model_post).remove)
        for i, block in enumerate(blocks):
            cleanup.callback(block.register_forward_hook(block_return(i)).remove)
        cleanup.callback(model.final_layer.register_forward_hook(final_return).remove)
        output = loop(**dict(kw, model_forward=forward, on_step=finished))
    _need(active is None and pending is None and n == len(records) == len(updates), 'incomplete denoise')
    _cuda_rows(output, run_device, (96, 32))
    _need(sgl._document(*sigmas, request_sha, requested_steps) == sigma, 'sigma list mutated during sampling')
    _permit(authorized)
    # All device-to-host clock reads are outside the denoise loop and the timed benchmark.
    torch.cuda.synchronize(run_device)
    for row in records:
        observed = row.pop('model_t').cpu().tolist()
        expected = [1.0-sigmas[0][row['index']], 1.0-sigmas[1][row['index']]]
        expected += [max(expected[0], aug[0]), max(expected[1], aug[1])]
        _need(_clock_words(row['branch_t'], 'd') == _clock_words(expected, 'd'), 'branch clocks do not match the pinned loop')
        # Bitwise verify membership; audio reference time is not an audio TARGET time.
        observed_words = {struct.pack('<f', x): x for x in observed}
        _need(observed == sorted(set(observed)) and len(observed_words) == len(observed), 'bad model timestep order')
        mat = [struct.pack('<f', x) for x in row['branch_t'][:3]]
        _need(set(mat) == observed_words.keys(), 'actual model timestep tensor differs from target/anchor clocks')
        row['target_t'] = [observed_words[key] for key in mat[:2]]
        row['model_t_f32le'] = _clock_words(observed, 'f')
    _permit(authorized)
    return output, sigma, aug, records


def _make_receipt(sigma, aug, records, *, runtime):
    n = len(records)
    legacy = dict(sigma, kind='native_loop_capture', effective_nfe=n, loop_calls=n, completed_steps=n,
                  dense_eager_caller_attestation=True, ordered_full_blocks=True,
                  dense_blocks_per_step=[50]*n, condition_anchor_t=aug,
                  torch_version=runtime['torch'], source_pins=dict(sgl.PINS))
    s = dict(video_steps=n, audio_steps=n, nfe=n)
    tables = dict(model_unique_t_f32le=[r['model_t_f32le'] for r in records])
    for i, mode in enumerate(_MODES):
        tables[mode+'_branch_t_f64le'] = _clock_words([r['branch_t'][i] for r in records], 'd')
        tables[mode+'_step_table_f32le'] = t = _clock_words([r['target_t'][i] for r in records], 'f')
        s[mode+'_step_table_sha256'] = _sha(bytes.fromhex(t))
        s[mode+'_sigma_sha256'] = _sha(bytes.fromhex(sigma[mode+'_f32le']))
    for i, name in enumerate(('image_anchor', 'audio_ref_role'), start=2):
        tables[name+'_branch_t_f64le'] = _clock_words([r['branch_t'][i] for r in records], 'd')
    # Canonical semantic sequence to compare across hosts; no IDs, timestamps or platform labels.
    s['forward_sequence_sha256'] = _sha(b'h3.c98.coupled-target-sequence/v1\0' + b''.join(
        struct.pack('<Iff', r['index'], *r['target_t']) for r in records))
    return dict(schema=SCHEMA, algorithm=ALGORITHM, runtime=runtime, legacy_schedule=legacy,
                clock_words=tables, acceptance_schedule_fields=s, model_returns=n, sampler_updates=n,
                kernel_launch_counts_proven=False, complete_av_proven=False, benchmark_timing=False)


def _decode_clocks(value, code, count):
    width = struct.calcsize(code)
    _need(type(value) is str and len(value) == 2*width*count
          and re.fullmatch('[0-9a-f]+', value), 'noncanonical or missing clock words')
    clocks = struct.unpack('<' + code*count, bytes.fromhex(value))
    _need(_clock_words(clocks, code) == value, 'bad clock words')
    return clocks


def validate_trace(trace, *, request_sha, install_receipt_sha256, execution_receipt_sha256):
    """Reconcile independently collected scalar evidence; not authentication."""
    _need(type(trace) is dict and trace.get('schema') == SCHEMA and trace.get('algorithm') == ALGORITHM
          and all(_digest(x) for x in (request_sha, install_receipt_sha256, execution_receipt_sha256)),
          'wrong/absent C98 trace or independent identity')
    runtime = dict(sglang='0.5.23', torch='2.14.1+cu130', device='NVIDIA GeForce RTX 4090',
                   dit_source_sha256=DIT_SOURCE, dit_release_revision=MODEL_RELEASE,
                   install_receipt_sha256=install_receipt_sha256, execution_receipt_sha256=execution_receipt_sha256)
    _need(trace.get('runtime') == runtime, 'wrong reference runtime')
    legacy = trace['legacy_schedule']
    _need(legacy['requested_steps'] == 50 and legacy['condition_anchor_t'] == [0.999, 1.0],
          'wrong resolved C98 profile')
    sigmas = sgl.parse_receipt(legacy, expected_request_sha256=request_sha)
    n = legacy['nominal_intervals']
    _need(1 <= n <= 50, 'too many inferred intervals')
    clk = trace['clock_words']
    roles = ('video', 'audio', 'image_anchor', 'audio_ref_role')
    series = [_decode_clocks(clk[k+'_branch_t_f64le'], 'd', n) for k in roles]
    model_series = clk['model_unique_t_f32le']
    _need(type(model_series) is list and len(model_series) == n, 'wrong actual model table length')
    records = []
    for i, values in enumerate(zip(*series)):
        t = [1.0-sigmas[k][i] for k in _MODES]
        expected = t + [max(t[0], 0.999), max(t[1], 1.0)]
        _need(_clock_words(values, 'd') == _clock_words(expected, 'd'), 'branch clock/interval drift')
        words = model_series[i]
        _need(type(words) is str and len(words) in (8, 16, 24), 'missing bounded model clocks')
        model_t = _decode_clocks(words, 'f', len(words)//8)
        target = struct.unpack('<ff', struct.pack('<ff', *values[:2]))
        model_expected = sorted(set(struct.unpack('<fff', struct.pack('<fff', *values[:3]))))
        _need(_clock_words(model_expected, 'f') == words and all(v in model_t for v in target),
              'model clocks differ from consumed branch clocks')
        records.append(dict(index=i, branch_t=values, target_t=target, model_t_f32le=words))
    sigma = sgl._document(*(sigmas[k] for k in _MODES), request_sha, 50)
    expected = _make_receipt(sigma, legacy['condition_anchor_t'], records, runtime=runtime)
    _need(_canonical(trace) == _canonical(expected), 'receipt count, hash, or scope mismatch')
    return dict(expected['legacy_schedule']), dict(expected['acceptance_schedule_fields'])


@contextmanager
def trace_one_request(stage, native, *, torch, authorized, observed_request, expected_request_sha256,
                      install_receipt_sha256, execution_receipt_sha256, asset_sha256):
    """Temporarily instrument only this process's pinned stage's loop alias.

    Enter *inside* the fresh single-request worker dispatch, with known batch
    provenance and a hard external deadline. Do not enter in a launcher parent,
    production process, shared batch worker, warmup, or against a forged host
    fixture. The caller owns all occupancy, weight and config verification.
    On exception/no call/multiple call, publish nothing. Do not retry a lost
    job. Returned dict is populated only after successful context exit.
    """
    _permit(authorized)
    _need(asset_sha256 == sgl.DIT and all(map(_digest, (expected_request_sha256, install_receipt_sha256,
                                                      execution_receipt_sha256))), 'unsealed execution or weight identity')
    _rtx4090(torch)
    loop, loop_path = _verify_sgl(stage, native)
    admission_thread = threading.get_ident()
    calls = 0
    saved = None
    published = {}

    def wrapped(**kwargs):
        nonlocal calls, saved
        calls += 1
        _need(calls == 1 and threading.get_ident() == admission_thread, 'multiple/cross-thread loop calls')
        _permit(authorized)
        _need(request_sha256(observed_request()) == expected_request_sha256, 'resolved/request asset SHA mismatch')
        b = inspect.signature(loop).bind(**kwargs)
        b.apply_defaults()
        _native_objects(native, loop_path, b.arguments['model'], b.arguments['positive'])
        output, sigma, aug, rows = _observe_loop(loop, b.arguments, torch=torch, authorized=authorized,
                                                request_sha=expected_request_sha256, requested_steps=50,
                                                run_device=torch.device('cuda:0'))
        saved = _make_receipt(sigma, aug, rows, runtime=dict(
            sglang='0.5.23', torch=str(torch.__version__), device='NVIDIA GeForce RTX 4090',
            dit_source_sha256=DIT_SOURCE, dit_release_revision=MODEL_RELEASE,
            install_receipt_sha256=install_receipt_sha256, execution_receipt_sha256=execution_receipt_sha256))
        return output

    setattr(stage, LOOP, wrapped)
    try:
        yield published
        _need(calls == 1 and saved is not None and getattr(stage, LOOP) is wrapped,
              'request skipped, failed, repeated or hook unexpectedly replaced')
        _permit(authorized)
    finally:
        setattr(stage, LOOP, loop)
    published.update(saved)


def read_diffusers_scheduler_setup(cls, *, torch, installed_source_sha256, authorized):
    """Optional *scheduler setup only* on an already staged private runtime.

    Call the original local installed 0.42.0 `MiniMaxH3Scheduler` twice on CPU.
    This function imports/loads no model, makes no device call, and never emits
    a 4090, sampler update, effective NFE, elapsed, or NPU computation claim.
    """
    _permit(authorized)
    module = sys.modules['diffusers.schedulers.scheduling_minimax_h3']
    path = _verify_module(module, 'diffusers.schedulers.scheduling_minimax_h3')
    _need(getattr(sys.modules['diffusers'], '__version__', None) == '0.42.0'
          and cls is module.MiniMaxH3Scheduler and path.name == 'scheduling_minimax_h3.py', 'not installed Diffusers 0.42.0 H3 scheduler')
    _verify_files(path.parent, {path.name: installed_source_sha256})
    _verify_function(cls.set_timesteps, module, path, 'set_timesteps')
    streams = {}
    for mode, shift in zip(_MODES, (12.0, 3.0)):
        _permit(authorized)
        scheduler = cls(shift=shift)
        scheduler.set_timesteps(num_inference_steps=50, device='cpu')
        v, t = scheduler.sigmas, scheduler.timesteps
        _need(all(x.ndim == 1 and x.dtype == torch.float32 and x.device.type == 'cpu' for x in (v, t)),
              'scheduler did not return CPU FP32 scalars')
        sigmas, times = v.tolist(), t.tolist()
        _need(2 <= len(sigmas) <= 51 and len(times) == len(sigmas)-1, 'scheduler ABI/count drift')
        sw = sgl._encode(sigmas).hex()
        tw = _clock_words(times, 'f')
        _need(tw == _clock_words([1.0-s for s in sigmas[:-1]], 'f'), 'unexpected Diffusers timestep/curve convention')
        streams[mode] = dict(shift=shift, sigma_f32le=sw, timestep_f32le=tw, configured_intervals=len(times))
    _permit(authorized)
    return dict(schema='h3.c98.diffusers_scheduler_setup_only/v1', device='cpu', diffusers='0.42.0',
                scheduler_source_sha256=installed_source_sha256, torch=str(torch.__version__), requested_steps=50,
                model_loaded=False, model_call_observed=False, complete_av_proven=False, effective_nfe=None,
                streams=streams)
