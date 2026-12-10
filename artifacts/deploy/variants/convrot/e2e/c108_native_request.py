"""C108 vLLM-Omni native setup/first-pack witnesses, never an inference launcher.

No import-time device/runtime work. Only the next separately authorized private
worker calls these functions. Full input tensors stay in its process; only
bounded metadata, hashes and scheduler scalars are returned. No C104/C98 bypass.
"""
from __future__ import annotations

import ast
from contextlib import ExitStack
from hashlib import sha256
import inspect
import json
import math
import os
from pathlib import Path
import re
import socket
import struct
import sys
import threading

MOD = 'vllm_omni.diffusion.models.minimax_h3'
R437 = Path('/home/h3-variants-437-copied-runtime/omni/vllm_omni/diffusion/models/minimax_h3')
PINS = {
    'pipeline_minimax_h3.py': 'f4be02f3aa3ee273a02bff491931fdf84a1acf4ee50051bd9d3106434514d473',
    'time_request.py': 'c20569799afd74c984e6a323a12c0a587dc6c70d84d375770c81cdccb503de9e',
    'denoise_loop.py': '9009d843a5097f2193d3b1aeb36a679e7ec51d88e655d791738a576a910cd0ea',
}
PACKED_TOKENS_ARCHIVE_SHA = '20994e723054071e34acc41398e9d1636c226802e49894ac9162f5a808feb06f'
C31_LEDGER = '4ab7307186e5cd7032a8d0bbb41e4bd44d5ca0b8c54d5863045f37741640b4af'
C31_PROMPT = ('a red fox running through a snowy pine forest at sunrise, cinematic wide shot, '
              'gentle camera dolly, natural light')
C31_IMAGES = {
    'first': 'b9c48c56738f24b8983a8ec0cc3fb9bb752ddc2aa83844192e37fc17015df478',
    'last': '7cbd7719bdbef445382a6dee1be6cd47b44ba29df9bd36fa7bec0dc08f0042ff',
}
PROFILE = dict(task='fl2va', width=800, height=448, frames=107, fps=24, seed=20261210,
               requested_steps=50, video_shift=12.0, audio_shift=3.0)
NOISE_ARGS = ('seed', 'latent_t', 'latent_h', 'latent_w', 'audio_t')
CLOCK_ARGS = ('t_video', 't_audio', 'imgvid_cond_timestep', 'audio_ref_cond_timestep')
MAX_PROOF_BYTES = 32 << 20
BOUNDARY = 'minimax_h3_denoise_loop'
WIDTHS = {'video': 96, 'audio': 32}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def _sha(data):
    return sha256(data).hexdigest()


def _digest(x):
    return type(x) is str and re.fullmatch('[a-f0-9]{64}', x) is not None and len(set(x)) > 1


def _json(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def _bind_request(obs, request_pin):
    template = {**PROFILE, 'prompt_sha256': _sha(C31_PROMPT.encode()),
                'input_files_sha256': C31_IMAGES, 'historical_client_ledger_sha256': C31_LEDGER,
                'anchor_indices': [0, -1]}
    need(type(obs) is dict and _json(obs) == _json(template) and _digest(request_pin)
         and _sha(_json(template)) == request_pin, 'not the prereviewed original C31 input identity')


def _permit(auth):
    need(callable(auth) and auth() is True, 'missing private case/lease and deadline')


def _host(torch):
    need(socket.gethostname() == 'ascend58' and torch is sys.modules.get('torch')
         and str(torch.__version__) == '2.10.0+cpu'
         and os.environ.get('HF_HUB_OFFLINE') == os.environ.get('TRANSFORMERS_OFFLINE') == '1',
         'requires the offline ts-58 staged torch runtime')
    need(sys.byteorder == 'little', 'unsupported torch word endianness')


def _file(root, name, expected):
    need(_digest(expected) and Path(name).name == name, 'missing independently reviewed source pin')
    file = root/name
    need(file.is_file() and file.resolve(strict=True) == file and 0 < file.stat().st_size <= 2**20,
         'noncanonical or unbounded native source: '+name)
    data = file.read_bytes()
    need(_sha(data) == expected, 'native source SHA-256 mismatch: '+name)
    return file, data


def _audit_paths(root, packed_tokens_pin, *, full):
    root = Path(root)
    need(root == root.resolve(strict=True) and root.is_absolute() and root.name == 'minimax_h3', 'noncanonical R437 source root')
    keys = tuple(PINS) if full else ('pipeline_minimax_h3.py', 'time_request.py')
    pins = {k: PINS[k] for k in keys}
    pins['packed_tokens.py'] = packed_tokens_pin  # archive does NOT prove this dependency's installed hash
    files = {k: _file(root, k, h) for k, h in pins.items()}
    return pins, files


def _module(name, file):
    modname = MOD+'.'+name
    mod = sys.modules.get(modname)
    need(mod is not None and mod.__name__ == modname and Path(mod.__file__) == file,
         'load the approved already-staged module: '+name)
    return mod


def _fn(fn, mod, file, name):
    base = inspect.unwrap(fn)
    need(inspect.isfunction(base) and base.__name__ == name and base.__globals__ is vars(mod)
         and Path(base.__code__.co_filename) == file, 'wrong original callable: '+name)
    return fn


def _bound(fn, args, kwargs):
    args = inspect.signature(fn).bind(*args, **kwargs)
    args.apply_defaults()
    return args.arguments


def _one_type_method(raw, class_name, method):
    classes = [n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == class_name]
    need(len(classes) == 1, 'missing pinned class '+class_name)
    methods = [n for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name == method]
    need(len(methods) == 1, 'missing pinned method '+method)
    return methods[0]


def _noise_body(path, raw, torch, patchify):
    """Load only the original CPU method definition, not the pipeline module."""
    d = _one_type_method(raw, 'MiniMaxH3Pipeline', '_initial_noise')
    use = lambda name: any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load) for n in ast.walk(d))
    calls = {ast.unparse(n.func) for n in ast.walk(d) if isinstance(n, ast.Call)}
    need(not d.decorator_list and not use('self') and calls == {
        'torch.Generator', "torch.Generator(device='cpu').manual_seed", 'torch.randn', 'minimax_h3_patchify_video_latent'
    }, 'archived CPU RNG method is not the exact supported no-model ABI')
    body = ast.Module(body=[ast.parse('from __future__ import annotations').body[0], d], type_ignores=[])
    ns = dict(torch=torch, minimax_h3_patchify_video_latent=patchify)
    exec(compile(ast.fix_missing_locations(body), str(path), 'exec'), ns)
    fn = ns['_initial_noise']
    need(tuple(inspect.signature(fn).parameters) == ('self', *NOISE_ARGS), 'native RNG parameter drift')
    return fn


def _fp_words(values, code='f'):
    need(type(values) in (list, tuple) and 0 < len(values) <= 51
         and all(type(v) is float and math.isfinite(v) and 0 <= v <= 1 for v in values), 'bad native clock values')
    return struct.pack('<'+code*len(values), *values).hex()


def _sigmas(seq):
    words = _fp_words(seq)
    need(2 <= len(seq) <= 51 and seq[0] == 1.0 and seq[-1] == 0.0
         and all(a > b for a, b in zip(seq, seq[1:]))
         and tuple(seq) == struct.unpack('<'+'f'*len(seq), bytes.fromhex(words)),
         'noncanonical FP32 native sigma ladder')
    return dict(boundaries=len(seq), intervals=len(seq)-1, f32le=words, sha256=_sha(bytes.fromhex(words)))


def _metadata(torch, x, *, dtype=None, shape=None, place=None):
    need(isinstance(x, torch.Tensor) and x.numel() > 0
         and x.numel()*x.element_size() <= MAX_PROOF_BYTES, 'unexpected/unbounded tensor')
    need((dtype is None or x.dtype == dtype) and (shape is None or tuple(x.shape) == shape)
         and (place is None or x.device.type == place), 'unexpected native dtype/shape/device')
    cpu = x.detach().cpu().contiguous()
    if x.is_floating_point():
        need(bool(cpu.isfinite().all()), 'nonfinite native input')
    b = cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    return dict(shape=list(x.shape), dtype=str(x.dtype), device=str(x.device), bytes=len(b), words_sha256=_sha(b))


def _native_geometry(time):
    planner = time.MINIMAX_H3_SHAPE_PLANNER
    d = dict(seed=PROFILE['seed'], latent_t=planner.video_latent_t(PROFILE['frames']), latent_h=28,
             latent_w=50, audio_t=planner.audio_latent_t(PROFILE['frames']/PROFILE['fps']))
    need(all(type(v) is int for v in d.values()) and tuple(d[k] for k in NOISE_ARGS[1:]) == (32, 28, 50, 178),
         'live native shape planner did not resolve the C31 bucket')
    return d


def _capture_noise(torch, run_original, patch_record, geometry):
    # Validate the actual CPU words returned by the original function. Do not draw them again.
    v, a = run_original()
    need(set(patch_record) == {'video_before_patch', 'video_after_patch'}, 'CPU video draw not witnessed')
    vf = _metadata(torch, v, dtype=torch.float32, shape=(11200,96), place='cpu')
    af = _metadata(torch, a, dtype=torch.float32, shape=(356,32), place='cpu')
    need(vf == patch_record['video_after_patch'] and geometry['seed'] == PROFILE['seed'],
         'wrong native raw-to-packed noise return')
    return (v,a), dict(patch_record, positional_seed_and_dims=dict(geometry), audio_noise=af)


def _patch_observer(torch, original, seen, auth):
    def patch(*args, **kwargs):
        _permit(auth)
        need(not seen and len(args) == 1 and kwargs == {'patch_size': (1,2,2)}, 'unexpected native patchify ABI/draw count')
        seen['video_before_patch'] = _metadata(torch, args[0], dtype=torch.float32, shape=(1,24,32,28,50), place='cpu')
        result = original(*args, **kwargs)
        seen['video_after_patch'] = _metadata(torch, result, dtype=torch.float32, shape=(11200,96), place='cpu')
        return result
    return patch


def _base(scope, request_pin, sources):
    return dict(schema='h3.c108.omni_local_native_inputs/v1', scope=scope, request_sha256=request_pin,
                native_sources=sources, model_forward_calls=0, sampler_updates=0, effective_nfe=None,
                full_clip=False, cuda_compared=False, matching_reference_claim=False, production_admitted=False)


def observe_host_setup(torch, *, observed_request, request_pin, packed_tokens_pin, authorized):
    """Exact originals invoked for C31-shaped inputs, not a dispatched request.

    Already-imported private R437 time/packed-token modules and independently
    reviewed packed-token file SHA required. No torch_npu, model or I/O of weights.
    The result intentionally does not claim clocks passed to a branch/model.
    """
    _permit(authorized)
    _host(torch)
    _bind_request(observed_request, request_pin)
    pins, files = _audit_paths(R437, packed_tokens_pin, full=False)
    tf, _ = files['time_request.py']
    pf, _ = files['packed_tokens.py']
    time, packed = _module('time_request', tf), _module('packed_tokens', pf)
    schedule = _fn(time.minimax_h3_time_shift_sigmas, time, tf, 'minimax_h3_time_shift_sigmas')
    patch = _fn(packed.minimax_h3_patchify_video_latent, packed, pf, 'minimax_h3_patchify_video_latent')
    seen = {}
    method = _noise_body(*files['pipeline_minimax_h3.py'], torch, _patch_observer(torch, patch, seen, authorized))
    geo = _native_geometry(time)
    with torch.device('cpu'), torch.inference_mode():
        _permit(authorized)
        v = _sigmas(schedule(num_steps=PROFILE['requested_steps'], shift_scale=PROFILE['video_shift'], base_schedule=None))
        _permit(authorized)
        a = _sigmas(schedule(num_steps=PROFILE['requested_steps'], shift_scale=PROFILE['audio_shift'], base_schedule=None))
        _, noise = _capture_noise(torch, lambda: method(None, **geo), seen, geo)
    _permit(authorized)
    need(v['boundaries'] == a['boundaries'], 'native streams have different ladder lengths')
    return dict(_base('executed_original_cpu_setup_callables_only', request_pin, pins), torch=str(torch.__version__),
                tables={'video':v,'audio':a}, noise=noise, original_request_dispatched=False,
                original_native_anchor_pack=False, model_loaded_here=False, first_role_clocks=None)


def _override(stack, owner, attr, fn, *, temporary=False):
    previous = getattr(owner, attr)
    if temporary:
        need(attr not in vars(owner), 'live instance already overridden: '+attr)
    setattr(owner, attr, fn)
    if temporary:
        stack.callback(delattr, owner, attr)
    else:
        stack.callback(setattr, owner, attr, previous)


def _observe_first_pack(torch, pipe, pipe_mod, loop_mod, time_mod, packed_mod, batch, *, authorized, ingress_check):
    """Private mechanics (offline fixtures unit-test this seam). No model forward."""
    class FirstPackReached(BaseException):
        pass

    thread = threading.get_ident()
    original_noise = pipe._initial_noise
    original_build = pipe._build_denoise_inputs
    original_loop = getattr(pipe_mod, BOUNDARY)
    original_init = loop_mod.minimax_h3_prepare_denoise_rows
    branch_type = loop_mod.MiniMaxH3DenoiseBranch
    original_branch = branch_type.forward_kwargs
    original_patch = packed_mod.minimax_h3_patchify_video_latent
    original_schedule = time_mod.minimax_h3_time_shift_sigmas
    geo = _native_geometry(time_mod)
    seen, noise, ladders, init, ready = {}, {}, {}, {}, {}
    state = {'building':False, 'rng':False, 'loop':False}

    def ok():
        _permit(authorized)
        need(threading.get_ident() == thread, 'not the admitted worker request thread')

    def patch(*args, **keys):
        # Other native call sites, e.g. VAE/conditioning, retain the original call.
        if not state['rng']:
            return original_patch(*args, **keys)
        return _patch_observer(torch, original_patch, seen, authorized)(*args, **keys)

    def noise_call(*args, **kwargs):
        ok()
        b = _bound(original_noise,args,kwargs)
        need(state['building'] and not state['rng'] and not noise and b == geo,
             'native RNG called outside the one C31 prepare or with different seed/geometry')
        state['rng'] = True
        try:
            result, proof = _capture_noise(torch, lambda: original_noise(*args,**kwargs), seen, geo)
            noise.update(proof)
            return result
        finally:
            state['rng'] = False

    def schedule_call(*args, **kwargs):
        ok()
        facts = _bound(original_schedule,args,kwargs)
        shift = facts['shift_scale']
        mode = {12.0:'video', 3.0:'audio'}.get(shift)
        need(state['building'] and mode is not None and mode not in ladders
             and facts['num_steps'] == PROFILE['requested_steps'] and facts.get('base_schedule') is None,
             'native custom/PDD/incorrect scheduler path')
        result = original_schedule(*args,**kwargs)
        ladders[mode] = _sigmas(result)
        return result

    def build(*args, **kwargs):
        ok()
        ingress_check()
        b = _bound(original_build,args,kwargs)
        need(not state['building'] and not init and not noise
             and all(b[k] == want for k,want in dict(geo, task='fl2va', num_frames=107, num_steps=50,
                                                    video_shift=12.0, audio_shift=3.0).items())
             and all(b.get(k) is None for k in ('base_schedule','audio_condition','locked_audio_rows','ref_blocks',
                                                'video_edit_clean_rows','audio_edit_clean_rows','pdd_plan')),
             'not a plain original C31 FL2VA build')
        need(tuple(b['keyframe_frame_indices']) in ((0,-1),(0,106)), 'wrong actual first/last ordering')
        text = b['text_embeddings']
        need(text.ndim == 2 and 0 < text.shape[0] <= 4096 and text.shape[1] == 5120,
             'native branch requires raw Qwen rows (not C94 refined words)')
        init.update(raw_text=_metadata(torch,text,dtype=torch.float16),
                    input_tags=_metadata(torch,b['text_tags'],dtype=torch.int64,shape=(text.shape[0],)),
                    clean_visual=_metadata(torch,b['visual_condition'],dtype=torch.float32,shape=(700,96)))
        state['building'] = True
        try:
            z = original_build(*args,**kwargs)
        finally:
            state['building'] = False
        need(noise and set(ladders)=={'video','audio'} and all(_sigmas(z['sigmas_'+m])==ladders[m] for m in ladders)
             and all(z.get(k) is None for k in ('pdd_plan','audio_anchor','audio_edit','video_edit')),
             'unwitnessed packed builder schedule, edits, or no original noise')
        init['augmented_visual'] = _metadata(torch,z['cond_anchor'],dtype=torch.float32,shape=(700,96))
        init['video_before_pin'] = _metadata(torch,z['video_rows'],dtype=torch.float32,shape=(11900,96))
        init['audio_before_pin'] = _metadata(torch,z['audio_rows'],dtype=torch.float32,shape=(356,32))
        init['bound_branch'] = z['branch']
        return z

    def native_loop(*args, **kwargs):
        ok()
        b = _bound(original_loop,args,kwargs)
        need(not state['loop'] and b['positive'] is init['bound_branch']
             and all(_sigmas(b['sigmas_'+m]) == ladders[m] for m in ladders)
             and all(b.get(k) is None for k in ('audio_ref_rows','video_edit','audio_edit','pdd_plan')),
             'loop did not consume the observed original schedule/branch')
        state['loop'] = True
        return original_loop(*args,**kwargs)

    def pin(*args, **kwargs):
        ok()
        b = _bound(original_init,args,kwargs)
        need(state['loop'] and 'pinned_video' not in init and b['positive'] is init['bound_branch'], 'wrong/native init slot')
        answer = original_init(*args,**kwargs)
        need(type(answer) is tuple and len(answer)==4 and answer[3] is None,
             'unexpected R437 initial rows ABI')
        init['pinned_video'] = _metadata(torch,answer[0],dtype=torch.float32,shape=(11900,96),place='npu')
        init['pinned_audio'] = _metadata(torch,answer[1],dtype=torch.float32,shape=(356,32),place='npu')
        need(_metadata(torch,answer[2],dtype=torch.float32,shape=(700,96))['words_sha256']
             == init['augmented_visual']['words_sha256'], 'loop pinned different visual condition bytes')
        return answer

    def branch_call(branch, *args, **kwargs):
        ok()
        need(state['loop'] and 'pinned_video' in init and branch is init['bound_branch'] and not ready,
             'unscoped or repeated positive preparation')
        b = _bound(original_branch,(branch,*args),kwargs)
        need(b.get('video_target_timesteps') is None and b.get('audio_target_timesteps') is None,
             'unadmitted per-row clock override')
        for key,k in (('video_rows','pinned_video'),('audio_rows','pinned_audio')):
            need(_metadata(torch,b[key])==init[k], 'first pack consumes different initialization')
        role_times = tuple(b[k] for k in CLOCK_ARGS)
        fk = original_branch(branch,*args,**kwargs)
        x = fk['unique_timesteps']
        ts = x.detach().cpu().tolist()
        expect = sorted(set(struct.unpack('<fff',struct.pack('<fff',*role_times[:3]))))
        need(_fp_words(ts) == _fp_words(expect) and x.dtype == torch.float32, 'packed native clock words differ')
        ready.update(first_role_names=list(CLOCK_ARGS), first_role_clock_f64le=_fp_words(role_times,'d'),
                     packed_unique_clock_f32le=_fp_words(ts),
                     inverse_indices=_metadata(torch,fk['inverse_indices'],dtype=torch.int64),
                     packed_video_input=_metadata(torch,fk['x'],dtype=torch.float32),
                     packed_audio_input=_metadata(torch,fk['audio_x'],dtype=torch.float32),
                     packed_tags=_metadata(torch,fk['token_tags'],dtype=torch.int64),
                     native_positions=_metadata(torch,fk['img_position_ids']))
        # We never return from the branch call into the denoiser, even on success.
        raise FirstPackReached()

    def reject(*unused):
        raise ValueError('would call DiT before observer stop; no trace')

    with ExitStack() as stack:
        _override(stack,pipe,'_initial_noise',noise_call,temporary=True)
        _override(stack,pipe,'_build_denoise_inputs',build,temporary=True)
        _override(stack,pipe_mod,'minimax_h3_patchify_video_latent',patch)
        _override(stack,pipe_mod,'minimax_h3_time_shift_sigmas',schedule_call)
        _override(stack,pipe_mod,BOUNDARY,native_loop)
        _override(stack,loop_mod,'minimax_h3_prepare_denoise_rows',pin)
        _override(stack,branch_type,'forward_kwargs',branch_call)
        stack.callback(pipe.transformer.register_forward_pre_hook(reject).remove)
        try:
            pipe.forward(batch)
        except FirstPackReached:
            need(ready and state['loop'], 'unexpected/partial observer stop')
        else:
            raise ValueError('request never reached native first-pack stop')
    ok()
    # The first pack is diagnostic only. No raw tensor, PyTorch object or PNG leaves this scope.
    init.pop('bound_branch')
    return dict(tables=ladders, noise=noise, initialization=init, first_pack=ready)


def observe_private_request(torch, pipeline, batch, *, observed_ingress, request_pin, packed_tokens_pin,
                            execution_pin, authorized):
    """Run direct original request in the private thread; stop before first DiT.

    Requires the *separately admitted* native single-process NPU pipeline with
    matching original modules, ingress and live local encoders. Never call via a
    live HTTP worker or launch its old TP8 case to use this single-rank observer.
    """
    _permit(authorized)
    _host(torch)
    need(_digest(execution_pin) and callable(observed_ingress), 'missing reviewed execution/ingress witness')
    def check_ingress():
        _bind_request(observed_ingress(batch),request_pin)
    check_ingress()
    pins, files = _audit_paths(R437, packed_tokens_pin, full=True)
    pm,lm,tm,km = (_module(x.removesuffix('.py'),files[x][0]) for x in
                   ('pipeline_minimax_h3.py','denoise_loop.py','time_request.py','packed_tokens.py'))
    need(type(pipeline) is pm.MiniMaxH3Pipeline and pipeline.partition=='fl2va'
         and pipeline.load_text_encoder is pipeline.load_vae_encoder is True and not getattr(pipeline.od_config,'step_execution',False)
         and all(getattr(pipeline,k,None) is None for k in ('_fasth3','_fasth3_checkpoint')),
         'not the admitted full-request native pipeline with local encoders')
    device = pipeline.device
    need(device == torch.device('npu:0') and torch.npu.device_count()==1
         and torch.npu.current_device()==0 and torch.npu.get_device_name(0)=='Ascend910A'
         and not torch.distributed.is_initialized() and torch.is_inference_mode_enabled(),
         'single private NPU prep process required; not C31 TP8 replay')
    pp = files['pipeline_minimax_h3.py'][0]
    lp = files['denoise_loop.py'][0]
    for name in ('forward','_prepare_request_inputs','_resolve_sigma_positions','_build_denoise_inputs','_initial_noise','diffuse'):
        _fn(getattr(pipeline,name).__func__,pm,pp,name)
        need(name not in vars(pipeline), 'pipeline method already overridden: '+name)
    for mod,key in ((lm,BOUNDARY),(tm,'minimax_h3_time_shift_sigmas'),(km,'minimax_h3_patchify_video_latent')):
        _fn(getattr(mod,key),mod,Path(mod.__file__),key)
        need(getattr(pm,key) is getattr(mod,key), 'native pipeline did not bind the admitted original: '+key)
    _fn(lm.minimax_h3_prepare_denoise_rows,lm,lp,'minimax_h3_prepare_denoise_rows')
    _fn(lm.MiniMaxH3DenoiseBranch.forward_kwargs,lm,lp,'forward_kwargs')
    facts = _observe_first_pack(torch,pipeline,pm,lm,tm,km,batch,authorized=authorized,ingress_check=check_ingress)
    return dict(_base('original_r437_local_preparation_stopped_before_first_dit',request_pin,pins),
                **facts, execution_receipt_sha256=execution_pin, torch=str(torch.__version__),
                original_request_dispatched=True, original_native_anchor_pack=True,
                model_loaded_here=False, first_dit_not_entered=True)
