"""C130: corrected single-request 4090 observation path. Offline source and tests only.

C125 stays immutable (c125_observer.py, SHA 7dad14fdae28e25a308d5d44729b0dfa20d0affa7278a14f2e3bcabed6c497e9).
Source review against SGLang 297e54fd105e974cdf401e5b4d20253a22c16f90 found three admission gaps in C125.
C130 closes them and reuses C125's tensor/site/row-audit helpers unchanged:

1. gpu_worker.py:575-624 -- the request must arrive through GPUWorker.execute_forward's single-request
   branch (len(batch) == 1, batch[0] is the observed Req, return_req and defer_finalize False) and must
   not carry extra['server_internal_prewarm'].
2. stages/denoising.py:327-343 with pipelines_core/stages/denoising.py:311-316 -- the loop model must be
   the stage's own transformer and transformer_2 must be None.
3. denoise_loop.py:529-560,630-649 -- the sampler update must be the native
   _minimax_h3_update_target_rows_ called with the loop's own target tensors, and the sigma_t /
   sigma_ratio / one_minus_sigma_ratio float32 words are recomputed here from the pinned sigma tables.

With ``witness=True`` the same single request also records the independent C104 input tensor
witnesses as digests only (no tensor is persisted or forwarded): presentation ids/tags from the
text stage, clean keyframe rows from the batch extras, pure noise rows / noised anchors / refined
BF16 text / packed layout from the loop entry, and the live first-block input of step 0. This
module grants no launch authority, installs no override, and must never be timed or scored.
"""
from collections import Counter
from contextlib import contextmanager
import dis
from importlib import import_module
from importlib.metadata import version
import os
import struct
import sys
import threading

if __package__:
    from . import c125_observer as c125, c125_reference as ref
else:
    import c125_observer as c125, c125_reference as ref

c98, need = ref.c98, ref.need
M, PRESENTATION_TAGS, PINS = c125.M, c125.PRESENTATION_TAGS, c125.PINS
_tensor, _sites, _triple, _read_step = c125._tensor, c125._sites, c125._triple, c125._read_step
WORKER = 'sglang.multimodal_gen.runtime.managers.gpu_worker'
WORKER_PIN = '30d6a6846e6bf7322310474e67acca3226fa4248013cc303704e8012ee2d89ee'
STAGE_BASE = 'sglang.multimodal_gen.runtime.pipelines_core.stages.denoising'
STAGE_BASE_PIN = '7616ec9ce0ff19c4a63107694785aaab8a2c258e7d18ba3ef3e07de1e2f00879'
SCHEMA = 'h3.c130.untimed_sgl_observation/v1'
TEXT_STAGE = c98.SGL_ROOT + '.stages.text_encoding'
TEXT_STAGE_PIN = 'c1be177fd2e8c0d696392585a2d434d2955d1347fafac7c3bc7d8883e8914ab6'
CONSTANTS = c98.SGL_ROOT + '.constants'
CONSTANTS_PIN = '0b7978209dfad236d642f16ac1b2f6fd40a880d235e28e8a4568734818f5facd'
KEYFRAME_ROWS_KEY = 'minimax_h3_keyframe_cond_rows'
WITNESS_KEYS = frozenset({
    'input_ids_sha256', 'presentation_tags_sha256', 'image_token_counts', 'text_len',
    'clean_cond_sha256', 'clean_first_sha256', 'clean_last_sha256', 'semantic_frame_indices',
    'pixel_frame_indices', 'frame_count', 'video_sha256', 'audio_sha256', 'anchor_sha256',
    'refined_bf16_words_sha256', 'fp32_position_sha256', 'img_pos_sha256', 'audio_pos_sha256',
    'update_mask_sha256', 'target_video_pos_sha256', 'packed_tags_clamped_sha256', 'pad_rows',
    'live_front_bf16_words_sha256'})
# role, target shape, full row shape, loop locals for state / velocity / scratch
UPDATE_ROLES = (('video', (11200, 96), (11900, 96), 'video_target', 'mv_video_t', 'video_denoised_scratch'),
                ('audio', (356, 32), (356, 32), 'audio_target', 'mv_audio_t', 'audio_denoised_scratch'))


def _f32(v):
    return struct.unpack('<f', struct.pack('<f', v))[0]


def _is_fp32_midpoint(d):
    """True when a double is exactly halfway between two consecutive float32 values (25 significant bits)."""
    n, m = float(d).as_integer_ratio()
    if n == 0 or m & (m - 1):
        return False
    while n % 2 == 0:
        n //= 2
    return n.bit_length() == 25


def _f32_div(a, b):
    """Correctly rounded float32 quotient of two float32 operands.

    Both operands carry at most 24 significant bits, so an exact float32 midpoint is unreachable: a
    terminating quotient is an odd 24-bit dyadic and a non-terminating one is never a midpoint.
    Rounding the double quotient to float32 is therefore bit-identical to torch's float32 division.
    The guard keeps that argument honest if any other operand is ever passed.
    """
    q = _f32(a) / _f32(b)
    need(not _is_fp32_midpoint(q), 'ambiguous float32 division rounding')
    return _f32(q)


def expected_update_scalars(table, idx):
    """denoise_loop.py:532-558 arithmetic for one step, as float32 values."""
    s_curr, s_next = table[idx], table[idx + 1]
    step_t = _f32(1.0 - s_curr)
    sigma_t = _f32(1.0 - step_t)
    ratio = _f32_div(s_next, s_curr)
    return sigma_t, ratio, _f32(1.0 - ratio)


def _local(locals_, name):
    need(name in locals_, 'missing native local: ' + name)
    return locals_[name]


def _attr(obj, name):
    need(hasattr(obj, name), 'missing native attribute: ' + name)
    return getattr(obj, name)


def _sha_tensor(x):
    """Digest of a CPU tensor's little-endian bytes; the tensor itself never leaves the worker."""
    return ref.digest(x.detach().to('cpu').contiguous().numpy().tobytes())


def _sha_bf16_words(torch, x):
    """Digest of BF16 words as signed int16, the convention of the 910A lane's word_store."""
    cpu = x.detach().to('cpu').contiguous()
    need(cpu.dtype == torch.bfloat16,
         'witness requires a BF16 tensor, observed ' + str(cpu.dtype))
    return ref.digest(cpu.view(torch.int16).numpy().tobytes())


def _witness_text(locals_):
    pos_ids, pos_tags = _local(locals_, 'pos_ids'), _local(locals_, 'pos_tags')
    counts = _local(locals_, 'image_token_counts')
    need(isinstance(counts, (list, tuple)) and len(counts) == 2
         and all(type(c) is int and c > 0 for c in counts), 'unexpected image token counts')
    return dict(input_ids_sha256=_sha_tensor(pos_ids), presentation_tags_sha256=_sha_tensor(pos_tags),
                image_token_counts=list(counts), text_len=int(pos_ids.shape[0]))


def _witness_stage(batch):
    extra = getattr(batch, 'extra', None)
    need(isinstance(extra, dict) and KEYFRAME_ROWS_KEY in extra, 'missing keyframe condition rows')
    payload = extra[KEYFRAME_ROWS_KEY]
    frames = _local(payload, 'keyframes')
    need(isinstance(frames, (list, tuple)) and len(frames) == 2, 'expected two encoded keyframes')
    return dict(clean_cond_sha256=_sha_tensor(_local(payload, 'rows')),
                clean_first_sha256=_sha_tensor(_local(frames[0], 'rows')),
                clean_last_sha256=_sha_tensor(_local(frames[1], 'rows')),
                semantic_frame_indices=list(_local(payload, 'semantic_frame_indices')),
                pixel_frame_indices=list(_local(payload, 'pixel_frame_indices')),
                frame_count=int(_local(payload, 'frame_count')))


def _witness_loop(torch, kw, branch, text_len):
    img_pos, audio_pos = _attr(branch, 'img_pos'), _attr(branch, 'audio_pos')
    tags = _attr(branch, 'block_token_tags')
    static = _attr(branch, 'static_kwargs')
    video_slice, audio_slice = _attr(branch, 'video_target_slice'), _attr(branch, 'audio_target_slice')
    pad_rows = int(tags.shape[0]) - text_len - int(img_pos.shape[0]) - int(audio_pos.shape[0])
    need(pad_rows >= 0, 'inconsistent packed rows')
    return dict(video_sha256=_sha_tensor(kw['initial_video_rows'][video_slice]),
                audio_sha256=_sha_tensor(kw['initial_audio_rows'][audio_slice]),
                anchor_sha256=_sha_tensor(kw['keyframe_cond_rows']),
                refined_bf16_words_sha256=_sha_bf16_words(torch, _local(static, 'prompt_embeds')),
                fp32_position_sha256=_sha_tensor(_local(static, 'img_position_ids')[0]),
                img_pos_sha256=_sha_tensor(img_pos), audio_pos_sha256=_sha_tensor(audio_pos),
                update_mask_sha256=_sha_tensor(_attr(branch, 'update_mask')),
                target_video_pos_sha256=_sha_tensor(img_pos[_attr(branch, 'video_target_start'):]),
                packed_tags_clamped_sha256=_sha_tensor(tags), pad_rows=pad_rows)


def _update_words(update, table, idx):
    expected = expected_update_scalars(table, idx)
    got = tuple(float(_local(update, k)) for k in ('sigma_t', 'sigma_ratio', 'one_minus_sigma_ratio'))
    need(all(struct.pack('<f', g) == struct.pack('<f', e) for g, e in zip(got, expected)),
         'native update scalars differ from the pinned sigma arithmetic')
    return struct.pack('<fff', *got).hex()


def _bindings(t, witness=False):
    """Resolve code objects from the pinned local modules, importing the pinned ones explicitly."""
    need(sys.implementation.name == 'cpython' and sys.byteorder == 'little' and sys.modules['torch'] is t
         and os.environ.get('HF_HUB_OFFLINE') == os.environ.get('TRANSFORMERS_OFFLINE') == '1'
         and version('sglang') == '0.5.23' and version('comfy-kitchen') == '0.2.42', 'wrong offline worker')
    c98._rtx4090(t)
    worker = import_module(WORKER)
    base = import_module(STAGE_BASE)
    native = import_module(c98.SGL_ROOT + '.denoise_loop')
    stage = import_module(c98.SGL_ROOT + '.stages.denoising')
    root = c98._verify_module(native, c98.SGL_ROOT + '.denoise_loop').parent
    need(c98._verify_module(stage, c98.SGL_ROOT + '.stages.denoising') == root / 'stages/denoising.py',
         'different stage root')
    c98._verify_files(root, {**c98.sgl.PINS,
                             'packed_sequence.py': '4d45b2a3c463c507052fcdc23ed06e47ebf181b29a7f9be4cace66ef84a4afe7'})
    for name, pin in PINS.items():
        p = c98._verify_module(sys.modules[name], name)
        c98._verify_files(p.parent, {p.name: pin})
    wpath = c98._verify_module(worker, WORKER)
    c98._verify_files(wpath.parent, {wpath.name: WORKER_PIN})
    bpath = c98._verify_module(base, STAGE_BASE)
    c98._verify_files(bpath.parent, {bpath.name: STAGE_BASE_PIN})
    branch, sink = native.MiniMaxH3DenoiseBranch, stage.MiniMaxH3DenoisingStage
    need(issubclass(sink, base.DenoisingStage), 'unexpected stage base')
    functions = {}
    if witness:
        text_stage = import_module(TEXT_STAGE)
        tpath = c98._verify_module(text_stage, TEXT_STAGE)
        c98._verify_files(tpath.parent, {tpath.name: TEXT_STAGE_PIN})
        consts = import_module(CONSTANTS)
        cpath = c98._verify_module(consts, CONSTANTS)
        c98._verify_files(cpath.parent, {cpath.name: CONSTANTS_PIN})
        need(consts.MINIMAX_H3_KEYFRAME_COND_ROWS_EXTRA_KEY == KEYFRAME_ROWS_KEY, 'keyframe extra key drift')
        functions['text'] = (text_stage, text_stage.MiniMaxH3TextEncodingStage._encode_fl2va_keyframes)
    dit, ck, linear = (sys.modules[n] for n in (c98.DIT_MODULE, c125.CK, c125.LINEAR))
    op = sys.modules[c125.OP]._op_int8_linear
    need(op._opoverload is t.ops.comfy_kitchen.int8_linear.default and ck._MAX_ROWS_PER_CALL == 0,
         'unverified CK registration or split rows')
    functions.update({
        'worker': (worker, worker.GPUWorker.execute_forward),
        'worker_common': (worker, worker.GPUWorker._execute_forward_common),
        'stage': (stage, sink._run_full_loop),
        'loop': (native, native.minimax_h3_denoise_loop),
        'plan': (native, branch._expand_step_timesteps),
        'pack': (native, branch.forward_kwargs),
        'runner': (stage, sink._forward_dit),
        'model': (dit, dit.MiniMaxH3DiTModel.forward),
        'block': (dit, dit.MiniMaxH3DiTBlock.forward),
        'final': (dit, dit.MiniMaxH3FinalLayer.forward),
        'apply': (ck, ck.ConvRotInt8ComfyKitchenLinearMethod.apply),
        'op': (sys.modules[c125.OP], op._init_fn),
        'cuda': (sys.modules[c125.CUDA], sys.modules[c125.CUDA].int8_linear),
        'update': (native, native._minimax_h3_update_target_rows_),
    })

    def code(mod, fn):
        return c98._verify_function(fn, mod, c98._verify_module(mod, mod.__name__), fn.__name__).__code__

    watched = {code(*pair): tag for tag, pair in functions.items()}
    need(len(watched) == len(functions), 'aliased observation sites')
    callers = tuple(code(linear, cls.forward) for cls in (linear.ColumnParallelLinear, linear.RowParallelLinear))
    return watched, callers


@contextmanager
def _profile(watched, events):
    """Match one exact nested sequence on this thread. Never overwrite a profiler."""
    owner = threading.get_ident()
    need(sys.getprofile() is None and sys.gettrace() is None, 'worker already instrumented')
    expected = next(events)
    stack = []

    def callback(frame, event, value):
        nonlocal expected
        if event not in ('call', 'return'):
            return
        tag = watched.get(frame.f_code)
        if tag is None:
            return
        if event == 'call':
            stack.append(id(frame))
        else:
            # CPython also emits return(None) on exception unwind. Do not count it.
            if dis.opname[frame.f_code.co_code[frame.f_lasti]] not in ('RETURN_VALUE', 'RETURN_CONST'):
                sys.setprofile(None)
                return
            need(stack and stack.pop() == id(frame), 'unbalanced monitored frame')
        kind = ('+' if event == 'call' else '-') + tag
        need(kind == expected, f'expected {expected}, observed {kind}')
        # Parent code and a snapshot of its locals; the frame object itself is never retained.
        parent = frame.f_back
        expected = events.send((frame.f_locals, value,
                                None if parent is None else parent.f_code,
                                None if parent is None else parent.f_locals))

    try:
        sys.setprofile(callback)
        yield
        need(threading.get_ident() == owner and sys.getprofile() is callback and expected == 'END'
             and not stack, 'missing, incomplete or displaced request observation')
    finally:
        sys.setprofile(None)
        events.close()


def _projection(t, dev, layer, nk, caller):
    """One serialized linear -> registered custom-op body -> selected CUDA adapter."""
    n, k = nk
    a, _, parent, _ = yield '+apply'
    need(parent is caller and a['layer'] is layer and a['self'] is layer.quant_method
         and a['self'].is_checkpoint_serialized is True and a['self'].group_size == 256
         and a['bias'] is None, 'wrong layer, caller or serialized group')
    _tensor(a['x'], dev, t.bfloat16, (M, k))
    w = _tensor(layer.weight, dev, t.int8, (n, k))
    scale = _tensor(layer.weight_scale, dev, t.float32, (n, 1))
    for tag in ('op', 'cuda'):
        args, _, _, _ = yield '+' + tag
        x = _tensor(args['x'], dev, t.bfloat16, (M, k))
        need(args['x'].is_contiguous() and _tensor(args['weight'], dev, t.int8, (n, k)) == w
             and _tensor(args['weight_scale'], dev, t.float32, (n, 1)) == scale
             and args['bias'] is None and args['convrot'] is True and args['convrot_groupsize'] == 256
             and args['input_act_eps'] == 0. and all(args[v] is None for v in
                 ('input_act', 'input_act_weight', 'residual', 'residual_scale')), 'wrong CK operands or mode')
        if tag == 'op':
            need(args['output_dtype_code'] == 2 and args['weight_tiled'] is False, 'unexpected op mode')
            op_x = x
        else:
            need(args['out_dtype'] == t.bfloat16 and x == op_x, 'wrong CUDA input or mode')
    cuda, result, _, _ = yield '-cuda'
    _tensor(cuda['x_qdata'], dev, t.int8, (M, k))
    need(cuda['x_scale'].device == dev and cuda['x_scale'].dtype == t.float32
         and cuda['x_scale'].numel() == M, 'missing per-row dynamic scales')
    need(type(cuda['used_cutlass']) is bool, 'unknown CUDA return path')
    route = 'cutlass' if cuda['used_cutlass'] else 'cublas'
    if route == 'cublas':
        _tensor(cuda['out_int32'], dev, t.int32, (M, n))
    ptr = _tensor(result, dev, t.bfloat16, (M, n))
    for tag in ('op', 'apply'):
        _, output, _, _ = yield '-' + tag
        need(_tensor(output, dev, t.bfloat16, (M, n)) == ptr, 'substituted CK return')
    return route


def _one_step(t, dev, idx, model, layers, blocks, branch, stage, batch, plan, callers, results, tables, auth,
              loop_code, scalars, witness=None):
    c98._permit(auth)
    c98._rtx4090(t)
    a, _, _, _ = yield '+pack'
    roles, triple, tuple_id = plan
    need(a['self'] is branch and id(a['step_timesteps']) == tuple_id
         and tuple(map(id, a['step_timesteps'])) == triple, 'wrong precomputed step or branch')
    _, fk, _, _ = yield '-pack'
    need(_triple(fk) == triple, 'plan changed during packing')
    runner, _, _, _ = yield '+runner'
    need(runner['self'] is stage and runner['model'] is model and runner['batch'] is batch
         and runner['call_kwargs'] is fk and type(runner['step_index']) is int and runner['step_index'] == idx
         and runner['attn_metadata'] is runner['build_vsa_h3_step_metadata'] is None, 'wrong runner/step')
    args, _, _, _ = yield '+model'
    kw = args['kwargs']
    need(args['self'] is model and _triple(kw) == triple and kw['skip_mask_out_condition'] is True
         and kw['packed_seq_params']['cu_seqlens_q_host'] == (0, 12990, M)
         and 'subblock_sparse_query_block_mask' not in kw, 'wrong packed payload')
    _tensor(kw['x'], dev, t.float32, (1, M, 96))
    _tensor(kw['audio_x'], dev, t.float32, (1, M, 32))
    u, inv = kw['unique_timesteps'], kw['inverse_indices']
    need(1 <= u.numel() <= 3, 'wrong number of actual timesteps')
    _tensor(u, dev, t.float32, (u.numel(),))
    _tensor(inv, dev, t.int64, (M,))
    combined = kw['block_combined_indices']
    _tensor(combined, dev, t.int64, (M,))
    # Only clock and routing metadata persist. No activation or weight archive.
    clocks, indices, routing = (x.detach().clone() for x in (u, inv, combined))
    routes = []
    for position, (block, group) in enumerate(zip(blocks, layers)):
        b, _, _, _ = yield '+block'
        need(b['self'] is block and b['combined_indices'] is combined and not b['ulysses_active']
             and not b['ring_active'] and b['subblock_sparse_query_block_mask'] is None,
             'wrong block, routing map or parallel/sparse path')
        if witness is not None and idx == 0 and position == 0:
            front = _local(b, 'x')
            _tensor(front, dev, t.bfloat16, (M, 5376))
            need('live_front_bf16_words_sha256' not in witness, 'duplicate live front witness')
            witness['live_front_bf16_words_sha256'] = _sha_bf16_words(t, front[:M - 2])
        for j, (layer, nk) in enumerate(zip(group, ref.PROJECTIONS.values())):
            route = yield from _projection(t, dev, layer, nk, callers[j % 2])
            routes.append('K' if route == 'cutlass' else 'B')
        _, hidden, _, _ = yield '-block'
        _tensor(hidden, dev, t.bfloat16, (M, 5376))
        del hidden, b
    f, _, _, _ = yield '+final'
    need(f['self'] is model.final_layer, 'unexpected final layer')
    _, heads, _, _ = yield '-final'
    c98._cuda_rows(heads, dev, (96, 32))
    del f, heads
    _, output, _, _ = yield '-model'
    c98._cuda_rows(output, dev, (96, 32))
    _, returned, _, _ = yield '-runner'
    need(returned is output and tuple(output[0].shape) == (11200, 96) and tuple(output[1].shape) == (356, 32),
         'wrong AV velocity handoff')
    del output, returned
    for role, shape, rows_shape, target, velocity, scratch in UPDATE_ROLES:
        update, _, parent, plocals = yield '+update'
        need(parent is loop_code, 'update outside the native loop')
        _tensor(_local(plocals, role + '_rows'), dev, t.float32, rows_shape)
        state = _tensor(_local(update, 'state'), dev, t.float32, shape)
        vel = _tensor(_local(update, 'velocity'), dev, t.float32, shape)
        scr = _tensor(_local(update, 'denoised_scratch'), dev, t.float32, shape)
        need(len({state, vel, scr}) == 3, 'aliased update operands')
        need(_local(update, 'state') is _local(plocals, target)
             and _local(update, 'velocity') is _local(plocals, velocity)
             and _local(update, 'denoised_scratch') is _local(plocals, scratch),
             'update operands are not the native loop targets')
        need(_local(update, 'sigma_curr') == tables[role][idx], 'wrong current sigma')
        scalars.append((role, _update_words(update, tables[role], idx)))
        _, finished, _, _ = yield '-update'
        need(finished is None, 'non-native update return')
    results.append((roles, clocks, indices, routing, ''.join(routes)))


def _request(t, batch, callers, r, results, auth, loop_code, witness=None):
    w, _, _, _ = yield '+worker'
    worker = w['self']
    need(type(_local(w, 'batch')) is list and len(w['batch']) == 1 and w['batch'][0] is batch
         and _local(w, 'return_req') is False and _local(w, 'defer_finalize') is False,
         'not the GPUWorker single-request branch')
    extra = getattr(batch, 'extra', None)
    need(isinstance(extra, dict) and not extra.get('server_internal_prewarm'), 'internal prewarm request')
    wc, _, _, _ = yield '+worker_common'
    need(wc['self'] is worker and _local(wc, 'req') is batch and _local(wc, 'return_req') is False
         and _local(wc, 'defer_finalize') is False and _local(wc, 'log_reqs') == [batch],
         'wrong worker request binding')
    if witness is not None:
        yield '+text'
        # The presentation ids/tags are locals assigned inside the stage: read them on return.
        text, _, _, _ = yield '-text'
        witness.update(_witness_text(text))
    scope, _, _, _ = yield '+stage'
    stage = scope['self']
    need(scope['batch'] is batch and batch.is_warmup is False and not batch.enable_spectrum,
         'warmup/wrong batch/cache')
    need(getattr(stage, 'transformer_2', None) is None, 'second transformer present')
    if witness is not None:
        witness.update(_witness_stage(scope['batch']))
    kw, _, _, _ = yield '+loop'
    model, branch = kw['model'], kw['positive']
    need(model is getattr(stage.transformer, 'model', stage.transformer),
         'loop model is not the stage transformer')
    if witness is not None:
        witness.update(_witness_loop(t, kw, branch, witness['text_len']))
    dev = t.device('cuda:0')
    need(not stage._cache_dit_enabled and c98._same_device(kw['device'], dev) and branch.seq_len == M
         and branch.video_target_start == 700 and branch.audio_target_start == 0
         and tuple(kw['keyframe_cond_rows'].shape) == (700, 96) and kw['audio_ref_rows'] is None
         and kw['rollout_ctx'] is kw['attn_metadata'] is None and callable(kw['model_forward'])
         and kw['imgvid_cond_noise_aug_for_inference'] == .999 and kw['audio_cond_noise_aug_for_inference'] == 1.,
         'non-dense or unexpected FL2VA configuration')
    blocks, layers = _sites(model)
    tables = {k: kw['sigmas_' + k] for k in ('video', 'audio')}

    def schedule():
        return c98.sgl._document(tables['video'], tables['audio'], ref.SGL_REQUEST, 50)

    results['sigma'] = schedule()
    ref.compare_tables(results['sigma'], r)
    # This ABI builds every triple first. A planned triple is never an NFE.
    plans = []
    for _index in range(results['sigma']['nominal_intervals']):
        a, _, _, _ = yield '+plan'
        need(a['self'] is branch, 'wrong planning branch')
        roles = [a[k] for k in c98._ROLES]
        c98._clock_words(roles, 'd')
        _, triple, _, _ = yield '-plan'
        need(type(triple) is tuple and len(triple) == 3, 'wrong time tuple')
        plans.append((roles, tuple(map(id, triple)), id(triple)))
    for i, plan in enumerate(plans):
        yield from _one_step(t, dev, i, model, layers, blocks, branch, stage, batch, plan, callers,
                             results['steps'], tables, auth, loop_code, results['scalars'], witness)
    _, media, _, _ = yield '-loop'
    c98._cuda_rows(media, dev, (96, 32))
    need(results['sigma'] == schedule(), 'mutated native sigma')
    yield '-stage'
    yield '-worker_common'
    yield '-worker'
    yield 'END'


def _evidence(results, r, runtime, witness=None):
    rows, maps, routing, routes = zip(*(_read_step(i, s, r) for i, s in enumerate(results['steps'])))
    trace = c98._make_receipt(results['sigma'], [.999, 1.], rows, runtime=runtime)
    fields = ref.reconcile(trace, install_sha256=runtime['install_receipt_sha256'],
                           execution_sha256=runtime['execution_receipt_sha256'])
    counts = Counter(''.join(routes))
    need(len(routes) == fields['nfe'] and sum(counts.values()) == 200 * len(rows),
         'incomplete projection coverage')
    scalars = results['scalars']
    need([role for role, _ in scalars] == ['video', 'audio'] * len(rows), 'incomplete native update coverage')
    words = b''.join(bytes.fromhex(w) for _, w in scalars)
    need(len(words) == 24 * len(rows), 'unexpected update scalar payload')
    if witness is None:
        captured, payload = False, None
    else:
        need(set(witness) == WITNESS_KEYS, 'incomplete or unexpected input witness')
        captured, payload = True, dict(witness)
    return dict(schema=SCHEMA, c98_trace=trace, c123_sha256=ref.C123,
                source_pins=dict(PINS, **{WORKER: WORKER_PIN, STAGE_BASE: STAGE_BASE_PIN}),
                projection_order=list(ref.PROJECTIONS), inverse_i64le_sha256=list(maps),
                block_combined_i64le_sha256=list(routing), presentation_tags_sha256=PRESENTATION_TAGS,
                adapter_routes_by_step=list(routes), cutlass_returns=counts['K'], cublas_returns=counts['B'],
                serialized_ck_returns=sum(counts.values()),
                worker_binding=dict(requests=1, return_req=False, defer_finalize=False,
                                    internal_prewarm=False, grouped=False,
                                    model_is_stage_transformer=True, transformer_2=None),
                update_scalars_f32le=words.hex(), update_scalars_sha256=ref.digest(words),
                update_operand_identity=dict(state_is_loop_target=True, velocity_is_loop_target=True,
                                             scratch_distinct=True),
                input_witnesses_captured=captured, input_witnesses=payload, c123_generation_nfe=None,
                kernel_launch_counts_proven=False, c104_complete=False, benchmark_timing=False,
                complete_av_proven=False, parity=None)


@contextmanager
def observe_one_request(*, torch, batch, authorized, observed_inputs, asset_sha256, install_sha256,
                        execution_sha256, witness=False):
    """Wrap GPUWorker.execute_forward([batch]) once. Nothing published on failure, omission or retry.

    `observed_inputs(batch)` must return kwargs for ref.ingress from actual dispatch and pre-transform
    byte witnesses. The two independent receipts, actual loaded file SHA, admission and external
    deadline must be established by the caller.
    """
    c98._permit(authorized)
    need(asset_sha256 == c98.sgl.DIT and c98._digest(install_sha256) and c98._digest(execution_sha256)
         and install_sha256 != execution_sha256, 'unbound install, execution or asset')
    req, r = ref.reference()
    need(ref.ingress(**observed_inputs(batch)) == req, 'wrong dispatched inputs')
    watched, callers = _bindings(torch, witness)
    loop_codes = [code for code, tag in watched.items() if tag == 'loop']
    need(len(loop_codes) == 1, 'ambiguous loop binding')
    c98._permit(authorized)
    results, published = {'steps': [], 'scalars': []}, {}
    witness_out = {} if witness else None
    with _profile(watched, _request(torch, batch, callers, r, results, authorized, loop_codes[0],
                                    witness_out)):
        yield published
    c98._permit(authorized)
    torch.cuda.synchronize(torch.device('cuda:0'))
    runtime = dict(sglang='0.5.23', torch=str(torch.__version__), device=torch.cuda.get_device_name(0),
                   dit_source_sha256=c98.DIT_SOURCE, dit_release_revision=c98.MODEL_RELEASE,
                   install_receipt_sha256=install_sha256, execution_receipt_sha256=execution_sha256)
    receipt = _evidence(results, r, runtime, witness_out)
    c98._permit(authorized)
    published.update(receipt)
