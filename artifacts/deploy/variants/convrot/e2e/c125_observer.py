"""One private eager SGLang 0.5.23 request, diagnostic only. Not a launcher.

Observe actual Python calls and successful returns, not function names in logs.
Never replace the loop, a model, the operator, or its CUDA implementation. The
owner of the private worker must separately prove scope/lease, inputs, one-device
isolation, loaded artifacts and effective flags; this module grants no authority.
"""
from collections import Counter
from contextlib import contextmanager
import dis
from importlib.metadata import version
import os
import struct
import sys
import threading

if __package__:
    from . import c125_reference as ref
else:
    import c125_reference as ref

c98, need = ref.c98, ref.need
M = 12992
# Initial C47 presentation tag digest, also checked by C55 and the encoder lane.
PRESENTATION_TAGS = '531108c31479259d96027d49aa98fb4ef94ec7965ba48f292a025c9421958216'
CK = 'sglang.multimodal_gen.runtime.layers.quantization.convrot_int8_comfy_kitchen'
LINEAR = 'sglang.multimodal_gen.runtime.layers.linear'
CONFIG = 'sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_int8_config'
OP = 'comfy_kitchen.backends.eager.quantization'
CUDA = 'comfy_kitchen.backends.cuda'
PINS = {
    CK: '9c299c8a593ab8d5d82effa2c0ad0096ab189ed8956253c1faba53d2256e24f1',
    CONFIG: '6d1d319cd4a46c6b62893b28301f1d8f7d310d4467ca2d5101b50b828797de7f',
    LINEAR: '73a0f61c620e96eefc8cb04a893abcb766c33db3b465415f6992b14648e3f694',
    OP: 'a5956ce9708c0a91a5da95e91c6d2206d95f97fad5834a2dbc06cb24c0a6ea0b',
    CUDA: 'd4cb1f927496ca92fe1a88a98e35d67246f9a9a9c2b571b966779af381279909',
    c98.DIT_MODULE: c98.DIT_SOURCE,
}


def _bindings(t):
    """Resolve code objects from *already loaded* local modules, no new model imports."""
    need(sys.implementation.name == 'cpython' and sys.byteorder == 'little' and sys.modules['torch'] is t
         and os.environ.get('HF_HUB_OFFLINE') == os.environ.get('TRANSFORMERS_OFFLINE') == '1'
         and version('sglang') == '0.5.23' and version('comfy-kitchen') == '0.2.42', 'wrong offline worker')
    c98._rtx4090(t)
    native = sys.modules[c98.SGL_ROOT + '.denoise_loop']
    stage = sys.modules[c98.SGL_ROOT + '.stages.denoising']
    root = c98._verify_module(native, c98.SGL_ROOT + '.denoise_loop').parent
    need(c98._verify_module(stage, c98.SGL_ROOT + '.stages.denoising') == root/'stages/denoising.py',
         'different stage root')
    c98._verify_files(root, {**c98.sgl.PINS,
                            'packed_sequence.py': '4d45b2a3c463c507052fcdc23ed06e47ebf181b29a7f9be4cace66ef84a4afe7'})
    for name, pin in PINS.items():
        p = c98._verify_module(sys.modules[name], name)
        c98._verify_files(p.parent, {p.name: pin})
    dit, ck, linear = (sys.modules[n] for n in (c98.DIT_MODULE, CK, LINEAR))
    op = sys.modules[OP]._op_int8_linear
    need(op._opoverload is t.ops.comfy_kitchen.int8_linear.default and ck._MAX_ROWS_PER_CALL == 0,
         'unverified CK registration or split rows')
    branch, sink = native.MiniMaxH3DenoiseBranch, stage.MiniMaxH3DenoisingStage
    functions = {
        'stage': (stage, sink._run_full_loop), 'loop': (native, native.minimax_h3_denoise_loop),
        'plan': (native, branch._expand_step_timesteps), 'pack': (native, branch.forward_kwargs),
        'runner': (stage, sink._forward_dit), 'model': (dit, dit.MiniMaxH3DiTModel.forward),
        'block': (dit, dit.MiniMaxH3DiTBlock.forward), 'final': (dit, dit.MiniMaxH3FinalLayer.forward),
        'apply': (ck, ck.ConvRotInt8ComfyKitchenLinearMethod.apply),
        'op': (sys.modules[OP], op._init_fn), 'cuda': (sys.modules[CUDA], sys.modules[CUDA].int8_linear),
        'update': (native, native._minimax_h3_update_target_rows_),
    }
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
            # CPython also emits return(None) on exception unwind. Do not
            # count it, even for in-place sampler updates whose return is None.
            if dis.opname[frame.f_code.co_code[frame.f_lasti]] not in ('RETURN_VALUE', 'RETURN_CONST'):
                sys.setprofile(None)
                return
            need(stack and stack.pop() == id(frame), 'unbalanced monitored frame')
        kind = ('+' if event == 'call' else '-') + tag
        need(kind == expected, f'expected {expected}, observed {kind}')
        expected = events.send((frame.f_locals, value, frame.f_back.f_code))

    try:
        sys.setprofile(callback)
        yield
        need(threading.get_ident() == owner and sys.getprofile() is callback and expected == 'END'
             and not stack, 'missing, incomplete or displaced request observation')
    finally:
        sys.setprofile(None)
        events.close()


def _tensor(x, device, dtype, shape):
    need(x.device == device and x.dtype == dtype and tuple(x.shape) == shape and x.data_ptr() != 0,
         'wrong device/dtype/shape or missing storage: ' + str(shape))
    return x.data_ptr()


def _sites(model):
    blocks = tuple(model.blocks)
    need(len(blocks) == len(set(map(id, blocks))) == 50 and model.final_layer._pdd_heads is None
         and model._resolved_attention_backend.name == 'FA' and not model.training, 'wrong DiT, PDD or non-FA')
    layers = [[b.attn.qkv_proj, b.attn.out_proj, b.mlp.fc1, b.mlp.fc2] for b in blocks]
    flat = [layer for group in layers for layer in group]
    need(len(set(map(id, flat))) == 200 and all(l.tp_size == 1 and l.tp_rank == 0 and l.bias is None for l in flat),
         'aliased, sharded or biased projection')
    need(not any(hasattr(m, '_orig_mod') or getattr(m, '_compiled_call_impl', None) is not None
                 for m in (model, model.final_layer, *blocks, *flat)), 'compiled/wrapped DiT')
    return blocks, layers


def _projection(t, dev, layer, nk, caller):
    """One serialized linear -> registered custom-op body -> selected CUDA adapter."""
    n, k = nk
    a, _, parent = yield '+apply'
    need(parent is caller and a['layer'] is layer and a['self'] is layer.quant_method
         and a['self'].is_checkpoint_serialized is True and a['self'].group_size == 256
         and a['bias'] is None, 'wrong layer, caller or serialized group')
    _tensor(a['x'], dev, t.bfloat16, (M, k))
    w = _tensor(layer.weight, dev, t.int8, (n, k))
    scale = _tensor(layer.weight_scale, dev, t.float32, (n, 1))
    for tag in ('op', 'cuda'):
        args, _, _ = yield '+' + tag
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
    cuda, result, _ = yield '-cuda'
    _tensor(cuda['x_qdata'], dev, t.int8, (M, k))
    need(cuda['x_scale'].device == dev and cuda['x_scale'].dtype == t.float32
         and cuda['x_scale'].numel() == M, 'missing per-row dynamic scales')
    need(type(cuda['used_cutlass']) is bool, 'unknown CUDA return path')
    route = 'cutlass' if cuda['used_cutlass'] else 'cublas'
    if route == 'cublas':
        _tensor(cuda['out_int32'], dev, t.int32, (M, n))
    ptr = _tensor(result, dev, t.bfloat16, (M, n))
    for tag in ('op', 'apply'):
        _, output, _ = yield '-' + tag
        need(_tensor(output, dev, t.bfloat16, (M, n)) == ptr, 'substituted CK return')
    return route


def _triple(fk):
    return tuple(id(fk[name]) for name in ('unique_timesteps', 'inverse_indices', 'block_combined_indices'))


def _one_step(t, dev, idx, model, layers, blocks, branch, stage, batch, plan, callers, results, tables, auth):
    c98._permit(auth)
    c98._rtx4090(t)
    a, _, _ = yield '+pack'
    roles, triple, tuple_id = plan
    need(a['self'] is branch and id(a['step_timesteps']) == tuple_id
         and tuple(map(id, a['step_timesteps'])) == triple, 'wrong precomputed step or branch')
    _, fk, _ = yield '-pack'
    need(_triple(fk) == triple, 'plan changed during packing')
    runner, _, _ = yield '+runner'
    need(runner['self'] is stage and runner['model'] is model and runner['batch'] is batch
         and runner['call_kwargs'] is fk and type(runner['step_index']) is int and runner['step_index'] == idx
         and runner['attn_metadata'] is runner['build_vsa_h3_step_metadata'] is None, 'wrong runner/step')
    args, _, _ = yield '+model'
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
    for block, group in zip(blocks, layers):
        b, _, _ = yield '+block'
        need(b['self'] is block and b['combined_indices'] is combined and not b['ulysses_active']
             and not b['ring_active'] and b['subblock_sparse_query_block_mask'] is None,
             'wrong block, routing map or parallel/sparse path')
        for j, (layer, nk) in enumerate(zip(group, ref.PROJECTIONS.values())):
            route = yield from _projection(t, dev, layer, nk, callers[j % 2])
            routes.append('K' if route == 'cutlass' else 'B')
        _, hidden, _ = yield '-block'
        _tensor(hidden, dev, t.bfloat16, (M, 5376))
        del hidden, b
    f, _, _ = yield '+final'
    need(f['self'] is model.final_layer, 'unexpected final layer')
    _, heads, _ = yield '-final'
    c98._cuda_rows(heads, dev, (96, 32))
    del f, heads
    _, output, _ = yield '-model'
    c98._cuda_rows(output, dev, (96, 32))
    _, returned, _ = yield '-runner'
    need(returned is output and tuple(output[0].shape) == (11200, 96) and tuple(output[1].shape) == (356, 32),
         'wrong AV velocity handoff')
    del output, returned
    for role, shape in [('video', (11200, 96)), ('audio', (356, 32))]:
        update, _, _ = yield '+update'
        _tensor(update['state'], dev, t.float32, shape)
        _tensor(update['velocity'], dev, t.float32, shape)
        need(update['sigma_curr'] == tables[role][idx], 'wrong current sigma')
        _, finished, _ = yield '-update'
        need(finished is None, 'non-native update return')
    results.append((roles, clocks, indices, routing, ''.join(routes)))


def _request(t, batch, callers, r, results, auth):
    scope, _, _ = yield '+stage'
    stage = scope['self']
    need(scope['batch'] is batch and batch.is_warmup is False and not batch.enable_spectrum, 'warmup/wrong batch/cache')
    kw, _, _ = yield '+loop'
    model, branch = kw['model'], kw['positive']
    dev = t.device('cuda:0')
    need(not stage._cache_dit_enabled and c98._same_device(kw['device'], dev) and branch.seq_len == M
         and branch.video_target_start == 700 and branch.audio_target_start == 0
         and tuple(kw['keyframe_cond_rows'].shape) == (700, 96) and kw['audio_ref_rows'] is None
         and kw['rollout_ctx'] is kw['attn_metadata'] is None and callable(kw['model_forward'])
         and kw['imgvid_cond_noise_aug_for_inference'] == .999 and kw['audio_cond_noise_aug_for_inference'] == 1.,
         'non-dense or unexpected FL2VA configuration')
    blocks, layers = _sites(model)
    tables = {k: kw['sigmas_'+k] for k in ('video', 'audio')}
    def schedule():
        return c98.sgl._document(tables['video'], tables['audio'], ref.SGL_REQUEST, 50)
    results['sigma'] = schedule()
    ref.compare_tables(results['sigma'], r)
    # This ABI builds every triple first. A planned triple is never an NFE.
    plans = []
    for _index in range(results['sigma']['nominal_intervals']):
        a, _, _ = yield '+plan'
        need(a['self'] is branch, 'wrong planning branch')
        roles = [a[k] for k in c98._ROLES]
        c98._clock_words(roles, 'd')
        _, triple, _ = yield '-plan'
        need(type(triple) is tuple and len(triple) == 3, 'wrong time tuple')
        plans.append((roles, tuple(map(id, triple)), id(triple)))
    for i, plan in enumerate(plans):
        yield from _one_step(t, dev, i, model, layers, blocks, branch, stage, batch, plan, callers,
                             results['steps'], tables, auth)
    _, media, _ = yield '-loop'
    c98._cuda_rows(media, dev, (96, 32))
    need(results['sigma'] == schedule(), 'mutated native sigma')
    yield '-stage'
    yield 'END'


def _read_step(i, observation, r):
    roles, u, inv, routing, routes = observation
    values = u.cpu().tolist()
    indices = inv.cpu().tolist()
    combined = routing.cpu().tolist()
    need(len(combined) == len(indices) == M and len(routes) == 200 and set(routes) <= {'K', 'B'},
         'incomplete observation')
    # The actual DiT passes precomputed AdaLN indices to all blocks. The inverse
    # map alone is insufficient: verify the modality and clock of every row.
    tags = [c - 3*i for c, i in zip(combined, indices)]
    need(all(x in (0, 1) for x in tags[:734])
         and ref.digest(struct.pack('<734q', *tags[:734])) == PRESENTATION_TAGS
         and tags[734:] == [0]*700 + [2]*356 + [0]*11202, 'block clock/modality drift')
    targets = []
    for start, stop, role in ((0, 734, 0), (734, 1434, 2), (1434, 1790, 1), (1790, M, 0)):
        slot = indices[start]
        need(type(slot) is int and 0 <= slot < len(values) and indices[start:stop] == [slot]*(stop-start)
             and struct.pack('<f', values[slot]) == struct.pack('<f', roles[role]), 'model inverse role drift')
        targets.append(values[slot])
    inv_hash = ref.digest(struct.pack('<%dq' % M, *indices))
    need(i != 0 or inv_hash == r['inverse_sha256'], 'initial C123 inverse map drift')
    # Never read back H3 activations. Keep only these small hashes for review.
    return (dict(index=i, branch_t=roles, target_t=[targets[0], targets[2]],
                 model_t_f32le=c98._clock_words(values, 'f')), inv_hash,
            ref.digest(struct.pack('<%dq' % M, *combined)), routes)


def _evidence(results, r, runtime):
    rows, maps, routing, routes = zip(*(_read_step(i, s, r) for i, s in enumerate(results['steps'])))
    trace = c98._make_receipt(results['sigma'], [.999, 1.], rows, runtime=runtime)
    fields = ref.reconcile(trace, install_sha256=runtime['install_receipt_sha256'],
                           execution_sha256=runtime['execution_receipt_sha256'])
    counts = Counter(''.join(routes))
    need(len(routes) == fields['nfe'] and sum(counts.values()) == 200*len(rows), 'incomplete projection coverage')
    return dict(schema='h3.c125.untimed_sgl_observation/v1', c98_trace=trace, c123_sha256=ref.C123,
                source_pins=dict(PINS), projection_order=list(ref.PROJECTIONS), inverse_i64le_sha256=list(maps),
                block_combined_i64le_sha256=list(routing), presentation_tags_sha256=PRESENTATION_TAGS,
                adapter_routes_by_step=list(routes), cutlass_returns=counts['K'], cublas_returns=counts['B'],
                serialized_ck_returns=sum(counts.values()), c123_generation_nfe=None,
                kernel_launch_counts_proven=False, c104_complete=False, benchmark_timing=False,
                complete_av_proven=False, parity=None)


@contextmanager
def observe_one_request(*, torch, batch, authorized, observed_inputs, asset_sha256, install_sha256, execution_sha256):
    """Wrap the real private dispatch once. Nothing published on failure, omission or retry.

    `observed_inputs(batch)` must return kwargs for ref.ingress from actual dispatch
    and pre-transform byte witnesses. The two independent receipts, actual loaded
    file SHA, admission and external deadline must be established by the caller.
    """
    c98._permit(authorized)
    need(asset_sha256 == c98.sgl.DIT and c98._digest(install_sha256) and c98._digest(execution_sha256)
         and install_sha256 != execution_sha256, 'unbound install, execution or asset')
    req, r = ref.reference()
    need(ref.ingress(**observed_inputs(batch)) == req, 'wrong dispatched inputs')
    watched, callers = _bindings(torch)
    c98._permit(authorized)
    results, published = {'steps': []}, {}
    with _profile(watched, _request(torch, batch, callers, r, results, authorized)):
        yield published
    c98._permit(authorized)
    torch.cuda.synchronize(torch.device('cuda:0'))
    runtime = dict(sglang='0.5.23', torch=str(torch.__version__), device=torch.cuda.get_device_name(0),
                   dit_source_sha256=c98.DIT_SOURCE, dit_release_revision=c98.MODEL_RELEASE,
                   install_receipt_sha256=install_sha256, execution_receipt_sha256=execution_sha256)
    receipt = _evidence(results, r, runtime)
    c98._permit(authorized)
    published.update(receipt)
