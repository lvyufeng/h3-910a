"""C141/C142 lean single-card generation runtime (diagnostic only).

Shared by the four-step lean smoke test (C141: no host cache, no decode) and
the fifty-step candidate (C142: C118-style process-private immutable host
pack cache and the native AV decode).

Relative to C140 the model calls are unchanged: the same original request,
conditioning, prompt/refined rows, 50 blocks, 50 C79 / C134-certified C109 /
dense-tail routing, native Euler updates, 10+1 persistent INT8 store, H2D
copies, FP32 heads and native decode.  Only per-layer diagnostic audit work is
removed: independent tree/vector full-key references, sampled LSE checks,
whole O/LSE digests, pad-poison relaunches and per-layer residual hashing.
The C92/C134 domain range guard, raw-kernel fences, on-device BF16 station
checks, final residual hash, native update certificates, and every step's
video/audio receipts and target rows are retained.  Every step's transition
and output must equal the pinned C140 receipt; C142's terminal rows and clip
must equal C140's.  No P95, throughput, quality, CUDA-parity or production
claim is made here.
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import traceback
import warnings
from contextlib import ExitStack
from pathlib import Path
from types import FunctionType

if __package__:
    from . import c123_native_prefix as p, c124_readonly_site as site
    from . import c134_refined_certificate as refined, c135_worker as w135
    from . import c140_worker as c140
    from . import c140_cases as c140_cases
    from . import decode_av_c140 as dec, sgl_schedule as sgl
    from . import immutable_pack_cache as cache
else:
    import c123_native_prefix as p
    import c124_readonly_site as site
    import c134_refined_certificate as refined
    import c135_worker as w135
    import c140_worker as c140
    import c140_cases as c140_cases
    import decode_av_c140 as dec
    import sgl_schedule as sgl
    import immutable_pack_cache as cache

c, need = p.c, p.need
SHA = re.compile('[0-9a-f]{64}')
C140_RUN = 'e2e20261210c140'
C140_SCOPE = 'convrot_ts58_card0_c140'
C140_GATE = '6754d35b7c5bc30aabd786a1511087e69f68c9c6b4a07fa74e0f044364923a6e'
C140_RECEIPT = 'd4a4c47ec90b8ab5b5c196da60894c4864321e00336f9dd5fa38b9227ffb58b6'
C140_CLIP = 'bca2354b5c949f766807cc25b60013a9fde4c2a8f85494d18521f68faa1f7165'
C140_CLIP_BYTES = 1123258
C140_STEPS = 50
H2D = p.H2D
ROUTES = c140.ROUTES
CACHE_KW = dict(worker_cache_bytes=15414067200, cohort_budget_bytes=16 << 30,
                worker_count=1, host_reserve_bytes=32 << 30)
CACHE_ENTRIES = 160
CACHE_ENTRY_ROLLUP = 'a532ace7aa2053bf6f1a097ab5d27afceabae4a6961557efd682114d5b9a7768'


def _sha(raw):
    return p.w.sh(raw)


def _canon(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def _route_counts(step):
    need(type(step) is int and 0 <= step < C140_STEPS, 'bad route step')
    return {k: sum(c140.route50(step, j) == k for j in range(50)) for k in ROUTES}


def _routes_of(detail):
    layers = detail['layers']
    return {k: sum(z.get('backend') == k for z in layers) for k in ROUTES}


def _scope_local(fn, root, run):
    need(fn in (p.w.condition, p.w.originals, p.old.load), 'unknown request-scoped helper')
    return FunctionType(fn.__code__, {**fn.__globals__, 'ROOT': root, 'RUN': run}, fn.__name__,
                        fn.__defaults__, fn.__closure__)


def station_check(t, y):
    """Retain C140's per-layer BF16/finite residual station guard on device."""
    lb = p.core.lb
    need(y.device == t.device('npu:0') and y.dtype == t.float32
         and tuple(y.shape) == (p.core.N, 5376) and y.is_contiguous(), 'bad residual layout')
    need(bool(y.isfinite().all()) and t.equal(y, lb.lane._bf16_rne(t, y, False)),
         'nonfinite or non-BF16 station')


def lean_attention(t, op, step, i, q, k, v, pad, row, *, fused_proxy):
    """Same domain guard and raw/dense calls as C140, without the audit oracles."""
    s = fused_proxy.domain(op, q, k, v, pad, row)
    backend = row['backend'] = c140.route50(step, i)
    need(op.guard() and row['domain']['certified'] is True, 'expired or uncertified attention')
    if backend == p.fused.q100.BACKEND:
        d = row['dense'] = {}
        y = p.fused.q100._dense(t, s, k, v, p.core.L, op.guard, d,
                                qt=p.fused.q100.QT, kt=p.fused.q100.KT,
                                mm=p.fused.q100.wide._mm)
        t.npu.synchronize()
    else:
        is109 = backend == 'sealed-C109-dual-limb'
        y = p.fused.raw_call(op, op.fused if is109 else op.handle,
                             p.fused.site.SYM if is109 else p.core.SYMBOL, s, k, v)
    return y


def lean_walk(t, npu, lib, auth, layer_ctx, store, io, disp, handles, step, rows, cap, media,
              md, clocks, r, attention, *, station=True):
    """One real 50-block forward + FP32 heads with lean diagnostics only."""
    layout = p.ref.dit.Layout(734, 700, 356, 11200, 2)
    stats = store.stats
    need(auth() and md['live'] == p.core.L and p.core.L == 12990
         and stats['slot_payload_bytes'] * 40 == p.H2D, 'wrong live geometry or 10+1 payload')
    ng = t.npu
    ng.synchronize()
    ng.reset_peak_memory_stats(0)
    begin = time.monotonic()
    at_start = len(disp.calls)
    h2d0 = stats['h2d_bytes']
    fills0 = stats['fills'][:]
    pack0, copy0 = stats['layout_read_pack_s'], stats['h2d_submit_sync_s']
    op = p.core._Primary(t, npu, lib, handles[0], auth, None)
    op.guard = auth
    op.fused = handles[1]
    x = io.embed(layout, rows['text'], *media)
    aux = p.core.fixture.prepare_inputs(t, layer_ctx, x, md)
    last, _ = p.core.residual_words(t, x)
    r.update(first_input_live_sha256=last, layers=[])
    ng.synchronize()
    back = time.monotonic()
    r['input_and_scratch_s'] = back - begin
    for i in range(50):
        layer_begin = time.monotonic()
        need(auth(), 'lease expired before layer')
        at = len(disp.calls)
        z = dict(index=i)
        r['layers'].append(z)

        def att(q, k, v, n_pad):
            need('domain' not in z and tuple(disp.calls[at:]) == p.core.KERNEL_ORDER[:13],
                 'duplicate or premature attention')
            return attention(t, op, step, i, q, k, v, n_pad, z)

        with layer_ctx.layer(i) as layer:
            y, _, ct = p.core.lb._once(t, layer, x, *aux, att, tile=1024,
                                       collect=False, poison=False)
        need(tuple(disp.calls[at:]) == p.core.KERNEL_ORDER
             and ct == dict.fromkeys(p.core.lb.OPS, 13)
             and len(disp.calls) - at == 52
             and z['domain']['certified'] is True, 'lost native projection/attention')
        if station:
            station_check(t, y)
        z.update(successful_int8_launches=len(disp.calls) - at, tiles=ct,
                 layer_s=time.monotonic() - layer_begin)
        p.ls._memory(t, 0, p.ref.RESERVE, p.ref.LIMIT)
        x = y
    ng.synchronize()
    end_bb = time.monotonic()
    full, ret = p.heads(t, io, layout, x, clocks, cap.branch)
    ng.synchronize()
    end_heads = time.monotonic()
    live, allrows = p.core.residual_words(t, x)
    r.update(backbone_s=end_bb - back, heads_s=end_heads - end_bb,
             video=p.ref.fp32_receipt(t, ret[0]), audio=p.ref.fp32_receipt(t, ret[1]),
             final_live_sha256=live, final_all_rows_sha256=allrows,
             int8_launches=len(disp.calls) - at_start,
             h2d_bytes=p.stream_charge(h2d0, stats['h2d_bytes'], fills0, stats['fills'],
                                       len(disp.calls) - at_start),
             layout_read_pack_s=stats['layout_read_pack_s'] - pack0,
             h2d_submit_sync_s=stats['h2d_submit_sync_s'] - copy0,
             peak_reserved=ng.max_memory_reserved(0),
             peak_allocated=ng.max_memory_allocated(0))
    need(r['peak_reserved'] <= p.ref.LIMIT, 'memory cap exceeded')
    r['wall_lean_s'] = time.monotonic() - begin
    return full, ret


def _ref_walk(root140, ref, i):
    raw = c.read_generated(root140 / f'walk-{i}.json', 1 << 20, root=root140)
    need(_sha(raw) == ref['steps'][i]['walk_sha256'], 'C140 walk digest mismatch %d' % i)
    return p.w.front.parse(raw)


def _compare_walk(i, detail, ref_step, ref_walk):
    for k in ('first_input_live_sha256', 'video', 'audio', 'final_live_sha256',
              'int8_launches', 'h2d_bytes'):
        need(detail[k] == ref_step['walk'][k], 'C140 walk field %s step %d' % (k, i))
    need(_routes_of(detail) == ref_step['walk']['consumed_attention'],
         'C140 routing step %d' % i)
    need(detail['final_all_rows_sha256'] == ref_walk['layers'][-1]['all_rows_sha256'],
         'C140 final all-rows step %d' % i)
    need(len(detail['layers']) == len(ref_walk['layers']) == 50,
         'C140 layer count step %d' % i)
    for j, (row, hist) in enumerate(zip(detail['layers'], ref_walk['layers'], strict=True)):
        need(row['index'] == j and row['backend'] == hist['backend']
             and row['domain'] == hist['domain']
             and row['score_abs_bound'] == hist['score_abs_bound']
             and row['successful_int8_launches'] == hist['successful_int8_launches']
             and row['tiles'] == hist['tiles'],
             'C140 layer %d/%d differs' % (i, j))
        if 'dense' in hist:
            need(row.get('dense') == hist['dense'], 'C140 dense layer %d/%d differs' % (i, j))


def _compare_transition(i, row, ref_step):
    for k in ('model_clocks_f32le', 'native_update', 'next_step_index', 'next_targets'):
        need(row.get(k) == ref_step[k], 'C140 transition %s step %d' % (k, i))
    if 'next_native_clocks_f32le' in ref_step:
        need(row.get('next_native_clocks_f32le') == ref_step['next_native_clocks_f32le'],
             'C140 next clocks step %d' % i)
    need(row.get('terminal_rows') is True if ref_step.get('terminal_rows') is True
         else 'terminal_rows' not in row, 'C140 terminal-row marker step %d' % i)


def _refined_sites(saved, steps):
    out = []
    for i in range(steps):
        for j, row in enumerate(saved[f'walk-{i}']['layers']):
            d = row['domain']
            if d.get('method') == 'refined_partition':
                refined.verify_report(d)
                out.append(dict(step=i, layer=j, method=d['method'],
                                worst_head=d['worst_head'], cube_upper=d['cube_upper'],
                                unresolved=d['unresolved']))
    return out


def _cache_counters(policy):
    cc = policy.cache
    return dict(hits=cc.hits, misses=cc.misses, hit_bytes=cc.hit_bytes,
                temporary_copy_bytes=cc.temporary_copy_bytes, bypass_fills=policy.bypasses,
                cold_pack_freeze_verify_s=cc.build_s,
                temp_copy_and_h2d_sync_s=cc.slot_copy_s)


def _cache_summary(receipt):
    keys = ('layout', 'policy', 'plan', 'payload_bytes', 'source_sha256', 'hits', 'misses',
            'bypass_fills', 'hit_bytes', 'cold_pack_freeze_verify_s',
            'temp_copy_and_h2d_sync_s', 'minimum_available_bytes')
    out = {k: receipt[k] for k in keys}
    out.update(entry_count=len(receipt['entries']),
               entries_sha256=hashlib.sha256(
                   json.dumps(receipt['entries'], sort_keys=True,
                              separators=(',', ':')).encode()).hexdigest())
    return out


def prepare_fa(root):
    fn = FunctionType(c140.prepare_fa.__code__, {**c140.prepare_fa.__globals__, 'ROOT': root},
                      'lean_prepare_fa', c140.prepare_fa.__defaults__, c140.prepare_fa.__closure__)
    return fn(root)


def _load_ref(root, auth):
    root140 = p.core.folder('c140')
    need(auth() is True and c.private_dir(root140), 'missing private C140 root')
    gate_raw = c.read_small(root140 / 'execution-gate.json', 16384, private=True)
    receipt_raw = c.read_generated(root140 / 'receipt.json', 1 << 20, root=root140)
    need(_sha(gate_raw) == C140_GATE and _sha(receipt_raw) == C140_RECEIPT,
         'C140 original bytes changed')
    gate = p.w.front.parse(gate_raw)
    ref = p.w.front.parse(receipt_raw)
    need(gate['run_id'] == C140_RUN and gate['scope'] == C140_SCOPE
         and gate['project_in_progress_verified'] is True
         and gate['start_comment'].endswith('/issues/30#issuecomment-8014124982')
         and len(gate['sources']) == len(c140_cases.manifest()) == 108,
         'C140 gate identity')
    need(ref['run_id'] == C140_RUN and ref['completed'] is True
         and ref['phase'] == 'single_card_full_generation_and_native_decode_verified'
         and ref.get('error') is None
         and ref['actual_positive_model_returns'] == ref['sampler_updates'] == 50
         and ref['store_closed'] is True and ref['generation_nfe'] == 50
         and ref['full_clip'] is True and ref['completed_clips'] == 1
         and ref['production_admitted'] is False and ref['cuda_compared'] is False
         and ref['media']['model_media_verified'] is True
         and ref['media']['bytes_sha256'] == C140_CLIP
         and ref['media']['bytes'] == C140_CLIP_BYTES
         and len(ref['steps']) == 50 and len(ref['refined_sites']) == 48,
         'C140 receipt not qualified')
    need(ref.get('execution_gate_sha256') == C140_GATE, 'C140 receipt gate binding')
    for i in range(50):
        raw = c.read_generated(root140 / f'walk-{i}.json', 1 << 20, root=root140)
        need(_sha(raw) == ref['steps'][i]['walk_sha256'], 'C140 walk file changed %d' % i)
    return root140, gate, ref


def prereqs(cases, guard, root, entry_file, auth, *, new_pins, plan, admission_sha):
    need(auth() is True and root == Path.cwd() == Path(__file__).resolve().parent
         and c.private_dir(root) and cases.MARGIN > cases.SECONDS,
         'fresh lean worker only')
    entry_name = Path(entry_file).name
    need(entry_name == cases.ENTRY + '.py', 'wrong entry file')
    manifest = cases.manifest()
    inherited = set(c140_cases.manifest())
    new_files = set(cases.NEW_FILES)
    need(len(manifest) == len(set(manifest)) == 108 + len(cases.NEW_FILES)
         and set(manifest) == inherited | new_files
         and set(new_pins) == new_files - {entry_name},
         'lean manifest/pin inventory')
    local = lambda name: c.read_small(root / name, 16384, private=True)
    g = p.w.front.parse(local('execution-gate.json'))
    src = g['sources']
    need(g['run_id'] == cases.RUN and g['scope'] == cases.SCOPE
         and len(src) == len(manifest) and set(src) == set(manifest),
         'wrong lean execution manifest')
    for name, pin in new_pins.items():
        need(isinstance(pin, str) and len(pin) == 64 and src[name] == pin,
             'changed new source: ' + name)
    need(src[entry_name] == _sha(c.read_small(root / entry_name, 131072, private=True)),
         'changed lean worker')
    for module in (site, site.env, p, p.fused.base, p.fused.q100.wide, refined,
                   w135, c140, guard, cases, dec, sgl, cache, p.ls, c140.aroute):
        path = Path(module.__file__).resolve()
        need(path.parent == root and src[path.name] == _sha(c.read_small(path, 131072, private=True)),
             'nonprivate dependency: ' + path.name)
    for module in (c140.aroute.import_route(),):
        for sub in (module, module.base, module.fixed, module.limb, module.av):
            path = Path(sub.__file__).resolve()
            need(path.parent == root and src[path.name] == _sha(c.read_small(path, 131072, private=True)),
                 'nonprivate routed dependency: ' + path.name)
    root140, gate140, ref = _load_ref(root, auth)
    need(set(gate140['sources']) == inherited
         and all(src[n] == h for n, h in gate140['sources'].items()),
         'inherited C140 sources changed')
    admission = local(cases.ADMISSION)
    need(_sha(admission) == admission_sha and p.w.front.parse(admission) == plan,
         'wrong lean admission/plan')
    p.reviewed(local(p.ADMISSION))
    p.prev.reviewed(local('c121-admission.json'))
    p.old.reviewed_plan(local('c119-admission.json'))
    p.fused.review(local(p.fused.ADMISSION), src[p.fused.ADMISSION])
    pieces = {}
    for key, pins in (('c121', p.PARENT), ('c119', p.prev.FAIL), ('c112', p.old.HIST),
                      ('c113', p.prev.QUAL),
                      ('c109', dict(gate=p.fused.PINS['c109_gate'], receipt=p.fused.PINS['c109_receipt']))):
        d = p.core.folder(key)
        need(auth() and c.private_dir(d), 'missing private history: ' + key)
        gb = c.read_small(d / 'execution-gate.json', 16384, private=True)
        rb = c.read_generated(d / 'receipt.json', 262144, root=d)
        og = site.original(gb, pins['gate'])
        need(_sha(rb) == pins['receipt'] and og['run_id'] == 'e2e20261210' + key
             and og['scope'] == 'convrot_ts58_card0_' + key
             and all(src.get(n) == h for n, h in og['sources'].items() if n != 'round43_cases.py'),
             'different original: ' + key)
        if key == 'c112':
            p.old.admission(rb, gb, p.old.HIST)
        pieces[key] = rb
    parent = p.parent(pieces['c121'])
    p.prev.check_failure(pieces['c119'])
    need(p.w.front.parse(pieces['c113'])['reviewed'] == p.fused.PINS
         and src[p.w.ADMISSION] == '5dc570d4289739921d608bd8c3eaccf59d796ab43b0f347e5ebef98689f17333',
         'prior admission')
    ctrl, request = _scope_local(p.w.originals, root, cases.RUN)(c, auth)
    need(request == p.old.REQUEST == site.REQUEST and p.ls.bp.FULL_SHA == site.MODEL,
         'request or weights')
    p.fused.accepted109(pieces['c109'], ctrl['c100'])
    return ctrl, parent, ref, root140


def _measure(cfg, t, npu, lib, auth, ctrl, parent, r, save, deadline, begin):
    root = cfg['root']
    run = cfg['run']
    steps = cfg['steps']
    use_cache = cfg['use_cache']
    do_decode = cfg['do_decode']
    ref = cfg['ref']
    root140 = cfg['root140']
    saved = cfg['saved']
    ng = t.npu
    fused_proxy = w135._FusedProxy(deadline)

    def attention(t_, op, step, i, q, k, v, pad, row):
        return lean_attention(t_, op, step, i, q, k, v, pad, row, fused_proxy=fused_proxy)

    if do_decode:
        r['phase'] = 'av_codec_preflight'
        import av
        codecs = (('libx264', 'w', 'is_encoder'), ('aac', 'w', 'is_encoder'),
                  ('h264', 'r', 'is_decoder'), ('aac', 'r', 'is_decoder'))
        need(all(getattr(av.Codec(codec, direction), kind)
                 for codec, direction, kind in codecs), 'required installed MP4 codecs unavailable')
        r['av_codec_preflight'] = dict(pyav=str(getattr(av, '__version__', 'unknown')),
                                       checked=[list(x) for x in codecs])
        r['phase'] = 'vae_component_preflight'
        roles, _stamps = dec._verify_components(dec.MODEL, root / 'component-identities-323.json', auth)
        need(len(roles) == 31, 'VAE component census')
        r['vae_component_preflight'] = dict(objects=len(roles),
                                            bytes=sum(row['bytes'] for row in roles.values()))
        r['phase'] = 'native_vae_fa_prebuild'
        start = time.monotonic()
        fa, fa_pins = prepare_fa(root)
        r['fa_prebuild'] = dict(fa_pins)
        r['fa_prebuild_s'] = time.monotonic() - start
    else:
        fa_pins = None

    ops = _scope_local(p.old.load, root, run)(t, auth)
    src = p.w.preparing(t, auth)
    start = time.monotonic()
    r['phase'] = 'conditioning'
    rows = _scope_local(p.w.condition, root, run)(t, auth, save, ctrl)
    r['producer_s'] = time.monotonic() - start
    start = time.monotonic()
    cap, media, md, clocks = p.old._capture_front(t, src, rows, auth, ctrl['c110']['setup'], r)
    need(all(parent[k] == r[k] for k in ('native_tables', 'model_role_f64le', 'inverse_sha256',
                                         'unique_f32le', 'position_fp32_sha256',
                                         'augmented_anchor_sha256', 'live_noise')),
         'different genuine first request rows')
    state = p.old._state(ops, cap)
    del rows['raw'], rows['pair']
    gc.collect()
    ng.synchronize()
    r['native_front_s'] = time.monotonic() - start
    need(auth() and time.monotonic() + 300 < deadline, 'insufficient budget before store')
    r['phase'] = 'one_store_setup'
    start = time.monotonic()
    p.fused.q100.wide._runtime(t, auth)
    p.witnesses(t, parent)
    with ExitStack() as ctx:
        handles = []
        for obj, sym in ((p.core.object_for({'pins': p.fused.PINS}), p.core.SYMBOL),
                         (p.fused.fused_object(p.fused.PINS), p.fused.site.SYM)):
            _, path = ctx.enter_context(c.sealed_kernel_object(obj))
            hh = lib.fa910a_register(os.fsencode(path), sym.encode())
            need(hh and hh not in handles, 'invalid/aliased primary/fused handles')
            handles.append(hh)
        del obj
        disp = p.core._INT8Dispatch(lib)
        st = ctx.enter_context(p.ls.open_store(
            t, npu, disp, authorize=auth, workspace_reserve_bytes=p.ref.RESERVE,
            process_limit_bytes=p.ref.LIMIT, verify_upload=False))
        need(st.stats['full_sha256'] == p.ls.bp.FULL_SHA and st.stats['registrations'] == 4
             and st.stats['marker_count'] == 200 and st.stats['fills'] == [1] * 10 + [0] * 40,
             'wrong shared store initialization')
        io = p.ref._head(st, t, auth)
        need(ctrl['c100']['head_weight_sha256'] == {k: z[2] for k, z in p.ref.dit.PINS.items()},
             'changed head weights')
        p.ls._memory(t, p.core.lb.workspace_bytes(p.core.N, p.core.N), p.ref.RESERVE, p.ref.LIMIT)
        ng.synchronize()
        initial_bytes = st.stats['h2d_bytes']
        r.update(store_setup_s=time.monotonic() - start, store_open_count=1,
                 initial_store_h2d_bytes=initial_bytes, head_load_count=1,
                 sealed_attention_handles=2, integer_registrations=4,
                 model_hash=p.ls.bp.FULL_SHA)
        last_detail = None
        terminal_video_rows = terminal_audio_rows = None

        def run_steps(layer_ctx, cache_policy=None):
            nonlocal media, md, clocks, last_detail, terminal_video_rows, terminal_audio_rows
            for i in range(steps):
                need(auth() and time.monotonic() < deadline, 'expired before step')
                row = {'index': i, 'model_clocks_f32le': p.old.n._fp_words(clocks)}
                r['steps'].append(row)
                r['phase'] = f'walk_{i}'
                detail = {}
                row['inflight_walk'] = detail
                full, ret = lean_walk(t, npu, lib, auth, layer_ctx, st, io, disp, handles, i,
                                      rows, cap, media, md, clocks, detail, attention)
                r['actual_positive_model_returns'] += 1
                seen = _routes_of(detail)
                need(seen == _route_counts(i), 'unexpected routing step %d' % i)
                row['walk'] = {k: v for k, v in detail.items() if k != 'layers'}
                row['walk']['consumed_attention'] = seen
                row['walk_file'] = f'walk-{i}.json'
                row['walk_sha256'] = save(f'walk-{i}', detail)
                del row['inflight_walk']
                last_detail = detail
                _compare_walk(i, detail, ref['steps'][i], _ref_walk(root140, ref, i))
                r['phase'] = f'original_update_{i}'
                start = time.monotonic()
                row['native_update'] = c140.advance50(t, ops, state, full, ret, clocks, i, auth)
                r['sampler_updates'] += 1
                del ret, full
                k = ops.keys
                if steps == 50 and i == 49:
                    need(state.step_index == steps
                         and t.equal(state.latents[:700], state.extra[k['_STEP_COND_ANCHOR']]),
                         'terminal anchor drift')
                    terminal_video_rows = state.latents[700:].contiguous()
                    terminal_audio_rows = state.extra[k['_STEP_AUDIO_ROWS']].contiguous()
                    need(tuple(terminal_video_rows.shape) == (11200, 96)
                         and tuple(terminal_audio_rows.shape) == (356, 32),
                         'terminal row geometry')
                    row.update(next_step_index=state.step_index,
                               next_targets=[p.ref.fp32_receipt(t, z)
                                             for z in (terminal_video_rows, terminal_audio_rows)],
                               audited_update_repack_s=time.monotonic() - start,
                               terminal_rows=True)
                else:
                    media, md, clocks = p.old._repack(t, ops, state, md)
                    row.update(next_native_clocks_f32le=p.old.n._fp_words(clocks),
                               next_step_index=state.step_index,
                               next_targets=[p.ref.fp32_receipt(t, z) for z in (media[2], media[1])],
                               audited_update_repack_s=time.monotonic() - start)
                _compare_transition(i, row, ref['steps'][i])
                if cache_policy is not None:
                    row['cache'] = _cache_counters(cache_policy)
                save(f'complete-step-{i}', row)
                need(auth() and time.monotonic() < deadline, 'expired after native transition')

        cache_receipt = None
        if use_cache:
            r['cache_plan'] = cache.cache_plan(**CACHE_KW)
            r['phase'] = 'cache_open'
            with cache.cached_transients(st, **CACHE_KW, authorize=auth) as policy:
                r['phase'] = 'steps'
                run_steps(policy, policy)
                cache_receipt = policy.receipt()
                r['cache_receipt'] = _cache_summary(cache_receipt)
                r['cache_receipt_sha256'] = save('cache-receipt', cache_receipt)
            r['cache_closed'] = policy.cache.closed and not policy.cache.entries and policy.cache.bytes == 0
            need(r['cache_closed'] is True, 'host cache not released before store close')
            need(cache_receipt['source_sha256'] == p.ls.bp.FULL_SHA
                 and cache_receipt['layout'] == cache.base.LAYOUT
                 and cache_receipt['plan'] == r['cache_plan']
                 and cache_receipt['payload_bytes'] == CACHE_KW['worker_cache_bytes']
                 and len(cache_receipt['entries']) == CACHE_ENTRIES
                 and cache_receipt['misses'] == CACHE_ENTRIES
                 and cache_receipt['hits'] == (steps - 1) * CACHE_ENTRIES
                 and cache_receipt['hit_bytes'] == (steps - 1) * CACHE_KW['worker_cache_bytes']
                 and cache_receipt['temporary_copy_bytes'] == steps * CACHE_KW['worker_cache_bytes']
                 and cache_receipt['bypass_fills'] == 0
                 and r['cache_receipt']['entries_sha256'] == CACHE_ENTRY_ROLLUP
                 and cache_receipt['minimum_available_bytes']
                 >= CACHE_KW['host_reserve_bytes'] + cache.WORKER_SCRATCH,
                 'host cache traffic/identity mismatch')
        else:
            r['cache_used'] = False
            r['phase'] = 'steps'
            run_steps(st)
        need(st.stats['fills'] == [1] * 10 + [steps] * 40
             and st.stats['h2d_bytes'] - initial_bytes == steps * p.H2D
             and len(disp.calls) == steps * 2600
             and state.step_index == r['actual_positive_model_returns']
             == r['sampler_updates'] == steps, 'incomplete persistent-store series')
        r.update(total_step_h2d_bytes=st.stats['h2d_bytes'] - initial_bytes,
                 total_int8_launches=len(disp.calls), final_fills=st.stats['fills'][:])
        start = time.monotonic()
    ng.synchronize()
    r['store_exit_s'] = time.monotonic() - start
    r['store_closed'] = st._plan.closed and not st._slots and not st._regs
    need(r['store_closed'] is True, 'store resources not released')
    st = io = disp = handles = ops = src = cap = None
    gc.collect()
    if hasattr(ng, 'empty_cache'):
        ng.empty_cache()
    # Re-derive every refined site from this run and compare to the pinned C140 list.
    mine = _refined_sites(saved, steps)
    want = [dict(x) for x in ref['refined_sites'] if x['step'] < steps]
    need(mine == want, 'C140 refined sites mismatch')
    r['refined_sites'] = mine
    need(auth() and time.monotonic() < deadline, 'expired after verified steps')
    if steps == 50:
        video_rows, audio_rows = terminal_video_rows, terminal_audio_rows
        need(video_rows is not None and audio_rows is not None
             and video_rows.dtype == audio_rows.dtype == t.float32
             and tuple(video_rows.shape) == (11200, 96) and tuple(audio_rows.shape) == (356, 32)
             and video_rows.device == audio_rows.device == t.device('npu:0')
             and video_rows.is_contiguous() and audio_rows.is_contiguous(),
             'terminal target rows')
        vt = r['steps'][-1]['next_targets'][0]['sha256']
        at = r['steps'][-1]['next_targets'][1]['sha256']
        need(p.ref.fp32_receipt(t, video_rows)['sha256'] == vt
             and p.ref.fp32_receipt(t, audio_rows)['sha256'] == at,
             'terminal rows differ from fp32 receipts')
        tables = r['native_tables']
        need(tables['video']['boundaries'] == 51 and tables['video']['intervals'] == 50
             and tables['audio']['boundaries'] == 51 and tables['audio']['intervals'] == 50
             and tables['video']['sha256'] == p.old.TABLES['video']
             and tables['audio']['sha256'] == p.old.TABLES['audio'], 'native schedule tables')
        vb, ab = bytes.fromhex(tables['video']['f32le']), bytes.fromhex(tables['audio']['f32le'])
        tables_sha = sgl._binding(vb, ab)
        steps_ledger = [dict(index=i, block_calls=50, fa_calls=50,
                             video_target_sha256=r['steps'][i]['next_targets'][0]['sha256'],
                             audio_target_sha256=r['steps'][i]['next_targets'][1]['sha256'])
                        for i in range(steps)]
        sampler = dict(request_sha256=p.old.REQUEST, phase='complete_latents', mode='diagnostic_full',
                       terminal_denoise=True, completed=True, nfe=steps, updates=steps,
                       attempted_steps=steps, schedule_intervals=50, planned_evaluations=steps,
                       requested_steps=50, next_sigma_video=0.0, next_sigma_audio=0.0,
                       tables_sha256=tables_sha, steps=steps_ledger,
                       final_video_rows_sha256=steps_ledger[-1]['video_target_sha256'],
                       final_audio_rows_sha256=steps_ledger[-1]['audio_target_sha256'])
        r['terminal'] = dict(video_rows_sha256=vt, audio_rows_sha256=at,
                             tables_sha256=tables_sha, sampler_ledger=sampler)
        need(r['terminal'] == ref['terminal'], 'C140 terminal/sampler mismatch')
        r['phase'] = 'native_av_decode'
        need(auth() and time.monotonic() + 300 < deadline, 'insufficient budget for native decode')
        cann_file = dec.CANN_ENV.resolve(strict=True)
        need(cann_file == (c.SDK / 'set_env.sh').resolve(strict=True)
             and dec.CANN_SHA == c140.DECODE_CANN_HISTORICAL and len(dec.CANN_SHA) == 62
             and cfg['guard'].CANN == c140.DECODE_CANN_FULL,
             'unexpected historical decode_av CANN pin or SDK source')
        measured_cann = p.w.sh(c.read_small(cann_file, 128 << 10))
        need(measured_cann == cfg['guard'].CANN and len(measured_cann) == 64,
             'actual set_env.sh differs from lean guard CANN')
        decode_source_sha = p.w.sh(c.read_small(Path(dec.__file__).resolve(strict=True), 131072, private=True))
        old_dec_pin = dec.CANN_SHA
        r['decode_cann_pin_correction'] = dict(
            before=old_dec_pin, after=measured_cann, guard=cfg['guard'].CANN,
            observed_env_sha256=measured_cann, historical_source_sha256=decode_source_sha,
            restored=False)
        dec.CANN_SHA = measured_cann
        try:
            decoded = dec.decode_and_write(
                video_rows, audio_rows, private_root=root,
                role_manifest=root / 'component-identities-323.json', authorize=auth,
                fa_kernel_pins=dict(object_sha256=fa_pins['object_sha256'],
                                    metadata_sha256=fa_pins['metadata_sha256']),
                request_sha256=p.old.REQUEST, dit_sha256=site.MODEL, sampler_receipt=sampler)
        finally:
            dec.CANN_SHA = old_dec_pin
            r['decode_cann_pin_correction']['restored'] = dec.CANN_SHA == old_dec_pin
        need(r['decode_cann_pin_correction']['restored'] is True,
             'decode_av historical CANN pin was not restored')
        r['decode'] = decoded
        r['media'] = dict(decoded['media'])
        need(r['media'] == ref['media'], 'C140 media mismatch')
        clip_path = root / 'clip.mp4'
        need(clip_path.is_file() and not clip_path.is_symlink(), 'clip missing')
        clip_raw = c.read_generated(clip_path, 16 << 20, root=root)
        r['clip'] = dict(path='clip.mp4', bytes=len(clip_raw), sha256=_sha(clip_raw))
        need(r['clip']['bytes'] == C140_CLIP_BYTES and r['clip']['sha256'] == C140_CLIP,
             'C140 clip mismatch')
        need(auth() and time.monotonic() < deadline, 'expired after native decode')
        r['completed_clips'] = 1
        r['full_clip'] = True
        r['generation_nfe'] = steps
        r['disposition'] = cfg['disposition']
    else:
        r['generation_nfe'] = None
        r['disposition'] = cfg['disposition']


def worker_main(cases, guard, entry_file, *, new_pins, plan, admission_sha):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--diagnostic', required=True, action='store_true')
    parser.parse_args()
    root = p.core.folder(cases.KEY)
    need(root == Path('/home/h3-convrot-i8-' + cases.RUN)
         and entries_ok(cases), 'wrong lean root')
    c.check_private_runtime_root(root, entry_file)
    need(c.read_small(root / 'launcher-started', 64, private=True) == (cases.RUN + '\n').encode(),
         'wrong lean launcher marker')
    c.write_new(root / 'attempt.json', json.dumps(dict(run_id=cases.RUN, pid=os.getpid())).encode())
    import signal
    signal.signal(signal.SIGTERM, c.stop_on_term)
    for key, name in (('HF_HOME', 'hf'), ('HF_MODULES_CACHE', 'hf_modules')):
        path = root / name
        need(os.environ.get(key) in (None, str(path)), 'foreign HF cache')
        path.mkdir(mode=0o700, exist_ok=False)
        need(c.private_dir(path), 'untrusted private cache')
        os.environ[key] = str(path)
    begin = time.monotonic()
    deadline = begin + cases.SECONDS
    r = dict(run_id=cases.RUN, request_sha256=site.REQUEST, model_hash=site.MODEL,
             admission_sha256=admission_sha, c140_original=dict(gate=C140_GATE, receipt=C140_RECEIPT,
                                                                 clip_sha256=C140_CLIP),
             steps=[], actual_positive_model_returns=0, sampler_updates=0,
             completed_clips=0, full_clip=False, production_admitted=False, cuda_compared=False,
             generation_nfe=None, completed=False, phase='gate', runtime={})
    saved = {}
    complete_hashes = []

    def save(name, value):
        raw = _canon(value)
        need(len(raw) < (1 << 20), 'oversize bounded lean file')
        c.write_new(root / (name + '.json'), raw)
        saved[name] = value
        if name.startswith('complete-step-'):
            need(name == f'complete-step-{len(complete_hashes)}', 'complete step order')
            complete_hashes.append((name, _sha(raw)))
            r['complete_step_sha256'] = [h for _, h in complete_hashes]
        return _sha(raw)

    def persist_partial():
        for row in r['steps']:
            detail = row.pop('inflight_walk', None)
            if detail is None:
                continue
            try:
                name = 'walk-%d' % row['index']
                row['partial_walk_file'] = name + '.json'
                row['partial_walk_sha256'] = save(name, detail)
            except Exception as inner:
                row['partial_walk'] = dict(layers_completed=len(detail.get('layers', ())),
                                           persisted=False, reason=type(inner).__name__)

    try:
        auth = guard.verified(root, cases.KEY)
        ctrl, parent, ref, root140 = prereqs(cases, guard, root, entry_file, auth,
                                             new_pins=new_pins, plan=plan,
                                             admission_sha=admission_sha)
        r['execution_gate_sha256'] = c.digest(
            c.read_small(root / 'execution-gate.json', 16384, private=True))
        so = c.RUNTIME / 'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
        need(c.digest(c.read_small(so, 4 << 20)) == p.ref.OMP, 'wrong OpenMP')
        ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
        sys.path.insert(1, str(c.RUNTIME / 'omni'))
        cfg = dict(root=root, run=cases.RUN, steps=cases.STEPS, use_cache=cases.USE_CACHE,
                   do_decode=cases.DO_DECODE, ref=ref, root140=root140, guard=guard,
                   disposition=cases.DISPOSITION, saved=saved)

        def run(t, npu, lib, auth_, ctrl_, parent_, r_, save_, begin_):
            cfg['saved'] = saved
            _measure(cfg, t, npu, lib, auth_, ctrl_, parent_, r_, save_, deadline, begin_)

        with warnings.catch_warnings():
            warnings.filterwarnings('error', message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*')
            c.with_checked_runtime(r['runtime'], c.SDK.resolve(strict=True),
                                   lambda t, n, _p, _k, _l, lib: run(
                                       t, n, lib, auth, ctrl, parent, r, save, begin))
        need(auth() and time.monotonic() < deadline
             and r['runtime']['process_math_modes_restored'] is True
             and r['actual_positive_model_returns'] == r['sampler_updates'] == cases.STEPS
             and r['store_closed'] is True, 'expired or incomplete cleanup')
        if cases.DO_DECODE:
            need(r['full_clip'] is True and r['completed_clips'] == 1
                 and r['generation_nfe'] == cases.STEPS
                 and r['media']['model_media_verified'] is True
                 and r.get('decode_cann_pin_correction', {}).get('restored') is True
                 and r['decode'].get('cann_env_sha256') == guard.CANN
                 and r['clip']['sha256'] == C140_CLIP, 'incomplete decode evidence')
        else:
            need(r['completed_clips'] == 0 and r['full_clip'] is False
                 and r['generation_nfe'] is None, 'partial run must not claim a clip')
        r.update(completed=True, phase=cases.PHASE, disposition=cases.DISPOSITION)
    except Exception as exc:
        try:
            persist_partial()
        except Exception as error:
            r['partial_error'] = type(error).__name__
        r.update(error_type=type(exc).__name__, error=str(exc)[:700],
                 location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}'
                           for f in traceback.extract_tb(exc.__traceback__)[-8:]])
        c.write_new(root / 'private-error.txt', traceback.format_exc()[-9000:].encode())
    if complete_hashes:
        r['complete_step_sha256'] = [h for _, h in complete_hashes]
    r['wall_s'] = time.monotonic() - begin
    raw = _canon(r)
    need(len(raw) < (1 << 20), 'oversize bounded lean receipt')
    c.write_new(root / 'receipt.json', raw)
    return int(not r['completed'])


def entries_ok(cases):
    try:
        cases.manifest()
        return True
    except Exception:
        return False
