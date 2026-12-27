"""C149: projection-step and block decomposition probe on ts-58 physical card 0.

The user authorized every pinned-path optimization lever on 2026-12-27.  Before changing
anything this probe decomposes one 910A block further:

* part 1 replays the pinned `block_projections.ResidentProjection.__call__` steps for all
  four projections of one block with a device sync after every step, so the activation
  rotation/quantisation, the input transpose, the sealed INT8 kernel launch, the output
  transpose, the dequantisation, the word store and the final concatenation are timed
  separately;
* part 2 runs one whole block through the audited `long_block._once` with the single
  global attention call timed separately.

No pinned source, kernel, weight or configuration is modified and nothing is adopted.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import signal
import sys
import time
import traceback
import warnings
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from . import c123_native_prefix as p, c124_readonly_site as site
    from . import c149_cases as cases, c149_guard as guard
    from . import c141_lean_runtime as runtime
    from . import block_projections as bp
else:
    import c123_native_prefix as p
    import c124_readonly_site as site
    import c149_cases as cases
    import c149_guard as guard
    import c141_lean_runtime as runtime
    import block_projections as bp

c, need = p.c, p.need
RUN, SCOPE = cases.RUN, cases.SCOPE
ROOT = p.core.folder(cases.KEY)
LIMIT = cases.SECONDS
SEED = 20261227
NEW_PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c149_guard.py': '29b28fd3c16f1ddba1aa6f3ffaa5bc3097b5f0dc4333e17d92b96f233962df52', 'c149_cases.py': '685ff0a6bbe871d126b6354bd883933a8f15947f7cb46117f7d18fc265629a10', 'c149-admission.json': 'a0181ee2ddd6da3149c265d9c2ff35a65349482a50af679f85202cbd2b1e10a9'}
ADMISSION_SHA = 'a0181ee2ddd6da3149c265d9c2ff35a65349482a50af679f85202cbd2b1e10a9'
PLAN = json.loads('{"authorization":"user_authorized_all_pinned_path_levers_2026-12-27","clip":"none","model_hash":"e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a","part1":"replay_pinned_resident_projection_steps_with_per_step_syncs","part2":"one_block_via_long_block_once_with_separately_timed_global_attention","production_admitted":false,"question":"where_do_the_10_to_13_ms_per_projection_launch_and_the_1.94_s_block_go","reference":"c147_4090_block_56.5ms_and_c148_block_1.94s_projections_0.59s","request_sha256":"868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1","scope":"c149-projection-step-and-block-decomposition-probe","steps":0}\n')


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canon(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def profile_projection(t, npu, st, layer, key, x):
    """Replay the pinned projection steps with a device sync after each step."""
    ng = t.npu
    s = bp.SPECS[key]
    handle, symbol = st._regs[key]
    slot = layer._slot()
    packed = slot[s.layer + '.weight']
    weights_scale = slot[s.layer + '.weight_scale']
    aux = st._aux
    lane = bp.lane
    common = bp.common
    rows_per_launch = bp.M
    steps = dict(activation_math_s=0.0, input_transpose_s=0.0, kernel_launch_sync_s=0.0,
                 output_transpose_s=0.0, dequant_s=0.0, word_store_s=0.0, concat_s=0.0)
    outputs = []
    launches = 0
    for start in range(0, x.shape[0], rows_per_launch):
        block = x[start:start + rows_per_launch]
        live = len(block)
        if live != rows_per_launch:
            block = t.nn.functional.pad(block, (0, 0, 0, rows_per_launch - live))
        t0 = time.monotonic()
        q, scale = lane._activation_math(t, block)
        ng.synchronize()
        steps['activation_math_s'] += time.monotonic() - t0
        t0 = time.monotonic()
        a = q.view(rows_per_launch, s.k // 32, 32).transpose(0, 1).contiguous()
        ng.synchronize()
        steps['input_transpose_s'] += time.monotonic() - t0
        t0 = time.monotonic()
        y = t.empty((s.n // 16, rows_per_launch, 16), device=x.device, dtype=t.int32)
        args = (a, packed, *aux, y)
        common.exact_gm_operands(
            t, npu, args,
            ((s.k // 32, rows_per_launch, 32), (s.n // 64, s.k // 32, 64, 32),
             (32,), (32,), (s.n // 16, rows_per_launch, 16)))
        stream = ctypes.c_void_p(ng.current_stream().npu_stream)
        need(st._fenced.fa910a_launch(handle, symbol, s.blocks,
                                      *(z.data_ptr() for z in args), stream) == 0, 'i8 launch')
        need(st._fenced.fa910a_sync(stream) == 0, 'i8 stream sync')
        ng.synchronize()
        steps['kernel_launch_sync_s'] += time.monotonic() - t0
        t0 = time.monotonic()
        acc = y.transpose(0, 1).contiguous().view(rows_per_launch, s.n)
        ng.synchronize()
        steps['output_transpose_s'] += time.monotonic() - t0
        t0 = time.monotonic()
        f = acc.float().mul_(scale.view(rows_per_launch, 1)).mul_(weights_scale.view(1, s.n)).add_(0.0)
        ng.synchronize()
        steps['dequant_s'] += time.monotonic() - t0
        t0 = time.monotonic()
        out = lane.word_store(t, f)
        ng.synchronize()
        steps['word_store_s'] += time.monotonic() - t0
        outputs.append(out[:live])
        launches += 1
    t0 = time.monotonic()
    full = outputs[0] if len(outputs) == 1 else t.cat(outputs)
    ng.synchronize()
    steps['concat_s'] += time.monotonic() - t0
    total = sum(steps.values())
    return dict(key=key, k=int(s.k), n=int(s.n), rows=int(x.shape[0]), launches=launches,
                rows_per_launch=int(rows_per_launch), steps={k: round(v, 6) for k, v in steps.items()},
                total_s=round(total, 6),
                per_launch_ms=round(1000 * total / max(launches, 1), 4),
                kernel_share=round(steps['kernel_launch_sync_s'] / total, 4),
                out_shape=list(full.shape), out_dtype=str(full.dtype))


def probe(t, npu, lib, auth, r, deadline, ctrl, parent, save, root, run):
    ng = t.npu
    fused_proxy = runtime.w135._FusedProxy(deadline)
    ops = runtime._scope_local(p.old.load, root, run)(t, auth)
    src = p.w.preparing(t, auth)
    r['phase'] = 'conditioning'
    start = time.monotonic()
    rows = runtime._scope_local(p.w.condition, root, run)(t, auth, save, ctrl)
    r['producer_s'] = time.monotonic() - start
    cap, media, md, clocks = p.old._capture_front(t, src, rows, auth, ctrl['c110']['setup'], r)
    need(all(parent[k] == r[k] for k in ('native_tables', 'model_role_f64le', 'inverse_sha256',
                                         'unique_f32le', 'position_fp32_sha256',
                                         'augmented_anchor_sha256', 'live_noise')),
         'different genuine first request rows')
    state = p.old._state(ops, cap)
    del rows['raw'], rows['pair']
    gc.collect()
    ng.synchronize()
    r['phase'] = 'store_setup'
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
        p.ls._memory(t, p.core.lb.workspace_bytes(p.core.N, p.core.N), p.ref.RESERVE, p.ref.LIMIT)
        ng.synchronize()
        r['store_setup_s'] = time.monotonic() - start

        r['phase'] = 'part1_projection_steps'
        part1 = []
        with st.layer(0) as layer:
            for key, width in (('qkv', p.core.lb.H), ('out', p.core.lb.HEADS * p.core.lb.D),
                               ('fc1', p.core.lb.H), ('fc2', p.core.lb.F)):
                gen = t.Generator().manual_seed(SEED)
                u = (t.randn((p.core.N, width), generator=gen, dtype=t.float32) * 0.05)
                u = bp.lane._bf16_rne(t, u.to(t.device('npu:0')).contiguous(), False)
                part1.append(profile_projection(t, npu, st, layer, key, u))
                del u
        r['part1_projection_steps'] = part1
        r['part1_totals'] = {k: round(sum(row['steps'][k] for row in part1), 6)
                             for k in part1[0]['steps']}
        r['part1_total_s'] = round(sum(row['total_s'] for row in part1), 6)

        r['phase'] = 'part2_block_with_timed_attention'
        layout = p.ref.dit.Layout(734, 700, 356, 11200, 2)
        op = p.core._Primary(t, npu, lib, handles[0], auth, None)
        op.guard = auth
        op.fused = handles[1]
        x = io.embed(layout, rows['text'], *media)
        aux = p.core.fixture.prepare_inputs(t, st, x, md)
        part2 = []
        for i in (0, 1):
            attention_s = 0.0
            z = {}

            def att(q, k, v, n_pad, _i=i, _z=z):
                nonlocal attention_s
                ng.synchronize()
                t0 = time.monotonic()
                y = runtime.lean_attention(t, op, 0, _i, q, k, v, n_pad, _z,
                                           fused_proxy=fused_proxy)
                ng.synchronize()
                attention_s += time.monotonic() - t0
                return y

            at = len(disp.calls)
            ng.synchronize()
            t0 = time.monotonic()
            with st.layer(i) as layer:
                y, _, counts = p.core.lb._once(t, layer, x.clone(), *aux, att,
                                               tile=1024, collect=False, poison=False)
            ng.synchronize()
            wall = time.monotonic() - t0
            live, allrows = p.core.residual_words(t, y)
            part2.append(dict(layer=i, tile=1024, wall_s=round(wall, 6),
                              attention_s=round(attention_s, 6), launches=len(disp.calls) - at,
                              counts=dict(counts), live_sha256=live, all_rows_sha256=allrows))
            del y
        r['part2_block_with_timed_attention'] = part2
        r['part2_derived'] = dict(
            block_wall_s=part2[0]['wall_s'],
            attention_s=part2[0]['attention_s'],
            projections_instrumented_s=r['part1_total_s'],
            elementwise_and_assembly_s=round(part2[0]['wall_s'] - part2[0]['attention_s']
                                             - r['part1_total_s'], 6),
            note='projections_instrumented_s carries one extra device sync per step, so the '
                 'residual is a lower bound on elementwise/assembly time')
    ng.synchronize()
    r['store_closed'] = st._plan.closed and not st._slots and not st._regs
    need(r['store_closed'] is True, 'store resources not released')
    st = io = disp = handles = ops = src = cap = None
    gc.collect()
    if hasattr(ng, 'empty_cache'):
        ng.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--diagnostic', required=True, action='store_true')
    parser.parse_args()
    root = ROOT
    need(root == Path('/home/h3-convrot-i8-' + RUN) and runtime.entries_ok(cases), 'wrong lean root')
    c.check_private_runtime_root(root, __file__)
    need(c.read_small(root / 'launcher-started', 64, private=True) == (RUN + '\n').encode(),
         'wrong lean launcher marker')
    c.write_new(root / 'attempt.json', json.dumps(dict(run_id=RUN, pid=os.getpid())).encode())
    signal.signal(signal.SIGTERM, c.stop_on_term)
    for key, name in (('HF_HOME', 'hf'), ('HF_MODULES_CACHE', 'hf_modules')):
        path = root / name
        need(os.environ.get(key) in (None, str(path)), 'foreign HF cache')
        path.mkdir(mode=0o700, exist_ok=False)
        need(c.private_dir(path), 'untrusted private cache')
        os.environ[key] = str(path)
    begin = time.monotonic()
    deadline = begin + LIMIT
    r = dict(run_id=RUN, scope=SCOPE, case_key=cases.KEY, request_sha256=site.REQUEST,
             model_hash=site.MODEL, admission_sha256=ADMISSION_SHA, steps=[],
             actual_positive_model_returns=0, sampler_updates=0, completed_clips=0,
             full_clip=False, production_admitted=False, cuda_compared=False,
             generation_nfe=None, completed=False, phase='gate', runtime={},
             disposition=cases.DISPOSITION,
             reference_4090=dict(source='C147 isolated single worker', block_s=0.0565),
             reference_910a=dict(source='C148', block_s=1.94, projections_s=0.590))
    saved = {}

    def save(name, value):
        raw = _canon(value)
        need(len(raw) < (1 << 20), 'oversize bounded probe file')
        c.write_new(root / (name + '.json'), raw)
        saved[name] = value
        return _sha(raw)

    try:
        auth = guard.verified(root, cases.KEY)
        ctrl, parent, ref, root140 = runtime.prereqs(cases, guard, root, __file__, auth,
                                                    new_pins=NEW_PINS, plan=PLAN,
                                                    admission_sha=ADMISSION_SHA)
        r['execution_gate_sha256'] = c.digest(
            c.read_small(root / 'execution-gate.json', 16384, private=True))
        so = c.RUNTIME / 'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
        need(c.digest(c.read_small(so, 4 << 20)) == p.ref.OMP, 'wrong OpenMP')
        ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
        sys.path.insert(1, str(c.RUNTIME / 'omni'))
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*')
            c.with_checked_runtime(r['runtime'], c.SDK.resolve(strict=True),
                                   lambda t, n, _p, _k, _l, lib: probe(
                                       t, n, lib, auth, r, deadline, ctrl, parent, save, root, RUN))
        need(auth() and time.monotonic() < deadline
             and r['runtime']['process_math_modes_restored'] is True
             and r['store_closed'] is True, 'expired or incomplete cleanup')
        need(r['completed_clips'] == 0 and r['full_clip'] is False and r['generation_nfe'] is None,
             'probe must not claim a clip')
        r.update(completed=True, phase=cases.PHASE)
    except Exception as exc:
        r.update(error_type=type(exc).__name__, error=str(exc)[:700],
                 location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}'
                           for f in traceback.extract_tb(exc.__traceback__)[-8:]])
        c.write_new(root / 'private-error.txt', traceback.format_exc()[-9000:].encode())
    r['wall_s'] = time.monotonic() - begin
    raw = _canon(r)
    need(len(raw) < (1 << 20), 'oversize probe receipt')
    c.write_new(root / 'receipt.json', raw)
    return int(not r['completed'])


if __name__ == '__main__':
    raise SystemExit(main())
