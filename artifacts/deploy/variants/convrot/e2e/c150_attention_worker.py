"""C150: attention-path step decomposition probe on ts-58 physical card 0.

C149 measured the single global attention call at 1.004 s of a 1.759 s 910A block (57
percent).  That figure covers the whole `lean_attention` path, not only the sealed fa_v1
C109 kernel: the domain guard (q/k/v finiteness checks, the scaled-Q copy and the C134
refined certificate) plus `raw_call` (three `copy_to_nz` layout conversions, two NaN
fills, the fenced kernel launch, the unpack and the output checks).

Part 1 runs one whole block through the audited `long_block._once` and captures the real
q/k/v tensors handed to the attention callback.  Part 2 replays the same steps on those
tensors with a device sync after each step.  No pinned source, kernel, weight or
configuration is modified and nothing is adopted.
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
    from . import c150_cases as cases, c150_guard as guard
    from . import c141_lean_runtime as runtime
else:
    import c123_native_prefix as p
    import c124_readonly_site as site
    import c150_cases as cases
    import c150_guard as guard
    import c141_lean_runtime as runtime

c, need = p.c, p.need
RUN, SCOPE = cases.RUN, cases.SCOPE
ROOT = p.core.folder(cases.KEY)
LIMIT = cases.SECONDS
NEW_PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c150_guard.py': '7275d4ba64f321fedc23c486b629c3fbe23bfa8077ba4eecb0008d2fdc9506f4', 'c150_cases.py': 'bd011e795e9bc748e2a30b932fc5195a4dcebf878789c826f88415e6ba5369ef', 'c150-admission.json': 'f6f34fd3e75384ce3d31e0a4e7deecd916db79a5bd83b5cbafa72db1034a9f9b'}
ADMISSION_SHA = 'f6f34fd3e75384ce3d31e0a4e7deecd916db79a5bd83b5cbafa72db1034a9f9b'
PLAN = json.loads('{"authorization":"user_authorized_all_pinned_path_levers_2026-12-27","clip":"none","model_hash":"e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a","part1":"capture_real_q_k_v_of_one_block_through_long_block_once","part2":"replay_domain_guard_and_raw_call_steps_with_per_step_syncs","production_admitted":false,"question":"how_much_of_the_1.004_s_attention_call_is_certificate_and_layout_bookkeeping","reference":"c149_block_1.759s_attention_1.004s_projections_0.703s","request_sha256":"868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1","scope":"c150-attention-path-step-decomposition-probe","steps":0}\n')


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canon(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def profile_attention(t, op, q, k, v, deadline):
    """Replay the domain guard and raw_call steps with a device sync after each step."""
    ng = t.npu
    steps = {}
    t0 = time.monotonic()
    ok = all(x.shape == p.core.raw.G.shape and x.device == t.device('npu:0')
             and x.dtype == t.float16 and x.is_contiguous() and bool(x.isfinite().all())
             for x in (q, k, v))
    need(ok, 'wrong QKV')
    ng.synchronize()
    steps['qkv_isfinite_s'] = time.monotonic() - t0
    t0 = time.monotonic()
    s = (q * p.core.raw.q65.SCALE).contiguous()
    ng.synchronize()
    steps['q_scale_copy_s'] = time.monotonic() - t0
    t0 = time.monotonic()
    need(bool(s.isfinite().all()), 'nonfinite scaled Q')
    ng.synchronize()
    steps['scaled_q_isfinite_s'] = time.monotonic() - t0
    report = {}

    def check():
        need(op.guard() is True and time.monotonic() < deadline - 15
             and t.npu.current_device() == 0
             and int(t.npu.current_stream().npu_stream) == op.stream,
             'expired or changed stream')

    def prepare():
        p.ls._memory(t, runtime.w135.CERT_RESERVE_BYTES, p.ref.RESERVE, p.ref.LIMIT)

    t0 = time.monotonic()
    runtime.refined.certify(t, s, k, op.guard, report, live=p.core.L,
                            wide=p.fused.q100.wide, check=check, prepare=prepare)
    ng.synchronize()
    steps['refined_certificate_s'] = time.monotonic() - t0
    need(report.get('certified') is True, 'refined domain did not certify')
    t0 = time.monotonic()
    for name, x in zip(('q', 'k', 'v'), (s, k, v)):
        p.core.raw.f64.copy_to_nz(x, op.buf[name], p.core.raw.G)
    ng.synchronize()
    steps['copy_to_nz_s'] = time.monotonic() - t0
    t0 = time.monotonic()
    op.buf['o'].fill_(float('nan'))
    op.buf['l'].fill_(float('nan'))
    ng.synchronize()
    steps['nan_fills_s'] = time.monotonic() - t0
    t0 = time.monotonic()
    args = (op.fused, p.fused.site.SYM.encode(), 32,
            *(op.buf[n].data_ptr() for n in p.core.raw.f64.BODY))
    trace = {}
    p.core.raw.f64.FenceBridge(op.lib, ng.synchronize, args, op.stream, before=True, after=True,
                               trace=trace).fa910a_launch(*args, ctypes.c_void_p(op.stream))
    ng.synchronize()
    steps['kernel_launch_fence_s'] = time.monotonic() - t0
    need(trace == dict(pre_torch_fence=True, pre_raw_stream_sync_rc=0, launch_rc=0,
                       post_raw_stream_sync_rc=0), 'raw launch/fence failed')
    t0 = time.monotonic()
    out = p.core.raw.f64.torch_unpack(op.buf['o'], p.core.raw.G)
    ng.synchronize()
    steps['unpack_s'] = time.monotonic() - t0
    t0 = time.monotonic()
    need(bool(out.isfinite().all()) and bool(op.buf['l'].isfinite().all()),
         'nonfinite/incomplete full O/LSE')
    ng.synchronize()
    steps['output_checks_s'] = time.monotonic() - t0
    total = sum(steps.values())
    return dict(steps={name: round(value, 6) for name, value in steps.items()},
                total_s=round(total, 6),
                kernel_share=round(steps['kernel_launch_fence_s'] / total, 4),
                certificate_share=round(steps['refined_certificate_s'] / total, 4),
                bookkeeping_share=round(1.0 - steps['kernel_launch_fence_s'] / total, 4),
                score_abs_bound=report.get('cube_upper'),
                certificate_keys=sorted(report)[:16])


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

        r['phase'] = 'part1_capture_qkv'
        layout = p.ref.dit.Layout(734, 700, 356, 11200, 2)
        op = p.core._Primary(t, npu, lib, handles[0], auth, None)
        op.guard = auth
        op.fused = handles[1]
        x = io.embed(layout, rows['text'], *media)
        aux = p.core.fixture.prepare_inputs(t, st, x, md)
        captured = {}
        attention_s = 0.0
        z = {}

        def att(q, k, v, n_pad):
            nonlocal attention_s
            captured['q'], captured['k'], captured['v'] = q, k, v
            ng.synchronize()
            t0 = time.monotonic()
            y = runtime.lean_attention(t, op, 0, 0, q, k, v, n_pad, z, fused_proxy=fused_proxy)
            ng.synchronize()
            attention_s += time.monotonic() - t0
            return y

        at = len(disp.calls)
        ng.synchronize()
        t0 = time.monotonic()
        with st.layer(0) as layer:
            y, _, counts = p.core.lb._once(t, layer, x.clone(), *aux, att,
                                           tile=1024, collect=False, poison=False)
        ng.synchronize()
        wall = time.monotonic() - t0
        live, allrows = p.core.residual_words(t, y)
        r['part1_block'] = dict(layer=0, tile=1024, wall_s=round(wall, 6),
                                attention_s=round(attention_s, 6), launches=len(disp.calls) - at,
                                counts=dict(counts), live_sha256=live, all_rows_sha256=allrows,
                                q_shape=list(captured['q'].shape), q_dtype=str(captured['q'].dtype))
        del y

        r['phase'] = 'part2_attention_steps'
        r['part2_attention_steps'] = profile_attention(
            t, op, captured['q'], captured['k'], captured['v'], deadline)
        r['part2_reference'] = dict(
            measured_lean_attention_s=r['part1_block']['attention_s'],
            note='the replayed total carries one extra device sync per step')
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
             reference_910a=dict(source='C149', block_s=1.759, attention_s=1.004,
                                 projections_s=0.703))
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
