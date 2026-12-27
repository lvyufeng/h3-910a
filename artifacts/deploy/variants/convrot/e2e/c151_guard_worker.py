"""C151: cheap finiteness-guard candidate for the attention path on ts-58 physical card 0.

C150 measured the attention call at 1.009 s of which the sealed fa_v1 C109 kernel is only
0.497 s, while four `isfinite().all()` validation checks cost 0.789 s per block.  Those
checks never take part in a numeric result.  This probe:

* part 1 runs one whole block through the audited `long_block._once` and captures the
  real q/k/v handed to the attention callback;
* part 2 times equivalent single-pass finiteness formulations on those tensors and plants
  an inf and a NaN to confirm each formulation still rejects them;
* part 3 runs the baseline attention call and a candidate whose guards use the cheapest
  equivalent formulation, on the same tensors, and compares wall time and output digests.

No pinned source, kernel, weight or configuration is modified; the candidate lives only in
this diagnostic worker.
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
    from . import c151_cases as cases, c151_guard as guard
    from . import c141_lean_runtime as runtime
else:
    import c123_native_prefix as p
    import c124_readonly_site as site
    import c151_cases as cases
    import c151_guard as guard
    import c141_lean_runtime as runtime

c, need = p.c, p.need
RUN, SCOPE = cases.RUN, cases.SCOPE
ROOT = p.core.folder(cases.KEY)
LIMIT = cases.SECONDS
NEW_PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c151_guard.py': '6035e2b3312d8225c76c81e18264087a64a464a52e4386e4bb64289e1f0da228', 'c151_cases.py': '6bf8a45f0fc4892556f49eaa338d5c911d93649bf477abd8c5acd08800de427c', 'c151-admission.json': 'ee93009fd238f2f1457a4c4d845c45a6d4d28ae8dff132f7a0b164457506232b'}
ADMISSION_SHA = 'ee93009fd238f2f1457a4c4d845c45a6d4d28ae8dff132f7a0b164457506232b'
PLAN = json.loads('{"authorization":"user_authorized_all_pinned_path_levers_2026-12-27","clip":"none","model_hash":"e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a","part1":"capture_real_q_k_v_of_one_block","part2":"time_equivalent_finiteness_formulations_and_plant_inf_nan","part3":"baseline_vs_candidate_attention_wall_and_output_digest","production_admitted":false,"question":"which_single_pass_finiteness_check_is_equivalent_and_much_faster","reference":"c150_attention_1.009s_kernel_0.497s_isfinite_0.789s","request_sha256":"868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1","scope":"c151-cheap-finiteness-guard-candidate-probe","steps":0}\n')
FP16_MAX = 65504.0


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canon(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def _digest(t, x):
    h = hashlib.sha256()
    flat = x.detach().reshape(-1).contiguous()
    for start in range(0, flat.numel(), 1 << 22):
        h.update(flat[start:start + (1 << 22)].cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _finite_isfinite(t, x):
    return bool(x.isfinite().all())


def _finite_absmax(t, x):
    return bool(x.abs().amax() <= FP16_MAX)


def _finite_norm(t, x):
    return bool(t.linalg.vector_norm(x, dtype=t.float32).isfinite())


FORMULATIONS = (('isfinite_all', _finite_isfinite),
                ('abs_amax', _finite_absmax),
                ('vector_norm_fp32', _finite_norm))


def time_formulations(t, tensors, r):
    ng = t.npu
    rows = []
    for name, fn in FORMULATIONS:
        per = []
        for label, x in tensors:
            ng.synchronize()
            t0 = time.monotonic()
            ok = fn(t, x)
            ng.synchronize()
            per.append(dict(tensor=label, seconds=round(time.monotonic() - t0, 6), accepted=ok))
        rows.append(dict(formulation=name, total_s=round(sum(z['seconds'] for z in per), 6),
                         detail=per))
    planted = []
    base = tensors[0][1]
    for label, value in (('inf', float('inf')), ('nan', float('nan'))):
        bad = base.clone()
        bad[0, 0, 0, 0] = value
        planted.append(dict(planted=label,
                            results={name: fn(t, bad) for name, fn in FORMULATIONS}))
        del bad
    r['part2_formulations'] = rows
    r['part2_planted'] = planted


def fast_domain(t, op, q, k, v, n_pad, report, deadline):
    """Same guard as c135 `_FusedProxy.domain`, with single-pass finiteness checks."""
    need(n_pad == 2 and op.guard() and all(
        x.shape == p.core.raw.G.shape and x.device == t.device('npu:0')
        and x.dtype == t.float16 and x.is_contiguous() and _finite_absmax(t, x)
        for x in (q, k, v)), 'wrong QKV')
    s = (q * p.core.raw.q65.SCALE).contiguous()

    def check():
        need(op.guard() is True and time.monotonic() < deadline - 15
             and t.npu.current_device() == 0
             and int(t.npu.current_stream().npu_stream) == op.stream,
             'expired or changed stream')

    def prepare():
        p.ls._memory(t, runtime.w135.CERT_RESERVE_BYTES, p.ref.RESERVE, p.ref.LIMIT)

    runtime.refined.certify(t, s, k, op.guard, report, live=p.core.L,
                            wide=p.fused.q100.wide, check=check, prepare=prepare)
    need(report.get('certified') is True, 'refined domain did not certify')
    return s


def fast_raw_call(t, op, s, k, v):
    """Same launch as c107 `raw_call`, with single-pass output finiteness checks."""
    ng = t.npu
    need(op.guard() and int(ng.current_stream().npu_stream) == op.stream
         and ng.current_device() == 0, 'expired/changed stream')
    for name, x in zip(('q', 'k', 'v'), (s, k, v)):
        p.core.raw.f64.copy_to_nz(x, op.buf[name], p.core.raw.G)
    op.buf['o'].fill_(float('nan'))
    op.buf['l'].fill_(float('nan'))
    trace = {}
    args = (op.fused, p.fused.site.SYM.encode(), 32,
            *(op.buf[n].data_ptr() for n in p.core.raw.f64.BODY))
    p.core.raw.f64.FenceBridge(op.lib, ng.synchronize, args, op.stream, before=True, after=True,
                               trace=trace).fa910a_launch(*args, ctypes.c_void_p(op.stream))
    ng.synchronize()
    need(trace == dict(pre_torch_fence=True, pre_raw_stream_sync_rc=0, launch_rc=0,
                       post_raw_stream_sync_rc=0), 'raw launch/fence failed')
    out = p.core.raw.f64.torch_unpack(op.buf['o'], p.core.raw.G)
    need(_finite_absmax(t, out) and bool(op.buf['l'].abs().amax().isfinite()),
         'nonfinite/incomplete full O/LSE')
    return out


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
                                q_shape=list(captured['q'].shape),
                                q_dtype=str(captured['q'].dtype))
        del y

        r['phase'] = 'part2_formulations'
        q, k, v = captured['q'], captured['k'], captured['v']
        time_formulations(t, (('q', q), ('k', k), ('v', v)), r)

        r['phase'] = 'part3_baseline_vs_candidate'
        trials = []
        for trial in range(3):
            ng.synchronize()
            t0 = time.monotonic()
            base_row = {}
            baseline = runtime.lean_attention(t, op, 0, 0, q, k, v, 2, base_row,
                                              fused_proxy=fused_proxy)
            ng.synchronize()
            baseline_s = time.monotonic() - t0
            baseline_sha = _digest(t, baseline)
            ng.synchronize()
            t0 = time.monotonic()
            report = {}
            scaled = fast_domain(t, op, q, k, v, 2, report, deadline)
            candidate = fast_raw_call(t, op, scaled, k, v)
            ng.synchronize()
            candidate_s = time.monotonic() - t0
            candidate_sha = _digest(t, candidate)
            trials.append(dict(trial=trial, baseline_s=round(baseline_s, 6),
                               candidate_s=round(candidate_s, 6),
                               baseline_sha256=baseline_sha, candidate_sha256=candidate_sha,
                               identical=baseline_sha == candidate_sha,
                               speedup=round(baseline_s / candidate_s, 4)))
            del baseline, candidate, scaled
        r['part3_trials'] = trials
        r['part3_summary'] = dict(
            baseline_mean_s=round(sum(z['baseline_s'] for z in trials) / len(trials), 6),
            candidate_mean_s=round(sum(z['candidate_s'] for z in trials) / len(trials), 6),
            all_identical=all(z['identical'] for z in trials))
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
             reference_910a=dict(source='C150', block_s=2.030, attention_s=1.009,
                                 kernel_s=0.497, isfinite_s=0.789))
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
