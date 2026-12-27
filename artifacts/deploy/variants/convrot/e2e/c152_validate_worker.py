"""C152: validated fast finiteness guard and faithful A/B probe on ts-58 physical card 0.

C151 rejected the candidate for two reasons: `abs().amax() <= 65504` and `vector_norm`
accepted a planted inf and a planted NaN on this 910A, and my hand-written raw_call
replica produced different output digests than the production call.

C152 therefore:

* part 1 runs one whole block through the audited `long_block._once` and captures the real
  q/k/v handed to the attention callback;
* part 2 times five finiteness formulations on those tensors, plants an inf and a NaN, and
  records both the accept/reject verdict and the raw reduction scalar for each;
* part 3 runs a control A/B (baseline versus baseline) and a candidate A/B (baseline
  versus a fast domain guard), with **both arms calling the real production
  `p.fused.raw_call`**, and compares wall time, output digests and the maximum absolute
  difference, so kernel run-to-run nondeterminism can be separated from a real change.

No pinned source, kernel, weight or configuration is modified.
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
    from . import c152_cases as cases, c152_guard as guard
    from . import c141_lean_runtime as runtime
else:
    import c123_native_prefix as p
    import c124_readonly_site as site
    import c152_cases as cases
    import c152_guard as guard
    import c141_lean_runtime as runtime

c, need = p.c, p.need
RUN, SCOPE = cases.RUN, cases.SCOPE
ROOT = p.core.folder(cases.KEY)
LIMIT = cases.SECONDS
FP16_MAX = 65504.0
NEW_PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c152_guard.py': 'a1983192abc419a5412495c8a6ba4587cf2b0c93b660b44ba92218fec0867b76', 'c152_cases.py': '2099dc4a0dc31b3086dfb05ca280bc1c449981885da985be636b840df5da6726', 'c152-admission.json': '714430da793bf514a655e1abb111c649fd09086f5c73dd7e6829cda4ce2693b3'}
ADMISSION_SHA = '714430da793bf514a655e1abb111c649fd09086f5c73dd7e6829cda4ce2693b3'
PLAN = json.loads('{"authorization":"user_authorized_all_pinned_path_levers_2026-12-27","clip":"none","model_hash":"e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a","part1":"capture_real_q_k_v_of_one_block","part2":"time_and_validate_finiteness_formulations_with_planted_inf_and_nan","part3":"control_ab_baseline_vs_baseline_and_candidate_ab_with_real_raw_call","production_admitted":false,"question":"which_single_pass_finiteness_check_rejects_planted_inf_and_nan_and_is_faster","reference":"c150_isfinite_0.789s_c151_abs_amax_accepted_planted_values","request_sha256":"868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1","scope":"c152-validated-finiteness-guard-and-faithful-ab-probe","steps":0}\n')
NEW_PINS = {}
ADMISSION_SHA = 'PENDING'
PLAN = {}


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


def _max_abs_diff(t, a, b):
    return float((a.float() - b.float()).abs().amax())


def _finite_isfinite_all(t, x):
    return bool(x.isfinite().all()), None


def _finite_abs_sum_fp32(t, x):
    scalar = x.abs().sum(dtype=t.float32)
    return bool(scalar.isfinite()), float(scalar)


def _finite_sum_fp32(t, x):
    scalar = x.sum(dtype=t.float32)
    return bool(scalar.isfinite()), float(scalar)


def _finite_abs_amax_isfinite(t, x):
    scalar = x.abs().amax()
    return bool(scalar.isfinite()), float(scalar)


def _finite_abs_amax_compare(t, x):
    scalar = x.abs().amax()
    return bool(scalar <= FP16_MAX), float(scalar)


FORMULATIONS = (('isfinite_all', _finite_isfinite_all),
                ('abs_sum_fp32', _finite_abs_sum_fp32),
                ('sum_fp32', _finite_sum_fp32),
                ('abs_amax_isfinite', _finite_abs_amax_isfinite),
                ('abs_amax_compare', _finite_abs_amax_compare))


def validate_formulations(t, tensors, r):
    ng = t.npu
    rows = []
    for name, fn in FORMULATIONS:
        per = []
        for label, x in tensors:
            ng.synchronize()
            t0 = time.monotonic()
            accepted, scalar = fn(t, x)
            ng.synchronize()
            per.append(dict(tensor=label, seconds=round(time.monotonic() - t0, 6),
                            accepted=accepted, scalar=scalar))
        rows.append(dict(formulation=name, total_s=round(sum(z['seconds'] for z in per), 6),
                         detail=per))
    base = tensors[0][1]
    planted = []
    for label, value in (('inf', float('inf')), ('nan', float('nan'))):
        bad = base.clone()
        bad[0, 0, 0, 0] = value
        results = {}
        for name, fn in FORMULATIONS:
            accepted, scalar = fn(t, bad)
            results[name] = dict(accepted=accepted, scalar=scalar)
        planted.append(dict(planted=label, results=results))
        del bad
    r['part2_formulations'] = rows
    r['part2_planted'] = planted
    valid = []
    for name, fn in FORMULATIONS:
        if all(not entry['results'][name]['accepted'] for entry in planted):
            total = next(z['total_s'] for z in rows if z['formulation'] == name)
            valid.append((total, name))
    valid.sort()
    r['part2_valid'] = [name for _, name in valid]
    r['part2_fastest_valid'] = valid[0][1] if valid else None


def fast_domain(t, op, q, k, v, n_pad, report, deadline, check_fn):
    """Same guard as c135 `_FusedProxy.domain`, with the validated finiteness check."""
    need(n_pad == 2 and op.guard() and all(
        x.shape == p.core.raw.G.shape and x.device == t.device('npu:0')
        and x.dtype == t.float16 and x.is_contiguous() and check_fn(t, x)[0]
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

        r['phase'] = 'part2_validate'
        q, k, v = captured['q'], captured['k'], captured['v']
        validate_formulations(t, (('q', q), ('k', k), ('v', v)), r)
        fastest = r['part2_fastest_valid']
        check_fn = dict(FORMULATIONS).get(fastest, _finite_isfinite_all)

        r['phase'] = 'part3_ab'
        trials = []
        for trial in range(3):
            row = dict(trial=trial)
            ng.synchronize()
            t0 = time.monotonic()
            first = runtime.lean_attention(t, op, 0, 0, q, k, v, 2, {}, fused_proxy=fused_proxy)
            ng.synchronize()
            first_s = time.monotonic() - t0
            first_sha = _digest(t, first)
            first_copy = first.clone()
            ng.synchronize()
            t0 = time.monotonic()
            second = runtime.lean_attention(t, op, 0, 0, q, k, v, 2, {}, fused_proxy=fused_proxy)
            ng.synchronize()
            second_s = time.monotonic() - t0
            second_sha = _digest(t, second)
            row.update(control=dict(first_s=round(first_s, 6), second_s=round(second_s, 6),
                                    identical=first_sha == second_sha,
                                    max_abs_diff=_max_abs_diff(t, first_copy, second)))
            ng.synchronize()
            t0 = time.monotonic()
            report = {}
            scaled = fast_domain(t, op, q, k, v, 2, report, deadline, check_fn)
            candidate = p.fused.raw_call(op, op.fused, p.fused.site.SYM, scaled, k, v)
            ng.synchronize()
            candidate_s = time.monotonic() - t0
            candidate_sha = _digest(t, candidate)
            row.update(candidate=dict(seconds=round(candidate_s, 6), sha256=candidate_sha,
                                      identical_to_control=candidate_sha == first_sha,
                                      max_abs_diff=_max_abs_diff(t, first_copy, candidate),
                                      guard=fastest))
            row['speedup_vs_control_first'] = round(first_s / candidate_s, 4)
            trials.append(row)
            del first, second, first_copy, candidate, scaled
        r['part3_trials'] = trials
        control_identical = [z['control']['identical'] for z in trials]
        r['part3_summary'] = dict(
            guard=fastest,
            control_mean_s=round(sum(z['control']['first_s'] for z in trials) / len(trials), 6),
            candidate_mean_s=round(sum(z['candidate']['seconds'] for z in trials) / len(trials), 6),
            control_bitwise_identical=control_identical,
            candidate_bitwise_identical=[z['candidate']['identical_to_control'] for z in trials],
            control_max_abs_diff=max(z['control']['max_abs_diff'] for z in trials),
            candidate_max_abs_diff=max(z['candidate']['max_abs_diff'] for z in trials))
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
             reference_910a=dict(source='C150/C151', block_s=2.03, attention_s=1.009,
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
