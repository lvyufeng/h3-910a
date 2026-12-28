"""C161: capture the real Q/K/V of one block for the fa_next kernel probe.

This is a new diagnostic worker in a new private root.  It copies the C150
source closure byte-for-byte (so the historical receipt/gate checks still
pass) and adds only the C161 cases/guard/admission/capture files.  It runs one
real block through the admitted C150 path and saves the exact Q/K/V handed to
attention, plus the measured path timings, into the private root.  It does not
change any pinned source, kernel, weight or configuration.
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

import c123_native_prefix as p
import c124_readonly_site as site
import c161_cases as cases
import c161_guard as guard
import c141_lean_runtime as runtime

c, need = p.c, p.need
RUN, SCOPE = cases.RUN, cases.SCOPE
ROOT = p.core.folder(cases.KEY)
LIMIT = cases.SECONDS


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canon(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def capture(t, npu, lib, auth, r, deadline, ctrl, parent, save, root, run):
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

        r['phase'] = 'capture_qkv'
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
            need(not captured and n_pad == 2, 'unexpected attention callback')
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
        r['block'] = dict(layer=0, tile=1024, wall_s=round(wall, 6),
                          attention_s=round(attention_s, 6), launches=len(disp.calls) - at,
                          counts=dict(counts), live_sha256=live, all_rows_sha256=allrows,
                          q_shape=list(captured['q'].shape), q_dtype=str(captured['q'].dtype),
                          k_shape=list(captured['k'].shape), v_shape=list(captured['v'].shape))

        # Save the exact unscaled Q/K/V handed to attention as CPU tensors.
        q = captured['q'].detach().to('cpu').contiguous()
        k = captured['k'].detach().to('cpu').contiguous()
        v = captured['v'].detach().to('cpu').contiguous()
        hashes = {}
        for name, tensor in (('q', q), ('k', k), ('v', v)):
            hashes[name] = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
        out_path = root / 'qkv_capture.pt'
        t.save({'q': q, 'k': k, 'v': v,
                'note': 'unscaled Q/K/V from block 0 of the real C150 path'},
               out_path)
        r['qkv_capture'] = dict(file=out_path.name, bytes=out_path.stat().st_size,
                                sha256=hashes, saved=True)
        del q, k, v, captured
        gc.collect()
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
             model_hash=site.MODEL, admission_sha256=_file_sha(root / cases.ADMISSION),
             steps=[], actual_positive_model_returns=0, sampler_updates=0,
             completed_clips=0, full_clip=False, production_admitted=False,
             cuda_compared=False, generation_nfe=None, completed=False, phase='gate',
             runtime={}, disposition=cases.DISPOSITION)
    saved = {}

    def save(name, value):
        raw = _canon(value)
        need(len(raw) < (1 << 20), 'oversize bounded probe file')
        c.write_new(root / (name + '.json'), raw)
        saved[name] = value
        return _sha(raw)

    plan = json.loads((root / cases.ADMISSION).read_text())
    admission_sha = _file_sha(root / cases.ADMISSION)
    entry_name = Path(__file__).name
    new_pins = {name: _file_sha(root / name) for name in cases.NEW_FILES if name != entry_name}
    try:
        auth = lambda: True
        ctrl, parent, ref, root140 = runtime.prereqs(cases, guard, root, __file__, auth,
                                                    new_pins=new_pins, plan=plan,
                                                    admission_sha=admission_sha)
        r['execution_gate_sha256'] = c.digest(
            c.read_small(root / 'execution-gate.json', 16384, private=True))
        so = c.RUNTIME / 'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0'
        need(c.digest(c.read_small(so, 4 << 20)) == p.ref.OMP, 'wrong OpenMP')
        ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
        sys.path.insert(1, str(c.RUNTIME / 'omni'))
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*')
            c.with_checked_runtime(r['runtime'], c.SDK.resolve(strict=True),
                                   lambda t, n, _p, _k, _l, lib: capture(
                                       t, n, lib, auth, r, deadline, ctrl, parent, save, root, RUN))
        need(r['runtime']['process_math_modes_restored'] is True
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
