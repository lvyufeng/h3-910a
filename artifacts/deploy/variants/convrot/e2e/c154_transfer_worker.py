"""C154: eliminate the per-transfer host copy of the C118 bytes cache (probe).

The stream-pack analysis of C142 shows the measured 10.52 s/step "temporary copy + H2D" is
only about 1.03 s/step of real H2D (about 15 GB/s); the remaining about 9.49 s/step (about
474 s per clip) is `immutable_pack_cache._BytesCache.transfer` doing
`temp = bytearray(ent.payload)` before every `_put`, because `torch.frombuffer` wants a
writable buffer.  The payload is byte-identical on every step, so that copy is pure
overhead.

This probe builds the real packed payload of one transient block, then times two arms on
the real store: arm A copies into a fresh bytearray before `_put` (the current transfer),
arm B hands `_put` a buffer that was built once.  It checks that the device content of both
arms is identical.  No pinned source, kernel, weight or configuration is modified.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import signal
import statistics
import sys
import time
import traceback
import warnings
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from . import c123_native_prefix as p, c124_readonly_site as site
    from . import c154_cases as cases, c154_guard as guard
    from . import c141_lean_runtime as runtime
else:
    import c123_native_prefix as p
    import c124_readonly_site as site
    import c154_cases as cases
    import c154_guard as guard
    import c141_lean_runtime as runtime

c, need = p.c, p.need
RUN, SCOPE = cases.RUN, cases.SCOPE
ROOT = p.core.folder(cases.KEY)
LIMIT = cases.SECONDS
ROUNDS = 3
NEW_PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c154_guard.py': '8510673aa07ec49ac1140d360a3bd0adeea262ac63ececaea392522d3025928f', 'c154_cases.py': '2c64633ead6530051941e242eee85edeaf42465a0f3a4198ce4372425b7f99a1', 'c154-admission.json': 'd3d21f8524047c83bec4f3de8c0648191233aa65696fccea8521fc20f4d45ad6'}
ADMISSION_SHA = 'd3d21f8524047c83bec4f3de8c0648191233aa65696fccea8521fc20f4d45ad6'
PLAN = json.loads('{"arm_a":"current_bytearray_copy_then_put","arm_b":"prebuilt_buffer_then_put","authorization":"user_authorized_all_pinned_path_levers_2026-12-27","check":"device_content_of_both_arms_identical","clip":"none","model_hash":"e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a","production_admitted":false,"question":"how_much_of_the_10.52_s_per_step_is_the_per_transfer_bytearray_copy","reference":"c142_temp_copy_and_h2d_525.998s_of_which_h2d_sync_51.501s","request_sha256":"868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1","scope":"c154-cache-transfer-copy-elimination-probe","steps":0}\n')


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canon(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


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
        p.ref._head(st, t, auth)
        p.ls._memory(t, p.core.lb.workspace_bytes(p.core.N, p.core.N), p.ref.RESERVE, p.ref.LIMIT)
        ng.synchronize()
        r['store_setup_s'] = time.monotonic() - start

        r['phase'] = 'transfer_ab'
        index = p.ls.PERMANENT
        spans = [(name, span) for name, span in st._layers[index].items() if span.dtype == 'I8']
        need(len(spans) == 4, 'expected four I8 weight spans per block')
        results = []
        total_copy = total_put = total_a = total_b = 0.0
        total_bytes = 0
        for name, span in spans:
            raw = p.ls.read_span(st._fd, span)
            packed = p.ls.bp.pack_static_weight(raw, *span.shape)
            del raw
            payload = bytes(packed)
            buffer = bytearray(packed)
            del packed
            need(len(payload) == len(buffer) == span.size, 'packed extent')
            dest_a = st._allocate(name, span)
            dest_b = st._allocate(name, span)
            copy_times, put_a_times, put_b_times = [], [], []
            for _ in range(ROUNDS):
                ng.synchronize()
                t0 = time.monotonic()
                temp = bytearray(payload)
                ng.synchronize()
                copy_times.append(time.monotonic() - t0)
                t0 = time.monotonic()
                st._put(dest_a, temp)
                put_a_times.append(time.monotonic() - t0)
                del temp
                ng.synchronize()
                t0 = time.monotonic()
                st._put(dest_b, buffer)
                put_b_times.append(time.monotonic() - t0)
            ng.synchronize()
            identical = bool(t.equal(dest_a, dest_b))
            copy_s = statistics.median(copy_times)
            put_a_s = statistics.median(put_a_times)
            put_b_s = statistics.median(put_b_times)
            results.append(dict(name=name, bytes=int(span.size), shape=list(span.shape),
                                copy_only_s=round(copy_s, 6), put_with_copy_s=round(put_a_s, 6),
                                put_prebuilt_s=round(put_b_s, 6),
                                arm_a_s=round(copy_s + put_a_s, 6),
                                arm_b_s=round(put_b_s, 6),
                                saving_s=round(copy_s + put_a_s - put_b_s, 6),
                                device_identical=identical,
                                copy_rounds=[round(x, 6) for x in copy_times],
                                put_a_rounds=[round(x, 6) for x in put_a_times],
                                put_b_rounds=[round(x, 6) for x in put_b_times]))
            total_copy += copy_s
            total_put += put_b_s
            total_a += copy_s + put_a_s
            total_b += put_b_s
            total_bytes += int(span.size)
            del payload, buffer, dest_a, dest_b
            gc.collect()
        need(all(row['device_identical'] for row in results), 'arms produced different device bytes')
        blocks_per_step = len(st._layers) - p.ls.PERMANENT
        r['part1_transfer'] = dict(block_index=index, rounds=ROUNDS, spans=results,
                                   block_bytes=total_bytes,
                                   block_copy_s=round(total_copy, 6),
                                   block_put_prebuilt_s=round(total_put, 6),
                                   block_arm_a_s=round(total_a, 6),
                                   block_arm_b_s=round(total_b, 6),
                                   block_saving_s=round(total_a - total_b, 6))
        r['part2_projection'] = dict(
            streamed_blocks_per_step=blocks_per_step,
            per_step_saving_s=round((total_a - total_b) * blocks_per_step, 3),
            per_step_arm_a_s=round(total_a * blocks_per_step, 3),
            per_step_arm_b_s=round(total_b * blocks_per_step, 3),
            per_clip_saving_s=round((total_a - total_b) * blocks_per_step * 50, 1),
            note='projection assumes the same packed payload for all forty streamed blocks '
                 'and fifty steps, as C142 measured (fills=[1]*10+[50]*40)')
    ng.synchronize()
    r['store_closed'] = st._plan.closed and not st._slots and not st._regs
    need(r['store_closed'] is True, 'store resources not released')
    st = disp = handles = ops = src = cap = None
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
             reference_910a=dict(source='C142', temp_copy_and_h2d_s=525.998,
                                 h2d_sync_s=51.501, steps=50))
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
