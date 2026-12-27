"""C148: single-layer tile and ConvRot INT8 projection scaling probe on ts-58 card 0.

C147 measured one isolated RTX 4090 worker at 2.823 s per DiT step (about 56.5 ms per
block) while the 910A single-card path needs 135.95 s per step (about 2.69 s per block,
52 INT8 launches per block).  This probe separates per-launch fixed cost from kernel
work with the real store weights and the genuine first-request rows:

* part A runs one whole block through the admitted `long_block._once` at the two
  admitted tile sizes 1024 and 512 (plus one 1024 repeat for run-to-run variance) and
  records wall time, launch counts and the output row digests;
* part B calls the same store projection for one block at 64/256/1024/2048/4096/12992
  rows per launch, recording wall time, launches and the concatenated output digest.

Diagnostic only: no DiT step series, no terminal rows, no clip, no change to any pinned
source, kernel, weight or configuration.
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
    from . import c148_cases as cases, c148_guard as guard
    from . import c141_lean_runtime as runtime
else:
    import c123_native_prefix as p
    import c124_readonly_site as site
    import c148_cases as cases
    import c148_guard as guard
    import c141_lean_runtime as runtime

c, need = p.c, p.need
RUN, SCOPE = cases.RUN, cases.SCOPE
ROOT = p.core.folder(cases.KEY)
LIMIT = cases.SECONDS
LAYERS_A = (0, 1)
TILES_A = (1024, 512)
ROWS_PER_LAUNCH = (64, 256, 1024, 2048, 4096, 12992)
SEED = 20261227
NEW_PINS = {'c141_lean_runtime.py': 'd3e80a4b8d3118463146d032050d79506a06a81bc11507f1911ab5d20a79c238', 'c148_guard.py': '3189ad856379adc246e3049003e1a83806dedbc5f86da4254487ef4a6a49cf59', 'c148_cases.py': '774cdeebc82dd1e54fda4f96373548706fef20afa8ad397acb8b130bb36b8e35', 'c148-admission.json': '79eca66b1777fdab9b749964e16470e254cee826f8bde15b08653288a0077efa'}
ADMISSION_SHA = '79eca66b1777fdab9b749964e16470e254cee826f8bde15b08653288a0077efa'
PLAN = json.loads('{"clip":"none","model_hash":"e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a","part_a":"whole_block_at_admitted_tiles_1024_and_512_with_row_sha256","part_b":"raw_convrot_int8_projections_at_64_256_1024_2048_4096_and_12992_rows_per_launch","production_admitted":false,"question":"is_the_910a_per_block_cost_dominated_by_per_launch_overhead_or_by_kernel_work","reference":"c147_isolated_4090_single_worker_2.823_s_per_step","request_sha256":"868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1","scope":"c148-layer-tile-and-projection-scaling-probe","steps":0}\n')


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
        io = p.ref._head(st, t, auth)
        p.ls._memory(t, p.core.lb.workspace_bytes(p.core.N, p.core.N), p.ref.RESERVE, p.ref.LIMIT)
        ng.synchronize()
        r['store_setup_s'] = time.monotonic() - start

        r['phase'] = 'part_a_layer_tiles'
        layout = p.ref.dit.Layout(734, 700, 356, 11200, 2)
        op = p.core._Primary(t, npu, lib, handles[0], auth, None)
        op.guard = auth
        op.fused = handles[1]
        x = io.embed(layout, rows['text'], *media)
        aux = p.core.fixture.prepare_inputs(t, st, x, md)
        live0, all0 = p.core.residual_words(t, x)
        r['input'] = dict(shape=list(x.shape), dtype=str(x.dtype), live_sha256=live0,
                          all_rows_sha256=all0)
        part_a = []
        for i in LAYERS_A:
            for tile in TILES_A + ((1024,) if i == 0 else ()):
                row = dict(layer=i, tile=tile)
                try:
                    z = {}

                    def att(q, k, v, n_pad, _i=i, _z=z):
                        return runtime.lean_attention(t, op, 0, _i, q, k, v, n_pad, _z,
                                                      fused_proxy=fused_proxy)

                    at = len(disp.calls)
                    ng.synchronize()
                    t0 = time.monotonic()
                    with st.layer(i) as layer:
                        y, _, counts = p.core.lb._once(t, layer, x.clone(), *aux, att,
                                                       tile=tile, collect=False, poison=False)
                    ng.synchronize()
                    row.update(wall_s=time.monotonic() - t0, launches=len(disp.calls) - at,
                               counts=dict(counts))
                    live, allrows = p.core.residual_words(t, y)
                    row.update(live_sha256=live, all_rows_sha256=allrows)
                    del y
                except Exception as exc:
                    row.update(error=type(exc).__name__ + ': ' + str(exc)[:240])
                part_a.append(row)
        r['part_a_layer_tiles'] = part_a

        r['phase'] = 'part_b_projection_scaling'
        lane = p.core.lb.lane
        part_b = []
        with st.layer(0) as layer:
            for key, width in (('qkv', p.core.lb.H), ('out', p.core.lb.HEADS * p.core.lb.D),
                               ('fc1', p.core.lb.H), ('fc2', p.core.lb.F)):
                gen = t.Generator().manual_seed(SEED)
                u = (t.randn((p.core.N, width), generator=gen, dtype=t.float32) * 0.05)
                u = lane._bf16_rne(t, u.to(t.device('npu:0')).contiguous(), False)
                for m_rows in ROWS_PER_LAUNCH:
                    row = dict(key=key, input_width=width, rows_per_launch=m_rows)
                    try:
                        spans = [(b, min(b + m_rows, p.core.N)) for b in range(0, p.core.N, m_rows)]
                        at = len(disp.calls)
                        ng.synchronize()
                        t0 = time.monotonic()
                        outs = [layer.project(key, u[b:e].contiguous(), diagnostic=True)
                                for b, e in spans]
                        ng.synchronize()
                        row.update(wall_s=time.monotonic() - t0, launches=len(disp.calls) - at,
                                   tiles=len(spans))
                    except Exception as exc:
                        row.update(error=type(exc).__name__ + ': ' + str(exc)[:240])
                        part_b.append(row)
                        continue
                    try:
                        full = t.cat(outs, 0)
                        h = hashlib.sha256()
                        for b in range(0, full.shape[0], 1024):
                            h.update(full[b:b + 1024].detach().cpu().contiguous().numpy().tobytes())
                        row.update(out_shape=list(full.shape), out_dtype=str(full.dtype),
                                   out_sha256=h.hexdigest())
                        del full
                    except Exception as exc:
                        row.update(hash_error=type(exc).__name__ + ': ' + str(exc)[:160])
                    del outs
                    part_b.append(row)
                del u
        r['part_b_projection_scaling'] = part_b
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
             reference_4090=dict(source='C147 isolated single worker', step_s=2.823,
                                 block_s=0.0565))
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
