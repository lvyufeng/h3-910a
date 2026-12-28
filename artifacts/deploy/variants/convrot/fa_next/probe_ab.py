#!/usr/bin/env python3
"""A/B probe: current C109 kernel vs the new fa_next kernel on real Q/K/V.

Runs on ts-58 physical card 0 with the captured Q/K/V from c161.  It measures
launch+sync wall time (same stream, warmup then median/min/max and per-step
values), a queued burst time, and numeric deltas against the current kernel
and against the pinned reference functions (core.fixed.fixed and
core.raw.q65.reference_rows).

Diagnostic only.  No runtime integration, no model weights, no clip.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/home/h3-convrot-i8-e2e20261210c161')
BASE = Path('/home/h3-convrot-i8-e2e20261210c109/fa_cache/'
            'b1_h56_n12992_d128_br64_bc112_c32_k12990_v3_dual109/'
            'b1_h56_n12992_d128_br64_bc112_c32_k12990_v3_dual109.o')
BASE_SYM = b'b1_h56_n12992_d128_br64_bc112_c32_k12990_v3_dual109__kernel0'
BASE_SHA = 'a8c3af6faa401b6b241be3a77595c8df8cd11f6a1e00a802c2d67ae305799b69'
NEW = ROOT / 'fa_cache' / 'fa_next_br128_bc256_single' / 'fa_next_br128_bc256_single.o'
NEW_SYM = b'fa_next_br128_bc256_single__kernel0'
LIB_PATH = Path('/home/h3-variants-437-copied-runtime/fa/libfa910a.so')


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(median=float(np.median(a)), min=float(a.min()), max=float(a.max()),
                mean=float(a.mean()), steps=[float(x) for x in a])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--steps', type=int, default=12)
    ap.add_argument('--burst', type=int, default=10)
    ap.add_argument('--qkv', default=str(ROOT / 'qkv_capture.pt'))
    ap.add_argument('--out', default=str(ROOT / 'ab_report.json'))
    ap.add_argument('--candidate-key', default='fa_next_br128_bc256_single')
    args = ap.parse_args()
    global NEW, NEW_SYM
    NEW = ROOT / 'fa_cache' / args.candidate_key / (args.candidate_key + '.o')
    NEW_SYM = (args.candidate_key + '__kernel0').encode()

    import torch
    import torch_npu  # noqa: F401
    import c80_corrected_stack as core

    t = torch
    ng = t.npu
    need = lambda ok, why: (_ for _ in ()).throw(RuntimeError(why)) if not ok else None
    need(LIB_PATH.is_file(), 'missing bridge')
    need(BASE.is_file(), 'missing C109 object')
    need(NEW.is_file(), 'missing new object')
    need(sha_file(BASE) == BASE_SHA, 'C109 object changed')
    new_sha = sha_file(NEW)
    t.npu.set_device(0)
    matmul, conv = t.npu.matmul, t.npu.conv
    orig_modes = (matmul.allow_hf32, conv.allow_hf32, t.npu.is_jit_compile_false())
    matmul.allow_hf32 = False
    conv.allow_hf32 = False
    t.npu.set_compile_mode(jit_compile=False)
    t.npu.set_option({'ACL_PRECISION_MODE': 'must_keep_origin_dtype'})

    lib = ctypes.CDLL(str(LIB_PATH))
    cv = ctypes.c_void_p
    lib.fa910a_init.argtypes = [ctypes.c_int]
    lib.fa910a_init.restype = ctypes.c_int
    lib.fa910a_register.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.fa910a_register.restype = cv
    lib.fa910a_launch.argtypes = [cv, ctypes.c_char_p, ctypes.c_uint32] + [cv] * 6
    lib.fa910a_launch.restype = ctypes.c_int
    lib.fa910a_sync.argtypes = [cv]
    lib.fa910a_sync.restype = ctypes.c_int

    captured = t.load(args.qkv, map_location='cpu', weights_only=False)
    q_cpu, k_cpu, v_cpu = captured['q'], captured['k'], captured['v']
    need(tuple(q_cpu.shape) == (1, 56, 12992, 128) and q_cpu.dtype == t.float16, 'bad captured Q')
    q = q_cpu.to('npu:0').contiguous()
    k = k_cpu.to('npu:0').contiguous()
    v = v_cpu.to('npu:0').contiguous()
    ng.synchronize()

    need(lib.fa910a_init(0) == 0, 'bridge init')
    h_base = lib.fa910a_register(os.fsencode(str(BASE)), BASE_SYM)
    h_new = lib.fa910a_register(os.fsencode(str(NEW)), NEW_SYM)
    need(h_base and h_new and h_base != h_new, 'kernel registration')

    b, h, n, d = q.shape
    scale = 1.0 / math.sqrt(d)
    q_scaled = (q * scale).contiguous()
    nz_shape = (b, h, d // 16, n // 16, 16, 16)
    q_nz = t.empty(nz_shape, dtype=t.float16, device='npu:0')
    k_nz = t.empty(nz_shape, dtype=t.float16, device='npu:0')
    v_nz = t.empty(nz_shape, dtype=t.float16, device='npu:0')
    o_buf = t.empty(nz_shape, dtype=t.float16, device='npu:0')
    l_buf = t.empty((b, h, n), dtype=t.float32, device='npu:0')
    # Match the stock driver's exact Torch layout ops.
    core.raw.f64.copy_to_nz(q_scaled, q_nz, core.raw.G)
    core.raw.f64.copy_to_nz(k, k_nz, core.raw.G)
    core.raw.f64.copy_to_nz(v, v_nz, core.raw.G)
    ng.synchronize()
    stream = int(ng.current_stream().npu_stream)
    need(stream != 0, 'null current stream')

    out = dict(run='fa_next_ab', scope='ts58 physical card 0',
               qkv=dict(file=Path(args.qkv).name, bytes=Path(args.qkv).stat().st_size),
               baseline=dict(object=str(BASE), sha256=BASE_SHA, symbol=BASE_SYM.decode(),
                             block_dim=32),
               candidate=dict(object=str(NEW), sha256=new_sha, symbol=NEW_SYM.decode(),
                              block_dim=32),
               shape=dict(b=b, h=h, n=n, d=d, live=core.L, scale=scale),
               tolerance=dict(note='numeric deltas are measured, not a pass/fail gate here'))

    def launch(hdl, sym):
        rc = lib.fa910a_launch(hdl, sym, 32, q_nz.data_ptr(), k_nz.data_ptr(),
                               v_nz.data_ptr(), o_buf.data_ptr(), l_buf.data_ptr(),
                               cv(stream))
        if rc != 0:
            raise RuntimeError('launch failed rc=%d' % rc)

    def run_once(hdl, sym, sync=True):
        if sync:
            ng.synchronize()
        t0 = time.perf_counter()
        launch(hdl, sym)
        if sync:
            ng.synchronize()
        return time.perf_counter() - t0

    try:
        # Warmup then interleaved synchronized single-launch timing.
        for _ in range(args.warmup):
            run_once(h_base, BASE_SYM)
            run_once(h_new, NEW_SYM)
        times = {'baseline': [], 'candidate': []}
        order = []
        for i in range(args.steps):
            if i % 2 == 0:
                seq = (('baseline', h_base, BASE_SYM), ('candidate', h_new, NEW_SYM))
            else:
                seq = (('candidate', h_new, NEW_SYM), ('baseline', h_base, BASE_SYM))
            for name, hdl, sym in seq:
                times[name].append(run_once(hdl, sym, sync=True))
                order.append(name)
        out['timing_sync_s'] = {k: stats(v) for k, v in times.items()}
        out['timing_sync_s']['order'] = order
        # Amortized burst timing: N queued launches and one sync.
        burst = {'baseline': [], 'candidate': []}
        for _ in range(3):
            for name, hdl, sym in (('baseline', h_base, BASE_SYM), ('candidate', h_new, NEW_SYM)):
                ng.synchronize()
                t0 = time.perf_counter()
                for _ in range(args.burst):
                    launch(hdl, sym)
                ng.synchronize()
                burst[name].append((time.perf_counter() - t0) / args.burst)
        out['timing_burst_s'] = {k: stats(v) for k, v in burst.items()}
        out['timing_burst_s']['burst_launches'] = args.burst

        # Clean numeric outputs.
        ng.synchronize()
        launch(h_base, BASE_SYM)
        ng.synchronize()
        base_o = core.raw.f64.torch_unpack(o_buf, core.raw.G).detach().cpu().contiguous()
        base_l = l_buf.detach().cpu().contiguous().clone()
        ng.synchronize()
        launch(h_new, NEW_SYM)
        ng.synchronize()
        new_o = core.raw.f64.torch_unpack(o_buf, core.raw.G).detach().cpu().contiguous()
        new_l = l_buf.detach().cpu().contiguous().clone()
        ng.synchronize()
        out['finite'] = dict(baseline_o=bool(t.isfinite(base_o).all()),
                             baseline_l=bool(t.isfinite(base_l).all()),
                             candidate_o=bool(t.isfinite(new_o).all()),
                             candidate_l=bool(t.isfinite(new_l).all()))

        # Full-output deltas computed head-by-head to bound host memory.
        a_base = base_o.numpy()
        a_new = new_o.numpy()
        sum_sq_diff = 0.0
        sum_sq_base = 0.0
        sum_sq_new = 0.0
        max_abs = 0.0
        word_diff = 0
        total_words = 0
        for hh in range(h):
            x = a_base[0, hh].astype(np.float32)
            y = a_new[0, hh].astype(np.float32)
            diff = y - x
            sum_sq_diff += float(np.dot(diff.reshape(-1), diff.reshape(-1)))
            sum_sq_base += float(np.dot(x.reshape(-1), x.reshape(-1)))
            sum_sq_new += float(np.dot(y.reshape(-1), y.reshape(-1)))
            max_abs = max(max_abs, float(np.abs(diff).max()))
            xb = a_base[0, hh].view(np.uint16)
            yb = a_new[0, hh].view(np.uint16)
            word_diff += int(np.count_nonzero(xb != yb))
            total_words += xb.size
        out['vs_baseline'] = dict(
            words=total_words, word_differences=word_diff,
            word_difference_fraction=word_diff / total_words,
            relative_rms=math.sqrt(sum_sq_diff / sum_sq_base) if sum_sq_base else None,
            candidate_relative_rms=math.sqrt(sum_sq_new / sum_sq_base) if sum_sq_base else None,
            max_abs=max_abs,
            baseline_lse=dict(max_abs=float((new_l - base_l).abs().max()),
                              relative_rms=float((new_l - base_l).norm() / base_l.norm())))
        # Anchor references (same functions as the certified probes).
        anchors = core.ANCHORS
        L = core.L
        gold = core.fixed.fixed(t, q, k, v, anchors, L, core.raw.q65.SCALE).detach().cpu().numpy()
        stock = core.raw.q65.reference_rows(t, q, k, v, anchors=anchors, live=L,
                                            scale=core.raw.q65.SCALE).detach().cpu().numpy()
        got_base = t.stack([base_o[0, hh, ii] for hh, ii in anchors]).detach().cpu().numpy()
        got_new = t.stack([new_o[0, hh, ii] for hh, ii in anchors]).detach().cpu().numpy()
        out['anchors'] = [list(a) for a in anchors]
        out['against_tree_reference'] = dict(
            baseline=core.raw.q65.metrics(np, got_base, gold, 'real'),
            candidate=core.raw.q65.metrics(np, got_new, gold, 'real'))
        out['against_vector_reference'] = dict(
            baseline=core.raw.q65.metrics(np, got_base, stock, 'real'),
            candidate=core.raw.q65.metrics(np, got_new, stock, 'real'))
        # Reference LSE for the anchors.
        gl = []
        for hh, ii in anchors:
            z = core.fixed.tree(t, k[0, hh, :L].float() * q_scaled[0, hh, ii].float()[None, :], 1)
            m = z.max()
            gl.append(m + core.fixed.tree(t, (z - m).exp(), 0).log())
        gl = t.stack(gl).detach().cpu().numpy()
        lse_base = t.stack([base_l[0, hh, ii] for hh, ii in anchors]).detach().cpu().numpy()
        lse_new = t.stack([new_l[0, hh, ii] for hh, ii in anchors]).detach().cpu().numpy()
        out['lse_against_reference'] = dict(
            reference=dict(max_abs=float(np.max(np.abs(gl))), finite=bool(np.isfinite(gl).all())),
            baseline=core.raw.compare_lse(np, lse_base, gl),
            candidate=core.raw.compare_lse(np, lse_new, gl),
            baseline_vs_candidate=dict(max_abs=float(np.max(np.abs(lse_base - lse_new))),
                                       finite=bool(np.isfinite(lse_new).all())))

        # Last-two-column poison: invalid keys K[L:]=64, V[L:]=127 must not
        # change either kernel's O/LSE.
        kp = k.clone()
        vp = v.clone()
        kp[:, :, L:, :].fill_(64.0)
        vp[:, :, L:, :].fill_(127.0)
        kp_nz = t.empty_like(k_nz)
        vp_nz = t.empty_like(v_nz)
        core.raw.f64.copy_to_nz(kp, kp_nz, core.raw.G)
        core.raw.f64.copy_to_nz(vp, vp_nz, core.raw.G)
        ng.synchronize()
        # Reuse the same stream/launch but with the poisoned K/V buffers.
        def launch_poison(hdl, sym):
            rc = lib.fa910a_launch(hdl, sym, 32, q_nz.data_ptr(), kp_nz.data_ptr(),
                                   vp_nz.data_ptr(), o_buf.data_ptr(), l_buf.data_ptr(),
                                   cv(stream))
            if rc != 0:
                raise RuntimeError('poison launch failed rc=%d' % rc)
        poison = {}
        for name, hdl, sym, clean_o, clean_l in (
                ('baseline', h_base, BASE_SYM, base_o, base_l),
                ('candidate', h_new, NEW_SYM, new_o, new_l)):
            ng.synchronize()
            launch_poison(hdl, sym)
            ng.synchronize()
            po = core.raw.f64.torch_unpack(o_buf, core.raw.G).detach().cpu().contiguous()
            pl = l_buf.detach().cpu().contiguous().clone()
            ng.synchronize()
            poison[name] = dict(
                o_word_differences=int((po.view(t.int16) != clean_o.view(t.int16)).sum()),
                l_word_differences=int((pl.view(t.int32) != clean_l.view(t.int32)).sum()),
                o_max_abs=float((po.float() - clean_o.float()).abs().max()),
                l_max_abs=float((pl - clean_l).abs().max()),
                finite=bool(t.isfinite(po).all() and t.isfinite(pl).all()))
            del po, pl
        out['poison_last_two_columns'] = poison
    finally:
        try:
            matmul.allow_hf32, conv.allow_hf32 = orig_modes[:2]
            t.npu.set_compile_mode(jit_compile=not orig_modes[2])
        except Exception:
            pass
        for obj in (q, k, v, q_scaled, q_nz, k_nz, v_nz, o_buf, l_buf):
            try:
                del obj
            except Exception:
                pass

    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + '\n')
    print('AB_REPORT ' + args.out)
    print(json.dumps({k: out[k] for k in ('timing_sync_s', 'timing_burst_s', 'finite',
                                          'vs_baseline', 'poison_last_two_columns')},
                     indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
