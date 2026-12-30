#!/usr/bin/env python3
"""A/B probe: pinned fa_next v4 vs the new v6 K/V double-buffer prefetch kernel.

Runs on ts-58 physical card 0 with the captured Q/K/V from c161.  It builds the
v6 object (unless --no-build), verifies the pinned v4 object digest, runs both
kernels on the same buffers and stream with 3 warm-ups and 20 interleaved
(AB/BA) launch+synchronize steps, and compares O and LSE word by word.

The v4 object and its digest are never written to.  Diagnostics only: no
runtime integration, no model weights, no clip.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = Path('/home/h3-convrot-i8-e2e20261210c161')
V4_KEY = 'fa_next_br128_bc256'
V4_SYM = b'fa_next_br128_bc256__kernel0'
V4_SHA = '89fe2b6bebfe3b25ab3f890d846da3748d2d4d7a5a2a14b9b1f3a0cdf501e8d7'
LIB_PATH = Path('/home/h3-variants-437-copied-runtime/fa/libfa910a.so')


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(median=float(np.median(a)), min=float(a.min()), max=float(a.max()),
                mean=float(a.mean()), steps=[float(x) for x in a])


def build_candidate(args, v6_obj: Path) -> dict:
    """Invoke build_fa_next_v6.py and return its JSON report."""
    build = HERE / 'build_fa_next_v6.py'
    cmd = [sys.executable, str(build),
           '--key', args.key,
           '--root', str(args.root),
           '--source-dir', str(args.source_dir),
           '--br', str(args.br), '--bc', str(args.bc)]
    print('BUILD_CMD ' + ' '.join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError('v6 build failed rc=%d' % proc.returncode)
    report_path = Path(args.root) / ('build_%s.json' % args.key)
    if not report_path.is_file():
        raise RuntimeError('missing build report: %s' % report_path)
    report = json.loads(report_path.read_text())
    if not v6_obj.is_file():
        raise RuntimeError('missing v6 object after build: %s' % v6_obj)
    if report.get('object_sha256') != sha_file(v6_obj):
        raise RuntimeError('v6 object digest differs from build report')
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--burst', type=int, default=20)
    ap.add_argument('--no-burst', action='store_true')
    ap.add_argument('--no-build', action='store_true')
    ap.add_argument('--no-poison', action='store_true')
    ap.add_argument('--qkv', default=str(DEFAULT_ROOT / 'qkv_capture.pt'))
    ap.add_argument('--root', default=str(DEFAULT_ROOT))
    ap.add_argument('--source-dir', default=str(HERE))
    ap.add_argument('--br', type=int, default=128)
    ap.add_argument('--bc', type=int, default=256)
    ap.add_argument('--key', default='fa_next_v6_br128_bc256')
    ap.add_argument('--out', default=str(HERE / 'reports' / 'ab_report_v6.json'))
    args = ap.parse_args()
    args.root = Path(args.root).resolve()
    args.source_dir = Path(args.source_dir).resolve()

    v4_obj = args.root / 'fa_cache' / V4_KEY / (V4_KEY + '.o')
    v6_obj = args.root / 'fa_cache' / args.key / (args.key + '.o')
    v6_sym = (args.key + '__kernel0').encode()

    if not v4_obj.is_file():
        raise SystemExit('missing pinned v4 object: %s' % v4_obj)
    v4_before = sha_file(v4_obj)
    if v4_before != V4_SHA:
        raise SystemExit('pinned v4 object digest changed: %s != %s' % (v4_before, V4_SHA))

    build_report = None
    if not args.no_build:
        build_report = build_candidate(args, v6_obj)
    elif not v6_obj.is_file():
        raise SystemExit('missing v6 object and --no-build given: %s' % v6_obj)

    v6_sha = sha_file(v6_obj)
    v6_meta_path = args.root / 'fa_cache' / args.key / (args.key + '.json')
    if not v6_meta_path.is_file():
        raise SystemExit('missing v6 metadata: %s' % v6_meta_path)
    v6_meta = json.loads(v6_meta_path.read_text())
    if v6_meta.get('blockDim') != 32:
        raise SystemExit('unexpected v6 blockDim: %r' % v6_meta.get('blockDim'))
    if v6_meta.get('kernelName') != args.key + '__kernel0':
        raise SystemExit('unexpected v6 kernelName: %r' % v6_meta.get('kernelName'))

    # Import torch only after the subprocess build so the build has a clean
    # process environment (same env, no device context).
    import torch
    import torch_npu  # noqa: F401
    import c80_corrected_stack as core

    t = torch
    ng = t.npu

    def need(ok, why):
        if not ok:
            raise RuntimeError(why)

    need(LIB_PATH.is_file(), 'missing bridge: %s' % LIB_PATH)
    need(args.qkv and Path(args.qkv).is_file(), 'missing captured Q/K/V: %s' % args.qkv)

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
    need(tuple(q_cpu.shape) == (1, 56, 12992, 128) and q_cpu.dtype == t.float16,
         'bad captured Q shape/dtype: %s %s' % (tuple(q_cpu.shape), q_cpu.dtype))
    q = q_cpu.to('npu:0').contiguous()
    k = k_cpu.to('npu:0').contiguous()
    v = v_cpu.to('npu:0').contiguous()
    ng.synchronize()

    need(lib.fa910a_init(0) == 0, 'bridge init')
    h_base = lib.fa910a_register(os.fsencode(str(v4_obj)), V4_SYM)
    h_new = lib.fa910a_register(os.fsencode(str(v6_obj)), v6_sym)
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

    out = dict(
        run='fa_next_v6_ab',
        scope='ts58 physical card 0',
        qkv=dict(file=Path(args.qkv).name, bytes=Path(args.qkv).stat().st_size),
        baseline=dict(kind='fa_next_v4', object=str(v4_obj), sha256=V4_SHA,
                      symbol=V4_SYM.decode(), block_dim=32),
        candidate=dict(kind='fa_next_v6_kv_prefetch', object=str(v6_obj), sha256=v6_sha,
                       symbol=v6_sym.decode(), block_dim=32,
                       build_report=build_report),
        shape=dict(b=b, h=h, n=n, d=d, live=core.L, scale=scale),
        protocol=dict(warmup=args.warmup, steps=args.steps,
                      order='AB/BA alternating, launch+sync wall time'),
        tolerance=dict(note='this probe requires bit-identical O and LSE vs v4; '
                            'max_abs/RMS are recorded for checking, not gated'),
    )

    def launch(hdl, sym, kbuf=None, vbuf=None):
        kptr = k_nz if kbuf is None else kbuf
        vptr = v_nz if vbuf is None else vbuf
        rc = lib.fa910a_launch(hdl, sym, 32, q_nz.data_ptr(),
                               kptr.data_ptr(),
                               vptr.data_ptr(),
                               o_buf.data_ptr(), l_buf.data_ptr(), cv(stream))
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
        # Warm up both objects, then interleaved synchronized single launches.
        for _ in range(args.warmup):
            run_once(h_base, V4_SYM)
            run_once(h_new, v6_sym)
        times = {'baseline_v4': [], 'candidate_v6': []}
        order = []
        for i in range(args.steps):
            if i % 2 == 0:
                seq = (('baseline_v4', h_base, V4_SYM), ('candidate_v6', h_new, v6_sym))
            else:
                seq = (('candidate_v6', h_new, v6_sym), ('baseline_v4', h_base, V4_SYM))
            for name, hdl, sym in seq:
                times[name].append(run_once(hdl, sym, sync=True))
                order.append(name)
        out['timing_sync_s'] = {k: stats(v) for k, v in times.items()}
        out['timing_sync_s']['order'] = order
        if not args.no_burst:
            burst = {'baseline_v4': [], 'candidate_v6': []}
            for _ in range(3):
                for name, hdl, sym in (('baseline_v4', h_base, V4_SYM),
                                       ('candidate_v6', h_new, v6_sym)):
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
        launch(h_base, V4_SYM)
        ng.synchronize()
        base_o = core.raw.f64.torch_unpack(o_buf, core.raw.G).detach().cpu().contiguous()
        base_l = l_buf.detach().cpu().contiguous().clone()
        ng.synchronize()
        launch(h_new, v6_sym)
        ng.synchronize()
        new_o = core.raw.f64.torch_unpack(o_buf, core.raw.G).detach().cpu().contiguous()
        new_l = l_buf.detach().cpu().contiguous().clone()
        ng.synchronize()

        out['finite'] = dict(
            baseline_o=bool(t.isfinite(base_o).all()),
            baseline_l=bool(t.isfinite(base_l).all()),
            candidate_o=bool(t.isfinite(new_o).all()),
            candidate_l=bool(t.isfinite(new_l).all()),
        )

        # Full-output word comparison, head-by-head to bound host memory.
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
        l_base = base_l.numpy()
        l_new = new_l.numpy()
        l_diff = l_new - l_base
        l_word_diff = int(np.count_nonzero(l_base.view(np.uint32) != l_new.view(np.uint32)))
        out['vs_v4'] = dict(
            o=dict(
                words=total_words,
                word_differences=word_diff,
                word_difference_fraction=word_diff / total_words,
                bit_identical=bool(word_diff == 0),
                max_abs=max_abs,
                relative_rms=math.sqrt(sum_sq_diff / sum_sq_base) if sum_sq_base else None,
                candidate_relative_rms=math.sqrt(sum_sq_new / sum_sq_base) if sum_sq_base else None,
            ),
            lse=dict(
                words=int(l_base.size),
                word_differences=l_word_diff,
                word_difference_fraction=l_word_diff / l_base.size,
                bit_identical=bool(l_word_diff == 0),
                max_abs=float(np.max(np.abs(l_diff))),
                relative_rms=float(np.linalg.norm(l_diff) / np.linalg.norm(l_base)),
            ),
            bit_identical=bool(word_diff == 0 and l_word_diff == 0),
        )

        # Last-two-column poison: invalid keys K[L:]=64, V[L:]=127 must not
        # change either kernel's O/LSE.  This also catches a prefetch that
        # reads the wrong V buffer or the tail mask being applied to the
        # wrong tile.
        if not args.no_poison:
            L = core.L
            kp = k.clone()
            vp = v.clone()
            kp[:, :, L:, :].fill_(64.0)
            vp[:, :, L:, :].fill_(127.0)
            kp_nz = t.empty_like(k_nz)
            vp_nz = t.empty_like(v_nz)
            core.raw.f64.copy_to_nz(kp, kp_nz, core.raw.G)
            core.raw.f64.copy_to_nz(vp, vp_nz, core.raw.G)
            ng.synchronize()

            def launch_poison(hdl, sym):
                rc = lib.fa910a_launch(hdl, sym, 32, q_nz.data_ptr(), kp_nz.data_ptr(),
                                       vp_nz.data_ptr(), o_buf.data_ptr(), l_buf.data_ptr(),
                                       cv(stream))
                if rc != 0:
                    raise RuntimeError('poison launch failed rc=%d' % rc)

            poison = {}
            for name, hdl, sym, clean_o, clean_l in (
                    ('baseline_v4', h_base, V4_SYM, base_o, base_l),
                    ('candidate_v6', h_new, v6_sym, new_o, new_l)):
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
            del kp, vp, kp_nz, vp_nz, captured, q_cpu, k_cpu, v_cpu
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

    # Verify the pinned object was not touched by the probe and re-read the
    # v6 digest for the receipt.
    v4_after = sha_file(v4_obj)
    v6_after = sha_file(v6_obj)
    out['pins'] = dict(
        v4_sha256_before=v4_before,
        v4_sha256_after=v4_after,
        v4_unchanged=bool(v4_after == V4_SHA),
        v6_sha256_before=v6_sha,
        v6_sha256_after=v6_after,
        v6_unchanged=bool(v6_after == v6_sha),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + '\n')
    print('V6_REPORT ' + str(out_path))
    print(json.dumps({k: out[k] for k in ('timing_sync_s', 'finite', 'vs_v4')},
                     indent=2, sort_keys=True))
    ok = (out['vs_v4']['bit_identical'] and out['pins']['v4_unchanged']
          and out['finite']['baseline_o'] and out['finite']['candidate_o']
          and out['finite']['baseline_l'] and out['finite']['candidate_l'])
    print('V6_BIT_IDENTICAL ' + ('PASS' if ok else 'FAIL'))
    return 0 if ok else 2


if __name__ == '__main__':
    raise SystemExit(main())
