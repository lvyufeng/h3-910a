#!/usr/bin/env python3
"""A/B probe: pinned fa_next v4 vs the new v6 K/V double-buffer prefetch kernel.

Runs on ts-58 physical card 0 with Q/K/V from one of three sources:

  * ``--capture-path FILE``  a supplied ``.pt`` with q/k/v,
  * the default ``fa_next/qkv_capture.pt`` if it exists (fresh capture), or
  * ``--synthetic``          operands generated to the real shape and to the
                             surviving captured-block statistics.

It builds the v6 object (unless --no-build), ensures the pinned v4 object is
present (from cache, the committed build artifact, or by rebuilding it with
``build_fa_next.py``) and verifies its digest, then runs both kernels on the
same buffers and stream with 3 warm-ups and 20 interleaved (AB/BA)
launch+synchronize steps, and compares O and LSE word by word.

An existing pinned v4 object is never modified; if the private-root copy is
missing, the probe recreates it (copy or rebuild) and verifies its digest.
Diagnostics only: no runtime integration, no model weights, no clip.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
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
V4_SOURCE_SHA = '9d98cdca61b6b2f67bf8ae3203e8f456870e3f50729bcae0315d922281eebe6c'
V4_BUILDER_SHA = '19400b9242043ed63d979c049da9d65d6f5d736ca0a3d7d5056beffd12137268'
V4_BUILD_ROOT = Path('/home/h3-convrot-i8-e2e20261210c161')
LIB_PATH = Path('/home/h3-variants-437-copied-runtime/fa/libfa910a.so')

# Real captured-block geometry (N=12992, live KV=12990, last two KV columns
# masked by the static tail mask).
SYNTH_SHAPE = (1, 56, 12992, 128)
SYNTH_LIVE = 12990
SYNTH_SEED = 161
# Per-head lognormal sigma.  It was chosen offline so the synthetic attention
# LSE over the 26 pinned anchors matches the captured anchor LSE mean; see
# REPORT_V6.md.
SYNTH_HEAD_SIGMA = 0.163

# Captured-block statistics that survived the deleted qkv_capture.pt.  They
# come from the C140 readback walk-0 layer 0, whose output live/all-rows
# hashes (91d966... / ef7d90...) are the same hashes C161 recorded for the
# captured block; anchor LSE/O-RMS are from reports/ab_report_v4.json.
CAPTURE_Q_SCALED_MAX = 1.087890625
CAPTURE_K_LIVE_MAX = 13.1875
CAPTURE_ANCHOR_O_RMS = 1.2939234884664081
CAPTURE_ANCHOR_LSE = dict(mean=14.39585073177631, std=2.0807930205580525,
                          min=11.667437553405762, max=19.630205154418945)
CAPTURE_STATS_REF = (
    'c140_readback_20261224/walk-0.json layer 0 (output hashes match the '
    'C161 capture receipt); anchor LSE/O RMS from fa_next/reports/ab_report_v4.json'
)
C161_CAPTURE_FILE_SHA = 'b466f02c89ee311c465ee96a808fd4dfe696a7115b3fd63465cd47086d961e16'
SYNTH_ANCHORS = (
    (0, 0), (1, 111), (7, 733), (15, 734), (21, 1084), (31, 1434),
    (40, 1612), (47, 1790), (54, 12288), (55, 12989), (0, 12990),
    (55, 12991), (0, 95), (0, 96), (0, 111), (0, 112), (31, 207),
    (31, 208), (0, 1), (1, 0), (1, 63), (1, 64), (1, 112),
    (17, 2047), (42, 8967), (55, 12988),
)


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def tail_geometry(n: int = SYNTH_SHAPE[2], live: int = SYNTH_LIVE,
                  bc: int = 256) -> dict:
    """Tail layout the pinned kernel derives from N and live KV length."""
    tc = (n + bc - 1) // bc
    n_full = tc - 1
    last_bc = n - n_full * bc
    mask_start = live - n_full * bc
    return dict(n=n, live=live, bc=bc, tc=tc, n_full=n_full,
                pairs=n_full // 2, last_bc=last_bc,
                mask_columns_in_tail=[mask_start, last_bc],
                mask_columns_global=[live, n])


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(median=float(np.median(a)), min=float(a.min()), max=float(a.max()),
                mean=float(a.mean()), steps=[float(x) for x in a])


def ensure_v4_object(root: Path, force_rebuild: bool = False, log=print):
    """Return (path, info) for a digest-verified pinned v4 object.

    Search order: existing private-root cache, committed build_artifacts
    object, then a real rebuild through the pinned build_fa_next.py.  The
    object digest is verified after every route.
    """
    root = Path(root)
    v4_obj = root / 'fa_cache' / V4_KEY / (V4_KEY + '.o')
    info = dict(key=V4_KEY, symbol=V4_SYM.decode(), block_dim=32,
                expected_sha256=V4_SHA)

    def verified(path: Path) -> bool:
        return path.is_file() and sha_file(path) == V4_SHA

    if not force_rebuild and verified(v4_obj):
        info.update(path=str(v4_obj), object_sha256=V4_SHA,
                    route='existing_cache', rebuilt=False)
        return v4_obj, info

    src = HERE / 'fa_next_kernel.py'
    builder = HERE / 'build_fa_next.py'
    src_sha = sha_file(src) if src.is_file() else None
    builder_sha = sha_file(builder) if builder.is_file() else None

    git_artifact = HERE / 'build_artifacts' / (V4_KEY + '.o')
    if not force_rebuild and verified(git_artifact):
        v4_obj.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(git_artifact, v4_obj)
        if not verified(v4_obj):
            raise SystemExit('copied committed v4 object has wrong digest: %s' % v4_obj)
        info.update(path=str(v4_obj), object_sha256=V4_SHA,
                    route='repo_build_artifact', rebuilt=False,
                    source_sha256=src_sha, builder_sha256=builder_sha)
        return v4_obj, info

    if src_sha != V4_SOURCE_SHA:
        raise SystemExit('pinned v4 source missing or changed: %s sha=%r'
                         % (src, src_sha))
    if builder_sha != V4_BUILDER_SHA:
        raise SystemExit('pinned v4 builder missing or changed: %s sha=%r'
                         % (builder, builder_sha))

    log('V4_REBUILD using ' + str(builder))
    V4_BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    stale_src = V4_BUILD_ROOT / 'fa_next_kernel.py'
    if stale_src.is_file() and sha_file(stale_src) != V4_SOURCE_SHA:
        raise SystemExit('refusing to rebuild with unexpected source at %s' % stale_src)
    cmd = [sys.executable, str(builder), '--key', V4_KEY, '--variant', 'v4',
           '--br', '128', '--bc', '256']
    log('V4_BUILD_CMD ' + ' '.join(cmd))
    proc = subprocess.run(cmd, check=False, cwd=str(HERE))
    if proc.returncode != 0:
        raise SystemExit('v4 rebuild failed rc=%d' % proc.returncode)
    built = V4_BUILD_ROOT / 'fa_cache' / V4_KEY / (V4_KEY + '.o')
    if not verified(built):
        got = sha_file(built) if built.is_file() else None
        raise SystemExit('v4 rebuild object missing or wrong digest: %s (%r != %s)'
                         % (built, got, V4_SHA))
    if built.resolve() != v4_obj.resolve():
        v4_obj.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(built, v4_obj)
    if not verified(v4_obj):
        raise SystemExit('v4 object has wrong digest after rebuild: %s' % v4_obj)
    info.update(path=str(v4_obj), object_sha256=V4_SHA,
                route='rebuilt_from_build_fa_next', rebuilt=True,
                source_sha256=src_sha, builder_sha256=builder_sha)
    return v4_obj, info


def load_capture_tensors(path: Path, torch):
    """Load q/k/v from a capture .pt and return CPU tensors."""
    obj = torch.load(str(path), map_location='cpu', weights_only=False)
    if isinstance(obj, dict):
        if not all(k in obj for k in ('q', 'k', 'v')):
            raise SystemExit('capture must be a dict with q/k/v: %s' % path)
        q, k, v = obj['q'], obj['k'], obj['v']
    elif isinstance(obj, (tuple, list)) and len(obj) == 3:
        q, k, v = obj
    else:
        raise SystemExit('capture must be a dict with q/k/v or a 3-tuple: %s' % path)
    for name, x in (('q', q), ('k', k), ('v', v)):
        if not hasattr(x, 'shape') or not hasattr(x, 'dtype'):
            raise SystemExit('capture %s is not a tensor' % name)
    return q, k, v


def generate_synthetic_operands(torch, seed: int = SYNTH_SEED,
                                head_sigma: float = SYNTH_HEAD_SIGMA,
                                live: int = SYNTH_LIVE, log=print):
    """Build deterministic FP16 q/k/v with the real shape and live-row layout.

    Zero-mean Gaussian values get a per-head lognormal scale so the block has
    realistic head-to-head variation.  Q and K are rescaled to the captured
    block's scaled-Q and live-K extrema; V is rescaled so the CPU reference
    attention over the 26 pinned anchors has the captured anchor O RMS.  KV
    rows ``[live:]`` are padding and are set to zero here; the poison test
    overwrites them to prove the static tail mask ignores them.
    """
    b, h, n, d = SYNTH_SHAPE
    scale = 1.0 / math.sqrt(d)
    gen = torch.Generator().manual_seed(int(seed))

    hs_q = torch.exp(torch.randn((b, h, 1, 1), generator=gen,
                                 dtype=torch.float32) * head_sigma)
    q_f = torch.randn(SYNTH_SHAPE, generator=gen, dtype=torch.float32)
    q_f.mul_(hs_q)
    q_f *= (CAPTURE_Q_SCALED_MAX / scale) / q_f.abs().max()
    q = q_f.to(torch.float16)
    del q_f, hs_q

    hs_k = torch.exp(torch.randn((b, h, 1, 1), generator=gen,
                                 dtype=torch.float32) * head_sigma)
    k_f = torch.randn(SYNTH_SHAPE, generator=gen, dtype=torch.float32)
    k_f.mul_(hs_k)
    k_f *= CAPTURE_K_LIVE_MAX / k_f[:, :, :live, :].abs().max()
    k = k_f.to(torch.float16)
    k[:, :, live:, :] = 0
    del k_f, hs_k

    v0 = torch.randn(SYNTH_SHAPE, generator=gen, dtype=torch.float32).to(torch.float16)
    q_scaled = q * scale
    q_scaled_max = float(q_scaled.abs().max())
    k_live_max = float(k[:, :, :live, :].abs().max())
    q_rms = float(q.float().pow(2).mean().sqrt())
    k_rms = float(k[:, :, :live, :].float().pow(2).mean().sqrt())

    anchor_p = []
    anchor_lse = []
    for hh, row in SYNTH_ANCHORS:
        qh = q_scaled[0, hh, row].float()
        kh = k[0, hh, :live].float()
        scores = qh @ kh.T
        anchor_lse.append(float(torch.logsumexp(scores, dim=0)))
        anchor_p.append(torch.softmax(scores, dim=0))
    del q_scaled

    def anchor_o(vv):
        outs = [p @ vv[0, hh, :live].float()
                for (hh, _), p in zip(SYNTH_ANCHORS, anchor_p)]
        return torch.stack(outs)

    o0 = anchor_o(v0)
    o_rms0 = float(o0.pow(2).mean().sqrt())
    if not (o_rms0 > 0 and math.isfinite(o_rms0)):
        raise RuntimeError('degenerate synthetic attention: anchor O RMS=%r' % o_rms0)
    v_scale = CAPTURE_ANCHOR_O_RMS / o_rms0
    v = (v0.float() * v_scale).to(torch.float16)
    v[:, :, live:, :] = 0
    o1 = anchor_o(v)
    o_rms1 = float(o1.pow(2).mean().sqrt())
    if abs(o_rms1 - CAPTURE_ANCHOR_O_RMS) > 1e-5 * CAPTURE_ANCHOR_O_RMS:
        v_scale *= CAPTURE_ANCHOR_O_RMS / o_rms1
        v = (v0.float() * v_scale).to(torch.float16)
        v[:, :, live:, :] = 0
        o1 = anchor_o(v)
        o_rms1 = float(o1.pow(2).mean().sqrt())
    del v0, anchor_p, o0, o1

    lse = np.asarray(anchor_lse, dtype=np.float64)
    meta = dict(
        kind='synthetic',
        seed=int(seed),
        head_sigma=float(head_sigma),
        generation=('zero-mean Gaussian with per-head lognormal scale '
                    'exp(N(0, head_sigma^2)); Q/K rescaled to the captured '
                    'block extrema; V rescaled to the captured anchor O RMS; '
                    'KV rows [live:] zeroed as padding'),
        shape=list(SYNTH_SHAPE),
        live=int(live),
        scale=float(scale),
        targets=dict(q_scaled_max=CAPTURE_Q_SCALED_MAX,
                     k_live_max=CAPTURE_K_LIVE_MAX,
                     anchor_o_rms=CAPTURE_ANCHOR_O_RMS,
                     anchor_lse=dict(CAPTURE_ANCHOR_LSE),
                     reference=CAPTURE_STATS_REF),
        observed=dict(
            q_scaled_max=q_scaled_max,
            k_live_max=k_live_max,
            q_rms=q_rms,
            k_rms=k_rms,
            v_live_rms=float(v[:, :, :live, :].float().pow(2).mean().sqrt()),
            v_live_max=float(v[:, :, :live, :].abs().max()),
            v_padding_max=float(v[:, :, live:, :].abs().max()),
            v_scale=float(v_scale),
            anchor_o_rms=o_rms1,
            anchor_lse=dict(mean=float(lse.mean()), std=float(lse.std()),
                            min=float(lse.min()), max=float(lse.max())),
        ),
    )
    log('SYNTH_STATS ' + json.dumps(dict(
        q_scaled_max=q_scaled_max, k_live_max=k_live_max,
        anchor_lse=meta['observed']['anchor_lse'],
        anchor_o_rms=o_rms1, v_live_max=meta['observed']['v_live_max'],
        v_scale=float(v_scale)), sort_keys=True))
    return q.contiguous(), k.contiguous(), v.contiguous(), meta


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
    ap.add_argument('--capture-path', default=None,
                    help='capture .pt (dict q/k/v or 3-tuple) to use')
    ap.add_argument('--qkv', default=None,
                    help='backward-compatible alias for --capture-path')
    ap.add_argument('--synthetic', action='store_true',
                    help='generate q/k/v instead of reading a capture .pt')
    ap.add_argument('--synthetic-seed', type=int, default=SYNTH_SEED)
    ap.add_argument('--force-v4-rebuild', action='store_true',
                    help='rebuild pinned v4 through build_fa_next.py even if a '
                         'verified cache/committed object is present')
    ap.add_argument('--root', default=str(DEFAULT_ROOT))
    ap.add_argument('--source-dir', default=str(HERE))
    ap.add_argument('--br', type=int, default=128)
    ap.add_argument('--bc', type=int, default=256)
    ap.add_argument('--key', default='fa_next_v6_br128_bc256')
    ap.add_argument('--out', default=str(HERE / 'reports' / 'ab_report_v6.json'))
    args = ap.parse_args()
    args.root = Path(args.root).resolve()
    args.source_dir = Path(args.source_dir).resolve()

    supplied = args.capture_path or args.qkv
    if args.capture_path and args.qkv:
        if Path(args.capture_path).resolve() != Path(args.qkv).resolve():
            raise SystemExit('give only one of --capture-path and --qkv')
    if args.synthetic and supplied:
        raise SystemExit('--synthetic is mutually exclusive with --capture-path/--qkv')
    capture_path = None
    if args.synthetic:
        operand_kind = 'synthetic'
    elif supplied:
        capture_path = Path(supplied).resolve()
        operand_kind = 'supplied_file'
    else:
        candidates = (DEFAULT_ROOT / 'qkv_capture.pt', args.root / 'qkv_capture.pt')
        capture_path = next((p for p in candidates if p.is_file()), None)
        if capture_path is None:
            raise SystemExit(
                'no capture file at %s and --synthetic not given; pass '
                '--capture-path FILE or --synthetic' % candidates[0])
        operand_kind = 'fresh_capture'

    v4_obj = args.root / 'fa_cache' / V4_KEY / (V4_KEY + '.o')
    v6_obj = args.root / 'fa_cache' / args.key / (args.key + '.o')
    v6_sym = (args.key + '__kernel0').encode()

    v4_obj, v4_info = ensure_v4_object(args.root, force_rebuild=args.force_v4_rebuild)
    v4_before = sha_file(v4_obj)
    if v4_before != V4_SHA:
        raise SystemExit('pinned v4 object digest changed: %s != %s' % (v4_before, V4_SHA))

    build_report = None
    if not args.no_build:
        args.root.mkdir(parents=True, exist_ok=True)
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

    if operand_kind == 'synthetic':
        gen_t0 = time.perf_counter()
        q_cpu, k_cpu, v_cpu, synth_meta = generate_synthetic_operands(
            t, seed=args.synthetic_seed, log=lambda s: print(s, flush=True))
        synth_meta['generation_s'] = time.perf_counter() - gen_t0
        operand_source = synth_meta
    else:
        need(capture_path.is_file(), 'missing captured Q/K/V: %s' % capture_path)
        q_cpu, k_cpu, v_cpu = load_capture_tensors(capture_path, t)
        file_sha = sha_file(capture_path)
        operand_source = dict(kind=operand_kind, file=str(capture_path),
                              name=capture_path.name,
                              bytes=capture_path.stat().st_size,
                              file_sha256=file_sha,
                              matches_known_c161_file=bool(file_sha == C161_CAPTURE_FILE_SHA))
    for _name, _x in (('q', q_cpu), ('k', k_cpu), ('v', v_cpu)):
        need(tuple(_x.shape) == SYNTH_SHAPE,
             'bad %s shape: %s (expected %s)' % (_name, tuple(_x.shape), SYNTH_SHAPE))
        need(_x.dtype == t.float16, 'bad %s dtype: %s (expected float16)' % (_name, _x.dtype))
    need(int(core.L) == SYNTH_LIVE, 'unexpected live length core.L=%r' % core.L)
    q = q_cpu.to('npu:0').contiguous()
    k = k_cpu.to('npu:0').contiguous()
    v = v_cpu.to('npu:0').contiguous()
    ng.synchronize()
    del q_cpu, k_cpu, v_cpu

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
        operand_source=operand_source,
        qkv=operand_source,
        baseline=dict(kind='fa_next_v4', object=str(v4_obj), sha256=V4_SHA,
                      symbol=V4_SYM.decode(), block_dim=32, resolution=v4_info),
        candidate=dict(kind='fa_next_v6_kv_prefetch', object=str(v6_obj), sha256=v6_sha,
                       symbol=v6_sym.decode(), block_dim=32,
                       build_report=build_report),
        shape=dict(b=b, h=h, n=n, d=d, live=core.L, scale=scale,
                   tail_geometry=tail_geometry(n, int(core.L), args.bc)),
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
            del kp, vp, kp_nz, vp_nz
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
