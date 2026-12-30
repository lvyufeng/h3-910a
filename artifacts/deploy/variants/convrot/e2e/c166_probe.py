#!/usr/bin/env python3
"""C166 standalone bit-exact A/B probe for the DiT elementwise candidate.

SOURCE ONLY until the lead leases ts-58 card 0.  This file imports no torch at
module import time, touches no model weights and writes only the requested JSON
receipt.  It is deliberately independent of the e2e worker/guard chain: the
reference expressions below are verbatim copies of ``long_block._once``'s inner
helpers, and the baseline BF16 RNE is the pinned
``activation_lane._bf16_rne``.

One command (see c166_probe.sh for the exact environment):

    python c166_probe.py --json c166_probe_receipt.json

The probe:
  1. asserts a single Ascend910A physical device 0 with HF32/JIT off;
  2. builds real shapes (m=12992, live=12990, H=5376, HEADS=56, D=128,
     F=14336, tile=1024, 13 spans) and a realistic segment map;
  3. compares the current and candidate elementwise outputs bit by bit
     (int32/int16 words, not tolerances), including every span and the full
     qkv/finish elementwise chain;
  4. times the pieces and a 13-span elementwise-only block sequence, and
     extrapolates the saving onto the measured C165 elementwise/block terms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

H, HEADS, D, F, TILE = 5376, 56, 128, 14336, 1024
M, LIVE = 12992, 12990
EPS = 1e-5  # real_block_c39.EPS

# Real layout: text=734, cond=700, audio=356, video=11200, pad=2.
# Time rows 0/1/2 follow the C39 fixture's text/audio/video convention; cond is
# split into two keyframe groups and audio into two calls so that several tile
# boundaries exercise the multi-segment cat path.  Override with --segments-json.
DEFAULT_SEGMENTS = (
    (0, 734, 0, 1),        # text
    (734, 1084, 2, 0),     # cond keyframe group 1
    (1084, 1434, 2, 0),    # cond keyframe group 2
    (1434, 1612, 1, 2),    # audio call 1
    (1612, 1790, 1, 2),    # audio call 2
    (1790, 12990, 0, 0),   # video
    (12990, 12992, 0, 0),  # pad
)

C165_ELEMENTWISE_S = 0.236
C165_QKV_ELEM_S = 0.152
C165_FINISH_ELEM_S = 0.084
C165_BLOCK_S = 1.55


# --------------------------------------------------------------------------
# helpers with no torch dependency
# --------------------------------------------------------------------------
def _local_segments(segments, begin, end):
    """Exact copy of long_block.local_segments (asserts a complete tile)."""
    pts = []
    pos = 0
    for a, b, t, k in segments:
        lo = max(a, begin) - begin
        hi = min(b, end) - begin
        if hi > lo:
            if lo != pos:
                raise ValueError('segment gap/overlap in tile')
            pts.append((lo, hi, t, k))
            pos = hi
    if pos != end - begin:
        raise ValueError('incomplete tile segments')
    return pts


def _finish_out(segments, m):
    pos = 0
    for a, b, t, k in segments:
        if (a != pos or b <= a or b > m or t < 0 or not 0 <= k < 3):
            raise ValueError('segments must cover [0, m) contiguously with '
                             't>=0 and 0<=modality<3')
        pos = b
    if pos != m:
        raise ValueError('segments do not cover m=%d' % m)


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _digest(t):
    """SHA256 of the raw CPU bytes of a tensor (no CPU fallback for the op)."""
    arr = t.detach().cpu().contiguous()
    return hashlib.sha256(arr.numpy().tobytes()).hexdigest()


def _words(torch, t):
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32)
    if t.dtype == torch.float16:
        return t.contiguous().view(torch.int16)
    if t.dtype in (torch.int32, torch.int16):
        return t.contiguous()
    raise TypeError('unsupported dtype for bit compare: %r' % (t.dtype,))


def _compare(torch, a, b):
    """Exact word comparison; returns (equal, differing_words, max_abs|None)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False, -1, None
    wa, wb = _words(torch, a), _words(torch, b)
    if bool(torch.equal(wa, wb)):
        return True, 0, 0.0
    ndiff = int((wa != wb).sum().item())
    af = a.detach().cpu().float()
    bf = b.detach().cpu().float()
    try:
        mx = float((af - bf).abs().max().item())
        if not math.isfinite(mx):
            mx = None
    except Exception:
        mx = None
    return False, ndiff, mx


# --------------------------------------------------------------------------
# reference expressions: verbatim from long_block._once
# --------------------------------------------------------------------------
def _bf_ref(torch, lane, u):
    return lane._bf16_rne(torch, u.contiguous(), False)


def _rms_ref(torch, lane, u, w):
    return _bf_ref(torch, lane,
                   (u * torch.rsqrt(u.square().mean(-1, keepdim=True) + EPS)) * w)


def _shifted_ref(torch, lane, v, w, ss, sc, seg, mod):
    v = _rms_ref(torch, lane, v, w)
    return _bf_ref(torch, lane,
                   torch.cat([v[a:z] * (1. + mod[t, k, sc]) + mod[t, k, ss]
                              for a, z, t, k in seg]))


def _gated_ref(torch, lane, v, other, g, seg, mod):
    return _bf_ref(torch, lane,
                   torch.cat([v[a:z] + mod[t, k, g] * other[a:z]
                              for a, z, t, k in seg]))


def _rotate_ref(torch, lane, v, w, bb, ee, co, si):
    v = _rms_ref(torch, lane, v, w)
    lo, hi = v[..., :48], v[..., 48:96]
    lhs, rhs = co[bb:ee], si[bb:ee]
    return torch.cat((_bf_ref(torch, lane, lo * lhs - hi * rhs),
                      _bf_ref(torch, lane, hi * lhs + lo * rhs),
                      v[..., 96:]), -1)


def _swiglu_ref(torch, lane, gate, up):
    return _bf_ref(torch, lane,
                   _bf_ref(torch, lane, gate / (1. + torch.exp(-gate))) * up)


def _local_ref(torch, lane, attn, b, e, n):
    return _bf_ref(torch, lane,
                   attn[0, :, b:e, :].transpose(0, 1).contiguous()
                   .reshape(n, HEADS * D).float())


def _bank_copy_ref(torch, banks, index, b, e, v):
    banks[index][0, :, b:e, :].copy_(v.transpose(0, 1).to(torch.float16))


# --------------------------------------------------------------------------
# deterministic inputs
# --------------------------------------------------------------------------
def _make_inputs(torch, lane, dev, segments, times_count, seed=166):
    g = torch.Generator(device='cpu').manual_seed(seed)

    def rnd(shape, scale=1.0, dtype=torch.float32):
        x = torch.randn(shape, generator=g, dtype=torch.float32) * scale
        return x.to(dtype).to(dev)

    x = rnd((TILE, H), 0.2)
    qkv = rnd((TILE, 3, HEADS, D), 0.5)      # q/k/v slices are strided, as in _once
    fc1 = rnd((TILE, 2 * F), 1.0)            # gate/up are column slices, as in _once
    d_out = rnd((TILE, H), 0.2)
    d_fc2 = rnd((TILE, H), 0.2)
    w1 = (0.5 + torch.rand((H,), generator=g, dtype=torch.float32)).to(dev)
    w2 = (0.5 + torch.rand((H,), generator=g, dtype=torch.float32)).to(dev)
    wq = (0.5 + torch.rand((D,), generator=g, dtype=torch.float32)).to(dev)
    wk = (0.5 + torch.rand((D,), generator=g, dtype=torch.float32)).to(dev)
    mod = (torch.randn((times_count, 3, 6, H), generator=g,
                       dtype=torch.float32) * 0.05).to(dev)
    ang = (torch.rand((M, 48), generator=g, dtype=torch.float32) * 2.0
           - 1.0) * 3.141592653589793
    co = _bf_ref(torch, lane, ang.cos()).unsqueeze(1).contiguous().to(dev)
    si = _bf_ref(torch, lane, ang.sin()).unsqueeze(1).contiguous().to(dev)
    attn = rnd((1, HEADS, M, D), 0.5, dtype=torch.float16)
    banks_ref = [torch.empty((1, HEADS, M, D), device=dev, dtype=torch.float16)
                 for _ in range(3)]
    banks_cand = [torch.empty((1, HEADS, M, D), device=dev, dtype=torch.float16)
                  for _ in range(3)]
    out = torch.empty((M, H), device=dev, dtype=torch.float32)
    return dict(x=x, qkv=qkv, fc1=fc1, d_out=d_out, d_fc2=d_fc2, w1=w1, w2=w2,
                wq=wq, wk=wk, mod=mod, co=co, si=si, attn=attn,
                banks_ref=banks_ref, banks_cand=banks_cand, out=out)


# --------------------------------------------------------------------------
# timing
# --------------------------------------------------------------------------
def _time_calls(fn, npu, inner):
    t0 = time.perf_counter()
    for _ in range(inner):
        out = fn()
        del out
    npu.synchronize()
    return (time.perf_counter() - t0) / inner


def _bench_pair(ref_fn, cand_fn, npu, *, samples, inner, warmup=2):
    for _ in range(warmup):
        ref_fn()
        cand_fn()
    npu.synchronize()
    ref_s, cand_s = [], []
    for i in range(samples):
        if i % 2 == 0:
            ref_s.append(_time_calls(ref_fn, npu, inner))
            cand_s.append(_time_calls(cand_fn, npu, inner))
        else:
            cand_s.append(_time_calls(cand_fn, npu, inner))
            ref_s.append(_time_calls(ref_fn, npu, inner))

    def summary(xs):
        return dict(median_s=round(statistics.median(xs), 9),
                    min_s=round(min(xs), 9), max_s=round(max(xs), 9),
                    samples=len(xs), inner=inner)

    rm, cm = statistics.median(ref_s), statistics.median(cand_s)
    return dict(reference=summary(ref_s), candidate=summary(cand_s),
                delta_s=round(rm - cm, 9),
                speedup=round(rm / cm, 6) if cm > 0 else None,
                saved_fraction=round((rm - cm) / rm, 6) if rm > 0 else None)


def _bench_one(fn, npu, *, samples, inner, warmup=2):
    for _ in range(warmup):
        fn()
    npu.synchronize()
    xs = [_time_calls(fn, npu, inner) for _ in range(samples)]
    return dict(median_s=round(statistics.median(xs), 9),
                min_s=round(min(xs), 9), max_s=round(max(xs), 9),
                samples=samples, inner=inner)


# --------------------------------------------------------------------------
# BF16 RNE edge / bit-pattern check
# --------------------------------------------------------------------------
def _bf16_pattern_check(torch, lane, ops, dev, n_random=1 << 20, seed=166333):
    g = torch.Generator(device='cpu').manual_seed(seed)
    bits = torch.randint(0, 1 << 31, (n_random,), generator=g,
                        dtype=torch.int64)
    sign = torch.randint(0, 2, (n_random,), generator=g,
                        dtype=torch.int64) << 31
    bits = (bits | sign).to(torch.int32)
    edges = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF,
             0x00800000, 0x3F800000, 0x3F807FFF, 0x3F808000, 0x3F808001,
             0x3F80FFFF, 0xBF808000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000,
             0xFF800000, 0x7FC00000, 0x7FA00000, 0x0000FFFF, 0xFFFF0000]
    edge = torch.tensor(edges, dtype=torch.int64).to(torch.int32)
    x = torch.cat((bits, edge)).view(torch.float32).to(dev).contiguous()
    ref = lane._bf16_rne(torch, x, False)
    out = {'words': int(x.numel()),
           'note': 'random 32-bit patterns plus BF16 tie/subnormal/NaN edges',
           'variants': {}}
    for name, fn in ops.BF16_VARIANTS.items():
        try:
            cand = fn(torch, x)
            equal, ndiff, max_abs = _compare(torch, ref, cand)
            out['variants'][name] = dict(bit_equal=bool(equal),
                                         differing_words=int(ndiff),
                                         max_abs=max_abs)
        except Exception as exc:  # pragma: no cover - optional experiment
            out['variants'][name] = dict(error=str(exc)[:200])
    default = out['variants']['aicore_stack']
    out['bit_equal'] = bool(default.get('bit_equal'))
    out['differing_words'] = int(default.get('differing_words', -1))
    out['max_abs'] = default.get('max_abs')
    return out


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--json', default='c166_probe_receipt.json',
                    help='receipt path (default: %(default)s in cwd)')
    ap.add_argument('--segments-json', default=None,
                    help='optional JSON list of [begin,end,time_row,modality]')
    ap.add_argument('--samples', type=int, default=11,
                    help='timing samples per A/B piece (default: 11)')
    ap.add_argument('--inner', type=int, default=4,
                    help='calls per timing sample for the small pieces (default: 4)')
    ap.add_argument('--seq-samples', type=int, default=7,
                    help='timing samples for the 13-span elementwise sequences')
    ap.add_argument('--seed', type=int, default=166)
    args = ap.parse_args(argv)

    t_start = time.time()
    # ---- environment -----------------------------------------------------
    os.environ.setdefault('ASCEND_RT_VISIBLE_DEVICES', '0')
    import torch
    import torch_npu  # noqa: F401  (registers the npu backend)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.conv.allow_hf32 = False
    torch.npu.set_compile_mode(jit_compile=False)
    if (torch.npu.matmul.allow_hf32, torch.npu.conv.allow_hf32,
            torch.npu.is_jit_compile_false()) != (False, False, True):
        raise SystemExit('cannot disable HF32/JIT')
    if torch.npu.device_count() != 1 or torch.npu.current_device() != 0:
        raise SystemExit('expected exactly one visible NPU at physical 0')
    device_name = torch.npu.get_device_name(0)
    if device_name != 'Ascend910A':
        raise SystemExit('expected Ascend910A, got %r' % (device_name,))

    import activation_lane as lane
    try:
        from elem_fusion import ops
    except ImportError:
        import elem_fusion.ops as ops

    if args.segments_json:
        segments = [tuple(int(v) for v in row) for row in
                    json.loads(Path(args.segments_json).read_text())]
        segments_source = 'file:' + str(Path(args.segments_json))
    else:
        segments = list(DEFAULT_SEGMENTS)
        segments_source = 'builtin-representative-real-layout'
    _finish_out(segments, M)
    times_count = max(k for _, _, k, _ in segments) + 1
    if not 1 <= times_count <= 6:
        raise SystemExit('unexpected time-row count %d' % times_count)
    spans = [(i, min(i + TILE, M)) for i in range(0, M, TILE)]
    if len(spans) != 13:
        raise SystemExit('expected 13 spans, got %d' % len(spans))

    dev = torch.device('npu:0')
    env = dict(
        python=sys.version.split()[0],
        torch=torch.__version__,
        torch_npu=getattr(torch_npu, '__version__', None),
        device=device_name,
        visible_devices=os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),
        hf32_matmul=bool(torch.npu.matmul.allow_hf32),
        hf32_conv=bool(torch.npu.conv.allow_hf32),
        jit_compile_false=bool(torch.npu.is_jit_compile_false()),
        host=platform.node(),
    )
    print('[c166] device %s torch %s torch_npu %s' %
          (device_name, torch.__version__, env['torch_npu']), flush=True)

    src = {}
    for q in (HERE / 'activation_lane.py', HERE / 'activation910a.py',
              HERE / 'long_block.py', HERE / 'elem_fusion' / '__init__.py',
              HERE / 'elem_fusion' / 'ops.py',
              HERE / 'elem_fusion' / 'driver.py', Path(__file__).resolve()):
        p = q.resolve()
        if p.is_file():
            src[str(p.relative_to(HERE))] = _sha_file(p)

    inp = _make_inputs(torch, lane, dev, segments, times_count, seed=args.seed)
    x = inp['x']; qkv = inp['qkv']; fc1 = inp['fc1']
    d_out = inp['d_out']; d_fc2 = inp['d_fc2']
    w1 = inp['w1']; w2 = inp['w2']; wq = inp['wq']; wk = inp['wk']
    mod = inp['mod']; co = inp['co']; si = inp['si']; attn = inp['attn']
    banks_ref = inp['banks_ref']; banks_cand = inp['banks_cand']
    out = inp['out']

    # Input digest (small enough to bind the run; not a full tensor dump).
    ih = hashlib.sha256()
    for name, t in (('x', x), ('qkv', qkv), ('fc1', fc1), ('d_out', d_out),
                    ('d_fc2', d_fc2), ('w1', w1), ('w2', w2), ('wq', wq),
                    ('wk', wk), ('mod', mod), ('co', co), ('si', si)):
        ih.update(name.encode())
        ih.update(json.dumps(list(t.shape)).encode())
        ih.update(t.detach().cpu().contiguous().numpy().tobytes())
    ih.update(json.dumps([list(s) for s in segments]).encode())
    input_digest = ih.hexdigest()

    # ---- bit-exactness pass ---------------------------------------------
    print('[c166] bit-exactness pass...', flush=True)
    required = {}
    one_plus = ops.make_one_plus(torch, mod)

    def record(name, a, b, span=None):
        eq, nd, mx = _compare(torch, a, b)
        s = required.setdefault(name, dict(spans=0, all_bit_equal=True,
                                           first_mismatch=None))
        s['spans'] += 1
        if not eq:
            s['all_bit_equal'] = False
            if s['first_mismatch'] is None:
                s['first_mismatch'] = dict(span=span, differing_words=int(nd),
                                           max_abs=mx)
        return eq

    digests_span0 = {}

    def maybe_digest(name, a, b, span):
        if span != 0:
            return
        if not (a.is_contiguous() and b.is_contiguous()):
            a = a.contiguous(); b = b.contiguous()
        digests_span0[name] = dict(shape=list(a.shape), dtype=str(a.dtype),
                                   reference_sha256=_digest(a),
                                   candidate_sha256=_digest(b))

    all_spans_equal = True
    for span_idx, (b, e) in enumerate(spans):
        n = e - b
        seg = _local_segments(segments, b, e)
        xs = x[:n]; qs = qkv[:n]; fs = fc1[:n]
        dos = d_out[:n]; dfs = d_fc2[:n]

        # --- reference chain ---
        h_r = _shifted_ref(torch, lane, xs, w1, 0, 1, seg, mod)
        q_r = _rotate_ref(torch, lane, qs[:, 0], wq, b, e, co, si)
        k_r = _rotate_ref(torch, lane, qs[:, 1], wk, b, e, co, si)
        for i, v in enumerate((q_r, k_r, qs[:, 2])):
            _bank_copy_ref(torch, banks_ref, i, b, e, v)
        local_r = _local_ref(torch, lane, attn, b, e, n)
        mid_r = _gated_ref(torch, lane, xs, dos, 2, seg, mod)
        h2_r = _shifted_ref(torch, lane, mid_r, w2, 3, 4, seg, mod)
        gate_r, up_r = fs.split(F, -1)
        act_r = _swiglu_ref(torch, lane, gate_r, up_r)
        yy_r = _gated_ref(torch, lane, mid_r, dfs, 5, seg, mod)

        # --- candidate chain ---
        h_c = ops.shifted(torch, xs, w1, 0, 1, seg, mod, one_plus, EPS)
        q_c = ops.rotate(torch, qs[:, 0], wq, b, e, co, si, EPS)
        k_c = ops.rotate(torch, qs[:, 1], wk, b, e, co, si, EPS)
        for i, v in enumerate((q_c, k_c, qs[:, 2])):
            ops.bank_copy(torch, banks_cand, i, b, e, v,
                          mode='cast_then_transpose')
        local_c = ops.attention_local(torch, attn, b, e, n, HEADS, D)
        mid_c = ops.gated(torch, xs, dos, 2, seg, mod)
        h2_c = ops.shifted(torch, mid_c, w2, 3, 4, seg, mod, one_plus, EPS)
        gate_c, up_c = fs.split(F, -1)
        act_c = ops.swiglu_act(torch, gate_c, up_c)
        yy_c = ops.gated(torch, mid_c, dfs, 5, seg, mod)

        pairs = (('shifted_qkv', h_r, h_c), ('rotate_q', q_r, q_c),
                 ('rotate_k', k_r, k_c), ('attention_local', local_r, local_c),
                 ('gated_out', mid_r, mid_c), ('shifted_n2', h2_r, h2_c),
                 ('swiglu', act_r, act_c), ('gated_fc2', yy_r, yy_c))
        span_ok = True
        for name, a, bb in pairs:
            span_ok &= record(name, a, bb, span_idx)
            maybe_digest(name, a, bb, span_idx)
        all_spans_equal &= bool(span_ok)
        del h_r, q_r, k_r, local_r, mid_r, h2_r, gate_r, up_r, act_r, yy_r
        del h_c, q_c, k_c, local_c, mid_c, h2_c, gate_c, up_c, act_c, yy_c

    bank_ok = True
    for i in range(3):
        eq, nd, mx = _compare(torch, banks_ref[i], banks_cand[i])
        bank_ok &= bool(eq)
        required.setdefault('bank_copy', dict(spans=0, all_bit_equal=True,
                                              first_mismatch=None))
        required['bank_copy']['spans'] = len(spans)
        if not eq:
            required['bank_copy']['all_bit_equal'] = False
            if required['bank_copy']['first_mismatch'] is None:
                required['bank_copy']['first_mismatch'] = dict(
                    span='bank%d' % i, differing_words=int(nd), max_abs=mx)
    all_spans_equal &= bool(bank_ok)

    # Experimental bank copy variant (copy_ with implicit cast).
    bank_variants = {}
    try:
        src_v = qkv[:TILE, 0]
        ref_small = [torch.empty((1, HEADS, TILE, D), device=dev,
                                 dtype=torch.float16)]
        var_small = [torch.empty((1, HEADS, TILE, D), device=dev,
                                 dtype=torch.float16)]
        _bank_copy_ref(torch, ref_small, 0, 0, TILE, src_v)
        ops.bank_copy(torch, var_small, 0, 0, TILE, src_v,
                      mode='copy_cast_only')
        eq, nd, mx = _compare(torch, ref_small[0], var_small[0])
        bank_variants['copy_cast_only'] = dict(
            bit_equal=bool(eq), differing_words=int(nd), max_abs=mx)
        del ref_small, var_small
    except Exception as exc:  # pragma: no cover
        bank_variants['copy_cast_only'] = dict(error=str(exc)[:200])

    bf_patterns = _bf16_pattern_check(torch, lane, ops, dev)
    if not bf_patterns['bit_equal']:
        required.setdefault('bf16_rne_patterns', dict(
            spans=1, all_bit_equal=False,
            first_mismatch=dict(span='patterns',
                                differing_words=bf_patterns['differing_words'],
                                max_abs=bf_patterns['max_abs'])))
    else:
        required['bf16_rne_patterns'] = dict(spans=1, all_bit_equal=True,
                                             first_mismatch=None)

    required_all = all(v['all_bit_equal'] for v in required.values())
    print('[c166] required bit-exact: %s' % required_all, flush=True)

    # ---- timing ---------------------------------------------------------
    print('[c166] timing pass...', flush=True)
    npu = torch.npu

    # Representative multi-segment span for shifted/gated/local/bank pieces.
    sb, se = spans[1] if len(spans) > 1 else spans[0]
    sn = se - sb
    sseg = _local_segments(segments, sb, se)
    xs = x[:sn]; qs = qkv[:sn]; fs = fc1[:sn]
    dos = d_out[:sn]; dfs = d_fc2[:sn]

    pieces = {}

    def add_piece(name, ref_fn, cand_fn, inner=None):
        pieces[name] = _bench_pair(
            ref_fn, cand_fn, npu, samples=args.samples,
            inner=args.inner if inner is None else inner)

    add_piece('bf16_rne_tile',
              lambda: _bf_ref(torch, lane, xs),
              lambda: ops.bf16_rne_expanded(torch, xs))
    bf_variant_tile = {}
    for vname, vfn in ops.BF16_VARIANTS.items():
        try:
            bf_variant_tile[vname] = _bench_pair(
                lambda: _bf_ref(torch, lane, xs),
                lambda fn=vfn: fn(torch, xs),
                npu, samples=args.samples, inner=args.inner)
        except Exception as exc:  # experimental: never abort the default run
            bf_variant_tile[vname] = dict(error=str(exc)[:200])
    panel = torch.empty((sn, HEADS, 48), device=dev, dtype=torch.float32)
    panel.copy_(qkv[:sn, 0, :, :48])
    add_piece('bf16_rne_panel',
              lambda: _bf_ref(torch, lane, panel),
              lambda: ops.bf16_rne_expanded(torch, panel))
    bf_variant_panel = {}
    for vname, vfn in ops.BF16_VARIANTS.items():
        try:
            bf_variant_panel[vname] = _bench_pair(
                lambda: _bf_ref(torch, lane, panel),
                lambda fn=vfn: fn(torch, panel),
                npu, samples=args.samples, inner=args.inner)
        except Exception as exc:  # experimental: never abort the default run
            bf_variant_panel[vname] = dict(error=str(exc)[:200])
    add_piece('rms_tile',
              lambda: _rms_ref(torch, lane, xs, w1),
              lambda: ops.rms(torch, xs, w1, EPS))
    add_piece('shifted_multi',
              lambda: _shifted_ref(torch, lane, xs, w1, 0, 1, sseg, mod),
              lambda: ops.shifted(torch, xs, w1, 0, 1, sseg, mod,
                                  one_plus, EPS))
    seg_single = ((0, sn, 0, 0),)
    add_piece('shifted_single',
              lambda: _shifted_ref(torch, lane, xs, w1, 0, 1, seg_single, mod),
              lambda: ops.shifted(torch, xs, w1, 0, 1, seg_single, mod,
                                  one_plus, EPS))
    add_piece('rotate_q',
              lambda: _rotate_ref(torch, lane, qs[:, 0], wq, sb, se, co, si),
              lambda: ops.rotate(torch, qs[:, 0], wq, sb, se, co, si, EPS))
    add_piece('gated_multi',
              lambda: _gated_ref(torch, lane, xs, dos, 2, sseg, mod),
              lambda: ops.gated(torch, xs, dos, 2, sseg, mod))
    add_piece('gated_single',
              lambda: _gated_ref(torch, lane, xs, dos, 2, seg_single, mod),
              lambda: ops.gated(torch, xs, dos, 2, seg_single, mod))
    add_piece('swiglu',
              lambda: _swiglu_ref(torch, lane, *fs.split(F, -1)),
              lambda: ops.swiglu_act(torch, *fs.split(F, -1)))
    add_piece('attention_local',
              lambda: _local_ref(torch, lane, attn, sb, se, sn),
              lambda: ops.attention_local(torch, attn, sb, se, sn, HEADS, D))
    add_piece('bank_copy',
              lambda: _bank_copy_ref(torch, banks_ref, 0, sb, se, qs[:, 0]),
              lambda: ops.bank_copy(torch, banks_cand, 0, sb, se, qs[:, 0],
                                    mode='cast_then_transpose'))
    try:
        add_piece('bank_copy_copycast',
                  lambda: _bank_copy_ref(torch, banks_ref, 0, sb, se, qs[:, 0]),
                  lambda: ops.bank_copy(torch, banks_cand, 0, sb, se, qs[:, 0],
                                        mode='copy_cast_only'))
    except Exception as exc:  # experimental: never abort the default run
        pieces['bank_copy_copycast'] = dict(error=str(exc)[:200])

    setup = _bench_one(lambda: ops.make_one_plus(torch, mod), npu,
                       samples=args.samples, inner=args.inner)

    # 13-span elementwise-only sequences (no projections, no attention kernel).
    def qkv_seq_ref():
        for b, e in spans:
            n = e - b
            seg = _local_segments(segments, b, e)
            h = _shifted_ref(torch, lane, x[:n], w1, 0, 1, seg, mod)
            q = _rotate_ref(torch, lane, qkv[:n, 0], wq, b, e, co, si)
            k = _rotate_ref(torch, lane, qkv[:n, 1], wk, b, e, co, si)
            for i, v in enumerate((q, k, qkv[:n, 2])):
                _bank_copy_ref(torch, banks_ref, i, b, e, v)

    def qkv_seq_cand():
        for b, e in spans:
            n = e - b
            seg = _local_segments(segments, b, e)
            h = ops.shifted(torch, x[:n], w1, 0, 1, seg, mod, one_plus, EPS)
            q = ops.rotate(torch, qkv[:n, 0], wq, b, e, co, si, EPS)
            k = ops.rotate(torch, qkv[:n, 1], wk, b, e, co, si, EPS)
            for i, v in enumerate((q, k, qkv[:n, 2])):
                ops.bank_copy(torch, banks_cand, i, b, e, v,
                              mode='cast_then_transpose')

    def finish_seq_ref():
        for b, e in spans:
            n = e - b
            seg = _local_segments(segments, b, e)
            local = _local_ref(torch, lane, attn, b, e, n)
            mid = _gated_ref(torch, lane, x[:n], d_out[:n], 2, seg, mod)
            h = _shifted_ref(torch, lane, mid, w2, 3, 4, seg, mod)
            gate, up = fc1[:n].split(F, -1)
            act = _swiglu_ref(torch, lane, gate, up)
            yy = _gated_ref(torch, lane, mid, d_fc2[:n], 5, seg, mod)
            out[b:e].copy_(yy)

    def finish_seq_cand():
        for b, e in spans:
            n = e - b
            seg = _local_segments(segments, b, e)
            local = ops.attention_local(torch, attn, b, e, n, HEADS, D)
            mid = ops.gated(torch, x[:n], d_out[:n], 2, seg, mod)
            h = ops.shifted(torch, mid, w2, 3, 4, seg, mod, one_plus, EPS)
            gate, up = fc1[:n].split(F, -1)
            act = ops.swiglu_act(torch, gate, up)
            yy = ops.gated(torch, mid, d_fc2[:n], 5, seg, mod)
            out[b:e].copy_(yy)

    qkv_seq = _bench_pair(qkv_seq_ref, qkv_seq_cand, npu,
                          samples=args.seq_samples, inner=1, warmup=1)
    finish_seq = _bench_pair(finish_seq_ref, finish_seq_cand, npu,
                             samples=args.seq_samples, inner=1, warmup=1)

    ref_total = qkv_seq['reference']['median_s'] + finish_seq['reference']['median_s']
    cand_total = qkv_seq['candidate']['median_s'] + finish_seq['candidate']['median_s']
    saved = ref_total - cand_total
    frac = (saved / ref_total) if ref_total > 0 else 0.0

    exact_variants = [name for name, rec in
                      bf_patterns.get('variants', {}).items()
                      if rec.get('bit_equal') is True
                      and bf_variant_tile.get(name, {}).get('candidate', {})
                      .get('median_s') is not None]
    fastest_exact = (min(exact_variants,
                         key=lambda n: bf_variant_tile[n]['candidate']['median_s'])
                     if exact_variants else None)
    recommendation = dict(
        default_bf16_variant='aicore_stack',
        fastest_bit_exact_on_patterns=fastest_exact,
        fastest_bit_exact_tile_s=(bf_variant_tile[fastest_exact]['candidate']['median_s']
                                  if fastest_exact else None),
        default_tile_s=(bf_variant_tile.get('aicore_stack', {})
                        .get('candidate', {}).get('median_s')),
        note=('experimental variants were only pattern-checked, not run through '
              'the full elementwise pipeline; promote one only after a full '
              'bit-exact pass with driver bf=<variant>'),
    )
    projection = dict(
        note=('probe sequence excludes projections/attention interleaving; the '
              'last four entries apply the probe ratio to the measured C165 '
              'elementwise term, not a device measurement of the full block'),
        probe_qkv_ref_s=qkv_seq['reference']['median_s'],
        probe_qkv_cand_s=qkv_seq['candidate']['median_s'],
        probe_finish_ref_s=finish_seq['reference']['median_s'],
        probe_finish_cand_s=finish_seq['candidate']['median_s'],
        probe_total_ref_s=ref_total,
        probe_total_cand_s=cand_total,
        probe_saved_s=saved,
        probe_saved_fraction=frac,
        c165_elementwise_s=C165_ELEMENTWISE_S,
        c165_qkv_elem_s=C165_QKV_ELEM_S,
        c165_finish_elem_s=C165_FINISH_ELEM_S,
        projected_elementwise_s=round(C165_ELEMENTWISE_S * (cand_total / ref_total), 6)
        if ref_total > 0 else None,
        projected_saving_s=round(C165_ELEMENTWISE_S * frac, 6),
        projected_block_s=round(C165_BLOCK_S - C165_ELEMENTWISE_S * frac, 6),
        projected_block_percent_saved=round(
            100.0 * C165_ELEMENTWISE_S * frac / C165_BLOCK_S, 4),
    )

    # ---- receipt ---------------------------------------------------------
    receipt = dict(
        schema='c166-elem-fusion-probe-v1',
        scope=('standalone elementwise A/B candidate probe; diagnostic only; '
               'no admission, no production claim'),
        command=' '.join([sys.executable] + sys.argv),
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t_start)),
        wall_s=round(time.time() - t_start, 3),
        environment=env,
        shapes=dict(m=M, live=LIVE, H=H, HEADS=HEADS, D=D, F=F, tile=TILE,
                    spans=len(spans), times=times_count, eps=EPS),
        segments=[list(s) for s in segments],
        segments_source=segments_source,
        span_list=[list(s) for s in spans],
        input_digest_sha256=input_digest,
        source_sha256=src,
        candidate=dict(
            bf16_rne=('default = AI-Core-friendly bitwise-free RNE '
                      '(signed int16 high halfword + FP32 parity); the other '
                      'variants (nozero/nocast/remainder/integer/native-cast) '
                      'are measured, not selected'),
            shifted_gated='preallocated per-tile buffer, per-segment mul/add; '
                          'no torch.cat',
            adaln='1.+mod precomputed once per block',
            bank_copy='cast_to_fp16 then transpose (elementwise cast)',
            attention_local='same transpose/contiguous/float, default BF16 RNE',
            swiglu='same expression, default BF16 RNE',
            driver='elem_fusion.driver.make_once / install',
        ),
        policy=dict(
            bit_exact_required=True,
            tolerance_used=False,
            mismatch_exit_code=1,
            experimental_variants_never_selected_automatically=True,
        ),
        bit_exact=required,
        bit_exact_all_required=bool(required_all),
        pipeline_all_spans_equal=bool(all_spans_equal),
        bank_copy_variants=bank_variants,
        bf16_pattern_check=bf_patterns,
        digests_span0=digests_span0,
        timing=dict(pieces=pieces, setup_one_plus=setup,
                    bf16_variants_tile=bf_variant_tile,
                    bf16_variants_panel=bf_variant_panel,
                    qkv_elementwise_sequence=qkv_seq,
                    finish_elementwise_sequence=finish_seq),
        projection=projection,
        recommendation=recommendation,
        notes=[
            'Reference expressions are verbatim copies of long_block._once.',
            'Bit comparison is on raw int32/int16 words; no tolerance.',
            'Timing is a standalone elementwise-only A/B, not an e2e block run.',
            'Projection applies the probe ratio to the C165 elementwise term.',
            'The candidate driver (elem_fusion.driver) was not executed here; '
            'this probe exercises the same ops module the driver calls.',
        ],
    )
    blob = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False)
    outp = Path(args.json)
    tmp = outp.with_name(outp.name + '.tmp%d' % os.getpid())
    tmp.write_text(blob + '\n')
    os.replace(tmp, outp)
    print('[c166] receipt written: %s' % outp.resolve(), flush=True)
    print(json.dumps(dict(bit_exact_all_required=receipt['bit_exact_all_required'],
                          pipeline_all_spans_equal=receipt['pipeline_all_spans_equal'],
                          probe_saved_s=projection['probe_saved_s'],
                          probe_total_ref_s=projection['probe_total_ref_s'],
                          probe_total_cand_s=projection['probe_total_cand_s'],
                          projected_block_s=projection['projected_block_s'],
                          projected_block_percent_saved=projection[
                              'projected_block_percent_saved'],
                          fastest_bit_exact_on_patterns=recommendation[
                              'fastest_bit_exact_on_patterns']),
                     indent=2), flush=True)
    return 0 if receipt['bit_exact_all_required'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
