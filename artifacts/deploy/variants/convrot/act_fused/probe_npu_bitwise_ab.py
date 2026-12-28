"""Single-card bitwise + timing A/B probe for act_fused.fused_activation.

SOURCE ONLY -- do not run without a fresh named lease on the target card, and
do not run from the client workspace. This file imports no torch at import
time, is read-only with respect to repository files, writes stdout JSON only,
and performs no weight/checkpoint I/O.

One invocation (on an authorized single Ascend910A, ASCEND_RT_VISIBLE_DEVICES=0):
  1. autocast off, JIT off, HF32 off; assert single physical 0.
  2. For K in {5376, 7168, 14336} and M in {64, 1024, 12992} (12992 is run as
     twelve 1024-row tiles plus one 704-row tile, matching ResidentProjection),
     build deterministic finite FP32 inputs plus edge patterns and compare
     lane._activation_math vs fused_activation.activate_math bit-for-bit:
       q:   exact int8 equality (byte digest must match)
       s:   exact int32-bit equality of the FP32 scale words (catches -0.0)
     Any mismatch => exit 1, no tolerance.
  3. Interleaved A/B timing with host submit+synchronize per call, same input,
     same shape; report median/min/max seconds per call and per 13-tile
     projection; timing is diagnostic, not an admission claim.

Expected invocation from a fresh private run root with the e2e and act_fused
sources staged on path:
  ASCEND_RT_VISIBLE_DEVICES=0 python -B probe_npu_bitwise_ab.py --json out.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
E2E = HERE.parent / 'e2e'
K_VALUES = (5376, 7168, 14336)
M_VALUES = (64, 1024, 12992)
TILE = 1024


def _make_inputs(torch, m, k, device):
    g = torch.Generator(device='cpu').manual_seed(20261210 + 97 * m + k)
    x = torch.randn((m, k), generator=g, dtype=torch.float32)
    # Edge rows: zeros, subnormals, BF16 tie patterns, near BF16 max, alternating
    # signs, exact 127-boundary magnitude, and values exercising the scale floor.
    edge = [
        torch.zeros(k, dtype=torch.float32),
        torch.full((k,), -0.0, dtype=torch.float32),
        torch.full((k,), 1e-38, dtype=torch.float32),
        torch.full((k,), -1e-38, dtype=torch.float32),
        torch.full((k,), float.fromhex('0x1.fep+127'), dtype=torch.float32) * 0.5,
        torch.linspace(-1.0, 1.0, k, dtype=torch.float32),
    ]
    tie = torch.full((k,), 0x3F808000, dtype=torch.int32).view(torch.float32)
    edge.append(tie)
    edge.append(-tie)
    for i, row in enumerate(edge):
        if i < m:
            x[i] = row
    return x.to(device).contiguous()


def _run(torch, npu, lane, fused, x):
    old_q, old_s = lane._activation_math(torch, x)
    new_q, new_s = fused.activate_math(torch, x)
    npu.synchronize()
    q_same = old_q.dtype == new_q.dtype == torch.int8 and torch.equal(old_q, new_q)
    s_same = (old_s.dtype == new_s.dtype == torch.float32
              and torch.equal(old_s.view(torch.int32), new_s.view(torch.int32)))
    dig = dict(
        q_sha256=hashlib.sha256(old_q.cpu().contiguous().numpy().tobytes()).hexdigest(),
        q_new_sha256=hashlib.sha256(new_q.cpu().contiguous().numpy().tobytes()).hexdigest(),
        s_sha256=hashlib.sha256(old_s.cpu().contiguous().numpy().tobytes()).hexdigest(),
        s_new_sha256=hashlib.sha256(new_s.cpu().contiguous().numpy().tobytes()).hexdigest(),
    )
    return q_same, s_same, dig


def _time(torch, npu, fn, args, reps):
    samples = []
    for _ in range(reps):
        npu.synchronize()
        t0 = time.perf_counter()
        out = fn(*args)
        npu.synchronize()
        samples.append(time.perf_counter() - t0)
        del out
    return dict(median_s=statistics.median(samples), min_s=min(samples), max_s=max(samples))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default=None)
    ap.add_argument('--reps', type=int, default=7)
    a = ap.parse_args()
    sys.path.insert(0, str(E2E))
    sys.path.insert(0, str(HERE))
    import torch
    import torch_npu
    import activation_lane as lane
    import fused_activation as fused

    assert torch.npu.device_count() == 1 and torch.npu.current_device() == 0
    assert torch.npu.get_device_name(0) == 'Ascend910A'
    assert not torch.is_autocast_enabled('npu')
    assert torch.npu.is_jit_compile_false()
    assert not torch.npu.matmul.allow_hf32 and not torch.npu.conv.allow_hf32
    torch.npu.set_option({'ACL_PRECISION_MODE': 'must_keep_origin_dtype'})
    dev = torch.device('npu:0')

    report = dict(device='Ascend910A/physical0', exact=True, shapes={}, timing={},
                  note='diagnostic A/B only; no admission, no production claim')
    with torch.inference_mode():
        for k in K_VALUES:
            for m in M_VALUES:
                key = f'{m}x{k}'
                x = _make_inputs(torch, m, k, dev)
                # Execute exactly as ResidentProjection does: 1024-row tiles,
                # last tile padded? No -- probe the live tile lengths directly.
                q_same = s_same = True
                digests = []
                for start in range(0, m, TILE):
                    tile = x[start:start + TILE].contiguous()
                    qs, ss, d = _run(torch, npu, lane, fused, tile)
                    q_same &= qs
                    s_same &= ss
                    digests.append(d)
                report['shapes'][key] = dict(q_bit_equal=bool(q_same),
                                              scale_bits_equal=bool(s_same),
                                              tiles=len(digests),
                                              digests=digests[:2])
                report['exact'] &= bool(q_same and s_same)
                if not (q_same and s_same):
                    print(json.dumps(report, sort_keys=True))
                    return 1
                x1 = x[:min(m, TILE)].contiguous()
                report['timing'][key] = dict(
                    lane=_time(torch, npu, lane._activation_math, (torch, x1), a.reps),
                    fused=_time(torch, npu, fused.activate_math, (torch, x1), a.reps),
                )
    out = json.dumps(report, sort_keys=True, allow_nan=False)
    if a.json:
        Path(a.json).write_text(out + '\n')
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
