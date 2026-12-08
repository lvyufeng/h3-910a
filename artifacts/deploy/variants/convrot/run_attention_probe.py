#!/usr/bin/env python3
"""Segment probe: full attention cost on one 910A card at the production geometry.

No model weights are needed: the probe times the fused attention operator itself
at 11,378 tokens x 56 heads x 128 head_dim in bf16, which is what every DiT block
would pay on the device. This is a segment measurement, not a layer or a clip.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

RUN_ID = 'seg20261208c04e'
ROOT = Path('/home/h3-convrot-i8-' + RUN_ID)
TOKENS, HEADS, HEAD_DIM = 11378, 56, 128
DTYPE = 'bf16'
WARMUP, MEASURE = 2, 5
BLOCKS, FORWARDS, LANES = 50, 50, 8


def require(ok, code):
    if not ok:
        raise SystemExit('probe refused: ' + code)


def record(name, data):
    fd = os.open(ROOT / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as handle:
        handle.write(json.dumps(data, sort_keys=True, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--describe', action='store_true')
    mode.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    plan = dict(run_id=RUN_ID, tokens=TOKENS, heads=HEADS, head_dim=HEAD_DIM, dtype=DTYPE,
                blocks=BLOCKS, forwards=FORWARDS, lanes=LANES)
    if args.describe:
        print(json.dumps(dict(plan, not_executed=True), sort_keys=True))
        return 0
    require(Path.cwd() == ROOT and Path(__file__).resolve().parent == ROOT, 'wrong_run_root')
    require((os.uname().sysname, os.uname().machine, os.uname().nodename) == ('Linux', 'aarch64', 'ascend58'),
            'wrong_host')
    report = dict(schema='h3.convrot.attention_probe/v1', run_id=RUN_ID,
                  completed=False, model_weights_loaded=False, model_forward=False)
    report.update(plan)
    started = time.time()
    rc = 1
    try:
        sys.path.insert(0, str(Path('/home/h3-variants-437-copied-runtime/site')))
        import torch
        import torch_npu
        require(torch.__version__ == '2.10.0+cpu' and torch_npu.__version__ == '2.10.0.post7', 'version')
        require(torch.npu.device_count() == 1, 'device_count')
        torch.npu.set_device(0)
        require(torch.npu.get_device_name(0) == 'Ascend910A', 'not_910a')
        report.update(torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                      device='Ascend910A/physical0')
        dtype = torch.bfloat16
        q = torch.randn((1, HEADS, TOKENS, HEAD_DIM), dtype=dtype, device='npu:0')
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        torch.npu.synchronize()
        candidates = [name for name in dir(torch_npu) if 'attention' in name.lower() or 'fusion' in name.lower()]
        report['available_attention_apis'] = sorted(candidates)
        scale = 1.0 / (HEAD_DIM ** 0.5)
        q_bsh = q.transpose(1, 2).reshape(1, TOKENS, HEADS * HEAD_DIM)
        k_bsh = k.transpose(1, 2).reshape(1, TOKENS, HEADS * HEAD_DIM)
        v_bsh = v.transpose(1, 2).reshape(1, TOKENS, HEADS * HEAD_DIM)
        attempts = []
        def attempt(name, fn):
            try:
                out = fn()
                torch.npu.synchronize()
                attempts.append({'api': name, 'ok': True, 'out_shape': list(out.shape)})
                return fn
            except Exception as exc:                     # noqa: BLE001 - probe records failures
                attempts.append({'api': name, 'ok': False, 'error': str(exc)[:300]})
                return None
        working = attempt('fusion_attention_BNSD', lambda: torch_npu.npu_fusion_attention(
            q, k, v, HEADS, 'BNSD', scale=scale, keep_prob=1.0)[0])
        working = working or attempt('fusion_attention_BSH', lambda: torch_npu.npu_fusion_attention(
            q_bsh, k_bsh, v_bsh, HEADS, 'BSH', scale=scale, keep_prob=1.0)[0])
        working = working or attempt('prompt_flash_attention_BNSD', lambda: torch_npu.npu_prompt_flash_attention(
            q, k, v, num_heads=HEADS, input_layout='BNSD', scale_value=scale)[0])
        working = working or attempt('prompt_flash_attention_BSH', lambda: torch_npu.npu_prompt_flash_attention(
            q_bsh, k_bsh, v_bsh, num_heads=HEADS, input_layout='BSH', scale_value=scale)[0])
        report['attention_attempts'] = attempts
        require(working is not None, 'no_attention_api_accepted_this_shape')
        def one():
            torch.npu.synchronize()
            out = working()
            torch.npu.synchronize()
            return out
        for _ in range(WARMUP):
            one()
        times = []
        for _ in range(MEASURE):
            begin = time.perf_counter()
            one()
            times.append(time.perf_counter() - begin)
        median = sorted(times)[len(times) // 2]
        macs = 2 * TOKENS * TOKENS * HEADS * HEAD_DIM
        report.update(times_s=times, median_s=median,
                      macs_per_call=macs, flops_per_call=2 * macs,
                      tflops=2 * macs / median / 1e12,
                      memory={'q_bytes': q.numel() * 2, 'k_bytes': k.numel() * 2, 'v_bytes': v.numel() * 2},
                      per_clip={'attention_calls': BLOCKS * FORWARDS,
                                'attention_seconds_estimate': median * BLOCKS * FORWARDS},
                      completed=True)
        rc = 0
    except BaseException as exc:
        report.update(error_type=type(exc).__name__, error=str(exc)[:2000])
    report['wall_s'] = time.time() - started
    record('receipt.json', report)
    return rc


if __name__ == '__main__':
    sys.exit(main())
