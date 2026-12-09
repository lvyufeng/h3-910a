#!/usr/bin/env python3
"""Segment probe: the TBE flash-attention kernel at DiT attention geometry.

Builds and times the delivered TIK FA kernel (both the shipped package and the
user-accepted V1 file) for one DiT block: B=1, H=56, N=11378, D=128, FP16 on one
910A card. No model weights, no model forward; one attention call per block.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

RUN_ID = 'fa20261209c05f'
ROOT = Path('/home/h3-convrot-i8-' + RUN_ID)
RT = Path('/home/h3-variants-437-copied-runtime')
SOURCE_N, B, H, N, D = 11378, 1, 56, 11520, 128  # 11,378 tokens padded to a 128-aligned kernel length
WARMUP, MEASURE = 1, 5
BLOCKS, STEPS = 50, 50


def require(ok, code):
    if not ok:
        raise SystemExit('fa probe refused: ' + code)


def record(name, data):
    fd = os.open(ROOT / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as handle:
        handle.write(json.dumps(data, sort_keys=True, allow_nan=False) + '\n')


def bench(fa910a, tag, torch, q, k, v, report):
    import time as _time
    torch.npu.synchronize()
    begin = _time.perf_counter()
    out = fa910a.flash_attention_910a(q, k, v)
    torch.npu.synchronize()
    first = _time.perf_counter() - begin
    finite = bool(torch.isfinite(out).all())
    times = []
    for _ in range(WARMUP + MEASURE):
        torch.npu.synchronize()
        start = _time.perf_counter()
        fa910a.flash_attention_910a(q, k, v)
        torch.npu.synchronize()
        times.append(_time.perf_counter() - start)
    measured = times[WARMUP:]
    median = sorted(measured)[len(measured) // 2]
    macs = 2 * N * N * H * D
    entry = {'first_call_including_build_s': first, 'finite': finite,
             'profile_shape': list(out.shape),
             'measured_s': measured, 'median_s': median,
             'flops_per_call': 2 * macs, 'tflops': 2 * macs / median / 1e12,
             'per_block_s': median,
             'per_step_s_50_blocks': median * BLOCKS,
             'per_clip_s_50_steps': median * BLOCKS * STEPS}
    report[tag] = entry
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--describe', action='store_true')
    mode.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    plan = dict(run_id=RUN_ID, source_n=SOURCE_N, kernel_n=N, b=B, h=H, d=D, dtype='float16', blocks=BLOCKS, steps=STEPS)
    if args.describe:
        print(json.dumps(dict(plan, not_executed=True), sort_keys=True))
        return 0
    require(Path.cwd() == ROOT and Path(__file__).resolve().parent == ROOT, 'wrong_run_root')
    require((os.uname().sysname, os.uname().machine, os.uname().nodename) == ('Linux', 'aarch64', 'ascend58'),
            'wrong_host')
    report = dict(schema='h3.convrot.fa_segment_probe/v1', run_id=RUN_ID,
                  completed=False, model_weights_loaded=False, model_forward=False)
    report.update(plan)
    started = time.time()
    rc = 1
    try:
        import torch
        import torch_npu
        require(torch.__version__ == '2.10.0+cpu' and torch_npu.__version__ == '2.10.0.post7', 'torch_version')
        require(torch.npu.device_count() == 1, 'device_count')
        torch.npu.set_device(0)
        require(torch.npu.get_device_name(0) == 'Ascend910A', 'not_910a')
        report.update(torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                      device='Ascend910A/physical0')
        import fa910a
        require(Path(fa910a.__file__).resolve().parent == ROOT, 'driver_origin')
        fa910a._LIB_PATH = str(RT / 'fa' / 'libfa910a.so')
        require(Path(fa910a._LIB_PATH).is_file(), 'launcher_library_missing')
        torch.manual_seed(20261209)
        q = torch.randn((B, H, N, D), dtype=torch.float16, device='npu:0') * 0.02
        k = torch.randn((B, H, N, D), dtype=torch.float16, device='npu:0') * 0.02
        v = torch.randn((B, H, N, D), dtype=torch.float16, device='npu:0') * 0.02
        torch.npu.synchronize()
        report['baseline'] = {}
        fa910a._KERNEL_DIR = str(ROOT / 'kernels_baseline')
        (ROOT / 'kernels_baseline').mkdir(mode=0o700)
        bench(fa910a, 'baseline', torch, q, k, v, report['baseline'])
        report['baseline']['package'] = 'shipped flash_attention package'

        pkg = ROOT / 'fa_pkg_v1'
        if not pkg.exists():
            shutil.copytree(RT / 'fa', pkg)
        shutil.copyfile(Path(__file__).with_name('flash_attention_fwd_v1.py'),
                        pkg / 'flash_attention/ops/flash_attention/flash_attention_fwd.py')
        for name in [name for name in sys.modules if name.startswith('flash_attention')]:
            del sys.modules[name]
        sys.path.insert(0, str(pkg))
        fa910a._KERNEL_DIR = str(ROOT / 'kernels_v1')
        (ROOT / 'kernels_v1').mkdir(mode=0o700)
        report['v1'] = {}
        bench(fa910a, 'v1', torch, q, k, v, report['v1'])
        report['v1']['package'] = 'accepted V1 file over a private package copy'
        report['completed'] = True
        rc = 0
    except BaseException as exc:
        report.update(error_type=type(exc).__name__, error=str(exc)[:2000],
                      traceback=traceback.format_exc()[-4000:])
    report['wall_s'] = time.time() - started
    record('receipt.json', report)
    return rc


if __name__ == '__main__':
    sys.exit(main())
