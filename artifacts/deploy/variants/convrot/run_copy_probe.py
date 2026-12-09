#!/usr/bin/env python3
"""C17: is the VAE-attention copy pattern the real cost?

The VAE attention hands the kernel three non-contiguous [B,S,H,D] chunks of a
[B,S,3,H,D] qkv tensor. This probe times that copy pattern against an equivalent
permute+contiguous reformat, at the production shape, on one 910A card.
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from pathlib import Path

RUN_ID = 'copy20261209c17'
ROOT = Path('/home/h3-convrot-i8-' + RUN_ID)
B, S, H, D = 1, 8197, 32, 64
N = 8320


def require(ok, code):
    if not ok:
        raise SystemExit('copy probe refused: ' + code)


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
    if args.describe:
        print(json.dumps(dict(run_id=RUN_ID, shape=[B, S, H, D], padded_n=N), sort_keys=True))
        return 0
    require(Path.cwd() == ROOT and Path(__file__).resolve().parent == ROOT, 'wrong_run_root')
    require((os.uname().sysname, os.uname().machine, os.uname().nodename) == ('Linux', 'aarch64', 'ascend58'), 'wrong_host')
    report = dict(schema='h3.convrot.copy_probe/v1', run_id=RUN_ID, completed=False, shape=[B, S, H, D], padded_n=N)
    started = time.time()
    rc = 1
    try:
        import torch_npu  # noqa: F401
        import torch
        require(torch.npu.device_count() == 1, 'device_count')
        torch.npu.set_device(0)
        require(torch.npu.get_device_name(0) == 'Ascend910A', 'not_910a')
        torch.manual_seed(20261209)
        qkv = torch.randn((B, S, 3, H, D), dtype=torch.float16, device='npu:0') * 0.02
        q, k, v = qkv.unbind(2)                 # each [B,S,H,D], contiguous? unbind keeps strides -> strided
        report['chunk_contiguous'] = [bool(q.is_contiguous()), bool(k.is_contiguous()), bool(v.is_contiguous())]
        buffers = tuple(torch.zeros((B, H, N, D), dtype=torch.float16, device='npu:0') for _ in range(3))
        def timeit(fn, reps=5):
            times = []
            for _ in range(reps):
                torch.npu.synchronize()
                begin = time.perf_counter()
                fn()
                torch.npu.synchronize()
                times.append(time.perf_counter() - begin)
            return times
        def copy_strided():
            for dst, src in zip(buffers, (q, k, v)):
                dst[:, :, :S].copy_(src.transpose(1, 2))
        def permute_once():
            packed = qkv.permute(2, 0, 3, 1, 4).contiguous()   # [3,B,H,S,D]
            out = torch.empty((3, B, H, N, D), dtype=torch.float16, device='npu:0')
            out[:, :, :, :S].copy_(packed)
            return out
        report['copy_strided_s'] = timeit(copy_strided)
        report['permute_once_s'] = timeit(permute_once)
        report['copy_strided_median_s'] = sorted(report['copy_strided_s'])[2]
        report['permute_once_median_s'] = sorted(report['permute_once_s'])[2]
        report['completed'] = True
        rc = 0
    except BaseException as exc:
        report.update(error_type=type(exc).__name__, error=str(exc)[:2000], traceback=traceback.format_exc()[-2000:])
    report['wall_s'] = time.time() - started
    record('receipt.json', report)
    return rc


if __name__ == '__main__':
    sys.exit(main())
