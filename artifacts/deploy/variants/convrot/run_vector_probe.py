#!/usr/bin/env python3
"""C25: device cost of the vector work inside one DiT layer-eval on 910A.

Times each candidate elementwise pipeline at production shapes (11378 tokens):
activation quant, int32 gather, dequant, gelu, rms_norm, residual add. No TIK
build, no model, no service; used to explain the assembled layer-eval overhead.
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from pathlib import Path

RUN_ID = 'vec20261209c25'
ROOT = Path('/home/h3-convrot-i8-' + RUN_ID)
TOKENS, M, TILES = 11378, 1024, 12
HIDDEN, N_QKV, N_UP, K_DOWN = 5376, 21504, 28672, 14336
FFN = 14336


def require(ok, code):
    if not ok:
        raise SystemExit('vector probe refused: ' + code)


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
        print(json.dumps(dict(run_id=RUN_ID, tokens=TOKENS, hidden=HIDDEN), sort_keys=True))
        return 0
    require(Path.cwd() == ROOT and Path(__file__).resolve().parent == ROOT, 'wrong_run_root')
    require((os.uname().sysname, os.uname().machine, os.uname().nodename) == ('Linux', 'aarch64', 'ascend58'), 'wrong_host')
    report = dict(schema='h3.convrot.vector_probe/v1', run_id=RUN_ID, completed=False, tokens=TOKENS)
    started = time.perf_counter()
    rc = 1
    try:
        import torch_npu  # noqa: F401
        import torch
        require(torch.npu.device_count() == 1, 'device_count')
        torch.npu.set_device(0)
        require(torch.npu.get_device_name(0) == 'Ascend910A', 'not_910a')
        dev = torch.device('npu', 0)
        torch.manual_seed(20261209)
        results = {}

        def bench(name, fn, reps=3):
            fn()
            torch.npu.synchronize()
            times = []
            for _ in range(reps):
                torch.npu.synchronize()
                begin = time.perf_counter()
                fn()
                torch.npu.synchronize()
                times.append(time.perf_counter() - begin)
            results[name] = {'times_s': times, 'median_s': sorted(times)[len(times) // 2]}

        x = (torch.randn((TOKENS, HIDDEN), dtype=torch.float32, device=dev) * 0.02).to(torch.float16)
        x7 = (torch.randn((TOKENS, 7168), dtype=torch.float32, device=dev) * 0.02).to(torch.float16)
        xdown = (torch.randn((TOKENS, K_DOWN), dtype=torch.float32, device=dev) * 0.02).to(torch.float16)
        acc = torch.randint(-1000, 1000, (TILES, N_QKV // 16, M, 16), dtype=torch.int32, device=dev)
        ystack = torch.randint(-1000, 1000, (TILES, N_UP // 16, M, 16), dtype=torch.int32, device=dev)
        wsc = torch.rand(N_QKV, dtype=torch.float32, device=dev) * 0.01 + 0.001
        wsc_up = torch.rand(N_UP, dtype=torch.float32, device=dev) * 0.01 + 0.001
        rms_w = torch.ones((HIDDEN,), dtype=torch.float16, device=dev)

        def quant(xx, k):
            amax = xx.abs().amax(dim=1).clamp_min(1e-6).float()
            q = (xx.float() / amax[:, None]).to(torch.int8)
            return amax, q

        def dequant(acc_t, n, rows, wsc_t):
            dense = acc_t.permute(0, 2, 1, 3).contiguous().view(rows, n)
            scale = torch.rand(rows, dtype=torch.float32, device=dev) * 0.01 + 0.001
            return (dense.float() * (scale / 127.0)[:, None] * wsc_t[None, :]).to(torch.float16)

        def pack(xx, k, rows):
            k1 = k // 32
            return xx.view(rows // M, M, k1, 32).permute(0, 2, 1, 3).contiguous()

        def rmsnorm(xx):
            return torch.nn.functional.rms_norm(xx, (HIDDEN,), rms_w, 1e-6)

        def gelu_mul(gate, value):
            return torch.nn.functional.gelu(gate) * value

        bench('quant_qkv_5376', lambda: quant(x, HIDDEN))
        bench('quant_up_5376', lambda: quant(x, HIDDEN))
        bench('quant_down_14336', lambda: quant(xdown, K_DOWN))
        bench('dequant_qkv_21504', lambda: dequant(acc, N_QKV, TILES * M, wsc))
        bench('dequant_up_28672', lambda: dequant(ystack, N_UP, TILES * M, wsc_up))
        bench('pack_qkv_5376', lambda: pack(torch.zeros((TILES * M, HIDDEN), dtype=torch.int8, device=dev), HIDDEN, TILES * M))
        bench('rmsnorm_5376', lambda: rmsnorm(x))
        gate = (torch.randn((TOKENS, FFN), dtype=torch.float32, device=dev) * 0.02).to(torch.float16)
        value = (torch.randn((TOKENS, FFN), dtype=torch.float32, device=dev) * 0.02).to(torch.float16)
        bench('gelu_mul_14336', lambda: gelu_mul(gate, value))
        bench('residual_add', lambda: x + x7.new_zeros((TOKENS, HIDDEN)))
        report['benchmarks'] = results
        total = sum(v['median_s'] for k, v in results.items()
                    if k in ('quant_qkv_5376', 'quant_down_14336', 'dequant_qkv_21504',
                             'dequant_up_28672', 'rmsnorm_5376', 'gelu_mul_14336', 'residual_add'))
        report['sum_of_representative_pipelines_s'] = total
        report['completed'] = True
        rc = 0
    except BaseException as exc:
        report.update(error_type=type(exc).__name__, error=str(exc)[:2000], traceback=traceback.format_exc()[-2000:])
    report['wall_s'] = time.perf_counter() - started
    record('receipt.json', report)
    return rc


if __name__ == '__main__':
    sys.exit(main())
