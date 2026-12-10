"""Exact C02 CK activation candidate for Ascend910A (eager torch_npu, no build).

ck_activation_i8(x) takes dense, finite float32 [M,5376] on NPU; returns dense
int8 [M,5376] and *unrounded* float32 row scales [M] on that NPU. No implicit
copy of host tensors, dtype conversion of inputs, host oracle, or CPU fallback
path. Run with autocast and JIT off. This is not a live production input path.

Probe: externally obtain permission/lease; stage just this file in a fresh
owned mode-0700 run root, cd there, use pinned torch + torch_npu/CANN and
ASCEND_RT_VISIBLE_DEVICES=0. Run python -B activation910a.py --probe
--run-root "$PWD" [--warm-runs 3]. The driver creates a single-use marker;
stdout is bounded JSON (digests/metadata/timings, never tensors). --describe
does not import torch or access a device. Never replay a consumed run root.
"""
from __future__ import annotations

import hashlib

M_C02, K = 16, 5376
# ckquant_c02_validation_20261208.json, row-major little-endian words
C02 = {
    'float_input': '655688032779d631e394daa73ccba8c0c11ffe4b650bf8cf54bd0c1271789052',
    'activation_i8': '471c4237aed3123a09a72196a7d0b0dc1bc43baac44029c8d019ec54f87f0f38',
    'activation_row_scale': '1078e15f196f2a69666c30512ced455094dd526b73e0474f91111bb96edda5bb',
}


def _rotate(x):
    """CK int8_linear.cu H4, *not* a reassociated two-butterfly FWHT."""
    import torch
    shape = x.shape
    for stride in (1, 4, 16, 64):
        # Independent blocks of 4*stride, hence never mixing 256-wide groups.
        lanes = x.reshape(-1, 4, stride).transpose(0, 1).contiguous()
        a, b, c, d = (lanes[i] for i in range(4))
        ab = a + b
        sums = torch.stack((((ab + c) - d), ((ab - c) + d),
                            (((a - b) + c) + d), (((b - a) + c) + d)))
        x = (sums * 0.5).transpose(0, 1).contiguous()
    return x.reshape(shape)


def _bf16_rne(x):
    """Finite FP32 -> BF16 RN-even -> FP32, without a BF16/Half cast.

    Add 0x7fff + the last retained bit, then clear the low 16 bits (including
    for negative words). The exponent-all-ones branch mirrors the CK oracle.
    """
    import torch
    w = x.contiguous().view(torch.int32)
    odd = (w & 0x10000).ne(0).to(torch.int32)
    rounded = (w + 0x7fff + odd) & -0x10000
    return torch.where((w & 0x7f800000) == 0x7f800000, w, rounded).view(torch.float32)


def _activation_math(x):
    """Device-polymorphic arithmetic; CPU used only by explicitly local tests."""
    import torch
    rotated = _rotate(x)
    absmax = rotated.abs().amax(dim=1).clamp(max=float.fromhex('0x1.fep+127'))
    scales = (absmax * (1.0 / 127.0)).clamp(min=1e-30)
    ratio = _bf16_rne(rotated) / _bf16_rne(scales).reshape(-1, 1)
    q = _bf16_rne(ratio).round().clamp(-128, 127).to(torch.int8)
    return q.contiguous(), scales.contiguous()


def ck_activation_i8(x):
    """NPU-only entry; x is finite, contiguous FP32 in ordinary ND storage."""
    import torch
    if not isinstance(x, torch.Tensor) or x.device.type != 'npu':
        raise ValueError('expected an NPU tensor; no CPU fallback')
    if (x.dtype != torch.float32 or x.ndim != 2 or x.shape[0] <= 0
            or x.shape[1] != K or not x.is_contiguous()):
        raise ValueError('expected contiguous float32 [M,5376], M>0')
    if torch.is_autocast_enabled('npu') or not torch.npu.is_jit_compile_false():
        raise RuntimeError('CK activation requires autocast and JIT off')
    with torch.inference_mode():
        return _activation_math(x)


def frozen_c02_input():
    """Generate ONLY the frozen host fixture; its libm/f32 bytes must match C02."""
    import array
    import math
    import sys
    import torch
    if sys.byteorder != 'little':
        raise RuntimeError('expected a little-endian station reader')
    data = array.array('f', (math.sin(0.001 * ((m + 1) * (i + 3)) + 0.37 * 20261208 % 1.0)
                             for m in range(M_C02) for i in range(K)))
    if data.itemsize != 4 or hashlib.sha256(data).hexdigest() != C02['float_input']:
        raise ValueError('frozen C02 float_input hash mismatch; no device work')
    return torch.frombuffer(data, dtype=torch.float32).reshape(M_C02, K)


def _cpu_digest(x):
    if x.device.type != 'cpu' or not x.is_contiguous():
        raise ValueError('hash requires contiguous CPU readback')
    return hashlib.sha256(x.detach().numpy()).hexdigest()


def _probe(root, warm_runs, report):
    import os
    from pathlib import Path
    import socket
    from time import perf_counter
    import warnings

    root = Path(root)
    here = Path(__file__).resolve()
    if (not root.is_absolute() or root != root.resolve() or root != Path.cwd()
            or root != here.parent or (root.stat().st_mode & 0o777) != 0o700
            or root.stat().st_uid != os.geteuid() or socket.gethostname() != 'ascend58'
            or os.environ.get('ASCEND_RT_VISIBLE_DEVICES') != '0'):
        raise ValueError('need private cwd/run-root with staged script on ascend58 physical 0')
    with (root / 'activation910a.started').open('x') as marker:
        marker.write(report['source_sha256'] + '\n')
    report['phase'] = 'runtime'
    import torch
    import torch_npu
    report.update(torch=str(torch.__version__), torch_npu=str(torch_npu.__version__))
    if (report['torch'] != '2.10.0+cpu' or report['torch_npu'] != '2.10.0.post7'
            or torch.npu.device_count() != 1 or torch.npu.get_device_name(0) != 'Ascend910A'
            or torch.distributed.is_initialized()):
        raise RuntimeError('unexpected runtime/device/distributed mode')
    torch.npu.set_device(0)
    # Standalone one-shot process; no global/shared toolkit settings are changed.
    torch.npu.set_option({'ACL_PRECISION_MODE': 'must_keep_origin_dtype'})
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.matmul.allow_hf32 = torch.npu.conv.allow_hf32 = False
    torch.set_warn_always(True)
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings('error', message=r'(?is).*(fall\s*back|fallback).*CPU.*')
        report['phase'] = 'input'
        x_cpu = frozen_c02_input()
        start = perf_counter()
        x = x_cpu.to('npu:0')
        torch.npu.synchronize()
        report['h2d_wall_s'] = perf_counter() - start
        # Audit copied FP32 words outside the transform timing.
        input_sha = _cpu_digest(x.cpu())
        if input_sha != C02['float_input']:
            raise ValueError('float input H2D round-trip hash mismatch')
        for run in range(1 + warm_runs):
            report['phase'] = 'transform'
            start = perf_counter()
            q, scales = ck_activation_i8(x)
            torch.npu.synchronize()
            elapsed = perf_counter() - start
            if (q.device != x.device or scales.device != x.device or q.shape != x.shape
                    or scales.shape != (M_C02,) or q.dtype != torch.int8 or scales.dtype != torch.float32):
                raise RuntimeError('unexpected output metadata')
            report['phase'] = 'verify'
            start = perf_counter()
            q_cpu, s_cpu = q.cpu(), scales.cpu()
            torch.npu.synchronize()
            read_s = perf_counter() - start
            got = dict(float_input=input_sha, activation_i8=_cpu_digest(q_cpu),
                       activation_row_scale=_cpu_digest(s_cpu))
            report['runs'].append(dict(wall_s=elapsed, output_d2h_wall_s=read_s, stations=got))
            if got != C02:
                raise ValueError('C02 station hash mismatch')
    report.update(phase='complete', exact=True)


def main():
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--describe', action='store_true')
    mode.add_argument('--probe', action='store_true')
    parser.add_argument('--run-root', help='fresh owned mode-0700 absolute run cwd containing this staged file')
    parser.add_argument('--warm-runs', type=int, choices=range(6), default=3)
    args = parser.parse_args()
    report = dict(scope='C02 synthetic frozen float32 activation only; no live activations or model',
                  shape=[M_C02, K], expected=C02, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if not args.describe:
        if not args.run_root:
            parser.error('--probe requires --run-root')
        report.update(phase='admission', exact=False, runs=[],
                      timing_scope='first then warm, eager transform host submit+synchronize; H2D/D2H/digests excluded')
        try:
            _probe(args.run_root, args.warm_runs, report)
        except Exception as exc:
            report['error'] = f'{type(exc).__name__}: {str(exc).splitlines()[0][:320]}'
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if args.describe or report['exact'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
