#!/usr/bin/env python3
"""Segment probe: single-card video VAE decode on one 910A at production geometry.

Loads the shipped FL2VA video VAE (FP32 parameters, Half video autocast exactly as
the original defaults), decodes one 107-frame 800x448 latent, and reports warm
decode wall time. Uses the deployment's own wrapper and bundled code; no weights
are copied and no model weights are read into any client workspace.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

RUN_ID = 'vae20261209c06c'
ROOT = Path('/home/h3-convrot-i8-' + RUN_ID)
FL2VA = Path('/home/h3-variants-437-fl2va-source/FL2VA')
COMPONENT = FL2VA / 'video_vae'
LATENT_SHAPE = (1, 24, 32, 28, 50)          # 107 frames at 24 fps -> latent T=32; 448x800 -> 28x50
FRAMES, HEIGHT, WIDTH = 107, 448, 800
WARMUP, MEASURE = 1, 3


def require(ok, code):
    if not ok:
        raise SystemExit('vae probe refused: ' + code)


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
    plan = dict(run_id=RUN_ID, latent_shape=list(LATENT_SHAPE), frames=FRAMES, height=HEIGHT,
                width=WIDTH, warmup=WARMUP, measure=MEASURE, dtype='fp32 params, fp16 autocast')
    if args.describe:
        print(json.dumps(dict(plan, not_executed=True), sort_keys=True))
        return 0
    require(Path.cwd() == ROOT and Path(__file__).resolve().parent == ROOT, 'wrong_run_root')
    require((os.uname().sysname, os.uname().machine, os.uname().nodename) == ('Linux', 'aarch64', 'ascend58'),
            'wrong_host')
    report = dict(schema='h3.convrot.vae_probe/v1', run_id=RUN_ID,
                  completed=False, model_weights_copied=False)
    report.update(plan)
    started = time.time()
    rc = 1
    try:
        import torch_npu  # noqa: F401  installs torch.npu
        import torch
        require(torch.__version__ == '2.10.0+cpu' and torch_npu.__version__ == '2.10.0.post7', 'torch_version')
        require(torch.npu.device_count() == 1, 'device_count')
        torch.npu.set_device(0)
        require(torch.npu.get_device_name(0) == 'Ascend910A', 'not_910a')
        report.update(torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                      device='Ascend910A/physical0')
        sys.path.insert(0, str(FL2VA))
        from video_vae.minimax_h3_video_vae import MiniMaxH3VideoVAE
        import video_vae.minimax_h3_video_vae as wrapper
        report['wrapper_sha256'] = __import__('hashlib').sha256(
            Path(wrapper.__file__).resolve().read_bytes()).hexdigest()
        report['config_sha256'] = __import__('hashlib').sha256(
            (COMPONENT / 'config.json').read_bytes()).hexdigest()
        weights = COMPONENT / 'source' / 'model.safetensors'
        stat = weights.stat()
        report['weights'] = {'path': str(weights), 'bytes': stat.st_size,
                             'mtime_ns': stat.st_mtime_ns}
        report['phase'] = 'load'
        begin = time.perf_counter()
        model = MiniMaxH3VideoVAE.from_pretrained(str(COMPONENT))
        report['load_cpu_wall_s'] = time.perf_counter() - begin
        params = sum(p.numel() for p in model.parameters())
        report['parameter_count'] = params
        report['parameter_dtype'] = sorted({str(p.dtype) for p in model.parameters()})
        report['phase'] = 'to_device'
        begin = time.perf_counter()
        model = model.to('npu:0')
        model.eval()
        torch.npu.synchronize()
        report['to_device_wall_s'] = time.perf_counter() - begin
        torch.manual_seed(20261209)
        z = torch.randn(LATENT_SHAPE, dtype=torch.float32, device='npu:0')
        report['latent_sha256'] = __import__('hashlib').sha256(
            z.cpu().numpy().tobytes()).hexdigest() if hasattr(z, 'cpu') else None
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(0)
        report['phase'] = 'decode'
        inner = model.model
        report['decode_entry'] = 'decode'
        report['vae_ratio'] = getattr(inner, 'vae_ratio', None)
        torch.npu.reset_peak_memory_stats(0)
        cases = []
        for shape in ((1, 24, 4, 4, 4), (1, 24, 8, 8, 8), (1, 24, 32, 16, 16)):
            case = {'latent_shape': list(shape)}
            try:
                zz = torch.randn(shape, dtype=torch.float32, device='npu:0')
                torch.npu.synchronize()
                times = []
                for attempt in range(2 + 3):
                    torch.npu.synchronize()
                    start = time.perf_counter()
                    with torch.autocast('npu', dtype=torch.float16):
                        out = inner.decode(zz)
                    torch.npu.synchronize()
                    times.append(time.perf_counter() - start)
                case.update(ok=True, output_shape=list(out.shape),
                            times_s=times, median_s=sorted(times[2:])[1],
                            finite=bool(torch.isfinite(out).all()))
                out_cpu = out.detach().cpu()
                case['output_bytes'] = out_cpu.numel() * out_cpu.element_size()
                del out, out_cpu, zz
            except BaseException as exc:                  # noqa: BLE001 - per-case probe
                case.update(ok=False, error_type=type(exc).__name__, error=str(exc)[:400])
            cases.append(case)
            if case.get('ok'):
                peak = torch.npu.max_memory_allocated(0)
            torch.npu.synchronize()
        report['cases'] = cases
        report['decode_median_s'] = next((c['median_s'] for c in cases if c.get('ok')), None)
        report['times_s'] = next((c['times_s'] for c in cases if c.get('ok')), None)
        report['output_shape'] = next((c['output_shape'] for c in cases if c.get('ok')), None)
        report['output_finite'] = next((c['finite'] for c in cases if c.get('ok')), None)
        report['peak_allocated_bytes'] = torch.npu.max_memory_allocated(0)
        report['peak_reserved_bytes'] = torch.npu.max_memory_reserved(0)
        report['completed'] = True
        report['phase'] = 'complete'
        rc = 0
    except BaseException as exc:
        report.update(error_type=type(exc).__name__, error=str(exc)[:3000],
                      traceback=traceback.format_exc()[-4000:])
    report['wall_s'] = time.time() - started
    record('receipt.json', report)
    return rc


if __name__ == '__main__':
    sys.exit(main())
