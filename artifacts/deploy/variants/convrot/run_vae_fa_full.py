#!/usr/bin/env python3
"""C12: TBE FA at the VAE attention shape, then one tile decode through it.

The VAE decoder issues 36 identical full-attention calls per 256px tile with
shape [1, 8197, 32, 64] and no mask, which is exactly what the accepted TBE FA
driver can take. This probe first times that kernel at the padded shape, then
swaps the VAE attention for it and times one tile decode.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

RUN_ID = 'vae20261209c19'
ROOT = Path('/home/h3-convrot-i8-' + RUN_ID)
FL2VA = Path('/home/h3-variants-437-fl2va-source/FL2VA')
COMPONENT = FL2VA / 'video_vae'
RT = Path('/home/h3-variants-437-copied-runtime')
TILE_LATENT = (1, 24, 32, 16, 16)
VAE_CALLS_PER_TILE = 36


def require(ok, code):
    if not ok:
        raise SystemExit('vae fa probe refused: ' + code)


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
    plan = dict(run_id=RUN_ID, tile_latent=list(TILE_LATENT),
                vae_attention_shape=[1, 8197, 32, 64], padded_n=8320,
                vae_attention_calls_per_tile=VAE_CALLS_PER_TILE)
    if args.describe:
        print(json.dumps(dict(plan, not_executed=True), sort_keys=True))
        return 0
    require(Path.cwd() == ROOT and Path(__file__).resolve().parent == ROOT, 'wrong_run_root')
    require((os.uname().sysname, os.uname().machine, os.uname().nodename) == ('Linux', 'aarch64', 'ascend58'),
            'wrong_host')
    report = dict(schema='h3.convrot.vae_fa_probe/v1', run_id=RUN_ID, completed=False,
                  substituted_operator='VAE attention: torch SDPA -> accepted TBE FA kernel')
    report.update(plan)
    started = time.time()
    rc = 1
    try:
        import torch_npu  # noqa: F401
        import torch
        require(torch.__version__ == '2.10.0+cpu' and torch_npu.__version__ == '2.10.0.post7', 'torch_version')
        require(torch.npu.device_count() == 1, 'device_count')
        torch.npu.set_device(0)
        require(torch.npu.get_device_name(0) == 'Ascend910A', 'not_910a')
        report.update(torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                      device='Ascend910A/physical0')
        import fa910a
        require(Path(fa910a.__file__).resolve().parent == ROOT, 'driver_origin')
        fa910a._LIB_PATH = str(RT / 'fa' / 'libfa910a.so')
        fa910a._KERNEL_DIR = str(ROOT / 'fa_kernels')
        (ROOT / 'fa_kernels').mkdir(mode=0o700)
        report['phase'] = 'fa_microbench'
        B, H, S, D = 1, 32, 8197, 64
        N_PAD = 8320
        q = torch.randn((B, H, N_PAD, D), dtype=torch.float16, device='npu:0') * 0.02
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        torch.npu.synchronize()
        begin = time.perf_counter()
        out = fa910a.flash_attention_910a(q, k, v)
        torch.npu.synchronize()
        report['fa_first_call_including_build_s'] = time.perf_counter() - begin
        report['fa_first_output_shape'] = list(out.shape)
        fa_times = []
        for _ in range(6):
            torch.npu.synchronize()
            begin = time.perf_counter()
            out = fa910a.flash_attention_910a(q, k, v)
            torch.npu.synchronize()
            fa_times.append(time.perf_counter() - begin)
        fa_median = sorted(fa_times)[len(fa_times) // 2]
        report['fa_times_s'] = fa_times
        report['fa_median_s'] = fa_median
        report['fa_tflops'] = 2 * N_PAD * N_PAD * H * D / fa_median / 1e12
        report['fa_36_calls_s'] = fa_median * VAE_CALLS_PER_TILE
        report['phase'] = 'load_vae'
        sys.path.insert(0, str(FL2VA))
        from video_vae.minimax_h3_video_vae import MiniMaxH3VideoVAE
        begin = time.perf_counter()
        model = MiniMaxH3VideoVAE.from_pretrained(str(COMPONENT))
        report['load_cpu_wall_s'] = time.perf_counter() - begin
        begin = time.perf_counter()
        model = model.to('npu:0').eval()
        torch.npu.synchronize()
        report['to_device_wall_s'] = time.perf_counter() - begin
        report['phase'] = 'patch_attention'
        stats = {'calls': 0, 'fa_total_s': 0.0, 'buffers': {}, 'events': [],
                 'stream_ptr': None, 'stream_ids': set()}
        def fa_attention(query, key, value, causal=False, mask_mod=None, block_sparse=None, aux_tensors=None):
            require(mask_mod is None and block_sparse is None and causal is False, 'unexpected_mask_in_vae_attention')
            b, s, h, d = query.shape
            n = s + (128 - s % 128) % 128
            key_shape = (b, h, n, d)
            bufs = stats['buffers'].get(key_shape)
            if bufs is None:
                bufs = tuple(torch.zeros(key_shape, dtype=query.dtype, device=query.device) for _ in range(3))
                stats['buffers'][key_shape] = bufs
            qq, kk, vv = bufs
            qq[:, :, :s].copy_(query.transpose(1, 2))
            kk[:, :, :s].copy_(key.transpose(1, 2))
            vv[:, :, :s].copy_(value.transpose(1, 2))
            stream = torch.npu.current_stream()
            if stats['stream_ptr'] is None:
                stats['stream_ptr'] = int(stream.npu_stream)
            ev_start = torch.npu.Event(enable_timing=True)
            ev_end = torch.npu.Event(enable_timing=True)
            ev_start.record()
            begin = time.perf_counter()
            out = fa910a.flash_attention_910a(qq, kk, vv)
            stats['fa_total_s'] += time.perf_counter() - begin
            ev_end.record()
            stats['events'].append((ev_start, ev_end))
            stats['calls'] += 1
            return out[:, :, :s].transpose(1, 2).contiguous()
        import video_vae.attention as va
        import video_vae.flash as vf
        va.flash_attn = fa_attention
        vf.flash_attn = fa_attention
        report['phase'] = 'tile_decode_with_fa'
        tile = torch.randn(TILE_LATENT, dtype=torch.float32, device='npu:0')
        inner = model.model
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(0)
        begin = time.perf_counter()
        with torch.autocast('npu', dtype=torch.float16):
            tile_out = inner.decode(tile)
        torch.npu.synchronize()
        report['tile_decode_s'] = time.perf_counter() - begin
        report['tile_output_shape'] = list(tile_out.shape)
        report['tile_output_finite'] = bool(torch.isfinite(tile_out).all())
        report['attention_calls'] = stats['calls']
        report['attention_total_s'] = stats['fa_total_s']
        report['attention_buffers'] = {str(k): [x.numel()*x.element_size() for x in v] for k, v in stats['buffers'].items()}
        # Second decode with FA in the same process: separates cold compile from warm cost.
        # Full-clip tiled decode: cold then warm. The single-tile cold pass above
        # already paid the graph compile for this process.
        report['phase'] = 'full_tiled_decode'
        z_full = torch.randn((1, 24, 32, 28, 50), dtype=torch.float32, device='npu:0')
        torch.npu.synchronize()
        begin = time.perf_counter()
        with torch.autocast('npu', dtype=torch.float16):
            full_out = inner.tiled_decode(z_full)
        torch.npu.synchronize()
        report['full_tiled_decode_cold_s'] = time.perf_counter() - begin
        report['full_output_shape'] = list(full_out.shape)
        report['full_output_finite'] = bool(torch.isfinite(full_out).all())
        full_times = []
        for _ in range(2):
            torch.npu.synchronize()
            begin = time.perf_counter()
            with torch.autocast('npu', dtype=torch.float16):
                full_out = inner.tiled_decode(z_full)
            torch.npu.synchronize()
            full_times.append(time.perf_counter() - begin)
        report['full_tiled_decode_warm_s'] = full_times
        report['full_tiled_decode_warm_median_s'] = sorted(full_times)[1]
        del full_out
        report['phase'] = 'tile_decode_with_fa_second'

        torch.npu.synchronize()
        begin = time.perf_counter()
        with torch.autocast('npu', dtype=torch.float16):
            tile_out2 = inner.decode(tile)
        torch.npu.synchronize()
        report['tile_decode_second_s'] = time.perf_counter() - begin
        report['tile_second_finite'] = bool(torch.isfinite(tile_out2).all())
        report['phase'] = 'tile_decode_with_fa_third'
        torch.npu.synchronize()
        begin = time.perf_counter()
        with torch.autocast('npu', dtype=torch.float16):
            tile_out3 = inner.decode(tile)
        torch.npu.synchronize()
        report['tile_decode_third_s'] = time.perf_counter() - begin
        report['attention_calls_total'] = stats['calls']
        torch.npu.synchronize()
        ev_times = [a.elapsed_time(b) for a, b in stats['events']]
        report['event_ms_sorted'] = sorted(round(v, 3) for v in ev_times)
        report['event_median_ms'] = sorted(ev_times)[len(ev_times) // 2]
        report['event_total_s'] = sum(ev_times) / 1000.0
        report['stream_ptr'] = stats['stream_ptr']
        report['default_stream_ptr'] = int(torch.npu.default_stream().npu_stream)
        report['phase'] = 'post_load_fa_rebench'
        bench_times = []
        for _ in range(5):
            torch.npu.synchronize()
            begin = time.perf_counter()
            _ = fa910a.flash_attention_910a(q, k, v)
            torch.npu.synchronize()
            bench_times.append(time.perf_counter() - begin)
        report['post_load_fa_times_s'] = bench_times
        report['post_load_fa_median_s'] = sorted(bench_times)[2]
        torch.npu.synchronize()
        report['phase'] = 'post_load_fa_rebench_sync_group'
        group_times = []
        for _ in range(5):
            torch.npu.synchronize()
            begin = time.perf_counter()
            for _ in range(36):
                _ = fa910a.flash_attention_910a(q, k, v)
            torch.npu.synchronize()
            group_times.append(time.perf_counter() - begin)
        report['post_load_fa_36_times_s'] = group_times
        report['post_load_fa_36_median_s'] = sorted(group_times)[2]
        report['full_clip_estimate_s_8_tiles'] = report['tile_decode_s'] * 8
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
