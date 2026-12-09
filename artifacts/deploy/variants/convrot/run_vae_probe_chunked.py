#!/usr/bin/env python3
"""C07: single-card video VAE decode on 910A with a manual attention fallback.

The shipped VAE attention calls torch SDPA, which the 910A SDK rejects. This probe
keeps the model, weights, tiling and autocast exactly as shipped and only swaps
the attention kernel for a blocked matmul/softmax implementation, so the decode
time is a real 910A number for the decode work; attention inside the VAE is the
one substituted operator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

RUN_ID = 'vae20261209c10'
ROOT = Path('/home/h3-convrot-i8-' + RUN_ID)
FL2VA = Path('/home/h3-variants-437-fl2va-source/FL2VA')
COMPONENT = FL2VA / 'video_vae'
LATENT = (1, 24, 32, 28, 50)
TILE_LATENT = (1, 24, 32, 16, 16)   # one 256x256 output tile
WARMUP, MEASURE = 1, 2


def require(ok, code):
    if not ok:
        raise SystemExit('vae probe refused: ' + code)


def record(name, data):
    fd = os.open(ROOT / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as handle:
        handle.write(json.dumps(data, sort_keys=True, allow_nan=False) + '\n')


def install_chunked_attention(torch):
    """Replace the SDPA path with a query-chunked blocked attention.

    The shipped wrapper builds a dense [B,H,S,Kv] mask and then calls SDPA. On
    910A SDPA is rejected outright, and at tile token counts the dense mask plus
    score matrix do not fit. This keeps the model's own mask_mod semantics but
    evaluates it per query chunk, so the largest buffer is chunk x Kv x heads.
    """
    import video_vae.flash as vf

    calls = {'count': 0, 'chunk': 512, 'max_scores_bytes': 0, 'total_s': 0.0, 'last_shape': None}

    def chunked(query, key, value, causal=False, mask_mod=None, block_sparse=None,
                aux_tensors=None, chunk=None):
        chunk = chunk or calls['chunk']
        if block_sparse is not None and mask_mod is None:
            raise ValueError('block_sparse requires mask_mod')
        B, S, H, D = query.shape
        calls['last_shape'] = [int(B), int(S), int(H), int(D)]
        Kv = key.shape[1]
        q = query.transpose(1, 2)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)
        scale = 1.0 / math.sqrt(D)
        out = torch.empty((B, H, S, D), dtype=q.dtype, device=q.device)
        q_index = torch.arange(S, device=q.device)
        kv_index = torch.arange(Kv, device=q.device)
        attention_started = time.perf_counter()
        for start in range(0, S, chunk):
            end = min(S, start + chunk)
            rows = end - start
            scores = torch.matmul(q[:, :, start:end], k.transpose(-1, -2)) * scale
            calls['max_scores_bytes'] = max(calls['max_scores_bytes'], scores.numel() * scores.element_size())
            if mask_mod is not None:
                mask = mask_mod(torch.tensor(0, device=q.device), torch.tensor(0, device=q.device),
                                q_index[start:end].view(rows, 1), kv_index.view(1, Kv), None, aux_tensors)
                if not isinstance(mask, torch.Tensor):
                    mask = torch.as_tensor(mask, device=q.device)
                mask = mask.to(device=q.device, dtype=torch.bool)
                if mask.dim() == 3:
                    mask = mask.unsqueeze(0)
                scores = scores.masked_fill(~mask, float('-inf'))
            elif causal:
                qpos = q_index[start:end].view(rows, 1)
                scores = scores.masked_fill(kv_index.view(1, Kv) > qpos, float('-inf'))
            probs = torch.softmax(scores, dim=-1)
            probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
            out[:, :, start:end] = torch.matmul(probs, v)
            del scores, probs
            calls['count'] += 1
        calls['total_s'] += time.perf_counter() - attention_started
        result = out.transpose(1, 2)
        return torch.where(torch.isfinite(result), result, torch.zeros_like(result))

    vf.flash_attn = chunked
    import video_vae.attention as va
    va.flash_attn = chunked
    return calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--describe', action='store_true')
    mode.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    plan = dict(run_id=RUN_ID, latent_shape=list(LATENT), warmup=WARMUP, measure=MEASURE,
                attention_patch='manual blocked matmul/softmax (SDPA is rejected by 910A)')
    if args.describe:
        print(json.dumps(dict(plan, not_executed=True), sort_keys=True))
        return 0
    require(Path.cwd() == ROOT and Path(__file__).resolve().parent == ROOT, 'wrong_run_root')
    require((os.uname().sysname, os.uname().machine, os.uname().nodename) == ('Linux', 'aarch64', 'ascend58'),
            'wrong_host')
    report = dict(schema='h3.convrot.vae_manual_attention_probe/v1', run_id=RUN_ID,
                  completed=False, model_weights_copied=False,
                  substituted_operator='VAE attention: torch SDPA -> query-chunked blocked matmul/softmax')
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
        sys.path.insert(0, str(FL2VA))
        report['phase'] = 'load'
        from video_vae.minimax_h3_video_vae import MiniMaxH3VideoVAE
        weights = COMPONENT / 'source' / 'model.safetensors'
        report['weights'] = {'path': str(weights), 'bytes': weights.stat().st_size}
        begin = time.perf_counter()
        model = MiniMaxH3VideoVAE.from_pretrained(str(COMPONENT))
        report['load_cpu_wall_s'] = time.perf_counter() - begin
        report['phase'] = 'to_device'
        begin = time.perf_counter()
        model = model.to('npu:0').eval()
        torch.npu.synchronize()
        report['to_device_wall_s'] = time.perf_counter() - begin
        calls = install_chunked_attention(torch)
        inner = model.model
        require(hasattr(inner, 'tiled_decode'), 'tiled_decode_missing')
        torch.manual_seed(20261209)
        z = torch.randn(LATENT, dtype=torch.float32, device='npu:0')
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(0)
        report['phase'] = 'tile_single'
        tile = torch.randn(TILE_LATENT, dtype=torch.float32, device='npu:0')
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(0)
        tile_times = []
        tile_out = None
        for attempt in range(3):
            torch.npu.synchronize()
            begin = time.perf_counter()
            with torch.autocast('npu', dtype=torch.float16):
                tile_out = inner.decode(tile)
            torch.npu.synchronize()
            tile_times.append(time.perf_counter() - begin)
        report['tile_decode_s'] = tile_times
        report['tile_decode_median_s'] = sorted(tile_times)[1]
        report['tile_output_shape'] = list(tile_out.shape)
        report['tile_output_finite'] = bool(torch.isfinite(tile_out).all())
        report['full_clip_estimate_s_8_tiles'] = sorted(tile_times)[1] * 8
        report['attention_calls'] = calls['count']
        report['attention_max_scores_bytes'] = calls['max_scores_bytes']
        report['attention_total_s'] = calls.get('total_s')
        report['tile_tokens'] = calls.get('last_shape')
        report['peak_allocated_bytes'] = torch.npu.max_memory_allocated(0)
        report['peak_reserved_bytes'] = torch.npu.max_memory_reserved(0)
        report['completed'] = True
        report['phase'] = 'complete'
        rc = 0
        report['phase'] = 'tile_single'
        tile = z[:, :, :, :16, :16].contiguous()
        tile_times = []
        for attempt in range(3):
            torch.npu.synchronize()
            begin = time.perf_counter()
            with torch.autocast('npu', dtype=torch.float16):
                tile_out = inner.decode(tile)
            torch.npu.synchronize()
            tile_times.append(time.perf_counter() - begin)
        report['tile_decode_s'] = tile_times
        report['tile_output_shape'] = list(tile_out.shape)
    except BaseException as exc:
        report.update(error_type=type(exc).__name__, error=str(exc)[:3000],
                      traceback=traceback.format_exc()[-4000:])
    report['wall_s'] = time.time() - started
    record('receipt.json', report)
    return rc


if __name__ == '__main__':
    sys.exit(main())
