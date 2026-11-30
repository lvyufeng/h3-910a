#!/usr/bin/env python3
"""Compare two exact real-weight first-projection paths, never full DiT timing.

Inputs: a verified native FL2VA first shard and the exact verified Turbo v1.2
artifact. Compare FP16(x @ Wmerged.T) against FP16(x @ W.T + (x @ A.T) @ B.T)
for full (5376-input x 7168-output) Q, with native grouped rows reordered.
Do not publish full samples or tensor data from this tool.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

from adapter_tensor_smoke import checked_source, file_sha


def run(base, adapter, *, base_sha256):
    import torch
    import torch_npu  # noqa: F401
    from safetensors import safe_open

    lora_sha = checked_source('turbo', adapter)
    if (base.is_symlink() or not base.is_file() or base.name != 'model-00001-of-00013.safetensors'
            or file_sha(base) != base_sha256):
        raise RuntimeError('complete first native shard does not match the given lock')
    if torch.npu.device_count() != 1 or torch.npu.get_device_name(0) != 'Ascend910A':
        raise RuntimeError('requires exactly one visible true 910A')
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.set_num_threads(3)
    with torch.inference_mode():
        with safe_open(str(base), framework='pt', device='cpu') as f:
            source = f.get_tensor('blocks.0.attn.qkv_proj.weight')
            if tuple(source.shape) != (3*56*128, 5376) or source.dtype != torch.bfloat16:
                raise RuntimeError('unrecognized native first-shard QKV')
            base_q = source.view(56, 3, 128, 5376)[:, 0].reshape(7168, 5376).contiguous()
        with safe_open(str(adapter), framework='pt', device='cpu') as f:
            root = 'transformer_blocks.0.attn.to_q'
            a = f.get_tensor(root+'.lora_A.default.weight')
            b = f.get_tensor(root+'.lora_B.default.weight')
            alpha = f.get_tensor(root+'.alpha').item()
            if tuple(a.shape) != (128, 5376) or tuple(b.shape) != (7168, 128) or alpha != 128:
                raise RuntimeError('wrong pinned Q factor geometry')
        if not all(t.dtype == torch.bfloat16 for t in (a, b, base_q)):
            raise RuntimeError('expected released BF16 weights and explicit FP16 candidate conversion')
        w = base_q.half().to('npu:0'); an = a.half().to('npu:0'); bn = b.half().to('npu:0')
        merged = (base_q.float() + b.float() @ a.float()).half().to('npu:0')
        x = (((torch.arange(32*5376, dtype=torch.float32) % 17) - 8) / 64).view(32,5376).half().to('npu:0')
        for tensor in (w, an, bn, merged, x):
            if tensor.dtype != torch.float16 or not torch.isfinite(tensor.float()).all().item():
                raise RuntimeError('non-finite FP16 conversion')
        start = time.perf_counter()
        base_result = x @ w.T
        runtime_delta = (x @ an.T) @ bn.T
        runtime_result = (base_result.float() + runtime_delta.float()).half()
        offline_result = x @ merged.T
        torch.npu.synchronize()
        elapsed = time.perf_counter() - start
        y = offline_result.cpu(); z = runtime_result.cpu()
        ys, zs = y.float(), z.float()
        err = (ys-zs).abs()
        if not err.isfinite().all().item():
            raise RuntimeError('non-finite measured output')
        delta = runtime_delta.cpu().float()
        return {
            'scope': 'real_full_Q_projection_synthetic_input_not_model_e2e', 'dtype': 'fp16',
            'projection': 'blocks.0.attn.to_q_from_grouped_native_weight',
            'matrix_shape': list(w.shape), 'synthetic_input_shape': list(x.shape), 'rank': 128,
            'npu': torch.npu.get_device_name(0), 'base_sha256': base_sha256, 'adapter_sha256': lora_sha,
            'different_fp16_words': int((y.view(torch.int16) != z.view(torch.int16)).sum().item()),
            'output_values': y.numel(), 'max_abs_offline_vs_runtime': err.max().item(),
            'mean_abs_offline_vs_runtime': err.mean().item(), 'runtime_delta_max_abs': delta.abs().max().item(),
            'elapsed_including_cold_gemm_s': elapsed,
            'precision_acceptance': False, 'full_dit_executed': False,
        }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--adapter',type=Path,required=True)
    p.add_argument('--base-sha256',required=True)
    args=p.parse_args()
    if sys.platform!='linux' or socket.gethostname()!='ascend88' or os.environ.get('ASCEND_RT_VISIBLE_DEVICES')!='0':
        p.error('this probe requires the leased 910A candidate host, card 0 only')
    print(json.dumps(run(args.base,args.adapter,base_sha256=args.base_sha256),sort_keys=True),flush=True)


if __name__=='__main__':
    main()
