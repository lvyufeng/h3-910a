#!/usr/bin/env python3
"""One true 910A D=128 sparse/gate diagnostic, no weights or service.

Compares both planned Torch strategies with the NumPy float64 small-shape
oracle from the unit suite. Cold operator compile contaminates timings. Host
and device are explicit; raw tensors don't persist or leave the host.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import socket
import time

from vsa_910a_stream_candidate import build_tile64_layout, plan_stream, stream_vsa_forward


def load_cpu_oracle():
    path=Path(__file__).resolve().parent/'tests/test_vsa_910a_stream_candidate.py'
    spec=importlib.util.spec_from_file_location('pinned_vsa_cpu_oracle',path)
    if spec is None or spec.loader is None:raise RuntimeError('the independent oracle source was not staged')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.numpy_reference


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',choices=('ascend58',),required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); os.umask(0o077)
    if (socket.gethostname()!=args.host or os.uname().sysname!='Linux' or os.environ.get('ASCEND_RT_VISIBLE_DEVICES')!='4'
        or args.out.parent!=Path('/home/h3-variants-323-vsa-d128') or args.out.resolve()!=args.out or args.out.exists()):
        parser.error('only the exact separately reserved device and unique private receipt')
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    if torch.npu.device_count()!=1 or torch.npu.get_device_name(0)!='Ascend910A':
        raise ValueError('this diagnostic needs an isolated true 910A')
    torch.npu.matmul.allow_hf32=False; torch.npu.conv.allow_hf32=False
    layout=build_tile64_layout((8,8,8),(128,)); g=torch.Generator(device='cpu').manual_seed(323)
    inputs=[torch.randn((1,layout.rows,2,128),generator=g,dtype=torch.float32).mul(0.25).half() for _ in range(4)]
    oracle=load_cpu_oracle()
    reference=oracle(*(x[0].double().numpy() for x in inputs),layout,2,128)
    out_ref=torch.from_numpy(reference).half().contiguous()
    device=[x.to('npu:0') for x in inputs]; results=[]; raws=[]
    for kind,maximum in (('gather',10**9),('streaming',4096)):
        plan=plan_stream(layout,2,128,temp_budget_bytes=16*2**20,gather_max_cells=maximum)
        torch.npu.synchronize(); torch.npu.reset_peak_memory_stats(); start=time.perf_counter()
        with torch.inference_mode():r=stream_vsa_forward(*device,layout,plan)
        torch.npu.synchronize(); seconds=time.perf_counter()-start; npu_alloc=torch.npu.max_memory_allocated()
        x=r.output[0].cpu().contiguous(); raws.append(x)
        peak=float(abs(x.double()-torch.from_numpy(reference)).max()); words=int(x.view(torch.int16).ne(out_ref.view(torch.int16)).sum())
        expected='gathered_units' if kind=='gather' else 'streamed_units'; other='streamed_units' if kind=='gather' else 'gathered_units'
        cells=r.receipt['cells']; assert cells[expected]>0 and cells[other]==0
        if not torch.isfinite(x).all():raise ValueError('nonfinite same-device result')
        results.append({'variant':kind,'fp16_words_different_vs_fp64_rounded':words,'max_abs_vs_fp64':peak,'cold_diagnostic_wall_s':seconds,
                        'npu_allocator_peak_bytes_including_live_inputs':npu_alloc,'cells':cells,'budget':r.receipt['budget']})
    result={'scope':'true_910a_head128_synthetic_only_not_v2_or_performance','host':args.host,'physical_device':4,
            'shape':[1,layout.rows,2,128],'two_strategy_half_words_differ':int(raws[0].view(torch.int16).ne(raws[1].view(torch.int16)).sum()),
            'passes_broad_diagnostic_finite_and_shape_check':all(x['max_abs_vs_fp64']<.03 for x in results),'model_precision_approved':False,
            'results':results}
    with args.out.open('x') as f:json.dump(result,f,sort_keys=True,indent=2)
    print(json.dumps(result,sort_keys=True),flush=True)
    return 0 if result['passes_broad_diagnostic_finite_and_shape_check'] else 1


if __name__=='__main__':raise SystemExit(main())
