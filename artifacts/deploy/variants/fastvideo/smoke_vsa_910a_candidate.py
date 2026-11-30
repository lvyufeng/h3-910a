#!/usr/bin/env python3
"""Probe the real 910A sparse/gated diagnostic operator against host CPU Torch.

Only fixed synthetic shapes on one explicitly leased device. Does not load
FastH3 weights, register a provider, or use the dense NPU fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', choices=('ascend58','ascend88'), required=True)
    p.add_argument('--out', type=Path, required=True)
    a=p.parse_args()
    if (socket.gethostname()!=a.host or os.environ.get('ASCEND_RT_VISIBLE_DEVICES')!='0'
            or a.out.resolve()!=a.out or a.out.exists() or a.out.parent.stat().st_mode&0o077):
        p.error('only the exact host, one NPU, and a private new receipt')
    import torch
    import torch_npu  # noqa: F401
    import vsa_910a_torch_candidate as c
    if torch.npu.device_count()!=1 or torch.npu.get_device_name(0)!='Ascend910A':
        p.error('not the named hardware generation')
    torch.npu.set_device(0); torch.npu.matmul.allow_hf32=False; torch.npu.conv.allow_hf32=False
    torch.set_num_threads(2)
    results=[]
    with torch.inference_mode():
        for plan_id in ('edge-blocks','v2-default-plan'):
            plan=c.build_admitted_plan(plan_id); g=torch.Generator(device='cpu').manual_seed(322)
            wanted=(1,plan.rows,2,32)
            q,k,v,gate=[(torch.randn(wanted,generator=g,dtype=torch.float32)*ratio).half()
                         for ratio in (.45,.40,.70,.22)]
            result={'plan':plan_id}
            try:
                cpu=c.vsa_h3_forward(q,k,v,gate,plan,compute_dtype=torch.float32)
                vs=[x.to('npu:0') for x in (q,k,v,gate)]
                t=time.monotonic(); n=c.vsa_h3_forward(*vs,plan,compute_dtype=torch.float32)
                torch.npu.synchronize(); result['diagnostic_wall_s']=time.monotonic()-t
                y=n.output.cpu(); d=(y.float()-cpu.output.float()).abs()
                result.update(geometry=list(y.shape),max_abs=float(d.max()),
                              half_words_differ=int(y.view(torch.int16).ne(cpu.output.view(torch.int16)).sum()),
                              conditional_gate_present=n.receipt['structure']['gate_applied'],
                              selected_pairs=n.receipt['selection']['semantic_selected_pairs'],
                              padded_logit_cells=n.receipt['padded_work']['total_padded_logit_cells'],
                              dense_provider_used=n.receipt['structure']['dense_provider_used'],
                              same_semantic_pair_census=(n.receipt['selection']['semantic_selected_pairs']==cpu.receipt['selection']['semantic_selected_pairs']),
                              passed=bool(d.isfinite().all() and d.max()<=0.02))
            except RuntimeError as exc:
                result.update(passed=False,error=str(exc)[:4000]);results.append(result);break
            results.append(result)
    report={'scope':'two_synthetic_sparse_gated_torch_ops_not_fasth3_deploy','host':a.host,'card':'Ascend910A',
            'source_sha256':hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest(),'results':results,
            'passed':len(results)==2 and all(x.get('passed') and x['same_semantic_pair_census'] and x['conditional_gate_present']
                                             and not x['dense_provider_used'] for x in results)}
    with a.out.open('x') as f:json.dump(report,f,sort_keys=True,indent=2);f.write('\n')
    print(json.dumps(report,sort_keys=True),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
