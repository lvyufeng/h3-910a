#!/usr/bin/env python3
"""Identify the first divergent boundary in a real HyperFlow NPU repeat.

Reuses the locked loader, frozen synthetic input and installed attention path.
Only per-boundary scalars are emitted. Diagnostic synchronizations and D2H
activation copies are not a deploy, saved tensor dump, or timing baseline.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

import run_real_forward as runner


def flatten_tensors(value, torch):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value,(tuple,list)):
        for part in value:yield from flatten_tensors(part, torch)


def identify(model, batch, *, device, trace_file):
    torch=runner.ht.require_torch()
    records = [{},{}]; payloads = {}; max_bytes=80*1024**2; held=0; repeat=0
    wanted = {'token_refiner','context_embedder','proj_in','audio_proj_in','norm_out','proj_out','audio_proj_out','rope','__model__'}
    def hook(name):
        def collect(module,args,out):
            nonlocal held
            leaves=list(flatten_tensors(out,torch))
            for i,leaf in enumerate(leaves):
                key=f'{name}:{i}'; tensor=leaf.detach().to('cpu').contiguous().clone()
                byte=tensor.numel()*tensor.element_size()
                row={'shape':list(tensor.shape),'dtype':str(tensor.dtype),'finite':bool(tensor.float().isfinite().all().item())}
                row['sha256']=hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
                if repeat==0:
                    held+=byte
                    if held>max_bytes:raise ValueError('private trace exceeds 80 MiB budget')
                    payloads[key]=tensor
                else:
                    previous=payloads.pop(key)
                    if tensor.shape!=previous.shape or tensor.dtype!=previous.dtype:
                        raise ValueError(f'{key}: trace shape or dtype changed')
                    row['max_abs']=(tensor.float()-previous.float()).abs().max().item()
                    row['same_hash']=row['sha256']==records[0][key]['sha256']
                    row['value_mismatches']=int((tensor!=previous).sum().item())
                records[repeat][key]=row
        return collect
    with contextlib.ExitStack() as stack:
        for name,module in model.named_modules():
            if name in wanted or (name.startswith('transformer_blocks.') and name.count('.')==1):
                handle=module.register_forward_hook(hook(name)); stack.callback(handle.remove)
        handle=model.register_forward_hook(hook('__model__')); stack.callback(handle.remove)
        t={k:v.to(device) for k,v in batch.items()}
        with torch.inference_mode():
            model(**t)
            torch.npu.synchronize()
            repeat=1
            model(**t)
            torch.npu.synchronize()
    if payloads or set(records[0])!=set(records[1]) or any(not r['finite'] for rows in records for r in rows.values()):
        raise RuntimeError('trace output coverage or finiteness changed')
    changed=[{'boundary':k,**v} for k,v in records[1].items() if not v['same_hash']]
    report={'scope':'diagnostic_hook_synced_repeat_not_latency_or_approval','records':len(records[0]),
            'first_difference':changed[0] if changed else None,'different_boundaries':len(changed),
            'head_deltas':{k:v for k,v in records[1].items() if k.startswith(('proj_out:','audio_proj_out:','__model__:'))},
            'held_host_bytes':held,'synchronized_hooks':True,'before':records[0],'after':records[1]}
    with trace_file.open('x') as f:json.dump(report,f,sort_keys=True,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('before','after')},sort_keys=True),flush=True)
    return {'diagnostic_only':True,'hashes_differ':bool(changed),'video_finite':True,'audio_finite':True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace-file',type=Path,required=True)
    p.add_argument('runner_args',nargs=argparse.REMAINDER)
    a=p.parse_args()
    if socket.gethostname()!='ascend58' or os.environ.get('ASCEND_RT_VISIBLE_DEVICES')!='0':p.error('only the named leased true 910A')
    if (not a.trace_file.is_absolute() or a.trace_file.resolve()!=a.trace_file or a.trace_file.exists()
            or not a.trace_file.parent.name.startswith('h3-variants-') or a.trace_file.parent.stat().st_mode&0o077):
        p.error('write to a new private receipt path')
    os.umask(0o077)
    runner.run_forward=lambda model,batch,device: identify(model,batch,device=device,trace_file=a.trace_file)
    return runner.main(a.runner_args[1:] if a.runner_args[:1]==['--'] else a.runner_args)


if __name__=='__main__':sys.exit(main())
