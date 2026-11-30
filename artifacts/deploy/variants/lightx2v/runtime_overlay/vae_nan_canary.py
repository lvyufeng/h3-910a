#!/usr/bin/env python3
"""Exhaustive Half and representative FP32 bit check for scoped video-VAE NanToNum."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket


SHA='425b31ed105dc490a2d9817a3769fa6a1c9f337bb21c63656cfc6c39eb0c4252'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',choices=('ascend88','ascend58'),required=True); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); out=a.out
    if (socket.gethostname()!=a.host or os.environ.get('ASCEND_RT_VISIBLE_DEVICES')!='0'
            or not out.is_absolute() or out.resolve()!=out or not out.parent.is_dir()
            or out.parent.stat().st_uid!=os.getuid() or out.parent.stat().st_mode&0o077 or out.exists()):
        p.error('exact leased 910A single-device and private output required')
    from runtime_overlay import nan_compat_r126 as compat
    if hashlib.sha256(Path(compat.__file__).read_bytes()).hexdigest()!=SHA:p.error('unreviewed R126 compatibility bytes')
    import torch
    import torch_npu  # noqa: F401
    if torch.npu.device_count()!=1 or torch.npu.get_device_name(0)!='Ascend910A':p.error('only a true 910A canary')
    torch.set_num_threads(2); torch.npu.set_device(0); torch.npu.matmul.allow_hf32=False; torch.npu.conv.allow_hf32=False
    half=torch.arange(65536,dtype=torch.int32).to(torch.int16).view(torch.float16).reshape(256,256).T
    wide=torch.tensor([0.,-0.,1.,-1.,float('nan'),float('inf'),-float('inf'),2**-149,-2**-149,
                       torch.finfo(torch.float32).max,-torch.finfo(torch.float32).max],dtype=torch.float32)
    expects=[(host,kw,torch.nan_to_num(host,**kw)) for host in (half,wide)
             for kw in ({},{'nan':-2.,'posinf':3.,'neginf':-4.},{'nan':1.00048828225,'posinf':0.,'neginf':-0.})]
    cases=[]
    with compat.half_nan_scope() as counter:
        for x,kw,expected in expects:
            bits=torch.int16 if x.dtype==torch.float16 else torch.int32
            dev=x.to('npu:0')
            outputs={'functional':torch.nan_to_num(dev,**kw),'method':dev.nan_to_num(**kw),
                     'inplace':dev.clone().nan_to_num_(**kw)}
            tmp=torch.empty_like(dev); outputs['out']=torch.nan_to_num(dev,**kw,out=tmp)
            for api,got in outputs.items():
                torch.npu.synchronize(); y=got.cpu().contiguous().view(bits)
                mismatches=int(y.ne(expected.contiguous().view(bits)).sum())
                cases.append({'api':api,'dtype':str(x.dtype),'words':x.numel(),'raw_mismatches':mismatches,'replacements':kw})
    info={'scope':'r126_nan_to_num_actual_npu_exhaustive_half_unit_not_video','host':a.host,
          'source_sha256':SHA,'cases':cases,'total_words':sum(x['words'] for x in cases),
          'calls':counter['calls'],'scope_restored':not getattr(compat._STATE,'active',False),
          'passed':all(x['raw_mismatches']==0 for x in cases) and len(cases)==counter['calls']==24}
    with out.open('x') as f:json.dump(info,f,indent=2,sort_keys=True); f.write('\n')
    print(json.dumps({k:v for k,v in info.items() if k!='cases'},sort_keys=True),flush=True)
    return 0 if info['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
