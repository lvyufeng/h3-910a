#!/usr/bin/env python3
"""Private request-scope compatibility for stock Ref2VA image VAE reflection pad.

Uses the R51 NCDHW (format 30) conversion on packed rank-five reflection
operands only, followed by the original operator. No dtype/weight changes.
The exact VAE wrapper clone is patched around image encoding only; shared model
files, unrelated padding and global internal-format policies remain unchanged.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import socket
import threading

ROOT=Path('/data2/h3-variants-323-singularity-runtime')
CLONE=ROOT.with_name('h3-variants-323-singularity-refpad-live-runtime')
VAE=Path('omni/vllm_omni/diffusion/models/minimax_h3/vae.py')
SOURCE_PIN='b890a0e9a5558dbdaa8d3cc37ae2a6d4e4dc22305509b017c57043c20625eaf9'
PIPELINE_PIN='42e14909a369297cc07f9e0e16792d1d6169003750ccd5a454284f60e4ffd0d1'
# The single resident VAE encode_images call is reached by the live
# encoder_processing.encode_media path (including distributed image encoding).
TARGET="""                    latent = self.model.encode_images(
                        image,
                        use_fp16_latent=True,
                    )[0]
"""
PATCH="""                    from singularity_compat.singularity_reflect_pad import image_reflection_scope
                    with image_reflection_scope() as _sing_pad:
                        latent = self.model.encode_images(
                            image,
                            use_fp16_latent=True,
                        )[0]
                    logger.info("h3_singularity_reflection_format casts=%d scoped=%d original_pad=true", _sing_pad["casts"], _sing_pad["scoped"])
"""
RECEIPT='singularity-reflection-overlay.json'
_LOCK=threading.RLock()
_STATE=threading.local()
NATIVE_BASE_FORMATS={2,30}


def sha(p:Path):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


@contextmanager
def image_reflection_scope():
    import torch.nn.functional as F
    import torch_npu

    # The only live wrapped calls are in the current request thread. Other
    # threads use the exact original function while the wrapper is installed.
    # Scope restoration also runs on VAE error. Reject recursive scope entry.
    with _LOCK:
        if getattr(_STATE,'counter',None) is not None:raise RuntimeError('nested image reflection compatibility')
        original=F.pad; counter={'casts':0,'scoped':0}
        _STATE.counter=counter
        @wraps(original)
        def pad(x,pads,mode='constant',value=None):
            count=getattr(_STATE,'counter',None)
            if count is not None and x.ndim==5 and len(pads)==6 and mode=='reflect' and x.device.type in ('npu','privateuseone'):
                count['scoped']+=1
                fmt=int(torch_npu.get_npu_format(x))
                if fmt not in NATIVE_BASE_FORMATS:
                    old=(x.dtype,x.shape,x.device)
                    x=torch_npu.npu_format_cast(x,30)
                    if int(torch_npu.get_npu_format(x))!=30 or (x.dtype,x.shape,x.device)!=old:
                        raise RuntimeError('NCDHW compatibility must preserve logical tensor dtype/shape/device')
                    count['casts']+=1
            return original(x,pads,mode=mode,value=value)
        F.pad=pad
        try:yield counter
        finally:
            F.pad=original
            delattr(_STATE,'counter')


def patch(data):
    if hashlib.sha256(data).hexdigest()!=SOURCE_PIN:raise ValueError('not the measured R323 TP8 native VAE wrapper')
    s=data.decode();
    if s.count(TARGET)!=1:raise ValueError('expected exact live image encode boundary')
    s=s.replace(TARGET,PATCH,1); compile(s,str(VAE),'exec'); return s.encode()


def check_canary(path):
    d=json.loads(path.read_bytes());
    if path.resolve()!=path or (d.get('scope'),d.get('host'),d.get('passed'),d.get('cases'),d.get('word_differences'),d.get('scope_restored'),d.get('expected_packed_failure'))!=('ncdhw_same_native_reflection_exact_scope', 'ascend88',True,6,0,True,True):
        raise ValueError('same-host bit-exact R51 format proof is required')
    return sha(path)


def install(canary):
    import shutil
    if any(p.resolve()!=p or not p.is_dir() or p.stat().st_uid!=os.getuid() or p.stat().st_mode&0o077 for p in (ROOT,canary.parent)) or CLONE.exists() or CLONE.is_symlink():
        raise ValueError('require fresh canonical private runtime paths')
    prior=ROOT/'singularity-runtime.json'
    saved=json.loads(prior.read_bytes()); p=ROOT/VAE
    if (saved.get('scope'),saved.get('alias'),saved.get('runtime_cpu_offload'),
        saved.get('outputs',{}).get('diffusion/models/minimax_h3/pipeline_minimax_h3.py'))!=(
        'isolated_singularity_ref2va_native_runtime','minimax-h3-singularity-v2-ref2va',False,PIPELINE_PIN):
        raise ValueError('expected the exact prepared private native Ref2VA runtime')
    replacement=patch(p.read_bytes()); verified=check_canary(canary)
    rel=str(VAE).removeprefix('omni/vllm_omni/'); target_sha=hashlib.sha256(replacement).hexdigest()
    # Do not rewrite the previous receipt's source map: its checks still bind
    # the measured original runtime. This clone gets a distinct overlay receipt.
    shutil.copytree(ROOT,CLONE,symlinks=True,copy_function=os.link)
    target=CLONE/VAE; pending=target.with_suffix('.refpad-pending')
    if target.resolve()!=target:raise ValueError('no redirected clone files')
    with pending.open('xb') as f:f.write(replacement)
    os.replace(pending,target)
    helper=CLONE/'singularity_compat'/Path(__file__).name
    with helper.open('xb') as f:f.write(Path(__file__).read_bytes())
    record={'scope':'private_singularity_image_reflection_only_not_quality','source_vae_sha':SOURCE_PIN,'patched_vae_sha':target_sha,'unchanged_pipeline_sha':PIPELINE_PIN,
            'path':rel,'same_host_canary_sha':verified,'helper_sha':sha(helper),'original_runtime_sha':sha(prior),
            'logical_operator_unchanged':True,'cpu_runtime_weight_offload':False,'source_untouched':sha(p)==SOURCE_PIN}
    assert record['source_untouched'];
    with (CLONE/RECEIPT).open('x') as f:json.dump(record,f,sort_keys=True,indent=2);f.write('\n')
    return record


def canary(out):
    import torch
    import torch.nn.functional as F
    import torch_npu

    torch.npu.set_device(0)
    if 'Ascend910A'!=torch.npu.get_device_name(0):raise RuntimeError('wrong physical accelerator')
    torch.npu.matmul.allow_hf32=False; torch.npu.conv.allow_hf32=False
    cases=0; differences=0; failure=False; original=F.pad; p=(0,1,0,1,0,0)
    gen=torch.Generator(device='cpu').manual_seed(323)
    shapes=((1,3,2,7,9),(1,16,1,8,10),(2,17,3,8,10))
    for dt,integer in ((torch.float16,torch.int16),(torch.float32,torch.int32)):
        for size in shapes:
            cpu=torch.randn(size,generator=gen).to(dt); cpu.flatten()[0]=-0.; cpu.flatten()[1]=float('inf'); cpu.flatten()[2]=-float('inf')
            ref=F.pad(cpu.float(),p,mode='reflect').to(dt).contiguous(); packed=torch_npu.npu_format_cast(cpu.to('npu:0'),32)
            if int(torch_npu.get_npu_format(packed))!=32:raise ValueError('not a real packed 910A pad operand')
            if not failure:
                try:original(packed,p,mode='reflect')
                except RuntimeError as e:
                    if 'reflection_pad3d do not support internal format' not in str(e):raise
                    failure=True
                else:raise RuntimeError('did not reproduce original packed-input failure')
            with image_reflection_scope() as count:
                result=F.pad(packed,p,mode='reflect').cpu().contiguous()
                # CPU operations bypass the scope without dtype or layout casts.
                assert torch.equal(F.pad(cpu.float(),p,mode='reflect').to(dt),ref)
            assert count=={'casts':1,'scoped':1} and F.pad is original and result.dtype==dt
            diff=int(result.view(integer).ne(ref.view(integer)).sum()); differences+=diff; cases+=1
    record={'scope':'ncdhw_same_native_reflection_exact_scope','host':socket.gethostname(),'passed':(cases,differences,F.pad is original,failure)==(6,0,True,True),
            'cases':cases,'word_differences':differences,'scope_restored':F.pad is original,'expected_packed_failure':failure}
    with out.open('x') as f:json.dump(record,f,sort_keys=True)
    print(json.dumps(record,sort_keys=True),flush=True)
    if not record['passed']:raise SystemExit(1)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=('canary','install'))
    p.add_argument('--proof',required=True,type=Path); a=p.parse_args(); os.umask(0o077)
    if socket.gethostname()!='ascend88' or not a.proof.is_absolute() or not a.proof.match('/data2/h3-variants-323-singularity-refpad-control/*.json'):
        p.error('exact private same-host scope required')
    if a.action=='canary':canary(a.proof)
    else:print(json.dumps(install(a.proof),sort_keys=True),flush=True)


if __name__=='__main__':main()
