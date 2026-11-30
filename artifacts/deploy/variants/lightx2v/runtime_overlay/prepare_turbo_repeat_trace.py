#!/usr/bin/env python3
"""Prepare a hash-only repeatability trace for the private Turbo VAE runtime.

Installs no service. Only exact reviewed private source bytes are accepted.
Observations are on rank zero in a separate experiment, with bounded local D2H
for hashes (diagnostic only, no raw data logged/saved, no CPU weight offload).
The trace changes synchronization and may change observed repeat behavior; it
must never be enabled for latency or accepted quality numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket

PIPE='diffusion/models/minimax_h3/pipeline_minimax_h3.py'
LOOP='diffusion/models/minimax_h3/denoise_loop.py'
PINS={PIPE:'171d0d1eb88c9d8f429f713cf31b7a8778247303632322a217663835b8ef8a22',
      LOOP:'9009d843a5097f2193d3b1aeb36a679e7ec51d88e655d791738a576a910cd0ea'}


def emit(label, **tensors):
    # This code is copied with its scoped VAE package, never site-installed.
    if os.environ.get('H3_VARIANT_REPEAT_TRACE')!='1':return
    import torch

    alias=os.environ.get('H3_VARIANT_ID','')
    if alias not in ('minimax-h3-turbo-fl2va-4-v10','minimax-h3-turbo-fl2va-8-v12'):
        raise RuntimeError('trace is exclusively for private exact Turbo profiles')
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size()!=8:
        raise RuntimeError('expect eight real isolated worker ranks')
    if torch.distributed.get_rank()!=0:return
    info={'scope':'hash_only_rank0_trace_not_timing','variant':alias,'rank':0,'boundary':label,'values':{}}
    for name,t in tensors.items():
        if not torch.is_tensor(t) or t.numel()*t.element_size()>128*2**20:
            raise ValueError('unexpected trace tensor or per-tensor byte budget exceeded')
        data=t.detach().to('cpu').contiguous()
        info['values'][name]={'shape':list(data.shape),'dtype':str(data.dtype),
                              'nbytes':data.numel()*data.element_size(),
                              'sha256':hashlib.sha256(data.reshape(-1).view(torch.uint8).numpy()).hexdigest()}
    print('H3_REPEAT_TRACE '+json.dumps(info,sort_keys=True),flush=True)


IMPORT='from runtime_overlay.prepare_turbo_repeat_trace import emit as _h3_repeat_emit\n'
ANCHORS={
    PIPE: (
        ('        return video_rows, audio_rows\n\n    @contextmanager\n    def _resident_dit_layers_on_device',
         '        _h3_repeat_emit("initial_noise", video=video_rows, audio=audio_rows)\n        return video_rows, audio_rows\n\n    @contextmanager\n    def _resident_dit_layers_on_device'),
        ('        denoise_kwargs = self._denoise_kwargs(context)\n        num_outputs',
         '        _h3_repeat_emit("encoded_condition", text=context["text_embeddings"], tags=context["text_tags"])\n        denoise_kwargs = self._denoise_kwargs(context)\n        num_outputs'),
        ('        return video_latent, audio_latent\n\n    def diffuse(',
         '        _h3_repeat_emit("pre_vae", video=video_latent, audio=audio_latent)\n        return video_latent, audio_latent\n\n    def diffuse('),
    ),
    LOOP: (
        ('                v_video, v_audio = model(**fk)\n                _dmodel',
         '                v_video, v_audio = model(**fk)\n                if step==0:\n                    _h3_repeat_emit("first_dit_logits", video=v_video, audio=v_audio)\n                _dmodel'),
    ),
}


def patch_source(rel, raw):
    if hashlib.sha256(raw).hexdigest()!=PINS[rel]:raise ValueError('not the audited private pre-trace source')
    s=raw.decode()
    stem='from __future__ import annotations\n'
    if s.count(stem)!=1:raise ValueError('unexpected module imports')
    s=s.replace(stem,stem+'\n'+IMPORT,1)
    for old,new in ANCHORS[rel]:
        if s.count(old)!=1:raise ValueError(f'exact boundary not found in {rel}')
        s=s.replace(old,new,1)
    compile(s,rel,'exec')
    return s.encode()


def install(root):
    if not root.is_absolute() or root.resolve()!=root or not root.name.startswith('h3-variants-') or not root.is_dir() or root.stat().st_uid!=os.getuid() or root.stat().st_mode&0o077:
        raise ValueError('exact owner-private cloned runtime required')
    receipt=root/'variant-repeat-trace-overlay.json'
    if receipt.exists() or receipt.is_symlink():raise FileExistsError(receipt)
    table=root/'variant-dynamic-overlay.json'; vae=root/'variant-vae-nan-overlay.json'
    if table.resolve()!=table or vae.resolve()!=vae:raise ValueError('refuse redirected runtime receipts')
    dynamic=json.loads(table.read_bytes()); nan=json.loads(vae.read_bytes())
    if dynamic.get('output',{}).get(PIPE)!=PINS[PIPE] or nan.get('patched_pipe_sha')!=PINS[PIPE]:
        raise ValueError('expected the exact private R322 VAE compatibility runtime')
    results={}
    for rel in PINS:
        p=root/'omni/vllm_omni'/rel
        if p.resolve()!=p or not p.is_file():raise ValueError('no symlink runtime files')
        results[p]=patch_source(rel,p.read_bytes())
    output={str(k.relative_to(root/'omni/vllm_omni')):hashlib.sha256(v).hexdigest() for k,v in results.items()}
    dynamic['output'][PIPE]=output[PIPE]; nan['patched_pipe_sha']=output[PIPE]
    for p,data in {**results,table:json.dumps(dynamic,sort_keys=True).encode(),vae:json.dumps(nan,sort_keys=True).encode()}.items():
        q=p.with_suffix('.trace-pending');
        with q.open('xb') as f:f.write(data)
        os.replace(q,p)
    out={'scope':'isolated_rank0_repeat_trace_hashes_only_not_timing','input':PINS,'output':output,'native_math_changed':False}
    with receipt.open('x') as f:json.dump(out,f,sort_keys=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--host',required=True,choices=('ascend58','ascend88')); a=p.parse_args()
    if socket.gethostname()!=a.host:p.error('named leased runtime only')
    os.umask(0o077); print(json.dumps(install(a.runtime),sort_keys=True))


if __name__=='__main__':main()
