#!/usr/bin/env python3
"""Seed only two proven ts-88 R323 FA objects into the new R324 instance.

No customer media, model weights, transient CANN cache, stdout, or activation
files are copied. The prior job was terminal and its workers were stopped. This
validates file identities and creates independent copies, never hardlinks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket

BASE=Path('/data2')
PREV=BASE/'h3-variants-323-singularity-refpad-live-run'
CONTROL=PREV.with_name('h3-variants-323-singularity-refpad-live-control')
CURRENT=BASE/'h3-variants-324-singularity-cache-run'
JID='video_gen_167e6b0e9aaf427fb673f1b1ba2c9e25'
PINS={
 'b1_h16_n29440_d80_br128_bc368_c32':{
   '.o':'11c6a9039bdd88173f4a9e5cec48d6c8c6b2dc7c2b2b54d5606d14c68a1288c5',
   '.json':'6f224a88373c8e463290ba1b1372c73557c51bc943f3579c53092b541246cf7d'},
 'b1_h7_n30208_d128_br128_bc256_c32_k30189_v3':{
   '.o':'70692a2e27999000fd44ef5502ccebf68be3f6501a8568b7cad98319abe1df9e',
   '.json':'6aca9dd73a9dfc4ab02d398645bdee52edcdbdbe129ed8fb4a3e6a3f5896edcc'},
}


def checked(path, maximum=1024*1024, pin=None):
    if path.resolve()!=path or not path.is_file() or path.stat().st_uid!=os.getuid() or not 0<path.stat().st_size<=maximum:
        raise ValueError('not a canonical small private source: '+path.name)
    raw=path.read_bytes(); h=hashlib.sha256(raw).hexdigest()
    if pin is not None and h!=pin:raise ValueError('source bytes differ: '+path.name)
    return raw,h


def prior_closed():
    r,_=checked(PREV/'singularity-smoke-receipt.json',pin='8e562b49db05f8cb06fe2a41ae9128b858ad70ec757ad3f6f9d368619cd273d1')
    c,_=checked(CONTROL/'cleanup-r323.json',pin='18b290682b9fe205536835c45fa7f4aa6f7cfffa6077bc8c7a69faa4987745a0')
    r=json.loads(r); c=json.loads(c)
    if (r['job_id'],r['ended']['status'],r['actual_completed_step_records'],c['job_id'],c['status_before_stop'])!=(JID,'failed',400,JID,'failed'):
        raise ValueError('wrong original terminal/cleanup records')
    for f in Path('/proc').glob('[0-9]*/cwd'):
        try: d=Path(os.readlink(f))
        except OSError:continue
        if d==PREV or PREV in d.parents:raise ValueError('prior workers still running')


def seeds(root):
    if root!=CURRENT or root.resolve()!=root or not root.is_dir() or root.stat().st_uid!=os.getuid() or root.stat().st_mode&0o077:
        raise ValueError('new owner-private R324 output root only')
    dest=root/'fa-kernels'; receipt=root/'fa-seed-r324.json'
    if not dest.is_dir() or dest.resolve()!=dest or any(dest.iterdir()) or receipt.exists() or receipt.is_symlink():
        raise ValueError('seed directory must be completely empty and canonical')
    prior_closed()
    files={}; data={}
    for shape,spec in PINS.items():
        d={}
        for suffix,pin in spec.items():
            p=PREV/'fa-kernels'/shape/(shape+suffix); raw,sha=checked(p,pin=pin)
            d[suffix]=raw; files[str(p.relative_to(PREV))]={'sha256':sha,'bytes':len(raw)}
        meta=json.loads(d['.json'])
        if meta.get('blockDim')!=32 or meta.get('binFileSuffix')!='.o' or not isinstance(meta.get('kernelName'),str) or not meta['kernelName']:
            raise ValueError('unexpected recorded FA metadata')
        if '_v3' in shape and (meta.get('fa910a_key_seq_limit'),meta.get('fa910a_kernel_version'))!=(30189,3):
            raise ValueError('wrong observed DiT kernel key limit/version')
        data[shape]=d
    for name,spec in data.items():
        path=dest/name; path.mkdir(mode=0o700)
        for ending,content in spec.items():
            new=path/(name+ending)
            with new.open('xb') as f:f.write(content)
            if checked(new)[1]!=PINS[name][ending]:raise ValueError('seed readback mismatch')
    result={'scope':'same_host_two_fa_objects_only_not_warm_e2e','host':'ascend88','original_job_id':JID,
            'files':files,'cann_cache_copied':False,'activation_cache_copied':False,'model_inputs_unchanged':True}
    with receipt.open('x') as f:json.dump(result,f,sort_keys=True,indent=2)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run-root',required=True,type=Path); a=p.parse_args()
    if socket.gethostname()!='ascend88':p.error('same exact leased host only')
    os.umask(0o077); print(json.dumps(seeds(a.run_root),sort_keys=True),flush=True)


if __name__=='__main__':main()
