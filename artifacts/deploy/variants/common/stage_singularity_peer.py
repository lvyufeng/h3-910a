#!/usr/bin/env python3
"""Direct-only transfer of the independently audited Singularity V2 trunk.

Only metadata/temporary TLS controls may traverse the controller. Serve the
prepare/audit receipts, two native configs, index and exact 13 shards from the
approved private source. The approved receiver rechecks actual SHA of every
file, never substitutes a native transformer or marks the result a deployment.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import hmac
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import sys
import time

from peer_stage_pull import pull, sha256_file
from peer_stage_server import read_token, unique_pairs

SOURCE = Path('/home/mseco/h3-variants-322-singularity')
OUT = Path('/data2/h3-variants-323-singularity-converted')
SOURCE_HOST = 'mseco-4090'
DEST_HOST = 'ascend88'
SOURCE_IP = '100.64.122.53'
DEST_IP = '100.86.239.30'
PORT = 28437
FILES_BYTES = 66280485392
PAYLOAD_BYTES = 66280430144
PREPARE_SHA = 'be68cdf109f22665d8c9b618bc8967c9e5f718b11282c0b9dc33fa7240d6325d'
AUDIT_SHA = '5261d973573a6f265cefe18e63110680c00ffcbef87802075969a0c25ea2bae4'
SOURCE_WEIGHTS = '38a30cbf0f29fe143a9a8f3508136b8d437b7b8f71ec93a74fed8bea3333c739'
ALIAS = 'minimax-h3-singularity-v2-ref2va'
HEX = re.compile(r'[a-f0-9]{64}\Z')
SHARDS = {f'model-{i:05d}-of-00013.safetensors' for i in range(1,14)}
NON_SHARDS = {'prepare_receipt.json', 'byte-audit-322.json', 'Ref2VA/model_index.json',
              'Ref2VA/transformer/config.json', 'Ref2VA/transformer/model.safetensors.index.json'}
EXACT_NAMES = NON_SHARDS | {'Ref2VA/transformer/'+n for n in SHARDS}


def load(path, digest=None):
    if not path.is_file() or path.resolve()!=path or not 0<path.stat().st_size<1_000_000:
        raise ValueError('expected exact bounded metadata: '+path.name)
    raw=path.read_bytes()
    if digest is not None and not hmac.compare_digest(hashlib.sha256(raw).hexdigest(),digest):
        raise ValueError('changed pinned metadata: '+path.name)
    return json.loads(raw,object_pairs_hook=unique_pairs)


def check_rows(rows):
    if not isinstance(rows,dict) or set(rows)!={f's{i:03d}' for i in range(len(EXACT_NAMES))}:
        raise ValueError('expected only the exact 18 audited native objects')
    names=set(); total=0
    for row in rows.values():
        if not isinstance(row,dict) or set(row)!={'path','bytes','sha256'} or not isinstance(row['path'],str):
            raise ValueError('invalid object schema')
        name=row['path']; size=row['bytes']; sha=row['sha256']
        if name not in EXACT_NAMES or name in names or not isinstance(sha,str) or not HEX.fullmatch(sha) or type(size) is not int or size<=0:
            raise ValueError('unexpected destination, size or digest')
        names.add(name)
        if name not in NON_SHARDS:
            if size>8*2**30:raise ValueError('shard exceeds bound')
            total+=size
        elif size>=1_000_000:raise ValueError('oversized control object')
        if name in ('byte-audit-322.json','prepare_receipt.json') and sha!=(AUDIT_SHA if name.startswith('byte') else PREPARE_SHA):
            raise ValueError('source receipts do not match the prior exact audit')
    if names!=EXACT_NAMES or total!=FILES_BYTES:
        raise ValueError('wrong complete shard+metadata census')
    return rows


def receipts(prepare, audit):
    if (prepare.get('completed'),prepare.get('applied'),prepare.get('artifact_full_sha_verified'),prepare.get('release',{}).get('alias'),prepare.get('release',{}).get('sha256'))!=(True,True,True,ALIAS,SOURCE_WEIGHTS):
        raise ValueError('not the completed exact conversion')
    rows=prepare['shards']
    if set(rows)!=SHARDS or sum(v['bytes'] for v in rows.values())!=FILES_BYTES:
        raise ValueError('conversion shard topology differs')
    if (audit.get('scope'),audit.get('passed'),audit.get('profile'),audit.get('source_sha256'),audit.get('tensors'),audit.get('qkv_complete_scan'),audit.get('dtype_counts'),audit.get('payload_bytes_verified'))!=('full_cpu_singularity_native_conversion_audit_not_npu_deployment',True,ALIAS,SOURCE_WEIGHTS,535,52,{'F16':522,'F32':13},PAYLOAD_BYTES):
        raise ValueError('not the independent full-byte readback receipt')
    if len(audit.get('fp32_byte_exact_sha256',{}))!=13 or audit.get('shards_readback_sha256')!={n:v['sha256'] for n,v in rows.items()}:
        raise ValueError('readback mismatch for output shards or FP32 islands')
    return rows


def build(control):
    if control.resolve()!=control or control.parent!=SOURCE or control.exists() or control.is_symlink():
        raise ValueError('use a fresh private control directory under the audited source')
    root=SOURCE/'native-fp16'; pp=root/'prepare_receipt.json'; ap=SOURCE/'byte-audit-322.json'; spans=receipts(load(pp,PREPARE_SHA),load(ap,AUDIT_SHA))
    out={}; allow={}
    for i,name in enumerate(sorted(EXACT_NAMES)):
        src=ap if name=='byte-audit-322.json' else root/name
        if src.resolve()!=src or not src.is_file():raise ValueError('missing physical source object')
        size=src.stat().st_size
        digest=sha256_file(src) if name in NON_SHARDS else spans[PurePosixPath(name).name]['sha256']
        if name not in NON_SHARDS and size!=spans[PurePosixPath(name).name]['bytes']:raise ValueError('audited shard size changed')
        key=f's{i:03d}'; out[key]={'path':name,'bytes':size,'sha256':digest}; allow[key]={**out[key],'path':str(src)}
    check_rows(out); control.mkdir(mode=0o700)
    for name,res in (('receiver.json',out),('allow.json',allow)):
        with (control/name).open('x') as f:json.dump(res,f,sort_keys=True); f.write('\n')
    return {'source':SOURCE_HOST,'objects':len(out),'native_shard_bytes':FILES_BYTES,'manifest_sha256':sha256_file(control/'receiver.json')}


def receive(a):
    if a.root!=OUT or a.root.resolve()!=a.root or not 1<=a.workers<=5:
        raise ValueError('only the designated private scratch and bounded worker count')
    rows=check_rows(load(a.manifest,a.manifest_sha256))
    if a.cert.resolve()!=a.cert or a.cert.stat().st_size>65536 or not hmac.compare_digest(sha256_file(a.cert),a.cert_sha256):
        raise ValueError('TLS pin differs')
    token=read_token(a.token)
    root=a.root; root.mkdir(mode=0o700,exist_ok=True)
    if root.stat().st_uid!=os.getuid() or root.stat().st_mode&0o077:
        raise ValueError('new receiver root must be private')
    fd=os.open(root/'tree-pull-active',os.O_CREAT|os.O_NOFOLLOW|os.O_RDWR,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        outstanding=0
        for row in rows.values():
            f=root/row['path']; q=f.with_name(f.name+'.peer-partial')
            if f.resolve()!=f or q.resolve()!=q:raise ValueError('refuse any symlink in destination')
            f.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            current=f if f.exists() else q
            have=current.stat().st_size if current.is_file() else 0
            if have>row['bytes']:raise ValueError('invalid partial/existing size')
            outstanding+=row['bytes']-have
        if shutil.disk_usage(root).free<outstanding+6*2**30:raise ValueError('insufficient isolated scratch')
        def work(item):
            name,row=item
            for attempt in range(3):
                try:
                    size=pull(SOURCE_IP,PORT,a.cert,token,name,root/row['path'],row['bytes'],row['sha256'])
                except (OSError,EOFError,http.client.IncompleteRead):
                    if attempt==2:raise
                    time.sleep(attempt+1)
                else:
                    return {'id':name,'path':row['path'],'downloaded_bytes':size,'verified_bytes':row['bytes']}
            raise AssertionError('no receiver status')
        results=[]
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for f in as_completed([ex.submit(work,item) for item in sorted(rows.items(),key=lambda item:-item[1]['bytes'])]):
                done=f.result();results.append(done);print(json.dumps(done,sort_keys=True),flush=True)
        spans=receipts(load(root/'prepare_receipt.json',PREPARE_SHA),load(root/'byte-audit-322.json',AUDIT_SHA))
        for row in rows.values():
            if row['path'] not in NON_SHARDS and (row['sha256'],row['bytes'])!=(spans[PurePosixPath(row['path']).name]['sha256'],spans[PurePosixPath(row['path']).name]['bytes']):
                raise ValueError('peer manifest not derived from the independent audit')
        result={'scope':'direct_audited_singularity_trunk_not_inference','host':DEST_HOST,'model':ALIAS,'objects':len(results),'native_shard_bytes':FILES_BYTES,
                'downloaded_bytes':sum(r['downloaded_bytes'] for r in results),'manifest_sha256':a.manifest_sha256,'prepare_sha256':PREPARE_SHA,'audit_sha256':AUDIT_SHA,'verified':True}
        with (root/'verified-transfer.json').open('x') as o:json.dump(result,o,indent=2,sort_keys=True);o.write('\n')
        return result
    finally:
        os.close(fd)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='op',required=True)
    s=sub.add_parser('source'); s.add_argument('--control',type=Path,required=True)
    d=sub.add_parser('receive')
    for flag in ('root','manifest','cert','token'):d.add_argument('--'+flag,type=Path,required=True)
    for flag in ('manifest-sha256','cert-sha256'):d.add_argument('--'+flag,required=True)
    d.add_argument('--workers',type=int,default=4)
    a=p.parse_args(); os.umask(0o077)
    if sys.platform!='linux' or socket.gethostname()!=(SOURCE_HOST if a.op=='source' else DEST_HOST):p.error('not the designated leased Linux machine')
    print(json.dumps(build(a.control) if a.op=='source' else receive(a),sort_keys=True),flush=True)


if __name__=='__main__':main()
