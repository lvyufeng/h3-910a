#!/usr/bin/env python3
"""Build exact direct-peer Ref2VA manifests and recover the same pinned bytes.

The source is the complete download-machine release, pinned by its tree receipt.
On 910A, byte-identical files from the locally verified FL2VA tree can be
hardlinked by a new destination entry after a fresh SHA check; receipt semantics
remain per-object. No model bytes travel through the control client.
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

REPO = 'MiniMaxAI/MiniMax-H3'
REV = '42ed227ee7df40d41602854ae760620d6eb651fe'
RECEIPT_SHA = '6f4d5fd4c76039feaf1a98e4d048769565cc2cf176c0ff1416d1d8f22f0571e4'
TOTAL = 144051182613
NUM = 81
PARTS = {'audio_vae', 'processor', 'text_encoder', 'tokenizer', 'transformer', 'video_vae'}
SOURCE = 'mseco-4090'
SOURCE_DIR = Path('/home/mseco/h3-variants-21-source-20261130/pika-base-ref2va')
SOURCE_IP = '100.64.122.53'
DEST = {'ascend88': Path('/data2'), 'ascend58': Path('/home')}
FL_MANIFEST_SHA = '27505a455257e52ba4d56757ab849e8480a4f21b1cfeaa1ffae4035ed6859eb9'
HEX = re.compile(r'[0-9a-f]{64}\Z')
VALID_NESTED = {'Ref2VA/video_vae/source/config.json', 'Ref2VA/video_vae/source/model.safetensors'}


def load(path, *, sha=None, max_bytes=1_000_000):
    if path.resolve() != path or not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError(f'noncanonical or oversized input: {path.name}')
    data = path.read_bytes()
    if sha is not None and not hmac.compare_digest(hashlib.sha256(data).hexdigest(), sha):
        raise ValueError(f'wrong pinned manifest bytes: {path.name}')
    return json.loads(data, object_pairs_hook=unique_pairs)


def relpath(name):
    p = PurePosixPath(name)
    if (str(p) != name or p.is_absolute() or not p.parts or p.parts[0] != 'Ref2VA'
            or not all(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', x) for x in p.parts)
            or p.name.endswith('.partial')):
        raise ValueError(f'unexpected Ref2VA path: {name!r}')
    if (len(p.parts) == 2 and p.name == 'model_index.json'
            or len(p.parts) == 3 and p.parts[1] in PARTS
            or str(p) in VALID_NESTED):
        return p
    raise ValueError(f'out-of-scope Ref2VA path: {name!r}')


def validate_rows(rows):
    if not isinstance(rows, dict) or set(rows) != {f'r{i:03d}' for i in range(NUM)}:
        raise ValueError('wrong exact source object set')
    names, parts, bytes_ = set(), set(), 0
    for obj in rows.values():
        if not isinstance(obj, dict) or set(obj) != {'path', 'bytes', 'sha256'}:
            raise ValueError('invalid object schema')
        if not isinstance(obj['path'], str) or not isinstance(obj['sha256'], str):
            raise ValueError('invalid path/SHA value')
        rel = relpath(obj['path'])
        if rel in names or type(obj['bytes']) is not int or not 0 < obj['bytes'] <= 24 * 2**30 or not HEX.fullmatch(obj['sha256']):
            raise ValueError('duplicate object or invalid bytes/SHA')
        names.add(rel); bytes_ += obj['bytes']
        if len(rel.parts) == 3: parts.add(rel.parts[1])
    if bytes_ != TOTAL or parts != PARTS or PurePosixPath('Ref2VA/model_index.json') not in names:
        raise ValueError('wrong exact Ref2VA object census')
    return rows


def sha_checked_source(path, spec):
    if path.resolve() != path or not path.is_file() or path.stat().st_size != spec['bytes']:
        raise ValueError(f'missing pinned source object: {path.name}')
    if spec['algorithm'] == 'sha256':
        # Receiver rechecks actual bytes before publication. The SHA here came
        # from the complete server-side stage which already rehashed the file.
        return spec['digest']
    if spec['algorithm'] != 'git_blob_sha1' or path.stat().st_size > 64 * 2**20:
        raise ValueError(f'unknown Git object hash for {path.name}')
    content = path.read_bytes()
    if hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()!=spec['digest']:
        raise ValueError(f'changed Git blob: {path.name}')
    return hashlib.sha256(content).hexdigest()


def write_manifest(control):
    if not control.is_absolute() or control.resolve()!=control or control.parent!=SOURCE_DIR.parent or control.exists():
        raise ValueError('source controls must use a new private sibling directory')
    base=load(SOURCE_DIR/'staged-tree.json',sha=RECEIPT_SHA)
    if base.get('repository')!=REPO or base.get('revision')!=REV or base.get('total_bytes')!=TOTAL:
        raise ValueError('wrong source tree receipt')
    rows={}
    for i,(name,spec) in enumerate(sorted(base['objects'].items())):
        path=SOURCE_DIR/relpath(name)
        rows[f'r{i:03d}']={'path':name,'bytes':spec['bytes'],'sha256':sha_checked_source(path,spec)}
    validate_rows(rows)
    control.mkdir(mode=0o700)
    for name,obj in [('receiver.json',rows),('allow.json',{k:{**v,'path':str(SOURCE_DIR/v['path'])} for k,v in rows.items()})]:
        with (control/name).open('x') as f:
            json.dump(obj,f,sort_keys=True); f.write('\n')
    print(json.dumps({'source':SOURCE,'objects':NUM,'bytes':TOTAL,'source_receipt_sha256':RECEIPT_SHA,
                      'manifest_sha256':sha256_file(control/'receiver.json')}),flush=True)


def checked_reuse(origin, out, n, digest):
    if origin.resolve()!=origin or not origin.is_file() or origin.stat().st_size!=n:
        return False
    st=origin.stat()
    if not hmac.compare_digest(sha256_file(origin),digest):
        return False
    # The source cache is owner-private and read-only for the experiment; if
    # linking devices differs, never claim reuse (download to the new tree).
    if st.st_dev!=out.parent.stat().st_dev or origin.stat()!=st:
        return False
    os.link(origin,out,follow_symlinks=False)
    linked = out.stat()
    if (linked.st_dev, linked.st_ino, linked.st_size, linked.st_mtime_ns) != (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns):
        raise ValueError('linked object identity or payload changed')
    return True


def receiver(a):
    mount=DEST[a.host]; root=a.root
    if (root.parent!=mount or root.resolve()!=root or not root.name.startswith('h3-variants-')
            or not 1<=a.workers<=5 or not 28421<=a.port<=28439):
        raise ValueError('wrong exact receiver scratch, port or worker count')
    rows=validate_rows(load(a.manifest,sha=a.manifest_sha256))
    if (a.cert.resolve()!=a.cert or not a.cert.is_file() or a.cert.stat().st_size>65536
            or not hmac.compare_digest(sha256_file(a.cert),a.cert_sha256)):
        raise ValueError('pinned peer TLS certificate does not match')
    token=read_token(a.token)
    reuse=mount/'h3-variants-437-fl2va-source'
    base=load(reuse/'verified-tree.json')
    if (base.get('verified'),base.get('pinned_manifest_sha256'),base.get('host'))!=(True,FL_MANIFEST_SHA,a.host):
        raise ValueError('expected previously verified local original FL2VA cache')
    root.mkdir(mode=0o700,exist_ok=True)
    if root.is_symlink() or root.stat().st_uid!=os.getuid() or root.stat().st_mode&0o077:
        raise ValueError('private owned destination required')
    receipt=root/'verified-tree.json'
    fd=os.open(root/'tree-pull-active',os.O_CREAT|os.O_NOFOLLOW|os.O_RDWR,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        size_needed=0
        for row in rows.values():
            out=root/row['path']; out.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            part=out.with_name(out.name+'.peer-partial')
            if out.resolve()!=out or part.resolve()!=part:
                raise ValueError('no symlink model outputs')
            size_needed+=max(0,row['bytes']-(out.stat().st_size if out.is_file() else part.stat().st_size if part.is_file() else 0))
        if shutil.disk_usage(root).free<size_needed+8*2**30:
            raise ValueError('insufficient space under conservative no-dedup budget')
        def task(item):
            name,row=item; n=row['bytes']; digest=row['sha256']; out=root/row['path']
            prior=reuse/'FL2VA'/Path(*PurePosixPath(row['path']).parts[1:]); partial=out.with_name(out.name+'.peer-partial')
            if not out.exists() and not partial.exists() and checked_reuse(prior,out,n,digest):
                return {'object':name,'bytes':n,'kind':'verified_local_identity','downloaded':0}
            is_present=out.exists()
            for attempt in range(3):
                try:
                    ndown=pull(SOURCE_IP,a.port,a.cert,token,name,out,n,digest)
                except (OSError,EOFError,http.client.IncompleteRead):
                    if attempt==2:raise
                    time.sleep(attempt+1)
                else:
                    return {'object':name,'bytes':n,'kind':'validated_existing' if is_present else 'direct_peer','downloaded':ndown}
        results=[]
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for x in as_completed([ex.submit(task,item) for item in sorted(rows.items(),key=lambda kv:-kv[1]['bytes'])]):
                row=x.result(); print(json.dumps(row,sort_keys=True),flush=True); results.append(row)
        info={'scope':'direct_ref2va_stage_no_inference','repo':REPO,'revision':REV,'partition':'Ref2VA','host':a.host,
              'source_receipt_sha256':RECEIPT_SHA,'manifest_sha256':a.manifest_sha256,'objects':len(results),'bytes':sum(x['bytes'] for x in results),
              'reused_objects':sum(x['kind']=='verified_local_identity' for x in results),
              'downloaded_bytes':sum(x['downloaded'] for x in results),'verified':True}
        if receipt.exists():
            old=load(receipt)
            if any(old.get(k)!=info[k] for k in ('host','partition','manifest_sha256','objects','bytes','verified')):
                raise ValueError('wrong old completed release receipt')
        else:
            with receipt.open('x') as f:json.dump(info,f,sort_keys=True); f.write('\n')
        print(json.dumps(info,sort_keys=True),flush=True)
    finally:
        os.close(fd)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    s=sub.add_parser('source'); s.add_argument('--control',type=Path,required=True)
    t=sub.add_parser('receive'); t.add_argument('--host',choices=DEST,required=True)
    for field in ('root','manifest','cert','token'):
        t.add_argument('--'+field,type=Path,required=True)
    for field in ('manifest-sha256','cert-sha256'):
        t.add_argument('--'+field,required=True)
    t.add_argument('--port',type=int,default=28436); t.add_argument('--workers',type=int,default=3)
    a=p.parse_args(); os.umask(0o077)
    if sys.platform!='linux' or socket.gethostname()!=(SOURCE if a.action=='source' else a.host):
        p.error('not the authorized exact staging source or receiver')
    if a.action=='source':write_manifest(a.control)
    else:receiver(a)


if __name__=='__main__':main()
