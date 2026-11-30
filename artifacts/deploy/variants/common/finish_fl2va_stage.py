#!/usr/bin/env python3
"""Finish a pinned FL2VA tree using receipts from the exact source and receivers.

Run on the named source Linux host or on one of the two expressly leased
receivers. Private keys and bearer credentials never enter status output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import stat

SOURCE = 'mseco-4090'
COMPONENTS = {'transformer', 'text_encoder', 'video_vae', 'audio_vae', 'tokenizer', 'processor'}
RECEIVERS = {'ascend88': (Path('/data2'), '100.86.239.30'), 'ascend58': (Path('/home'), '100.65.44.54')}
SRC = Path('/home/mseco/h3_gpu12201/checkpoint')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_base_receipts(prior):
    old = json.loads((prior/'receiver-base.json').read_text())
    source = json.loads((prior/'allow.json').read_text())
    if len(old) != 81 or sum(v['bytes'] for v in old.values()) != 144051182625:
        raise ValueError('not the expected original FL2VA tree')
    for k, v in old.items():
        row = source[k]
        p = SRC/v['path']
        if (row != {'bytes':v['bytes'],'path':str(p),'sha256':v['sha256']}
                or p.resolve() != p or not p.is_file() or p.stat().st_size != v['bytes']):
            raise ValueError('recorded FL2VA source object no longer matches exact index')
    return old, {k: source[k] for k in old}


def source_state(prior, target):
    tree, allow = load_base_receipts(prior)
    if target.resolve() != target or target.parent != prior.parent or target.exists() or target.is_symlink():
        raise ValueError('expected a new private source-control directory')
    target.mkdir(mode=0o700)
    for name, value in [('allow.json', allow), ('receiver-base.json',tree)]:
        with (target/name).open('x') as f:json.dump(value,f,sort_keys=True)
    print(json.dumps({'source':socket.gethostname(),'objects':len(tree),'bytes':sum(v['bytes'] for v in tree.values()),
                      'manifest_sha256':sha(target/'receiver-base.json')}),flush=True)


def receiver_state(root, manifest):
    data = json.loads(manifest.read_text())
    found = []
    incomplete = []
    missing = []
    for row in data.values():
        f=root/row['path']; p=f.with_name(f.name+'.peer-partial')
        if f.is_file() and not f.is_symlink() and f.stat().st_size==row['bytes']:
            found.append(row)
        elif p.is_file() and not p.is_symlink():
            incomplete.append({'path':row['path'],'stored':p.stat().st_size,'expected':row['bytes']})
        else:missing.append(row['path'])
    return {'source_tree': str(root), 'found_objects':len(found), 'manifest_objects':len(data),
            'found_bytes':sum(r['bytes'] for r in found), 'partial':incomplete,'missing_objects':len(missing),
            'complete_receipt': (root/'verified-tree.json').is_file(), 'note':'file-presence census, not fresh SHA'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='role',required=True)
    s=sub.add_parser('source'); s.add_argument('--prior',type=Path,required=True); s.add_argument('--new-control',type=Path,required=True)
    s=sub.add_parser('receiver'); s.add_argument('--root',type=Path,required=True); s.add_argument('--manifest',type=Path,required=True)
    a=p.parse_args(); h=socket.gethostname(); os.umask(0o077)
    if a.role=='source':
        if h!=SOURCE or a.prior!=Path('/home/mseco/h3-variants-21-source-20261130/tls-437'):
            p.error('only the authorized model source')
        source_state(a.prior,a.new_control)
    else:
        if h not in RECEIVERS or a.root.parent!=RECEIVERS[h][0] or a.root.resolve()!=a.root:
            p.error('only the named private receiver cache')
        print(json.dumps(receiver_state(a.root,a.manifest),sort_keys=True),flush=True)


if __name__=='__main__':main()
