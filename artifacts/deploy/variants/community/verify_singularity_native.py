#!/usr/bin/env python3
"""Read back all Singularity output bytes on its Linux conversion server.

The expected QKV payload is reconstructed independently of the converter's
row-wise permutation: source arrays are [3, heads, head_dim, input] and the
native ordering is [heads, 3, head_dim, input]. FP32 islands (including signed
zero and RoPE bits) are compared as raw bytes. No GPU, media, or activation
checkpoint is used, and successful verification is not deployment approval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import time

from community_contract import PREFIX, SINGULARITY, native_specs, validate_header
from prepare_community import INDEX, container, pinned_json, slice_bytes, whole_file_pin


def convert_words(raw):
    # Widen by lifting the 16 source bits into the high half of a binary32 word;
    # NumPy's final FP16 conversion performs RNE, with no clamping/rescaling.
    import numpy as np

    values = (np.frombuffer(raw, dtype='<u2').astype('<u4') << 16).view('<f4')
    if not np.isfinite(values).all() or (np.abs(values) > 65504).any():
        raise ValueError('non-finite or out-of-range BF16 value')
    return values.astype('<f2').tobytes()


def expected_qkv_heads(src, start, stop, *, heads=56, head_dim=128):
    import numpy as np

    if src.dtype != 'BF16' or len(src.shape) != 2 or src.shape[0] != 3 * heads * head_dim:
        raise ValueError('unexpected source QKV geometry')
    if not 0 <= start < stop <= heads:
        raise ValueError('invalid whole-head QKV span')
    stacked = []
    for stream in range(3):
        row0 = (stream * heads + start) * head_dim
        row1 = (stream * heads + stop) * head_dim
        cast = convert_words(slice_bytes(src, row0, row1))
        stacked.append(np.frombuffer(cast, dtype='<u2').reshape(stop-start, head_dim, src.shape[1]))
    return np.stack(stacked, axis=1).astype('<u2', copy=False).tobytes()


def chunk_pairs(name, src, dst, *, heads=56, head_dim=128):
    if src.shape != dst.shape or dst.dtype != ('F32' if src.dtype == 'F32' else 'F16'):
        raise ValueError(f'{name}: output shape/dtype differs from release rule')
    if name.endswith('.attn.qkv_proj.weight'):
        for start in range(0, heads, 2):
            stop = min(start + 2, heads)
            yield expected_qkv_heads(src, start, stop, heads=heads, head_dim=head_dim), slice_bytes(dst, 3*head_dim*start, 3*head_dim*stop)
        return
    rows = src.shape[0]
    for start in range(0, rows, 256):
        stop = min(start+256, rows)
        raw = slice_bytes(src, start, stop)
        yield raw if src.dtype == 'F32' else convert_words(raw), slice_bytes(dst, start, stop)


def identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def audit(artifact, output, *, rehash_source=False):
    for path in (artifact, output):
        if not path.is_absolute() or path.resolve() != path:
            raise ValueError('use canonical absolute artifacts')
    if output.stat().st_uid != os.getuid() or output.stat().st_mode & 0o077:
        raise ValueError('only the private conversion directory is admitted')
    source_stat = identity(artifact)
    if source_stat[2] != SINGULARITY.size or artifact.name != SINGULARITY.filename:
        raise ValueError('wrong locked Singularity source')
    receipt=json.loads((output/'prepare_receipt.json').read_text())
    if (receipt.get('completed'),receipt.get('applied'),receipt.get('artifact_full_sha_verified'),receipt.get('release',{}).get('sha256')) != (True,True,True,SINGULARITY.sha256):
        raise ValueError('missing the matching complete conversion receipt')
    if rehash_source:
        whole_file_pin(artifact,size=SINGULARITY.size,digest=SINGULARITY.sha256)
    src_header, all_src = container(artifact); validate_header(src_header,SINGULARITY)
    part = output/'Ref2VA'; trunk = part/'transformer'
    if trunk.resolve() != trunk or not trunk.is_dir():
        raise ValueError('native transformer must be the physical converted tree')
    for name, path in (('model_index.json',part/'model_index.json'),('transformer_config.json',trunk/'config.json')):
        if path.resolve()!=path or json.loads(path.read_text())!=pinned_json('Ref2VA_'+name):
            raise ValueError('unexpected independent Ref2VA release metadata')
    index=json.loads((trunk/INDEX).read_text())
    if index['weight_map'] != pinned_json('Ref2VA_transformer_model.safetensors.index.json')['weight_map']:
        raise ValueError('converted destination index differs from the pinned native mapping')
    shard_map=index['weight_map']; all_shards=set(shard_map.values()); spec=native_specs()
    if len(all_shards)!=13 or set(receipt['shards'])!=all_shards or set(spec)!=set(shard_map):
        raise ValueError('wrong independent shard/key census')
    total=0; names=set(); dtype_counts={'F32':0,'F16':0}; qkv_count=0; islands={}; shards={}; started=time.monotonic()
    for shard in sorted(all_shards):
        path=trunk/shard
        if not re.fullmatch(r'model-\d{5}-of-00013\.safetensors',shard) or not path.is_file() or path.resolve()!=path:
            raise ValueError('invalid new native shard')
        initial=path.stat(); _, target=container(path)
        if set(target)!={k for k,v in shard_map.items() if v==shard}:
            raise ValueError('shard content differs from its mapping')
        expected_len=receipt['shards'][shard]['bytes']
        if initial.st_size!=expected_len:
            raise ValueError('wrong native shard length')
        reader=hashlib.sha256()
        ordered=sorted(target.items(),key=lambda item:item[1].begin)
        with path.open('rb') as f:
            reader.update(f.read(ordered[0][1].data_start))
        for name,dst in ordered:
            src=all_src[PREFIX+name]
            if (src.dtype,src.shape)!=spec[name]:
                raise ValueError('full source tensor does not match pinned geometry')
            island_sha=hashlib.sha256() if dst.dtype=='F32' else None
            for expected,loaded in chunk_pairs(name,src,dst):
                if expected!=loaded:
                    raise ValueError(f'byte comparison failed for {name}')
                reader.update(loaded); total+=len(loaded)
                if island_sha is not None:
                    island_sha.update(loaded)
            names.add(name); dtype_counts[dst.dtype]+=1
            if island_sha is not None:
                islands[name]=island_sha.hexdigest()
            qkv_count+=int(name.endswith('.attn.qkv_proj.weight'))
        computed=reader.hexdigest()
        if computed!=receipt['shards'][shard]['sha256'] or path.stat().st_mtime_ns != initial.st_mtime_ns or path.stat().st_ino != initial.st_ino:
            raise ValueError('post-write readback mismatches locked output SHA or inode')
        shards[shard]=computed
        print(json.dumps({'shard':shard,'verified_tensors':len(names),'payload_bytes_verified':total,
                          'elapsed_s':round(time.monotonic()-started,2)}),flush=True)
    if (names!=set(spec) or dtype_counts!={'F32':13,'F16':522} or qkv_count!=52
            or total!=index['metadata']['total_size'] or identity(artifact)!=source_stat):
        raise ValueError('unexpected numeric coverage or source modified mid-run')
    return {'scope':'full_cpu_singularity_native_conversion_audit_not_npu_deployment', 'passed':True,
            'profile':SINGULARITY.alias,'source_sha256':SINGULARITY.sha256,'independently_rehashed_source':rehash_source,
            'tensors':len(names),'qkv_complete_scan':qkv_count,'fp32_byte_exact_sha256':islands,'dtype_counts':dtype_counts,
            'shards_readback_sha256':shards,'payload_bytes_verified':total,'seconds':round(time.monotonic()-started,2)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('artifact','output','receipt'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--rehash-source',action='store_true')
    a=p.parse_args()
    if socket.gethostname()!='mseco-4090' or os.uname().sysname!='Linux' or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('only the designated Linux staging CPU with GPU disabled')
    if a.receipt.resolve()!=a.receipt or a.receipt.exists() or a.receipt.parent!=a.output.parent:
        p.error('provide a fresh receipt next to the output')
    os.umask(0o077)
    report=audit(a.artifact,a.output,rehash_source=a.rehash_source)
    with a.receipt.open('x') as f:json.dump(report,f,indent=2,sort_keys=True); f.write('\n')
    print(json.dumps(report,sort_keys=True),flush=True)


if __name__=='__main__':main()
