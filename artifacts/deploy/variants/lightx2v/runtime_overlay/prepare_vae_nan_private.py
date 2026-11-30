#!/usr/bin/env python3
"""Add the bit-preserving R126 NanToNum compatibility to a new private Turbo copy.

No model-file edit. Only the streaming `decode_to_mp4` call is wrapped; outside
it, the original operator remains the dispatch target. No NaN policy/precision
change, BF16 routing, clipping of finite values or CPU-model fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket

MODULE='diffusion/models/minimax_h3/pipeline_minimax_h3.py'
PIN='5951c626e7ade8e3294f728e80f0fe792da36ffa877e7ad22bd77cbb49b93afb'
NAN_COMPAT_SHA='425b31ed105dc490a2d9817a3769fa6a1c9f337bb21c63656cfc6c39eb0c4252'
VALID_HOSTS={'ascend88','ascend58'}
TARGET='        from vllm_omni.diffusion.utils.chunked_video import decode_to_mp4 as decode_chunks_to_mp4\n'
REPLACEMENT=TARGET+'''
        import os as _h3_v_os
        if _h3_v_os.environ.get("H3_VARIANT_VAE_NAN_COMPAT") == "1":
            from runtime_overlay.nan_compat_r126 import half_nan_scope as _h3_half_nan_scope
            _h3_decode_original = decode_chunks_to_mp4

            def decode_chunks_to_mp4(*args, **kwargs):
                import time as _h3_v_time
                t0 = _h3_v_time.perf_counter()
                with _h3_half_nan_scope() as counter:
                    videos = _h3_decode_original(*args, **kwargs)
                logger.info("h3_variant_vae_compat_video_decode calls=%d seconds=%.6f", counter["calls"], _h3_v_time.perf_counter()-t0)
                return videos
'''


def checked(path, sha=None):
    if not path.is_absolute() or path.resolve()!=path or not path.is_file() or path.stat().st_size>2*1024**2:
        raise ValueError(f'expected a small exact absolute source path: {path.name}')
    data=path.read_bytes()
    if sha is not None and hashlib.sha256(data).hexdigest()!=sha:
        raise ValueError(f'pin mismatch: {path.name}')
    return data


def patch(data):
    if hashlib.sha256(data).hexdigest()!=PIN:
        raise ValueError('not the verified R321/R322 dynamic pipeline')
    s=data.decode()
    if s.count(TARGET)!=1:
        raise ValueError('unexpected streaming decoder anchor')
    s=s.replace(TARGET,REPLACEMENT)
    compile(s,MODULE,'exec')
    return s.encode()


def install(root, package, source):
    for d in (root,package):
        if (not d.is_absolute() or d.resolve()!=d or not d.is_dir() or d.stat().st_uid!=os.getuid()
                or d.stat().st_mode&0o077):raise ValueError('expected an owner-private canonical path')
    if not root.name.startswith('h3-variants-') or package.name!='runtime_overlay':
        raise ValueError('not the private same-host package/runtime copy')
    compat=checked(source,NAN_COMPAT_SHA); compile(compat,source.name,'exec')
    table=root/'variant-dynamic-overlay.json'; orig=json.loads(checked(table))
    if orig.get('scope')!='isolated_dynamic_turbo_private_only' or orig.get('output',{}).get(MODULE)!=PIN:
        raise ValueError('private dynamic overlay receipt does not identify the original pipeline')
    p=root/'omni/vllm_omni'/MODULE; result=patch(checked(p,PIN)); new=p.with_suffix('.vae-nan-pending')
    report_path=root/'variant-vae-nan-overlay.json'; f=package/'nan_compat_r126.py'
    if any(x.exists() or x.is_symlink() for x in (new,f,report_path)):
        raise FileExistsError('fresh copy and executable package are required')
    with f.open('xb') as fp:fp.write(compat)
    with new.open('xb') as fp:fp.write(result)
    table_new=table.with_suffix('.vae-nan-pending'); orig['output'][MODULE]=hashlib.sha256(result).hexdigest()
    with table_new.open('x') as fp:json.dump(orig,fp,sort_keys=True)
    os.replace(new,p); os.replace(table_new,table)  # preserve hardlinked original files
    receipt={'scope':'isolated_stream_decode_r126_same_operator','source_pipe_sha':PIN,'module':MODULE,
             'patched_pipe_sha':orig['output'][MODULE],'nan_compat_sha':NAN_COMPAT_SHA,'no_model_changes':True}
    with report_path.open('x') as fp:json.dump(receipt,fp,sort_keys=True)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime',required=True,type=Path); p.add_argument('--package',required=True,type=Path)
    p.add_argument('--compat-source',required=True,type=Path); p.add_argument('--expect-host',required=True,choices=VALID_HOSTS)
    a=p.parse_args()
    if os.uname().sysname!='Linux' or socket.gethostname()!=a.expect_host:p.error('only the named leased Linux host')
    os.umask(0o077)
    print(json.dumps(install(a.runtime,a.package,a.compat_source),sort_keys=True),flush=True)


if __name__=='__main__':main()
