#!/usr/bin/env python3
"""Audit both R324 original jobs on their still-leased serving hosts.

This tool never submits. Only per-job hashes, actual runtime counters, times
and signal stats leave the host. Audio/video structure and measured execution
are deliberately separate from human quality, precision and SLA acceptance.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import time

try:
    from .audit_turbo_media_signal import audit
except ImportError:
    from audit_turbo_media_signal import audit

CASES={
 'ascend58':('/home/h3-variants-324-pika-rows','video_gen_69f9e95b062b4867a2df9c0c85388c4b','pika-h3-flex-fl2va-6',6),
 'ascend88':('/data2/h3-variants-324-singularity','video_gen_7a4243afcc1642ac84dc4845577ec112','minimax-h3-singularity-v2-ref2va',50),
}
EXPECTED={'size':'864x480','frames':124,'fps':24,'audio_channels':2}
ANSI=re.compile(r'\x1b\[[0-9;]*m')
RANK=re.compile(r'\(DiffusionWorker_TP(\d+) pid=(\d+)\)')
STEPS=re.compile(r'\[H3PERF\] dstep_complete (\d+) total=([0-9.]+)s')


def json_lines(text,tag):
    records=[]
    for line in text.splitlines():
        if tag in line:
            a,_,raw=line.partition(tag)
            obj,_=json.JSONDecoder().raw_decode(raw)
            group=RANK.search(a); records.append((int(group[1]) if group else None,obj))
    return records


def pika_trace(text):
    bind=json_lines(text,'H3_PIKA_REAL_BIND '); req=json_lines(text,'H3_PIKA_REAL_REQUEST '); vae=json_lines(text,'H3_PIKA_VAE_NAN ')
    if len(bind)!=8 or {b['rank'] for _,b in bind}!=set(range(8)) or not all(b['logical']==312 and b['physical']==208 and b['routing']['ok'] for _,b in bind):
        raise ValueError('all eight real native manager bindings required')
    if len(req)!=8 or {i for i,r in req}!=set(range(8)) or any((r.get('sampler'),r.get('forward_calls'),r.get('renoise_draws'),r.get('out_dtype'),r.get('native_rng_used_for_pika'))!=('renoise',6,10,'float32',False) for _,r in req):
        raise ValueError('actual 6 original forwards and 10 draws on each rank required')
    if len(vae)!=8 or any(v.get('calls',0)<=0 for _,v in vae):raise ValueError('actual scoped native video decode required')
    return {'actual_nfe':6,'ranks':8,'renoise_draws_per_rank':10,'native_euler_used':False,
            'logical_adapter_modules':312,'physical_wrappers':208,'video_vae_nan_calls':[v['calls'] for _,v in vae]}


def singularity_trace(text):
    steps=collections.defaultdict(list); tagged=collections.defaultdict(set); refs={}; vae={}
    for line in text.splitlines():
        rank=RANK.search(line); rank=int(rank[1]) if rank else None
        s=STEPS.search(line)
        if s:
            idx=int(s[1]);steps[idx].append(float(s[2]))
            if rank is not None:
                if rank in tagged[idx]:raise ValueError('duplicate known rank timing')
                tagged[idx].add(rank)
        ref=re.search(r'h3_singularity_reflection_format casts=(\d+) scoped=(\d+) original_pad=true',line)
        if ref and rank is not None:refs[rank]=[int(ref[1]),int(ref[2])]
        v=re.search(r'h3_singularity_stream_decode nan_compat_calls=(\d+) wall_s=([0-9.]+)',line)
        if v and rank is not None:vae[rank]={'compat_calls':int(v[1]),'wall_s':float(v[2])}
    if set(steps)!=set(range(1,51)) or any(len(v)!=8 for v in steps.values()) or set(refs)!=set(range(8)) or set(vae)!=set(range(8)):
        raise ValueError('actual native50/TP8 image preprocess and completed decode required')
    return {'actual_nfe':50,'ranks':8,'rank_max_step_s':[max(steps[i]) for i in range(1,51)],'video_vae_by_rank':vae,'reflection_by_rank':refs,
            'unattributed_timing_lines':sum(len(v)-len(tagged[i]) for i,v in steps.items())}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--timeout',type=int,default=1200); a=p.parse_args()
    h=socket.gethostname();
    if h not in CASES or not 20<=a.timeout<=4000:p.error('original experiment host and bounded receipt wait only')
    root,j,model,nfe=CASES[h]; c=Path(root+'-control'); r=Path(root+('-run' if h=='ascend58' else '-cache-run'))
    for d in (c,r):
        if d.resolve()!=d or d.stat().st_uid!=os.getuid() or d.stat().st_mode&0o077:raise ValueError('owner-private exact run not shown')
    receipt=r/('smoke-receipt.json' if h=='ascend58' else 'singularity-smoke-receipt.json')
    out=r/'av-audit-r324.json'; u=time.monotonic()+a.timeout
    while not receipt.is_file():
        if time.monotonic()>=u:raise TimeoutError('original receipt not yet published; no POST')
        time.sleep(16)
    raw=receipt.read_bytes(); d=json.loads(raw)
    if (d['job_id'],d['model'])!=(j,model):raise ValueError('wrong original ID/model')
    if d['ended']['status']!='completed' or 'probe' not in d:
        print(json.dumps({'scope':'terminal_original_no_decoded_av','job_id':j,'model':model,'ended':d['ended'],'media_validation_error':d.get('media_validation_error')},sort_keys=True),flush=True)
        return 1
    probe=d['probe']; path=r/('smoke.mp4' if h=='ascend58' else 'singularity-smoke.mp4')
    if (probe['width'],probe['height'],probe['frames'],probe['fps'],probe['video_codec'],probe['audio_codec'],probe['audio_channels'],probe['audio_rate'])!=(864,480,124,24,'h264','aac',2,32000):raise ValueError('wrong retained AV format')
    signal=audit(path,{**d,'expected_media':EXPECTED})
    if not signal['moving_nonflat_video'] or not signal['non_silent_stereo']:raise ValueError('empty video or silent stereo')
    text=ANSI.sub('',(c/'serve.log').read_text(errors='replace'))
    if text.count('POST /v1/videos')!=1 or j not in text or 'reference conditioning cache hit' in text:raise ValueError('wrong request count or cache scope')
    trace=pika_trace(text) if h=='ascend58' else singularity_trace(text)
    result={'scope':'true_910a_first_av_structure_and_actual_steps_not_quality','host':h,'job_id':j,'model':model,'actual_nfe':nfe,
            'receipt_sha256':hashlib.sha256(raw).hexdigest(),'probe':probe,'signal':signal,'trace':trace,'ended':d['ended'],'precision_approved':False}
    os.umask(0o077)
    with out.open('x') as f:json.dump(result,f,sort_keys=True,indent=2)
    print(json.dumps(result,sort_keys=True),flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
