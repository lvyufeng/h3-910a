#!/usr/bin/env python3
"""Run sequential same-process Turbo v1.0 hash-only diagnostics on ascend58.

This is not a timing benchmark. Submit exactly once per fresh request directory.
Each request must reach a real successful terminal state and emit all four
same-rank boundary hashes before the next request is allowed. A lost reply is
not replayed. No media payload or raw activation leaves the original host.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
from urllib import error, parse, request

ROOT=Path('/home/h3-variants-323-turbo-control')
RUN=Path('/home/h3-variants-323-turbo-trace-run')
PORT=28477
ALIAS='minimax-h3-turbo-fl2va-4-v10'
ADAPTER='/home/h3-variants-322-control/adapters/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors'
BOUNDARIES={'encoded_condition':{'text','tags'},'initial_noise':{'video','audio'},
            'first_dit_logits':{'video','audio'},'pre_vae':{'video','audio'}}
MARK='H3_REPEAT_TRACE '
PROMPT=('A steady close-up of a bright blue ceramic mug on a sunlit wooden table. '
        'A hand places a small silver spoon next to the mug, making a gentle metallic clink. '
        'Quiet room ambience, natural light, no text or music.')


def boundary_records(log):
    rows={}
    # rank-zero JSON payload ends within its own logging line; use raw_decode
    # to tolerate a suffix from tqdm, never parse request prompt/body text.
    for line in log.splitlines():
        if MARK not in line:continue
        prefix, _, content=line.partition(MARK)
        if prefix.strip() and not re.search(r'\(DiffusionWorker_TP0 pid=\d+\)',prefix):continue
        data,_=json.JSONDecoder().raw_decode(content)
        name=data.get('boundary')
        if name not in BOUNDARIES or name in rows or data.get('variant')!=ALIAS or data.get('rank')!=0:
            raise ValueError('wrong or duplicate trace in a single request')
        value=data.get('values')
        if not isinstance(value,dict) or set(value)!=BOUNDARIES[name]:raise ValueError('wrong trace keys')
        for info in value.values():
            if (set(info)!={'shape','dtype','nbytes','sha256'} or not info['shape'] or not all(type(x) is int and x>0 for x in info['shape'])
                    or not re.fullmatch('[a-f0-9]{64}',info['sha256']) or not 0<info['nbytes']<=128*2**20):raise ValueError('invalid boundary receipt')
        rows[name]=value
    if set(rows)!=set(BOUNDARIES):raise ValueError('one or more boundary hashes missing')
    return rows


def differences(one,two):
    for name in BOUNDARIES:
        for key in BOUNDARIES[name]:
            a,b=one[name][key],two[name][key]
            if any(a[k]!=b[k] for k in ('shape','dtype','nbytes')):
                raise ValueError(f'different requested shape/dtype at {name}.{key}')
    delta={name:sorted(key for key in BOUNDARIES[name] if one[name][key]['sha256']!=two[name][key]['sha256']) for name in BOUNDARIES}
    return {'changed':delta,'first_changed_boundary':next((x for x in BOUNDARIES if delta[x]),None)}


def private(path):
    return path.resolve()==path and path.is_dir() and path.stat().st_uid==os.getuid() and not path.stat().st_mode&0o077


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--startup-timeout',type=int,default=1050)
    p.add_argument('--job-timeout',type=int,default=2650); p.add_argument('--requests',type=int,choices=(2,3),default=3)
    a=p.parse_args()
    if socket.gethostname()!='ascend58' or sys.platform!='linux' or not private(ROOT) or not 15<=a.startup_timeout<=1800 or not 30<=a.job_timeout<=3300:
        p.error('exact approved separately staged diagnostic host only')
    os.umask(0o077)
    spec=importlib.util.spec_from_file_location('private_video_job',ROOT/'scripts/video_job.py'); assert spec and spec.loader
    api=importlib.util.module_from_spec(spec); spec.loader.exec_module(api)
    base=f'http://127.0.0.1:{PORT}/v1'; client=request.build_opener(request.ProxyHandler({}),api.NoRedirect())
    log=ROOT/'serve.log'; until=time.monotonic()+a.startup_timeout
    while True:
        if time.monotonic()>=until:raise TimeoutError('startup deadline; no POST made')
        raw=log.read_text(errors='replace') if log.is_file() else ''
        if 'Stage initialization failed' in raw or 'Orchestrator initialization failed' in raw:raise RuntimeError('server startup failed')
        ranks=set(map(int,re.findall(r'Worker (\d+): Initialization complete\.',raw)))
        adapters=set(map(int,re.findall(r'h3_dynamic_adapter_verified rank=(\d+)',raw)))
        if ranks==adapters==set(range(8)) and private(RUN):
            try:
                d=api.json_request(client,base+'/models',timeout=6)
                if [m['id'] for m in d['data']]!=[ALIAS]:raise ValueError('wrong endpoint identity')
                break
            except (error.URLError,TimeoutError):pass
        time.sleep(12)
    pids={int(pid) for pid in re.findall(r'\(DiffusionWorker_TP\d+ pid=(\d+)\)',raw)}
    if len(pids)!=8:raise ValueError('ambiguous resident process identities')
    fields={'model':ALIAS,'prompt':PROMPT,'seconds':5,'size':'864x480','num_frames':124,'fps':24,'aspect_ratio':'16:9',
            'guidance_scale':1,'flow_shift':6,'num_inference_steps':4,'seed':321,'generate_sound':'true','quality':'lossless',
            'extra_params':json.dumps({'task':'t2va','audio_flow_shift':3}),'lora':json.dumps({'name':ALIAS,'path':ADAPTER,'scale':1.0})}
    data,ctype=api.multipart(fields,[])
    docs=[]
    for idx in range(1,a.requests+1):
        for pid in pids:
            r=Path('/proc')/str(pid)
            if os.readlink(r/'cwd')!=str(RUN):raise ValueError('worker no longer belongs to diagnostic cwd')
            env=(r/'environ').read_bytes().split(b'\0')
            if b'H3_VARIANT_REPEAT_TRACE=1' not in env or any(x.startswith(b'H3_REF_CACHE_DIR=') and x!=b'H3_REF_CACHE_DIR=' for x in env):
                raise ValueError('trace or no-cache guard is missing on actual workers')
        here=ROOT/f'request-{idx}'; here.mkdir(mode=0o700)
        off=log.stat().st_size
        with (here/'submission-attempted.json').open('x') as f:
            json.dump({'seq':idx,'request_body_sha256':hashlib.sha256(data).hexdigest()},f)
        submit=api.json_request(client,base+'/videos',timeout=40,data=data,content_type=ctype)
        with (here/'submitted.json').open('x') as f:json.dump(submit,f)
        original=submit['id']; print('request',idx,original,flush=True)
        final=api.wait_for_job(client,base+'/videos/'+parse.quote(original,safe=''),a.job_timeout,8)
        with (here/'terminal.json').open('x') as f:json.dump(final,f)
        if final.get('id')!=original or final.get('status')!='completed':raise RuntimeError('original diagnostic job failed')
        with log.open('rb') as f:f.seek(off); text=f.read(32*2**20).decode(errors='replace')
        if 'reference conditioning cache hit' in text:raise ValueError('unexpected cache shortcut')
        entry={'seq':idx,'job_id':original,'trace':boundary_records(text)}
        with (here/'trace.json').open('x') as f:json.dump(entry,f,indent=2,sort_keys=True)
        docs.append(entry); print(json.dumps(entry,sort_keys=True),flush=True)
        if idx>=2:
            pairs=differences(docs[-2]['trace'],entry['trace'])
            with (here/'comparison.json').open('x') as f:json.dump(pairs,f,indent=2,sort_keys=True)
            print('comparison',json.dumps(pairs,sort_keys=True),flush=True)
    result={'scope':'same_resident_rank0_hash_diagnostic_not_timing_or_quality','model':ALIAS,'requests':docs,'comparison_first_last':differences(docs[0]['trace'],docs[-1]['trace']),
            'same_process_last_two':differences(docs[-2]['trace'],docs[-1]['trace']), 'raw_values_off_host':False}
    with (ROOT/'repeat-summary.json').open('x') as f:json.dump(result,f,indent=2,sort_keys=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
