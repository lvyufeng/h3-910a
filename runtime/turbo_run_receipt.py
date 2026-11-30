#!/usr/bin/env python3
"""Extract bounded Turbo 910A experimental evidence, not deployment approval.

This parses the pinned runtime's server log and the original async client
receipts. It never follows a path in user/prompt text and never loads an MP4
payload, model weight or activation. Synchronized rank timings are kept
separate from unsynchronized progress bars and final media validation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

PROFILES = {'minimax-h3-turbo-fl2va-4-v10': (4, 6.0),
            'minimax-h3-turbo-fl2va-8-v12': (8, 12.0)}
ANSI = re.compile(r'\x1b\[[0-9;]*m')
RANK = re.compile(r'\(DiffusionWorker_TP(\d+) pid=\d+\)')
SYNC_STEP = re.compile(r'\[H3PERF\] dstep_complete (\d+) total=([\d.]+)s')
SCHEDULE = re.compile(r'h3_candidate_schedule variant=(\S+) task=(\S+) nfe=(\d+) shifts=([\d.]+)/([\d.]+)')
LOAD_MEMORY = re.compile(r'Model loading took ([\d.]+) GiB and ([\d.]+) seconds')
ENCODE = re.compile(r'\[H3PERFP\] encode=([\d.]+)s')
FA_GEOM = re.compile(r'\[FA910A\] core_budget=(\d+) blockDim=(\d+) B=(\d+) H=(\d+) N=(\d+) D=(\d+) Br=(\d+) Bc=(\d+)')


def report(log, alias, *, submitted=None, smoke=None):
    steps, vshift = PROFILES[alias]
    loaded, synced, schedule, encoder= {}, defaultdict(dict), {}, {}
    ready=set(); verified=set(); errors=[]; tiled=set(); unscoped_sync=defaultdict(list); duplicates=[]; seeds=[]
    for line in ANSI.sub('',log).splitlines():
        # Never parse request-body text as evidence. The only sources of
        # timings/schedules are the fixed startup/worker logger prefixes.
        rank=RANK.search(line)
        ri=int(rank[1]) if rank and line.startswith(rank[0]) else None
        if m:=re.search(r'\[diffusion_worker.py:\d+\] Worker (\d+): Initialization complete\.',line):
            if ri==int(m[1]):ready.add(ri)
        if m:=re.search(r'\[diffusion_worker.py:\d+\] h3_dynamic_adapter_verified rank=(\d+) model=(\S+)',line):
            if ri==int(m[1]) and m[2]==alias:verified.add(ri)
        if ri is not None:
            if m:=LOAD_MEMORY.search(line):
                loaded[ri]={'loader_gib':float(m[1]),'loader_seconds':float(m[2])}
            if m:=ENCODE.search(line):encoder[ri]=float(m[1])
            if m:=SCHEDULE.search(line):schedule[ri]=(m[1],m[2],int(m[3]),float(m[4]),float(m[5]))
            if m:=FA_GEOM.search(line):tiled.add(tuple(map(int,m.groups())))
        if m:=SYNC_STEP.search(line):
            si=int(m[1]); sec=float(m[2]);
            if not math.isfinite(sec) or sec<=0 or not 1<=si<=steps:
                raise ValueError('invalid synchronized timing')
            if ri is None:unscoped_sync[si].append(sec)
            else:
                if ri in synced[si]:duplicates.append((si,ri))
                synced[si][ri]=sec
        if 'RPC call to execute_model timed out' in line:errors.append('rpc_deadline')
        if 'Check input storage_offset' in line:errors.append('storage_offset_warning')
        if 'out of memory' in line.lower() and ('runtimeerror' in line.lower() or 'npu' in line.lower()):errors.append('device_oom')
        if line.startswith('Seeded exact R321 TIK shape: '):seeds.append(line.rsplit(' ',1)[-1])
    original=submitted.get('id') if submitted else None
    if original and not re.fullmatch(r'video_gen_[0-9a-f]{32}',original):raise ValueError('unexpected original job ID format')
    if smoke and (not original or smoke.get('job_id')!=original or smoke.get('model')!=alias):
        raise ValueError('local smoke evidence belongs to another run')
    if submitted and submitted.get('model') not in (None,alias):raise ValueError('submitted model differs')
    all_ranks=set(range(8)); counts={str(i):len(t) for i,t in sorted(synced.items())}
    complete=[i for i,t in sorted(synced.items()) if set(t)==all_ranks]
    eight_sync_values={i:[*t.values(),*unscoped_sync[i]] for i,t in sorted(synced.items())
                       if len(t)+len(unscoped_sync[i])==8 and set(t)<=all_ranks and len(unscoped_sync[i])<=1}
    any_progress=max([int(m) for m in re.findall(fr'\|\s*(\d+)/{steps}\s*\[',log)],default=0)
    if any_progress>steps:raise ValueError('progress exceeds resolved NFE')
    exact_scheduled={r for r,row in schedule.items() if row==(alias,'t2va',steps,vshift,3.0)}
    result={'scope':'isolated_variant_host_evidence_no_quality_or_performance_approval','alias':alias,'job_id':original,
            'ready_ranks':sorted(ready),'verified_adapter_ranks':sorted(verified),'exact_schedule_ranks':sorted(exact_scheduled),
            'loaded_by_rank':loaded,'conditioning_host_wall_by_rank':encoder,'expected_steps':steps,
            'sync_ranks_per_step':counts,'synchronized_steps_all_ranks':complete,'progress_bar_max_step_not_sync_evidence':any_progress,
            'unscoped_sync_steps':{str(i):v for i,v in sorted(unscoped_sync.items()) if v},
            'repeated_per_rank_step_events':duplicates,
            'rank_max_seconds':{str(i):max(synced[i].values()) for i in complete},
            'eight_synchronized_records_seconds_max_including_unscoped':{str(i):max(t) for i,t in eight_sync_values.items()},
            'kernel_shapes_budget_blockdim_bhnd_br_bc':sorted(tiled),'seed_shapes_not_fully_cold':seeds,
            'known_warnings':sorted(set(errors)),'smoke':smoke,'full_production_acceptance':False}
    result['all_requested_nfe_synchronized']=bool(not duplicates and ready==verified==exact_scheduled==all_ranks and complete==list(range(1,steps+1)))
    result['audio_video_smoke_passed']=bool(smoke and smoke.get('ended',{}).get('status')=='completed' and 'probe' in smoke and 'media_validation_error' not in smoke)
    return result


def read_bounded(path, max_bytes):
    if path.resolve()!=path or path.stat().st_size>max_bytes:
        raise ValueError('expected canonical experiment text within the read bound')
    return path.read_text(errors='replace')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--alias',choices=PROFILES,required=True)
    p.add_argument('--log',type=Path,required=True); p.add_argument('--run-root',type=Path,required=True)
    a=p.parse_args(); rr=a.run_root
    if rr.resolve()!=rr or not rr.is_dir() or not rr.name.startswith('h3-variants-'):
        p.error('private canonical run root required')
    s=rr/'submitted.json'; m=rr/'smoke-receipt.json'
    print(json.dumps(report(read_bounded(a.log,128*2**20),a.alias,
                            submitted=json.loads(read_bounded(s,128*2**10)) if s.is_file() else None,
                            smoke=json.loads(read_bounded(m,128*2**10)) if m.is_file() else None),sort_keys=True,indent=2))


if __name__=='__main__':main()
