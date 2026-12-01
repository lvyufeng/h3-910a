#!/usr/bin/env python3
"""Audit one completed Singularity Ref2VA candidate entirely on its serving host.

Emits counts, hashes and signal statistics only. The API terminal receipt,
media and the log must name the same unique, real job. Synchronized DIT timing
is needed to establish actual 50 evaluations on the eight-rank run. This is
not a prompt/reference fidelity review, timing SLA or deployment approval.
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
except ImportError:  # direct executable in the server's staged runtime directory
    from audit_turbo_media_signal import audit

BASE = Path('/data2')
CONTROL = BASE/'h3-variants-323-singularity-refpad-live-control'
RUN = BASE/'h3-variants-323-singularity-refpad-live-run'
EXPECTED_ID = 'video_gen_167e6b0e9aaf427fb673f1b1ba2c9e25'
ALIAS = 'minimax-h3-singularity-v2-ref2va'
FRAME_SIZE = {'size':'864x480','frames':124,'fps':24,'audio_channels':2}
ANSi = re.compile(r'\x1b\[[0-9;]*m')
RANK = re.compile(r'\(DiffusionWorker_TP(\d+) pid=(\d+)\)')
STEP = re.compile(r'\[H3PERF\] dstep_complete (\d+) total=([0-9.]+)s')


def log_census(text: str, job: str) -> dict:
    if text.count('POST /v1/videos') != 1 or job not in text:
        raise ValueError('expected one original request in this private log')
    ranks, step_times, step_ranks = {}, collections.defaultdict(list), collections.defaultdict(set)
    ref = {}
    for line in ANSi.sub('',text).splitlines():
        match = RANK.search(line)
        rank = None
        if match:
            rank, pid = map(int,match.groups())
            if ranks.setdefault(rank,pid) != pid:
                raise ValueError('more than one worker PID seen for a logical rank')
        if 'h3_singularity_reflection_format' in line:
            counts = re.search(r'casts=(\d+) scoped=(\d+) original_pad=true',line)
            if counts is None or rank is None or rank in ref:
                raise ValueError('malformed/unattributed or repeated image cast record')
            ref[rank] = [int(x) for x in counts.groups()]
        found = tuple(STEP.finditer(line))
        for event in found:
            idx, wall = event.groups(); idx = int(idx); step_times[idx].append(float(wall))
            if rank is not None and len(found)==1 and line.count('DiffusionWorker')==1:
                if rank in step_ranks[idx]:
                    raise ValueError(f'duplicate attributable rank at step {idx}')
                step_ranks[idx].add(rank)
    if set(ranks)!=set(range(8)) or not ref or not any(casts>0 and casts<=scoped for casts,scoped in ref.values()):
        raise ValueError('actual TP8/reflection execution not shown')
    if set(step_times)!=set(range(1,51)) or any(len(v)!=8 for v in step_times.values()):
        raise ValueError('actual 50 evaluations x 8 synchronized records required')
    if not re.search(r'h3_singularity_native_request alias=minimax-h3-singularity-v2-ref2va partition=ref2va task=ref2va nfe=50 shifts=12/3',text):
        raise ValueError('expected true reference request guard evidence')
    return {'worker_pids_by_tp_rank':ranks,'actual_transformer_evals':len(step_times),
            'scoped_image_pad_casts_calls_by_attributed_tp_rank':ref,
            'synchronized_step_maxima_s':[max(step_times[i]) for i in range(1,51)],
            'anonymous_timing_records':sum(len(step_times[i])-len(step_ranks[i]) for i in step_times),
            'attribution_policy':'eight observations/step; tqdm may hide rank; never invent rank labels'}


def main() -> int:
    cli=argparse.ArgumentParser(description=__doc__); cli.add_argument('--timeout',type=int,default=1600)
    opt=cli.parse_args()
    if socket.gethostname()!='ascend88' or not 10<=opt.timeout<=2400:
        cli.error('use the exact experiment host with a bounded receipt wait')
    for d in (CONTROL,RUN):
        if d.resolve()!=d or d.stat().st_uid!=os.getuid() or d.stat().st_mode&0o077:
            cli.error('requires canonical owner-private directories')
    result=RUN/'singularity-full-av-audit-r323.json'; receipt_path=RUN/'singularity-smoke-receipt.json'
    until=time.monotonic()+opt.timeout
    while not receipt_path.is_file():
        if time.monotonic()>=until: raise TimeoutError('original receipt had not been published; no POST performed')
        time.sleep(15)
    raw=receipt_path.read_bytes(); receipt=json.loads(raw)
    if receipt['job_id']!=EXPECTED_ID or receipt['model']!=ALIAS or receipt['task']!='ref2va':
        raise ValueError('receipt bound to the wrong original request')
    if receipt['ended']['status']!='completed' or 'probe' not in receipt:
        print(json.dumps({'scope':'original_terminal_failure_no_av','job_id':EXPECTED_ID,'ended':receipt['ended'],
                          'media_validation_error':receipt.get('media_validation_error'),'receipt_sha256':hashlib.sha256(raw).hexdigest()},sort_keys=True),flush=True)
        return 1
    media=RUN/'singularity-smoke.mp4'; probe=receipt['probe']
    if (probe['height'],probe['width'],probe['frames'],probe['fps'],probe['audio_channels'],probe['audio_rate'],probe['audio_codec'],probe['video_codec'])!=(480,864,124,24,2,32000,'aac','h264'):
        raise ValueError('unexpected output format or size')
    signal=audit(media,{**receipt,'expected_media':FRAME_SIZE})
    if not signal['non_silent_stereo'] or not signal['moving_nonflat_video'] or signal['audio_samples_per_channel']!=probe['audio_samples_per_channel']:
        raise ValueError('silent/non-moving signal or sample mismatch')
    timing=log_census((CONTROL/'serve.log').read_text(errors='replace'),EXPECTED_ID)
    record={'scope':'actual_ref2va_reference_and_structural_av_not_quality','host':'ascend88','card':'Ascend910A',
            'job_id':EXPECTED_ID,'receipt_sha256':hashlib.sha256(raw).hexdigest(),'probe':probe,'signal':signal,
            'terminal':receipt['ended'],'native_trace':timing,'human_quality_reviewed':False,'replay_post':False}
    os.umask(0o077)
    with result.open('x') as handle:json.dump(record,handle,sort_keys=True,indent=2)
    print(json.dumps(record,sort_keys=True),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
