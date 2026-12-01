#!/usr/bin/env python3
"""Stop only the finished R323 Singularity recovery; preserve artifacts/receipts.

The usual path waits for verified media (or a saved terminal error) before
stopping. The operator may choose --drain-deadline to bound the live lease;
that option saves the exact last GET and refuses to call it successful.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import time
from urllib.request import ProxyHandler, build_opener

B=Path('/data2')
RUN=B/'h3-variants-323-singularity-refpad-live-run'
CONTROL=B/'h3-variants-323-singularity-refpad-live-control'
JID='video_gen_167e6b0e9aaf427fb673f1b1ba2c9e25'
PORT=28479


def owned(root):
    result=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try: wd=Path(os.readlink(p.parent/'cwd')); a=p.read_bytes()
        except OSError:continue
        if a and (wd==root or root in wd.parents) and any(x in a for x in (b'vllm',b'python',b'compile',b'torch',b'resource_tracker')):
            result.append(int(p.parent.name))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--drain-deadline',action='store_true'); a=p.parse_args()
    if socket.gethostname()!='ascend88':p.error('only the exact original leased machine')
    os.umask(0o077)
    for root in (RUN,CONTROL):
        if root.resolve()!=root or not root.is_dir() or root.stat().st_uid!=os.getuid() or root.stat().st_mode&0o077:
            p.error('only the exact owned private experiment')
    if json.loads((RUN/'singularity-submitted.json').read_bytes())['id']!=JID:
        p.error('wrong saved original request')
    terminal=RUN/'singularity-smoke-receipt.json'; audit=RUN/'singularity-full-av-audit-r323.json'
    filename=CONTROL/'cleanup-r323.json'
    if filename.exists() or filename.is_symlink():raise FileExistsError(filename)
    url=f'http://127.0.0.1:{PORT}/v1/videos/{JID}'; op=build_opener(ProxyHandler({}))
    try:
        with op.open(url,timeout=7) as f:observed=json.load(f)
    except OSError:
        if not terminal.is_file():raise
        rec=json.loads(terminal.read_bytes()); observed={'id':rec['job_id'],**rec['ended'],'source':'saved_original_terminal_receipt'}
    if observed['id']!=JID or observed['status'] not in ('queued','in_progress','completed','failed','cancelled'):
        raise ValueError('unexpected original job state')
    if not a.drain_deadline:
        if not terminal.is_file() or observed['status'] not in ('completed','failed','cancelled'):
            raise ValueError('not yet ready: wait for original authoritative terminal receipt')
        if observed['status']=='completed' and not audit.is_file():
            raise ValueError('allow original all-rank/media verification to finish before cleanup')
    summary={'scope':'only_lease_owned_singularity_experiment_cleanup','job_id':JID,'status_before_stop':observed['status'],
             'inference_time_s':observed.get('inference_time_s'),'api_peak_memory_mb':observed.get('peak_memory_mb'),
             'api_stage_durations':observed.get('stage_durations'),'deadline_drain':a.drain_deadline,
             'original_media_verified':audit.is_file(),'processes':len(owned(RUN)),'socket_cleanup':0}
    for name,path in (('terminal',terminal),('av_audit',audit)):
        if path.is_file(): summary[name+'_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    for sig in (signal.SIGTERM,signal.SIGKILL):
        for pid in owned(RUN):
            try:os.kill(pid,sig)
            except ProcessLookupError:pass
        for _ in range(24):
            if not owned(RUN):break
            time.sleep(.25)
    if owned(RUN):raise RuntimeError('owned worker processes did not quiesce')
    active=Path('/proc/net/unix').read_bytes()
    for root in (RUN,B/'h3-variants-323-singularity-run',B/'h3-variants-323-singularity-tp8-run',B/'h3-variants-323-singularity-refpad-control'):
        tmp=root/'tmp'
        if not tmp.is_dir():continue
        if tmp.resolve()!=tmp or tmp.stat().st_uid!=os.getuid():raise ValueError('redirected private runtime')
        for p in tmp.rglob('*'):
            if p.is_socket() and p.resolve()==p and p.stat().st_uid==os.getuid() and os.fsencode(p) not in active:
                p.unlink(); summary['socket_cleanup']+=1
    for port in (28476,28478,28479):
        with socket.socket() as s:
            s.settimeout(1)
            if s.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('one trial endpoint still active')
    with filename.open('x') as f:json.dump(summary,f,sort_keys=True,indent=2)
    print(json.dumps(summary,sort_keys=True),flush=True)


if __name__=='__main__':main()
