#!/usr/bin/env python3
"""Stop only a reconciled R324 experiment, preserving outputs and evidence.

This program does GET, never POST. Pika is stopped only after BOTH saved job
IDs are terminal and the first media audit is retained; Singularity waits for
its original audio/video audit (or a genuine terminal failure). A launcher must
hold the exact host's live lease and use this only after writing receipts.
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
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler

CASES={
    'ascend58':('/home','pika-rows-run','pika-rows-control',28483,
                 [('pika-rows-run','smoke-receipt.json','video_gen_69f9e95b062b4867a2df9c0c85388c4b'),
                  ('pika-warm','smoke-receipt.json','video_gen_d2e56f3989f549dbbfd205544ba0f2ac')]),
    'ascend88':('/data2','singularity-cache-run','singularity-control',28481,
                 [('singularity-cache-run','singularity-smoke-receipt.json','video_gen_7a4243afcc1642ac84dc4845577ec112')]),
}
TERMINAL={'completed','failed','cancelled','expired'}


def private(p):
    if p.resolve()!=p or not p.is_dir() or p.stat().st_uid!=os.getuid() or p.stat().st_mode&0o077:
        raise ValueError('wrong owner-private root')


def active(root):
    owned=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:a=p.read_bytes(); d=Path(os.readlink(p.parent/'cwd'))
        except OSError:continue
        if a and (d==root or root in d.parents) and any(k in a for k in (b'vllm',b'torch',b'python',b'compile',b'resource_tracker')):
            owned.append(int(p.parent.name))
    return owned


def job_json(port,j):
    try:
        with build_opener(ProxyHandler({})).open(f'http://127.0.0.1:{port}/v1/videos/{j}',timeout=8) as f:return json.load(f)
    except HTTPError as e:
        with e:return json.load(e)


def stop(h,*,allow_terminal_no_signal=False):
    b,r,c,port,docs=CASES[h]; b=Path(b); r=b/f'h3-variants-324-{r}'; c=b/f'h3-variants-324-{c}'; private(r);private(c)
    os.umask(0o077); result=[]
    for folder,receipt,j in docs:
        q=b/f'h3-variants-324-{folder}'; private(q); p=q/receipt; raw=p.read_bytes(); a=json.loads(raw); state=job_json(port,j)
        if (a['job_id'],state['id'],a['ended']['status'])!=(j,j,state['status']) or state['status'] not in TERMINAL:
            raise ValueError('only original terminal jobs may trigger cleanup')
        result.append({'id':j,'status':state['status'],'receipt_sha256':hashlib.sha256(raw).hexdigest(),
                       'server_s':state.get('inference_time_s'),'reported_peak_memory_mb':state.get('peak_memory_mb'),
                       'stage_durations':state.get('stage_durations')})
    audit=r/'av-audit-r324.json'
    if result[0]['status']=='completed' and not audit.is_file() and not allow_terminal_no_signal:
        raise ValueError('wait for original complete signal and steps audit')
    if h=='ascend58' and result[-1]['status']=='completed' and not (b/'h3-variants-324-pika-warm/warm-comparison-r324.json').is_file() and not allow_terminal_no_signal:
        raise ValueError('wait for original scoped warm comparison')
    out=c/'cleanup-r324.json'
    if out.exists() or out.is_symlink():raise FileExistsError(out)
    killed=len(active(r))
    for sig in (signal.SIGTERM,signal.SIGKILL):
        for p in active(r):
            try:os.kill(p,sig)
            except ProcessLookupError:pass
        for _ in range(24):
            if not active(r):break
            time.sleep(.25)
    if active(r):raise RuntimeError('private processes remain')
    sockets=Path('/proc/net/unix').read_bytes(); n=0
    for q in (r/'tmp').rglob('*'):
        if q.is_socket() and q.resolve()==q and q.stat().st_uid==os.getuid() and os.fsencode(q) not in sockets:
            q.unlink();n+=1
    with socket.socket() as s:
        s.settimeout(1)
        if s.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('private port remains active')
    data={'scope':'only_actual_terminal_R324_experiment_shutdown','host':h,'jobs':result,'processes_cleaned':killed,'stale_sockets':n,
          'first_av_audited':audit.is_file(),'allow_terminal_no_signal':allow_terminal_no_signal}
    with out.open('x') as f:json.dump(data,f,sort_keys=True,indent=2)
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--allow-terminal-no-signal',action='store_true'); a=p.parse_args()
    h=socket.gethostname()
    if h not in CASES:p.error('exact originally leased hosts only')
    print(json.dumps(stop(h,allow_terminal_no_signal=a.allow_terminal_no_signal),sort_keys=True),flush=True)

if __name__=='__main__':main()
