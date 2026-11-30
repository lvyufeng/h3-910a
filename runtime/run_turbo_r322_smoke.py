#!/usr/bin/env python3
"""Gate one isolated Turbo smoke on verified worker startup, or reconcile by ID.

Local-only operator wrapper: no weight/media relay. It checks the exact host,
private launch root, alias, all eight manager/worker ranks, and dedicated port.
No POST occurs if readiness or pre-POST inputs fail. The smoke helper keeps the
attempt and original job ID; retry only a read after an uncertain reply.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from urllib import error, request

PROFILES = {
    'ascend88': ('/data2', 28472, 8, 'minimax-h3-turbo-fl2va-8-v12'),
    'ascend58': ('/home', 28473, 4, 'minimax-h3-turbo-fl2va-4-v10'),
}
PROMPT = ('A steady close-up of a bright blue ceramic mug on a sunlit wooden table. '
          'A hand places a small silver spoon next to the mug, making a gentle metallic clink. '
          'Quiet room ambience, natural light, no text or music.')


def startup_state(log):
    ranks = set(map(int, re.findall(r'Worker (\d+): Initialization complete\.', log)))
    adapter = set(map(int, re.findall(r'h3_dynamic_adapter_verified rank=(\d+)', log)))
    fatal = any(x in log for x in ('Stage initialization failed', 'Orchestrator initialization failed',
                                    'Server startup failed', 'Engine core initialization failed'))
    return ranks, adapter, fatal


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', choices=PROFILES, required=True)
    p.add_argument('--adapter', type=Path, required=True)
    p.add_argument('--vae-retry', action='store_true', help='use a new endpoint and run only after the prior job failed terminally')
    p.add_argument('--wait-id', help='Resume by GET only; no second submission')
    p.add_argument('--startup-timeout',type=int,default=1250)
    p.add_argument('--job-timeout',type=int,default=3700)
    a=p.parse_args()
    if sys.platform!='linux' or socket.gethostname()!=a.host:
        p.error('use only the named authorized leased Linux host')
    root_s,port,steps,alias=PROFILES[a.host]; root=Path(root_s)
    control=root/'h3-variants-322-control'; run=root/f'h3-variants-322-turbo{steps}'
    if a.vae_retry:
        receipt=json.loads((run/'smoke-receipt.json').read_text())
        if (receipt.get('model')!=alias or receipt.get('ended',{}).get('status')!='failed'
                or 'NanToNum' not in receipt['ended']['error']['message']):
            p.error('new VAE-fix run requires the exact terminal prior failure')
        control=root/'h3-variants-322-vae-control'; run=root/f'h3-variants-322-vae-turbo{steps}'
        port+=2
    logpath=control/f'turbo{steps}.log'; smoke=control/'runtime/smoke_h3_variant.py'
    if (not 10<=a.startup_timeout<=1800 or not 30<=a.job_timeout<=5100 or not smoke.is_file()
            or a.adapter.resolve()!=a.adapter or root not in a.adapter.parents):
        p.error('wrong private CLI, adapter or time budget')
    url=f'http://127.0.0.1:{port}/v1/models'
    opener=request.build_opener(request.ProxyHandler({}))
    until=time.monotonic()+a.startup_timeout; prev=None
    while True:
        if time.monotonic()>=until:
            raise SystemExit('startup deadline; no POST was sent by this invocation')
        ranks,seen,fatal=startup_state(logpath.read_text(errors='replace') if logpath.is_file() else '')
        if fatal and not a.wait_id:
            raise SystemExit('the original private runtime startup failed; no POST was sent')
        state=(tuple(sorted(ranks)),tuple(sorted(seen)))
        if state!=prev:
            print(json.dumps({'worker_ranks':state[0],'verified_adapter_ranks':state[1],'profile':alias}),flush=True)
            prev=state
        if ranks==seen==set(range(8)) and a.adapter.is_file() and run.is_dir():
            try:
                with opener.open(url,timeout=5) as reply:
                    got=[m['id'] for m in json.load(reply)['data']]
                    if got!=[alias]:raise ValueError('other endpoint identity; no POST was sent')
                break
            except (error.URLError,TimeoutError,ConnectionError):
                pass
        time.sleep(12)
    cmd=[sys.executable,'-s','-B','-u',str(smoke),'--expect-host',a.host,'--port',str(port),'--out-root',str(run),
         '--model',alias,'--adapter',str(a.adapter),'--size','864x480','--seconds','5','--seed','321','--timeout',str(a.job_timeout),
         '--prompt',PROMPT]
    if a.wait_id:cmd+=['--wait-id',a.wait_id]
    return subprocess.call(cmd)


if __name__=='__main__':sys.exit(main())
