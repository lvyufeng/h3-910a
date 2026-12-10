"""Launch only the fixed C32 private run with a fresh, controller-verified lease.

Uses no payload file, model I/O, installations, or compiler on the controller.
All writes on ts-58 are confined to a fresh 0700 run directory. An uncertain
script/SSH exit is never retried: inspect the original markers and receipt.
"""
import datetime as dt
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys

RUN = 'e2e20261210c32'
REMOTE = '/home/h3-convrot-i8-' + RUN
CV = Path(__file__).resolve().parent.parent
SOURCES = ('bench_packed_qkv.py packed_epilogue.py run_ckquant.py ck_activation_contract.py '
           'ck_epilogue_contract.py ck_projection_model.py run_real_qkv.py real_qkv.py '
           'real_qkv_inputs.py run_qkv_slab.py run_i8_micro.py qkv_i8_slab.py qkv_i8_fixture.py').split()
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'ts-58']
REPO = 'lvyufeng/h3-910a'; URL = 'https://github.com/'+REPO+'/issues/30#issuecomment-7576802556'

def lease():
    value=json.loads((Path.home()/'.local/share/ts-fleet-bridge/leases.json').read_bytes())['ts-58']
    now=dt.datetime.now(dt.timezone.utc); a,b=map(dt.datetime.fromisoformat,[value['claimed_at'],value['expires_at']]); assert value['note']=='#30:'+RUN and value['pool']=='dormant' and value['host']=='ts-58' and b-a==dt.timedelta(minutes=40) and a<=now<b-dt.timedelta(minutes=8)
    return value

def main():
    assert sys.argv[1:]==['--stage-and-launch-once']; first=lease()
    project=json.loads(sp.check_output(['gh','issue','view','30','--repo',REPO,'--json','projectItems,state,assignees']))
    assert project['state']=='OPEN' and any(i['title']=='MiniMax-H3 910A 原模型优化' and i['status']['name']=='In Progress' for i in project['projectItems']) and any(a['login']=='lvyufeng' for a in project['assignees']); assert sp.check_output(['gh','api',f'repos/{REPO}/issues/comments/7576802556','--jq','.html_url']).decode().strip()==URL
    files=[(CV/'e2e' if n=='bench_packed_qkv.py' else CV)/n for n in SOURCES]; pins={f.name:sha256(f.read_bytes()).hexdigest() for f in files}
    sp.run(SSH+[f'set -eu; test "$(hostname)" = ascend58; umask 077; mkdir -m 700 {REMOTE}'],check=True,timeout=30)
    sp.run(['scp','-q','-o','BatchMode=yes',*map(str,files),'ts-58:'+REMOTE+'/'],check=True,timeout=40)
    clock_program="import pathlib,time; print(pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip(),time.clock_gettime_ns(time.CLOCK_BOOTTIME))"
    r=sp.check_output(SSH+[f'cd {REMOTE} && chmod 600 -- *.py && /home/h3-variants-21-cpython-20261130/venv/bin/python -I -B -c "{clock_program}"'],timeout=20).decode().split(); boot,nano=r; assert re.fullmatch(r'[0-9a-f-]{36}',boot)
    assert lease()==first; gate=dict(scope='convrot_ts58_card0_packed_qkv_epilogue',run_id=RUN,start_comment=URL,project_in_progress_verified=True,lease=first,sources=pins,clock=dict(controller_verified_at=dt.datetime.now(dt.timezone.utc).isoformat(),target_boot_id=boot,target_boottime_ns=int(nano)),cann_env_sha256='bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12',bridge_sha256='bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043')
    cmd=f'set -eu; umask 077; set -C; cd {REMOTE}; cat > execution-gate.json; exec timeout -k 10 300 /usr/bin/python3 -s -B ./bench_packed_qkv.py --one-attempt --repeat-m1024'
    res=sp.run(SSH+[cmd],input=json.dumps(gate).encode(),timeout=335); return res.returncode
if __name__=='__main__':sys.exit(main())
