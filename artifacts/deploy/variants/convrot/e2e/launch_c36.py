"""Controller for one registered C36 private device attempt. Never replays.
This sends only the named source files and an admission record. Inputs, traces
and compiler output stay on the leased machine. No local build or model load.
"""
import datetime as dt
import json
import os
from hashlib import sha256
from pathlib import Path
import re
import subprocess as sp
import sys

RUN='e2e20261210c36'
REMOTE='/home/h3-convrot-i8-'+RUN
CV=Path(__file__).resolve().parent.parent
E2E='bench_fused_c36 run_resident_qkv activation_lane activation910a bench_packed_qkv static_weight_pack tik_qkv_epilogue'.split()
BASE='run_i8_micro real_qkv real_qkv_inputs qkv_i8_slab packed_epilogue'.split()
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','ts-58']
REPO='lvyufeng/h3-910a'; URL='https://github.com/'+REPO+'/issues/30#issuecomment-7577572560'

def lease():
    l=json.loads((Path.home()/'.local/share/ts-fleet-bridge/leases.json').read_bytes())['ts-58']; now=dt.datetime.now(dt.timezone.utc)
    a,b=[dt.datetime.fromisoformat(l[k]) for k in ('claimed_at','expires_at')]
    if (l['host'],l['pool'],l['note'])!=('ts-58','dormant','#30:'+RUN) or not (b-a==dt.timedelta(minutes=40) and a<=now<b-dt.timedelta(minutes=8)): raise ValueError('inactive or insufficient lease')
    return l

def launch():
    resume = sys.argv[1:]==['--finish-verified-partial-stage']
    if not resume and sys.argv[1:]!=['--stage-and-launch-once']:raise ValueError('explicit one-attempt mode required')
    l=lease(); info=json.loads(sp.check_output(['gh','issue','view','30','--repo',REPO,'--json','state,projectItems,assignees'])); assert info['state']=='OPEN' and any(x['login']=='lvyufeng' for x in info['assignees']) and any(x['title']=='MiniMax-H3 910A 原模型优化' and x['status']['name']=='In Progress' for x in info['projectItems'])
    assert sp.check_output(['gh','api','repos/'+REPO+'/issues/comments/7577572560','--jq','.html_url']).decode().strip()==URL
    files=[CV/'e2e'/(n+'.py') for n in E2E]+[CV/(n+'.py') for n in BASE]; pins={p.name:sha256(p.read_bytes()).hexdigest() for p in files}
    if not resume:
        sp.run(SSH+[f'set -eu; test "$(hostname)" = ascend58; umask 077; mkdir -m 700 {REMOTE}'],check=True,timeout=25)
    # Only complete a partial upload with an identical prefix of the very same
    # sources and no launch state; unknown entries or symlinks fail closed.
    probe="""import os,json,hashlib,stat; from pathlib import Path; root=Path.cwd(); assert root.resolve()==root and root.stat().st_uid==os.geteuid() and stat.S_IMODE(root.stat().st_mode)==448; entries=list(root.iterdir()); assert all(p.suffix=='.py' and not p.is_symlink() and p.is_file() and p.stat().st_nlink==1 and p.stat().st_uid==os.geteuid() and p.stat().st_size<=131072 for p in entries); print(json.dumps({p.name:[p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()] for p in entries}))"""
    meta=json.loads(sp.check_output(SSH+[f'cd {REMOTE} && /usr/bin/python3 -'],input=probe.encode(),timeout=20))
    if not set(meta)<=set(pins) or (meta and not resume): raise ValueError('unexpected entries in private root')
    missing=[]
    for p in files:
        if p.name not in meta: missing.append(p);continue
        size,old=meta[p.name];raw=p.read_bytes()
        if size>len(raw) or sha256(raw[:size]).hexdigest()!=old:raise ValueError('previous partial does not match')
        if size<len(raw):missing.append(p)
    if missing: sp.run(['scp','-q','-o','BatchMode=yes',*map(str,missing),'ts-58:'+REMOTE+'/'],check=True,timeout=120)
    py='/home/h3-variants-21-cpython-20261130/venv/bin/python'; clk="import pathlib,time; print(pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip(),time.clock_gettime_ns(time.CLOCK_BOOTTIME))"
    boot,t=sp.check_output(SSH+[f'cd {REMOTE} && chmod 600 -- *.py && {py} -I -B -c "{clk}"'],timeout=20).decode().split(); assert re.fullmatch(r'[a-f0-9-]{36}',boot) and lease()==l
    gate=dict(scope='convrot_ts58_card0_fused_qkv_epilogue',run_id=RUN,start_comment=URL,project_in_progress_verified=True,lease=l,clock=dict(controller_verified_at=dt.datetime.now(dt.timezone.utc).isoformat(),target_boot_id=boot,target_boottime_ns=int(t)),sources=pins,cann_env_sha256='bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12',bridge_sha256='bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043')
    cmd=f'''set -eu; set -C; umask 077; cd {REMOTE}; cat > execution-gate.json; mkdir -m 700 home tmp cache cann log extensions; printf '%s\\n' {RUN} > launcher-started;
exec env -i PATH=/usr/bin:/bin LC_ALL=C HOME={REMOTE}/home TMPDIR={REMOTE}/tmp XDG_CACHE_HOME={REMOTE}/cache ASCEND_CACHE_PATH={REMOTE}/cann ASCEND_WORK_PATH={REMOTE}/cann ASCEND_PROCESS_LOG_PATH={REMOTE}/log TORCH_EXTENSIONS_DIR={REMOTE}/extensions HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1 ASCEND_RT_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TBE_PARALLEL_COMPILER=1 timeout -k 10 300 /bin/bash --noprofile --norc -c 'set -eo pipefail; sdk=/usr/local/Ascend/cann-9.2.0; rt=/home/h3-variants-437-copied-runtime; source "$sdk/set_env.sh"; unset LD_PRELOAD ASCEND_VISIBLE_DEVICES ASCEND_CUSTOM_OPP_PATH; export ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH="$rt/site:$sdk/python/site-packages:$rt/compiler${{PYTHONPATH:+:$PYTHONPATH}}" PATH="{py.rsplit('/',1)[0]}:$PATH"; exec {py} -s -B bench_fused_c36.py --one-attempt' > log/native.log 2>&1'''
    rc=sp.run(SSH+[cmd],input=json.dumps(gate).encode(),timeout=335).returncode
    return rc
if __name__=='__main__':sys.exit(launch())
