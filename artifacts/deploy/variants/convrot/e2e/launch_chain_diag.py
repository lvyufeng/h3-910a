"""Fresh one-shot control for C43/C44/C45 on the named C43 40-minute lease.

Only explicitly listed source files go out, bounded receipt JSON comes back.
No local compiler, weight/activation transport, replay, or use of the TP service.
"""
from __future__ import annotations

from datetime import datetime,timedelta,timezone
from hashlib import sha256
import io,json,re,subprocess as sp,sys,tarfile
from pathlib import Path

CV=Path(__file__).resolve().parent.parent
REPO='lvyufeng/h3-910a'; HOST='ts-58'; PREFIX='/home/h3-convrot-i8-e2e20261210'; LNOTE='#30:e2e20261210c43'; BASEURL='https://github.com/'+REPO+'/issues/30#issuecomment-'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12',HOST]
BASE=['e2e/real_block_c39.py','e2e/layer_staging.py','e2e/block_projections.py','e2e/activation_lane.py','e2e/activation910a.py','e2e/static_weight_pack.py','real_qkv.py','real_qkv_inputs.py','qkv_i8_slab.py','run_i8_micro.py','fa910a.py']
CORE=BASE[2:-1]
CASES={'c43':('chain_c43.py','convrot_ts58_card0_chain50','7578324941',600,730,BASE+['e2e/chain_c43.py']),
       'c44':('dit_io.py','convrot_ts58_card0_dit_io','7578324941',300,420,CORE+['e2e/dit_io.py','e2e/lease_guard.py']),
       'c49':('condition_c49.py','convrot_ts58_card0_verified_pair','7578921632',300,420,CORE+['e2e/dit_io.py','e2e/lease_guard.py','e2e/condition_c49.py','e2e/_lzma.py','e2e/conditioning.py','e2e/packed_fl2va.py']),
       'c48':('immutable_c48.py','convrot_ts58_card0_immutable_transients','7578789188',600,730,BASE+['e2e/chain_c43.py','e2e/host_pack_cache.py','e2e/lease_guard.py','e2e/cached_c46.py','e2e/immutable_pack_cache.py','e2e/immutable_c48.py']),
       'c47':('condition_c47.py','convrot_ts58_card0_conditioning','7578696187',300,420,['e2e/lease_guard.py','run_i8_micro.py','e2e/_lzma.py','e2e/condition_c47.py','e2e/conditioning.py']),
       'c46':('cached_c46.py','convrot_ts58_card0_cached_transients','7578593244',600,730,BASE+['e2e/chain_c43.py','e2e/host_pack_cache.py','e2e/lease_guard.py','e2e/cached_c46.py']),
       'c45':('coupled_c45.py','convrot_ts58_card0_coupled_forward','7578526030',600,730,BASE+['e2e/chain_c43.py','e2e/dit_io.py','e2e/lease_guard.py','e2e/coupled_c45.py'])}

def need(v,s):
    if not v:raise ValueError(s)

def lease(margin):
    l=json.loads((Path.home()/'.local/share/ts-fleet-bridge/leases.json').read_bytes())[HOST]
    now=datetime.now(timezone.utc); a,b=map(datetime.fromisoformat,[l['claimed_at'],l['expires_at']]);need((l['host'],l['note'],l['pool'])==(HOST,LNOTE,'dormant') and b-a==timedelta(minutes=40) and a<=now<b-timedelta(seconds=margin),'unknown/expired/insufficient lease');return l

def main():
    key,=sys.argv[1:];entry,scope,comment,seconds,margin,names=CASES[key];url=BASEURL+comment;run='e2e20261210'+key;root=PREFIX+key;l=lease(margin+40)
    need(sp.check_output(['gh','api','repos/'+REPO+'/issues/comments/'+comment,'--jq','.html_url']).decode().strip()==url,'wrong registration')
    status=json.loads(sp.check_output(['gh','issue','view','30','--repo',REPO,'--json','state,assignees,projectItems']));need(status['state']=='OPEN' and any(p['status']['name']=='In Progress' and p['title']=='MiniMax-H3 910A 原模型优化' for p in status['projectItems']) and any(p['login']=='lvyufeng' for p in status['assignees']),'GitHub issue not admitted')
    payload=io.BytesIO();sources={}
    with tarfile.open(fileobj=payload,mode='w') as tf:
        for name in names:
            p=CV/name;need(not p.is_symlink() and p.resolve()==p and p.is_file() and p.suffix=='.py' and p.name not in sources,'source identity');data=p.read_bytes();need(0<len(data)<=131072,'source cap');sources[p.name]=sha256(data).hexdigest();f=tarfile.TarInfo(p.name);f.size=len(data);f.mode=0o600;tf.addfile(f,io.BytesIO(data))
    sp.run(SSH+[f'set -eu; test "$(hostname)" = ascend58; umask 077; mkdir -m 700 {root}; cd {root}; tar --keep-old-files -xf -'],input=payload.getvalue(),check=True,timeout=90)
    py='/home/h3-variants-21-cpython-20261130/venv/bin/python';cy="import pathlib,time;print(pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip(),time.clock_gettime_ns(time.CLOCK_BOOTTIME))";hashes=''.join(f'{h}  {n}\n' for n,h in sources.items()).encode();utc=datetime.now(timezone.utc)
    clock=sp.check_output(SSH+[f'cd {root} && test "$(pwd -P)" = {root} && sha256sum --status -c - && {py} -I -B -c "{cy}"'],input=hashes,timeout=22).decode().split();boot,ns=clock;need(re.fullmatch('[0-9a-f-]{36}',boot) and lease(margin+15)==l,'handoff')
    gate=dict(scope=scope,run_id=run,start_comment=url,lease=l,project_in_progress_verified=True,sources=sources,clock=dict(controller_verified_at=utc.isoformat(),target_boot_id=boot,target_boottime_ns=int(ns)),cann_env_sha256='bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12',bridge_sha256='bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043')
    cmd=f'''set -eu; umask 077; set -C; cd {root}; cat > execution-gate.json; mkdir -m 700 home tmp cache cann log extensions; printf '%s\\n' {run} > launcher-started
exec env -i PATH=/usr/bin:/bin LC_ALL=C HOME={root}/home TMPDIR={root}/tmp XDG_CACHE_HOME={root}/cache ASCEND_CACHE_PATH={root}/cann ASCEND_WORK_PATH={root}/cann ASCEND_PROCESS_LOG_PATH={root}/log TORCH_EXTENSIONS_DIR={root}/extensions HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1 ASCEND_RT_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TBE_PARALLEL_COMPILER=1 timeout -k 10 {seconds} /bin/bash --noprofile --norc -c 'set -eo pipefail; sdk=/usr/local/Ascend/cann-9.2.0;rt=/home/h3-variants-437-copied-runtime;source "$sdk/set_env.sh";unset LD_PRELOAD ASCEND_CUSTOM_OPP_PATH ASCEND_VISIBLE_DEVICES;export ASCEND_RT_VISIBLE_DEVICES=0 PATH="{py.rsplit('/',1)[0]}:$PATH" PYTHONPATH="$rt/site:$sdk/python/site-packages:$rt/compiler:$rt/fa${{PYTHONPATH:+:$PYTHONPATH}}";exec {py} -s -B {entry} --diagnostic' >log/native.log 2>&1'''
    rc=sp.run(SSH+[cmd],input=json.dumps(gate).encode(),timeout=seconds+50).returncode
    raw=sp.check_output(SSH+[f'cd {root}; test -f receipt.json && test ! -L receipt.json && test "$(stat -c %s receipt.json)" -lt 262144 && /bin/cat receipt.json'],timeout=25);r=json.loads(raw);need(r['run_id']==run,'receipt id'); dest=CV/'e2e'/('ts58_'+key+'_20261210.json');
    with dest.open('x') as f:json.dump(r,f,allow_nan=False,sort_keys=True,indent=2);f.write('\n')
    print(json.dumps({'run':run,'rc':rc,'completed':r.get('completed'),'phase':r.get('phase'),'error':r.get('error')}));return rc
if __name__=='__main__':sys.exit(main())
