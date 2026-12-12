"""One-shot P194A driver. Uses no ts-58 state, deploys one small file only."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
SRC = 'p194a_qk.py'
EXPECTED = '651ce8ab60467fe2bf17aa40f215d2d32e6a12f4762a49c1a0b8248959119a4d'
SSH = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','ts-194']
RUN = 'p194a20261212'
ROOT = '/home/h3-convrot-i8-' + RUN
PY = '/usr/local/python/python375/bin/python3'
CANN = 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'
REPO = 'lvyufeng/h3-910a'
DEST = HERE / 'ts194_p194a_20261212.json'


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def lease():
    src = Path.home()/'.local/share/ts-fleet-bridge/leases.json'
    rec = json.loads(src.read_bytes())['ts-194']
    a,b = [datetime.fromisoformat(rec[k]) for k in ('claimed_at','expires_at')]
    need((rec['host'],rec['pool'],rec['note']) == ('ts-194','dormant','#30:'+RUN) and
         b-a == timedelta(minutes=40) and a <= datetime.now(timezone.utc) < b-timedelta(seconds=490), 'lease')
    return rec


def remote(command, data=b'', timeout=25):
    cmd = 'set -eu; umask 077; set -C; test "$(hostname)" = ascend194; ' + command
    return sp.check_output(SSH+[cmd],input=data, timeout=timeout)


def launch(comment):
    source = (HERE/SRC).read_bytes()
    need(not DEST.exists() and len(source) < 32768 and hashlib.sha256(source).hexdigest()==EXPECTED, 'source or existing receipt')
    binding = lease()
    need(comment.isdigit() and len(comment)==10,'comment id')
    issue = json.loads(sp.check_output(['gh','issue','view','30','--repo',REPO,'--json','state,assignees,projectItems'],timeout=20))
    need(issue['state']=='OPEN' and any(p['login']=='lvyufeng' for p in issue['assignees']) and
         any(p['title']=='MiniMax-H3 910A 原模型优化' and p['status']['name']=='In Progress' for p in issue['projectItems']),'project')
    info = json.loads(sp.check_output(['gh','api','repos/'+REPO+'/issues/comments/'+comment],timeout=20))
    need(info['html_url']=='https://github.com/'+REPO+'/issues/30#issuecomment-'+comment and info['user']['login']=='lvyufeng'
         and all(k in info['body'] for k in (RUN,EXPECTED,CANN,hashlib.sha256(Path(__file__).read_bytes()).hexdigest())), 'registration')
    target = f'cd {ROOT}; test "$(pwd -P)" = {ROOT}; '
    remote(f'mkdir -m 700 {ROOT}; '+target+f'mkdir -m 700 home log tmp cache; /usr/bin/tee {SRC} >/dev/null; test "$(sha256sum {SRC} | cut -d" " -f1)" = {EXPECTED}',source)
    # The host wall clock differs from the controller. Only subtract boot-relative times on the same host.
    stamp = datetime.now(timezone.utc).isoformat()
    clock = 'import time,pathlib;print(pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip(),time.clock_gettime(time.CLOCK_BOOTTIME))'
    boot,seconds = remote(target+PY+' -B -I -S -c '+shlex.quote(clock)).decode().split()
    need(lease()==binding, 'lost lease')
    gate = dict(run_id=RUN,comment=comment,lease=binding,verified_at=stamp,boot_id=boot,boot_s=float(seconds),
                source=EXPECTED,project_ok=True)
    raw = json.dumps(gate,sort_keys=True).encode()
    body = f'''set -eo pipefail; sdk=/usr/local/Ascend/cann-9.2.0
    test "$(sha256sum "$sdk/set_env.sh" | cut -d" " -f1)" = {CANN}
    source "$sdk/set_env.sh"
    unset LD_PRELOAD ASCEND_CUSTOM_OPP_PATH ASCEND_VISIBLE_DEVICES
    export ASCEND_RT_VISIBLE_DEVICES=0 PATH=/usr/local/python/python375/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/bin:$PATH
    exec {PY} -s -B {SRC}'''
    command = target+f'''test ! -e started; test ! -e receipt.json; /usr/bin/tee gate.json >/dev/null
    printf '%s' {RUN} >started; ulimit -c 0
    exec env -i HOME={ROOT}/home PATH=/usr/local/python/python375/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/bin TMPDIR={ROOT}/tmp XDG_CACHE_HOME={ROOT}/cache ASCEND_CACHE_PATH={ROOT}/cache ASCEND_WORK_PATH={ROOT}/cache ASCEND_PROCESS_LOG_PATH={ROOT}/log PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0 /usr/bin/timeout -k 10 300 /bin/bash --noprofile --norc -c {shlex.quote(body)} >log/attempt.log 2>&1'''
    try:
        remote(command,raw,340)
        code = 0
    except sp.CalledProcessError as exc:
        code = exc.returncode
        print('launcher exit',code,'; receipt reconciliation only',flush=True)
    need(lease()==binding,'lease changed')
    read = 'import pathlib,sys;p=pathlib.Path("receipt.json");assert p.is_file() and not p.is_symlink() and 0<p.stat().st_size<32768;sys.stdout.buffer.write(p.read_bytes())'
    payload = remote(target+PY+' -B -I -S -c '+shlex.quote(read))
    r = json.loads(payload)
    need((r['run_id'],r['source'],r['gate_sha256'])==(RUN,EXPECTED,hashlib.sha256(raw).hexdigest()),'wrong receipt')
    with DEST.open('xb') as f:
        f.write(payload)
    print(json.dumps({k:r.get(k) for k in ('completed','phase','error','soc','visible','median_s','wall_s','submits','cleanup_errors')}))
    return code


if __name__=='__main__':
    sys.exit(launch(*sys.argv[1:]))
