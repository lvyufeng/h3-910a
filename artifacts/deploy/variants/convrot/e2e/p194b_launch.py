"""P194B single-use controller, bound to the exact three audited worker files.

Only a small immutable source bundle goes out; only scalar evidence comes back.
Never rerun a lost launch. Uses the same host-only SSH helper as P194A, NOT
its worker, lease, directory, or the ts-58 execution gate.
"""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shlex
import subprocess as sp
import sys
import tarfile

if __package__:
    from . import p194a_launch as prior
else:
    import p194a_launch as prior

HERE = Path(__file__).resolve().parent
RUN = 'p194b20261212'
ROOT = '/home/h3-convrot-i8-' + RUN
WORKER = 'p194b_bounds.py'
OUT = HERE/'ts194_p194b_20261212.json'
FIXTURES = '42cc40956da927d7b14174375cc4299986d9ec827aa1272d2e07ffb31a42916c'
SOURCES = {WORKER:'653e732daa8d1d4a1cc78ad4ee107148132fab85b222f08f66f59184524539aa',
           'p194a_qk.py':'651ce8ab60467fe2bf17aa40f215d2d32e6a12f4762a49c1a0b8248959119a4d',
           'c124_abs_envelope.py':'aff8fed7bf61ca47ec2ee2d9d68c602d81068c68ce9434b8834fd136870bdd3b'}
CONTROLLER = '00bfa35275deb6905cbee99708285c249096bbcee4bd2811c0304da0cc24da4d'
PY = prior.PY
need = prior.need


def live():
    l = json.loads((Path.home()/'.local/share/ts-fleet-bridge/leases.json').read_bytes())['ts-194']
    a,b = (datetime.fromisoformat(l[k]) for k in ('claimed_at','expires_at'))
    need((l['host'],l['note'],l['pool'])==('ts-194','#30:'+RUN,'dormant') and b-a==timedelta(minutes=40)
         and a<=datetime.now(timezone.utc)<b-timedelta(seconds=510),'wrong claim or insufficient time')
    return l


def pack():
    need(sha256((HERE/'p194a_launch.py').read_bytes()).hexdigest()==CONTROLLER,'transport changed')
    buf = BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as tar:
        for name,h in SOURCES.items():
            p = HERE/name
            need(p.resolve()==p and 0<p.stat().st_size<=32768,'source location')
            data=p.read_bytes(); need(sha256(data).hexdigest()==h,'source changed: '+name)
            item=tarfile.TarInfo(name); item.size=len(data); item.mode=0o600
            tar.addfile(item,BytesIO(data))
    return buf.getvalue()


def registration(comment):
    need(len(comment)==10 and comment.isdigit() and comment not in ('7647752259','7647933339'),'invalid registration')
    i=json.loads(sp.check_output(['gh','issue','view','30','--repo',prior.REPO,'--json','state,assignees,projectItems'],timeout=20))
    need(i['state']=='OPEN' and any(a['login']=='lvyufeng' for a in i['assignees']) and
         any(p['title']=='MiniMax-H3 910A 原模型优化' and p['status']['name']=='In Progress' for p in i['projectItems']),'issue state')
    c=json.loads(sp.check_output(['gh','api','repos/'+prior.REPO+'/issues/comments/'+comment],timeout=20))
    pins=(RUN,prior.CANN,CONTROLLER,sha256(Path(__file__).read_bytes()).hexdigest(),FIXTURES,*SOURCES.values())
    need(c['html_url']=='https://github.com/'+prior.REPO+'/issues/30#issuecomment-'+comment and
         c['user']['login']=='lvyufeng' and all(v in c['body'] for v in pins),'missing pins')


def launch(comment):
    need(not OUT.exists(),'receipt exists'); bundle=pack(); registration(comment); lease=live()
    remote=prior.remote
    target=f'cd {ROOT}; test "$(pwd -P)" = {ROOT}; '
    remote(f'mkdir -m 700 {ROOT}; '+target+'mkdir -m 700 home log tmp cache; tar -xz --keep-old-files -f -',bundle)
    clock = 'import time,pathlib;print(pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip(),time.clock_gettime(time.CLOCK_BOOTTIME))'
    stamp=datetime.now(timezone.utc).isoformat()
    boot,seconds=remote(target+'sha256sum --status -c -; '+PY+' -B -I -S -c '+shlex.quote(clock),
                        ''.join(f'{h}  {n}\n' for n,h in SOURCES.items()).encode()).decode().split()
    need(live()==lease,'lease replaced')
    gate=dict(run_id=RUN,lease=lease,boot_id=boot,boot_s=float(seconds),verified_at=stamp,comment=comment,
              project_ok=True,sources=SOURCES,fixtures=FIXTURES)
    raw=json.dumps(gate,sort_keys=True).encode()
    body=f'''set -eo pipefail; sdk=/usr/local/Ascend/cann-9.2.0
    test "$(sha256sum "$sdk/set_env.sh" | cut -d" " -f1)" = {prior.CANN}
    source "$sdk/set_env.sh"
    unset LD_PRELOAD ASCEND_CUSTOM_OPP_PATH ASCEND_VISIBLE_DEVICES
    export ASCEND_RT_VISIBLE_DEVICES=0 PATH=/usr/local/python/python375/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/bin:$PATH
    exec {PY} -s -B {WORKER}'''
    command=target+f'''test ! -e started; test ! -e receipt.json; /usr/bin/tee gate.json >/dev/null
    printf '%s' {RUN} >started; ulimit -c 0
    exec env -i HOME={ROOT}/home PATH=/usr/local/python/python375/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/bin TMPDIR={ROOT}/tmp XDG_CACHE_HOME={ROOT}/cache ASCEND_CACHE_PATH={ROOT}/cache ASCEND_WORK_PATH={ROOT}/cache ASCEND_PROCESS_LOG_PATH={ROOT}/log PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0 /usr/bin/timeout -k 10 300 /bin/bash --noprofile --norc -c {shlex.quote(body)} >log/attempt.log 2>&1'''
    try:
        remote(command,raw,340);code=0
    except sp.CalledProcessError as exc:
        code=exc.returncode;print('launcher exit',code,'; receipt check only',flush=True)
    need(live()==lease,'lost lease')
    read='import pathlib,sys;p=pathlib.Path("receipt.json");assert p.is_file() and not p.is_symlink() and 0<p.stat().st_size<32768;sys.stdout.buffer.write(p.read_bytes())'
    payload=remote(target+PY+' -B -I -S -c '+shlex.quote(read))
    r=json.loads(payload)
    need((r['host'],r['run_id'],r['sources'],r['gate_sha256'],r['fixtures'],r['comment'])==
         ('ts-194',RUN,SOURCES,sha256(raw).hexdigest(),FIXTURES,comment),'unbound receipt')
    with OUT.open('xb') as f:
        f.write(payload)
    print(json.dumps({k:r.get(k) for k in ('completed','phase','leg','error','median_s','submits','wall_s','cleanup_errors')}))
    return code or int(r['completed'] is not True)


if __name__=='__main__':
    sys.exit(launch(*sys.argv[1:]))
