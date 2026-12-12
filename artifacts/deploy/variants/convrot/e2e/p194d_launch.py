"""P194D one-shot controller; no model or access to the original target.

Reuse the same audited P194B live lease, transport and GitHub checks with
private globals. No mutation of other launchers or their command lines.
"""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess as sp
import sys
from types import FunctionType

if __package__:
    from . import p194b_launch as helpers, p194d_probe as probe
else:
    import p194b_launch as helpers, p194d_probe as probe

HERE = Path(__file__).resolve().parent
RUN = 'p194d20261213'
ROOT = '/home/h3-convrot-i8-'+RUN
OUT = HERE/'ts194_p194d_20261213.json'
WORKER = 'p194d_probe.py'
PINS = {WORKER:'cd27799c1eedc36bb661143bd875600bd158dbb7c9007941cdbc0d9dca2a587b',
        'p194a_qk.py':'651ce8ab60467fe2bf17aa40f215d2d32e6a12f4762a49c1a0b8248959119a4d'}
HELPER = 'e5fdf73bef4e830dc172bb15ebbbaeb2e470ea5b7004ebf1c23e2d742787b1b6'
CHECKER = '7573e993d4bf56d4046427be1b839aac45b48e274acf423d5ad3dd41eaa12a67'
MARKER = 'h3-910a:r66:p194d:one-run'
SSH, PY, need = helpers.prior, helpers.PY, helpers.need


def local(fn):
    need(fn in (helpers.live,helpers.pack,helpers.registration),'not an approved check')
    for name,pin in {**PINS,'p194b_launch.py':HELPER,'p194d_verify.py':CHECKER,
                     'p194a_launch.py':helpers.CONTROLLER}.items():
        f=HERE/name
        need(f.resolve()==f and sha256(f.read_bytes()).hexdigest()==pin,'source changed: '+name)
    need(probe.RUN==RUN and probe.ROOT==Path(ROOT) and Path(probe.__file__).resolve()==HERE/WORKER
         and probe.PY==PY and SSH.SSH[-1]=='ts-194' and helpers.HERE==HERE,'target drift')
    bindings={**fn.__globals__,'__file__':__file__,'RUN':RUN,'ROOT':ROOT,'OUT':OUT,
              'SOURCES':PINS,'FIXTURES':probe.FIXTURES,'WORKER':WORKER}
    return FunctionType(fn.__code__,bindings,fn.__name__,fn.__defaults__,fn.__closure__)


def live():
    return local(helpers.live)()


def launch(comment):
    need(not OUT.exists() and not OUT.is_symlink() and len(comment)==10 and comment.isdecimal(), 'one shot only')
    bundle=local(helpers.pack)()
    local(helpers.registration)(comment)
    reg=json.loads(sp.check_output(['gh','api','repos/'+SSH.REPO+'/issues/comments/'+comment],timeout=20))
    need(all(k in reg['body'] for k in (MARKER,HELPER,CHECKER)), 'missing registration')
    lease=live()
    target=f'cd {ROOT}; test "$(pwd -P)" = {ROOT}; '
    SSH.remote(f'mkdir -m 700 {ROOT}; '+target+'mkdir -m 700 home log tmp cache; tar -xz --keep-old-files -f -',bundle)
    clock='import time,pathlib;print(pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip(),time.clock_gettime(time.CLOCK_BOOTTIME))'
    stamp=datetime.now(timezone.utc).isoformat()
    boot,seconds=SSH.remote(target+'sha256sum --status -c -; '+PY+' -B -I -S -c '+shlex.quote(clock),
                            ''.join(f'{h}  {n}\n' for n,h in PINS.items()).encode()).decode().split()
    gate=dict(run_id=RUN,lease=lease,boot_id=boot,boot_s=float(seconds),verified_at=stamp,comment=comment,
              project_ok=True,sources=PINS,fixtures=probe.FIXTURES)
    raw=json.dumps(gate,sort_keys=True).encode()
    body=f'''set -eo pipefail; sdk=/usr/local/Ascend/cann-9.2.0
    test "$(sha256sum "$sdk/set_env.sh" | cut -d" " -f1)" = {SSH.CANN}
    source "$sdk/set_env.sh"
    unset LD_PRELOAD ASCEND_CUSTOM_OPP_PATH ASCEND_VISIBLE_DEVICES
    export ASCEND_RT_VISIBLE_DEVICES=0 PATH=/usr/local/python/python375/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/bin:$PATH
    exec {PY} -s -B {WORKER}'''
    command=target+f'''test ! -e started; test ! -e receipt.json; test ! -e gate.json; /usr/bin/tee gate.json >/dev/null
    printf '%s' {RUN} >started; ulimit -c 0
    exec env -i HOME={ROOT}/home PATH=/usr/local/python/python375/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/bin TMPDIR={ROOT}/tmp XDG_CACHE_HOME={ROOT}/cache ASCEND_CACHE_PATH={ROOT}/cache ASCEND_WORK_PATH={ROOT}/cache ASCEND_PROCESS_LOG_PATH={ROOT}/log PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=0 /usr/bin/timeout -k 10 300 /bin/bash --noprofile --norc -c {shlex.quote(body)} >log/attempt.log 2>&1'''
    need(live()==lease,'lease changed before launch')
    print('submit once; gate SHA256',sha256(raw).hexdigest(),flush=True)
    try:
        SSH.remote(command,raw,340);code=0
    except sp.CalledProcessError as exc:
        code=exc.returncode; print('launcher exit',code,'; reconcile only',flush=True)
    need(live()==lease,'lease changed')
    check='import pathlib,sys;p=pathlib.Path("receipt.json");assert p.is_file() and not p.is_symlink() and 0<p.stat().st_size<65536;sys.stdout.buffer.write(p.read_bytes())'
    data=SSH.remote(target+PY+' -B -I -S -c '+shlex.quote(check))
    r=json.loads(data)
    need((r['host'],r['run_id'],r['sources'],r['gate_sha256'],r['fixtures'],r['comment'])==
         ('ts-194',RUN,PINS,sha256(raw).hexdigest(),probe.FIXTURES,comment), 'unbound receipt')
    with OUT.open('xb') as f:
        f.write(data)
    print('receipt',sha256(data).hexdigest(),len(data))
    print({k:r.get(k) for k in ('completed','phase','error','cleanup_errors','submits','wall_s','median_s')})
    return code or int(r['completed'] is not True)


if __name__=='__main__':
    sys.exit(launch(*sys.argv[1:]))
