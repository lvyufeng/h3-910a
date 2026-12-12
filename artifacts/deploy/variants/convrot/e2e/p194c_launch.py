"""One-shot P194C controller. Only ephemeral private ts-194 diagnostics.

Reuses reviewed transport/packer/registration checks with separately bound
immutable constants. No class, module or previous launch state is modified.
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
    from . import p194b_launch as old, p194c_probe as worker
else:
    import p194b_launch as old, p194c_probe as worker

HERE = Path(__file__).resolve().parent
RUN = 'p194c20261213'
ROOT = '/home/h3-convrot-i8-' + RUN
OUT = HERE/'ts194_p194c_20261213.json'
WORKER = 'p194c_probe.py'
PROBE = '92ce8525c856462db3c175f185b00654bf9c650726d1b94a6d4aa6352d48b5dd'
HELPER = 'e5fdf73bef4e830dc172bb15ebbbaeb2e470ea5b7004ebf1c23e2d742787b1b6'
CHECKER = '15f28878c4819897e6d8aeb6dfe0264c6fc0926ddbe342b767239ec70347b110'
SOURCES = {**worker.SOURCES, WORKER: PROBE}
SSH = old.prior
PY = old.PY
need = old.need


def reuse(fn):
    need(fn in (old.live,old.pack,old.registration), 'unaudited helper')
    need(sha256((HERE/'p194b_launch.py').read_bytes()).hexdigest()==HELPER and
         sha256((HERE/WORKER).read_bytes()).hexdigest()==PROBE and
         sha256((HERE/'p194c_verify.py').read_bytes()).hexdigest()==CHECKER and
         old.HERE==HERE and Path(worker.__file__).resolve()==HERE/WORKER and worker.RUN==RUN and
         worker.ROOT==Path(ROOT) and SSH.SSH[-1]=='ts-194', 'controller or root drift')
    bindings={**fn.__globals__, '__file__':__file__, 'RUN':RUN, 'SOURCES':SOURCES,
              'FIXTURES':worker.FIXTURES, 'WORKER':WORKER, 'ROOT':ROOT, 'OUT':OUT}
    return FunctionType(fn.__code__,bindings,fn.__name__,fn.__defaults__,fn.__closure__)


def live():
    return reuse(old.live)()


def launch(comment):
    need(not OUT.exists() and not OUT.is_symlink() and comment.isdecimal() and len(comment)==10, 'one launch only')
    bundle=reuse(old.pack)()
    reuse(old.registration)(comment)
    row=json.loads(sp.check_output(['gh','api','repos/'+SSH.REPO+'/issues/comments/'+comment],timeout=20))
    need(all(s in row['body'] for s in ('h3-910a:r65:p194c:one-run',HELPER,CHECKER)), 'missing registration')
    lease=live()
    target=f'cd {ROOT}; test "$(pwd -P)" = {ROOT}; '
    SSH.remote(f'mkdir -m 700 {ROOT}; '+target+'mkdir -m 700 home log tmp cache; tar -xz --keep-old-files -f -',bundle)
    clock='import time,pathlib;print(pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip(),time.clock_gettime(time.CLOCK_BOOTTIME))'
    stamp=datetime.now(timezone.utc).isoformat()
    boot,seconds=SSH.remote(target+'sha256sum --status -c -; '+PY+' -B -I -S -c '+shlex.quote(clock),
                            ''.join(f'{h}  {n}\n' for n,h in SOURCES.items()).encode()).decode().split()
    gate=dict(run_id=RUN,lease=lease,boot_id=boot,boot_s=float(seconds),verified_at=stamp,comment=comment,
              project_ok=True,sources=SOURCES,fixtures=worker.FIXTURES)
    raw=json.dumps(gate,sort_keys=True).encode()
    body=f'''set -eo pipefail; sdk=/usr/local/Ascend/cann-9.2.0
    test "$(sha256sum "$sdk/set_env.sh" | cut -d" " -f1)" = {SSH.CANN}
    source "$sdk/set_env.sh"
    unset LD_PRELOAD ASCEND_CUSTOM_OPP_PATH ASCEND_VISIBLE_DEVICES
    export ASCEND_RT_VISIBLE_DEVICES=0 PATH=/usr/local/python/python375/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/bin:$PATH
    exec {PY} -s -B {WORKER}'''
    command=target+f'''test ! -e started; test ! -e receipt.json; /usr/bin/tee gate.json >/dev/null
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
         ('ts-194',RUN,SOURCES,sha256(raw).hexdigest(),worker.FIXTURES,comment), 'unbound receipt')
    with OUT.open('xb') as f:
        f.write(data)
    print('receipt',sha256(data).hexdigest(),len(data))
    print({k:r.get(k) for k in ('completed','phase','error','cleanup_errors','submits','wall_s')})
    return code or int(r['completed'] is not True)


if __name__=='__main__':
    sys.exit(launch(*sys.argv[1:]))
