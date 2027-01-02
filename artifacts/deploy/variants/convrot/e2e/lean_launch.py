"""One-shot controller for the C141 four-step lean smoke, C142 fifty-step lean+cache run or C143 repeat.

Run from the reviewed e2e directory only after the matching preregistration
comment exists on issue #30 and the board item is In Progress.  This controller
cannot create a lease; it checks the live 480-minute ts-58 dormant lease, clock,
boot id, source hashes, SDK and bridge pin before writing the execution gate.
Never replays a lost result: a collected receipt or an existing target root
refuses a second attempt.
"""
import datetime as dt
import hashlib
import importlib
import io
import json
import re
import subprocess as sp
import sys
import tarfile
from pathlib import Path

import launch_chain_diag as old
import round43_cases as registry

CV = old.CV
E = CV / 'e2e'
SSH = old.SSH
REPO = old.REPO
SPECIAL = {
    'vae_decode_r124.py': CV.parents[2] / 'diagnostics/round124/NPU_vae_before124.py',
    'NPU_encoder_FP16_executed124.py': CV.parents[2] / 'diagnostics/round124/NPU_encoder_FP16_executed124.py',
    'component-identities-323.json': CV.parent / 'fastvideo/release_metadata/component-identities-323.json',
    'fa_next_kernel.py': CV / 'fa_next' / 'fa_next_kernel.py',
    'fa_next_v6_kernel.py': CV / 'fa_next' / 'fa_next_v6_kernel.py',
}


def live(case, margin):
    l = json.loads((Path.home() / '.local/share/ts-fleet-bridge/leases.json').read_bytes())['ts-58']
    a, b = map(dt.datetime.fromisoformat, (l['claimed_at'], l['expires_at']))
    now = dt.datetime.now(dt.timezone.utc)
    old.need((l['host'], l['note'], l['pool']) == ('ts-58', '#30:' + case.parent(), 'dormant')
             and b - a == dt.timedelta(minutes=case.LEASE_MINUTES)
             and a <= now < b - dt.timedelta(seconds=margin),
             'insufficient time or wrong lease')
    return l


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ('c141', 'c142', 'c143', 'c144', 'c145', 'c146', 'c148', 'c149', 'c150', 'c151', 'c152', 'c153', 'c154', 'c155', 'c158', 'c159', 'c162', 'c163', 'c164', 'c165', 'c167', 'c168', 'c169', 'c170'):
        raise SystemExit('usage: lean_launch.py c141|c142|c143|c144|c145|c146|c148|c149|c150|c151|c152|c153|c154|c155|c158|c159|c162|c163|c164|c165|c167|c168|c169|c170')
    key = sys.argv[1]
    case = importlib.import_module(key + '_cases')
    plan = importlib.import_module(key + '_launch_plan')
    rid, root, scope = case.RUN, old.PREFIX + case.KEY, case.SCOPE
    url = old.BASEURL + case.comment()
    dest = E / f'ts58_{key}_20261210.json'
    old.need(case.KEY == key and not dest.exists(), 'receipt already collected')
    l = live(case, case.MARGIN + 30)
    comment = sp.check_output(['gh', 'api', 'repos/' + REPO + '/issues/comments/' + case.comment(),
                               '--jq', '.html_url']).decode().strip()
    old.need(comment == url, 'bad registration')
    v = json.loads(sp.check_output(['gh', 'issue', 'view', '30', '--repo', REPO,
                                    '--json', 'state,projectItems,assignees']))
    old.need(v['state'] == 'OPEN' and any(p['login'] == 'lvyufeng' for p in v['assignees'])
             and any(p['status']['name'] == 'In Progress' and p['title'] == 'MiniMax-H3 910A 原模型优化'
                     for p in v['projectItems']), 'issue not admitted')
    sources, metadata, env = plan.prepare(registry, E)
    manifest = case.manifest()
    expected = {'c162': 114, 'c163': 114, 'c164': 114, 'c165': 114,
                'c167': 115, 'c168': 116, 'c169': 117, 'c170': 118}.get(key, 113)
    old.need(set(manifest) == set(sources)
             and len(manifest) == len(sources) == expected,
             key + ' manifest')
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode='w:gz', compresslevel=6) as tf:
        for n in manifest:
            p = SPECIAL.get(n, E / n if (E / n).is_file() else CV / n)
            old.need(p.resolve() == p and p.is_file()
                     and (n in SPECIAL or p == E / n or p == CV / n),
                     'unexpected source: ' + n)
            old.need(n.endswith('.py') or n in metadata, 'unexpected non-source: ' + n)
            data = p.read_bytes()
            old.need(0 < len(data) <= 131072, 'source cap: ' + n)
            old.need(hashlib.sha256(data).hexdigest() == sources[n], 'source changed: ' + n)
            f = tarfile.TarInfo(n)
            f.size = len(data)
            f.mode = 0o600
            tf.addfile(f, io.BytesIO(data))
    sp.run(SSH + [f'set -eu; test "$(hostname)" = ascend58; umask 077; mkdir -m 700 {root}; '
                  f'cd {root}; tar -z --keep-old-files -xf -'],
           input=payload.getvalue(), check=True, timeout=900)
    py = '/home/h3-variants-21-cpython-20261130/venv/bin/python'
    cy = ("import pathlib,time;print(pathlib.Path('/proc/sys/kernel/random/boot_id').read_text()."
          "strip(),time.clock_gettime_ns(time.CLOCK_BOOTTIME))")
    utc = dt.datetime.now(dt.timezone.utc)
    clock = sp.check_output(
        SSH + [f'cd {root} && test "$(pwd -P)" = {root} && sha256sum --status -c - && {py} -I -B -c "{cy}"'],
        input=''.join(f'{h}  {n}\n' for n, h in sources.items()).encode(), timeout=180).decode().split()
    boot, ns = clock
    old.need(re.fullmatch('[a-f0-9-]{36}', boot) and live(case, case.MARGIN + 8) == l, 'stale handoff')
    gate = dict(project_in_progress_verified=True, lease=l, scope=scope, run_id=rid, start_comment=url,
                sources=sources, clock=dict(controller_verified_at=utc.isoformat(), target_boot_id=boot,
                                            target_boottime_ns=int(ns)),
                cann_env_sha256='bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12',
                bridge_sha256='bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043')
    cmd = (f'''set -eu; umask 077; set -C; cd {root}; cat > execution-gate.json; mkdir -m 700 home tmp cache cann log extensions; printf '%s\\n' {rid} > launcher-started
exec env -i {env} PATH=/usr/bin:/bin LC_ALL=C HOME={root}/home TMPDIR={root}/tmp XDG_CACHE_HOME={root}/cache ASCEND_CACHE_PATH={root}/cann ASCEND_WORK_PATH={root}/cann ASCEND_PROCESS_LOG_PATH={root}/log TORCH_EXTENSIONS_DIR={root}/extensions HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1 ASCEND_RT_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TBE_PARALLEL_COMPILER=1 timeout -k 10 {case.SECONDS} /bin/bash --noprofile --norc -c 'set -eo pipefail; sdk=/usr/local/Ascend/cann-9.2.0;rt=/home/h3-variants-437-copied-runtime;source "$sdk/set_env.sh";unset LD_PRELOAD ASCEND_CUSTOM_OPP_PATH ASCEND_VISIBLE_DEVICES;export ASCEND_RT_VISIBLE_DEVICES=0 PATH="{py.rsplit('/', 1)[0]}:$PATH" PYTHONPATH="$rt/omni:$rt/site:$sdk/python/site-packages:$rt/compiler:$rt/fa${{PYTHONPATH:+:$PYTHONPATH}}";exec {py} -s -B {case.ENTRY}.py --diagnostic' >log/native.log 2>&1''')
    rc = sp.run(SSH + [cmd], input=json.dumps(gate).encode(), timeout=case.SECONDS + 50).returncode
    raw = sp.check_output(
        SSH + [f'cd {root}; test -f receipt.json && test ! -L receipt.json && test "$(stat -c %s receipt.json)" -lt 1048576 && /bin/cat receipt.json'],
        timeout=600)
    r = json.loads(raw)
    old.need(r['run_id'] == rid, 'receipt mismatch')
    with dest.open('xb') as f:
        f.write(raw)
    print(json.dumps({k: r.get(k) for k in ('run_id', 'completed', 'phase', 'error', 'wall_s',
                                             'completed_clips', 'generation_nfe', 'full_clip')}))
    return rc


if __name__ == '__main__':
    sys.exit(main())
