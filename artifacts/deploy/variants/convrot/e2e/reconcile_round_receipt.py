"""Read back one already-finished attempt after a lost SSH response. No launch.
Only registered source-manifest cases on the *currently active matching* ts-58
lease. Reconcile original JSON bytes; a receipt is not evidence of promotion.
"""
import argparse
import hashlib
import json
import re
import shlex
import subprocess
from pathlib import Path

LIMIT=262144

def request(key):
    if not re.fullmatch(r'c[1-9][0-9]{0,3}', key):raise ValueError('invalid fixed case identifier')
    run='e2e20261210'+key; root='/home/h3-convrot-i8-'+run
    # All paths fixed, no execution of staged files. Check the private root,
    # one-shot marker, gate and bounded regular file before printing it.
    command=f'''set -eu; test "$(hostname)" = ascend58; cd {shlex.quote(root)}; test "$(pwd -P)" = {shlex.quote(root)}; test "$(stat -c %a .)" = 700; test ! -L launcher-started; test "$(cat launcher-started)" = {run}; test -f execution-gate.json; test ! -L execution-gate.json; test -f receipt.json; test ! -L receipt.json; size=$(stat -c %s receipt.json); test "$size" -gt 0; test "$size" -lt {LIMIT}; h=$(sha256sum receipt.json); printf '%s\\n' "${{h%% *}}"; /bin/cat receipt.json'''
    return run,command

def checked(data,run):
    if len(data)>=LIMIT+65:raise ValueError('receipt exceeds fixed limit')
    sha,sep,raw=data.partition(b'\n')
    if not sep or not 0<len(raw)<LIMIT or not re.fullmatch(b'[0-9a-f]{64}',sha) or hashlib.sha256(raw).hexdigest().encode()!=sha:raise ValueError('original bytes incomplete or changed')
    r=json.loads(raw)
    if not isinstance(r,dict) or r.get('run_id')!=run or type(r.get('completed')) is not bool:raise ValueError('wrong case or missing terminal record')
    return raw,r,sha.decode('ascii')

def persist(path,raw):
    if path.is_symlink():raise ValueError('invalid local receipt destination')
    try:
        with path.open('xb') as f:f.write(raw)
        return 'recovered'
    except FileExistsError:
        if not path.is_file() or path.stat().st_size!=len(raw) or path.read_bytes()!=raw:raise ValueError('contradictory existing receipt; do not overwrite')
        return 'already_identical'

def main():
    import launch_round43 as controller
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('case',choices=controller.cases.CASES);case=p.parse_args().case;run,cmd=request(case);lease=controller.live(60,case);out=subprocess.check_output(controller.SSH+[cmd],timeout=25);raw,r,h=checked(out,run)
    if controller.live(5,case)!=lease:raise ValueError('lease changed during readback')
    dest=controller.E/('ts58_'+case+'_20261210.json');status=persist(dest,raw);print(json.dumps(dict(status=status,run_id=run,completed=r['completed'],phase=r.get('phase'),disposition=r.get('disposition'),receipt_sha256=h)))

if __name__=='__main__':main()
