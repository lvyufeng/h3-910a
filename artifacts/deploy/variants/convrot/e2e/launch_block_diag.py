"""Stage exactly one source-only diagnostic in a fresh target-private root.
C37/C39 use the named C36 lease in sequence. A nonzero or ambiguous return is
not permission to replay. Retrieve only bounded JSON afterward. No weights,
activations, native object files, or library installs cross the controller.
"""
import datetime as dt
from pathlib import Path
import io,json,hashlib,subprocess as sp,sys,tarfile

CV=Path(__file__).resolve().parent.parent
CASES={
    'c37':('block_projections.py','--diagnostic-only','7577693110',[]),
    'c39':('real_block_c39.py','--diagnostic','7577927365',['e2e/real_block_c39.py','fa910a.py']),
    'c42':('c42_integrated_block.py','--diagnostic','7578057388',['e2e/real_block_c39.py','fa910a.py','e2e/bench_fused_c36.py','e2e/c42_integrated_block.py']),
    'c41':('fenced_c41.py','', '7577999541',['e2e/fenced_c41.py','e2e/bench_fused_c36.py','e2e/run_resident_qkv.py','e2e/bench_packed_qkv.py','packed_epilogue.py']),
    'c40':('writeback_difference_c40.py','', '7577926780',['e2e/writeback_difference_c40.py','e2e/run_resident_qkv.py','e2e/bench_fused_c36.py','packed_epilogue.py']),
}
BASE=['e2e/block_projections.py','e2e/activation_lane.py','e2e/activation910a.py','e2e/static_weight_pack.py','real_qkv.py','real_qkv_inputs.py','qkv_i8_slab.py','run_i8_micro.py']
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','ts-58']

def live():
    x=json.loads((Path.home()/'.local/share/ts-fleet-bridge/leases.json').read_bytes())['ts-58']; a,b=map(dt.datetime.fromisoformat,(x['claimed_at'],x['expires_at']));now=dt.datetime.now(dt.timezone.utc)
    assert (x['host'],x['pool'],x['note'])==('ts-58','dormant','#30:e2e20261210c36') and a<=now<=b-dt.timedelta(minutes=8) and b-a==dt.timedelta(minutes=40);return x

def main():
    key,=sys.argv[1:];entry,flag,comment,extra=CASES[key]; rid='e2e20261210'+key; root='/home/h3-convrot-i8-'+rid; l=live(); repo='lvyufeng/h3-910a'
    assert sp.check_output(['gh','api','repos/'+repo+'/issues/comments/'+comment,'--jq','.html_url']).decode().strip()=='https://github.com/'+repo+'/issues/30#issuecomment-'+comment
    manifest={}; payload=io.BytesIO()
    with tarfile.open(fileobj=payload,mode='w') as tf:
        for name in BASE+extra:
            p=CV/name;raw=p.read_bytes();assert p.is_file() and not p.is_symlink() and p.suffix=='.py' and 0<len(raw)<131072 and p.name not in manifest;manifest[p.name]=hashlib.sha256(raw).hexdigest();ti=tarfile.TarInfo(p.name);ti.size=len(raw);ti.mode=0o600;tf.addfile(ti,io.BytesIO(raw))
    sp.run(SSH+[f'set -eu; test "$(hostname)" = ascend58; umask 077; mkdir -m 700 {root}; cd {root}; tar --keep-old-files -xf -'],input=payload.getvalue(),check=True,timeout=90)
    expected=''.join(h+'  '+n+'\n' for n,h in manifest.items()); cmd=f'set -eu; cd {root}; test "$(pwd -P)" = {root}; sha256sum -c -; test ! -e launcher-started';sp.run(SSH+[cmd],input=expected.encode(),check=True,timeout=20); assert live()==l
    py='/home/h3-variants-21-cpython-20261130/venv/bin/python'; command=f'''set -eu; umask 077; set -C; cd {root}; mkdir -m 700 home tmp cache cann log extensions; printf '%s\\n' {rid} > launcher-started
exec env -i PATH=/usr/bin:/bin LC_ALL=C HOME={root}/home TMPDIR={root}/tmp XDG_CACHE_HOME={root}/cache ASCEND_CACHE_PATH={root}/cann ASCEND_WORK_PATH={root}/cann ASCEND_PROCESS_LOG_PATH={root}/log TORCH_EXTENSIONS_DIR={root}/extensions HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1 ASCEND_RT_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TBE_PARALLEL_COMPILER=1 timeout -k 10 300 /bin/bash --noprofile --norc -c 'set -eo pipefail; sdk=/usr/local/Ascend/cann-9.2.0; rt=/home/h3-variants-437-copied-runtime; source "$sdk/set_env.sh"; unset LD_PRELOAD ASCEND_CUSTOM_OPP_PATH ASCEND_VISIBLE_DEVICES; export ASCEND_RT_VISIBLE_DEVICES=0 PATH="{py.rsplit('/',1)[0]}:$PATH" PYTHONPATH="$rt/site:$sdk/python/site-packages:$rt/compiler:$rt/fa${{PYTHONPATH:+:$PYTHONPATH}}"; exec {py} -B -s {entry} {flag}' > log/native.log 2>&1'''
    rc=sp.run(SSH+[command],timeout=340).returncode
    raw=sp.check_output(SSH+[f'cd {root}; test -f receipt.json && test ! -L receipt.json && test "$(stat -c %s receipt.json)" -lt 131072 && /bin/cat receipt.json'],timeout=30);report=json.loads(raw);assert report['run_id']==rid
    with (CV/'e2e'/f'ts58_{key}_diagnostic_20261210.json').open('x') as f:json.dump(report,f,sort_keys=True,indent=2);f.write('\n')
    return rc
if __name__=='__main__':sys.exit(main())
