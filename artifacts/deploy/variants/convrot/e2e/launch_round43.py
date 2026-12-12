"""C50 lease: send only a declared small source/metadata manifest and admit one fresh attempt. Never replay a lost result."""
import datetime as dt,hashlib,io,json,re,subprocess as sp,sys,tarfile
from pathlib import Path
import round43_cases as cases
import launch_chain_diag as old
CV=old.CV;E=CV/'e2e';SSH=old.SSH;REPO=old.REPO
SPECIAL={'vae_decode_r124.py':CV.parents[2]/'diagnostics/round124/NPU_vae_before124.py','NPU_encoder_FP16_executed124.py':CV.parents[2]/'diagnostics/round124/NPU_encoder_FP16_executed124.py','component-identities-323.json':CV.parent/'fastvideo/release_metadata/component-identities-323.json'}

def live(margin,key):
    l=json.loads((Path.home()/'.local/share/ts-fleet-bridge/leases.json').read_bytes())['ts-58'];a,b=map(dt.datetime.fromisoformat,(l['claimed_at'],l['expires_at']));now=dt.datetime.now(dt.timezone.utc)
    old.need((l['host'],l['note'],l['pool'])==('ts-58','#30:'+cases.parent(key),'dormant') and b-a==dt.timedelta(minutes=40) and a<=now<b-dt.timedelta(seconds=margin),'insufficient time or wrong lease');return l

def main(key):
    entry,seconds,margin,_=cases.CASES[key];rid='e2e20261210'+key;root=old.PREFIX+key;scope=('convrot_ts58_host_only_' if key=='c110' else 'convrot_ts58_card0_')+key;url=old.BASEURL+cases.comment(key);l=live(margin+30,key);dest=E/('ts58_'+key+'_20261210.json');old.need(not dest.exists(),'receipt already collected')
    old.need(sp.check_output(['gh','api','repos/'+REPO+'/issues/comments/'+cases.comment(key),'--jq','.html_url']).decode().strip()==url,'bad registration');v=json.loads(sp.check_output(['gh','issue','view','30','--repo',REPO,'--json','state,projectItems,assignees']));old.need(v['state']=='OPEN' and any(p['login']=='lvyufeng' for p in v['assignees']) and any(p['status']['name']=='In Progress' and p['title']=='MiniMax-H3 910A 原模型优化' for p in v['projectItems']),'issue not admitted')
    sources={};payload=io.BytesIO();env=''
    encoder62=key in ('c62','c67','c73','c78','c84','c87','c91','c94')
    if key in ('c53','c56','c59') or encoder62:
        raw=(E/'ts58_c52_20261210.json').read_bytes();old.need(json.loads(raw)['completed'] is True,'C52 did not pass');env='H3_C52_RECEIPT_SHA256='+hashlib.sha256(raw).hexdigest()+' VLLM_OMNI_910A_TE_DTYPE=fp16 VLLM_OMNI_910A_TEXT_HF_MATH=1'
    if key in ('c56','c59') or encoder62:
        raw=(E/'ts58_c53_20261210.json').read_bytes(); prior=json.loads(raw);old.need(prior['completed'] is False and prior['error']=='tensor model parallel group is not initialized','missing C53 rejection');env+=' H3_C53_RECEIPT_SHA256='+hashlib.sha256(raw).hexdigest()
    if key=='c59' or encoder62:
        raw=(E/'ts58_c56_20261210.json').read_bytes();prior=json.loads(raw);old.need(prior['payloads_verified'] is True and prior['completed'] is False and '161002' in prior['error'] and prior['phase']=='encode_ids','missing actual C56 rejection');env+=' H3_C56_RECEIPT_SHA256='+hashlib.sha256(raw).hexdigest()
    if encoder62:
        a=(E/'ts58_c59_20261210.json').read_bytes();b=(E/'ts58_c61_20261210.json').read_bytes();prior=json.loads(a);gate=json.loads(b);old.need(prior['completed'] is False and prior['error']=='causal GQA witness failed' and gate['completed'] is gate['candidate_passed'] is True and gate['c59_receipt_sha256']==hashlib.sha256(a).hexdigest(),'unverified C61 causal control');env+=' H3_C59_RECEIPT_SHA256='+hashlib.sha256(a).hexdigest()+' H3_C61_RECEIPT_SHA256='+hashlib.sha256(b).hexdigest()
    if key in ('c67','c73','c78','c84','c87','c91','c94'):
        raw=(E/'ts58_c62_20261210.json').read_bytes();r=json.loads(raw);old.need(r['completed'] is False and r['wide_attention']['vision_done']==54 and r['blocks_completed']=={'vision':list(range(27)),'text':[]} and r['callback_location'][-1].endswith(':forward:513'),'need actual C62 language RoPE failure');env+=' H3_C62_RECEIPT_SHA256='+hashlib.sha256(raw).hexdigest()
    if key in ('c73','c78','c84','c87','c91','c94'):
        dr=(E/'ts58_c65_20261210.json').read_bytes();en=(E/'ts58_c67_20261210.json').read_bytes();old.need(json.loads(dr)['disposition']=='REJECT_FOR_PROMOTION' and json.loads(en)['phase']=='actual_encoder_and_refiner_complete','missing C65/C67 control');env+=' H3_C65_RECEIPT_SHA256='+hashlib.sha256(dr).hexdigest()+' H3_C67_RECEIPT_SHA256='+hashlib.sha256(en).hexdigest()
    if key in ('c78','c84','c87','c91','c94'):
        prior=(E/'ts58_c73_20261210.json').read_bytes();r=json.loads(prior);old.need(r['disposition']=='REJECT_FOR_PROMOTION' and r['attention_oracles']['1']['checks']['normal']['violations']==11,'missing actual C73 error');env+=' H3_C73_RECEIPT_SHA256='+hashlib.sha256(prior).hexdigest()
    if key in ('c84','c87','c91','c94'):
        prior=(E/'ts58_c78_20261210.json').read_bytes();r=json.loads(prior);old.need(r['completed'] is False and r['error']=='upstream station drift before attention' and all(r['passes']['first']['refiner']['candidate_attention'][i]['passed'] for i in ('0','1')),'wrong C78 stop condition');env+=' H3_C78_RECEIPT_SHA256='+hashlib.sha256(prior).hexdigest()
    if key in ('c87','c91','c94'):
        prior=(E/'ts58_c84_20261210.json').read_bytes();r=json.loads(prior);h=hashlib.sha256(prior).hexdigest();old.need(h=='ea31dd4815780fff411aa57e09dc13399b164c7ff52f1d397c9ddd236664ee52' and r['disposition']=='PASS_SAMPLED_PROJECTION_ONLY' and r['candidate_repeat_different_bf16_words']==0,'wrong C84 independent control');env+=' H3_C84_RECEIPT_SHA256='+h
    if key in ('c91','c94'):
        prior=(E/'ts58_c87_20261210.json').read_bytes();h=hashlib.sha256(prior).hexdigest();old.need(h=='b35e1208b0a7e210b3e4449c731148c873f9c86d238ccdad9748d575e373ee46','wrong C87 control');env+=' H3_C87_RECEIPT_SHA256='+h
    if key in ('c96','c102','c122'):
        raw=(E/'ts58_c50_20261210.json').read_bytes();h=hashlib.sha256(raw).hexdigest();old.need(h=='4fb9b4495638d72f091a03b810d21013ab9b7bb624a77b6eede24d0bb7d34376' and json.loads(raw)['conv3d_witness']['matches_narrowed'] is True,'wrong original native conv witness');env='H3_C50_RECEIPT_SHA256='+h
    if key in ('c102','c122'):
        raw=(E/'ts58_c96_20261210.json').read_bytes();h=hashlib.sha256(raw).hexdigest();old.need(h=='3c8eaf3aebecc710cf097dafbf902804dea31579c972cce70525dd05650df429' and json.loads(raw)['repeat_different_fp32_words']==dict(first=58,last=51),'wrong original C96');env+=' H3_C96_RECEIPT_SHA256='+h
    c112_sources=None;c112_json=()
    if key in ('c112','c119'):
        import c112_launch_plan as plan
        preview=plan.validate(cases,E);c112_sources=preview['sources'];c112_json=plan.JSON_FILES;env=plan.extras(E)
        if key=='c119':
            old.need((entry,seconds,margin,cases.parent(key))==('c119_native_update',2100,2240,rid),'wrong two-step C119')
            c112_sources={**c112_sources,'c119_native_update.py':'4e58891ff8e90f717b90b34b13928aef4e43e7f851d5fafe16bfe55b08cdbc82','c119-admission.json':'ba36c6d58bf84a582b9090678ff955c5e3dbeefda1051a6b95e434020d4bb42e'}
            c112_json=c112_json|{'c119-admission.json'}
    if key=='c121':
        import c121_launch_plan as recovery
        c112_sources,c112_json,env=recovery.prepare(cases,E,'6864c983241cbaac6384f18d054b6c82fe7fb9758bdd0966a458204e5feef3f2')
    if key=='c123':
        import c123_launch_plan as prefix
        c112_sources,c112_json,env=prefix.prepare(cases,E,hashlib.sha256((E/prefix.WORKER).read_bytes()).hexdigest())
    if key=='c124':
        import c124_launch_plan as audit
        c112_sources,c112_json,env=audit.prepare(cases,E)
    with tarfile.open(fileobj=payload,mode='w:gz',compresslevel=6) as tf:
        for n in cases.files(key):
            p=SPECIAL.get(n,E/n if (E/n).is_file() else CV/n);old.need(p.resolve()==p and p.is_file() and (p.name==n or (n=='vae_decode_r124.py' and p==CV.parents[2]/'diagnostics/round124/NPU_vae_before124.py')) and n not in sources and (n.endswith('.py') or n in c112_json or n=='component-identities-323.json' or (key in ('c89','c92','c100','c105','c109') and n=='c89-admission.json') or (key in ('c92','c100','c105','c109') and n=='c92-admission.json') or (key in ('c100','c105','c109') and n=='c100-admission.json') or (key in ('c105','c109') and n=='c105-admission.json') or (key=='c109' and n=='c109-admission.json') or (key in ('c113','c116','c117','c118') and n in ('c89-admission.json','c92-admission.json','c100-admission.json','c105-admission.json','c109-admission.json','c113-admission.json')) or (key in ('c116','c117','c118') and n==key+'-admission.json') or (key=='c110' and n in ('c31_close_20261210.json','native_serve_progress_20261210.json','c110-ingress.json'))),'unexpected source');data=p.read_bytes();old.need(0<len(data)<=131072,'source cap');sources[n]=hashlib.sha256(data).hexdigest();f=tarfile.TarInfo(n);f.size=len(data);f.mode=0o600;tf.addfile(f,io.BytesIO(data))
    old.need(c112_sources is None or sources==c112_sources,'packaged C112 payload differs from the independently validated manifest')
    sp.run(SSH+[f'set -eu; test "$(hostname)" = ascend58; umask 077; mkdir -m 700 {root}; cd {root}; tar -z --keep-old-files -xf -'],input=payload.getvalue(),check=True,timeout=70)
    py='/home/h3-variants-21-cpython-20261130/venv/bin/python';cy="import pathlib,time;print(pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip(),time.clock_gettime_ns(time.CLOCK_BOOTTIME))";utc=dt.datetime.now(dt.timezone.utc);clock=sp.check_output(SSH+[f'cd {root} && test "$(pwd -P)" = {root} && sha256sum --status -c - && {py} -I -B -c "{cy}"'],input=''.join(f'{h}  {n}\n' for n,h in sources.items()).encode(),timeout=25).decode().split();boot,ns=clock;old.need(re.fullmatch('[a-f0-9-]{36}',boot) and live(margin+8,key)==l,'stale handoff')
    gate=dict(project_in_progress_verified=True,lease=l,scope=scope,run_id=rid,start_comment=url,sources=sources,clock=dict(controller_verified_at=utc.isoformat(),target_boot_id=boot,target_boottime_ns=int(ns)),cann_env_sha256='bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12',bridge_sha256='bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043')
    cmd=f'''set -eu; umask 077; set -C; cd {root}; cat > execution-gate.json; mkdir -m 700 home tmp cache cann log extensions; printf '%s\\n' {rid} > launcher-started
exec env -i {env} PATH=/usr/bin:/bin LC_ALL=C HOME={root}/home TMPDIR={root}/tmp XDG_CACHE_HOME={root}/cache ASCEND_CACHE_PATH={root}/cann ASCEND_WORK_PATH={root}/cann ASCEND_PROCESS_LOG_PATH={root}/log TORCH_EXTENSIONS_DIR={root}/extensions HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1 ASCEND_RT_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TBE_PARALLEL_COMPILER=1 timeout -k 10 {seconds} /bin/bash --noprofile --norc -c 'set -eo pipefail; sdk=/usr/local/Ascend/cann-9.2.0;rt=/home/h3-variants-437-copied-runtime;source "$sdk/set_env.sh";unset LD_PRELOAD ASCEND_CUSTOM_OPP_PATH ASCEND_VISIBLE_DEVICES;export ASCEND_RT_VISIBLE_DEVICES=0 PATH="{py.rsplit('/',1)[0]}:$PATH" PYTHONPATH="$rt/omni:$rt/site:$sdk/python/site-packages:$rt/compiler:$rt/fa${{PYTHONPATH:+:$PYTHONPATH}}";exec {py} -s -B {entry}.py --diagnostic' >log/native.log 2>&1'''
    if key=='c110':
        old.need(env=='' and seconds==120 and scope=='convrot_ts58_host_only_c110','wrong host-only configuration')
        cmd=f'''set -eu; umask 077; set -C; cd {root}; cat > execution-gate.json; mkdir -m 700 home tmp log; printf '%s\\n' {rid} > launcher-started
exec env -i PATH=/usr/bin:/bin LC_ALL=C HOME={root}/home TMPDIR={root}/tmp PYTHONPATH=/home/h3-variants-437-copied-runtime/site HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /usr/bin/timeout -k 10 {seconds} {py} -s -B {entry}.py >log/native.log 2>&1'''
    rc=sp.run(SSH+[cmd],input=json.dumps(gate).encode(),timeout=seconds+50).returncode;raw=sp.check_output(SSH+[f'cd {root}; test -f receipt.json && test ! -L receipt.json && test "$(stat -c %s receipt.json)" -lt 262144 && /bin/cat receipt.json'],timeout=25);r=json.loads(raw);old.need(r['run_id']==rid,'receipt mismatch')
    with dest.open('xb') as f:f.write(raw)
    print(json.dumps({k:r.get(k) for k in ('run_id','completed','phase','error')}));return rc
if __name__=='__main__':sys.exit(main(sys.argv[1]))
