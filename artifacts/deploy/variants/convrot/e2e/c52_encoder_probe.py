"""C52: immutable-source/metadata/memory gate for ONE original Qwen worker.

A passing result is NOT a hidden state, a payload SHA, or CUDA parity. The
separate C53 run syncs against the specific C52 receipt; never auto-advance.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
import traceback

G=1<<30
CAPS=dict(host_limit_bytes=180*G,device_limit_bytes=16*G,workspace_bytes=6*G)
ROOT52=Path('/home/h3-convrot-i8-e2e20261210c52')
SOURCES={'run_i8_micro.py':'70d2f58bca556e66498924a902dd9a8f6e857c84d8cd763f055e7b68a25b6348',
         'conditioning.py':'8c17dcd08a7a11dd1476fac8ea22bce0b366ec5903a816e09f9eb1709f6d2135',
         'encoder_lane.py':'f52092560d91ae7e758fc04fd28417f0fcfdeaf2ac813b4a064805ec69e4ad44',
         'NPU_encoder_FP16_executed124.py':'0959895b778fc0900d785250b71279055d3940d975f3523909856072960f5026',
         'component-identities-323.json':'12056b003d5c8960faa869ba6f7cacecaa3ff02e3f68b3bc12b51c43b6f5a221'}
GOMP='611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43'
FMT='h3.convrot.encoder_gate/v1'


def need(check,msg):
    if not check: raise ValueError(msg)


def packed(obj): return (json.dumps(obj,indent=2,allow_nan=False,sort_keys=True)+'\n').encode()


def check_meta(m):
    need(m['header_only'] is True and m['payloads_verified'] is False and m['production_admitted'] is False,'not a strict header-only diagnostic')
    need(m['source_encoder_sha256']==SOURCES['NPU_encoder_FP16_executed124.py'] and m['shard_bytes']==66714912872 and m['text_blocks']==50 and m['vision_blocks']>1 and m['vision_grid']==[[1,28,50]]*2 and m['native_input_tokens']==734,'encoder model metadata mismatch')
    for k in ('selected_parameter_bytes_fp16','shared_fp16_bytes','max_text_block_bytes','max_vision_block_bytes','npu_staging_bytes','cpu_increment_budget_bytes','npu_increment_budget_bytes','host_available_before','device_free_before'):
        need(type(m[k]) is int and m[k]>0,'missing metadata budget: '+k)
    need(m['npu_increment_budget_bytes']==m['npu_staging_bytes']+CAPS['workspace_bytes'] and m['npu_increment_budget_bytes']<=min(m['device_free_before'],CAPS['device_limit_bytes']),'unbudgeted HBM payload')
    need(m['cpu_increment_budget_bytes']<=m['host_available_before'] and m['cpu_increment_budget_bytes']+m['process_rss_before']<=CAPS['host_limit_bytes'],'unbudgeted host payload')


def check_prior(raw,pin):
    need(type(pin) is str and re.fullmatch('[0-9a-f]{64}',pin) and hashlib.sha256(raw).hexdigest()==pin,'C52 receipt differs from independently supplied SHA')
    r=json.loads(raw);need(r['schema']==FMT and r['run_id']=='e2e20261210c52' and r['phase']=='preflight_pass' and r['completed'] is True and r['caps']==CAPS and r['private_sources']==SOURCES and r['hidden_states_available'] is False and r['production_admitted'] is False and r['full_clip'] is False and r['cuda_compared'] is False,'C52 did not pass the identical private diagnostic gate')
    rt=r['runtime'];need(rt['process_math_modes_restored'] is True and rt['device_scope']=='Ascend910A/physical0' and rt['amp_enabled'] is False and rt['actual_compile_full_soc']=='Ascend910A' and rt['actual_compile_arch']=='dav-c100' and rt['torch']=='2.10.0+cpu' and rt['torch_npu']=='2.10.0.post7','C52 runtime not admitted');check_meta(r['metadata']); return r


def invoke(case,entry,action):
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args()
    import run_i8_micro as c
    assert case in ('c52','c53'); run='e2e20261210'+case;root=Path('/home/h3-convrot-i8-'+run)
    # Nothing out of scope is written if this invocation has no private root.
    c.check_private_runtime_root(root,entry);c.require(c.read_small(root/'launcher-started',64,private=True)==(run+'\n').encode(),'incorrect launcher marker')
    c.write_new(root/'attempt.json',packed({'run_id':run,'pid':os.getpid()}));signal.signal(signal.SIGTERM,c.stop_on_term)
    r=dict(schema=FMT,run_id=run,phase='lease_gate',completed=False,production_admitted=False,full_clip=False,cuda_compared=False,hidden_states_available=False,caps=dict(CAPS),runtime={});st=time.perf_counter();error=None
    def phase(label):
        r['phase']=label
        # Per-phase breadcrumbs survive hard kill; never count them as a receipt.
        c.write_new(root/('phase-'+label+'.json'),packed({'run_id':run,'elapsed_s':time.perf_counter()-st,'phase':label}))
    try:
        from round43_guard import verified
        auth=verified(root,case);need(auth() is True,'expired named lease');phase('private_source_audit')
        r['private_sources']={}
        for name,h in SOURCES.items():
            got=c.digest(c.read_small(root/name,1<<20,private=True));r['private_sources'][name]=got;need(got==h,'private source drift: '+name)
        phase('native_source_audit');import encoder_lane as lane
        r['native_offloader']={}
        for name,h in lane.OFFLOADER.items():
            path=lane.ROOT_RUNTIME/(name+'.py');got=c.digest(c.read_small(path,1<<20));r['native_offloader'][name]=dict(path=str(path),sha256=got,match=got==h);need(got==h,'installed offloader source drift: '+str(path)+' '+got)
        if case=='c53':
            phase('sealed_c52_result');need(c.private_dir(ROOT52),'unverified C52 root');pin=os.environ.get('H3_C52_RECEIPT_SHA256');prior=check_prior(c.read_small(ROOT52/'receipt.json',1<<20,private=True),pin);need(prior['metadata']['offloader_sha256']==dict(lane.OFFLOADER),'offloader pair mismatch');r['c52_receipt_sha256']=pin
        phase('runtime_init');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==GOMP,'openmp runtime identity');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'))
        # Checked runtime mutates its own dictionary. Do not overwrite experiment
        # phase or lose the original forward error if math-mode restoration fails.
        def checked(t,*args):
            nonlocal error
            try:
                phase('device_preflight' if case=='c52' else 'real_encoder');need(auth() is True,'lease ended before callback'); t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});action(t,lane,auth,r);need(auth() is True,'lease ended during diagnostic')
            except BaseException as exc:
                error=exc;r['callback_error_type']=type(exc).__name__;r['callback_error']=str(exc)[:700];r['callback_location']=[f'{Path(frame.filename).name}:{frame.name}:{frame.lineno}' for frame in traceback.extract_tb(exc.__traceback__)[-8:]];raise
        c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),checked)
        need(r['runtime'].get('process_math_modes_restored') is True and auth() is True,'incomplete restoration or lease ended')
        r.update(phase='preflight_pass' if case=='c52' else 'diagnostic_hidden_pass',completed=True)
    except Exception as exc:
        r.update(completed=False,error_type=type(error if error is not None else exc).__name__,error=str(error if error is not None else exc)[:700]);c.write_new(root/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.perf_counter()-st;c.write_new(root/'receipt.json',packed(r));return int(not r['completed'])


def probe(torch,lane,auth,r):
    m=lane.preflight(authorize=auth,**CAPS);r['metadata']=m;check_meta(m);r['scope']='metadata & memory headroom only: 14 shards, 0 full payload hashes, no Qwen/DiT/AV forward'


if __name__=='__main__': raise SystemExit(invoke('c52',__file__,probe))
