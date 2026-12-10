"""C66 source-only, deliberately held: C67 passed, but C65 rejected this primary FA.

Fresh private flat C66 root, fresh named C66 lease; proposed deadline 1500s,
lease margin 1640s. The controller must independently review the originals,
register the case and include c66-admission.json in the immutable gate's
source manifest (as well as the C67 native/archive and release manifests).
Admission JSON has exactly {"c65_receipt_sha256":...,"c67_receipt_sha256":...}.
No derivation of expected pins from target receipts. No fallback after C62.

All generic gate/source checking is before a device/model operation. One
process stages C50 default-mode keyframes; then strict C67 actual Qwen,
refiner and closed-loop C51. C51 synthetic input is used ONLY for a separate
controlled preflight. No persisted activations, AV file, CUDA parity or
latency benchmark. Seed 1200 matches one historical wave/lane seed, NOT a
claim that C31 image bytes or predicted sigma tables are ts-133's inputs.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import warnings

if __package__:
    from . import c51_long as ref, lane_sampler as sampler
else:
    import c51_long as ref, lane_sampler as sampler

RUN='e2e20261210c66'; ROOT=Path('/home/h3-convrot-i8-'+RUN); c=ref.common
BASE=Path('/home'); STEP_SEED=1200; AUG=.999; LIMIT=1500; MARGIN=1640
SHAS={'c50':'4fb9b4495638d72f091a03b810d21013ab9b7bb624a77b6eede24d0bb7d34376','c51':'75cb15c8ee3fce72bba96f9156624a109cb37907e3d448ec36a44a69e69f0fac','c55':'36f2761fbbe9f924ba5dd2a17dd8e294ca97957ccfcc55a13f0ee2391ca0c45e','c62':'b8db63d3a62c72cfcbb53f2d7c89238b7ada3cb4d48443b9f90ea89360319539'}
FA={736:('c54',734,'b1_h56_n736_d128_br32_bc32_c32_k734_v3','83ed56d806bc25c6c15dc1231a9789029f55b429368e3d1ff1bda8920c5decba','c2bed0d11342a9f4806ec239d0f598b747b61de13f29deefc5715f7e9fb8ec57'),1024:('c51',1001,'b1_h56_n1024_d128_br128_bc256_c32_k1001_v3','d2d0c0227ba7516d29398871e48449913b81940859639a33a6209c124e8d2417','45fef1d097dc10ea5005824a5a1c2a643e94d738c25245f04ea4ec0538b06088'),12992:('c57',12990,'b1_h56_n12992_d128_br112_bc224_c32_k12990_v3','8067f512f4d7dff3eca1fc96550eb47df798f3d6f779c65471ed42a0a62f8ae7','9af2d0f9826f9f2f960d1d22b6c4d3b7dc85da5463e2e2c9d8ff51d32ee45bb2')}
# Original C65 REJECT_FOR_PROMOTION. A controller cannot reverse this with an
# approval hash or a new seed. A reviewed source revision with a separately
# validated replacement FA/launcher is required; this exact worker is on hold.
C65_REJECT='8e9533ae3fda3ff7b744613e421ac765027df674434f0e52bc3e9949c297d8c2'
REJECTED_PRIMARY='9af2d0f9826f9f2f960d1d22b6c4d3b7dc85da5463e2e2c9d8ff51d32ee45bb2'

def primary_admission():
    need(FA[12992][4]!=REJECTED_PRIMARY,'HOLD: original C65 primary FA failed independent oracle; no C66 run')

C67='0565b13b777c80dc1f0f827e20a8ecb2d46f04538b9c60bbe7970f3210eba7be'
C67_MILESTONES=('d0ae99346ff0a862e1339a4b4433f3236b1de3af83169b96f399667881737638','36b986c1de4d50154b16b41521358710ac513361bf5b641cd74779e10c0ad25d')
C67_WORDS=('c0036ecb02375b12cc0c3980ba2de6c16b94b7c5133bc6c5a810601fe9d75239','c61993383599d20e581a82115457cbfd7272555649be4be780b88c3800cc4f1c')
PAIR='60aebf2f22d762a2f9250ef581680c5b15cca40b67291b2df7a9d022ce199b6a'
SCHEDULE='b2ff4856f76579c84e18d5a6b322d2e2735ac2801e79da35331669537d577545'
CAPS={'host_limit_bytes':180<<30,'device_limit_bytes':16<<30,'workspace_bytes':6<<30}
def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def canon(d):return (json.dumps(d,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
def origin(k):return BASE/('h3-convrot-i8-e2e20261210'+k)
def digest(s):return isinstance(s,str) and len(s)==64 and all(ch in '0123456789abcdef' for ch in s) and len(set(s))>1

def sealed(raw,pin):
    need(digest(pin) and type(raw) is bytes and 0<len(raw)<=1<<20 and sha(raw)==pin,'missing or unaccepted original receipt SHA')
    return json.loads(raw)

def check_c65(r):
    need(r.get('run_id')=='e2e20261210c65' and r.get('completed') is True and r.get('disposition')=='PASS_SAMPLED_ONLY' and r.get('oracle_passed') is True and r.get('C55_self_hash_match') is True,'C65 actual numerical oracle not admitted')
    need(r['retained_FA']==dict(zip(('json','o'),FA[12992][3:])) and (r['valid_keys'],r['padded_keys'],r['sampled_components_per_call'])==(12990,2,1536),'C65 scope/object mismatch')
    need(set(r['cases'])=={'uniform','two_pop','last_valid','block0_real_projection_fixture'},'C65 incomplete oracle suite')
    for name,q in r['cases'].items():
        real=name=='block0_real_projection_fixture';need(q['passed'] is True and q['oracle_kind']==('real' if real else 'synthetic') and (real or q['strict_matches_analytic'] is True) and q['failed_reference_cases']==[] and q['ordering_differences_clean']==q['ordering_differences_poison']==0 and q['poison_differences']=={'published':0,'fenced':0},'C65 failed mask/ordering/oracle')
        for a in ('published_clean','published_poison','fenced_clean','fenced_poison'):
            x=q[a];need(x['symbol']==FA[12992][2]+'__kernel0' and x['launches']==1 and x['passed'] is True and x['nonfinite']==x['violations']==x['real_row_rrmse_violations']==0 and x['words']==1536,'C65 failed actual sampled comparisons')

def check_encoder(r):
    counts={'vision':list(range(27)),'text':list(range(50))};w=r['wide_attention'];h=r['actual_hidden']
    need(r['payloads_verified'] is True and r['hidden_states_available'] is True and r['blocks_entered']==r['blocks_completed']==counts and r['loader_sources']==902 and sorted(r['verified_shards'])==[f'model-{i:05d}-of-00014.safetensors' for i in range(1,15)],'missing true 27+50 verified encoder return')
    need(w['vision_done']==54 and w['text_done']==50 and w['restored'] is True and r['rope']['restored'] is True and r['rope']['elementwise_calls']==1 and r['rope']['unchanged_bf16_calls']==0,'C67 execution/restore mismatch')
    need(h['shape']==[734,5120] and h['observed_dtype']=='torch.float16' and h['finite'] is True and digest(h['words_sha256']) and h['dtype_matches_stock_return'] is False,'no true diagnostic FP16 Qwen rows')

def check_refiner(rr,h):
    need(rr['completed'] is True and rr['input_rows_sha256']==h['words_sha256'] and rr['input_dtype']=='torch.float16' and rr['artifact_sha256']==sampler.schedule_lib.DIT and len(rr['tensors'])==19 and len(rr['linear_gates'])==9,'incomplete true refiner path')
    need(set(rr['attention_gates'])=={'0','1'} and all(a['poisoned_tail_exact'] is True and (a['padded'],a['live'])==(736,734) for a in rr['attention_gates'].values()),'invalid refiner masked attention gate')
    last=rr['stations']['refined'];need(last['shape']==[734,5376] and digest(last['bf16_words_sha256']),'missing actual output words')

def controls(raw,adm,hidden,refined):
    need(set(adm)=={'c65_receipt_sha256','c67_receipt_sha256'} and all(digest(x) for x in adm.values()),'missing separately approved C65 and C67 pins; no run')
    need(adm['c67_receipt_sha256']==C67,'not the reviewed C67 original')
    pins={**SHAS,**{k:adm[k+'_receipt_sha256'] for k in ('c65','c67')}};need(set(raw)==set(pins),'incomplete controls')
    d={k:sealed(raw[k],h) for k,h in pins.items()};g=d['c67'];f=d['c62']
    need(f['completed'] is False and f['hidden_states_available'] is False and f['blocks_completed']=={'vision':list(range(27)),'text':[]} and f['callback_location'][-1].endswith(':forward:513'),'wrong C62 negative control')
    check_c65(d['c65']);need(g['run_id']=='e2e20261210c67' and g['completed'] is True and g['phase']=='actual_encoder_and_refiner_complete' and g['runtime']['process_math_modes_restored'] is True and g['caps']==CAPS and SHAS['c62'] in g['prior_receipts_sha256'],'no independently returned C67 worker')
    check_encoder(g);check_refiner(g['refiner'],g['actual_hidden'])
    need((g['hidden_milestone_sha256'],g['refined_milestone_sha256'])==C67_MILESTONES and (g['actual_hidden']['words_sha256'],g['refiner']['stations']['refined']['bf16_words_sha256'])==C67_WORDS,'wrong C67 original words/metadata')
    h=sealed(hidden,g['hidden_milestone_sha256']);z=sealed(refined,g['refined_milestone_sha256'])
    need(h['run_id']==z['run_id']==g['run_id'] and h['stage']=='actual_native_qwen_hidden' and h['hidden']==g['actual_hidden'] and z['stage']=='actual_refined_prompt_rows' and z['input_rows_sha256']==h['hidden']['words_sha256'] and z['output']==g['refiner']['stations']['refined'],'C67 milestone mismatch')
    a,b,d55=d['c50'],d['c51'],d['c55'];need(a['completed'] is True and a['pre_noise_pair_sha256']==PAIR and b['completed'] is True and b['head_weight_pins']=={k:v[2] for k,v in ref.dit.PINS.items()} and d55['completed'] and b['packing']==d55['packing'],'wrong C50/C51/C55 control');ref.check_plan(b['packing'])
    need(all(g['presentation'][k]==d55['tokenizer'][k] for k in g['presentation']) and set(g['presentation'])=={'input_files_sha256','prompt_sha256','grid_thw','input_ids_sha256','pixels_sha256','token_tags_sha256','text_len'},'encoder/DiT input identity differs');return d

@contextmanager
def retained_fa(fa,report):
    """Fresh single-process module only. No unknown-shape lazy build/fallback."""
    need(Path(fa.__file__).resolve()==ROOT/'fa910a.py' and Path(fa._KERNEL_DIR)==ROOT/'fa_cache' and not fa._CACHE,'wrong private FA state')
    for m,(run,live,key,j,o) in FA.items():
        src=origin(run);n=fa._kernel_sequence_length(m,128,enabled=fa._USE_TILE_PADDING);cores=fa._runtime_core_budget();need(cores==32 and m==n and fa._kernel_cache_key(1,56,n,128,fa.pick_tile(n,128),fa.pick_tile(n,304),cores,live)==key,'FA ABI changed')
        dest=ROOT/'fa_cache'/key;dest.mkdir(mode=0o700,parents=True,exist_ok=False)
        for ext,pin in [('json',j),('o',o)]:
            file=key+'.'+ext;raw=c.read_generated(src/'fa_cache'/key/file,8<<20,root=src);need(sha(raw)==pin,'retained FA object/meta mismatch');c.write_new(dest/file,raw)
            if ext=='json':meta=json.loads(raw)
        bd=meta['blockDim'];need(type(bd) is int and 1<=bd<=32 and meta['fa910a_key_seq_limit']==live and meta['fa910a_kernel_version']==3,'unexpected FA metadata')
        fa._CACHE[(1,56,m,128,cores,live)]=(str(dest/(key+'.o')),key+'__kernel0',bd);report[str(m)]=dict(live_keys=live,key=key,object_sha256=o,metadata_sha256=j)
    old=fa._build
    def refuse(*args,**kwargs):raise ValueError('unsealed or unexpected FA geometry; no new build')
    try:fa._build=refuse;yield
    finally:fa._build=old


def elapsed_guard(deadline,guard,reserve):
    need(guard() is True and time.monotonic()+reserve<deadline,'insufficient phase/lease budget; no retry')

def measure(t,npu,lib,auth,r,prior,deadline):
    primary_admission()  # Direct callers cannot bypass the original C65 rejection either.
    import pair_c50 as vae, conditioning as con, encoder_lane as el, c67_encoder as producer, text_refiner as tr, c55_qkv as baseline
    # Do not call any other mode-setting helper before the actual C50 pair.
    elapsed_guard(deadline,auth,1120);free,rss=el._linux_ram();need(free>=115<<30 and rss+(115<<30)<=CAPS['host_limit_bytes'] and t.npu.memory_reserved(0)+(4<<30)<=12<<30,'insufficient VAE/encoder budget')
    r['phase']='vae_before_dit_precision';vr=r['vae']={};first,last=vae.pair(t,auth,vr);clean=t.cat([first,last]);del first,last
    need(vr['conv3d_witness']==prior['c50']['conv3d_witness'] and vr['acl_precision_option_set_by_this_worker'] is False and vr['verified_sha256']==prior['c50']['verified_sha256'] and vr['wrapper_sha256']==prior['c50']['wrapper_sha256'] and vr['pre_noise_pair_sha256']==con._tensor_sha(clean)==PAIR and [[z[k] for k in ('key','shape','input_sha256','sha256')] for z in vr['frames']]==[[z[k] for k in ('key','shape','input_sha256','sha256')] for z in prior['c50']['frames']],'C50 default precision or first/last/repeat drift');t.npu.synchronize();gc.collect();t.npu.empty_cache()
    r['phase']='strict_encoder_and_refiner';t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});elapsed_guard(deadline,auth,930)
    fa=ref.c43.configure_fa(ROOT);enc=r['encoder']={'run_id':RUN,'caps':dict(CAPS)};accepted=prior['c67'];ret=[];marks=[]
    with t.inference_mode(), warnings.catch_warnings(), retained_fa(fa,r.setdefault('retained_fa',{})):
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
        def publish(m):
            need(not marks and m['stage']=='actual_native_qwen_hidden' and m['hidden']==accepted['actual_hidden'] and (m['vision_calls'],m['text_calls'])==(54,50) and m['tag_sha256']==accepted['presentation']['token_tags_sha256'] and m['input_sha256']==con.INPUT and m['prompt_sha256']==accepted['presentation']['prompt_sha256'],'non-genuine/mismatched hidden milestone');marks.append('hidden')
        def sink(x,tags):
            check_encoder(enc);need(marks==['hidden'] and con.inspect_native_hidden(authorize=auth,hidden=x,tags=tags)==accepted['actual_hidden'] and enc['presentation']==accepted['presentation'],'encoder handoff bytes changed');elapsed_guard(deadline,auth,600)
            def keep(y,newtags):
                rr=enc['refiner'];check_refiner(rr,accepted['actual_hidden']);need(rr['tensors']==accepted['refiner']['tensors'] and rr['stations']==accepted['refiner']['stations'] and newtags is tags and y.device==t.device('npu:0') and tuple(y.shape)==(734,5376) and y.dtype==t.float32 and y.is_contiguous() and t.equal(y,tr._bf(t,y)) and tr._stage(t,y)==rr['stations']['refined'] and not ret,'refiner handoff differs from accepted true inputs');ret.append(y);marks.append('refined')
            producer.refine_joined(t,ROOT,auth,enc,x,tags,refined_sink=keep)
        producer.execute_joined(t,ROOT,auth,enc,publish,sink);need(marks==['hidden','refined'] and len(ret)==1,'incomplete genuine encoder/refiner');text=ret.pop();t.npu.synchronize();gc.collect();t.npu.empty_cache()
        r['phase']='pack_primary';kw,tags,proof=con.prepare_c31_text(authorize=auth);need(all(proof[k]==v for k,v in enc['presentation'].items()),'tokenizer changed across actual encode');p=ref.pf.prepare(t,kw['input_ids'],tags,proof);del kw,tags;r['packing']=p.receipt();ref.check_plan(r['packing']);need(r['packing']==prior['c55']['packing'],'wrong primary layout');pos=p.position_on(t.device('npu:0'));elapsed_guard(deadline,auth,470)
        request=dict(prompt_sha256=proof['prompt_sha256'],images_sha256=proof['input_files_sha256'],width=800,height=448,frames=107,fps=24,anchor_indices=[0,-1],seed=STEP_SEED,model_sha256=sampler.schedule_lib.DIT,video_shift=12.,audio_shift=3.,steps=50,imgvid_aug=AUG,audio_aug=1.,provider='C67 diagnostic FP16 / source-predicted SGL 0.5.23');request_sha=sha(canon(request));schedule=sampler.schedule_lib.source_plan(t,request_sha256=request_sha);need(schedule['effective_nfe'] is None and schedule['tables_sha256']==SCHEDULE,'schedule drift');r['request']=request;r['request_sha256']=request_sha;r['refined_fp32_storage_sha256']=sampler._sha(text)
        with ref.c43.ls.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False) as st:
            io=ref._head(st,t,auth);r['heads']={k:v[2] for k,v in ref.dit.PINS.items()};need(r['heads']==prior['c51']['head_weight_pins'],'DiT head payloads changed');r['phase']='C43_small_stack_gold';control={}
            with ref.lb.admitted_long(t,npu,st,authorize=auth,process_limit_bytes=ref.LIMIT,extra_reserve_bytes=ref.RESERVE,report=control) as eng:
                # Isolated controls; NEVER use this fixture as sampler input or as scored NFE.
                h,md,gold_clocks=baseline.fixture(t,p,io);gold=prior['c55'];check={}
                need(list(gold_clocks)==gold['head_role_times'] and list(md['times'])==gold['model_times'],'C55 preflight clocks drifted')
                y=eng.run(h,md,check,depth=1,verify=True);need(check['first_stations']==gold['admission']['dense']['stations'] and ref.lb._proof(t,y,12990)==gold['admission']['dense']['output_words']['live_sha256'],'C55 input/head or primary block0 preflight failed');del y,h,md
                r['primary_block0_preflight']=check['first_stations'];del check
                stack={};eng.admit_stack(stack);need(stack['depth']==50 and stack['global_attention_calls']==50,'prefix requires actual C43 diagnostic admission');r['small_stack_sha256']=stack['layers'][-1]['live_output_sha256'];del control,stack
                r['phase']='two_actual_intervals';budget=sampler.Budget(deadline,150.,30.);s=r['sampler']={};v,a=sampler.run_sampler(t,eng,io,p,pos,text,clean,schedule=schedule,request_sha256=request_sha,seed=STEP_SEED,imgvid_cond_noise_aug=AUG,mode='diagnostic_first_two_intervals',budget=budget,authorize=auth,report=s)
                need(s['nfe']==s['updates']==s['attempted_steps']==len(s['steps'])==2 and s['planned_evaluations']==2 and s['schedule_intervals']==50 and s['terminal_denoise'] is False and s['full_clip'] is False and s['inputs']['clean_cond_sha256']==PAIR and s['inputs']['refined_text_sha256']==r['refined_fp32_storage_sha256'] and sampler._sha(v)==s['final_video_rows_sha256'] and sampler._sha(a)==s['final_audio_rows_sha256'] and s['completed'] is True,'incomplete joint prefix');del v,a
            r['staging']=st.stats;need(st.stats['fills']==[1]*10+[3]*40 and st.stats['full_sha256']==sampler.schedule_lib.DIT,'unexpected staged visits/bytes');need(t.npu.max_memory_reserved(0)<=ref.LIMIT,'HBM cap');r['phase']='nonterminal_two_intervals_returned'
    elapsed_guard(deadline,auth,2)


def before_launch(cases):
    primary_admission()
    need('c66' in cases.CASES and cases.CASES['c66'][:3]==('c66_joint_prefix',LIMIT,MARGIN) and cases.parent('c66')=='e2e20261210c66','C66 needs its own registered fresh lease and 1500s/1640s budget')
    expected = (set(cases.files('c55')) | set(cases.files('c67')) |
                {'c66-admission.json','component-identities-323.json','c67_encoder.py',
                 'c66_joint_prefix.py','c51_long.py','pair_c50.py','sgl_schedule.py','lane_sampler.py'})
    need(expected.issubset(cases.files('c66')),'C66 admission and all C55/C67/e2e sources must be externally pinned')

def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args();import round43_guard as guards, round43_cases as cases
    c.check_private_runtime_root(ROOT,__file__);before_launch(cases);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'unexpected launch marker');c.write_new(ROOT/'attempt.json',canon(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);start=time.monotonic();r=dict(run_id=RUN,completed=False,phase='preconditions',full_clip=False,production_admitted=False,cuda_compared=False,nfe=0,scope='FP16 diagnostic true Qwen + actual refiner, real C50 anchors, 2/50 positive steps only')
    try:
        auth=guards.verified(ROOT,'c66');elapsed_guard(start+LIMIT,auth,1120);adm=json.loads(c.read_small(ROOT/'c66-admission.json',4096,private=True));raw={k:c.read_generated(origin(k)/'receipt.json',1<<20,root=origin(k)) for k in (*SHAS,'c65','c67')};orig=origin('c67');deps=controls(raw,adm,c.read_generated(orig/'01-hidden.json',1<<16,root=orig),c.read_generated(orig/'02-refined.json',1<<16,root=orig));r['receipt_sha256']={k:sha(b) for k,b in raw.items()};r['caps']=dict(encoder=CAPS,dit_process=ref.LIMIT,dit_reserve=ref.RESERVE,timeout_s=LIMIT,lease_margin_s=MARGIN)
        so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'wrong OMP');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={};c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r,deps,start+LIMIT));need(auth() is True and r['runtime']['process_math_modes_restored'] is True,'lease or runtime restoration failed');r.update(completed=True,nfe=r['sampler']['nfe'])
    except Exception as e:
        r.update(error_type=type(e).__name__,error=str(e)[:500],nfe=r.get('sampler',{}).get('nfe',0));c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_wall_s']=time.monotonic()-start;raw=canon(r);need(len(raw)<131072,'receipt too large');c.write_new(ROOT/'receipt.json',raw);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
