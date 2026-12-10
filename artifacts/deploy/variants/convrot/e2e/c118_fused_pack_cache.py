"""C118 single-worker full-shaped immutable host weight cache A/B/A diagnostic.

Reuse C113.lean(dense=False) verbatim: each positive call embeds the same
fixed inputs, visits all 50 blocks (2600 real INT8 dispatches, 45 C79 and 5
C109 attention returns), and computes both FP32 velocity heads. Every call
recomputes the C113 domain checks; C93/C116 scanners are not part of this case.

Only layer() and global_aux() are supplied by the C48 policy during prime and
hot. Same worker, resident store, 10+1 physical slots, objects, immutable
checkpoint, stream, per-call H2D, and residual/head digests in ALL eight walks.
No memfd, shared cache, model patch, disk publication, new object, or inference
from short-geometry cache performance. Counter and output verification is
outside the whole-call timer; stage fences/packing and all H2D are inside.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import statistics
import sys
import time
import traceback
import warnings

if __package__:
    from . import c113_full_fused_dit as p, immutable_pack_cache as cache, cached_c46 as pack
else:
    import c113_full_fused_dit as p, immutable_pack_cache as cache, cached_c46 as pack

core,c,ls,ref,prev,need=p.core,p.c,p.ls,p.ref,p.prev,p.need
RUN='e2e20261210c118';ROOT=core.folder('c118');ADMISSION='c118-admission.json';LIMIT,MARGIN=1800,1940
PINS={**p.PINS,'c48_gate':'285aea7ceb12b7107c9ac33bec40ca31686ac6cce1154e59f0c2cce091c721ae',
      'c48_receipt':'1e6d3a32b4407f56e67628c03d2525c80d78ba2e183115256fdd4da41cde41b2',
      'c113_gate':'55ae8f1bc3de275324bad272b9b75a7facce820a60c37957a3a43b3f188abdce',
      'c113_receipt':'8f2a71b402c44ab704d74fe1950cf98779b3aeb188dbd2abc54dc903b09c6240'}
CACHE_SRC={'cached_c46.py':'3f2334b8f4cc48a97f77f948f7d3e136481576fb486a613ac84f997902c3eb71',
           'immutable_pack_cache.py':'29a6e7236c865a411b068870487de274cc3fa720f8ab1bd393cebeb5c836e395',
           'host_pack_cache.py':'54ce6b795b021e1c1a201ae886921a1b9ece2a10f0162c15942b4254115f34da'}
FROZEN={**p.FROZEN,**CACHE_SRC,'c113_full_fused_dit.py':'d2ebb00c9d13e3f532bcdcc6d1d134aed6236fda7a0657f74cb5d5c7b79682e2'}
ENTRY_ROLLUP='a532ace7aa2053bf6f1a097ab5d27afceabae4a6961557efd682114d5b9a7768'
PHASES=pack.PHASES
KW=dict(worker_cache_bytes=15414067200,cohort_budget_bytes=16<<30,worker_count=1,host_reserve_bytes=32<<30)
CACHE_COUNTS=('hits','misses','hit_bytes','temporary_copy_bytes','cold_pack_freeze_verify_s','temp_copy_and_h2d_sync_s')


def review(raw,pin):
    need(type(raw) is bytes and 0<len(raw)<=4096 and core.is_sha(pin) and core.h(raw)==pin,'unbound C118 approval')
    def unique(pairs):
        d=dict(pairs);need(len(d)==len(pairs),'duplicate C118 approval');return d
    d=json.loads(raw,object_pairs_hook=unique)
    need(d==PINS and len(d)==22,'need all 22 externally reviewed C48/C113 lineage pins');return d


def cache_state(s,hot_count):
    """Input is compacted by the same C48 list-order-sensitive entry hash."""
    need(type(hot_count) is int and 0<=hot_count<=2,'invalid hot visit index')
    plan=cache.cache_plan(**KW);payload=KW['worker_cache_bytes']
    need(s['backend']=='private Python bytes; temporary writable bytearray per H2D' and s['source_sha256']==ls.bp.FULL_SHA and s['layout']==cache.base.LAYOUT and s['plan']==plan and s['minimum_available_bytes']>=KW['host_reserve_bytes']+cache.WORKER_SCRATCH,'wrong cache form/source or budget')
    need((s['entry_count'],s['entries_sha256'],s['bypass_fills'],s['payload_bytes'],s['misses'],s['hits'],s['hit_bytes'],s['temporary_copy_bytes'])==(160,ENTRY_ROLLUP,0,payload,160,160*hot_count,payload*hot_count,payload*(1+hot_count)),'incorrect cache coverage or changed source/packed tensors')
    return s


def prior48(raw):
    d=core.original(raw,PINS['c48_receipt']);need(d['run_id']=='e2e20261210c48' and d['completed'] is True and d['process_math_modes_restored'] is True and d['phase']=='cache_aba_completed' and d['closed_and_released_before_restore'] is True and set(d['legs'])==set(PHASES),'incomplete original C48')
    for k,z in d['legs'].items():
        need(z['all_fifty_stations_match'] is True and z['fills']==[0]*10+[1]*40 and z['h2d_bytes']==p.H2D,'wrong historical cache scope')
        if k in ('prime','hot_1','hot_2'):cache_state(z['cache'],('prime','hot_1','hot_2').index(k))
    return d


def prior113(raw100,raw109,raw113):
    h=p.plan107.accepted100(raw100);one=p.accepted109(raw109,h);d=core.original(raw113,PINS['c113_receipt'])
    need(d['run_id']==d['parent']==p.RUN and d['registration_comment']=='7588452119' and d['reviewed']==p.PINS and d['completed'] is True and d['runtime']['process_math_modes_restored'] is True and d['phase']=='two_audits_two_matched_single_observations' and d['actual_full_returns']==4 and d['actual_int8_launches']==10400 and d['full_clip'] is False and d['generation_nfe']==0 and d['weights']==ls.bp.FULL_SHA,'no positive complete C113 original')
    w=d['walks'];need(set(w)==set(p.SCHEDULE) and p.check_pair(w)==d['observed_pair'],'incomplete C113 full pair');f=w['fused_first'];core.compare_walks(f,w['fused_repeat']);need(d['packing']==h['packing'] and d['input_live_sha256']==core.PRE and d['head_weight_sha256']==h['head_weight_sha256'] and d['model_times']==h['model_times'] and d['head_clocks']==h['head_clocks'] and d['position_sha256']==ref.PACK_PINS['fp32_position_sha256'],'input or heads differ')
    for a,b in zip(f['layers'],w['fused_repeat']['layers']):
        if a['index']<45:need(all(a[k]==h['walks']['first']['layers'][a['index']][k] for k in (*p.base.REPLAY,'domain')),'C100 prefix drift')
        else:
            need(a['all_o_sha256']==b['all_o_sha256']==a['poison_o_sha256'] and a['all_lse_sha256']==b['all_lse_sha256']==a['poison_lse_sha256'] and a['secondary_oracle']['passed'] and not a['lse_oracle']['violations'],'C113 fused proof incomplete')
    need(f['layers'][45]['all_o_sha256']==one['all_o_sha256'] and f['layers'][45]['all_lse_sha256']==one['all_lse_sha256'],'not C109 fused site')
    for role in ('video','audio'):need(f[role]==w['fused_lean'][role] and h['walks']['first'][role]==w['dense_lean'][role],'different FC head return')
    need((w['fused_lean']['final_live_sha256'],w['fused_lean']['final_all_sha256'])==(f['layers'][-1]['output_sha256'],f['layers'][-1]['all_rows_sha256']),'not C113 fused backbone');return d


def prereqs(auth):
    import round43_cases as cs
    files=set(cs.files('c113'))|set(CACHE_SRC)|{'c118_fused_pack_cache.py',ADMISSION};need(auth() is True and cs.CASES.get('c118',())[:3]==('c118_fused_pack_cache',LIMIT,MARGIN) and cs.parent('c118')==RUN and set(cs.files('c118'))==files,'requires separate fresh C118 case with correct sources and budget');issue=cs.comment('c118');need(re.fullmatch('[1-9][0-9]+',issue) and issue not in ('7578789188','7588452119',p.GATE_COMMENT),'C118 registration');g=json.loads(c.read_small(ROOT/'execution-gate.json',16384,private=True));src=prev.bind_gate(g,'c118',RUN,issue,FROZEN);need(set(src)==files,'source inventory');review(c.read_small(ROOT/ADMISSION,4096,private=True),src[ADMISSION])
    for mod in (p,pack,cache,cache.base,ls):
        name=Path(mod.__file__).name;need(Path(mod.__file__).resolve()==ROOT/name and core.h(c.read_small(ROOT/name,131072,private=True))==src[name],'unverified cache/staging import '+name)
    def read(k,name,cap):return c.read_generated(core.folder(k)/name,cap,root=core.folder(k))
    # C48 used an earlier, differently named scope, not the round43 c48 formula.
    old=core.original(read('c48','execution-gate.json',16384),PINS['c48_gate']);need(old['run_id']=='e2e20261210c48' and old['scope']=='convrot_ts58_card0_immutable_transients' and old['start_comment'].endswith('/issues/30#issuecomment-7578789188') and old['project_in_progress_verified'] is True and (old['lease']['host'],old['lease']['pool'],old['lease']['note'])==('ts-58','dormant','#30:e2e20261210c43') and old['sources']['immutable_c48.py']=='ea03f4f7c9cfcb42bf06feb9541de8bc3fa4156d1ff5aa7e597b2d6d6a97e9e7' and all(old['sources'][k]==v for k,v in CACHE_SRC.items()),'different C48 cache provenance')
    gate=core.original(read('c113','execution-gate.json',16384),PINS['c113_gate']);ss=prev.bind_gate(gate,'c113',p.RUN,'7588452119',{k:v for k,v in FROZEN.items() if k in cs.files('c113')});need(set(ss)==set(cs.files('c113')) and all(src[k]==v for k,v in ss.items() if k!='round43_cases.py') and datetime.fromisoformat(g['lease']['claimed_at'])>max(datetime.fromisoformat(v['lease']['claimed_at']) for v in (old,gate)),'changed C113 lineage or stale C118 lease');need(p.review(read('c113',p.ADMISSION,4096),ss[p.ADMISSION])==p.PINS,'C113 admission')
    d=prior113(*(read(k,'receipt.json',262144) for k in ('c100','c109','c113')));a=prior48(read('c48','receipt.json',131072));need(auth(),'expired after originals');return a,d


def forecast(small,hist):
    # No anticipated hot speedup. Add C48's entire measured cold build/copy
    # surcharge on top of a full C113 walk, not a short-geometry warm ratio.
    lean=hist['walks']['fused_lean']['complete_checked_s'];audit=hist['walks']['fused_repeat']['complete_checked_s'];prime=small['legs']['prime']['cache']
    costs={k:1.15*lean for k in PHASES};costs[PHASES[0]]=1.15*max(audit,lean);costs['prime']+=1.25*(prime['cold_pack_freeze_verify_s']+prime['temp_copy_and_h2d_sync_s']);need(all(math.isfinite(v) and v>0 for v in costs.values()),'missing observed complete phase estimates');return costs


def cleared(st,pol):
    need(pol.st is st and pol.cache.closed and not pol.cache.entries and pol.cache.bytes==0 and st._plan.contents==list(range(10))+[None] and st._plan.active is None and not st._plan.failed,'cache/store not cleanly released')


def aggregate(legs,release):
    need(release is True and tuple(legs)==PHASES,'no partial/unrestored result');seconds={k:v['wall_ns']/1e9 for k,v in legs.items()};need(all(math.isfinite(t) and t>0 for t in seconds.values()),'invalid synchronized clock');samples={k:[seconds[k+'_1'],seconds[k+'_2']] for k in ('baseline','hot','restored')};med={k:statistics.median(z) for k,z in samples.items()};saved=min(med['baseline'],med['restored'])-med['hot'];extra=max(0.,seconds['prime']-min(med['baseline'],med['restored']));gain=max(samples['hot'])<min(samples['baseline']+samples['restored']);return dict(samples_s=samples,median_s=med,prime_full_s=seconds['prime'],warmup_excluded=True,prime_excluded=True,all_hot_samples_below_all_controls=gain,baseline_over_hot=med['baseline']/med['hot'],restored_over_hot=med['restored']/med['hot'],observed_cold_overhead_s=extra,estimated_additional_hits_to_amortize_prime=math.ceil(extra/saved) if gain and saved>0 else None,per_request_P95_available=False)


def measure(t,npu,lib,auth,ad,r,deadline):
    need(auth() and ad==prereqs(auth),'changed historical admissions');small,hist=ad;budgets=forecast(small,hist);need(time.monotonic()+sum(budgets.values())+100<deadline,'insufficient time for all eight complete walks');control=hist['walks']['fused_first'];r.update(reviewed=PINS,forecast_not_latencies_s=budgets.copy(),legs={},cache_plan=cache.cache_plan(**KW),cache_abi=cache.base.LAYOUT,source_checkpoint=ls.bp.FULL_SHA,diagnostic_scope='original C113 full shape, positive synthetic fixed input; only host-side raw-I8 read/pack policy changes')
    import conditioning as con
    ls.bp._runtime_guard(t);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});kw,tags,doc=con.prepare_c31_text(authorize=auth);plan=ref.pf.prepare(t,kw['input_ids'],tags,doc);del kw,tags;need(plan.receipt()==hist['packing'],'wrong C113 positions/input');r['packing']=plan.receipt()
    with ExitStack() as ctx,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');handles=[]
        for obj,sym in ((core.object_for({'pins':PINS}),core.SYMBOL),(p.fused_object(p.PINS),p.site.SYM)):
            _,path=ctx.enter_context(c.sealed_kernel_object(obj));hdl=lib.fa910a_register(os.fsencode(path),sym.encode());need(hdl and hdl not in handles,'attention handle alias');handles.append(hdl)
        del obj;disp=core._INT8Dispatch(lib);st=ctx.enter_context(ls.open_store(t,npu,disp,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));need(st.stats['registrations']==4 and st.stats['marker_count']==200 and st.stats['full_sha256']==ls.bp.FULL_SHA and st.stats['fills']==[1]*10+[0]*40,'incorrect initialized 10+1 store');io=ref._head(st,t,auth);inputs,md,cl=p.make_inputs(t,plan);need(md['live']==p.L and list(md['times'])==hist['model_times'] and list(cl)==hist['head_clocks'] and core.h(md['position_ids'].cpu().contiguous().numpy())==hist['position_sha256'],'C113 fixture metadata');r.update(fixture_seed=ref.SEED,model_times=md['times'],head_clocks=cl,position_sha256=hist['position_sha256'],head_weight_sha256=hist['head_weight_sha256'],initial_h2d=st.stats['h2d_bytes']);op=core._Primary(t,npu,lib,handles[0],auth,control['layers'][0]['layer0_full_live_fa_sha256']);op.guard=auth;op.fused=handles[1];ng=t.npu
        # Warmup validates complete outputs as all other passes do; the 50-layer
        # oracle audit is the independently pinned C113 original, not repeated or
        # timed here. No weight or activation returns to the controller.
        prior={k:0 for k in CACHE_COUNTS};guarded=[z['domain'] for z in control['layers']]
        def run(label,policy,j=None):
            idx=len(r['legs']);need(label==PHASES[idx] and auth() and time.monotonic()+sum(budgets[k] for k in PHASES[idx:])+40<deadline,'incorrect order/insufficient remaining complete-walk budget');r['phase']=label;w=r['legs'][label]={};s0=pack.snap(st);ng.reset_peak_memory_stats(0);start=time.monotonic()
            # lean dispatches through policy.layer and policy.global_aux only.
            # All timing, fresh domain, materialization and postclock word checks
            # inside lean are byte-identical for A, prime, B, and restored A.
            p.lean(t,policy,io,disp,plan,inputs,md,cl,op,w,control,dense=False)
            checks=time.monotonic()-start;w.update(**pack.delta(s0,pack.snap(st)),complete_checked_s=checks,peak_allocated=ng.max_memory_allocated(0),peak_reserved=ng.max_memory_reserved(0),host_process_ru_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
            need(len(w['layers'])==50 and [x['index'] for x in w['layers']]==list(range(50)) and [x['domain'] for x in w['layers']]==guarded and (w['raw_c79'],w['raw_c109'],w['dense_mm'],w['int8'])==(45,5,0,2600) and w['wall_ns']==sum(w[k] for k in ('embed_and_metadata_ns','backbone_ns','output_heads_ns')) and w['peak_reserved']<=ref.LIMIT,'changed domain, timer, hits or allocator peak');w['domain_trace_sha256']=core.h(prev.encode(w.pop('layers')))
            if j is not None:
                s=cache_state(pack.cache_gate(policy.receipt(),j),j);delta={k:s[k]-prior[k] for k in CACHE_COUNTS};need((delta['misses'],delta['hits'],delta['hit_bytes'],delta['temporary_copy_bytes'])==(160 if not j else 0,160 if j else 0,KW['worker_cache_bytes'] if j else 0,KW['worker_cache_bytes']),'expected per-pass cache traffic');w.update(cache_total=s,cache_delta=delta);prior.update({k:s[k] for k in CACHE_COUNTS})
            r['actual_full_returns']+=1
            # Refuse later phases rather than assuming cache hits will compensate
            # for slower-than-expected uncached calls observed in this process.
            if label.startswith(('baseline_','restored_')):
                for k in PHASES[idx+1:]:budgets[k]=max(budgets[k],checks*1.1)
        for k in PHASES[:3]:run(k,st)
        r['host_cgroup_headroom_before_cache']=cache.base._host_headroom();r['phase']='cache_open'
        with cache.cached_transients(st,**KW,authorize=auth) as policy:
            for j,label in enumerate(PHASES[3:6]):run(label,policy,j)
        cleared(st,policy);r.update(cache_closed_before_restoration=True,host_cgroup_headroom_after_close=cache.base._host_headroom());del policy
        for label in PHASES[6:]:run(label,st)
        need(auth() and len(disp.calls)==8*2600 and st.stats['fills']==[1]*10+[8]*40 and st.stats['h2d_bytes']==r['initial_h2d']+8*p.H2D and r['actual_full_returns']==8,'whole-run coverage or H2D mismatch');r.update(actual_int8_launches=len(disp.calls),staging=st.stats,observed=aggregate(r['legs'],r['cache_closed_before_restoration']))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--diagnostic',action='store_true',required=True);parser.parse_args();import round43_cases as cs
    from round43_guard import verified
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong C118 marker');c.write_new(ROOT/'attempt.json',prev.encode({'run_id':RUN,'pid':os.getpid()}));signal.signal(signal.SIGTERM,c.stop_on_term);start=time.monotonic();r=dict(run_id=RUN,parent=cs.parent('c118'),comment=cs.comment('c118'),phase='gate',completed=False,actual_full_returns=0,full_clip=False,generation_nfe=0,production_admitted=False,cuda_compared=False,compiled=False,cache_shared=False)
    try:
        auth=verified(ROOT,'c118');ad=prereqs(auth);so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(core.h(c.read_small(so,4<<20))==ref.OMP,'OMP mismatch');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={};c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p_,k,l,lib:measure(t,n,lib,auth,ad,r,start+LIMIT));need(auth() and time.monotonic()<start+LIMIT and r['runtime']['process_math_modes_restored'] is True,'runtime or lease restoration');r.update(completed=True,phase='complete_cache_aba',disposition='KEEP_PRIVATE_CACHE_DIAGNOSTIC' if r['observed']['all_hot_samples_below_all_controls'] else 'RETAIN_UNCACHED_C113')
    except Exception as e:r.pop('observed',None);r.update(completed=False,error_type=type(e).__name__,error=str(e)[:640]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8192:].encode())
    r['attempt_wall_s']=time.monotonic()-start;b=prev.encode(r);need(len(b)<262144,'oversized bounded receipt');c.write_new(ROOT/'receipt.json',b);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
