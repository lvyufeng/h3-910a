"""C116: replace ONLY the 50 attention input-domain checks in a C113 full forward.

C93's sealed scanner consumes four distinct contiguous Half banks [1,56,12992,128].
It cannot replace any of the 2600 INT8 projection/activation-scale computations.
Baseline and restored use C113.domain unchanged. In the middle leg the C93 scan
rejects invalid IEEE magnitude codes prior to FA, including padding; C92's
conservative FP32 Cube envelope (not just the nominal 16384 threshold) decides
when an independent fresh C92 per-head/per-tile bound is required. No bound cache.
One dual-guard full warmup, including each site's C113 sample/residual check;
then 2 original, 2 fast, 2 restored full forwards. The timer includes embedding,
weight packing + H2D, 50 fresh guards, 2600 INT8 and 45 C79 + 5 C109 calls,
both output heads, fences. Whole final residual and both full logits are checked
outside the clock against C113's fused audit and fused lean (NOT its dense peer).
No retry or enrollment on a partial/failed/missing C113. No generation NFEs.
"""
from __future__ import annotations
import argparse, ctypes, json, math, os, re, signal, statistics, sys, time, traceback, warnings
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
if __package__:
    from . import c113_full_fused_dit as parent, c97_warm_dit as guards
else:
    import c113_full_fused_dit as parent, c97_warm_dit as guards
core,c,ref,ls,base,prev,need=parent.core,parent.c,parent.ref,parent.ls,parent.base,parent.prev,parent.need
scanned=guards.scanned
RUN='e2e20261210c116'; ROOT=core.folder('c116'); ADMISSION='c116-admission.json'; LIMIT,MARGIN=1500,1640
PHASES=('dual_guard_warmup','original_1','original_2','fast_1','fast_2','restored_1','restored_2')
FROZEN={**parent.FROZEN,'c113_full_fused_dit.py':'d2ebb00c9d13e3f532bcdcc6d1d134aed6236fda7a0657f74cb5d5c7b79682e2','c97_warm_dit.py':'76cbd455f7e06c5afe08e10a86d5f61ff0a62c7e2d8bad796ce089095b79eee9','c93_guard_witness.py':'64c40976442de00f04c53082a9fe9052535ace1aeb368dc74ceb61ce0471dc37'}
FIXED={**parent.PINS,**guards.SCAN_PINS,'guard_object':scanned.OBJ,'guard_metadata':scanned.META}

def review(raw,pin):
    need(type(raw) is bytes and len(raw)<=4096 and core.is_sha(pin) and core.h(raw)==pin,'unbound C116 admission')
    def unique(pairs):
        d=dict(pairs);need(len(d)==len(pairs),'duplicate admission field');return d
    d=json.loads(raw,object_pairs_hook=unique)
    need(set(d)==set(FIXED)|{'c113_gate','c113_receipt'} and all(d[k]==v for k,v in FIXED.items()) and all(core.is_sha(s) for s in d.values()) and len(set(d.values()))==len(d),'HOLD: genuine independent C113 gate/receipt plus exact C93/C109 lineage required');return d

def key_outputs(w):return w['video'],w['audio'],w['final_live_sha256'],w['final_all_sha256']

def audit_outputs(w):return w['video'],w['audio'],w['layers'][-1]['output_sha256'],w['layers'][-1]['all_rows_sha256']

def accepted113(raw,pin,h100,clean45):
    z=core.original(raw,pin);need(z.get('completed') is True and z.get('run_id')==parent.RUN and z.get('parent')==parent.RUN and z.get('phase')=='two_audits_two_matched_single_observations' and z.get('actual_full_returns')==4 and z.get('actual_int8_launches')==10400 and z.get('reviewed')==parent.PINS and z['runtime']['process_math_modes_restored'] is True,'HOLD: C113 did not yield its two audited + two matched full returns')
    need(not z['generation_nfe'] and z['weights']==ls.bp.FULL_SHA and z['packing']==h100['packing'] and z['input_live_sha256']==core.PRE and z['head_weight_sha256']==h100['head_weight_sha256'] and z['position_sha256']==ref.PACK_PINS['fp32_position_sha256'] and z['head_clocks']==h100['head_clocks'] and z['model_times']==h100['model_times'] and z['fixture_seed']==ref.SEED,'C113 fixture/weights changed')
    walks=z['walks'];need(set(walks)==set(parent.SCHEDULE) and z['observed_pair']==parent.check_pair(walks) and z['staging']['fills']==[1]*10+[4]*40 and z['staging']['registrations']==4 and z['staging']['marker_count']==200,'incomplete original C113 stages');a,b=walks['fused_first'],walks['fused_repeat'];core.compare_walks(a,b)
    for i,w in enumerate((a,b)):
        need(w['int8']==2600 and w['raw_c79']==45 and w['raw_c109']==5 and (w['poison_raw_c109'],w['extra_dense_mm'])==((5,parent.DENSE_MM) if i==0 else (0,0)) and w['fills']==[0]*10+[1]*40 and w['h2d_bytes']==parent.H2D and w['peak_reserved']<=ref.LIMIT,'C113 missing raw work, mask or staging proof')
        for j,row in enumerate(w['layers']):
            d=row['domain'];need(d['certified'] is True and d['cube_upper']<=base.LIMIT_QK and row['score_abs_bound']==d['cube_upper'] and a['layers'][j]['domain']==d,'uncertified C113 reference')
            if j<45:need(all(row[k]==h100['walks']['first']['layers'][j][k] for k in (*base.REPLAY,'domain','score_abs_bound')),'changed C113/C100 prefix')
            else:
                need(row['secondary_oracle']['passed'] is True and row['lse_oracle']['all_finite'] is True and row['lse_oracle']['violations']==0 and row['oracle']['words']==row['secondary_oracle']['words']==3328 and all(core.is_sha(row[k]) and row[k]==a['layers'][j][k] for k in ('all_o_sha256','all_lse_sha256')),'missing independent tail oracle/repeat')
                if not i:need((row['poison_o_sha256'],row['poison_lse_sha256'])==(row['all_o_sha256'],row['all_lse_sha256']),'missing original all-word poison check')
                if j==45:need(all(row[k]==clean45[k] for k in ('all_o_sha256','all_lse_sha256','sample_sha256')),'C109 site differs')
    for checked,original in ((walks['fused_lean'],a),(walks['dense_lean'],h100['walks']['first'])):
        need(key_outputs(checked)==audit_outputs(original) and checked['peak_reserved']<=ref.LIMIT and all(u['domain']==v['domain'] for u,v in zip(checked['layers'],original['layers'])),'wrong C113 backend-specific outputs, certificate, or resource scope')
    need(z['staging']['full_sha256']==ls.bp.FULL_SHA and (z['compiled'],z['full_clip'],z['cuda_compared'],z['production_admitted'])==(False,False,False,False),'C113 scope or checkpoint mismatch');return z

def prereqs(auth):
    import round43_cases as cs
    need(auth() is True and cs.CASES.get('c116',())[:3]==('c116_lean_fused_guard',LIMIT,MARGIN) and cs.parent('c116')==RUN,'C116 not separately admitted');issue=cs.comment('c116');files=set(cs.files('c113'))|set(cs.files('c93'))|{'c97_warm_dit.py','c116_lean_fused_guard.py',ADMISSION}
    need(files==set(cs.files('c116')) and re.fullmatch('[1-9][0-9]+',issue) and issue not in {cs.comment(k) for k in ('c113','c93','c109')},'registration/manifest');gate=json.loads(c.read_small(ROOT/'execution-gate.json',16384,private=True));src=prev.bind_gate(gate,'c116',RUN,issue,FROZEN);need(set(src)==files,'execution gate inventory');pins=review(c.read_small(ROOT/ADMISSION,4096,private=True),src[ADMISSION]);docs={}
    def read(key,name,cap):return c.read_generated(core.folder(key)/name,cap,root=core.folder(key))
    for key,par in (('c93','e2e20261210c85'),('c113',parent.RUN)):
        pg=core.original(read(key,'execution-gate.json',16384),pins[key+'_gate']);ss=prev.bind_gate(pg,key,par,cs.comment(key),{n:v for n,v in FROZEN.items() if n in cs.files(key)});need(set(ss)==set(cs.files(key)) and all(src[n]==v for n,v in ss.items() if n!='round43_cases.py') and datetime.fromisoformat(gate['lease']['claimed_at'])>datetime.fromisoformat(pg['lease']['claimed_at']),'different sources/lease for '+key)
        raw=read(key,'receipt.json',262144)
        if key=='c93':guards.check_c93(core.original(raw,pins['c93_receipt']))
        else:
            need(parent.review(read(key,parent.ADMISSION,4096),ss[parent.ADMISSION])==parent.PINS,'C113 admission');h100=parent.plan107.accepted100(read('c100','receipt.json',262144));clean=parent.accepted109(read('c109','receipt.json',262144),h100);docs=accepted113(raw,pins['c113_receipt'],h100,clean)
    for mod in (parent,guards,scanned,parent.site,parent.plan107):
        f=Path(mod.__file__);need(f.resolve()==ROOT/f.name and core.h(c.read_small(ROOT/f.name,131072,private=True))==FROZEN[f.name],'nonprivate/changed import')
    need(auth(),'expired after approvals');return pins,docs

def select(t,op,scan,q,k,v,n_pad,phase,expected,row):
    """One guard policy selection FOR ATTENTION ONLY. Neither result can be used as an INT8 scale."""
    need(phase in PHASES and n_pad==2 and op.guard(),'invalid guard call');dual=phase=='dual_guard_warmup';fast=phase.startswith('fast_');start=scan.calls
    if not fast:scaled=parent.domain(op,q,k,v,n_pad,row)
    if dual or fast:
        qscaled,cert=guards.checked_domain(t,q,k,v,scan,op.guard)
        if dual:need(t.equal(scaled.view(t.int16),qscaled.view(t.int16)) and row['domain']==cert,'different scaled query words or C92 certificate')
        row.update(domain=cert,score_abs_bound=cert['cube_upper']);scaled=qscaled
    need(scan.calls-start==int(dual or fast) and row['domain']==expected,'wrong guard hits or C113 reference certificate (never reuse bound)');return scaled

def trial(t,st,io,disp,p,inputs,md,cl,op,scan,phase,w,control):
    ng=t.npu;dual=phase=='dual_guard_warmup';scan0=scan.calls;i0=len(disp.calls);h2d=st.stats['h2d_bytes'];f0=st.stats['fills'][:];pk=st.stats['layout_read_pack_s'];cp=st.stats['h2d_submit_sync_s'];ng.reset_peak_memory_stats(0);ng.synchronize();start=time.perf_counter_ns();h=io.embed(p.layout,*inputs);aux=core.fixture.prepare_inputs(t,st,h,md);ng.synchronize();entry=time.perf_counter_ns();rows=w['layers']=[];c79=c109=0
    if dual:need(core.residual_words(t,h)[0]==core.PRE,'embedding differs')
    for i,expected in enumerate(control['layers']):
        idx=len(disp.calls);row={'index':i};rows.append(row)
        def att(q,k,v,n_pad):
            nonlocal c79,c109
            need('domain' not in row and tuple(disp.calls[idx:])==core.KERNEL_ORDER[:13],'incomplete QKV or repeated FA');s=select(t,op,scan,q,k,v,n_pad,phase,expected['domain'],row);sym=core.SYMBOL if i<45 else parent.site.SYM;out=parent.raw_call(op,op.handle if i<45 else op.fused,sym,s,k,v);c79+=int(i<45);c109+=int(i>=45)
            if dual:
                obs=t.stack([out[0,hd,j] for hd,j in core.ANCHORS]).cpu().contiguous().numpy();row['sample_sha256']=core.h(obs);need(row['sample_sha256']==expected['sample_sha256'],'C113 audited attention rows changed')
                if i>=45:need(parent.site.old.whole_stats(t,out,op.buf['l'])==(expected['all_o_sha256'],expected['all_lse_sha256']),'full tail O or LSE drift')
            return out
        with st.layer(i) as layer:y,_,counts=core.lb._once(t,layer,h,*aux,att,tile=1024,collect=False,poison=False)
        need(row.get('domain')==expected['domain'] and counts==dict.fromkeys(core.lb.OPS,13) and tuple(disp.calls[idx:])==core.KERNEL_ORDER,'lost projection or guard');h=y
        if dual:
            lh,ah=core.residual_words(t,h);row.update(live_sha256=lh,all_sha256=ah);need((lh,ah)==(expected['output_sha256'],expected['all_rows_sha256']),'changed layer '+str(i))
    ng.synchronize();back=time.perf_counter_ns();v,a=io.finish(p.layout,h,cl);ng.synchronize();end=time.perf_counter_ns();live,allrows=core.residual_words(t,h);w.update(video=ref.fp32_receipt(t,v),audio=ref.fp32_receipt(t,a),final_live_sha256=live,final_all_sha256=allrows,wall_ns=end-start,embedding_and_metadata_ns=entry-start,backbone_ns=back-entry,heads_ns=end-back,guard_scans=scan.calls-scan0,raw_c79=c79,raw_c109=c109,int8=len(disp.calls)-i0,h2d_bytes=st.stats['h2d_bytes']-h2d,fills=[a-b for a,b in zip(st.stats['fills'],f0)],peak_reserved=ng.max_memory_reserved(0),peak_allocated=ng.max_memory_allocated(0),layout_read_pack_s=st.stats['layout_read_pack_s']-pk,h2d_submit_sync_s=st.stats['h2d_submit_sync_s']-cp,dual_qualification=dual,refined_sites=[z['index'] for z in rows if z['domain']['method']!='global']);need(key_outputs(w)==audit_outputs(control) and (c79,c109,w['int8'])==(45,5,2600) and w['guard_scans']==(50 if dual or phase.startswith('fast_') else 0) and w['fills']==[0]*10+[1]*40 and w['h2d_bytes']==parent.H2D and w['peak_reserved']<=ref.LIMIT,'guard counts, HBM, staging or full return mismatch')

def summarize(passes,control):
    need(tuple(passes)==PHASES,'incomplete predeclared A/B/A');out={}
    for tag,w in passes.items():
        dual=tag==PHASES[0];need(w['dual_qualification'] is dual and w['guard_scans']==(50 if dual or tag.startswith('fast_') else 0) and w['int8']==2600 and w['h2d_bytes']==parent.H2D and (w['raw_c79'],w['raw_c109'])==(45,5) and w['fills']==[0]*10+[1]*40 and key_outputs(w)==audit_outputs(control),'unmatched measured workload')
        need(w['wall_ns']==w['embedding_and_metadata_ns']+w['backbone_ns']+w['heads_ns'] and type(w['wall_ns']) is int and w['wall_ns']>0,'clock accounting')
        if not dual:out.setdefault(tag.split('_')[0],[]).append(w['wall_ns']*1e-9)
    faster=max(out['fast'])<min(out['original']+out['restored']);return dict(samples_s=out,median_s={k:statistics.median(v) for k,v in out.items()},all_fast_samples_below_both_controls=faster,warm_service_P95_available=False,full_clip_claim=False)

def measure(t,npu,lib,auth,pins,z,r,deadline):
    need(auth() and (pins,z)==prereqs(auth),'inputs changed');walks=z['walks'];control=walks['fused_first'];unit=max(walks['fused_lean']['complete_checked_s'],walks['fused_lean']['wall_ns']/1e9)*1.20;warm=max(walks['fused_repeat']['complete_checked_s'],unit)*1.15;need(min(warm,unit)>0 and time.monotonic()+warm+6*unit+115<deadline,'insufficient time for all seven complete walks');r.update(admission=pins,initial_forecast_s={'warmup':warm,'each_timed':unit},passes={},input_live_sha256=core.PRE)
    import conditioning as con
    ls.bp._runtime_guard(t);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});kw,tags,doc=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,doc);del kw,tags;need(p.receipt()==z['packing'],'C113 packing');r.update(packing=p.receipt(),fixture_seed=ref.SEED,weights=ls.bp.FULL_SHA)
    with ExitStack() as ctx,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');handles=[]
        for obj,sym in ((core.object_for({'pins':pins}),core.SYMBOL),(parent.fused_object(parent.PINS),parent.site.SYM)):
            _,path=ctx.enter_context(c.sealed_kernel_object(obj));handle=lib.fa910a_register(os.fsencode(path),sym.encode());need(handle and handle not in handles,'wrong FA handles');handles.append(handle)
        del obj;scan_reg=scanned.sealed(ctx,lib);need(scan_reg[0] not in handles,'scanner/attention handle alias');scan=scanned.p.Scan(t,npu,lib,scan_reg,auth);disp=core._INT8Dispatch(lib);st=ctx.enter_context(ls.open_store(t,npu,disp,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));need(st.stats['full_sha256']==ls.bp.FULL_SHA and st.stats['registrations']==4 and st.stats['marker_count']==200 and st.stats['fills']==[1]*10+[0]*40,'wrong 10+1 store');io=ref._head(st,t,auth);inputs,md,cl=parent.make_inputs(t,p);need(md['live']==core.L and list(cl)==z['head_clocks'] and list(md['times'])==z['model_times'] and core.h(md['position_ids'].cpu().contiguous().numpy())==z['position_sha256'],'different clocks/positions');op=core._Primary(t,npu,lib,handles[0],auth,control['layers'][0]['layer0_full_live_fa_sha256']);op.fused=handles[1];op.guard=auth
        for i,phase in enumerate(PHASES):
            need(auth() and time.monotonic()+((warm+6*unit) if i==0 else (7-i)*unit)+45<deadline,'deadline for complete sequence only');w=r['passes'][phase]={};r['phase']=phase;beg=time.monotonic();trial(t,st,io,disp,p,inputs,md,cl,op,scan,phase,w,control);w['complete_checked_s']=time.monotonic()-beg
            if i:unit=max(unit,1.10*w['complete_checked_s'])
            # Timed legs need certified/qualified proofs but not 300 verbose near-identical dictionaries.
            w['domain_trace_sha256']=core.h(prev.encode([q['domain'] for q in w['layers']]))
            if i:w['layers_verified']=len(w.pop('layers'))
            r['actual_positive_returns']+=1
        need(len(disp.calls)==18200 and scan.calls==150 and st.stats['fills']==[1]*10+[7]*40 and auth(),'A/B/A launch/traffic accounting');r.update(actual_int8_launches=len(disp.calls),actual_guard_scans=scan.calls,staging=st.stats,comparison=summarize(r['passes'],control))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--diagnostic',required=True,action='store_true');ap.parse_args();import round43_cases as cs
    from round43_guard import verified
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong C116 marker');c.write_new(ROOT/'attempt.json',prev.encode(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,parent=cs.parent('c116'),comment=cs.comment('c116'),completed=False,phase='external_admission',generation_nfe=0,actual_positive_returns=0,full_clip=False,cuda_compared=False,compiled=False,production_admitted=False,scope='50 full-QKV attention guards per candidate call; zero INT8 projection or activation-scale changes; one guarded positive fixture, not service or clip throughput');beg=time.monotonic()
    try:
        auth=verified(ROOT,'c116');pins,z=prereqs(auth);so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(core.h(c.read_small(so,4<<20))==ref.OMP,'OMP pin');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={};c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,pins,z,r,beg+LIMIT));need(auth() and r['runtime']['process_math_modes_restored'] is True and time.monotonic()<beg+LIMIT,'runtime/lease restoration');r.update(completed=True,phase='guard_aba_returned',disposition='KEEP_PRIVATE_GUARD_DIAGNOSTIC' if r['comparison']['all_fast_samples_below_both_controls'] else 'RETAIN_C113_GUARD')
    except Exception as e:r.pop('comparison',None);r.update(completed=False,error_type=type(e).__name__,error=str(e)[:640]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8192:].encode())
    r['attempt_wall_s']=time.monotonic()-beg;data=prev.encode(r);need(len(data)<262144,'oversize C116 receipt');c.write_new(ROOT/'receipt.json',data);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
