"""C113: fresh one-worker comparison, only after the real C109 lowered object.

No C105 object exists; this is NOT enrollment of C107, and not a retry of
C105. 0..44 replay the same sealed C79 with genuine C100 intermediate words.
45..49 use only the preregistered sealed C109 object and current Q/K/V. Run
two independent fully audited walks, masking the two invalid keys in every
first-leg tail block (clean vs poison separate from actual model calls), then
one matched C100-dense and one C113-fused positive FP32 dual-head forward.
Compare final complete words only to that implementation's independent audit.
No oracle supplied as model output, shared SDK changes, on-target compilation,
activation archive, cache policy change, or latency/quality/throughput claim.

Manifest: exactly files(c109) plus c107_confirmed_dit.py (pure helpers only),
c113_full_fused_dit.py and c113-admission.json. Fresh c113 parent, 1500/1640s,
18 explicit pins; C105 native-log and failed gate are negative history only.
"""
from __future__ import annotations
import argparse, ctypes, json, math, os, re, signal, sys, time, traceback, warnings
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
if __package__:
    from . import c109_tail_layout as site, c107_confirmed_dit as plan107
else:
    import c109_tail_layout as site, c107_confirmed_dit as plan107
q100,base,core,c,ls,ref,prev,need=plan107.q100,plan107.base,plan107.core,plan107.c,plan107.ls,plan107.ref,plan107.prev,plan107.need
SCHEDULE,H,N,L,D,H2D,DENSE_MM,METRIC_FIELDS=plan107.SCHEDULE,core.H,core.N,core.L,core.D,plan107.H2D,plan107.DENSE_MM,plan107.METRIC_FIELDS
RUN='e2e20261210c113';ROOT=core.folder('c113');ADMISSION='c113-admission.json';LIMIT,MARGIN=1500,1640
PINS={**site.PINS,'c109_receipt':'402911023934b3930a0451177ee53571c7d72f3dfc4e8b55f9b51906e6213a80','c109_gate':'355b38573a5d63936162e6f39bf593b8c4744919ef47789c3d3945fbe0dba161','c109_object':'a8c3af6faa401b6b241be3a77595c8df8cd11f6a1e00a802c2d67ae305799b69','c109_metadata':'9989086c0b6f6ec25137b2bb034229a526aba6bbf89da3f67d2500474afceaff'}
FROZEN={**plan107.FROZEN,'c109_tail_layout.py':'059fbb44347c68754c2e7f7827c5e04de4d1b287a1b0886dfb5fa6544cda8048','c107_confirmed_dit.py':'10a213e06f75ad41ebd8797fa670babecc2489080c2cbc45a62d8a1a6c22bea0'}
SOFT109='997f4cc973b8d3d03a972a5b50863c4afa3c15844017916bf6cb0b76f4a6e5e8';GATE_COMMENT='7587596418'
raw_call,domain,make_inputs,plan=plan107.raw_call,plan107.domain,plan107.make_inputs,plan107.plan

def review(raw,source_pin):
    need(type(raw) is bytes and len(raw)<=4096 and core.is_sha(source_pin) and core.h(raw)==source_pin,'unbound C113 admission')
    def unique(p):
        v=dict(p);need(len(v)==len(p),'duplicate C113 pin');return v
    pins=json.loads(raw,object_pairs_hook=unique);need(pins==PINS and len(pins)==len(set(pins.values()))==18,'need all 18 exact externally reviewed pins');return pins

def accepted109(raw,hist):
    """Only consume the actual successful site receipt; no variable success SHA."""
    d=core.original(raw,PINS['c109_receipt']);need(d['completed'] is True and d['run_id']==d['parent']==site.RUN and d['comment']==GATE_COMMENT and d['phase']=='qualified_c109_single_site' and d['disposition']=='PASS_C109_LAYER45_DIAGNOSTIC_ONLY' and d['runtime']['process_math_modes_restored'] is True and d['reviewed']==site.PINS,'C109 evidence not site-qualified');need(d['prior_failure']['object_produced'] is False and d['prior_failure']['model_calls']==0 and d['prior_failure']['original_log_sha256']==PINS['c105_log'],'C105 must remain rejected')
    a=d['artifact'];expect=dict(symbol=site.SYM,stem='fa_cache/'+site.KEY+'/'+site.KEY,object_sha256=PINS['c109_object'],metadata_sha256=PINS['c109_metadata'],abi=core.ABI,key_seq_limit=L,block_dim=32,kernel_geometry=[1,H,N,D,64,112]);need(a==expect and a['object_sha256'] not in (*core.REJECTED,PINS['c79_object']),'wrong emitted C109 executable')
    build=d['candidate_build'];need(build['private_hooks_restored'] is True and build['forward_sha256']==site.FORWARD and build['source_c105_softmax']==site.ORIGINAL_SOFT and build['softmax_sha256']==SOFT109 and build['lowered_plane_elements']==1024 and all(build[k]==a[k] for k in ('object_sha256','metadata_sha256','symbol')) and len(build['softmax_sites'])>0 and all(x!=y for x,y in build['softmax_sites']) and build['pv_mmad_sites']==[x for ab in build['softmax_sites'] for x in ab],'C109 lowering/build trace differs')
    need(d['weights']==ls.bp.FULL_SHA and d['packing']==hist['packing'] and d['anchors']==[list(x) for x in core.ANCHORS] and (d['prefix_returns'],d['layer45_model_outputs_consumed'],d['int8_launches'])==(45,0,2353),'C109 did not reach the real site');first=hist['walks']['first']['layers'];rows=d['prefix']['layers'];need(len(rows)==45 and all(all(r[k]==first[i][k] for k in (*base.REPLAY,'domain','score_abs_bound')) for i,r in enumerate(rows)),'C109/C100 prefix mismatch')
    cases=d['cases'];need(set(cases)=={'uniform','two_pop','last_valid','signed_cancellation','real45'},'missing C109 controls')
    for name,s in cases.items():
        legs=s['legs'];need(s['passed'] is True and s['domain']['certified'] is True and set(legs)=={'clean','poison','repeat'},'incomplete C109 controls')
        for m in legs.values():
            need(m['all_words']==H*N*D and m['all_query_rows']==H*N and all(core.is_sha(m[k]) and m[k]==legs['clean'][k] for k in ('all_o_sha256','all_lse_sha256','sample_sha256')) and m['lse_oracle']['all_finite'] is True and m['lse_oracle']['violations']==0,'C109 full output/mask repeat')
            for oracle in ('oracle','secondary_oracle'):
                sc=m[oracle];need(sc['passed'] is True and sc['nonfinite']==sc['violations']==0 and sc['words']==len(core.ANCHORS)*D,'C109 accuracy gate')
            if name=='real45':need(len(m['fixed_components'])==2 and all(z['candidate_abs']<=z['unchanged_limit']<z['control_abs'] for z in m['fixed_components']),'did not fix both bad components')
            else:need(m['all_valid_analytic_violations']==0,'analytic C109 control failed')
    z=cases['real45'];cmp=z['c100_comparator'];need(z['domain']==first[45]['domain'] and cmp['all_o_sha256']==first[45]['full_attention_all_words_sha256'] and cmp['sample_sha256']==first[45]['sample_sha256'] and cmp['words']==H*N*D and z['negative_control']==dict(never_returned_to_model=True,oracle_sha256=q100.GOLD45,sample_sha256=q100.BAD_SAMPLE,violations=2),'wrong C100/C92 comparison');return z['legs']['clean']

def registration(cs):
    need(cs.CASES.get('c113',())[:3]==('c113_full_fused_dit',LIMIT,MARGIN) and cs.parent('c113')==RUN,'C113 needs fresh private 1500s case/1640s handoff');issue=cs.comment('c113');files=set(cs.files('c109'))|{'c107_confirmed_dit.py','c113_full_fused_dit.py',ADMISSION};need(set(cs.files('c113'))==files and re.fullmatch('[1-9][0-9]+',issue) and issue not in {cs.comment(k) for k in ('c79','c85','c89','c92','c100','c105','c109')},'C113 registration sources/issue');return issue,files

def prereqs(auth):
    import round43_cases as cs
    need(auth() is True,'expired');comment,files=registration(cs);gate=json.loads(c.read_small(ROOT/'execution-gate.json',16384,private=True));src=prev.bind_gate(gate,'c113',RUN,comment,FROZEN);need(set(src)==files,'C113 inventory');pins=review(c.read_small(ROOT/ADMISSION,4096,private=True),src[ADMISSION]);result={'pins':pins}
    for key,issue,par in (('c100','7586373676',q100.RUN),('c109',GATE_COMMENT,site.RUN)):
        root=core.folder(key);get=lambda n,cap:c.read_generated(root/n,cap,root=root);g=core.original(get('execution-gate.json',16384),pins[key+'_gate']);gs=prev.bind_gate(g,key,par,issue,{k:v for k,v in FROZEN.items() if k in cs.files(key)});need(set(gs)==set(cs.files(key)) and all(src[k]==v for k,v in gs.items() if k!='round43_cases.py') and datetime.fromisoformat(gate['lease']['claimed_at'])>datetime.fromisoformat(g['lease']['claimed_at']),'wrong parent admission/source history or not a fresh lease');b=get('receipt.json',262144)
        if key=='c100':need(q100.review(get(q100.ADMISSION,4096),gs[q100.ADMISSION])==q100.PINS,'C100 review');result['c100']=plan107.accepted100(b)
        else:need(site.review(get(site.ADMISSION,4096),gs[site.ADMISSION])==site.PINS,'C109 review');result['match45']=accepted109(b,result['c100'])
    for mod in (plan107,site,site.old,site.old.limb,q100,base,core):
        f=Path(mod.__file__);need(f.resolve()==ROOT/f.name and core.h(c.read_small(ROOT/f.name,131072,private=True))==src[f.name],'private source mismatch')
    need(auth() is True,'expired after originals');return result

def check_object(obj,md_bytes):
    md=core.original(md_bytes,PINS['c109_metadata']);need(type(obj) is bytes and 0<len(obj)<=8<<20 and core.h(obj)==md['sha256']==PINS['c109_object'] and md['kernelName']==site.SYM and (md['blockDim'],md['fa910a_key_seq_limit'],md['fa910a_kernel_version'])==(32,L,3),'incorrect sealed C109 executable/metadata');return obj

def fused_object(pins):
    need(pins==PINS,'unexpected C113 pins');root=site.ROOT;stem=root/'fa_cache'/site.KEY/site.KEY
    return check_object(c.read_generated(stem.with_suffix('.o'),8<<20,root=root),c.read_generated(stem.with_suffix('.json'),131072,root=root))

# The dispatch, math and timer below are explicit source, not monkeypatched
# C107 execution or validation. Only the generic preflight-free helpers are
# imported from its pinned module. No C105 handle, object or symbol is used.
class Operator(plan107.Operator):
    def call(self,idx,row,q,k,v,*,n_pad):
        if idx<45:return base._Primary.call(self,idx,row,q,k,v,n_pad=n_pad)
        import numpy as np
        need(self.auth() and self.checked==45 and idx in range(45,50),'tail boundary');t=self.t;s=domain(self,q,k,v,n_pad,row)
        if idx==45:
            need(row['input_sha256']==base.STOP and row['domain']==self.compare[45]['domain'],'C109/C100 layer45 ingress changed')
            if self.first:
                d={};tmp=q100._dense(t,s,k,v,L,self.guard,d,qt=q100.QT,kt=q100.KT,mm=q100.wide._mm);row['dense_warm_control']=dict(sha256=q100.full_words(tmp),wide_mm_calls=d['wide_mm_calls']);del tmp;need(row['dense_warm_control']==dict(sha256=self.compare[45]['full_attention_all_words_sha256'],wide_mm_calls=DENSE_MM),'C100 warm control differs');self.warmed=True
        y=raw_call(self,self.fused,site.SYM,s,k,v);o,lh=site.old.whole_stats(t,y,self.buf['l']);got=t.stack([y[0,h,i] for h,i in core.ANCHORS]).cpu().contiguous().numpy();lse=t.stack([self.buf['l'][0,h,i] for h,i in core.ANCHORS]).cpu().contiguous().numpy();gold=core.fixed.fixed(t,q,k,v,core.ANCHORS,L,core.raw.q65.SCALE).cpu().contiguous().numpy();other=core.raw.q65.reference_rows(t,q,k,v,anchors=core.ANCHORS,live=L,scale=core.raw.q65.SCALE).cpu().contiguous().numpy();gl=[]
        for h,i in core.ANCHORS:
            z=core.fixed.tree(t,k[0,h,:L].float()*s[0,h,i].float()[None,:],1);m=z.max();gl.append(m+core.fixed.tree(t,(z-m).exp(),0).log())
        gl=t.stack(gl).cpu().contiguous().numpy();m1=core.raw.q65.metrics(np,got,gold,'real');m2=core.raw.q65.metrics(np,got,other,'real');lm=core.raw.compare_lse(np,lse,gl)
        row.update(all_o_sha256=o,all_lse_sha256=lh,reference_sha256=core.h(gold),sample_sha256=core.h(got),oracle={k:m1.get(k) for k in METRIC_FIELDS},secondary_oracle={k:m2.get(k) for k in METRIC_FIELDS},lse_oracle=lm,fa_launches=1);need(m1['passed'] and m2['passed'] and lm['violations']==0 and lm['all_finite'] and m1['words']==m2['words']==len(core.ANCHORS)*D,'independent tail O/LSE rejected')
        if idx==45:need(all(row[n]==self.site45[n] for n in ('all_o_sha256','all_lse_sha256','sample_sha256')) and row['reference_sha256']==q100.GOLD45,'original C109 actual output changed')
        if self.first:
            # Return independent storage, never the raw buffer being reused for poison.
            saved=y.clone();del y;pk,pv=k.clone(),v.clone();pk[:,:,L:].fill_(64);pv[:,:,L:].fill_(127);need(t.equal(pk[:,:,:L],k[:,:,:L]) and t.equal(pv[:,:,:L],v[:,:,:L]) and bool((pk[:,:,L:]==64).all()) and bool((pv[:,:,L:]==127).all()),'incorrect poison');pp=domain(self,q,pk,pv,n_pad,{});zp=raw_call(self,self.fused,site.SYM,pp,pk,pv);po,pl=site.old.whole_stats(t,zp,self.buf['l']);row.update(poison_o_sha256=po,poison_lse_sha256=pl);need((po,pl)==(o,lh),'masked tail changed full O/LSE');return saved
        return y

def lean(t,st,io,disp,p,inputs,md,cl,op,w,expected,*,dense):
    ng=t.npu;beg=len(disp.calls);ng.synchronize();start=time.perf_counter_ns();h=io.embed(p.layout,*inputs);aux=core.fixture.prepare_inputs(t,st,h,md);ng.synchronize();ent=time.perf_counter_ns();w['layers']=[];raw79=raw109=cubes=0
    for i in range(50):
        k0=len(disp.calls);row=dict(index=i);w['layers'].append(row)
        def att(q,k,v,n_pad):
            nonlocal raw79,raw109,cubes
            need('domain' not in row and tuple(disp.calls[k0:])==core.KERNEL_ORDER[:13],'extra/incomplete QKV');s=domain(op,q,k,v,n_pad,row)
            if dense and i>=45:
                bank={};y=q100._dense(t,s,k,v,L,op.guard,bank,qt=q100.QT,kt=q100.KT,mm=q100.wide._mm);cubes+=bank['wide_mm_calls'];return y
            x=raw_call(op,op.handle if i<45 else op.fused,core.SYMBOL if i<45 else site.SYM,s,k,v);raw79+=int(i<45);raw109+=int(i>=45);return x
        with st.layer(i) as layer:y,_,counts=core.lb._once(t,layer,h,*aux,att,tile=1024,collect=False,poison=False)
        need('domain' in row and counts==dict.fromkeys(core.lb.OPS,13) and tuple(disp.calls[k0:])==core.KERNEL_ORDER,'lost full-layer work');h=y
    ng.synchronize();back=time.perf_counter_ns();v,a=io.finish(p.layout,h,cl);ng.synchronize();end=time.perf_counter_ns();w.update(wall_ns=end-start,embed_and_metadata_ns=ent-start,backbone_ns=back-ent,output_heads_ns=end-back,raw_c79=raw79,raw_c109=raw109,dense_mm=cubes,int8=len(disp.calls)-beg)
    # Host audits only after end. No cross-backend output-hash requirement.
    live,allrows=core.residual_words(t,h);w.update(video=ref.fp32_receipt(t,v),audio=ref.fp32_receipt(t,a),final_live_sha256=live,final_all_sha256=allrows);want=expected['layers'][-1];need((w['video'],w['audio'],live,allrows)==(expected['video'],expected['audio'],want['output_sha256'],want['all_rows_sha256']),'lean return does not equal its own audited reference');need((raw79,raw109,cubes,w['int8'])==(45,0 if dense else 5,5*DENSE_MM if dense else 0,2600),'wrong lean kernel counts')


def check_pair(w):
    a,b=w['dense_lean'],w['fused_lean']
    for z in (a,b):
        need(z['wall_ns']>0 and z['wall_ns']==sum(z[k] for k in ('embed_and_metadata_ns','backbone_ns','output_heads_ns')) and z['h2d_bytes']==H2D and z['int8']==2600 and z['raw_c79']==45 and z['fills']==[0]*10+[1]*40 and len(z['layers'])==50 and all(n['index']==i and n['domain']['certified'] is True and n['domain']['cube_upper']<=base.LIMIT_QK for i,n in enumerate(z['layers'])),'unmatched lean work')
    need((a['raw_c109'],a['dense_mm'],b['raw_c109'],b['dense_mm'])==(0,5*DENSE_MM,5,0),'incorrect backend separation')
    return dict(order=['dense_lean','fused_lean'],observations_per_backend=1,dense_s=a['wall_ns']/1e9,fused_s=b['wall_ns']/1e9,eligible_service_timing=False,parity_or_speedup_claim=False,same_video_sha256=a['video']['sha256']==b['video']['sha256'],same_audio_sha256=a['audio']['sha256']==b['audio']['sha256'])

def measure(t,npu,lib,auth,ad,r,deadline):
    need(auth() is True and prereqs(auth)==ad,'changed preregistration');hist=ad['c100'];budgets=plan(hist,ad['match45']);r.update(forecast_not_timings=budgets.copy(),reviewed=ad['pins'],walks={},fixture_seed=ref.SEED,weights=ls.bp.FULL_SHA)
    need(time.monotonic()+sum(budgets.values())+100<deadline,'insufficient time for setup and all four qualified walks')
    import conditioning as con
    ls.bp._runtime_guard(t);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});q100.wide._runtime(t,auth);dev=t.device('npu:0');r['wide_witness']=q100.wide.witness(t,dev);need(r['wide_witness']==hist['wide_witness'],'wide primitive differs');kw,tags,doc=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,doc);del kw,tags;need(p.receipt()==hist['packing'],'wrong packed fixture');r['packing']=p.receipt()
    with ExitStack() as ctx,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');handles=[]
        for obj,sym in ((core.object_for(ad),core.SYMBOL),(fused_object(ad['pins']),site.SYM)):
            _,path=ctx.enter_context(c.sealed_kernel_object(obj));handle=lib.fa910a_register(os.fsencode(path),sym.encode());need(handle and handle not in handles,'registration failed or aliased');handles.append(handle)
        del obj;disp=core._INT8Dispatch(lib);st=ctx.enter_context(ls.open_store(t,npu,disp,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));need(st.stats['registrations']==4 and st.stats['marker_count']==200 and st.stats['full_sha256']==ls.bp.FULL_SHA and st.stats['fills']==[1]*10+[0]*40,'wrong 10+1 store');io=ref._head(st,t,auth);inputs,md,cl=make_inputs(t,p);need(tuple(md['times'])==tuple(hist['model_times']) and tuple(cl)==tuple(hist['head_clocks']) and md['live']==L and core.h(md['position_ids'].detach().cpu().contiguous().numpy())==ref.PACK_PINS['fp32_position_sha256'],'C100 times/positions');r.update(model_times=md['times'],head_clocks=cl,position_sha256=ref.PACK_PINS['fp32_position_sha256'],input_live_sha256=core.PRE,head_weight_sha256=hist['head_weight_sha256'],memory_before=ls._memory(t,core.lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT));op=Operator(t,npu,lib,*handles,auth,hist,ad['match45']);ng=t.npu
        for i,name in enumerate(SCHEDULE):
            need(auth() and time.monotonic()+sum(budgets[n] for n in SCHEDULE[i:])+45<deadline,'insufficient margin for all remaining preregistered phases');r['phase']=name;w=r['walks'][name]={'forecast_before_phase_s':budgets[name]};op.walk=w;op.checked=0;op.first=i==0;h2d=st.stats['h2d_bytes'];fills=st.stats['fills'][:];k0=len(disp.calls);pack=st.stats['layout_read_pack_s'];copy=st.stats['h2d_submit_sync_s'];ng.reset_peak_memory_stats(0);start=time.monotonic()
            if i<2:
                x=io.embed(p.layout,*inputs);aux=core.fixture.prepare_inputs(t,st,x,md);core.walk(t,st,io,p,x,md,cl,aux,op,w,dispatch=disp);del x,aux;need(op.checked==45 and op.warmed,'unverified prefix/failed dense control');w.update(raw_c79=45,raw_c109=sum(row['fa_launches'] for row in w['layers'][45:]),poison_raw_c109=sum('poison_o_sha256' in row for row in w['layers']),extra_dense_mm=sum(row.get('dense_warm_control',{}).get('wide_mm_calls',0) for row in w['layers']));need(w['raw_c109']==5 and (w['poison_raw_c109'],w['extra_dense_mm'])==((5,DENSE_MM) if i==0 else (0,0)),'unexpected extra comparison work')
                if i==1:
                    first=r['walks'][SCHEDULE[0]];core.compare_walks(first,w);need(all(a['domain']==b['domain'] for a,b in zip(first['layers'],w['layers'])) and all((a['all_o_sha256'],a['all_lse_sha256'])==(b['all_o_sha256'],b['all_lse_sha256']) for a,b in zip(first['layers'][45:],w['layers'][45:])),'full tail O/LSE repeat differs')
            else:lean(t,st,io,disp,p,inputs,md,cl,op,w,hist['walks']['first'] if i==2 else r['walks'][SCHEDULE[0]],dense=i==2)
            ng.synchronize();elapsed=time.monotonic()-start;w.update(complete_checked_s=elapsed,h2d_bytes=st.stats['h2d_bytes']-h2d,fills=[a-b for a,b in zip(st.stats['fills'],fills)],peak_reserved=ng.max_memory_reserved(0),peak_allocated=ng.max_memory_allocated(0),int8=len(disp.calls)-k0,layout_read_pack_s=st.stats['layout_read_pack_s']-pack,h2d_submit_sync_s=st.stats['h2d_submit_sync_s']-copy);need(w['fills']==[0]*10+[1]*40 and w['int8']==2600 and w['h2d_bytes']==H2D and w['peak_reserved']<=ref.LIMIT,'coverage/HBM/traffic');r['actual_full_returns']+=1
            if i==0:budgets['fused_repeat']=max(budgets['fused_repeat'],elapsed*1.05);budgets['fused_lean']=max(budgets['fused_lean'],elapsed*.95)
            if i==1:budgets['fused_lean']=max(budgets['fused_lean'],elapsed*1.05)
        need(auth() and r['actual_full_returns']==4 and len(disp.calls)==10400 and st.stats['fills']==[1]*10+[4]*40,'incomplete schedule');r.update(staging=st.stats,actual_int8_launches=len(disp.calls),observed_pair=check_pair(r['walks']))
    need(auth() and time.monotonic()<deadline,'C113 deadline on cleanup')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--diagnostic',action='store_true',required=True);ap.parse_args();import round43_cases as cs
    from round43_guard import verified
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'C113 marker');c.write_new(ROOT/'attempt.json',prev.encode(dict(pid=os.getpid(),run_id=RUN)));signal.signal(signal.SIGTERM,c.stop_on_term);beg=time.monotonic();r=dict(run_id=RUN,parent=cs.parent('c113'),registration_comment=cs.comment('c113'),completed=False,phase='gate',actual_full_returns=0,generation_nfe=0,full_clip=False,cuda_compared=False,compiled=False,production_admitted=False,scope='post-refiner positive synthetic input; both full FP32 heads, no end-to-end NFE/clip/quality/P95. Explicit work and host metrics, not device-only latency or a speedup recommendation.')
    try:
        auth=verified(ROOT,'c113');a=prereqs(auth);so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(core.h(c.read_small(so,4<<20))==ref.OMP,'unexpected libgomp');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={};c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,a,r,beg+LIMIT));need(auth() and r['runtime']['process_math_modes_restored'] is True and time.monotonic()<beg+LIMIT,'runtime restoration/lease');r.update(completed=True,phase='two_audits_two_matched_single_observations')
    except Exception as e:r.pop('observed_pair',None);r.update(completed=False,error_type=type(e).__name__,error=str(e)[:600]);c.write_new(ROOT/'private-error.txt',__import__('traceback').format_exc()[-8192:].encode())
    r['attempt_wall_s']=time.monotonic()-beg;blob=prev.encode(r);need(len(blob)<262144,'oversize C113 receipt');c.write_new(ROOT/'receipt.json',blob);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())

