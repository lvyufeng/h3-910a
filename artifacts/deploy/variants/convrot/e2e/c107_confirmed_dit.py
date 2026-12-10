"""C107: two audited C79-prefix/C105-tail walks then ONE matched lean C100 and
ONE lean C107 full positive post-refiner call. No C97/C99 dependency, build,
activation cache, CPU model, AV output, speedup decision or service P95. One
site-qualified C105 object is *not* evidence that later layers work. Require
actual C100 and C105 originals and preregistrations, two current-run separate
same-reduction full repeats incl. both real FP32 heads, fresh score-domain
certificate on every attention. Single observations have ordering bias. Publish
no timing comparison if either full return fails its own reference.
"""
from __future__ import annotations
import argparse, ctypes, json, math, os, re, signal, sys, time, warnings
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
if __package__: from . import c105_fused_tail as site
else: import c105_fused_tail as site
q100,base,core,c,ls,ref,prev,need=site.q100,site.base,site.core,site.c,site.ls,site.ref,site.prev,site.need
RUN='e2e20261210c107';ROOT=core.folder('c107');ADMISSION='c107-admission.json';LIMIT,MARGIN=1500,1640
C100='cd5aff5c661ca312a422f7373b36773b128af9aaa910d8c632aad3efbb1dea7d';G100='e5283770b4dd621334f84f280ee0be7ff209ca815ad90287764e6ff7db4c5d03'
H,N,L,D=core.H,core.N,core.L,core.D;H2D=15494369280;DENSE_MM=3*H*math.ceil(N/q100.QT)*math.ceil(L/q100.KT)
SCHEDULE=('fused_first','fused_repeat','dense_lean','fused_lean');ADD=('c105_gate','c105_receipt','c105_object','c105_metadata')
FROZEN={'c105_fused_tail.py':'9f3c3ef0069ac6cc5b8e55f5232c9a351f3345f0b0f3f037bb0bf9ed505be2ba','c105_tik_limb.py':'9ef0d76caf6ba9821d4a83da2cc07279411c91a37efcabdc284b1baab561d6bb','c100_tail_precision.py':site.C100_SRC}
GENERATED=('260a9eb9372994f40323c7607ea1c0dcb2fdd98a5fd85c7ebbc6d94b29c8e159','8aaf5b0b52a64cf0df57944ce803eebfcb5509064244be6cc25e0033838ba124')
METRIC_FIELDS=('words','passed','max_abs','max_row_rrmse','violations','nonfinite','real_row_rrmse_violations')

def review(raw,external):
    need(type(raw) is bytes and len(raw)<=4096 and core.is_sha(external) and core.h(raw)==external,'unbound C107 approval')
    def pairs(p):
        d=dict(p);need(len(p)==len(d),'duplicate approved field');return d
    d=json.loads(raw,object_pairs_hook=pairs);fixed={**q100.PINS,'c100_receipt':C100,'c100_gate':G100}
    need(set(d)==set(fixed)|set(ADD) and all(d[n]==h for n,h in fixed.items()) and all(core.is_sha(h) for h in d.values()) and len(set(d.values()))==len(d),'HOLD: need reviewed 16 distinct C79/C85/C89/C92/C100/C105 parent/object pins');return d

def accepted100(raw):
    z=core.original(raw,C100);site.passed_c100(raw);need(z['successful_int8_launches']==5200 and z['total_returning_c79_calls']==90 and z['head_weight_sha256']=={k:v[2] for k,v in ref.dit.PINS.items()} and z['fixture_seed']==ref.SEED and z['staging']['fills']==[1]*10+[2]*40 and z['staging']['full_sha256']==ls.bp.FULL_SHA,'different C100 full fixture/staging');ref.check_plan(z['packing'])
    for w in z['walks'].values():
        need(w['h2d_bytes']==H2D and w['prefix_layers_replayed']==45 and w['dense_tail_wide_mm_calls']==5*DENSE_MM and w['successful_int8_launches']==2600,'incomplete C100');need(all(y['second_oracle']['passed'] and y['backend']==q100.BACKEND for y in w['layers'][45:]),'incomplete genuine C100 tail')
    return z

def accepted105(raw,p,z):
    d=core.original(raw,p['c105_receipt']);need(d.get('completed') is True and d['run_id']==site.RUN and d['phase']=='qualified_single_site' and d['disposition']=='PASS_LAYER45_DIAGNOSTIC_ONLY' and d['runtime']['process_math_modes_restored'] is True and d['reviewed']==site.PINS,'HOLD: C105 did not qualify the actual single site');a=d['artifact'];stem='fa_cache/'+site.limb.KEY+'/'+site.limb.KEY
    need(a==dict(symbol=site.SYM,object_sha256=p['c105_object'],metadata_sha256=p['c105_metadata'],stem=stem,block_dim=32,key_seq_limit=L,kernel_geometry=[1,H,N,D,64,112],abi=core.ABI) and a['object_sha256']==d['candidate_build']['object_sha256'] and a['metadata_sha256']==d['candidate_build']['metadata_sha256'] and a['object_sha256'] not in (*core.REJECTED,p['c79_object']),'C105 executable/geometry mismatch')
    built=d['candidate_build'];need((built['forward_sha256'],built['softmax_sha256'])==GENERATED and built['softmax_sites'] and built['pv_mmad_sites']==[n for pair in built['softmax_sites'] for n in pair],'unreviewed dual PV build')
    need(d['prefix_returns']==45 and d['int8_launches']==2353 and d['layer45_model_outputs_consumed']==0 and d['weights']==ls.bp.FULL_SHA and d['packing']==z['packing'] and d['anchors']==[list(v) for v in core.ANCHORS],'wrong C105 prefix');cases=d['cases'];need(set(cases)==set(core.raw.CASES[:3])|{'signed_cancellation','real45'},'missing C105 controls')
    for name,case in cases.items():
        legs=case['legs'];need(case['passed'] is True and set(legs)=={'clean','poison','repeat'} and case['domain']['certified'] is True,'incomplete site controls');first=legs['clean']
        for m in legs.values():
            need(m['all_words']==H*N*D and m['all_query_rows']==H*N and m['oracle']['passed'] is True and m['secondary_oracle']['passed'] is True and m['lse_oracle']['all_finite'] is True and m['lse_oracle']['violations']==0 and all(core.is_sha(m[k]) and m[k]==first[k] for k in ('all_o_sha256','all_lse_sha256','sample_sha256')),'C105 numerical/whole-word gate')
            if name!='real45':need(m['all_valid_analytic_violations']==0,'invalid synthetic witness')
            else:need(len(m['fixed_components'])==2 and all(x['candidate_abs']<=x['unchanged_limit']<x['control_abs'] for x in m['fixed_components']),'not fixed on genuine failing components')
    real=cases['real45'];b=z['walks']['first']['layers'][45];need(real['domain']==b['domain'] and real['c100_comparator']['all_o_sha256']==b['full_attention_all_words_sha256'] and real['c100_comparator']['sample_sha256']==b['sample_sha256'] and real['negative_control']==dict(sample_sha256=q100.BAD_SAMPLE,violations=2,oracle_sha256=q100.GOLD45,never_returned_to_model=True),'wrong C100/C92 boundary comparison');return real['legs']['clean']

def historical_breakdown(raw):
    """Read-only C100 diagnosis available even if C105 does not qualify. Never lean latency."""
    hist=accepted100(raw);out={}
    for key,z in hist['walks'].items():
        t=z['audited_pass_wall_s'];tail=sum(q['audited_wall_s'] for q in z['layers'][45:]);out[key]=dict(audited_call_s=t,five_audited_tail_layers_s=tail,tail_fraction=tail/t,transfer_bytes=z['h2d_bytes'])
    s=hist['staging'];return dict(receipt_sha256=C100,audited_walks=out,total_store_layout_read_pack_s=s['layout_read_pack_s'],total_store_h2d_submit_sync_s=s['h2d_submit_sync_s'],staging_scope='includes setup and both walks; do not subtract from any one sample',warm_service_latency_known=False)

def prereqs(auth):
    import round43_cases as cs
    need(auth() is True and 'c107' in cs.CASES and cs.CASES['c107'][:3]==('c107_confirmed_dit',LIMIT,MARGIN),'no registered C107 scope/budget');files=set(cs.files('c105'))|{ADMISSION,'c107_confirmed_dit.py'};comment=cs.comment('c107');parent=cs.parent('c107');need(parent in (RUN,site.RUN) and re.fullmatch('[1-9][0-9]+',comment) and comment not in (cs.comment('c100'),cs.comment('c105')) and set(cs.files('c107'))==files,'C107 manifest/comment')
    gate=json.loads(c.read_small(ROOT/'execution-gate.json',16384,private=True));src=prev.bind_gate(gate,'c107',parent,comment,FROZEN);need(set(src)==files,'C107 inconsistent inventory');pins=review(c.read_small(ROOT/ADMISSION,4096,private=True),src[ADMISSION]);result={}
    for key in ('c100','c105'):
        root=core.folder(key);prior=lambda name,cap:c.read_generated(root/name,cap,root=root);g=core.original(prior('execution-gate.json',16384),pins[key+'_gate']);gs=prev.bind_gate(g,key,cs.parent(key),cs.comment(key),{'c100_tail_precision.py':site.C100_SRC});need(set(gs)==set(cs.files(key)) and all(src[n]==h for n,h in gs.items() if n!='round43_cases.py') and datetime.fromisoformat(gate['lease']['claimed_at'])>datetime.fromisoformat(g['lease']['claimed_at']),'requires fresh later lease and identical dependency bytes');blob=prior('receipt.json',262144)
        if key=='c100':result['c100']=accepted100(blob);need(q100.review(prior(q100.ADMISSION,4096),gs[q100.ADMISSION])==q100.PINS,'C100 admission')
        else:result['match45']=accepted105(blob,pins,result['c100']);need(site.review(prior(site.ADMISSION,4096),gs[site.ADMISSION])==site.PINS,'C105 admission')
    for mod in (site,site.limb,q100,base,core):
        f=Path(mod.__file__);need(f.resolve()==ROOT/f.name and core.h(c.read_small(ROOT/f.name,131072,private=True))==src[f.name],'nonprivate/unverified source')
    result['pins']=pins;return result

def fused_object(pins):
    root=site.ROOT;stem=root/'fa_cache'/site.limb.KEY/site.limb.KEY;obj=c.read_generated(stem.with_suffix('.o'),8<<20,root=root);md=core.original(c.read_generated(stem.with_suffix('.json'),131072,root=root),pins['c105_metadata']);need(core.h(obj)==md['sha256']==pins['c105_object'] and md['kernelName']==site.SYM and md['blockDim']==32 and (md['fa910a_key_seq_limit'],md['fa910a_kernel_version'])==(L,3),'wrong on-disk C105 object');return obj

def make_inputs(t,p):
    g=t.Generator(device='cpu').manual_seed(ref.SEED);dev=t.device('npu:0');l=p.layout
    dims=((l.text,5376),(l.cond,96),(l.audio,32),(l.video,96));xs=tuple((t.randn(sh,device='cpu',generator=g,dtype=t.float32).to(dev)*.125).contiguous() for sh in dims)
    sigma=.437;b=sigma/(12.+sigma*(1.-12.));md,cl=p.step(1.-sigma,1.-3.*b/(1.+2.*b),.999,p.position_on(dev));return xs,md,cl

def raw_call(op,handle,sym,scaled,k,v):
    t=op.t;ng=t.npu;need(op.guard() and int(ng.current_stream().npu_stream)==op.stream and ng.current_device()==0,'expired/changed stream')
    for n,x in zip(('q','k','v'),(scaled,k,v)):core.raw.f64.copy_to_nz(x,op.buf[n],core.raw.G)
    op.buf['o'].fill_(float('nan'));op.buf['l'].fill_(float('nan'));tr={};args=(handle,sym.encode(),32,*(op.buf[n].data_ptr() for n in core.raw.f64.BODY));core.raw.f64.FenceBridge(op.lib,ng.synchronize,args,op.stream,before=True,after=True,trace=tr).fa910a_launch(*args,ctypes.c_void_p(op.stream));ng.synchronize();need(tr==dict(pre_torch_fence=True,pre_raw_stream_sync_rc=0,launch_rc=0,post_raw_stream_sync_rc=0),'raw launch/fence failed');out=core.raw.f64.torch_unpack(op.buf['o'],core.raw.G);need(bool(out.isfinite().all()) and bool(op.buf['l'].isfinite().all()),'nonfinite/incomplete full O/LSE');return out

def domain(op,q,k,v,n_pad,row):
    t=op.t;need(n_pad==2 and op.guard() and all(x.shape==core.raw.G.shape and x.device==t.device('npu:0') and x.dtype==t.float16 and x.is_contiguous() and bool(x.isfinite().all()) for x in (q,k,v)),'wrong QKV');s=(q*core.raw.q65.SCALE).contiguous();need(bool(s.isfinite().all()),'nonfinite scaled Q');d=row['domain']={};base.certify(t,s,k,op.guard,d,live=L);row['score_abs_bound']=d['cube_upper'];return s

class Operator(base._Primary):
    """Use immutable C92 prefix code in audited walks, fresh certificates always."""
    def __init__(self,t,npu,lib,orig,fused,auth,hist,site45):
        first=hist['walks']['first'];super().__init__(t,npu,lib,orig,auth,dict(first=first['layers'][0]['layer0_full_live_fa_sha256'],prior=hist),{});self.fused=fused;self.site45=site45;self.compare=first['layers'];self.first=False;self.warmed=False
    def prefix_guard(self):
        need(self.guard() is True,'lease expired');rows=self.walk.get('layers',[])
        while self.checked<min(len(rows),45) and 'output_sha256' in rows[self.checked]:
            i=self.checked;need(all(rows[i][k]==self.compare[i][k] for k in (*base.REPLAY,'domain','score_abs_bound')),'original C100 prefix mismatch at '+str(i));self.checked+=1
        return True
    def call(self,idx,row,q,k,v,*,n_pad):
        if idx<45:return super().call(idx,row,q,k,v,n_pad=n_pad)
        import numpy as np
        need(self.auth() and self.checked==45 and idx in range(45,50),'tail boundary');t=self.t;s=domain(self,q,k,v,n_pad,row)
        if idx==45:
            need(row['input_sha256']==base.STOP and row['domain']==self.compare[45]['domain'],'C105/C100 layer45 ingress changed')
            if self.first:
                d={};tmp=q100._dense(t,s,k,v,L,self.guard,d,qt=q100.QT,kt=q100.KT,mm=q100.wide._mm);row['dense_warm_control']=dict(sha256=q100.full_words(tmp),wide_mm_calls=d['wide_mm_calls']);del tmp;need(row['dense_warm_control']==dict(sha256=self.compare[45]['full_attention_all_words_sha256'],wide_mm_calls=DENSE_MM),'C100 warm control differs');self.warmed=True
        y=raw_call(self,self.fused,site.SYM,s,k,v);o,lh=site.whole_stats(t,y,self.buf['l']);got=t.stack([y[0,h,i] for h,i in core.ANCHORS]).cpu().contiguous().numpy();lse=t.stack([self.buf['l'][0,h,i] for h,i in core.ANCHORS]).cpu().contiguous().numpy();gold=core.fixed.fixed(t,q,k,v,core.ANCHORS,L,core.raw.q65.SCALE).cpu().contiguous().numpy();other=core.raw.q65.reference_rows(t,q,k,v,anchors=core.ANCHORS,live=L,scale=core.raw.q65.SCALE).cpu().contiguous().numpy();gl=[]
        for h,i in core.ANCHORS:
            z=core.fixed.tree(t,k[0,h,:L].float()*s[0,h,i].float()[None,:],1);m=z.max();gl.append(m+core.fixed.tree(t,(z-m).exp(),0).log())
        gl=t.stack(gl).cpu().contiguous().numpy();m1=core.raw.q65.metrics(np,got,gold,'real');m2=core.raw.q65.metrics(np,got,other,'real');lm=core.raw.compare_lse(np,lse,gl)
        row.update(all_o_sha256=o,all_lse_sha256=lh,reference_sha256=core.h(gold),sample_sha256=core.h(got),oracle={k:m1.get(k) for k in METRIC_FIELDS},secondary_oracle={k:m2.get(k) for k in METRIC_FIELDS},lse_oracle=lm,fa_launches=1);need(m1['passed'] and m2['passed'] and lm['violations']==0 and lm['all_finite'] and m1['words']==m2['words']==len(core.ANCHORS)*D,'independent tail O/LSE rejected')
        if idx==45:need(all(row[n]==self.site45[n] for n in ('all_o_sha256','all_lse_sha256','sample_sha256')) and row['reference_sha256']==q100.GOLD45,'original C105 actual output changed')
        if self.first:
            # Return independent storage, never the raw buffer being reused for poison.
            saved=y.clone();del y;pk,pv=k.clone(),v.clone();pk[:,:,L:].fill_(64);pv[:,:,L:].fill_(127);need(t.equal(pk[:,:,:L],k[:,:,:L]) and t.equal(pv[:,:,:L],v[:,:,:L]) and bool((pk[:,:,L:]==64).all()) and bool((pv[:,:,L:]==127).all()),'incorrect poison');pp=domain(self,q,pk,pv,n_pad,{});zp=raw_call(self,self.fused,site.SYM,pp,pk,pv);po,pl=site.whole_stats(t,zp,self.buf['l']);row.update(poison_o_sha256=po,poison_lse_sha256=pl);need((po,pl)==(o,lh),'masked tail changed full O/LSE');return saved
        return y

def lean(t,st,io,disp,p,inputs,md,cl,op,w,expected,*,dense):
    ng=t.npu;beg=len(disp.calls);ng.synchronize();start=time.perf_counter_ns();h=io.embed(p.layout,*inputs);aux=core.fixture.prepare_inputs(t,st,h,md);ng.synchronize();ent=time.perf_counter_ns();w['layers']=[];raw79=raw105=cubes=0
    for i in range(50):
        k0=len(disp.calls);row=dict(index=i);w['layers'].append(row)
        def att(q,k,v,n_pad):
            nonlocal raw79,raw105,cubes
            need('domain' not in row and tuple(disp.calls[k0:])==core.KERNEL_ORDER[:13],'extra/incomplete QKV');s=domain(op,q,k,v,n_pad,row)
            if dense and i>=45:
                bank={};y=q100._dense(t,s,k,v,L,op.guard,bank,qt=q100.QT,kt=q100.KT,mm=q100.wide._mm);cubes+=bank['wide_mm_calls'];return y
            x=raw_call(op,op.handle if i<45 else op.fused,core.SYMBOL if i<45 else site.SYM,s,k,v);raw79+=int(i<45);raw105+=int(i>=45);return x
        with st.layer(i) as layer:y,_,counts=core.lb._once(t,layer,h,*aux,att,tile=1024,collect=False,poison=False)
        need('domain' in row and counts==dict.fromkeys(core.lb.OPS,13) and tuple(disp.calls[k0:])==core.KERNEL_ORDER,'lost full-layer work');h=y
    ng.synchronize();back=time.perf_counter_ns();v,a=io.finish(p.layout,h,cl);ng.synchronize();end=time.perf_counter_ns();w.update(wall_ns=end-start,embed_and_metadata_ns=ent-start,backbone_ns=back-ent,output_heads_ns=end-back,raw_c79=raw79,raw_c105=raw105,dense_mm=cubes,int8=len(disp.calls)-beg)
    # Host audits only after end. No cross-backend output-hash requirement.
    live,allrows=core.residual_words(t,h);w.update(video=ref.fp32_receipt(t,v),audio=ref.fp32_receipt(t,a),final_live_sha256=live,final_all_sha256=allrows);want=expected['layers'][-1];need((w['video'],w['audio'],live,allrows)==(expected['video'],expected['audio'],want['output_sha256'],want['all_rows_sha256']),'lean return does not equal its own audited reference');need((raw79,raw105,cubes,w['int8'])==(45,0 if dense else 5,5*DENSE_MM if dense else 0,2600),'wrong lean kernel counts')


def plan(hist,site45):
    """Admission forecast only. Never use projected times as measurements."""
    walks=hist['walks'].values();whole=max(w['audited_pass_wall_s'] for w in walks);tail=max(sum(row['audited_wall_s'] for row in w['layers'][45:]) for w in walks);prefix=max(w['audited_pass_wall_s']-sum(row['audited_wall_s'] for row in w['layers'][45:]) for w in walks);dense45=max(w['layers'][45]['audited_wall_s'] for w in walks);raw=site45['pack_init_raw_unpack_finite_s'];need(all(type(t) in (float,int) and math.isfinite(t) and t>0 for t in (whole,tail,prefix,dense45,raw)),'invalid measured parent forecast')
    # Conservatively keep prefix audits (incl. per-layer output copies) in the
    # lean forecast and include explicit reserves for five unmeasured sites.
    costs=(1.2*(prefix+10*raw+70+dense45),1.2*(prefix+5*raw+50),1.2*(whole+10),1.2*(prefix+5*raw+35));return dict(zip(SCHEDULE,costs))

def check_pair(w):
    a,b=w['dense_lean'],w['fused_lean']
    for z in (a,b):
        need(z['wall_ns']>0 and z['wall_ns']==sum(z[k] for k in ('embed_and_metadata_ns','backbone_ns','output_heads_ns')) and z['h2d_bytes']==H2D and z['int8']==2600 and z['raw_c79']==45 and z['fills']==[0]*10+[1]*40 and len(z['layers'])==50 and all(n['index']==i and n['domain']['certified'] is True and n['domain']['cube_upper']<=base.LIMIT_QK for i,n in enumerate(z['layers'])),'unmatched lean work')
    need((a['raw_c105'],a['dense_mm'],b['raw_c105'],b['dense_mm'])==(0,5*DENSE_MM,5,0),'incorrect backend separation')
    return dict(order=['dense_lean','fused_lean'],observations_per_backend=1,dense_s=a['wall_ns']/1e9,fused_s=b['wall_ns']/1e9,eligible_service_timing=False,parity_or_speedup_claim=False,same_video_sha256=a['video']['sha256']==b['video']['sha256'],same_audio_sha256=a['audio']['sha256']==b['audio']['sha256'])

def measure(t,npu,lib,auth,ad,r,deadline):
    need(auth() is True and prereqs(auth)==ad,'changed preregistration');hist=ad['c100'];budgets=plan(hist,ad['match45']);r.update(forecast_not_timings=budgets,reviewed=ad['pins'],walks={},fixture_seed=ref.SEED,weights=ls.bp.FULL_SHA)
    need(time.monotonic()+sum(budgets.values())+100<deadline,'insufficient time for setup and all four qualified walks')
    import conditioning as con
    ls.bp._runtime_guard(t);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});q100.wide._runtime(t,auth);dev=t.device('npu:0');r['wide_witness']=q100.wide.witness(t,dev);need(r['wide_witness']==hist['wide_witness'],'wide primitive differs');kw,tags,doc=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,doc);del kw,tags;need(p.receipt()==hist['packing'],'wrong packed fixture');r['packing']=p.receipt()
    with ExitStack() as ctx,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');handles=[]
        for obj,sym in ((core.object_for(ad),core.SYMBOL),(fused_object(ad['pins']),site.SYM)):
            _,path=ctx.enter_context(c.sealed_kernel_object(obj));handle=lib.fa910a_register(os.fsencode(path),sym.encode());need(handle and handle not in handles,'registration failed or aliased');handles.append(handle)
        del obj;disp=core._INT8Dispatch(lib);st=ctx.enter_context(ls.open_store(t,npu,disp,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));need(st.stats['registrations']==4 and st.stats['marker_count']==200 and st.stats['full_sha256']==ls.bp.FULL_SHA and st.stats['fills']==[1]*10+[0]*40,'wrong 10+1 store');io=ref._head(st,t,auth);inputs,md,cl=make_inputs(t,p);need(tuple(md['times'])==tuple(hist['model_times']) and tuple(cl)==tuple(hist['head_clocks']) and md['live']==L and core.h(md['position_ids'].detach().cpu().contiguous().numpy())==ref.PACK_PINS['fp32_position_sha256'],'C100 times/positions');r.update(model_times=md['times'],head_clocks=cl,position_sha256=ref.PACK_PINS['fp32_position_sha256'],input_live_sha256=core.PRE,head_weight_sha256=hist['head_weight_sha256'],memory_before=ls._memory(t,core.lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT));op=Operator(t,npu,lib,*handles,auth,hist,ad['match45']);ng=t.npu
        for i,name in enumerate(SCHEDULE):
            need(auth() and time.monotonic()+sum(budgets[n] for n in SCHEDULE[i:])+45<deadline,'insufficient margin for all remaining preregistered phases');r['phase']=name;w=r['walks'][name]={};op.walk=w;op.checked=0;op.first=i==0;h2d=st.stats['h2d_bytes'];fills=st.stats['fills'][:];k0=len(disp.calls);pack=st.stats['layout_read_pack_s'];copy=st.stats['h2d_submit_sync_s'];ng.reset_peak_memory_stats(0);start=time.monotonic()
            if i<2:
                x=io.embed(p.layout,*inputs);aux=core.fixture.prepare_inputs(t,st,x,md);core.walk(t,st,io,p,x,md,cl,aux,op,w,dispatch=disp);del x,aux;need(op.checked==45 and op.warmed,'unverified prefix/failed dense control');w.update(raw_c79=45,raw_c105=sum(row['fa_launches'] for row in w['layers'][45:]),poison_raw_c105=sum('poison_o_sha256' in row for row in w['layers']),extra_dense_mm=sum(row.get('dense_warm_control',{}).get('wide_mm_calls',0) for row in w['layers']));need(w['raw_c105']==5 and (w['poison_raw_c105'],w['extra_dense_mm'])==((5,DENSE_MM) if i==0 else (0,0)),'unexpected extra comparison work')
                if i==1:
                    first=r['walks'][SCHEDULE[0]];core.compare_walks(first,w);need(all(a['domain']==b['domain'] for a,b in zip(first['layers'],w['layers'])) and all((a['all_o_sha256'],a['all_lse_sha256'])==(b['all_o_sha256'],b['all_lse_sha256']) for a,b in zip(first['layers'][45:],w['layers'][45:])),'full tail O/LSE repeat differs')
            else:lean(t,st,io,disp,p,inputs,md,cl,op,w,hist['walks']['first'] if i==2 else r['walks'][SCHEDULE[0]],dense=i==2)
            ng.synchronize();elapsed=time.monotonic()-start;w.update(complete_checked_s=elapsed,h2d_bytes=st.stats['h2d_bytes']-h2d,fills=[a-b for a,b in zip(st.stats['fills'],fills)],peak_reserved=ng.max_memory_reserved(0),peak_allocated=ng.max_memory_allocated(0),int8=len(disp.calls)-k0,layout_read_pack_s=st.stats['layout_read_pack_s']-pack,h2d_submit_sync_s=st.stats['h2d_submit_sync_s']-copy);need(w['fills']==[0]*10+[1]*40 and w['int8']==2600 and w['h2d_bytes']==H2D and w['peak_reserved']<=ref.LIMIT,'coverage/HBM/traffic');r['actual_full_returns']+=1
            if i==0:budgets['fused_repeat']=max(budgets['fused_repeat'],elapsed*1.05);budgets['fused_lean']=max(budgets['fused_lean'],elapsed*.95)
            if i==1:budgets['fused_lean']=max(budgets['fused_lean'],elapsed*1.05)
        need(auth() and r['actual_full_returns']==4 and len(disp.calls)==10400 and st.stats['fills']==[1]*10+[4]*40,'incomplete schedule');r.update(staging=st.stats,actual_int8_launches=len(disp.calls),observed_pair=check_pair(r['walks']))
    need(auth() and time.monotonic()<deadline,'C107 deadline on cleanup')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--diagnostic',action='store_true',required=True);ap.parse_args();import round43_cases as cs
    from round43_guard import verified
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'C107 marker');c.write_new(ROOT/'attempt.json',prev.encode(dict(pid=os.getpid(),run_id=RUN)));signal.signal(signal.SIGTERM,c.stop_on_term);beg=time.monotonic();r=dict(run_id=RUN,parent=cs.parent('c107'),registration_comment=cs.comment('c107'),completed=False,phase='gate',actual_full_returns=0,generation_nfe=0,full_clip=False,cuda_compared=False,compiled=False,production_admitted=False,scope='post-refiner positive synthetic input; both full FP32 heads, no end-to-end NFE/clip/quality/P95. Explicit work and host metrics, not device-only latency or a speedup recommendation.')
    try:
        auth=verified(ROOT,'c107');a=prereqs(auth);so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(core.h(c.read_small(so,4<<20))==ref.OMP,'unexpected libgomp');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={};c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,a,r,beg+LIMIT));need(auth() and r['runtime']['process_math_modes_restored'] is True and time.monotonic()<beg+LIMIT,'runtime restoration/lease');r.update(completed=True,phase='two_audits_two_matched_single_observations')
    except Exception as e:r.pop('observed_pair',None);r.update(completed=False,error_type=type(e).__name__,error=str(e)[:600]);c.write_new(ROOT/'private-error.txt',__import__('traceback').format_exc()[-8192:].encode())
    r['attempt_wall_s']=time.monotonic()-beg;blob=prev.encode(r);need(len(blob)<262144,'oversize C107 receipt');c.write_new(ROOT/'receipt.json',blob);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())

