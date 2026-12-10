"""C121: recover second positive call *at layer 37* of the C119 seascape.

Step 0 stays exactly C112/C119: 45 C79 + 5 dense, original native update.
Step 1 replays 37 passed C79 layers, quarantines C79 once at 37, and uses
C109 on 37..49 only if both full-key references, LSE and pad-poison pass at
each site. No failed or oracle value is a model input. Never retries a
failed step, changes tolerance, decodes, or infers total generation NFE.

Fresh C121 2100/2240. Deliberately separate stores: step 0 is the frozen
implementation. Stage union of C119+C113 manifests, this file and the new
C121 admission. Original times on C119 included one 1136s-scale first leg
and a prefix; budget for the candidate is not a throughput measurement.
"""
from __future__ import annotations
import argparse,ctypes,gc,hashlib,json,os,signal,sys,time,traceback,warnings
from contextlib import ExitStack
from pathlib import Path
from types import FunctionType
if __package__:
    from . import c119_native_update as old,c113_full_fused_dit as fused
else:
    import c119_native_update as old,c113_full_fused_dit as fused
w,core,ref,ls,c=old.c112,fused.core,fused.ref,fused.ls,fused.c
need=old.need;RUN='e2e20261210c121';ROOT=core.folder('c121');LIMIT,MARGIN=2100,2240
FAIL={'receipt':'9e06eccea41ee48af582d5998c497046673650bc7e3e9e7a6b6ef786bb0b8925','gate':'cdf10edf4268a70a2270a3318d161d9ece420d11f64260a353c3c564a7a27129'}
QUAL={'receipt':'8f2a71b402c44ab704d74fe1950cf98779b3aeb188dbd2abc54dc903b09c6240','gate':'55ae8f1bc3de275324bad272b9b75a7facce820a60c37957a3a43b3f188abdce'}
SOURCE={'c119_native_update.py':'4e58891ff8e90f717b90b34b13928aef4e43e7f851d5fafe16bfe55b08cdbc82','c113_full_fused_dit.py':'d2ebb00c9d13e3f532bcdcc6d1d134aed6236fda7a0657f74cb5d5c7b79682e2','c112_local_first_forward.py':old.C112}
PLAN=dict(scope='c121-update1-layer37-fused-recovery',request_sha256=old.REQUEST,steps=2,first_fused_index=37,c119_original=FAIL,c113_original=QUAL,c109_object=fused.PINS['c109_object']);PLAN_SHA='209439e8d8464a709bd0c499db74b9cd3b1c9e0aeec62b537f23285e0f62cc40'
PREFIX='6426ae6e2e42fd71572da158133118ecdf570c6e45cebab794d59fa3cd04de07';INGRESS='3f7d63ecbe4c755aac03da3aad4fc207ae3001cf6abb4fcea05eca2605ff30b4';UPDATED=('313f83a88951ecf48f9f77c40094e2f86d5730aa84523e671002960228d2ef00','de939634a8b539576d860cb7f05082571ba678e129a5060b1cf2985252e8bdaa');METRICS=('passed','words','max_abs','violations','max_row_rrmse')

def digest_json(x):return w.sh((json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode())

def check_failure(raw):
    need(w.sh(raw)==FAIL['receipt'],'different C119 negative');r=w.front.parse(raw);need(r['run_id']==old.RUN and r['request_sha256']==old.REQUEST and r['c119_admission_sha256']==old.PLAN_SHA and r['c112_original']==old.HIST and r['requested_prefix']==2 and r['completed'] is False and r['runtime']['process_math_modes_restored'] is True and r['phase']=='prefix' and r['error']=='layer-specific tree oracle failed' and r['actual_positive_model_returns']==r['sampler_updates']==1 and r['completed_clips']==0,'wrong C119 failure/scope');s0,s1=r['steps'];need(s0['index']==0 and s1['index']==1 and s0['walk']['int8_launches']==2600 and s0['walk']['raw_c79_launches']==45 and s0['walk']['tail_dense_calls']==5 and s0['walk']['tail_wide_mm']==141960 and all(s0['walk'][k]['sha256']==h for k,(_,h) in old.HEADS.items()) and tuple(x['sha256'] for x in s0['next_targets'])==UPDATED and s0['next_step_index']==1 and s0['next_native_clocks_f32le']=='008ade3a8067dd3b77be7f3f','wrong step0/transition');sw=s1['walk'];rows=sw['layers'];need(len(rows)==38 and sw['raw_c79_launches']==38 and digest_json(rows[:37])==PREFIX and rows[37]['input_sha256']==rows[36]['output_sha256']==INGRESS and rows[37]['tree']['passed'] is False and rows[37]['tree']['violations']==1 and rows[37]['tree']['words']==3328 and 'output_sha256' not in rows[37] and 'video' not in sw,'missing measured prefix/stop');return r

def replay(current,history):
    # Independent vector FP32 *sum* is unordered on 910A. C112 and C119
    # physically differed on all 50 reference hashes, but on zero actual or
    # fixed-tree hashes. Skip exact equality for ONLY these two reference
    # fields; require both fresh/live oracle metrics still pass in full.
    for row in (current,history):
        need(all(row[k]['passed'] is True and row[k]['violations']==0 and row[k]['words']==3328 and row[k]['max_row_rrmse']<=core.raw.q65.RRMSE for k in ('tree','vector')) and core.is_sha(row['vector_reference_sha256']),'unqualified replay oracle')
    for k,v in history.items():
        if k not in ('vector','vector_reference_sha256'):need(current[k]==v,'deterministic C119 replay drift at layer '+str(history['index'])+': '+k)
    return {'original_vector':history['vector'],'original_vector_reference_sha256':history['vector_reference_sha256'],'fresh_vector':current['vector'],'fresh_vector_reference_sha256':current['vector_reference_sha256']}


def reviewed(raw):
    need(w.sh(raw)==PLAN_SHA and w.front.parse(raw)==PLAN,'wrong C121 recovery plan');return PLAN

def local(fn):
    need(fn in (w.condition,w.originals,old.load) and old.ROOT==core.folder('c119') and w.ROOT==core.folder('c112'),'wrong immutable history');return FunctionType(fn.__code__,{**fn.__globals__,'RUN':RUN,'ROOT':ROOT},fn.__name__,fn.__defaults__,fn.__closure__)

def prereqs(auth):
    import round43_cases as cs
    files=set(cs.files('c119'))|set(cs.files('c113'))|{'c121_request_fused_steps.py','c121-admission.json'};need(auth() and ROOT==Path.cwd()==Path(__file__).resolve().parent and cs.parent('c121')==RUN and cs.CASES['c121'][:3]==('c121_request_fused_steps',LIMIT,MARGIN) and set(cs.files('c121'))==files,'fresh registered C121 required');g=w.front.parse(c.read_small(ROOT/'execution-gate.json',16384,private=True));src=g['sources'];need(set(src)==files and g['run_id']==RUN and g['scope']=='convrot_ts58_card0_c121' and all(src.get(k)==v for k,v in SOURCE.items()),'changed private C121 gate/worker');reviewed(c.read_small(ROOT/'c121-admission.json',16384,private=True));need(src['c121-admission.json']==PLAN_SHA,'unattested C121 plan');old.reviewed_plan(c.read_small(ROOT/'c119-admission.json',16384,private=True));fused.review(c.read_small(ROOT/fused.ADMISSION,4096,private=True),src[fused.ADMISSION]);pieces={}
    for case,pins in (('c112',old.HIST),('c113',QUAL),('c119',FAIL),('c109',dict(gate=fused.PINS['c109_gate'],receipt=fused.PINS['c109_receipt']))):
        d=core.folder(case);need(c.private_dir(d),'missing historical '+case);gb=c.read_small(d/'execution-gate.json',16384,private=True);r=c.read_generated(d/'receipt.json',262144,root=d);og=w.front.parse(gb);need(w.sh(gb)==pins['gate'] and w.sh(r)==pins['receipt'] and og['run_id']=='e2e20261210'+case and og['scope']=='convrot_ts58_card0_'+case and all(src.get(k)==v for k,v in og['sources'].items() if k!='round43_cases.py'),'original '+case+' or source changed');pieces[case]=r
        if case=='c112':old.admission(r,gb,old.HIST)
    hist=check_failure(pieces['c119']);q=w.front.parse(pieces['c113']);need(q['completed'] and q['phase']=='two_audits_two_matched_single_observations' and q['actual_full_returns']==4 and q['reviewed']==fused.PINS,'missing C113 original fused numerical qualification');need(src[w.ADMISSION]=='5dc570d4289739921d608bd8c3eaccf59d796ab43b0f347e5ebef98689f17333','C112 admission changed');ctrl,key=local(w.originals)(c,auth);need(key==old.REQUEST,'wrong seascape request');fused.accepted109(pieces['c109'],ctrl['c100']);return ctrl,hist


def full_refs(t,q,k,v):
    return (core.fixed.fixed(t,q,k,v,core.ANCHORS,core.L,core.raw.q65.SCALE).detach().cpu().contiguous().numpy(),core.raw.q65.reference_rows(t,q,k,v,anchors=core.ANCHORS,live=core.L,scale=core.raw.q65.SCALE).detach().cpu().contiguous().numpy())

def sample(t,x):return t.stack([x[0,h,i] for h,i in core.ANCHORS]).detach().cpu().contiguous().numpy().copy()

def scores(actual,refs):
    import numpy as np
    return {label:core.raw.q65.metrics(np,actual,rr,'real') for label,rr in zip(('tree','vector'),refs)}

def details(actual,refs):
    """Sampled ALL-key bad component coordinates; never use the largest absolute
    difference as a proxy for the component that actually violated atol+rtol.
    """
    import numpy as np
    atol,rtol=core.raw.q65.TOL['real'];a=np.asarray(actual,dtype=np.float64);bad={}
    for name,ref0 in zip(('tree','vector'),refs):
        g=np.asarray(ref0,dtype=np.float64);need(g.shape==a.shape==(len(core.ANCHORS),core.D) and np.isfinite(a).all() and np.isfinite(g).all(),'negative control numeric/extent');e=a-g;lim=atol+rtol*np.abs(g);idx=np.argwhere(np.abs(e)>lim);need(len(idx)<=32,'unbounded negative diagnostic');bad[name]=[dict(anchor=int(i),head=core.ANCHORS[i][0],query=core.ANCHORS[i][1],channel=int(j),actual=float(a[i,j]),reference=float(g[i,j]),signed_error=float(e[i,j]),limit=float(lim[i,j])) for i,j in idx]
    return bad

def pack_scores(ss):return {k:{f:n[f] for f in METRICS} for k,n in ss.items()}

def reference_lse(t,scaled,k):
    out=[]
    for h,i in core.ANCHORS:
        z=core.fixed.tree(t,k[0,h,:core.L].float()*scaled[0,h,i].float()[None,:],1);mx=z.max();out.append(mx+core.fixed.tree(t,(z-mx).exp(),0).log())
    return t.stack(out).cpu().contiguous().numpy()

def step1_layer(t,op,idx,q,k,v,pad,row,target):
    import numpy as np
    s=fused.domain(op,q,k,v,pad,row);need(row['domain']['certified'] and op.guard(),'uncertified/expired');refrows=full_refs(t,q,k,v)
    def launch(handle,sym,kk=k,vv=v):return fused.raw_call(op,handle,sym,s,kk,vv)
    def record(z,ss):row.update(**pack_scores(ss),sample_sha256=core.h(z),reference_sha256=core.h(refrows[0]),vector_reference_sha256=core.h(refrows[1]))
    if idx<37:
        row['backend']='sealed-C79';y=launch(op.handle,core.SYMBOL);got=sample(t,y);ss=scores(got,refrows);record(got,ss);need(all(m['passed'] and m['words']==3328 for m in ss.values()),'replayed prefix oracle failed');return y
    neg=None
    if idx==37:
        need(row['input_sha256']==INGRESS and row['domain']==target['domain'],'new request is not at rejected C119 site');bad=launch(op.handle,core.SYMBOL);neg=sample(t,bad);del bad;ss=scores(neg,refrows);br=details(neg,refrows);quarantine=row['never_propagated_c79']=dict(input_sha256=INGRESS,sample_sha256=core.h(neg),reference_sha256=core.h(refrows[0]),vector_reference_sha256=core.h(refrows[1]),scores=ss,components=br);need(pack_scores(ss)['tree']==target['tree'] and len(br['tree'])==1 and all(len(br[k])==ss[k]['violations'] for k in br),'specific 1/3328 rejected C79 result not reproduced')
    row['backend']='sealed-C109-dual-limb';y=launch(op.fused,fused.site.SYM);got=sample(t,y);ss=scores(got,refrows);record(got,ss);lse=t.stack([op.buf['l'][0,h,i] for h,i in core.ANCHORS]).cpu().contiguous().numpy();gl=reference_lse(t,s,k);lm=core.raw.compare_lse(np,lse,gl);row['lse']={f:lm[f] for f in ('all_finite','violations','max_abs')};need(all(m['passed'] and m['words']==3328 and m['real_row_rrmse_violations']==0 for m in ss.values()) and lm['all_finite'] and lm['violations']==0,'fresh C109 output or log-sum-exp failed')
    if neg is not None:
        for name,rr in zip(('tree','vector'),refrows):
            for z in quarantine['components'][name]:
                i,j=z['anchor'],z['channel'];delta=float(got[i,j])-float(rr[i,j]);need(abs(delta)<=z['limit']<abs(z['signed_error']),'C109 did not repair actual violating component');z.update(candidate=float(got[i,j]),candidate_signed_error=delta)
    y_saved=y.clone();oh,lh=fused.site.old.whole_stats(t,y,op.buf['l']);del y
    pk,pv=k.clone(),v.clone();pk[:,:,core.L:].fill_(64);pv[:,:,core.L:].fill_(127);need(t.equal(pk[:,:,:core.L],k[:,:,:core.L]) and t.equal(pv[:,:,:core.L],v[:,:,:core.L]) and bool((pk[:,:,core.L:]==64).all()) and bool((pv[:,:,core.L:]==127).all()),'incorrect pad-only poison');poison_domain={};ps=fused.domain(op,q,pk,pv,pad,poison_domain);need(t.equal(ps,s) and poison_domain['domain']==row['domain'],'poison changed live ingress/domain');py=launch(op.fused,fused.site.SYM,pk,pv);ph,pl=fused.site.old.whole_stats(t,py,op.buf['l']);row.update(all_o_sha256=oh,all_lse_sha256=lh,poison_o_sha256=ph,poison_lse_sha256=pl);need((oh,lh)==(ph,pl),'padded key influenced full candidate O/LSE');return y_saved


def walked(t,npu,lib,auth,ctrl,rows,media,md,clocks,walk,original):
    d=ref.dit.Layout(734,700,356,11200,2);need(auth() and md['live']==core.L,'unsupported step1 layout');fused.q100.wide._runtime(t,auth);need(fused.q100.wide.witness(t,t.device('npu:0'))==original['wide_cube'],'wide guard drift');record=original['layers'];start=time.monotonic();walk.update(layers=[],raw_c79_consumed=0,raw_c79_quarantined=0,raw_c109_consumed=0,raw_c109_poison=0)
    with ExitStack() as st:
        handles=[]
        for obj,sym in ((core.object_for({'pins':fused.PINS}),core.SYMBOL),(fused.fused_object(fused.PINS),fused.site.SYM)):
            _,path=st.enter_context(c.sealed_kernel_object(obj));handle=lib.fa910a_register(os.fsencode(path),sym.encode());need(handle and handle not in handles,'registration failed/aliased');handles.append(handle)
        del obj;disp=core._INT8Dispatch(lib);store=st.enter_context(ls.open_store(t,npu,disp,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));need(store.stats['full_sha256']==ls.bp.FULL_SHA and store.stats['registrations']==4 and store.stats['marker_count']==200 and store.stats['fills']==[1]*10+[0]*40,'different checkpoint/store');io=ref._head(store,t,auth);need(ctrl['c100']['head_weight_sha256']=={k:v[2] for k,v in ref.dit.PINS.items()},'different head weights');ls._memory(t,core.lb.workspace_bytes(core.N,core.N),ref.RESERVE,ref.LIMIT);t.npu.reset_peak_memory_stats(0);x=io.embed(d,rows['text'],*media);aux=core.fixture.prepare_inputs(t,store,x,md);last,_=core.residual_words(t,x);need(last==original['first_input_live_sha256'],'wrong second live model input');op=core._Primary(t,npu,lib,handles[0],auth,None);op.guard=auth;op.fused=handles[1];h2d=store.stats['h2d_bytes'];walk['first_input_live_sha256']=last;walk['setup_including_embed_s']=time.monotonic()-start
        for i in range(50):
            at=len(disp.calls);row={'index':i,'input_sha256':last};walk['layers'].append(row);begin=time.monotonic();need(auth() and (i>=38 or record[i]['input_sha256']==last),'unmatched C119 chain')
            def attention(q,k,v,n_pad):
                need(tuple(disp.calls[at:])==core.KERNEL_ORDER[:13] and 'backend' not in row,'unexpected attention order');return step1_layer(t,op,i,q,k,v,n_pad,row,record[i] if i<=37 else None)
            with store.layer(i) as layer:y,_,counts=core.lb._once(t,layer,x,*aux,attention,tile=1024,collect=False,poison=False)
            need(tuple(disp.calls[at:])==core.KERNEL_ORDER and counts==dict.fromkeys(core.lb.OPS,13) and row['tree']['passed'] and row['vector']['passed'],'layer dispatch or numerical gate incomplete');new,allrows=core.residual_words(t,y);need(new!=last,'unchanged live residual');last=new;x=y;row.update(output_sha256=new,all_rows_sha256=allrows,tiles=counts,successful_int8_launches=len(disp.calls)-at)
            if i<37:
                row['vector_replay_audit']=replay(row,record[i]);walk['raw_c79_consumed']+=1
            else:
                walk['raw_c79_quarantined']+=int(i==37);walk['raw_c109_consumed']+=1;walk['raw_c109_poison']+=1
            row['audit_s']=time.monotonic()-begin;ls._memory(t,0,ref.RESERVE,ref.LIMIT)
        need(tuple(walk[k] for k in ('raw_c79_consumed','raw_c79_quarantined','raw_c109_consumed','raw_c109_poison'))==(37,1,13,13) and len(disp.calls)==2600 and store.stats['fills']==[1]*50 and store.stats['h2d_bytes']-h2d==40*store.stats['slot_payload_bytes'],'not exactly 50 consumed attentions');v,a=io.finish(d,x,clocks);t.npu.synchronize();walk.update(video=ref.fp32_receipt(t,v),audio=ref.fp32_receipt(t,a),int8_launches=len(disp.calls),final_live_sha256=last,peak_reserved=t.npu.max_memory_reserved(0),h2d_streamed=store.stats['h2d_bytes']-h2d,full_audited_s=time.monotonic()-start);need(walk['peak_reserved']<=ref.LIMIT and tuple(v.shape)==(11200,96) and tuple(a.shape)==(356,32),'incomplete return or memory cap');return v,a


def run(t,npu,lib,auth,ctrl,hist,r,save,deadline):
    need(auth() and time.monotonic()+1850<deadline,'insufficient C121 producer/diagnostic budget');ops=local(old.load)(t,auth);src=w.preparing(t,auth);begin=time.monotonic();r['phase']='actual_conditioning';rows=local(w.condition)(t,auth,save,ctrl);r['producer_s']=time.monotonic()-begin
    cap,media,md,clocks=old._capture_front(t,src,rows,auth,ctrl['c110']['setup'],r);need(all(hist[k]==r[k] for k in ('native_tables','model_role_f64le','inverse_sha256','unique_f32le','position_fp32_sha256','augmented_anchor_sha256','live_noise')),'changed native request setup');state=old._state(ops,cap);del rows['raw'],rows['pair'];gc.collect();t.npu.synchronize()
    for i in (0,1):
        need(auth() and time.monotonic()+500*(2-i)<deadline and state.step_index==i,'insufficient margin for both registered evaluations');first=hist['steps'][0];full={};r['phase']=f'eval_{i}';row={'index':i,'walk':{}};r['steps'].append(row);start=time.monotonic()
        with old._head_tap(t,ref,cap.branch,full,auth):
            if i==0:ret=w.evaluate(t,npu,lib,ROOT,auth,ctrl,rows,media,md,clocks,row['walk'])
            else:ret=walked(t,npu,lib,auth,ctrl,rows,media,md,clocks,row['walk'],hist['steps'][1]['walk'])
        t.npu.synchronize();row['audited_evaluation_s']=time.monotonic()-start;r['actual_positive_model_returns']+=1;need(set(full)=={'video','audio'},'missing actual full planes')
        if i==0:
            need(all(row['walk'][k]==first['walk'][k] for k in ('first_input_live_sha256','last_live_sha256','raw_c79_launches','tail_dense_calls','tail_wide_mm','int8_launches','video','audio')) and len(row['walk']['layers'])==50,'actual step0 changed; do not start candidate region');row['vector_replay_audit']=[replay(a,b) for a,b in zip(row['walk']['layers'],first['walk']['layers'],strict=True)]
        start=time.monotonic();r['phase']=f'update_{i}';row['native_update']=old._advance(t,ops,state,full['video'],full['audio'],ret,clocks,auth);r['sampler_updates']+=1;del ret,full;media,md,clocks=old._repack(t,ops,state,md);row.update(next_native_clocks_f32le=old.n._fp_words(clocks),next_step_index=state.step_index,next_targets=[ref.fp32_receipt(t,u) for u in (media[2],media[1])],audited_update_repack_s=time.monotonic()-start)
        if i==0:need(all(row[k]==first[k] for k in ('native_update','next_step_index','next_native_clocks_f32le','next_targets')),'C119 original first native update not reproduced')
        save(f'checkpoint-step-{i}',{k:v for k,v in row.items() if k!='walk'});need(auth() and time.monotonic()<deadline,'expired after genuine update')
    need(r['actual_positive_model_returns']==r['sampler_updates']==state.step_index==2,'not a two-step prefix')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--diagnostic',required=True,action='store_true');ap.parse_args();from round43_guard import verified
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong C121 marker');c.write_new(ROOT/'attempt.json',json.dumps(dict(pid=os.getpid(),run_id=RUN)).encode());signal.signal(signal.SIGTERM,c.stop_on_term);beg=time.monotonic();r=dict(run_id=RUN,request_sha256=old.REQUEST,phase='gate',completed=False,runtime={},steps=[],actual_positive_model_returns=0,sampler_updates=0,completed_clips=0,full_clip=False,cuda_compared=False,generation_nfe=None,production_admitted=False,prior_c119=FAIL,plan_sha256=PLAN_SHA)
    def save(name,x):
        b=(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();need(len(b)<262144,'unbounded proof');c.write_new(ROOT/(name+'.json'),b)
    try:
        auth=verified(ROOT,'c121');ctrl,hist=prereqs(auth);so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'wrong OpenMP');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));deadline=beg+LIMIT
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:run(t,n,lib,auth,ctrl,hist,r,save,deadline))
        need(auth() and time.monotonic()<deadline and r['runtime']['process_math_modes_restored'] and r['actual_positive_model_returns']==r['sampler_updates']==2,'expired or incomplete');r.update(completed=True,phase='verified_two_updates_after_layer37_recovery')
    except Exception as e:
        r.update(error_type=type(e).__name__,error=str(e)[:700],location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}' for f in traceback.extract_tb(e.__traceback__)[-8:]]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['wall_s']=time.monotonic()-beg;save('receipt',r);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
