"""C123: four genuine coupled evaluations/updates within one named lease.

First two: exact C121 model rows and original native updates. Steps 2 and 3:
sealed C109 at every layer, dual all-key output refs + sampled LSE + full pad
poison equality on each site. No earlier states/heads used as model inputs.
The 10 permanent weight slots, 1 streaming slot, original checkpoint fd and
checked handles last from after conditioning until the last update only. No
hidden or QKV cache; every pass must stream all 40 transient layers. Per-step
synchronized times INCLUDE diagnostics. Not a completed request or benchmark.
"""
from __future__ import annotations
import argparse,ctypes,gc,json,os,signal,struct,sys,time,traceback,warnings
from contextlib import ExitStack
from pathlib import Path
from types import FunctionType
if __package__:
    from . import c121_request_fused_steps as prev
else:
    import c121_request_fused_steps as prev
old,w,fused,core,ls,ref,c,need=prev.old,prev.w,prev.fused,prev.core,prev.ls,prev.ref,prev.c,prev.need
RUN='e2e20261210c123';ROOT=core.folder('c123');LIMIT,MARGIN,STEPS=2100,2240,4;H2D=15494369280
SRC='6864c983241cbaac6384f18d054b6c82fe7fb9758bdd0966a458204e5feef3f2'
PARENT={'receipt':'dab4b857c3ab4b51d42bf10ad5a92441b1c9c2ceb62fcbe7086127bed19ea44b','gate':'49dd0a0c13023056621d04796140c4b7f7faf0e66d713b8c7272bccf0cc93cd1'}
PLAN=dict(scope='c123-native-four-step-resident-prefix',request_sha256=old.REQUEST,steps=4,c121_original=PARENT,replay_steps=2,novel_backend='sealed-C109-all-50',poison='all-50-on-novel-steps',store='one-10-plus-1');ADMISSION='c123-admission.json';PLAN_HASH='2a169e53110b15a96470def6d171d83c5114eea6af44948e37aea78cd7e19d08'
HEAD1=('6965356006825b3b12225f9cc6bdbe08ef42b36005d968c264f2f33116cb3059','4bc04017f07e700bf472dba1186f3a27563970737169b5fd1fe5aa002949180a');NEXT1=('c0d5f3ce88f5b406197fd85bb02d4462c7bb90dc1a1acb1c2cc3eb367ec982e0','e6f40453a3dfab1c8f4f14ccbbab39e6c5899b630b266acc959848f570f39b6c')
# Time projections ONLY, re-derived from the C121 receipt of this same request
# (never a claimed timing). C121 measured: wall 1287.203 s; producer 635.839 s;
# non-step/non-producer overhead 62.421 s; step0 371.044 s (45 C79 + 5 dense tail,
# its own store open included); step1 217.750 s of which setup_including_embed_s
# 31.097 s (second store open + head load + embed + inputs), 37 C79 layers mean
# 3.0212 s (median 3.2254, max 3.2720), 13 C109-with-poison layers mean 5.7064 s
# (median 5.6552, max 6.0208) and 0.6773 s heads; both updates 0.1490 s.
# C123 keeps ONE store, so the store phase is charged once and every walk pays
# only a warm embed + inputs (C118 measured 1.2980..1.3581 s on its own fixture).
# WALK[0] = step0 minus step1's measured store setup plus the warm input; WALK[1]
# is the same for step1; WALK[2..3] = 50 x the measured C109 rate + heads + warm
# input. Step0's own store setup was not separately timed in C121, so subtracting
# step1's measured setup is an assumption; the 1.10 SAFETY on every walk covers
# that unmeasured difference. DENSE_RATE is the step0 residual per tail layer
# (40.3629 s), rounded up. Every constant is rounded UP from that derivation.
# SAFETY is applied to the WALK projections at every boundary, and each boundary
# re-projects from THIS run's measured layers and only ever grows a reservation: a
# slow measured walk may force a refusal, a fast one never licenses extra work. A
# refusal is a clean negative receipt, never a partial or truncated claim, and no
# projection here is ever reported as a timing.
OVERHEAD,PRODUCER,STORE,EXIT_S,UPDATE_S,SAFETY=62.5,635.9,34.0,10.0,0.1,1.10
C79_RATE,DENSE_RATE,C109_RATE,HEADS_S,WARM_INPUT_S=3.0213,40.4,5.7065,0.7,1.5
FIXED=OVERHEAD+PRODUCER+STORE+EXIT_S+UPDATE_S*STEPS
WALK=(341.5,188.2,287.6,287.6)
ENTRY=FIXED+SAFETY*sum(WALK)


def counts(step):
    return {k:sum(route(step,j)==k for j in range(50)) for k in ('sealed-C79','sealed-C109-dual-limb',fused.q100.BACKEND)}


def fits(deadline,fixed_s,walks_s):
    return time.monotonic()+fixed_s+SAFETY*walks_s<deadline


def median(xs):
    s=sorted(xs);need(s,'empty rate sample');return s[len(s)//2]


def reproject(reserve,nxt,detail):
    """Re-project the remaining walks from the LAST COMPLETED walk's measured
    layers. `nxt` is the index of the walk about to run; nothing is projected
    before any walk has been measured. Only ever grows a reservation: a slow
    measured walk may force a refusal, a fast one never licenses extra work."""
    need(type(nxt) is int and 1<=nxt<STEPS,'no measured walk to project from')
    seen={'sealed-C79':[],'sealed-C109-dual-limb':[],fused.q100.BACKEND:[]}
    for z in detail['layers']:
        if z['backend'] in seen:seen[z['backend']].append(z['audit_s'])
    rate={'sealed-C79':C79_RATE,'sealed-C109-dual-limb':C109_RATE,fused.q100.BACKEND:DENSE_RATE}
    for k,s in seen.items():
        if s:rate[k]=median(s)
    tail=detail['input_and_scratch_s']+detail['heads_s']
    same=counts(nxt-1)
    for j in range(nxt,STEPS):
        want=counts(j);reserve[j]=max(reserve[j],sum(n*rate[k] for k,n in want.items())+tail)
        # An identical route makes the measured wall a direct projection.
        if want==same:reserve[j]=max(reserve[j],detail['wall_audited_s'])
    return reserve


def reviewed(raw):
    need(w.sh(raw)==PLAN_HASH and w.front.parse(raw)==PLAN,'wrong C123 prefix plan');return PLAN


def parent(raw):
    need(w.sh(raw)==PARENT['receipt'],'different C121 receipt');r=w.front.parse(raw);need(r['run_id']==prev.RUN and r['completed'] is True and r['phase']=='verified_two_updates_after_layer37_recovery' and r['runtime']['process_math_modes_restored'] is True and r['actual_positive_model_returns']==r['sampler_updates']==len(r['steps'])==2 and r['generation_nfe'] is None and r['completed_clips']==0 and r['prior_c119']==prev.FAIL and r['request_sha256']==old.REQUEST and r['plan_sha256']==prev.PLAN_SHA,'C121 not qualified');a,b=r['steps'];need(a['index']==0 and b['index']==1 and tuple(x['sha256'] for x in a['next_targets'])==prev.UPDATED and tuple(x['sha256'] for x in b['next_targets'])==NEXT1 and tuple(b['walk'][k]['sha256'] for k in ('video','audio'))==HEAD1,'different C121 bound outputs');need(a['walk']['raw_c79_launches']==45 and a['walk']['tail_dense_calls']==5 and (b['walk']['raw_c79_consumed'],b['walk']['raw_c79_quarantined'],b['walk']['raw_c109_consumed'],b['walk']['raw_c109_poison'])==(37,1,13,13) and b['walk']['layers'][37]['input_sha256']==prev.INGRESS and b['walk']['layers'][37]['never_propagated_c79']['scores']['tree']['violations']==1,'wrong recovered backend');return r


def scope(fn):
    need(fn in (w.originals,w.condition,old.load),'not a request-scoped helper');return FunctionType(fn.__code__,{**fn.__globals__,'ROOT':ROOT,'RUN':RUN},fn.__name__,fn.__defaults__,fn.__closure__)


def prereqs(auth):
    import round43_cases as cs
    need(auth() and Path.cwd()==ROOT==Path(__file__).resolve().parent and c.private_dir(ROOT) and cs.parent('c123')==RUN and cs.CASES['c123'][:3]==('c123_native_prefix',LIMIT,MARGIN),'fresh C123 bound worker required');files=set(cs.files('c121'))|{ADMISSION,'c123_native_prefix.py'};g=w.front.parse(c.read_small(ROOT/'execution-gate.json',16384,private=True));src=g['sources'];need(len(src)==90 and set(src)==files==set(cs.files('c123')) and g['run_id']==RUN and g['scope']=='convrot_ts58_card0_c123' and src['c121_request_fused_steps.py']==SRC and src[ADMISSION]==PLAN_HASH,'wrong C123 registration/manifest');reviewed(c.read_small(ROOT/ADMISSION,16384,private=True));prev.reviewed(c.read_small(ROOT/'c121-admission.json',16384,private=True));old.reviewed_plan(c.read_small(ROOT/'c119-admission.json',16384,private=True));pieces={}
    for case,pins in (('c121',PARENT),('c119',prev.FAIL),('c112',old.HIST),('c113',prev.QUAL),('c109',dict(gate=fused.PINS['c109_gate'],receipt=fused.PINS['c109_receipt']))):
        d=core.folder(case);need(c.private_dir(d),'missing original '+case);gb=c.read_small(d/'execution-gate.json',16384,private=True);r=c.read_generated(d/'receipt.json',262144,root=d);og=w.front.parse(gb);need(w.sh(gb)==pins['gate'] and w.sh(r)==pins['receipt'] and og['run_id']=='e2e20261210'+case and og['scope']=='convrot_ts58_card0_'+case and all(src.get(k)==v for k,v in og['sources'].items() if k!='round43_cases.py'),'changed prior source/gate/receipt: '+case);pieces[case]=r
        if case=='c112':old.admission(r,gb,old.HIST)
    h=parent(pieces['c121']);prev.check_failure(pieces['c119']);need(w.front.parse(pieces['c113'])['reviewed']==fused.PINS and src[w.ADMISSION]=='5dc570d4289739921d608bd8c3eaccf59d796ab43b0f347e5ebef98689f17333','changed predecessor admission');ctrl,key=scope(w.originals)(c,auth);need(key==old.REQUEST,'wrong genuine ingress');fused.accepted109(pieces['c109'],ctrl['c100']);return ctrl,h


def route(step,i):
    need(type(step) is type(i) is int and 0<=step<STEPS and 0<=i<50,'bad route coordinate');return ('sealed-C79' if i<45 else fused.q100.BACKEND) if step==0 else ('sealed-C79' if step==1 and i<37 else 'sealed-C109-dual-limb')


def replay(row,orig):
    # Never demand historical equality of unordered vector reduction's words.
    # No subset fallback for actual model outputs, residuals or tree oracle.
    omit=('audit_s','vector_replay_audit','never_propagated_c79','poison_o_sha256','poison_lse_sha256');trace=prev.replay(row,{k:v for k,v in orig.items() if k not in omit});row['prior_vector_reference_sha256']=trace['original_vector_reference_sha256']


def advance(t,ops,state,full,ret,clocks,idx,auth):
    # Original C119 first-two-only guard remains untouched; use it for both
    # reconstructions. New states have a distinct bound and exact native call.
    need(auth() is True and type(idx) is int and idx==state.step_index and 0<=idx<STEPS and set(full)=={'video','audio'},'duplicate or unregistered state transition');fv,fa=full['video'],full['audio']
    if idx<2:return old._advance(t,ops,state,fv,fa,ret,clocks,auth)
    k=ops.keys;ex=state.extra;br=ex[k['_STEP_BRANCH']];v,a=state.latents,ex[k['_STEP_AUDIO_ROWS']];vm,am=br.update_mask_dev,br.audio_update_mask_dev;anchor=ex[k['_STEP_COND_ANCHOR']];sch=ops.schedule(state);ap=k['_STEP_AUDIO_NOISE_PRED'];need(ap not in ex and ex[k['_STEP_AUDIO_ANCHOR']] is None and br.locked_audio_rows is None and all(ex.get(k[s]) is None for s in ('_STEP_VIDEO_EDIT','_STEP_AUDIO_EDIT')),'invalid request token');need(tuple(struct.unpack('<f',struct.pack('<f',sch[s]))[0] for s in old.n.CLOCK_ARGS[:3])==tuple(clocks) and all(sch['sigma_'+name]==ex[k['_STEP_SIGMAS_'+name.upper()]][idx] and sch['sigma_'+name+'_next']==ex[k['_STEP_SIGMAS_'+name.upper()]][idx+1] for name in ('audio','video')),'wrong native clock or interval');need(vm.dtype==am.dtype==t.bool and tuple(vm.shape)==(len(v),) and tuple(am.shape)==(len(a),) and bool(am.all()) and fv.shape==v.shape and fa.shape==a.shape and fv.dtype==fa.dtype==a.dtype==v.dtype==t.float32 and fv.device==fa.device==a.device==v.device==vm.device==am.device and bool(fv.isfinite().all()&fa.isfinite().all()),'invalid complete velocity planes');need(t.equal(fv[vm],ret[0]) and t.equal(fa[am],ret[1]) and t.equal(v[~vm],anchor),'wrong current heads/anchor');sv,sa,av=v.clone(),a.clone(),anchor.clone();ex[ap]=fa
    ops.advance(None,state,fv);nv,na=state.latents,ex[k['_STEP_AUDIO_ROWS']];need(auth() and state.step_index==idx+1 and ap not in ex and nv.data_ptr()!=v.data_ptr() and na.data_ptr()!=a.data_ptr() and t.equal(v,sv) and t.equal(a,sa) and t.equal(anchor,av) and t.equal(nv[~vm],av),'mutation, stale velocity or anchor drift');return {role:old._certify(t,before,after,vel,sch['sigma_'+role],sch['sigma_'+role+'_next']) for role,before,after,vel in [('video',sv[vm],nv[vm],ret[0]),('audio',sa[am],na[am],ret[1])]}


def attention(t,op,step,i,q,k,v,pad,row):
    import numpy as np
    s=fused.domain(op,q,k,v,pad,row);backend=row['backend']=route(step,i);need(op.guard() and row['domain']['certified'],'expired or uncertified attention');refs=prev.full_refs(t,q,k,v)
    if backend==fused.q100.BACKEND:
        d=row['dense']={};y=fused.q100._dense(t,s,k,v,core.L,op.guard,d,qt=fused.q100.QT,kt=fused.q100.KT,mm=fused.q100.wide._mm);t.npu.synchronize()
    else:
        is109=backend=='sealed-C109-dual-limb';y=fused.raw_call(op,op.fused if is109 else op.handle,fused.site.SYM if is109 else core.SYMBOL,s,k,v)
    got=prev.sample(t,y);sc=prev.scores(got,refs);row.update(**prev.pack_scores(sc),sample_sha256=core.h(got),reference_sha256=core.h(refs[0]),vector_reference_sha256=core.h(refs[1]));need(all(g['passed'] and g['words']==3328 and g['violations']==g['real_row_rrmse_violations']==0 for g in sc.values()),'actual full-key tree/vector gate failed')
    if backend!='sealed-C109-dual-limb':return y
    vals=t.stack([op.buf['l'][0,h,j] for h,j in core.ANCHORS]).cpu().contiguous().numpy();lm=core.raw.compare_lse(np,vals,prev.reference_lse(t,s,k));row['lse']={k:lm[k] for k in ('all_finite','violations','max_abs')};need(lm['all_finite'] and lm['violations']==0,'actual fused LSE failed');oh,lh=fused.site.old.whole_stats(t,y,op.buf['l']);row.update(all_o_sha256=oh,all_lse_sha256=lh)
    if step==1:return y  # clean whole O and LSE are compared to C121 below
    # Clean output MUST survive a separate launch overwriting op scratch.
    saved=y.clone();del y;pk,pv=k.clone(),v.clone();pk[:,:,core.L:].fill_(64);pv[:,:,core.L:].fill_(127);need(t.equal(pk[:,:,:core.L],k[:,:,:core.L]) and t.equal(pv[:,:,:core.L],v[:,:,:core.L]) and bool((pk[:,:,core.L:]==64).all()) and bool((pv[:,:,core.L:]==127).all()),'invalid pad-only adversary');d={};ps=fused.domain(op,q,pk,pv,pad,d);need(t.equal(ps,s) and d['domain']==row['domain'],'poison changed live scores');yp=fused.raw_call(op,op.fused,fused.site.SYM,ps,pk,pv);po,pl=fused.site.old.whole_stats(t,yp,op.buf['l']);row.update(poison_o_sha256=po,poison_lse_sha256=pl);need((oh,lh)==(po,pl),'masked K/V changed complete output or LSE');return saved


def heads(t,io,layout,x,clocks,branch):
    # Local instance tap of the SAME original loaded heads throughout. Capture
    # the actual full linear planes, not zero/synthetic velocities for anchors.
    full={};need('_lin' not in vars(io),'previous instance tap leaked');lin=io._lin
    def grab(name,inp):
        z=lin(name,inp)
        if name in ('final_layer.video_out','final_layer.audio_out'):
            role=name.split('.')[-1][:-4];idx=branch.img_pos_dev if role=='video' else branch.audio_pos_dev;need(role not in full and z.device==idx.device and z.dtype==t.float32 and z.shape==(branch.seq_len,96 if role=='video' else 32),'wrong original final projection');full[role]=z.index_select(0,idx).contiguous()
        return z
    try:io._lin=grab;ret=io.finish(layout,x,clocks)
    finally:del io._lin
    need(set(full)=={'video','audio'} and tuple(ret[0].shape)==(11200,96) and tuple(ret[1].shape)==(356,32),'missing final planes');return full,ret


def stream_charge(before,after,fills0,fills1,calls):
    need(after-before==H2D and tuple(z-x for x,z in zip(fills0,fills1,strict=True))==tuple([0]*10+[1]*40) and calls==2600,'wrong per-walk transient H2D, fills or integer launches');return after-before


def walk(t,npu,lib,auth,st,io,disp,handles,step,rows,cap,media,md,clocks,hist,r):
    layout=ref.dit.Layout(734,700,356,11200,2);need(auth() and md['live']==core.L and core.L==12990 and st.stats['slot_payload_bytes']*40==H2D,'wrong live geometry or 10+1 payload');stats=st.stats;ng=t.npu;ng.synchronize();ng.reset_peak_memory_stats(0);begin=time.monotonic();at_start=len(disp.calls);h2d0=stats['h2d_bytes'];fills0=stats['fills'][:];pack0,copy0=stats['layout_read_pack_s'],stats['h2d_submit_sync_s'];op=core._Primary(t,npu,lib,handles[0],auth,None);op.guard=auth;op.fused=handles[1];x=io.embed(layout,rows['text'],*media);aux=core.fixture.prepare_inputs(t,st,x,md);last,_=core.residual_words(t,x);r.update(first_input_live_sha256=last,layers=[]);ng.synchronize();back=time.monotonic();r['input_and_scratch_s']=back-begin
    if hist is not None:need(last==hist['first_input_live_sha256'],'changed historical ingress')
    for i in range(50):
        layer_begin=time.monotonic();need(auth(),'lease expired before layer');at=len(disp.calls);z=dict(index=i,input_sha256=last);r['layers'].append(z)
        def att(q,k,v,n_pad):
            need('domain' not in z and tuple(disp.calls[at:])==core.KERNEL_ORDER[:13],'duplicate or premature attention');return attention(t,op,step,i,q,k,v,n_pad,z)
        with st.layer(i) as layer:y,_,ct=core.lb._once(t,layer,x,*aux,att,tile=1024,collect=False,poison=False)
        need(tuple(disp.calls[at:])==core.KERNEL_ORDER and ct==dict.fromkeys(core.lb.OPS,13) and z['tree']['passed'] and z['vector']['passed'],'lost native projection/attention');new,allrows=core.residual_words(t,y);need(new!=last,'unchanged checked residual');z.update(successful_int8_launches=len(disp.calls)-at,tiles=ct,all_rows_sha256=allrows,output_sha256=new)
        if hist is not None:replay(z,hist['layers'][i])
        # Measured per layer INCLUDING its oracle/replay audit, exactly like C121
        # step 1. Projection input only; never a throughput claim.
        z['audit_s']=time.monotonic()-layer_begin
        ls._memory(t,0,ref.RESERVE,ref.LIMIT);last=new;x=y
    ng.synchronize();end_bb=time.monotonic();full,ret=heads(t,io,layout,x,clocks,cap.branch);ng.synchronize();end_heads=time.monotonic();r.update(backbone_including_oracles_s=end_bb-back,heads_s=end_heads-end_bb,video=ref.fp32_receipt(t,ret[0]),audio=ref.fp32_receipt(t,ret[1]),final_live_sha256=last,int8_launches=len(disp.calls)-at_start,h2d_bytes=stream_charge(h2d0,stats['h2d_bytes'],fills0,stats['fills'],len(disp.calls)-at_start),layout_read_pack_s=stats['layout_read_pack_s']-pack0,h2d_submit_sync_s=stats['h2d_submit_sync_s']-copy0,peak_reserved=ng.max_memory_reserved(0));need(r['peak_reserved']<=ref.LIMIT,'memory cap exceeded');r['wall_audited_s']=time.monotonic()-begin
    if hist is not None:need(all(r[k]==hist[k] for k in ('video','audio')) and last==hist.get('final_live_sha256',hist.get('last_live_sha256')),'wrong historical dual heads or final residual')
    return full,ret


def witnesses(t,h):
    dev=t.device('npu:0');wide=fused.q100.wide;need(wide.witness(t,dev)==h['steps'][0]['walk']['wide_cube'],'changed wide primitive');q=t.zeros((16,128),device=dev,dtype=t.float16);q[:,0]=1.;k=t.zeros((32,128),device=dev,dtype=t.float16);v=t.zeros_like(k);k[0,0]=2**-13;k[16,0]=-2**-13;v[0]=4096.;v[16]=-4096.;y,d,r=fused.q100._tile(t,q,fused.q100._chunks(t,k,v,32,16),wide._mm);need(bool(((y-.03125).abs()<.0001).all()) and bool((r<=wide.COEFF_L1_REL).all()) and bool(((d>31)&(d<=32)).all()) and float(y[0,0].item())==h['steps'][0]['walk']['tail_witness'],'changed dense tail witness')


def measure(t,npu,lib,auth,ctrl,h,r,save,deadline,begin):
    ng=t.npu;reserve=list(WALK)
    # Projections only, re-derived from the C121 receipt of this same request. The
    # run is admitted only if FIXED + 1.10 x every projected walk still fits the
    # named lease. A refusal here is a clean negative receipt, never a truncated
    # or partial claim, and no projection is ever reported as a timing.
    r['budget']=dict(fixed_s=FIXED,safety=SAFETY,walk_projection_s=reserve[:],projected_from_entry_s=ENTRY,projected_from_start_s=ENTRY+time.monotonic()-begin,limit_s=LIMIT,entry_elapsed_s=time.monotonic()-begin)
    # Conservative on purpose: the whole FIXED term is re-applied from the entry
    # instant even though part of OVERHEAD is already spent, so this gate can only
    # refuse earlier than strictly necessary, never later.
    need(auth() and fits(deadline,FIXED,sum(reserve)),'insufficient C123 four-step envelope before producers');ops=scope(old.load)(t,auth);src=w.preparing(t,auth);start=time.monotonic();r['phase']='conditioning';rows=scope(w.condition)(t,auth,save,ctrl);r['producer_s']=time.monotonic()-start;start=time.monotonic();cap,media,md,clocks=old._capture_front(t,src,rows,auth,ctrl['c110']['setup'],r);need(all(h[k]==r[k] for k in ('native_tables','model_role_f64le','inverse_sha256','unique_f32le','position_fp32_sha256','augmented_anchor_sha256','live_noise')),'different genuine first request rows');state=old._state(ops,cap);del rows['raw'],rows['pair'];gc.collect();ng.synchronize();r['native_front_s']=time.monotonic()-start
    # Producer models already offloaded and destroyed; open exactly one DiT
    # store for this complete sequence. No second open if anything fails.
    r['budget']['post_producer_walk_projection_s']=reserve[:]
    need(auth() and fits(deadline,STORE+EXIT_S+UPDATE_S*STEPS,sum(reserve)),'insufficient time to open store and finish four steps');r['phase']='one_store_setup';start=time.monotonic();fused.q100.wide._runtime(t,auth);witnesses(t,h)
    with ExitStack() as ctx:
        handles=[]
        for obj,sym in ((core.object_for({'pins':fused.PINS}),core.SYMBOL),(fused.fused_object(fused.PINS),fused.site.SYM)):
            _,p=ctx.enter_context(c.sealed_kernel_object(obj));hh=lib.fa910a_register(os.fsencode(p),sym.encode());need(hh and hh not in handles,'invalid/aliased primary/fused handles');handles.append(hh)
        del obj;disp=core._INT8Dispatch(lib);st=ctx.enter_context(ls.open_store(t,npu,disp,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));need(st.stats['full_sha256']==ls.bp.FULL_SHA and st.stats['registrations']==4 and st.stats['marker_count']==200 and st.stats['fills']==[1]*10+[0]*40,'wrong shared store initialization');io=ref._head(st,t,auth);need(ctrl['c100']['head_weight_sha256']=={k:z[2] for k,z in ref.dit.PINS.items()},'changed head weights');ls._memory(t,core.lb.workspace_bytes(core.N,core.N),ref.RESERVE,ref.LIMIT);ng.synchronize();initial_bytes=st.stats['h2d_bytes'];r.update(store_setup_s=time.monotonic()-start,store_open_count=1,initial_store_h2d_bytes=initial_bytes,head_load_count=1,sealed_attention_handles=2,integer_registrations=4,model_hash=ls.bp.FULL_SHA)
        last_detail=None
        for i in range(STEPS):
            # Re-project the remaining walks from the last COMPLETED walk's
            # measured layers and admit the boundary only if the remaining walks
            # plus the fixed tail still fit the named lease. Never shrinks.
            if last_detail is not None:reproject(reserve,i,last_detail)
            r['budget']['walk_projection_s']=reserve[:];r['budget']['remaining_projection_s']=EXIT_S+UPDATE_S*(STEPS-i)+SAFETY*sum(reserve[i:]);r['budget']['boundary_elapsed_s']=time.monotonic()-begin
            need(auth() and fits(deadline,EXIT_S+UPDATE_S*(STEPS-i),sum(reserve[i:])) and state.step_index==i,'insufficient margin or bad request index');prior=h['steps'][i] if i<2 else None;row={'index':i,'model_clocks_f32le':old.n._fp_words(clocks)};r['steps'].append(row);r['phase']=f'walk_{i}';detail={};row['inflight_walk']=detail
            full,ret=walk(t,npu,lib,auth,st,io,disp,handles,i,rows,cap,media,md,clocks,prior['walk'] if prior else None,detail);r['actual_positive_model_returns']+=1;seen={k:sum(z['backend']==k for z in detail['layers']) for k in ('sealed-C79','sealed-C109-dual-limb',fused.q100.BACKEND)};need(seen==counts(i) and sum('poison_o_sha256' in z for z in detail['layers'])==(0 if i<2 else 50),'unexpected routing/count');row['walk']={k:v for k,v in detail.items() if k!='layers'};row['walk']['consumed_attention']=seen;row['walk']['poison_launches']=0 if i<2 else 50
            # Keep the actual 50-layer audit in a bounded linked private file;
            # avoid truncating a multi-step receipt. Never persist tensors.
            row['walk_file']=f'walk-{i}.json';row['walk_sha256']=save(f'walk-{i}',detail);del row['inflight_walk'];last_detail=detail;r['phase']=f'original_update_{i}';start=time.monotonic();row['native_update']=advance(t,ops,state,full,ret,clocks,i,auth);r['sampler_updates']+=1;del ret,full;media,md,clocks=old._repack(t,ops,state,md);row.update(next_native_clocks_f32le=old.n._fp_words(clocks),next_step_index=state.step_index,next_targets=[ref.fp32_receipt(t,z) for z in (media[2],media[1])],audited_update_repack_s=time.monotonic()-start)
            if prior:need(all(row[k]==prior[k] for k in ('native_update','next_step_index','next_native_clocks_f32le','next_targets')),'C121 original transition not reproduced')
            save(f'complete-step-{i}',row);need(auth() and time.monotonic()<deadline,'expired after native transition')
        need(st.stats['fills']==[1]*10+[4]*40 and st.stats['h2d_bytes']-initial_bytes==STEPS*H2D and len(disp.calls)==10400 and state.step_index==r['actual_positive_model_returns']==r['sampler_updates']==STEPS,'incomplete persistent-store series');r.update(total_step_h2d_bytes=st.stats['h2d_bytes']-initial_bytes,total_int8_launches=len(disp.calls),final_fills=st.stats['fills'][:]);start=time.monotonic()
    ng.synchronize();r['store_exit_s']=time.monotonic()-start;r['store_closed']=st._plan.closed and not st._slots and not st._regs;need(r['store_closed'] is True,'store resources not released')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--diagnostic',required=True,action='store_true');ap.parse_args();from round43_guard import verified
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong C123 marker');c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode());signal.signal(signal.SIGTERM,c.stop_on_term);begin=time.monotonic();r=dict(run_id=RUN,request_sha256=old.REQUEST,c121_original=PARENT,admission_sha256=PLAN_HASH,steps=[],actual_positive_model_returns=0,sampler_updates=0,full_clip=False,completed_clips=0,production_admitted=False,cuda_compared=False,generation_nfe=None,completed=False,phase='gate',runtime={})
    def save(name,v):
        raw=(json.dumps(v,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode();need(len(raw)<262144,'oversize bounded receipt');c.write_new(ROOT/(name+'.json'),raw);return w.sh(raw)
    try:
        auth=verified(ROOT,'c123');ctrl,h=prereqs(auth);so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'wrong OpenMP');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));deadline=begin+LIMIT
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,ctrl,h,r,save,deadline,begin))
        need(auth() and time.monotonic()<deadline and r['runtime']['process_math_modes_restored'] and r['actual_positive_model_returns']==r['sampler_updates']==STEPS and r['store_closed'],'expired or incomplete cleanup');r.update(completed=True,phase='verified_four_original_updates_one_store')
    except Exception as e:
        # Never let a partial walk make the bounded receipt unwritable: persist the
        # audited layer rows to their own file and keep only the reference here.
        for row in r['steps']:
            d=row.pop('inflight_walk',None)
            if d is None:continue
            try:
                row['partial_walk_file']=f"walk-{row['index']}.json";row['partial_walk_sha256']=save(f"walk-{row['index']}",d)
            except Exception as inner:
                row['partial_walk']=dict(layers_completed=len(d.get('layers',())),persisted=False,reason=type(inner).__name__)
        r.update(error_type=type(e).__name__,error=str(e)[:700],location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}' for f in traceback.extract_tb(e.__traceback__)[-8:]]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['wall_s']=time.monotonic()-begin;save('receipt',r);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
