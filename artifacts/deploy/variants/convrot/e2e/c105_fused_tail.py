"""C105 private two-term fused primary FA: a *single-site* comparison, not an engine.

Future isolated ts58 case: exactly files(c100) U {c105_tik_limb.py,
c105_fused_tail.py,c105-admission.json}; latter contains 12 externally reviewed
C79/C85/C89/C92/C100 pins. Distinct C105 comment, hard 600s,
730s handoff. One actual C92 prefix and original Q/K/V at zero-based index 45;
stop inside that attention callback. No cached activations, emitted block output,
shortened generation or CUDA/clip/whole-stack claim. Compilation only in the
separately authorized TARGET process; no shared SDK or source file modification.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,importlib,json,math,os,re,signal,statistics,sys,time,types,warnings
from contextlib import ExitStack
from pathlib import Path
if __package__:
    from . import c79_centered_fa as c79,c100_tail_precision as q100,c105_tik_limb as limb
else:
    import c79_centered_fa as c79,c100_tail_precision as q100,c105_tik_limb as limb
base,core,c,ls,ref,prev,need=q100.base,q100.core,q100.c,q100.ls,q100.ref,q100.prev,q100.need
RUN='e2e20261210c105';ROOT=core.folder('c105');ADMISSION='c105-admission.json';LIMIT,MARGIN=600,730
C100_SRC='01dd5f2f33a485adbb251744d67d2a778d5c9d9e9bb20c3dbea3b117a5f6a456'
PINS={**q100.PINS,'c100_gate':'e5283770b4dd621334f84f280ee0be7ff209ca815ad90287764e6ff7db4c5d03','c100_receipt':'cd5aff5c661ca312a422f7373b36773b128af9aaa910d8c632aad3efbb1dea7d'}
SYM=limb.KEY+'__kernel0';H,N,L,D=core.H,core.N,core.L,core.D

def review(b,pin):
    need(type(b) is bytes and len(b)<=4096 and core.is_sha(pin) and core.h(b)==pin,'unbound C105 admission')
    def unique(pairs):
        d=dict(pairs);need(len(d)==len(pairs),'duplicate C105 admission field');return d
    p=json.loads(b,object_pairs_hook=unique);need(p==PINS,'twelve independently reviewed original pins required');return p

def passed_c100(b):
    z=core.original(b,PINS['c100_receipt']);need(z['completed'] is True and z['run_id']==q100.RUN and z['phase']=='two_corrected_tail_walks' and z['actual_full_returns']==2 and z['generation_nfe']==0 and z['full_wide_tail_calls']==10 and z['quarantined_c79_calls']==2 and z['reviewed']==q100.PINS and z['runtime']['process_math_modes_restored'],'C100 was not qualified');first=z['walks']['first'];again=z['walks']['repeat'];core.compare_walks(first,again);a,b=(f['layers'][45] for f in (first,again));need(a['backend']==b['backend']==q100.BACKEND and a['full_attention_all_words_sha256']==b['full_attention_all_words_sha256'] and a['reference_sha256']==q100.GOLD45 and a['rejected_control']['sample_sha256']==q100.BAD_SAMPLE and a['second_oracle']['passed'] and a['input_sha256']==base.STOP,'not genuine qualified C100 layer45');return a

def register(cs):
    need('c105' in cs.CASES and cs.CASES['c105'][:3]==('c105_fused_tail',LIMIT,MARGIN),'C105 must be separately registered')
    parent,comment=cs.parent('c105'),cs.comment('c105');files=set(cs.files('c100'))|{'c105_tik_limb.py','c105_fused_tail.py',ADMISSION}
    need(parent in (RUN,q100.RUN) and re.fullmatch('[1-9][0-9]+',comment) and comment not in {cs.comment(k) for k in ('c79','c85','c89','c92','c100') if k in cs.CASES} and set(cs.files('c105'))==files,'C105 manifest or preregistration');return parent,comment,files

def history(auth):
    import round43_cases as cs
    parent,comment,files=register(cs);frozen={**prev.FROZEN,'c89_primary_join.py':base.C89_RUNNER,'c92_certified_domain.py':q100.C92_RUNNER,'c100_tail_precision.py':C100_SRC}
    need(auth() is True,'expired before admission');gate=json.loads(c.read_small(ROOT/'execution-gate.json',16384,private=True));src=prev.bind_gate(gate,'c105',parent,comment,frozen);need(set(src)==files,'wrong C105 inventory');pins=review(c.read_small(ROOT/ADMISSION,4096,private=True),src[ADMISSION]);hist=neg=first=short=dense=None
    for mod in (q100,base,core,c79,limb):
        f=Path(mod.__file__);need(f.resolve()==ROOT/f.name and core.h(c.read_small(ROOT/f.name,131072,private=True))==src[f.name],'changed imported '+f.name)
    def read(k,n,cap):return c.read_generated(core.folder(k)/n,cap,root=core.folder(k))
    for k,p,cm in [('c79','e2e20261210c76',prev.C79_COMMENT),('c85',prev.short.RUN,prev.C85_COMMENT),('c89',prev.short.RUN,base.C89_COMMENT),('c92',base.RUN,q100.C92_COMMENT),('c100',q100.RUN,'7586373676')]:
        g=core.original(read(k,'execution-gate.json',16384),pins[k+'_gate']);ss=prev.bind_gate(g,k,p,cm,{n:v for n,v in frozen.items() if n in cs.files(k)});need(set(ss)==set(cs.files(k)) and all(src[n]==v for n,v in ss.items() if n!='round43_cases.py'),'original '+k+' source drift');b=read(k,'receipt.json',262144)
        if k=='c79':first=core.check_c79(core.original(b,pins['c79_receipt']),pins)
        elif k=='c85':short=prev.short.for_successor(b,pins['c85_receipt'])
        elif k=='c89':
            need(ss[prev.ADMISSION]==base.C89_FILE and prev.review_admission(read(k,prev.ADMISSION,4096),base.C89_FILE)=={a:pins[a] for a in prev.REQUIRED_PINS},'C89 admission');hist=base.prior(b)
        elif k=='c92':
            need(base.review(read(k,base.ADMISSION,4096),ss[base.ADMISSION])==base.PINS,'C92 admission');neg=q100.prior(b,hist)
        else:
            need(q100.review(read(k,q100.ADMISSION,4096),ss[q100.ADMISSION])==q100.PINS,'C100 admission');dense=passed_c100(b)
    z=core.original(read('c51','receipt.json',131072),core.C51);ref.check_plan(z['packing']);need(z['packing']==hist['packing']==neg['packing'] and z['head_weight_pins']==neg['head_weight_sha256'] and short['receipt_sha256']==neg['short_stack_separately_qualified']['receipt_sha256'] and first==neg['walks']['first']['layers'][0]['layer0_full_live_fa_sha256'] and auth(),'different historical fixture');return dict(pins=pins,prior=hist,negative=neg,first=first,dense=dense)


def build(fa,auth,r):
    need(Path(fa.__file__).resolve()==ROOT/'fa910a.py' and core.h(c.read_small(ROOT/'fa910a.py',131072,private=True))==core.raw.f64.c58.DRIVER_SHA and Path(fa._KERNEL_DIR)==ROOT/'fa_cache' and fa._runtime_core_budget()==32,'wrong private build driver/core count')
    home=(c.RUNTIME/'fa/flash_attention/ops/flash_attention').resolve(strict=True);prefix='flash_attention.ops.flash_attention.';mods={};src={};place=ROOT/'private_source';place.mkdir(mode=0o700)
    for name,pin in c79.old.PINS.items():
        mod=importlib.import_module(prefix+name);f=home/(name+'.py');need(Path(mod.__file__).resolve()==f,'nonoriginal package');b=c.read_small(f,131072);need(core.h(b)==pin,'changed builder '+name);mods[name]=mod;src[name]=b
    fw=limb.forward_source(src['flash_attention_fwd']);sm=limb.softmax_source(c.read_small(ROOT/'c79_tik_softmax.py',131072,private=True));rec=c79.old.patch_source(src['tik_ops_utils']);pf=c79._private('c105_fwd',fw,place);ps=c79._private('c105_softmax',sm,place);pr=c79._private('c105_recip',rec,place)
    need(mods['attention'].TikOpsUtils is mods['tik_ops_utils'].TikOpsUtils and Path(importlib.import_module(prefix+'tiling_strategy.strategy').__file__).resolve()==home/'tiling_strategy/strategy.py','unexpected original classes');traces=[];bound=[];mm_sites=[]
    def install(ob,limit):
        need(limit==L and not bound and type(ob) is mods['flash_attention_fwd'].FlashAttentionFwd and type(ob.tik_ops_utils) is mods['tik_ops_utils'].TikOpsUtils,'unexpected builder instance');bound.append(ob)
        for n in ('compute_in_each_q_block','compute_in_each_kv_block','output_norm_and_write','output_compute'):
            setattr(ob,n,types.MethodType(getattr(pf.FlashAttentionFwd,n),ob))
        u=ob.tik_ops_utils;u.calc_vec_rec=types.MethodType(pr.TikOpsUtils.calc_vec_rec,u);orig=u.mmad_compute
        def traced(*args,**kw):
            need(kw['precision_type']=='float32' and list(map(int,args[0].shape))==[7,64,16],'unexpected PV MMAD');mm_sites.append(args[0].name);return orig(*args,**kw)
        u.mmad_compute=traced
        def soft(obj,score,li,mi,ki,drop):
            need(score.dtype==mi.dtype=='float32','narrowed score/origin');out=ps.wide_softmax(obj,score,li,mi,ki,drop);need(isinstance(out[0],tuple) and len(out[0])==2,'single limb softmax');traces.append(tuple(z.name for z in out[0]));return out
        ob.softmax_compute=types.MethodType(soft,ob)
    mask=fa._install_key_sequence_limit;key=fa._kernel_cache_key;paths=list(sys.path);env={name:os.environ.get(name) for name in ('FA_BR','FA_BC')}
    def new_key(*args,**kw):need(key(*args,**kw)==limb.KEY.removesuffix('_dual105'),'altered full geometry');return limb.KEY
    need(auth() and not fa._CACHE and not (ROOT/'fa_cache'/limb.KEY).exists(),'not a fresh candidate build');beg=time.monotonic();fa._kernel_cache_key=new_key;fa._install_key_sequence_limit=install
    try:path,sym,bd=fa._build(1,H,N,D,br_cap=64,bc_cap=112,key_seq_limit=L)
    finally:
        fa._install_key_sequence_limit=mask;fa._kernel_cache_key=key;sys.path[:]=paths
        for n,v in env.items():
            if v is None:os.environ.pop(n,None)
            else:os.environ[n]=v
    need(len(bound)==1 and traces and all(a!=b for a,b in traces) and mm_sites==[n for z in traces for n in z], 'incomplete dual-operand Cube build trace');ob=bound[0];need([int(z) for z in (ob.Br,ob.Bc,ob.Tr,ob.Tc)]==[64,112,203,116] and sym==SYM and bd==32,'unexpected generated geometry')
    stem=ROOT/'fa_cache'/limb.KEY/limb.KEY;need(Path(path)==stem.with_suffix('.o'),'unexpected candidate path');obj=c.read_generated(Path(path),8<<20,root=ROOT);meta=c.read_generated(stem.with_suffix('.json'),131072,root=ROOT);md=json.loads(meta)
    need(md['kernelName']==SYM and md['blockDim']==32 and md['fa910a_key_seq_limit']==L and md['fa910a_kernel_version']==3 and md['sha256']==core.h(obj) and md['sha256'] not in (q100.PINS['c79_object'],*core.REJECTED),'wrong compiled dual object');r.update(private_build_s=time.monotonic()-beg,forward_sha256=core.h(fw),softmax_sha256=core.h(sm),reciprocal_sha256=core.h(rec),original_sources=c79.old.PINS,softmax_sites=traces,pv_mmad_sites=mm_sites,explicit_bytes_per_core=limb.footprint(),object_sha256=core.h(obj),metadata_sha256=core.h(meta),symbol=SYM)
    return obj


def cancellation_formula():
    # 6495 equal-mass K/V pairs of each sign, no extra keys. A one-term
    # probability cast cannot resolve these two neighboring exponentials.
    import numpy as np
    a=float(np.float16(4.*core.raw.q65.SCALE))*2.**-13
    return 4096.*math.tanh(a), math.log(L*math.cosh(a))

def cancellation_banks(t):
    q=t.zeros((1,H,N,D),dtype=t.float16,device='npu:0');q[:,:,:,0].fill_(4.)
    k=t.zeros_like(q);v=t.zeros_like(q)
    k[0,:,:L:2,0].fill_(2.**-13);k[0,:,1:L:2,0].fill_(-2.**-13);v[0,:,:L:2,:].fill_(4096.);v[0,:,1:L:2,:].fill_(-4096.)
    return q,k,v

def whole_stats(t,y,lse):
    o=hashlib.sha256();d=hashlib.sha256()
    for h in range(H):
        a,b=y[0,h],lse[0,h];need(bool(a.isfinite().all()) and bool(b.isfinite().all()),'partial/nonfinite full O or LSE');o.update(a.detach().cpu().contiguous().numpy());d.update(b.detach().cpu().contiguous().numpy())
    return o.hexdigest(),d.hexdigest()

def versus_dense(t,np,a,b):
    # Diagnostic counts only, one physical head's output on target host at once.
    diffs=maxulp=0;maxabs=0.;sse=0.;words=0
    for i in range(H):
        x,y=[z[0,i].detach().cpu().contiguous().numpy() for z in (a,b)]
        xx,yy=[z.view('<u2').astype('i4') for z in (x,y)];order=lambda u:np.where(u>=32768,65535-u,u+32768)
        diffs+=int((xx!=yy).sum());maxulp=max(maxulp,int(np.abs(order(xx)-order(yy)).max()));err=x.astype('d')-y.astype('d');maxabs=max(maxabs,float(np.abs(err).max()));sse+=float((err*err).sum());words+=err.size
    return dict(different_half_words=diffs,max_abs=maxabs,max_ulp=maxulp,rmse=math.sqrt(sse/words),words=words,permitted_difference_is_not_admission=True)

def run_probe(t,op,handle,lib,auth,q,k,v,report,*,real,fixture=None,certified_dense=None):
    """Never returns attention or offers a post-block hidden path."""
    import numpy as np
    need(auth() and all(z.device==t.device('npu:0') and z.dtype==t.float16 and z.shape==core.raw.G.shape and bool(z.isfinite().all()) for z in (q,k,v)),'invalid true bank(s)');scaled=(q*core.raw.q65.SCALE).contiguous();need(bool(scaled.isfinite().all()),'bad half q scaling');domain=report['domain']={};base.certify(t,scaled,k,auth,domain,live=L)
    gold=core.fixed.fixed(t,q,k,v,core.ANCHORS,L,core.raw.q65.SCALE).cpu().contiguous().numpy();other=core.raw.q65.reference_rows(t,q,k,v,anchors=core.ANCHORS,live=L,scale=core.raw.q65.SCALE).cpu().contiguous().numpy();lse=[]
    for h,i in core.ANCHORS:
        s=core.fixed.tree(t,k[0,h,:L].float()*scaled[0,h,i].float()[None,:],1);mx=s.max();lse.append(mx+(core.fixed.tree(t,(s-mx).exp(),0)).log())
    gl=t.stack(lse).cpu().contiguous().numpy();need(np.isfinite(gl).all() and np.isfinite(gold).all() and np.isfinite(other).all(),'nonfinite independent oracles');neg=None
    if real:
        need(domain==op.neg[45]['domain'] and core.h(gold)==q100.GOLD45,'not genuine C92 actual block45 Q/K/V');neg=q100.quarantine(op,{'input_sha256':base.STOP},q,k,v,op.neg[45]);report['negative_control']=dict(sample_sha256=core.h(neg),violations=2,oracle_sha256=core.h(gold),never_returned_to_model=True)
        need(certified_dense and certified_dense['domain']==domain,'missing qualified C100 row source');t.npu.synchronize();beg=time.monotonic();rr={};reference=q100._dense(t,scaled,k,v,L,auth,rr,qt=q100.QT,kt=q100.KT,mm=q100.wide._mm);t.npu.synchronize();elapsed=time.monotonic()-beg;dense_sha=q100.full_words(reference);sample=t.stack([reference[0,h,i] for h,i in core.ANCHORS]).cpu().contiguous().numpy();need(dense_sha==certified_dense['full_attention_all_words_sha256'] and core.h(sample)==certified_dense['sample_sha256'],'full C100 comparison not reproduced');report['c100_comparator']=dict(all_o_sha256=dense_sha,sample_sha256=core.h(sample),wall_s_including_rowwise_gates=elapsed,math=rr)
    else:
        if fixture=='signed_cancellation':
            av,lv=cancellation_formula();analytic=np.full(gold.shape,av,dtype='<f4');al=np.full(gl.shape,lv,dtype='<f4')
        else:analytic,al=c79.old.formula(np,fixture,core.ANCHORS)
        need(np.allclose(gold,analytic,rtol=.0005,atol=.0005) and np.allclose(gl,al,rtol=.0005,atol=.0005),'independent analytic reference disagreement');gold=analytic
    # Fresh Q scaled and K/V re-copied for each leg, new sentinels before every launch.
    def invoke(hdl,sym):
        args=(hdl,sym.encode(),32,*(op.buf[n].data_ptr() for n in core.raw.f64.BODY));tr={};need(auth() and int(t.npu.current_stream().npu_stream)==op.stream,'expired or changed stream');start=time.perf_counter_ns();core.raw.f64.FenceBridge(lib,t.npu.synchronize,args,op.stream,before=True,after=True,trace=tr).fa910a_launch(*args,ctypes.c_void_p(op.stream));t.npu.synchronize();end=time.perf_counter_ns();need(tr==dict(pre_torch_fence=True,pre_raw_stream_sync_rc=0,launch_rc=0,post_raw_stream_sync_rc=0),'bad candidate/control raw launch');return (end-start)*1.e-9
    def sentinels():op.buf['o'].fill_(float('nan'));op.buf['l'].fill_(float('nan'));t.npu.synchronize()
    baseline=None;legs=report['legs']={}
    for mode in ('clean','poison','repeat'):
        kk,vv=k,v
        if mode=='poison':
            kk=k.clone();vv=v.clone();kk[:,:,L:].fill_(64);vv[:,:,L:].fill_(127);need(t.equal(kk[:,:,:L],k[:,:,:L]) and t.equal(vv[:,:,:L],v[:,:,:L]) and bool((kk[:,:,L:]==64).all()) and bool((vv[:,:,L:]==127).all()),'incorrect two-pad poison')
        t.npu.synchronize();wrapper_start=time.perf_counter_ns()
        for n,z in zip(('q','k','v'),(scaled,kk,vv)):core.raw.f64.copy_to_nz(z,op.buf[n],core.raw.G)
        del kk,vv;sentinels();invoke(handle,SYM);out=core.raw.f64.torch_unpack(op.buf['o'],core.raw.G);need(bool(out.isfinite().all()) and bool(op.buf['l'].isfinite().all()),'unwritten/nonfinite fused output');t.npu.synchronize();wrapper_s=(time.perf_counter_ns()-wrapper_start)*1.e-9
        o,lh=whole_stats(t,out,op.buf['l']);obs=t.stack([out[0,h,i] for h,i in core.ANCHORS]).cpu().contiguous().numpy();ol=t.stack([op.buf['l'][0,h,i] for h,i in core.ANCHORS]).cpu().contiguous().numpy();kind='real' if real else 'synthetic';a=core.raw.q65.metrics(np,obs,gold,kind);b=core.raw.q65.metrics(np,obs,other,kind);d=core.raw.compare_lse(np,ol,gl);w=legs[mode]=dict(oracle=a,secondary_oracle=b,lse_oracle=d,all_o_sha256=o,all_lse_sha256=lh,sample_sha256=core.h(obs),all_query_rows=H*N,all_words=H*N*D,pack_init_raw_unpack_finite_s=wrapper_s)
        if baseline is None:baseline=o,lh
        need(a['passed'] and b['passed'] and (o,lh)==baseline and d['violations']==0 and d['all_finite'],'candidate O/LSE numeric/whole-repeat/mask failure')
        if real:
            w['fixed_components']=q100.improvement(np,neg,obs,gold)
            if mode=='clean':report['c100_comparator'].update(versus_dense(t,np,out,reference));del reference
        elif fixture=='signed_cancellation':
            # Mathematically same output at every head/channel/query. Stream one
            # head's real outputs; no export of Q/K/V or full output arrays.
            want=cancellation_formula()[0];vbad=0
            for h in range(H):
                zs=out[0,h,:L].detach().cpu().contiguous().numpy().astype('float32');vbad+=int(np.count_nonzero(~np.isfinite(zs)|(np.abs(zs-want)>.002+.002*abs(want))))
            w['all_valid_analytic_violations']=vbad;need(vbad==0,'full signed compensation witness failed')
        else:
            summ=c79.check_all(np,t,out,fixture);w['all_valid_analytic_violations']=summ['full_live_analytic_violations'];need(summ['full_live_analytic_violations']==summ['live_nonfinite']==0,'analytic full-value output wrong')
        del out
    if real:
        # Reuse only the immutable current-job packed Q/K/V; O and L re-poisoned
        # before ALL timed calls, hashes checked outside clock. No model consumption.
        rr=report['warm_raw_time']={}
        for leg,hdl,sym in [('c79_rejected_A',op.handle,core.SYMBOL),('c105_candidate_B',handle,SYM),('c79_rejected_restored_A',op.handle,core.SYMBOL)]:
            times=[]
            for i in range(4):
                sentinels();dt=invoke(hdl,sym);out=core.raw.f64.torch_unpack(op.buf['o'],core.raw.G)
                if hdl==handle:need(whole_stats(t,out,op.buf['l'])==baseline,'timed candidate drift')
                else:need(core.h(t.stack([out[0,h,j] for h,j in core.ANCHORS]).cpu().contiguous().numpy())==q100.BAD_SAMPLE,'timed C79 not the original rejected output')
                del out
                if i:times.append(dt)
            rr[leg]=dict(samples_s=times,median_s=statistics.median(times),scope='prepacked fenced raw call only; rejected control not an admissible speed baseline')
    need(t.npu.max_memory_reserved(0)<=ref.LIMIT and auth(),'HBM or time cap');report['passed']=True


def once(t,npu,lib,auth,a,r,deadline):
    need(auth() and history(auth)==a and time.monotonic()+320<deadline,'unbound or inadequate C105 admission')
    import conditioning as con
    ls.bp._runtime_guard(t);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});fa=ref.c43.configure_fa(ROOT);r['phase']='single_private_build';meta=r['candidate_build']={};obj=build(fa,auth,meta)
    with ExitStack() as stx,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');o=core.object_for(a);_,p0=stx.enter_context(c.sealed_kernel_object(o));orig=lib.fa910a_register(os.fsencode(p0),core.SYMBOL.encode());_,p1=stx.enter_context(c.sealed_kernel_object(obj));cand=lib.fa910a_register(os.fsencode(p1),SYM.encode());need(orig and cand and orig!=cand,'two sealed registrations required');del o,obj
        walk={'layers':[]};op=q100.Hybrid(t,npu,lib,orig,auth,a,walk);r['cases']={};r['phase']='synthetic'
        for tag in (*core.raw.CASES[:3],'signed_cancellation'):
            q,k,v=(cancellation_banks(t) if tag=='signed_cancellation' else core.raw.q65.make(t,tag));run_probe(t,op,cand,lib,auth,q,k,v,r['cases'].setdefault(tag,{}),real=False,fixture=tag);del q,k,v
        kw,tags,pres=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,pres);del kw,tags;hist=a['negative'];need(p.receipt()==hist['packing'],'wrong fixture input');r['packing']=p.receipt();disp=core._INT8Dispatch(lib);r['phase']='real_prefix';s=stx.enter_context(ls.open_store(t,npu,disp,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False));need(s.stats['fills']==[1]*10+[0]*40 and s.stats['full_sha256']==ls.bp.FULL_SHA and s.stats['marker_count']==200 and s.stats['registrations']==4,'wrong store')
        io=ref._head(s,t,auth);x,md,clocks=core.fixture.fixture(t,p,io);aux=core.fixture.prepare_inputs(t,s,x,md);need(core.residual_words(t,x)[0]==core.PRE and list(md['times'])==hist['model_times'] and list(clocks)==hist['head_clocks'] and core.h(md['position_ids'].detach().cpu().contiguous().numpy())==ref.PACK_PINS['fp32_position_sha256'],'changed heads/packing/clocks');del io
        r['memory_admission']=ls._memory(t,core.lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT);last=core.PRE;r['prefix']=walk
        for idx in range(45):
            need(op.auth(),'expired during prefix');entry=len(disp.calls);w=dict(index=idx,input_sha256=last);walk['layers'].append(w)
            def att(q,k,v,n_pad):
                need(tuple(disp.calls[entry:])==core.KERNEL_ORDER[:13],'incomplete QKV');return op.call(idx,w,q,k,v,n_pad=n_pad)
            with s.layer(idx) as layer:y,_,cnt=core.lb._once(t,layer,x,*aux,att,tile=1024,collect=False,poison=False)
            need(cnt==dict.fromkeys(core.lb.OPS,13) and tuple(disp.calls[entry:])==core.KERNEL_ORDER,'wrong prefix kernel coverage');last,allword=core.residual_words(t,y);w.update(tiles=cnt,successful_int8_launches=52,output_sha256=last,all_rows_sha256=allword);x=y;ls._memory(t,0,ref.RESERVE,ref.LIMIT);need(op.auth() and op.check92==op.checked==idx+1,'prefix mismatch')
        need(last==base.STOP and op.checked==45 and op.check92==45 and len(disp.calls)==2340,'not the actual layer45 input');r['phase']='tail_ingress';entry=len(disp.calls);r['cases']['real45']={}
        class EndAtSite(Exception):pass
        def stop(q,k,v,n_pad):
            need(n_pad==2 and tuple(disp.calls[entry:])==core.KERNEL_ORDER[:13],'wrong layer45 ingress');run_probe(t,op,cand,lib,auth,q,k,v,r['cases']['real45'],real=True,certified_dense=a['dense']);raise EndAtSite
        with s.layer(45) as layer:
            try:core.lb._once(t,layer,x,*aux,stop,tile=1024,collect=False,poison=False)
            except EndAtSite:pass
            else:raise ValueError('unexpected use of block45 attention output')
        need(r['cases']['real45']['passed'] is True and len(disp.calls)==2353 and s.stats['fills']==[1]*46+[0]*4 and auth(),'actual prefix/capture mismatch');r.update(prefix_returns=45,layer45_model_outputs_consumed=0,weights=s.stats['full_sha256'],int8_launches=len(disp.calls),peak_reserved=t.npu.max_memory_reserved(0))
    need(auth() and time.monotonic()<deadline,'expired during cleanup')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args();import round43_cases as cases
    from round43_guard import verified
    parent,issue,_=register(cases);c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',prev.encode(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);beg=time.monotonic();r=dict(run_id=RUN,parent=parent,comment=issue,completed=False,phase='admission',full_clip=False,production_admitted=False,cuda_compared=False,generation_nfe=0,artifact=None,scope='actual prefix then isolated layer45 attention; independent row checks and same-site separately qualified C100 output comparator')
    try:
        auth=verified(ROOT,'c105');a=history(auth);r['reviewed']=a['pins'];r['anchors']=core.ANCHORS;so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(core.h(c.read_small(so,4<<20))==ref.OMP,'OMP mismatch');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={};c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:once(t,n,lib,auth,a,r,beg+LIMIT));need(auth() and r['runtime']['process_math_modes_restored'] is True and time.monotonic()<beg+LIMIT,'restore/lease failed');r.update(completed=True,phase='qualified_single_site',disposition='PASS_LAYER45_DIAGNOSTIC_ONLY',artifact=dict(symbol=SYM,object_sha256=r['candidate_build']['object_sha256'],metadata_sha256=r['candidate_build']['metadata_sha256'],stem='fa_cache/'+limb.KEY+'/'+limb.KEY,block_dim=32,key_seq_limit=L,kernel_geometry=[1,H,N,D,64,112],abi=core.ABI))
    except Exception as e:r.update(completed=False,error_type=type(e).__name__,error=str(e)[:640],disposition='REJECT_OR_INCOMPLETE',artifact=None)
    r['attempt_wall_s']=time.monotonic()-beg;data=prev.encode(r);need(len(data)<262144,'oversize C105 receipt');c.write_new(ROOT/'receipt.json',data);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
