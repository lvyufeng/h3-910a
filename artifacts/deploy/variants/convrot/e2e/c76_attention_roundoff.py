"""C76 error attribution ONLY. Two retained, rejected D128 kernels may be called
as quarantined *test subjects*. Neither is admitted as a backend or returned to
the block. No rebuild, model rollout, tuning a tolerance, CUDA or timing claim.

Precision ladder = device-side controlled arithmetic hypotheses, not a trace
of hidden ISA values. Key-order, full key extent, original FP16 Q scale and C74
FP32 pairwise tree are fixed. Only digests, counts, bounded statistics and signed
errors for the previously failing coordinates leave the target process.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,math,os,signal,sys,time,traceback,warnings
from contextlib import ExitStack
from pathlib import Path
if __package__:
    from . import c75_reciprocal_fa as old,c74_tree_reference as fp
else:
    import c75_reciprocal_fa as old,c74_tree_reference as fp
raw,q,prev,ref,lb,c=old.raw,old.q,old.prev,old.ref,old.lb,old.c
need=old.need;A=old.ANCHORS;N,L,H,D=old.N,old.L,old.H,old.D;BC=224
RUN='e2e20261210c76';ROOT=Path('/home/h3-convrot-i8-'+RUN)
C75='b1962bad91d08e6fe02bd991c28ab59a8353e2f99c0ffd5a13576bed92883caf';C74='10a79b203c6172557ac86312139a90c12a9dce69cb59ed9854871c2e3babcab7'
PRIVATE_PINS={'o':'2486fc8c51814bb953f066824e16f9bd6022df74df3564af71878fb1980d392f','json':'36943aa3a86c788619045339bf055d4f7499785b47e3eee26343d5be2de78b2a'}
REFERENCE_CHECK=.00001,.00002
ROOTS={'control':q.b.ROOT,'patched_diagnostic_only':old.ROOT}
STAGES=('output_half','max_half_only','scores_half','scores_center_half','scores_center_exp_half','prob_half_counterfactual','online_f32','online_half_scores','online_half_center_exp','online_half_normalized_counterfactual')

def save(tag,x):
    data=(json.dumps(x,sort_keys=True,allow_nan=False,indent=2)+'\n').encode();need(len(data)<=131072,'oversize summary');c.write_new(ROOT/(tag+'.json'),data)

def history(b75,b74):
    need(c.digest(b75)==C75 and c.digest(b74)==C74,'prior receipt identity');a,z=json.loads(b75),json.loads(b74);need(a['run_id']==old.RUN and a['completed'] and a['disposition']=='REJECT_OR_UNRESOLVED' and a['artifact'] is None and a['oracle_passed'] is False and a['anchors']==[list(a) for a in A] and len(A)==18,'cannot use retained reject for attribution');g=a['cases'][raw.CASES[-1]];p=g['candidate']['clean']['sample'];need(p['violations_per_anchor']==[7,3]+[0]*16 and p['violations']==10 and g['baseline']['clean']['sample']['violations']==1031 and all(a['cases'][s]['candidate']['passed'] for s in raw.CASES[:3]) and z['real']['repeat_wrong_f32_words']==z['real']['tree_vs_reduction_violations']==0,'prior fault or independent control has changed');return g,z['real']['reference_sha256']

def opened(cstack,npu_lib,which):
    # Never read a service/backend registry: only the two exact original files
    # that the controller verified independently after the rejected C75 trial.
    cand=which=='patched_diagnostic_only';root=ROOTS[which];key=old.CAND if cand else prev.FA_NAME;pins=PRIVATE_PINS if cand else prev.FA_PINS
    stem=root/'fa_cache'/key/key;obj=c.read_generated(stem.with_suffix('.o'),8<<20,root=root);mt=c.read_generated(stem.with_suffix('.json'),131072,root=root);sym=key+'__kernel0';m=json.loads(mt)
    need(c.digest(obj)==pins['o']==m['sha256'] and c.digest(mt)==pins['json'] and m['kernelName']==sym and m['blockDim']==32 and m['fa910a_kernel_version']==3 and m['fa910a_key_seq_limit']==L,'rejected diagnostic object identity or geometry')
    _,path=cstack.enter_context(c.sealed_kernel_object(obj));handle=npu_lib.fa910a_register(os.fsencode(path),sym.encode());need(handle,'sealed diagnostic registration failed');return handle,sym

def half(x):return x.half().float()

def global_variant(t,s,v,*,round_score=False,round_max=False,round_center=False,round_exp=False,round_probability=False):
    x=half(s) if round_score else s;m=x.max();m=half(m) if round_max else m;u=x-m;u=half(u) if round_center else u;e=u.exp();e=half(e) if round_exp else e;den=fp.tree(t,e,0);p=e/den;p=half(p) if round_probability else p;return fp.tree(t,p[:,None]*v,0),m+den.log()

def online_variant(t,s,v,bc,*,round_score=False,round_center_exp=False,round_normalized=False):
    """Prefix maxima and all positive weights kept; no local-window attention.
    Tile sums use a fixed FP32 tree rather than emulating an undocumented MMAD
    instruction. FP16-normalized running O is an explicit negative control;
    the archived source normally has wide numerator and denominator state.
    """
    need(type(bc) is int and bc>0 and s.ndim==1 and len(s)==len(v)>0 and v.ndim==2,'bad variant geometry');n=len(s);pad=(-n)%bc;ss=half(s) if round_score else s
    if pad:ss=t.cat((ss,ss.new_full((pad,),-float('inf'))));v=t.cat((v,v.new_zeros((pad,v.shape[1]))))
    ss=ss.reshape(-1,bc);vv=v.view(len(ss),bc,-1);localmax=ss.amax(1);maxima=[]
    for i in range(len(ss)):maxima.append(localmax[i] if i==0 else t.maximum(maxima[-1],localmax[i]))
    m=t.stack(maxima);u=ss-m[:,None];e=half(half(u).exp()) if round_center_exp else u.exp();den=fp.tree(t,e,1);numer=fp.tree(t,e[:,:,None]*vv,1);d=den[0];o=numer[0];norm=half(o/d) if round_normalized else None
    for i in range(1,len(ss)):
        a=(m[i-1]-m[i]).exp();newd=d*a+den[i]
        if round_normalized:norm=half((norm*(d*a)+numer[i])/newd)
        else:o=o*a+numer[i]
        d=newd
    return norm if round_normalized else o/d,m[-1]+d.log()

def ladder(t,qv,k,v,scale,bc):
    # Only the selected head's K/V and single query are consumed. No CPU model
    # matmul; pointwise FP32 products and specified tree reductions on the NPU.
    s=fp.tree(t,k.float()*(qv*scale).float()[None,:],1);vv=v.float();base,lse=global_variant(t,s,vv);ans={'output_half':(half(base),lse)}
    for name,flags in [('max_half_only',dict(round_max=True)),('scores_half',dict(round_score=True)),('scores_center_half',dict(round_score=True,round_center=True)),('scores_center_exp_half',dict(round_score=True,round_center=True,round_exp=True)),('prob_half_counterfactual',dict(round_score=True,round_center=True,round_exp=True,round_probability=True))]:
        h,l=global_variant(t,s,vv,**flags);ans[name]=half(h),l
    for name,flags in [('online_f32',{}),('online_half_scores',dict(round_score=True)),('online_half_center_exp',dict(round_score=True,round_center_exp=True)),('online_half_normalized_counterfactual',dict(round_score=True,round_center_exp=True,round_normalized=True))]:
        h,l=online_variant(t,s,vv,bc,**flags);ans[name]=half(h),l
    e=(s-s.max()).exp();den=fp.tree(t,e,0);p=e/den;dr=(half(s)-s).abs();summary=t.stack((s.min(),s.max(),s.mean(),s.square().mean().sqrt(),dr.max(),dr.mean(),den,1./fp.tree(t,p*p,0),p.max(),vv.abs().max()));return ans,summary

def raw_results(t,npu,np,lib,auth,handles,qv,k,v,archive,report):
    stream=int(t.npu.current_stream().npu_stream);need(stream!=0 and auth(),'wrong stream/lease');buf={z:t.empty(H*N*D,device='npu:0',dtype=t.float16).view(raw.NZ) for z in ('q','k','v','o')};buf['l']=t.empty(H*N,device='npu:0',dtype=t.float32).view(1,H,N);raw.f64.gm_operands(t,npu,buf,raw.G);read=raw.Physical(np,lib);results={};tail=(k[:,:,L:].clone(),v[:,:,L:].clone());ng=t.npu
    try:
        for tag in ('control','patched_diagnostic_only'):
            row=report.setdefault('observed_raw',{})[tag]={};arc=archive['baseline' if tag=='control' else 'candidate'];h,sym=handles[tag]
            for mode in ('clean','poison','repeat'):
                need(auth() and stream==int(ng.current_stream().npu_stream),'expired or changed stream');
                if mode=='poison':k[:,:,L:].fill_(64);v[:,:,L:].fill_(127)
                else:k[:,:,L:].copy_(tail[0]);v[:,:,L:].copy_(tail[1]);
                for name,z in zip(('q','k','v'),(qv*q.SCALE,k,v)):raw.f64.copy_to_nz(z,buf[name],raw.G)
                buf['o'].fill_(raw.OSENT);buf['l'].fill_(raw.LSENT);raw.f64._drain_torch_and_raw(t,lib,stream);raw.audit_inputs(t,np,read,buf,qv,k,v);args=(h,sym.encode(),32,*(buf[z].data_ptr() for z in raw.f64.BODY));proxy=raw.f64.FenceBridge(lib,ng.synchronize,args,stream,before=True,after=True,trace={});proxy.fa910a_launch(*args,ctypes.c_void_p(stream));ng.synchronize()
                obs=read.vectors(buf['o'],A);ls=read.lse(buf['l'],A);nd=raw.f64.torch_unpack(buf['o'],raw.G);g=old.word_hash(np,t,nd);del nd;row[mode]=dict(sampled_fp16_sha256=hashlib.sha256(obs).hexdigest(),lse_sha256=hashlib.sha256(ls).hexdigest(),all_live_sha256=g,all_live_words=H*L*D,archive_sha_match=g==arc[mode]['raw_live_o_sha256'],finite=bool(np.isfinite(ls).all() and np.isfinite(obs).all()));need(row[mode]['finite'] and row[mode]['archive_sha_match'],'C75 live raw output not reproduced')
                if mode=='clean':results[tag]=(obs.copy(),ls.copy())
                else:need(np.array_equal(results[tag][0].view('<u2'),obs.view('<u2')) and np.array_equal(results[tag][1].view('<u4'),ls.view('<u4')),'poison or repeat changed anchor O/LSE')
            save('raw-'+tag,row)
    finally:k[:,:,L:].copy_(tail[0]);v[:,:,L:].copy_(tail[1]);ng.synchronize()
    return results

def attribute(np,strict,obs,raw_lse,models,lmodels,strict_lse):
    need(obs.shape==strict.shape and len(strict)==len(A) and strict.shape[1]==D,'anchor extent');need(np.isfinite(obs).all() and np.isfinite(raw_lse).all() and np.isfinite(strict).all() and all(np.isfinite(v).all() for v in (*models.values(),*lmodels.values())),'nonfinite measured/hypothesized outputs');o=obs.astype('float64');s=strict.astype('float64');at,rt=q.TOL['real'];tol=at+rt*np.abs(s);bad=np.abs(o-s)>tol;idx=np.argwhere(bad);need(len(idx)<=32,'too many failure coordinates for bounded report');summ={};focus=[]
    for name in STAGES:
        z=models[name].astype('float64');err=np.abs(z-o);em=np.abs(z-s);ls=lmodels[name];summ[name]=dict(fp16_agree_observed=int(np.count_nonzero(z.astype('<f2').view('<u2')==obs.view('<u2'))),fp16_words=int(obs.size),mae_to_observed=float(err.mean()),mae_to_observed_on_failed=float(err[bad].mean()) if len(idx) else None,max_abs_to_observed=float(err.max()),max_abs_to_strict=float(em.max()),vs_strict_violations=int((em>tol).sum()),overlap_with_observed_failure_coordinates=int(((em>tol)&bad).sum()),max_lse_delta_to_observed=float(np.abs(ls.astype('float64')-raw_lse).max()),max_lse_delta_to_strict=float(np.abs(ls.astype('float64')-strict_lse).max()))
    for a,ch in idx:
        h,i=A[a];focus.append(dict(head=h,query=i,channel=int(ch),signed_raw_minus_ref=float(o[a,ch]-s[a,ch]),allowed=float(tol[a,ch]),models={nm:{'signed_minus_ref':float(float(models[nm][a,ch])-s[a,ch]),'signed_minus_observed':float(float(models[nm][a,ch])-o[a,ch])} for nm in STAGES}))
    return dict(hypotheses=summ,strict_violations_per_anchor=bad.sum(1).tolist(),failed_coordinates=focus,selection='No best backend or causal verdict inferred from nearest simulation.')

def probe(t,npu,np,lib,auth,handles,qv,k,v,archive,pin,r):
    need(auth(),'expired before diagnostic');r['phase']='reproduce_raw';ng=t.npu;ng.reset_peak_memory_stats(0);res=raw_results(t,npu,np,lib,auth,handles,qv,k,v,archive,r);r['phase']='stable_strict'
    def take(fn):return fn(t,qv,k,v,A,L,q.SCALE).cpu().contiguous().numpy().copy()
    g=take(fp.fixed);rep=take(fp.fixed);legacy=take(q.reference_rows);delrep=int(np.count_nonzero(g.view('<u4')!=rep.view('<u4')));delta=np.abs(g.astype('float64')-legacy.astype('float64'));need(np.isfinite(g).all() and np.isfinite(legacy).all(),'nonfinite independent reference');a,rt=REFERENCE_CHECK;bad=int(np.count_nonzero(delta>a+rt*np.abs(legacy)));h=hashlib.sha256(g[:len(q.ANCHORS)]).hexdigest();r['oracle']=dict(rows=len(A),valid_keys=L,sampled_words=g.size,tree_sha256=hashlib.sha256(g).hexdigest(),repeat_word_diff=delrep,vs_stock_max_abs=float(delta.max()),vs_stock_violations=bad,prior_12_row_sha256=h,prior_12_match=h==pin);need(not delrep and not bad and h==pin,'fixed tree reference not reproduced')
    r['phase']='validate_fault_locations'
    for tag,(o,l) in res.items():
        hp=archive['candidate' if tag=='patched_diagnostic_only' else 'baseline']['clean']['sample'];metrics=old.compare(np,o,g,'real');r['observed_raw'][tag]['vs_fixed']=metrics;need(metrics['violations_per_anchor']==hp['violations_per_anchor'],'C75 violation coordinates distribution changed')
    save('02-reproduce',dict(oracle=r['oracle'],observed=r['observed_raw']));r['phase']='model_ladder';models={n:[] for n in STAGES};lse={n:[] for n in STAGES};stats=[]
    for h,i in A:
        need(auth(),'expired in precision ladder');out,ss=ladder(t,qv[0,h,i],k[0,h,:L],v[0,h,:L],q.SCALE,BC);zs=t.stack([out[n][0] for n in STAGES]).cpu().numpy();ls=t.stack([out[n][1] for n in STAGES]).cpu().numpy();vstats=ss.cpu().tolist();need(all(math.isfinite(x) for x in vstats),'nonfinite moment');stats.append(vstats)
        for a,n in enumerate(STAGES):models[n].append(zs[a]);lse[n].append(ls[a])
    vals={nm:np.stack(m) for nm,m in models.items()};lsvals={nm:np.asarray(m) for nm,m in lse.items()};obs,ls=res['patched_diagnostic_only'];strict_lse=old.real_lse(t,qv,k);r['summary']=attribute(np,g,obs,ls,vals,lsvals,strict_lse);r['row_stats_columns']=['score_min','score_max','score_mean','score_rms','fp16_score_delta_max','fp16_score_delta_mean','stable_exp_denom','effective_key_count','max_probability','max_abs_live_value'];r['row_stats']=stats;r.update(peak_allocated=ng.max_memory_allocated(0),peak_reserved=ng.max_memory_reserved(0));need(r['peak_reserved']<=ref.LIMIT,'HBM cap');save('03-attribution',r['summary'])

class StopAfterProbe(Exception):pass

def measure(t,npu,lib,auth,r):
    import numpy as np,conditioning as con
    need(auth(),'gate');archive,pin=history(c.read_generated(old.ROOT/'receipt.json',131072,root=old.ROOT),c.read_generated(fp.ROOT/'receipt.json',131072,root=fp.ROOT));t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});r['phase']='load_fixture';kw,tags,token=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,token);del kw,tags;r['packing']=p.receipt();ref.check_plan(r['packing'])
    with ExitStack() as stack,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');handles={k:opened(stack,lib,k) for k in ROOTS}
        with ref.c43.ls.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False) as st:
            io=ref._head(st,t,auth);h,md,clocks=prev.fixture(t,p,io);del io;co,si,tv,seg,live=prev.prepare_inputs(t,st,h,md);r['memory_admission']=ref.c43.ls._memory(t,lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT);need(live==L and lb._proof(t,h,L)==q.b.golds(c.read_generated(prev.ROOT/'receipt.json',131072,root=prev.ROOT),c.read_generated(ref.ROOT/'03-full-block0.json',131072,root=ref.ROOT))[0]['input'],'different pre-block input');r.update(seed=ref.SEED,model_times=md['times'],role_times=clocks);calls=[]
            def callback(qv,k,v,n_pad):
                need(not calls and auth() and n_pad==2 and qv.shape==raw.G.shape,'wrong attention site');calls.append(1);probe(t,npu,np,lib,auth,handles,qv,k,v,archive,pin,r);raise StopAfterProbe()
            # Catch before leaving store.layer; stop the diagnostic at its intended
            # observation point. Never propagate the rejected object's output.
            with st.layer(0) as layer:
                try:lb._once(t,layer,h,co,si,tv,seg,L,callback,tile=lb.TILE,collect=False,poison=False)
                except StopAfterProbe:pass
                else:raise ValueError('block unexpectedly consumed a rejected output')
            need(calls==[1] and auth(),'abandoned observation or expired')
    r.update(completed=True,phase='end_at_attention_callback',disposition='ATTRIBUTION_ONLY_NO_PROMOTION')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',required=True,action='store_true');p.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,phase='fresh_lease',completed=False,production_admitted=False,acceptance_allowed=False,artifact=None,full_clip=False,compiled=False,anchors=A,c75_rejected_sha256=C75,c74_receipt_sha256=C74,diagnostic_only_private_pins=PRIVATE_PINS,modeling_scope='Controlled arithmetic probes only, not real internal TIK quantities. Score dot is independent FP32 pairwise tree, FP16 means one round-to-nearest cast through torch half; exponential is torch FP32 exp with optional FP16 result. Online uses global prefix max over 224-key tiles, tree FP32 local mass/moments, then sequential FP32 updates. Normalized FP16 states are counterfactuals. No hidden-state payloads or backend choice are exported.');beg=time.perf_counter()
    try:
        from round43_guard import verified
        import round43_cases as cases
        need(cases.parent('c76')==RUN and cases.CASES['c76'][1:3]==(300,420),'fresh registered C76-only parent/budget required');auth=verified(ROOT,'c76');need(auth(),'invalid new gate');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'OMP');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:640],disposition='INCOMPLETE_NO_PROMOTION');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_s']=time.perf_counter()-beg;save('receipt',r);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
