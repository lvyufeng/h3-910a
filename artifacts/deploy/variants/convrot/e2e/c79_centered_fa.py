"""C79 diagnostic: fused FP32 score-centering with a true FP32 softmax mass.
No C75 output is a numeric reference. Only promote a private object after all
fixed-tree, analytic, tail-poison and repeat checks. Does not run a denoiser
step or imply full precision/quality acceptance, or a matched CUDA benchmark.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,importlib,importlib.util,inspect,json,math,os,signal,statistics,sys,time,traceback,types,warnings
from contextlib import ExitStack
from pathlib import Path
if __package__:
    from . import c76_attention_roundoff as p76, c79_tik_softmax as soft
else:
    import c76_attention_roundoff as p76, c79_tik_softmax as soft
old=p76.old;raw,q,prev,ref,lb,c=old.raw,old.q,old.prev,old.ref,old.lb,old.c;need=old.need
RUN='e2e20261210c79';ROOT=Path('/home/h3-convrot-i8-'+RUN);H,N,L,D=q.H,q.N,q.L,q.D
C76='7283a329baed606ba9854cbb5589e1a6e3f4bc80c8561ca3e421ec28518b9090'
CAND='b1_h56_n12992_d128_br64_bc112_c32_k12990_v3_center79'
A=old.ANCHORS+((0,1),(1,0),(1,63),(1,64),(1,112),(17,2047),(42,8967),(55,12988))
DOMAIN={'score_abs_bound':16384,'method':'scaled_q_max_times_live_k_max_times_128','layer_specific_constants':False}
ABI=['q_scaled_fp16_nz','k_fp16_nz','v_fp16_nz','o_fp16_nz','lse_fp32_bhn']

def save(tag,x):
    b=(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();need(len(b)<131072,'oversize evidence');c.write_new(ROOT/(tag+'.json'),b)

def check_history(b):
    need(c.digest(b)==C76,'C76 evidence SHA');r=json.loads(b);z=r['summary']['hypotheses'];need(r['completed'] is True and r['disposition']=='ATTRIBUTION_ONLY_NO_PROMOTION' and r['artifact'] is None and r['summary']['strict_violations_per_anchor']==[7,3]+[0]*16 and z['output_half']['vs_strict_violations']==0 and z['scores_half']['overlap_with_observed_failure_coordinates']==10,'missing source roundoff discriminator')

def _private(name,src,root):
    f=root/(name+'.py');c.write_new(f,src);s=importlib.util.spec_from_file_location('flash_attention.ops.flash_attention.'+name,f);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def build(fa,auth,r):
    home=(c.RUNTIME/'fa/flash_attention/ops/flash_attention').resolve(strict=True);prefix='flash_attention.ops.flash_attention.';mods={};sources={};private=ROOT/'private_source';private.mkdir(mode=0o700);need(auth() and not fa._CACHE and not (ROOT/'fa_cache'/CAND).exists(),'requires fresh source and output')
    for name,pin in old.PINS.items():
        mod=importlib.import_module(prefix+name);file=home/(name+'.py');need(Path(mod.__file__).resolve()==file,'wrong runtime module');b=c.read_small(file,131072);need(c.digest(b)==pin,'runtime source identity');mods[name]=mod;sources[name]=b
    fw=soft.changed_forward(sources['flash_attention_fwd']);ut=old.patch_source(sources['tik_ops_utils']);pf=_private('c79_wide_forward',fw,private);pu=_private('c79_rec',ut,private);need(Path(inspect.getsourcefile(soft.wide_softmax)).resolve()==ROOT/'c79_tik_softmax.py','unbound softmax source');pins={**old.PINS,'private_forward_sha256':c.digest(fw),'private_rec_sha256':c.digest(ut),'softmax_module_sha256':c.digest(c.read_small(ROOT/'c79_tik_softmax.py',131072,private=True)),'driver_sha256':raw.f64.c58.DRIVER_SHA};r['pins']=pins
    stage=importlib.import_module(prefix+'tiling_strategy.strategy');need(Path(stage.__file__).resolve()==home/'tiling_strategy/strategy.py' and mods['attention'].TikOpsUtils is mods['tik_ops_utils'].TikOpsUtils,'wrong builder source');mask=fa._install_key_sequence_limit;key_fn=fa._kernel_cache_key;env={s:os.environ.get(s) for s in ('FA_BR','FA_BC')};paths=list(sys.path);instances=[];seen=[]
    def bind(obj,key_limit):
        need(key_limit==L and not instances and type(obj) is mods['flash_attention_fwd'].FlashAttentionFwd,'wrong build instance');instances.append(obj)
        for name in ('output_norm_and_write','compute_in_each_q_block','compute_in_each_kv_block'):setattr(obj,name,types.MethodType(getattr(pf.FlashAttentionFwd,name),obj))
        utils=obj.tik_ops_utils;need(type(utils) is mods['tik_ops_utils'].TikOpsUtils,'wrong utils instance');utils.calc_vec_rec=types.MethodType(pu.TikOpsUtils.calc_vec_rec,utils)
        def softmax(self,score,li,mi,idx,drop):
            seen.append((int(score.shape[1]),int(score.shape[0])*16,str(score.dtype),str(mi.dtype)));return soft.wide_softmax(self,score,li,mi,idx,drop)
        obj.softmax_compute=types.MethodType(softmax,obj)
    def key(*args,**kw):need(key_fn(*args,**kw)==CAND.removesuffix('_center79'),'physical geometry drift');return CAND
    fa._install_key_sequence_limit=bind;fa._kernel_cache_key=key;begin=time.perf_counter()
    try:p,sym,bd=fa._build(1,H,N,D,br_cap=soft.BR,bc_cap=soft.BC,key_seq_limit=L)
    finally:
        fa._install_key_sequence_limit=mask;fa._kernel_cache_key=key_fn;sys.path[:]=paths
        for k,v in env.items():
            if v is None:os.environ.pop(k,None)
            else:os.environ[k]=v
    need(len(instances)==1 and seen and set(seen)=={(64,112,'float32','float32')},'no actual FP32 score/max builder paths');i=instances.pop();geom=[int(x) for x in (i.Br,i.Bc,i.Tr,i.Tc)];need(geom==[64,112,203,116] and sym==CAND+'__kernel0' and bd==32,'changed physical problem');stem=ROOT/'fa_cache'/CAND/CAND;need(Path(p)==stem.with_suffix('.o'),'unexpected private build');o=c.read_generated(Path(p),8<<20,root=ROOT);meta=c.read_generated(stem.with_suffix('.json'),131072,root=ROOT);md=json.loads(meta);need(md['sha256']==c.digest(o) not in (prev.FA_PINS['o'],p76.PRIVATE_PINS['o']) and md['kernelName']==sym and md['blockDim']==32 and md['fa910a_key_seq_limit']==L and md['fa910a_kernel_version']==3,'bad C79 object');r.update(build_s=time.perf_counter()-begin,actual_Br_Bc_Tr_Tc=geom,score_dtype_sites=seen,score_tile_fp32_ub_bytes=64*112*4,probability_operand_tile_fp16_l1_bytes=64*112*2);return o,meta,sym

def domain(t,qv,k,v):
    # No device-wide materialization of full tensors on host: measure maxima
    # one head at a time across all rows, including padded queries. Masked keys
    # excluded from bound but tested finite in the complete logical input.
    need(qv.device==k.device==v.device==t.device('npu:0') and tuple(qv.shape)==tuple(k.shape)==tuple(v.shape)==(1,H,N,D) and qv.dtype==k.dtype==v.dtype==t.float16,'wrong primary operands');qm=[];km=[]
    for h in range(H):
        need(all(bool(x[0,h].isfinite().all()) for x in (qv,k,v)),'nonfinite attention operand');qm.append((qv[0,h]*q.SCALE).abs().max().float());km.append(k[0,h,:L].abs().max().float())
    a=float(t.stack(qm).max().item());b=float(t.stack(km).max().item());bound=a*b*D;need(math.isfinite(bound) and bound<=soft.LIMIT,'outside C79 shift protocol');return dict(max_abs_scaled_half_q=a,max_abs_live_k=b,dot_bound=bound,limit=soft.LIMIT)

def independent(t,np,qv,k,v,kind):
    fixed=p76.fp.fixed(t,qv,k,v,A,L,q.SCALE).cpu().numpy();other=q.reference_rows(t,qv,k,v,anchors=A).cpu().numpy();repeat=p76.fp.fixed(t,qv,k,v,A,L,q.SCALE).cpu().numpy();need(np.isfinite(fixed).all() and np.isfinite(other).all() and np.array_equal(fixed.view('<u4'),repeat.view('<u4')) and np.allclose(fixed,other,atol=.00001,rtol=.00002),'fixed-tree oracle differs from repeat/independent reduction')
    ls=[]
    for h,i in A:
        score=p76.fp.tree(t,k[0,h,:L].float()*(qv[0,h,i]*q.SCALE).float()[None,:],1);mx=score.max();ls.append(mx+p76.fp.tree(t,(score-mx).exp(),0).log())
    lse=t.stack(ls).cpu().numpy();need(np.isfinite(lse).all(),'bad strict LSE');report=dict(fixed_tree_sha256=c.digest(fixed),original_12_reference_sha256=c.digest(fixed[:12]),repeat_exact=True,fixed_vs_other_max_abs=float(np.abs(fixed-other).max()),sample_count=len(A))
    if kind!='real':
        form,fl=old.formula(np,kind,A);need(np.allclose(form,fixed,atol=.0005,rtol=.0005) and np.allclose(fl,lse,atol=.0005,rtol=.0005),'population reference disagrees');return form,fl,report
    return fixed,lse,report

def check_all(np,t,nd,kind):
    digest=hashlib.sha256();viol=0;nonfinite=0;mx=0.;truth=old.formula(np,kind,[(0,0),(0,1),(1,0),(1,1)])[0] if kind!='real' else None;at,rt=q.TOL['synthetic']
    for h in range(H):
        a=nd[0,h,:L].detach().cpu().contiguous().numpy();digest.update(a);nonfinite+=int((~np.isfinite(a)).sum())
        if truth is not None:
            for i in (0,1):
                target=truth[2*(h%2)+i];dr=np.abs(a[i::2].astype('float32')-target);viol+=int(np.count_nonzero(~np.isfinite(dr)|(dr>at+rt*np.abs(target))));mx=max(mx,float(np.max(np.where(np.isfinite(dr),dr,0.))))
    return dict(raw_live_o_sha256=digest.hexdigest(),all_live_words=H*L*D,live_nonfinite=nonfinite,full_live_analytic_violations=viol if truth is not None else None,full_live_analytic_max_abs=mx if truth is not None else None)

def gate_row(row):return row['sample']['passed'] and row['lse']['violations']==0 and row['zero_or_nonfinite_tile_check'] and row['live_nonfinite']==0 and row['full_live_analytic_violations'] in (None,0) and row['repeat_or_poison_exact']

def probe(t,npu,np,lib,auth,handles,case,qv,k,v,r):
    real=case==raw.CASES[-1];kind='real' if real else case;ng=t.npu;stream=int(ng.current_stream().npu_stream);need(stream and auth(),'expired before oracle');row=r['cases'][case]={};row['input_domain']=domain(t,qv,k,v);g,lse,row['reference']=independent(t,np,qv,k,v,kind);read=raw.Physical(np,lib);tail=(k[:,:,L:].clone(),v[:,:,L:].clone());res=None
    def launch(buf,h,sym):
        need(auth() and stream==int(ng.current_stream().npu_stream),'lease or stream changed');args=(h,sym.encode(),32,*(buf[n].data_ptr() for n in raw.f64.BODY));px=raw.f64.FenceBridge(lib,ng.synchronize,args,stream,before=True,after=True,trace={});px.fa910a_launch(*args,ctypes.c_void_p(stream));ng.synchronize()
    try:
        for tag in ('control','candidate'):
            h,sym=handles[tag];leg=row[tag]={};buf={key:t.empty(H*N*D,device='npu:0',dtype=t.float16).view(raw.NZ) for key in ('q','k','v','o')};buf['l']=t.empty(H*N,device='npu:0',dtype=t.float32).view(1,H,N);raw.f64.gm_operands(t,npu,buf,raw.G);reference=None
            for mode in ('clean','poison','repeat'):
                if mode=='poison':k[:,:,L:].fill_(64);v[:,:,L:].fill_(127)
                else:k[:,:,L:].copy_(tail[0]);v[:,:,L:].copy_(tail[1]);
                for name,z in zip(('q','k','v'),(qv*q.SCALE,k,v)):raw.f64.copy_to_nz(z,buf[name],raw.G)
                buf['o'].fill_(raw.OSENT);buf['l'].fill_(raw.LSENT);raw.f64._drain_torch_and_raw(t,lib,stream);raw.audit_inputs(t,np,read,buf,qv,k,v);launch(buf,h,sym);obs=read.vectors(buf['o'],A);ls=read.lse(buf['l'],A);nd=raw.f64.torch_unpack(buf['o'],raw.G);check=t.stack([nd[0,hh,i] for hh,i in A]).cpu().numpy();need(np.array_equal(check.view('<u2'),obs.view('<u2')),'physical decode mismatch');o=leg[mode]=check_all(np,t,nd,kind);m=scores=old.compare(np,obs,g,'real' if real else 'synthetic');l=raw.compare_lse(np,ls,lse);coverage=raw.scan(t,np,buf);o.update(sample=m,lse=l,zero_or_nonfinite_tile_check=all(not d['fully_untouched_tiles'] and not d['nonfinite_tiles'] for d in coverage.values()),sample_o_sha256=c.digest(obs),sample_lse_sha256=c.digest(ls));sig=(o['raw_live_o_sha256'],o['sample_o_sha256'],o['sample_lse_sha256']);
                if reference is None:reference=sig
                o['repeat_or_poison_exact']=sig==reference;o['passed']=gate_row(o)
                if tag=='candidate' and real and mode=='repeat':res=nd
                del nd
            leg['passed']=all(leg[m]['passed'] for m in ('clean','poison','repeat'))
            if real and tag=='candidate' and leg['passed'] and all(r['cases'][x]['candidate']['passed'] for x in raw.CASES[:3]):
                samples=[]
                for _ in range(3):
                    ng.synchronize();st=time.perf_counter();launch(buf,h,sym);samples.append(time.perf_counter()-st);nd=raw.f64.torch_unpack(buf['o'],raw.G);need(old.word_hash(np,t,nd)==reference[0],'timed words changed');del nd
                leg['timing']={'samples_s':samples,'median_s':statistics.median(samples),'scope':'synchronized clean raw FA call on actual QKV excluding packing and verification; not DiT block or sampler latency'}
            del buf
        r['peak_reserved']=max(r.get('peak_reserved',0),ng.max_memory_reserved(0));need(r['peak_reserved']<=ref.LIMIT,'HBM cap');save('case-'+case,row);return res
    finally:k[:,:,L:].copy_(tail[0]);v[:,:,L:].copy_(tail[1]);ng.synchronize()

def enroll(r,artifact):
    cases=r['cases'];all_ok=set(cases)==set(raw.CASES) and all(row['candidate']['passed'] for row in cases.values());control=cases[raw.CASES[-1]]['control']['clean']['sample']['violations_per_anchor'][:18]==[7,3]+[0]*16 and all(cases[k]['control']['passed'] for k in raw.CASES[:3]);ok=all_ok and control;r.update(independent_oracle_passed=all_ok,control_reproduced=control,completed=True,artifact=artifact if ok else None,disposition='KEEP_PRIVATE_PRIMARY_FA_DIAGNOSTIC' if ok else 'REJECT_OR_UNRESOLVED',phase='completed_oracles');return ok

def measure(t,npu,lib,auth,r):
    import numpy as np,conditioning as con
    check_history(c.read_generated(p76.ROOT/'receipt.json',131072,root=p76.ROOT));_,first12=p76.history(c.read_generated(old.ROOT/'receipt.json',131072,root=old.ROOT),c.read_generated(p76.fp.ROOT/'receipt.json',131072,root=p76.fp.ROOT));need(auth(),'expired');t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});fa=ref.c43.configure_fa(ROOT);need(c.digest(c.read_small(ROOT/'fa910a.py',131072,private=True))==raw.f64.c58.DRIVER_SHA and fa._runtime_core_budget()==32,'wrong FA/SoC');r['phase']='private_build';r['build']={};new,md,sym=build(fa,auth,r['build']);save('build-diagnostic',r['build']);r['cases']={}
    with ExitStack() as stack,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');ctrl=p76.opened(stack,lib,'patched_diagnostic_only');_,path=stack.enter_context(c.sealed_kernel_object(new));handle=lib.fa910a_register(os.fsencode(path),sym.encode());need(handle and sym!=ctrl[1],'new registration refused');handles={'control':ctrl,'candidate':(handle,sym)};r['synthetic_memory']=ref.c43.ls._memory(t,lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT)
        for kind in raw.CASES[:3]:
            r['phase']=kind;need(auth(),'expired');qv,k,v=q.make(t,kind);probe(t,npu,np,lib,auth,handles,kind,qv,k,v,r);del qv,k,v
        r['phase']='real_fixture';kw,tags,proof=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,proof);del kw,tags;r['packing']=p.receipt();ref.check_plan(r['packing']);ng=t.npu
        with ref.c43.ls.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False) as st:
            io=ref._head(st,t,auth);hidden,meta,cl=prev.fixture(t,p,io);del io;co,si,tv,seg,live=prev.prepare_inputs(t,st,hidden,meta);r['real_memory']=ref.c43.ls._memory(t,lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT);calls=[]
            class EndAtAttention(Exception):pass
            def capture(qv,k,v,n_pad):
                need(not calls and n_pad==2,'unadmitted mask');calls.append(1);z=probe(t,npu,np,lib,auth,handles,raw.CASES[-1],qv,k,v,r);del z;raise EndAtAttention()
            with st.layer(0) as layer:
                try:lb._once(t,layer,hidden,co,si,tv,seg,live,capture,tile=lb.TILE,collect=False,poison=False)
                except EndAtAttention:pass
                else:raise ValueError('unexpected consumption of unchecked output')
            need(calls==[1] and r['cases'][raw.CASES[-1]]['reference']['original_12_reference_sha256']==first12,'C74 independent reference changed')
    need(auth(),'expired on release');ar=dict(object_sha256=c.digest(new),metadata_sha256=c.digest(md),symbol=sym,stem='fa_cache/'+CAND+'/'+CAND,block_dim=32,key_seq_limit=L,kernel_geometry=[1,H,N,D,64,112],abi=ABI,pins=r['build']['pins'],input_domain=dict(DOMAIN));return enroll(r,ar)

def main():
    pp=argparse.ArgumentParser(description=__doc__);pp.add_argument('--diagnostic',required=True,action='store_true');pp.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'intent');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,parent='e2e20261210c76',completed=False,phase='gate',full_clip=False,cuda_compared=False,production_admitted=False,artifact=None,anchors=A,score_magnitude_protocol=DOMAIN,c76_receipt_sha256=C76,real_oracle='all valid key rows per selected query, C74 fixed tree repeats + independent C65 reduction; C75 rejected output is control only');start=time.perf_counter()
    try:
        import round43_cases as cases
        from round43_guard import verified
        need(cases.parent('c79')=='e2e20261210c76' and cases.CASES['c79'][1:3]==(600,730),'wrong private case budget');auth=verified(ROOT,'c79');need(auth(),'gate');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'OMP pin');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:r.update(completed=False,artifact=None,phase_at_failure=r['phase'],error=str(e)[:600],error_type=type(e).__name__,disposition='UNRESOLVED');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_s']=time.perf_counter()-start;save('receipt',r);return int(r.get('disposition')!='KEEP_PRIVATE_PRIMARY_FA_DIAGNOSTIC')
if __name__=='__main__':sys.exit(main())
