"""C65: independent attention verification, not an inference backend.
Published masked C57 kernel, actual physical card 0, two launch orders. Strict
oracle runs only sampled *full query rows* on the NPU and always includes all
12990 valid K/V rows. No CPU GEMM, no [N,N] score, no new FA build. The C51
real-weight block is fed its documented synthetic post-refiner/media fixture.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,math,os,signal,sys,time,traceback,warnings
from contextlib import contextmanager
from pathlib import Path
if __package__:from . import c57_breakdown as b
else:import c57_breakdown as b
prev,ref,c,lb=b.prev,b.ref,b.c,b.lb
RUN='e2e20261210c65';ROOT=Path('/home/h3-convrot-i8-'+RUN);N,L,H,D=12992,12990,56,128
GROUP=4480;SCALE=1/math.sqrt(128);MODES=('published','fenced')
# Deliberately cover text, both image-conditioning segments, stereo audio, video,
# tile boundaries, Q indices in the last tile, and two *padded queries* (keys masked).
ANCHORS=((0,0),(1,111),(7,733),(15,734),(21,1084),(31,1434),(40,1612),(47,1790),(54,12288),(55,12989),(0,12990),(55,12991))
TOL={'synthetic':(.002,.002),'real':(.002,.005)};RRMSE=.02
need=b.need

def save(tag,obj):
    raw=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();need(len(raw)<131072,'oversize receipt');c.write_new(ROOT/(tag+'.json'),raw)

def reference_rows(t,q,k,v,anchors=ANCHORS,live=L,scale=SCALE):
    """FP16-scaled Q (as published), FP32 sums, stable exp, denominator and PV.
    At most one head slice's K/V plus row products in memory; no CANN FA/SDPA,
    BLAS or dense attention. CPU tests may call this function with CPU tensors.
    """
    need(q.device==k.device==v.device and q.shape==k.shape==v.shape and q.ndim==4 and q.shape[0]==1 and q.dtype==k.dtype==v.dtype==t.float16 and 0<live<=q.shape[2] and all(0<=h<q.shape[1] and 0<=i<q.shape[2] for h,i in anchors),'oracle input');out=[]
    for h,i in anchors:
        qs=(q[0,h,i]*scale).float();kk=k[0,h,:live,:].float();vv=v[0,h,:live,:].float()
        scores=(kk*qs[None,:]).sum(dim=1,dtype=t.float32);weight=(scores-scores.max()).exp();weight=weight/weight.sum(dtype=t.float32)
        out.append((vv*weight[:,None]).sum(dim=0,dtype=t.float32))
    return t.stack(out).contiguous()

def analytic(np,case):
    """Independent population formula from fixture literals; no activation readback."""
    scaleq=float(np.float16(np.float16(4.)*SCALE));out=[];index=np.arange(D);cpat=np.where(index%2==0,1.,-.5)
    for h,i in ANCHORS:
        sign=1 if h%2==0 else -1; qs=scaleq*(1 if i%2==0 else -1);scores=({'uniform':(0.,0.,0.),'two_pop':(-2*qs,3*qs,3*qs),'last_valid':(0.,0.,32*qs)}[case]);p=np.exp(np.array(scores)-max(scores))*[GROUP,L-GROUP-1,1];p/=p.sum();out.append(sign*cpat*(p[0]*-.5+p[1]*1.25+p[2]*(256. if case=='uniform' else -1.5)))
    return np.stack(out).astype('<f4')

def make(t,case):
    sh=(1,H,N,D);dev='npu:0';q=t.zeros(sh,device=dev,dtype=t.float16);k=t.zeros_like(q);v=t.empty_like(q);s=(t.arange(H,device=dev,dtype=t.int32)%2).float().mul_(-2).add_(1).half().view(1,H,1,1);ch=t.tensor([1.,-.5],device=dev,dtype=t.float16).repeat(D//2).view(1,1,1,D);pat=s*ch
    v[:,:,:GROUP,:].copy_((pat*-.5).expand(1,H,GROUP,D));v[:,:,GROUP:L-1,:].copy_((pat*1.25).expand(1,H,L-GROUP-1,D));v[:,:,L-1:L,:].copy_(pat*(256. if case=='uniform' else -1.5));v[:,:,L:,:].zero_()
    if case!='uniform':
        q[:,:,::2,0].fill_(4.);q[:,:,1::2,0].fill_(-4.)
        if case=='two_pop':k[:,:,:GROUP,0].fill_(-2.);k[:,:,GROUP:L,0].fill_(3.)
        else:k[:,:,L-1,0].fill_(32.)
    return q,k,v

def metrics(np,actual,want,kind):
    atol,rtol=TOL[kind];a=np.asarray(actual,dtype=np.float64);g=np.asarray(want,dtype=np.float64);need(a.shape==g.shape and a.ndim==2,'oracle result geometry');ok=np.isfinite(a)&np.isfinite(g);nonfinite=int((~ok).sum())
    if nonfinite:return dict(exact_shape=list(a.shape),nonfinite=nonfinite,passed=False)
    d=np.abs(a-g);tol=atol+rtol*np.abs(g);rm=np.sqrt(np.mean(d*d,axis=1));scale=np.sqrt(np.mean(g*g,axis=1));nontrivial=scale>.01;rel=rm[nontrivial]/scale[nontrivial] if nontrivial.any() else np.zeros(1);where=np.unravel_index(int(d.argmax()),d.shape);violations=int((d>tol).sum());badrows=int((rel>RRMSE).sum()) if kind=='real' else 0
    return dict(words=a.size,nonfinite=0,abs_tol=atol,rel_tol=rtol,violations=violations,real_row_rrmse_violations=badrows,nontrivial_rows=int(nontrivial.sum()),max_row_rrmse=float(rel.max()),max_abs=float(d[where]),mean_abs=float(d.mean()),worst_anchor_index=int(where[0]),worst_channel=int(where[1]),reference_rms=float(np.sqrt(np.mean(g*g))),observed_rms=float(np.sqrt(np.mean(a*a))),passed=not violations and not badrows)

def install(fa):
    # Copy control cache only; check computed path before first FA. No fallbacks.
    rown=fa._kernel_sequence_length(N,D,enabled=fa._USE_TILE_PADDING);key=fa._kernel_cache_key(1,H,rown,D,fa.pick_tile(rown,128),fa.pick_tile(rown,304),fa._runtime_core_budget(),L)
    need(key==prev.FA_NAME and rown==N and not fa._CACHE and Path(fa._KERNEL_DIR)==ROOT/'fa_cache','wrong baseline shape/key');dst=ROOT/'fa_cache'/key;dst.mkdir(mode=0o700,parents=True)
    for ext,sha in prev.FA_PINS.items():
        name=key+'.'+ext;data=c.read_generated(b.ROOT/'fa_cache'/key/name,8<<20,root=b.ROOT);need(c.digest(data)==sha,'C57 FA object/meta changed');c.write_new(dst/name,data)

@contextmanager
def fences(fa,ng,enabled,proof):
    """Only change launch ordering, never the object, stream, inputs or output math."""
    old=fa._lib;real=old()
    class Proxy:
        def __getattr__(self,name):return getattr(real,name)
        def fa910a_launch(self,h,sym,bd,*args):
            name=sym.decode();need(name==prev.FA_NAME+'__kernel0','unrecognized kernel');proof['symbol']=name;proof['block_dim']=int(bd);proof['launches']+=1
            if enabled:ng.synchronize()
            rc=real.fa910a_launch(h,sym,bd,*args)
            if enabled and rc==0:need(real.fa910a_sync(args[-1])==0,'raw stream sync failed')
            return rc
    px=Proxy();fa._lib=lambda:px
    try:yield
    finally:fa._lib=old

def transfer(t,x,half):
    need(x.device==t.device('npu:0') and x.shape==(len(ANCHORS),D) and x.dtype==(t.float16 if half else t.float32),'bounded readback only');return x.detach().cpu().contiguous().numpy()

def run_case(t,fa,auth,r,label,q,k,v,*,formula=None):
    import numpy as np
    ng=t.npu;need(auth() and all(x.shape==(1,H,N,D) and x.device==t.device('npu:0') and x.dtype==t.float16 for x in (q,k,v)),'wrong FA arguments');row=r.setdefault('cases',{}).setdefault(label,{});kind='real' if formula is None else 'synthetic';ng.synchronize();ts=time.perf_counter();strict=transfer(t,reference_rows(t,q,k,v),False);row.update(reference_wall_s=time.perf_counter()-ts,reference_sha256=hashlib.sha256(strict).hexdigest(),bounded_oracle_d2h_bytes=strict.nbytes,oracle_kind=kind);want=strict if formula is None else formula
    if formula is not None:
        ds=np.abs(strict-formula);row['independent_formula_max_abs']=float(ds.max()) if np.isfinite(ds).all() else None;row['strict_matches_analytic']=bool(np.isfinite(ds).all() and np.all(ds<=.0005+.0005*np.abs(formula)))
    pristine_k=k[:,:,L:,:].clone();pristine_v=v[:,:,L:,:].clone();control=None;sampled={};failed=[]
    try:
        for poison in (False,True):
            if poison:k[:,:,L:,:].fill_(64.);v[:,:,L:,:].fill_(127.)
            for name in MODES:
                need(auth(),'lease expired inside FA checks');tag=name+('_poison' if poison else '_clean');case=row[tag]={'launches':0};ng.synchronize();start=time.perf_counter()
                with fences(fa,ng,name=='fenced',case):o=fa.flash_attention_910a(q,k,v,n_pad=N-L)
                ng.synchronize();case['call_sync_s']=time.perf_counter()-start;need(case['launches']==1 and o.shape==q.shape and o.dtype==q.dtype and o.device==q.device,'wrong dispatch/output');samples=transfer(t,t.stack([o[0,h,i] for h,i in ANCHORS]),True);sampled[tag]=samples.view('<u2').copy();row['bounded_oracle_d2h_bytes']+=samples.nbytes
                case.update(metrics(np,samples,want,kind),sample_fp16_sha256=hashlib.sha256(samples).hexdigest());
                if not case['passed']:failed.append(tag)
                if label=='block0_real_projection_fixture' and tag=='published_clean':control=o
                del o
        row['ordering_differences_clean']=int(np.count_nonzero(sampled['published_clean']!=sampled['fenced_clean']));row['ordering_differences_poison']=int(np.count_nonzero(sampled['published_poison']!=sampled['fenced_poison']));row['poison_differences']={n:int(np.count_nonzero(sampled[n+'_clean']!=sampled[n+'_poison'])) for n in MODES};row['failed_reference_cases']=failed
        row['passed']=not failed and row.get('strict_matches_analytic',True) and not any(row['poison_differences'].values()) and row['ordering_differences_clean']==row['ordering_differences_poison']==0
    finally:k[:,:,L:,:].copy_(pristine_k);v[:,:,L:,:].copy_(pristine_v);ng.synchronize()
    row.update(peak_allocated=ng.max_memory_allocated(0),peak_reserved=ng.max_memory_reserved(0));need(row['peak_reserved']<=ref.LIMIT,'HBM limit');save('case-'+label,row);return control

def measure(t,npu,lib,auth,r):
    import conditioning as con
    import numpy as np
    ng=t.npu;need(auth(),'expired');ng.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});fa=ref.c43.configure_fa(ROOT);install(fa);r.update(retained_FA=prev.FA_PINS,anchors=ANCHORS,valid_keys=L,padded_keys=N-L,real_nrmse_limit=RRMSE,abs_rel_tolerances=TOL.copy(),sampled_components_per_call=D*len(ANCHORS),C51_seed=ref.SEED);g,w,his=b.golds(c.read_generated(prev.ROOT/'receipt.json',131072,root=prev.ROOT),c.read_generated(ref.ROOT/'03-full-block0.json',131072,root=ref.ROOT));
    with warnings.catch_warnings(),t.inference_mode():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');r['synthetic_memory_admission']=ref.c43.ls._memory(t,lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT)
        for case in ('uniform','two_pop','last_valid'):
            need(auth(),'lease expired before fixture');r['phase']='synthetic_'+case;ng.reset_peak_memory_stats(0);q,k,v=make(t,case);run_case(t,fa,auth,r,case,q,k,v,formula=analytic(np,case));del q,k,v
        ng.synchronize();fa._SCRATCH.clear();fa._PAD_BUFFERS.clear();ng.empty_cache();r['phase']='block0_fixture';kw,tags,token=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,token);del kw,tags;r['packing']=p.receipt();ref.check_plan(r['packing']);need(auth(),'expired before store')
        with ref.c43.ls.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False) as st:
            io=ref._head(st,t,auth);x,md,clocks=prev.fixture(t,p,io);del io;co,si,tv,seg,live=prev.prepare_inputs(t,st,x,md);need(live==L and list(clocks)==his['head_role_times'] and list(md['times'])==his['model_times'],'wrong real fixture clocks');r['real_memory_admission']=ref.c43.ls._memory(t,lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT);calls=[];ng.reset_peak_memory_stats(0);r['phase']='block0_real_attention'
            def att(q,k,v,n_pad):
                need(n_pad==2 and not calls,'unexpected global FA callback');calls.append(n_pad);return run_case(t,fa,auth,r,'block0_real_projection_fixture',q,k,v)
            with st.layer(0) as layer:y,sts,count=lb._once(t,layer,x,co,si,tv,seg,L,att,tile=lb.TILE,collect=True,poison=False)
            need(calls==[2] and count==dict.fromkeys(lb.OPS,13),'missing QKV or global attention');observed={'live_sha256':lb._proof(t,y,L),'all_sha256':lb._proof(t,y,N)};r.update(real_block_words=observed,real_stations=sts,C55_self_hash_match=observed==w and sts==g,real_peak_reserved=ng.max_memory_reserved(0),real_peak_allocated=ng.max_memory_allocated(0));need(r['real_peak_reserved']<=ref.LIMIT,'HBM cap exceeded');del y
    r['oracle_passed']=all(e.get('passed') is True for e in r['cases'].values());r.update(completed=True,phase='sampled_oracle_checked',disposition='PASS_SAMPLED_ONLY' if r['oracle_passed'] and r['C55_self_hash_match'] else 'REJECT_FOR_PROMOTION');return r['disposition']=='PASS_SAMPLED_ONLY'

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--diagnostic',action='store_true',required=True);ap.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term)
    ok=False;r=dict(run_id=RUN,completed=False,phase='gate',selected_device=0,compile=False,model_GEMM_on_cpu=False,scope='C57 masked primary D128 FA; analytic fixtures and independent full-key on-device FP32 row oracles for bounded C51 block0 fixture queries; not all-head accuracy, reference CUDA, service/clip latency or VAE D64 evidence');start=time.perf_counter()
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c65');need(auth(),'gate');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'OMP identity');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r));ok=r.get('disposition')=='PASS_SAMPLED_ONLY'
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:512],disposition='FAILED_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_s']=time.perf_counter()-start;save('receipt',r);return int(not ok)

if __name__=='__main__':raise SystemExit(main())
