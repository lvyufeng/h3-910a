"""C75: C57 vs a private target build with exactly two reciprocal slice offsets
corrected. Same Br112/Bc224, mask, scale, precision and dense workload. No
shared source or SDK writes. Failure retains diagnostic evidence, not adoption.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,importlib,importlib.util,inspect,json,math,os,signal,statistics,sys,time,traceback,types,warnings
from contextlib import ExitStack
from pathlib import Path
if __package__:from . import c71_raw_primary as raw
else:import c71_raw_primary as raw
q=raw.q65;c,ref,lb,prev=q.c,q.ref,q.lb,q.prev
RUN='e2e20261210c75';ROOT=Path('/home/h3-convrot-i8-'+RUN);N,L,H,D=q.N,q.L,q.H,q.D
PINS={'tik_ops_utils':'6aa8949d19d5527ae105578ca098eff9784c96af6c63d7c5f552c49c4e413900','attention':'a6a48982f80a4232c6769e5e6abb649b52a01cc2e0915d80c27c23000fee9e37','flash_attention_fwd':'d01586c89520cca63cdd724f3ad6492291f46ae3ef7bf8606552b9bf80212252','constants':'f8953b908582c405075f23e69f21be654f67be5e962bbef9c7571355deadc89a'}
C71='2b0e3978d38d57923ea0b0ebff335320afcde5e51e148655402ca52a02621deb';CAND=prev.FA_NAME+'_rec75';ANCHORS=tuple(dict.fromkeys(q.ANCHORS+((0,95),(0,96),(0,111),(0,112),(31,207),(31,208))))
need=q.need

def save(name,obj):
    b=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();need(len(b)<131072,'oversized receipt');c.write_new(ROOT/(name+'.json'),b)

def patch_source(src):
    need(c.digest(src)==PINS['tik_ops_utils'],'unknown source');start=src.index(b'    def calc_vec_rec(');stop=src.index(b'\n    def ',start+10);method=src[start:stop];needle=b'[repeat_times * mask_len:]';need(method.count(needle)==2 and all(method.count(n+needle)==1 for n in (b'vec_rec_ub',b'vec_ub')),'not exact two expected slices');return src[:start]+method.replace(needle,b'[repeat_times * (256 // DTYPE_SIZE[dtype]):]')+src[stop:]

def old_unwritten(rows,width=64):
    full,tail=divmod(rows,width);return sorted(set(range(rows))-(set(range(full*width))|set(range(full*tail,full*tail+tail))))

def build(fa,auth,r):
    home=(c.RUNTIME/'fa/flash_attention/ops/flash_attention').resolve(strict=True);prefix='flash_attention.ops.flash_attention.';mods={};target_dir=ROOT/'private_source';target_dir.mkdir(mode=0o700)
    for name,pin in PINS.items():
        mod=importlib.import_module(prefix+name);path=home/(name+'.py');need(Path(mod.__file__).resolve()==path and c.digest(c.read_small(path,131072))==pin,'unverified '+name);mods[name]=mod
    src=patch_source(c.read_small(home/'tik_ops_utils.py',131072));file=target_dir/'c75_tik_ops_utils.py';c.write_new(file,src);spec=importlib.util.spec_from_file_location(prefix+'c75_tik_ops_utils',file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);candidate=module.TikOpsUtils.calc_vec_rec
    need(Path(inspect.getsourcefile(candidate)).resolve()==file and mods['attention'].TikOpsUtils is mods['tik_ops_utils'].TikOpsUtils,'wrong private helper');orig=mods['tik_ops_utils'].TikOpsUtils.calc_vec_rec;calls=[];instances=[];oldmask=fa._install_key_sequence_limit;oldkey=fa._kernel_cache_key;oldenv={n:os.environ.get(n) for n in ('FA_BR','FA_BC')};path=list(sys.path)
    def install(i,limit):
        need(not instances and limit==L and type(i) is mods['flash_attention_fwd'].FlashAttentionFwd and type(i.tik_ops_utils) is mods['tik_ops_utils'].TikOpsUtils,'unverified masked build instance');oldmask(i,limit);instances.append(i)
        def bound(obj,vec,rows):calls.append((str(vec.dtype),int(rows)));return candidate(obj,vec,rows)
        i.tik_ops_utils.calc_vec_rec=types.MethodType(bound,i.tik_ops_utils)
    def key(*args,**kw):need(oldkey(*args,**kw)==prev.FA_NAME,'changed plan');return CAND
    # Preload original package modules before fa._build's legacy sys.path insert.
    importlib.import_module(prefix+'tiling_strategy.strategy');need(auth() and not (ROOT/'fa_cache'/CAND).exists() and not fa._CACHE,'not a private first build');fa._install_key_sequence_limit=install;fa._kernel_cache_key=key;start=time.perf_counter()
    try:obj,sym,bd=fa._build(1,H,N,D,br_cap=112,bc_cap=224,key_seq_limit=L)
    finally:
        fa._install_key_sequence_limit=oldmask;fa._kernel_cache_key=oldkey;sys.path[:]=path
        for n,v in oldenv.items():
            if v is None:os.environ.pop(n,None)
            else:os.environ[n]=v
    need(len(instances)==1 and calls and ('float32',112) in calls and mods['tik_ops_utils'].TikOpsUtils.calc_vec_rec is orig,'corrected reciprocal not compiled/restore failed');i=instances[0];need(tuple(map(int,(i.Br,i.Bc,i.Tr,i.Tc)))==(112,224,N//112,N//224) and sym==CAND+'__kernel0' and bd==32,'wrong effective plan');stem=ROOT/'fa_cache'/CAND/CAND;need(Path(obj)==stem.with_suffix('.o'),'unexpected private build path');o=c.read_generated(Path(obj),8<<20,root=ROOT);md=c.read_generated(stem.with_suffix('.json'),131072,root=ROOT);d=json.loads(md);need(d['sha256']==c.digest(o)!=prev.FA_PINS['o'] and d['kernelName']==sym and d['blockDim']==32 and d['fa910a_kernel_version']==3 and d['fa910a_key_seq_limit']==L,'wrong object metadata');r.update(source_hashes=PINS,private_patched_source_sha256=c.digest(src),actual_rec_calls=calls,build_s=time.perf_counter()-start,private_build_only=True);return o,md,sym

def formula(np,case,anchors):
    out=[];lse=[];j=np.arange(D);pat=np.where(j%2==0,1.,-.5);sc=float(np.float16(4*q.SCALE))
    for h,i in anchors:
        z=sc*(1 if i%2==0 else -1);scores=np.array({'uniform':(0,0,0),'two_pop':(-2*z,3*z,3*z),'last_valid':(0,0,32*z)}[case]);p=np.exp(scores-scores.max())*np.array([q.GROUP,L-q.GROUP-1,1]);lse.append(np.log(p.sum())+scores.max());p/=p.sum();out.append((1 if h%2==0 else -1)*pat*(p[0]*-.5+p[1]*1.25+p[2]*(256 if case=='uniform' else -1.5)))
    return np.asarray(out,dtype='<f4'),np.asarray(lse,dtype='<f4')

def real_lse(t,qu,k):
    out=[]
    for h,i in ANCHORS:
        s=(k[0,h,:L].float()*(qu[0,h,i]*q.SCALE).float()[None,:]).sum(-1);mx=s.max();out.append(mx+(s-mx).exp().sum().log())
    return t.stack(out).cpu().numpy()

def word_hash(np,t,x):
    h=hashlib.sha256()
    for i in range(H):h.update(x[0,i,:L].detach().cpu().contiguous().numpy())
    return h.hexdigest()

def compare(np,obs,want,kind):
    row=q.metrics(np,obs,want,kind);at,rt=q.TOL[kind];row['violations_per_anchor']=[int((~np.isfinite(a)|(np.abs(a.astype('float64')-e)>at+rt*np.abs(e))).sum()) for a,e in zip(obs,want)];return row

def project_case(t,npu,np,lib,handles,stream,auth,case,qu,k,v,r):
    syn=case in raw.CASES[:3];kind='synthetic' if syn else 'real';gold=q.reference_rows(t,qu,k,v,anchors=ANCHORS).cpu().numpy();gl=real_lse(t,qu,k);want,lwant=formula(np,case,ANCHORS) if syn else (gold,gl);need(np.allclose(gold,want,atol=.0005,rtol=.0005) and np.allclose(gl,lwant,atol=.0005,rtol=.0005),'strict independent oracle mismatch');saved_k=k[:,:,L:].clone();saved_v=v[:,:,L:].clone();ng=t.npu;read=raw.Physical(np,lib);outcome=None;rows=r['cases'][case]={};full_refs={};times=[];warm_arrays=None;ng.reset_peak_memory_stats(0)
    def buffers():
        buf={tag:t.empty(H*N*D,dtype=t.float16,device='npu:0').view(raw.NZ) for tag in ('q','k','v','o')};buf['l']=t.empty(H*N,dtype=t.float32,device='npu:0').view(1,H,N);raw.f64.gm_operands(t,npu,buf,raw.G);return buf
    def launch(buf,handle,sym):
        need(auth() and int(ng.current_stream().npu_stream)==stream,'expired or stream changed');args=(handle,sym.encode(),32,*(buf[tag].data_ptr() for tag in raw.f64.BODY));proxy=raw.f64.FenceBridge(lib,ng.synchronize,args,stream,before=True,after=True,trace={});proxy.fa910a_launch(*args,ctypes.c_void_p(stream));ng.synchronize()
    try:
        for tag in ('baseline','candidate'):
            handle,sym=handles[tag];leg=rows[tag]={};buf=buffers();base=None
            for mode in ('clean','poison','repeat'):
                if mode=='poison':k[:,:,L:].fill_(64);v[:,:,L:].fill_(127)
                else:k[:,:,L:].copy_(saved_k);v[:,:,L:].copy_(saved_v)
                for name,arg in zip(('q','k','v'),(qu*q.SCALE,k,v)):raw.f64.copy_to_nz(arg,buf[name],raw.G)
                buf['o'].fill_(raw.OSENT);buf['l'].fill_(raw.LSENT);raw.f64._drain_torch_and_raw(t,lib,stream);raw.audit_inputs(t,np,read,buf,qu,k,v);launch(buf,handle,sym);nd=raw.f64.torch_unpack(buf['o'],raw.G);obs=read.vectors(buf['o'],ANCHORS);ls=read.lse(buf['l'],ANCHORS);need(np.array_equal(obs.view('<u2'),t.stack([nd[0,h,i] for h,i in ANCHORS]).cpu().numpy().view('<u2')),'raw O vs ND mismatch');om=compare(np,obs,want,kind);lm=raw.compare_lse(np,ls,lwant);coverage=raw.scan(t,np,buf);sane=all(not z['fully_untouched_tiles'] and not z['nonfinite_tiles'] for z in coverage.values());ys=word_hash(np,t,nd);row=leg[mode]=dict(sample=om,lse=lm,zero_or_nonfinite_tile_check=sane,mixed_o_tiles=coverage['o']['partially_sentinel_tiles'],raw_live_o_sha256=ys,all_live_half_words=H*L*D,pass_numeric=om['passed'] and not lm['violations'] and sane)
                if syn and tag=='candidate':
                    total=0;at,rt=q.TOL['synthetic'];start=0
                    # Analytic populations depend only on head/query parity. All
                    # valid words checked target-locally, one head at a time.
                    tiny,_=formula(np,case,[(0,0),(0,1),(1,0),(1,1)]);maxa=0.
                    for h in range(H):
                        a=nd[0,h,:L].cpu().contiguous().numpy();
                        for parity in (0,1):
                            e=tiny[2*(h%2)+parity];d=np.abs(a[parity::2].astype(np.float32)-e);total+=int((~np.isfinite(d)|(d>at+rt*np.abs(e))).sum());maxa=max(maxa,float(np.nanmax(d)))
                    row.update(full_live_analytic_violations=total,full_live_max_abs=maxa if math.isfinite(maxa) else None);row['pass_numeric'] &= total==0
                if base is None:base=(ys,ls.copy());leg['clean_gate']=bool(row['pass_numeric'])
                row['repeat_or_poison_exact']=ys==base[0] and bool(np.array_equal(ls.view('<u4'),base[1].view('<u4')))
                if tag=='candidate' and mode=='repeat' and not syn:outcome=nd
                del nd
            leg['passed']=all(leg[z]['pass_numeric'] and leg[z]['repeat_or_poison_exact'] for z in ('clean','poison','repeat'))
            if tag=='candidate' and not syn and leg['passed'] and all(r['cases'][z]['candidate']['passed'] for z in raw.CASES[:3]):
                ng.synchronize()
                for _ in range(3):
                    t0=time.perf_counter();launch(buf,handle,sym);times.append(time.perf_counter()-t0);got=raw.f64.torch_unpack(buf['o'],raw.G);need(word_hash(np,t,got)==base[0],'timed real output drift');del got
                leg['real_block0_FA_prepacked_s']={'samples':times,'median':statistics.median(times),'scope':'three synchronized raw calls on clean actual Q/K/V, excludes pack/oracles; not full block latency'}
            del buf
        rows['old_new_clean_delta_violations']=[a-b for a,b in zip(rows['baseline']['clean']['sample']['violations_per_anchor'],rows['candidate']['clean']['sample']['violations_per_anchor'])];r['peak_reserved']=max(r.get('peak_reserved',0),ng.max_memory_reserved(0));need(r['peak_reserved']<=ref.LIMIT,'HBM cap');save('result-'+case,rows);return outcome
    finally:k[:,:,L:].copy_(saved_k);v[:,:,L:].copy_(saved_v);ng.synchronize()

def measure(t,npu,lib,auth,r):
    import numpy as np,conditioning as con
    oldraw=c.read_generated(raw.ROOT/'receipt.json',131072,root=raw.ROOT);need(c.digest(oldraw)==C71 and json.loads(oldraw)['disposition']=='REJECT_PRIMARY_FA','C71 prerequisite');t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});fa=ref.c43.configure_fa(ROOT);need(c.digest(c.read_small(ROOT/'fa910a.py',131072,private=True))==raw.f64.c58.DRIVER_SHA and fa._runtime_core_budget()==32,'driver/core mismatch');key=prev.FA_NAME;stem=q.b.ROOT/'fa_cache'/key/key;old=c.read_generated(stem.with_suffix('.o'),8<<20,root=q.b.ROOT);need(c.digest(old)==prev.FA_PINS['o'] and c.digest(c.read_generated(stem.with_suffix('.json'),131072,root=q.b.ROOT))==prev.FA_PINS['json'],'wrong control');r['phase']='private_build';r['build']={};new,md,cand=build(fa,auth,r['build']);r['phase']='independent_analytic';r['cases']={};stream=int(t.npu.current_stream().npu_stream)
    with ExitStack() as stack,t.inference_mode(),warnings.catch_warnings():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');handles={}
        for tag,o,sym in [('baseline',old,key+'__kernel0'),('candidate',new,cand)]:
            _,p=stack.enter_context(c.sealed_kernel_object(o));handle=lib.fa910a_register(os.fsencode(p),sym.encode());need(handle,'registration failed');handles[tag]=(handle,sym)
        for case in raw.CASES[:3]:
            need(auth(),'expired fixture');qu,k,v=q.make(t,case);project_case(t,npu,np,lib,handles,stream,auth,case,qu,k,v,r);del qu,k,v
        t.npu.synchronize();r['phase']='real_projection';kw,tags,token=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,token);del kw,tags;r['packing']=p.receipt();ref.check_plan(r['packing']);need(auth(),'expired before store')
        with ref.c43.ls.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False) as st:
            io=ref._head(st,t,auth);x,meta,cl=prev.fixture(t,p,io);del io;co,si,tv,seg,live=prev.prepare_inputs(t,st,x,meta);r['memory_admission']=ref.c43.ls._memory(t,lb.workspace_bytes(N,N),ref.RESERVE,ref.LIMIT);calls=[]
            def attention(qu,k,v,n_pad):need(n_pad==2 and not calls,'wrong global shape');calls.append(1);return project_case(t,npu,np,lib,handles,stream,auth,raw.CASES[-1],qu,k,v,r)
            with st.layer(0) as layer:y,_,cnt=lb._once(t,layer,x,co,si,tv,seg,live,attention,tile=lb.TILE,collect=False,poison=False)
            need(calls==[1] and cnt==dict.fromkeys(lb.OPS,13),'wrong projection count');del y
    r['oracle_passed']=all(row['candidate']['passed'] for row in r['cases'].values());r['control_rejected']=not all(row['baseline']['passed'] for row in r['cases'].values());ok=r['oracle_passed'] and r['control_rejected'] and auth();r['artifact']=dict(object_sha256=c.digest(new),metadata_sha256=c.digest(md),symbol=cand,stem='fa_cache/'+CAND+'/'+CAND) if ok else None;r.update(completed=True,phase='checked',disposition='KEEP_PRIVATE_BLOCK0_DIAGNOSTIC' if ok else 'REJECT_OR_UNRESOLVED');return ok

def main():
    pp=argparse.ArgumentParser(description=__doc__);pp.add_argument('--diagnostic',action='store_true',required=True);pp.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,completed=False,phase='gate',full_clip=False,cuda_compared=False,production_admitted=False,baseline_pin=prev.FA_PINS,anchors=ANCHORS,original_affected=[(h,i,i%112) for h,i in q.ANCHORS if i%112 in old_unwritten(112)],scope='single true primary block0 on fixed synthetic post-refiner fixture; diagnostics, not full model/AV');start=time.perf_counter()
    try:
        import round43_cases as cases
        from round43_guard import verified
        need(cases.parent('c75')=='e2e20261210c63' and cases.CASES['c75'][1:3]==(420,550),'wrong gate budgets');auth=verified(ROOT,'c75');need(auth(),'gate');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'OMP pin');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:r.update(completed=False,phase_at_failure=r['phase'],error_type=type(e).__name__,error=str(e)[:600],artifact=None,disposition='UNRESOLVED');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_s']=time.perf_counter()-start;save('receipt',r);return int(r.get('disposition')!='KEEP_PRIVATE_BLOCK0_DIAGNOSTIC')
if __name__=='__main__':sys.exit(main())
