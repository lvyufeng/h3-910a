"""C73: sample BOTH actual token-refiner attention layers on true Qwen hidden.
Only the encoder, projection and refiner run. Raw FA layer output, not an echo
hash or downstream residual, is compared to an independent full-key oracle.
No substitution: even on a numerical rejection the second block receives the
historical first block's output, explicitly labelled a counterfactual trace.
No learned tensors are persisted; bounded anchor readbacks for metrics only.
"""
import argparse,ctypes,gc,hashlib,json,math,os,signal,sys,time,traceback
from contextlib import contextmanager
from pathlib import Path
if __package__:
    from . import c67_encoder as encoder
else:
    import c67_encoder as encoder
need=encoder.need; gate=encoder.gate; RUN='e2e20261210c73';ROOT=Path('/home/h3-convrot-i8-'+RUN)
P67='0565b13b777c80dc1f0f827e20a8ecb2d46f04538b9c60bbe7970f3210eba7be';P65='8e9533ae3fda3ff7b744613e421ac765027df674434f0e52bc3e9949c297d8c2';HIDDEN='c0036ecb02375b12cc0c3980ba2de6c16b94b7c5133bc6c5a810601fe9d75239'
STEM='b1_h56_n736_d128_br32_bc32_c32_k734_v3';OBJ={'o':'c2bed0d11342a9f4806ec239d0f598b747b61de13f29deefc5715f7e9fb8ec57','json':'83ed56d806bc25c6c15dc1231a9789029f55b429368e3d1ff1bda8920c5decba'}
L,N,H,D=734,736,56,128
# Includes both image blocks and the prompt tail (C47 tags), early/late heads,
# key tile edges and both last live queries. All 128 channels of every anchor.
ANCHORS=((0,0),(1,5),(7,6),(12,31),(17,32),(21,357),(28,358),(33,363),(38,364),(43,715),(50,716),(54,732),(55,733))
SCALE=1./math.sqrt(D);TOL=(.002,.005);RRMSE=.02


def rows(t,q,k,v,anchors=ANCHORS,live=L):
    need(q.ndim==4 and q.shape==k.shape==v.shape and q.shape[0]==1 and 0<live<=q.shape[2] and q.dtype==k.dtype==v.dtype==t.float16 and q.device==k.device==v.device and all(0<=h<q.shape[1] and 0<=i<live for h,i in anchors),'bad oracle ABI')
    zs=[]
    for h,i in anchors:
        # Match the KEY contract of the actual wrapper: Q is scaled in FP16
        # before the raw operator. FP32 pointwise reduces replace FA/SDPA/BLAS.
        qs=(q[0,h,i]*SCALE).float();scores=(k[0,h,:live].float()*qs[None,:]).sum(dim=1,dtype=t.float32);weights=(scores-scores.max()).exp();p=weights/weights.sum(dtype=t.float32);zs.append((v[0,h,:live].float()*p[:,None]).sum(dim=0,dtype=t.float32))
    return t.stack(zs).contiguous()


def stats(np,x,g):
    a=np.asarray(x,dtype=np.float64);b=np.asarray(g,dtype=np.float64);need(a.shape==b.shape and a.ndim==2,'oracle sample geometry');f=np.isfinite(a)&np.isfinite(b);r={'components':int(a.size),'nonfinite':int((~f).sum())}
    if not f.all():return dict(r,passed=False)
    d=np.abs(a-b);bad=d>TOL[0]+TOL[1]*np.abs(b);den=np.sqrt(np.mean(b*b,axis=1));num=np.sqrt(np.mean(d*d,axis=1));nz=den>.01;rel=num[nz]/den[nz];v=int(bad.sum());rb=int((rel>RRMSE).sum());idx=tuple(int(i) for i in np.unravel_index(d.argmax(),d.shape));return dict(r,passed=v==rb==0,violations=v,nontrivial_rows=int(nz.sum()),bad_row_rrmse=rb,max_row_rrmse=float(rel.max()) if rel.size else 0.,max_abs=float(d[idx]),mean_abs=float(d.mean()),worst_anchor_index=idx[0],worst_channel=idx[1],worst_actual=float(a[idx]),worst_reference=float(b[idx]))


def admit(raw67,raw65,env):
    need(hashlib.sha256(raw67).hexdigest()==P67==env.get('H3_C67_RECEIPT_SHA256') and hashlib.sha256(raw65).hexdigest()==P65==env.get('H3_C65_RECEIPT_SHA256'),'prior receipts changed');base=json.loads(raw67);bad=json.loads(raw65);need(base['completed'] and base['actual_hidden']['words_sha256']==HIDDEN and base['refiner']['input_rows_sha256']==HIDDEN and set(base['refiner']['attention_gates'])=={'0','1'} and base['wide_attention']['vision_done']==54 and base['wide_attention']['text_done']==50,'wrong C67 path');need(bad['disposition']=='REJECT_FOR_PROMOTION' and not bad['oracle_passed'],'missing C65 reject');return base


def retain(c,fa):
    n=fa._kernel_sequence_length(N,D,enabled=fa._USE_TILE_PADDING);key=fa._kernel_cache_key(1,H,n,D,fa.pick_tile(n,128),fa.pick_tile(n,304),fa._runtime_core_budget(),L);need(key==STEM and n==N and not fa._CACHE and Path(fa._KERNEL_DIR)==ROOT/'fa_cache','FA residency/shape mismatch')
    dst=ROOT/'fa_cache'/key;dst.mkdir(mode=0o700,parents=True);base=encoder.ROOT
    for ext in ('json','o'):
        name=key+'.'+ext;payload=c.read_generated(base/'fa_cache'/key/name,8<<20,root=base);need(c.digest(payload)==OBJ[ext],'original refiner kernel drift: '+ext);c.write_new(dst/name,payload)


def _sample(t,x):return t.stack([x[0,h,i] for h,i in ANCHORS]).detach().cpu().contiguous().numpy().copy()

def check_calls(t,fa,q,k,v,auth,row,*,fixture=False):
    import numpy as np
    ng=t.npu;need(auth() is True and all(tuple(a.shape)==(1,H,N,D) and a.dtype==t.float16 and a.device==t.device('npu:0') for a in (q,k,v)),'actual FA operands')
    # Original launch is first and warm invocation is separate. Compare all raw
    # live words for echo and tail poison; never route oracle output downstream.
    need(len(set(id(x) for x in (q,k,v)))==3,'duplicate FA operand');ng.synchronize();st=time.perf_counter();normal=fa(q,k,v,n_pad=2);ng.synchronize();row['first_call_s']=time.perf_counter()-st
    normal=normal.clone();first=_sample(t,normal);need(auth(),'lease expired');ng.synchronize();st=time.perf_counter();echo=fa(q,k,v,n_pad=2);ng.synchronize();row['warm_echo_s']=time.perf_counter()-st;es=_sample(t,echo)
    row['echo_live_word_differences']=int((normal[:,:,:L].contiguous().view(t.int16)!=echo[:,:,:L].contiguous().view(t.int16)).sum().item());del echo
    kp=k.clone();vp=v.clone();kp[:,:,L:].fill_(11.);vp[:,:,L:].fill_(-17.);ng.synchronize();need(bool((kp[:,:,L:]==11.).all()) and bool((vp[:,:,L:]==-17.).all()),'poison injection failed');need(auth(),'lease expired');st=time.perf_counter();poison=fa(q,kp,vp,n_pad=2);ng.synchronize();row['poison_call_s']=time.perf_counter()-st;ps=_sample(t,poison)
    row['poison_live_word_differences']=int((normal[:,:,:L].contiguous().view(t.int16)!=poison[:,:,:L].contiguous().view(t.int16)).sum().item());del kp,vp,poison
    ng.synchronize();st=time.perf_counter();ref=rows(t,q,k,v).cpu().numpy().copy();ng.synchronize();r2=rows(t,q,k,v).cpu().numpy().copy();ng.synchronize();row['two_reference_s']=time.perf_counter()-st
    refdelta=np.abs(ref-r2);row['max_reference_repeat_error']=float(refdelta.max()) if np.isfinite(refdelta).all() else None;row['repeat_reference_stable']=bool(np.isfinite(refdelta).all() and np.all(refdelta<=2e-6+2e-6*np.abs(ref)))
    row['reference_sha256_not_tolerance']=hashlib.sha256(ref).hexdigest();row['all_key_rows']=L
    if fixture:
        # Independently specified populations: 367 rows of -1, 367 rows of +3;
        # future/padded K,V never count. Q=0 => expected FP32 scalar exactly 1.
        analytic=np.ones(ref.shape,dtype=np.float32);row['analytic_reference_verified']=bool(np.isfinite(ref).all() and (np.abs(ref-analytic)<=1e-5).all());want=analytic
    else:want=ref
    row['checks']={s:dict(stats(np,a,want),sample_sha256=hashlib.sha256(a).hexdigest()) for s,a in [('normal',first),('echo',es),('poison',ps)]};row['passed']=all(v['passed'] for v in row['checks'].values()) and row.get('analytic_reference_verified',True) and row['repeat_reference_stable'] and row['echo_live_word_differences']==row['poison_live_word_differences']==0
    return normal


def fixture(t,fa,auth,r):
    sh=(1,H,N,D);q=t.zeros(sh,dtype=t.float16,device='npu:0');k=t.ones_like(q);third=t.full((1,H,L//2,D),-1.,device=q.device,dtype=q.dtype);v=t.cat((third,third*-3,t.zeros_like(third[:,:,:2])),dim=2).contiguous();r['analytic_fixture']={};check_calls(t,fa,q,k,v,auth,r['analytic_fixture'],fixture=True)


@contextmanager
def audited(ref,t,auth,report,save):
    # `ref.refine` still checks the identity of the *real* FA callback itself.
    # Only the private glue just above that callback is instrumented, explicitly
    # retaining canonical BF16 expansion -> FP16 NDS -> one masked FA -> BF16.
    need(Path(ref.__file__).resolve()==ROOT/'text_refiner.py' and Path.cwd()==ROOT,'only use staged private refiner');orig=ref._attention;results=report['attention_oracles']={}
    def observe(t0,q,k,v,fn,g):
        idx=len(results);need(t0 is t and idx<2 and q.shape==k.shape==v.shape==(L,H,D),'unexpected refiner attention site');actual=results[str(idx)]={'layer':idx,'upstream_prior_oracle_passed':all(z['passed'] for z in results.values()),'input_origin':'unmodified historical FA path; output fed forward even if sampled fail'};args=[]
        for label,x in zip('qkv',(q,k,v)):
            half=x.to(t.float16);need(bool(t.isfinite(half).all()) and bool((x.abs()<=65504).all()),'overflow to FA');delta=(half.float()-x).abs();g[label+'_max_cast_error']=float(delta.reshape(-1).amax(0).item());g[label+'_cast_changed']=int((delta!=0).sum().item());plane=half.transpose(0,1).unsqueeze(0).contiguous();args.append(t.nn.functional.pad(plane,(0,0,0,2)).contiguous())
        normal=check_calls(t,fn,*args,auth,actual);g.update(live=L,padded=N,extra_keys=2,poisoned_tail_exact=actual['poison_live_word_differences']==0);save('oracle-layer-'+str(idx),actual);return ref._bf(t,normal[0,:,:L].transpose(0,1).contiguous().reshape(L,H*D).float())
    try:ref._attention=observe;yield
    finally:ref._attention=orig


def run(t,auth,r,base,save):
    import chain_c43 as chain, text_refiner as ref,conditioning as con
    t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});bp=chain.ls.bp;bp._runtime_guard(t);fa=chain.configure_fa(ROOT);retain(chain.common,fa);ref._check_attention(fa.flash_attention_910a);r.update(kernel=STEM,kernel_file_pins=dict(OBJ),anchors=ANCHORS,valid_keys=L,padded_rows=N,abs_rtol=TOL,row_rrmse_limit=RRMSE,compiled_new_FA=False)
    # Initial synthetic case covers the actual binary/cache without waiting for
    # the expensive encoder. Do not mistake a fixture failure for layer evidence.
    r['phase']='analytic_fixture';fixture(t,fa.flash_attention_910a,auth,r);save('oracle-analytic',r['analytic_fixture'])
    def publish(m):need(m['hidden']['words_sha256']==HIDDEN and m['vision_calls']==54 and m['text_calls']==50,'actual encoder drift');save('01-hidden',m)
    def sink(out,tags):
        gc.collect();t.npu.synchronize();con._permit(auth);need(con.inspect_native_hidden(authorize=auth,hidden=out,tags=tags)==base['actual_hidden'] and con._tensor_sha(tags)==base['presentation']['token_tags_sha256'],'wrong genuine input rows');need(t.npu.mem_get_info(0)[0]>=4<<30 and t.npu.memory_reserved(0)+(4<<30)<=12<<30,'insufficient refiner headroom');r['phase']='real_refiner_oracles';r['refiner']={'input_rows_sha256':HIDDEN}
        with bp.trusted_checkpoint() as ck,audited(ref,t,auth,r,save):
            z=ref.refine(t,ck,out.contiguous().to(t.device('npu:0')),authorize=auth,attention=fa.flash_attention_910a,report=r['refiner']);t.npu.synchronize();need(tuple(z.shape)==(734,5376),'refiner incomplete')
        rr=r['refiner'];need(rr['completed'] is True and len(rr['linear_gates'])==9 and rr['tensors']==base['refiner']['tensors'],'wrong refiner weights/coverage');r['historical_station_echo_not_accuracy']={k:v==base['refiner']['stations'].get(k) for k,v in rr['stations'].items()};need(set(r['attention_oracles'])=={'0','1'},'missing actual attention');r['sampled_pass']=r['analytic_fixture']['passed'] and all(z['passed'] for z in r['attention_oracles'].values());r['exact_historical_path_echo']=all(r['historical_station_echo_not_accuracy'].values());r['admitted_sampled_only']=r['sampled_pass'] and r['exact_historical_path_echo']
    encoder.execute_joined(t,ROOT,auth,r,publish,sink)


def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',required=True,action='store_true');p.parse_args();import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',gate.packed(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,completed=False,phase='gate',runtime={},scope='sampled numerical oracle on both actual FP16 masked token-refiner attention calls; neither confidence on all rows, CUDA parity, nor AV output',hidden_states_available=False,payloads_verified=False,production_admitted=False,cuda_compared=False,full_clip=False);st=time.perf_counter()
    def save(name,body):
        raw=gate.packed(body);need(len(raw)<=131072,'unbounded receipt');c.write_new(ROOT/(name+'.json'),raw)
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c73');need(auth(),'expired handoff');raw=[]
        for key in ('c52','c53','c56','c59','c61','c62','c67','c65'):
            root=Path('/home/h3-convrot-i8-e2e20261210'+key);need(c.private_dir(root),'missing prior root');raw.append(c.read_small(root/'receipt.json',1<<20,private=True))
        encoder.controls(raw[:6],os.environ);base=admit(raw[6],raw[7],os.environ);r['prior_receipts_sha256']=[c.digest(a) for a in raw];r['caps']=dict(gate.CAPS)
        for name,pin in {**encoder.PINS,'c67_encoder.py':'52b02399d41dd4e6acecb962c6f8bd3323045d1e237e4455782988aca49ed052'}.items():need(c.digest(c.read_small(ROOT/name,1<<20,private=True))==pin,'unexpected source '+name)
        r['phase']='runtime';so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==gate.GOMP,'libgomp mismatch');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'))
        c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,*_:run(t,auth,r,base,save));need(auth() and r['runtime']['process_math_modes_restored'],'restore/lease failure');r.update(completed=True,phase='numerical_checks_complete',disposition='PASS_SAMPLED_ONLY' if r['admitted_sampled_only'] else 'REJECT_FOR_PROMOTION')
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:700],location=[f'{Path(fr.filename).name}:{fr.name}:{fr.lineno}' for fr in traceback.extract_tb(e.__traceback__)[-8:]],disposition='FAILED_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.perf_counter()-st;save('receipt',r);return int(r.get('disposition')!='PASS_SAMPLED_ONLY')

if __name__=='__main__':raise SystemExit(main())
