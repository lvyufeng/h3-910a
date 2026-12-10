"""C78: candidate replacement for BOTH rejected/unadmitted C73 refiner sites.
Original Qwen hidden, condition projection, learned tensors and all BF16 model
rounding boundaries stay fixed. Attention uses FP16-scaled Q, wide cube QK,
FP32 shifted exp, explicit pairwise denominator, two signed half coefficient
limbs/wide PV, FP32 reconstruction & normalization, then one FP16 output cast.
This is not exact CUDA attention. Never promote an output merely by rehashing it.
"""
from __future__ import annotations
import argparse,ctypes,gc,hashlib,json,math,os,signal,sys,time,traceback,warnings
from contextlib import contextmanager
from pathlib import Path
if __package__:
    from . import c73_refiner_oracle as old,wide_global_attention as wide
else:
    import c73_refiner_oracle as old,wide_global_attention as wide
L,N,D,H=old.L,old.N,old.D,old.H
need,gate,encoder=old.need,old.gate,old.encoder
RUN='e2e20261210c78'; ROOT=Path('/home/h3-convrot-i8-'+RUN)
P73='990e1dc2969f2a8717701334875a4d2103c98583613bda1596899cb142b79a4c';TILE=128
PINS={**encoder.PINS,'c67_encoder.py':'52b02399d41dd4e6acecb962c6f8bd3323045d1e237e4455782988aca49ed052','c73_refiner_oracle.py':'1ef8cdb788391738d37d643eef5d0ebeb6263111f47e5dba0e5a62616b722d88','wide_global_attention.py':'dd3b1740fc05f1e2de8feeed871d4f0ce81a94dc78375e5d4e4af86393db0ed6'}


def control(raw,env):
    need(hashlib.sha256(raw).hexdigest()==P73==env.get('H3_C73_RECEIPT_SHA256'),'C73 receipt identity');r=json.loads(raw);need(r['completed'] is True and r['disposition']=='REJECT_FOR_PROMOTION' and r['admitted_sampled_only'] is False and r['actual_hidden']['words_sha256']==old.HIDDEN and r['anchors']==[list(a) for a in old.ANCHORS] and r['abs_rtol']==list(old.TOL) and r['row_rrmse_limit']==old.RRMSE,'wrong C73 controls');g=r['attention_oracles'];need(g['0']['checks']['normal']['violations']==0 and g['1']['checks']['normal']['violations']==11 and g['1']['checks']['normal']['components']==1664 and all(g[i]['all_key_rows']==L for i in ('0','1')),'different rejected C73 output');return r


def tree(t,x,axis):
    """Defined operation ordering, including non-power-of-two and strided input."""
    need(x.dtype==t.float32,'tree requires FP32');z=x.movedim(axis,-1).contiguous();n=z.shape[-1];need(n>0,'empty tree');pad=(1<<(n-1).bit_length())-n
    if pad:z=t.cat([z,z.new_zeros((*z.shape[:-1],pad))],-1)
    while z.shape[-1]>1:
        pair=z.reshape(*z.shape[:-1],z.shape[-1]//2,2);z=pair[...,0]+pair[...,1]
    return z[...,0]


def exact_rows(t,q,k,v,anchors,live):
    # This oracle uses no GEMM, low/high limbs, model/kernel code or approximate keys.
    out=[]
    for h,i in anchors:
        qs=(q[0,h,i]*old.SCALE).float();score=tree(t,k[0,h,:live].float()*qs[None,:],1);weight=(score-score.max()).exp();p=weight/tree(t,weight,0);out.append(tree(t,p[:,None]*v[0,h,:live].float(),0))
    return t.stack(out).contiguous()


def _pv(t,e,values,mm):
    # hi+lo is an approximation; retain *signed* residuals and bound its impact
    # separately from accumulation, scale and softmax error for each live query.
    den=tree(t,e,1)[:,None];hi,lo,err=wide.limbs(t,e);ratio=1.001*tree(t,err.abs(),1)[:,None]/den
    # Pad coefficient and V GEMM dimensions only, after exp/den. No invalid key
    # may enter logits, max or denom; padding consists only of exact +0 products.
    pad=(-e.shape[1])%16
    if pad:hi=t.nn.functional.pad(hi,(0,pad));lo=t.nn.functional.pad(lo,(0,pad));values=t.nn.functional.pad(values,(0,0,0,pad))
    y=(mm(t,hi.contiguous(),values)*(1./wide.S1)+mm(t,lo.contiguous(),values)*(1./wide.S2))/den;return y,ratio,den


def _full(t,q,k,v,*,live,mm,auth,report):
    b,nh,n,d=q.shape;need(b==1 and q.shape==k.shape==v.shape and q.device==k.device==v.device and q.dtype==k.dtype==v.dtype==t.float16 and d==128 and 0<live<=n,'wide refiner ABI');out=t.empty_like(q);checks=[];ops=rows=0
    for h in range(nh):
        need(auth() is True,'lease expired at head');kt=k[0,h,:live].contiguous().T;values=v[0,h,:live].contiguous();vmax=values.float().abs().amax();hs=[]
        for a in range(0,n,TILE):
            end=min(n,a+TILE);qs=(q[0,h,a:end]*old.SCALE).contiguous();pad=(-(end-a))%16
            if pad:qs=t.nn.functional.pad(qs,(0,0,0,pad))
            score=mm(t,qs,kt);e=(score-score.amax(1,keepdim=True)).exp();y,ratio,den=_pv(t,e,values,mm);bound=ratio*vmax;z=y[:end-a].half();out[0,h,a:end].copy_(z);hs.append(t.stack((ratio[:end-a].amax(),bound[:end-a].amax(),den[:end-a].amin(),den[:end-a].amax(),z.float().abs().amax())));ops+=3;rows+=end-a
        sch=t.stack(hs);checks.append(t.stack((sch[:,0].amax(),sch[:,1].amax(),sch[:,2].amin(),sch[:,3].amax(),sch[:,4].amax())))
    s=t.stack(checks);s=t.stack((s[:,0].amax(),s[:,1].amax(),s[:,2].amin(),s[:,3].amax(),s[:,4].amax())).cpu().tolist();ratio,bound,minimum,maximum,peak=s;finite=all(math.isfinite(x) for x in s);report.update(wide_mm_calls=ops,query_rows=rows,valid_keys=live,query_tile=TILE,finite_summary=finite)
    if finite:report.update(max_coefficient_l1_fraction=ratio,max_coefficient_pv_abs_bound=bound,min_denom=minimum,max_denom=maximum,max_half_magnitude=peak)
    need(finite and rows==nh*n and ratio<=wide.COEFF_L1_REL and bound<=wide.PV_COEFF_ABS and minimum>=1-1e-6 and maximum<=live*(1+1e-6),'wide per-row error/coverage/finite guard failed');return out


def raw_bits(t,y):return y[0,:,:L].contiguous().view(t.int16)

def digest_bits(x):
    h=hashlib.sha256()
    for head in x:h.update(head.detach().cpu().contiguous().numpy())
    return h.hexdigest()


def validate(t,np,q,k,v,auth,row,earlier):
    need(auth() and all(x.shape==(1,H,N,D) and x.device==t.device('npu:0') and x.dtype==t.float16 and x.is_contiguous() for x in (q,k,v)),'real refiner QKV layout');ng=t.npu
    def read_ref(tr):
        y=tr(t,q,k,v,old.ANCHORS,L);return y.detach().cpu().contiguous().numpy().copy()
    stock=read_ref(old.rows);a=read_ref(exact_rows);b=read_ref(exact_rows);delta=np.abs(stock.astype(np.float64)-a.astype(np.float64));finite=bool(np.isfinite(delta).all());row['oracles']={'legacy_sha256':hashlib.sha256(stock).hexdigest(),'tree_sha256':hashlib.sha256(a).hexdigest(),'repeat_wrong_fp32_words':int(np.count_nonzero(a.view('<u4')!=b.view('<u4'))),'tree_vs_legacy_max_abs':float(delta.max()) if finite else None,'tree_vs_legacy_violations':int(np.count_nonzero(delta>1e-5+2e-5*np.abs(stock))) if finite else None}
    need(finite and not row['oracles']['repeat_wrong_fp32_words'] and not row['oracles']['tree_vs_legacy_violations'],'independent same-input reference disagreement')
    normal=None;row['legs']={}
    # Score/denom and both PV MM operands strictly exclude the two padding tokens.
    for leg in ('normal','repeat','poison'):
        r=row['legs'][leg]={};k0,v0=k,v
        if leg=='poison':
            k0=k.clone();v0=v.clone();k0[:,:,L:].fill_(11.);v0[:,:,L:].fill_(-17.);need(bool((k0[:,:,L:]==11.).all()) and bool((v0[:,:,L:]==-17.).all()) and t.equal(k0[:,:,:L],k[:,:,:L]) and t.equal(v0[:,:,:L],v[:,:,:L]),'bad poison fixture')
        ng.synchronize();st=time.perf_counter();out=_full(t,q,k0,v0,live=L,mm=wide._mm,auth=auth,report=r);ng.synchronize();r['wall_with_guard_s']=time.perf_counter()-st;samp=old._sample(t,out);r['vs_vector']=old.stats(np,samp,stock);r['vs_tree']=old.stats(np,samp,a);r['sample_sha256']=hashlib.sha256(samp).hexdigest();r['live_words']=H*L*D
        if leg=='normal':
            normal=out;bound=raw_bits(t,out);r['all_live_word_sha256']=digest_bits(bound);r['priorpass_live_word_diffs']=int((bound!=earlier).sum()) if earlier is not None else None;need(earlier is None or not r['priorpass_live_word_diffs'],'second-pass attention words differ')
        else:r['live_word_diffs_vs_normal']=int((raw_bits(t,out)!=raw_bits(t,normal)).sum());need(not r['live_word_diffs_vs_normal'],'repeat/poison affected attention')
        need(r['vs_vector']['passed'] and r['vs_tree']['passed'],'failed unchanged C73 attention tolerances');del out,k0,v0
    row['passed']=True;return normal


@contextmanager
def substitute(ref,t,auth,rr,earlier,keep,save,prefix):
    need(Path.cwd()==ROOT==Path(ref.__file__).resolve().parent,'not a private refiner');orig=ref._attention;counts=rr['candidate_attention']={}
    def apply(t0,q,k,v,legacy_fn,meta):
        import numpy as np
        idx=len(counts);need(t0 is t and idx<2 and q.shape==k.shape==v.shape==(L,H,D),'unexpected refiner site');ref._check_attention(legacy_fn)  # verified stub, NOT called
        report=counts[str(idx)]={'selected_backend':'C78 dense query-tiled fixed-denom wide hi/lo; historical TBE FA not launched','anchors':old.ANCHORS};args=[]
        try:
            for lab,x in zip('qkv',(q,k,v)):
                half=x.to(t.float16);need(bool(t.isfinite(half).all()) and bool((x.abs()<=65504).all()),'bad original FA operand');delta=(half.float()-x).abs();meta[lab+'_max_cast_error']=float(delta.reshape(-1).amax(0).item());meta[lab+'_cast_changed']=int((delta!=0).sum().item());plane=half.transpose(0,1).unsqueeze(0).contiguous();args.append(t.nn.functional.pad(plane,(0,0,0,N-L)).contiguous())
            y=validate(t,np,*args,auth,report,earlier.get(idx));meta.update(live=L,padded=N,extra_keys=2,poisoned_tail_exact=True);need(idx not in keep,'duplicate site');keep[idx]=raw_bits(t,y).clone();return ref._bf(t,y[0,:,:L].transpose(0,1).contiguous().reshape(L,H*D).float())
        finally:save(prefix+'-layer-'+str(idx),report)
    try:ref._attention=apply;yield
    finally:ref._attention=orig


def measure(t,auth,r,base,save):
    import chain_c43 as chain,text_refiner as ref,conditioning as con
    import numpy as np
    t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});bp=chain.ls.bp;bp._runtime_guard(t);wide._runtime(t,auth);fa=chain.configure_fa(ROOT);need(not fa._CACHE,'existing TBE cache disallowed');ref._check_attention(fa.flash_attention_910a);r.update(anchors=old.ANCHORS,atol_rtol=old.TOL,row_rrmse_limit=old.RRMSE,query_extent=N,valid_keys=L,coefficient_limits=[wide.COEFF_L1_REL,wide.PV_COEFF_ABS],selected_backend='two-limb wide cubes plus explicit FP32 tree denominator; source precision is not proven CUDA precision')
    r['phase']='early_arithmetic';dev=t.device('npu:0');r['wide_cube']=wide.witness(t,dev);e=t.tensor([[.5+2**-13,.5-2**-13]+[0.]*14]*16,device=dev,dtype=t.float32);v=t.tensor([[4096.]*16,[-4096.]*16]+[[0.]*16]*14,device=dev,dtype=t.float16);y,ratio,den=_pv(t,e,v,wide._mm);need(bool((y==1.).all()) and bool((den==1.).all()) and bool((ratio==0.).all()),'tree-denom signed residual probe');del y,v,e,ratio,den
    r['phase']='uniform_analytic';q=t.zeros((1,1,N,D),dtype=t.float16,device=dev);k=t.ones_like(q);part=t.full((1,1,L//2,D),-1.,device=dev,dtype=t.float16);v=t.cat((part,-3*part,t.zeros_like(part[:,:,:N-L])),2).contiguous();r['uniform']={};y=_full(t,q,k,v,live=L,mm=wide._mm,auth=auth,report=r['uniform']);need(bool((y==1.).all()),'uniform +/- populations full key check');del q,k,v,y,part
    def publish(md):need(md['hidden']['words_sha256']==old.HIDDEN and md['vision_calls']==54 and md['text_calls']==50,'wrong actual Qwen rows');save('01-hidden',md)
    def sink(out,tags):
        gc.collect();t.npu.synchronize();con._permit(auth);need(con.inspect_native_hidden(authorize=auth,hidden=out,tags=tags)==base['actual_hidden'] and con._tensor_sha(tags)==base['presentation']['token_tags_sha256'],'genuine hidden/presentation mismatch');need(t.npu.mem_get_info(0)[0]>=4<<30 and t.npu.memory_reserved(0)+(4<<30)<=12<<30,'refiner lacks headroom');r['phase']='verify_dit_checkpoint';host_sha=base['actual_hidden']['words_sha256'];prev_attention={};last_out=None;first_stations=None;rows_gpu=out.contiguous().to(dev);r['passes']={}
        with bp.trusted_checkpoint() as ck:
            for label in ('first','repeat'):
                con._permit(auth);r['phase']='real_'+label;bundle=r['passes'][label]={};rr=bundle['refiner']={'input_origin':'genuine C78 layer-50 raw FP16 rows, repeated from same immutable tensor','input_rows_sha256':host_sha};keep={};t.npu.reset_peak_memory_stats(0);t.npu.synchronize();st=time.perf_counter()
                with substitute(ref,t,auth,rr,prev_attention,keep,save,label):z=ref.refine(t,ck,rows_gpu,authorize=auth,attention=fa.flash_attention_910a,report=rr)
                t.npu.synchronize();bundle['wall_with_oracles_and_io_s']=time.perf_counter()-st;need(not fa._CACHE and rr['completed'] and rr['tensors']==base['refiner']['tensors'] and len(rr['linear_gates'])==9 and set(keep)=={0,1} and z.shape==(L,5376),'wrong weights/refiner path');sts=rr['stations'];need(sts['qwen_rows_as_bf16']==base['refiner']['stations']['qwen_rows_as_bf16'] and sts['condition_projection']==base['refiner']['stations']['condition_projection'],'upstream station drift before attention');bits=ref.lane.word_store(t,z.contiguous());bundle['final_bf16_sha256']=sts['refined']['bf16_words_sha256'];bundle['peak_reserved']=t.npu.max_memory_reserved(0);need(bundle['peak_reserved']<=12<<30,'refiner memory cap');
                if label=='first':prev_attention=keep;last_out=bits.clone();first_stations=sts.copy()
                else:
                    bundle['downstream_station_equality']={key:first_stations[key]==value for key,value in sts.items()};bundle['all_final_bf16_word_differences']=int((bits!=last_out).sum());need(set(sts)==set(first_stations) and all(bundle['downstream_station_equality'].values()) and bundle['all_final_bf16_word_differences']==0,'refined output changed between two full passes')
                save('summary-'+label,dict(final=sts['refined'],oracle_passes=2,word_differences=bundle.get('all_final_bf16_word_differences'),downstream_comparison=bundle.get('downstream_station_equality'),peak_reserved=bundle['peak_reserved']));del z,bits
    encoder.execute_joined(t,ROOT,auth,r,publish,sink)


def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',required=True,action='store_true');p.parse_args();import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'marker mismatch');c.write_new(ROOT/'attempt.json',gate.packed(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,completed=False,phase='gate',runtime={},scope='corrected short refiner on actual FP16 Qwen hidden, two passes and sampled independent full-key math; no backbone/clip/CUDA comparison',full_clip=False,cuda_compared=False,production_admitted=False);st=time.perf_counter()
    def save(name,obj):
        raw=gate.packed(obj);need(len(raw)<=131072,'oversize diagnostic receipt');c.write_new(ROOT/(name+'.json'),raw)
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c78');need(auth(),'expired lease');raw=[]
        for key in ('c52','c53','c56','c59','c61','c62','c67','c65','c73'):
            prev=Path('/home/h3-convrot-i8-e2e20261210'+key);need(c.private_dir(prev),'wrong prior directory');raw.append(c.read_small(prev/'receipt.json',1<<20,private=True))
        encoder.controls(raw[:6],os.environ);base=old.admit(raw[6],raw[7],os.environ);control(raw[8],os.environ);r['prior_receipt_sha256']=[c.digest(b) for b in raw];r['caps']=dict(gate.CAPS)
        for f,h in PINS.items():need(c.digest(c.read_small(ROOT/f,1<<20,private=True))==h,'source identity mismatch: '+f)
        r['phase']='runtime';so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==gate.GOMP,'openmp mismatch');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'))
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,*_:measure(t,auth,r,base,save))
        need(r['runtime']['process_math_modes_restored'] and auth(),'runtime not restored or lease expired');r.update(completed=True,phase='short_refiner_two_passes_and_dual_oracles_pass',disposition='PASS_SAMPLED_ONLY')
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:650],location=[f'{Path(fr.filename).name}:{fr.name}:{fr.lineno}' for fr in traceback.extract_tb(e.__traceback__)[-8:]],disposition='REJECT_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.perf_counter()-st;save('receipt',r);return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
