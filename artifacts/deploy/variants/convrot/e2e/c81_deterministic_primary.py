"""C81: fixed addition order *in the real operator*, not only in its oracle.

Single-910A private mathematical fallback candidate; no old TBE binary is used.
Keep C68's query tile, FP16 Q scaling, FP32-output two-limb PV and rowwise error
checks. Replace the exp denominator and coefficient-error sum with adjacent-pair
FP32 trees. A full score matrix is never allocated. This is not a proof that a
C74 reduction caused its failure: its two historical outputs had different SHA
and no archived tensors. Only measurements on the same captured input banks can
admit this diagnostic, never independently authorize a later stack/clip run.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,math,os,signal,sys,time,traceback,warnings
from pathlib import Path
if __package__:from . import c74_tree_reference as fp
else:import c74_tree_reference as fp
p,o,c=fp.p,fp.o,fp.c
w,prev,ref,lb=p.w,p.prev,p.ref,p.lb
need=p.need
RUN='e2e20261210c81';ROOT=Path('/home/h3-convrot-i8-'+RUN)
C74='10a79b203c6172557ac86312139a90c12a9dce69cb59ed9854871c2e3babcab7'
LEGS=('clean_first','clean_repeat','poison_tail');CHUNK=256

def save(tag,obj):
    b=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();need(len(b)<=131072,'oversized receipt');c.write_new(ROOT/(tag+'.json'),b)

def prior(blob):
    need(c.digest(blob)==C74,'unexpected C74 receipt');r=json.loads(blob);z=r['real_passes'];need(not r['completed'] and r['error']=='full original-row output drift under repeat/poison' and r['real']['repeat_wrong_f32_words']==0 and r['real']['tree_vs_reduction_violations']==0 and all(z[k]['oracle']['passed'] and z[k]['attention']['submitted_query_rows']==w.H*w.N for k in ('first','warm')) and z['first']['all_fp16_attention_sha256']!=z['warm']['all_fp16_attention_sha256'],'not expected C74 failed full repeat');return r

def tree_sums(t,e,err,chunk=CHUNK):
    """Same parenthesization as C74 tree(t,matrix,axis=1), no atomic sum.
    Pad only to a multiple of 256 for the large stage, then 51->64 for the
    small stage. All operands are FP32 and nonnegative, +0 is the pad value.
    A single vector op computes each level for both sums and all rows.
    """
    need(type(chunk) is int and chunk>0 and chunk&(chunk-1)==0 and e.ndim==2 and e.shape==err.shape and e.dtype==err.dtype==t.float32 and e.device==err.device and e.shape[0]>0 and e.shape[1]>0,'invalid paired sums')
    z=t.stack((e,err),0);pad=(-e.shape[1])%chunk
    if pad:z=t.cat((z,z.new_zeros((*z.shape[:-1],pad))),-1)
    z=z.reshape(2,e.shape[0],-1,chunk)
    while z.shape[-1]>1:
        a=z.reshape(*z.shape[:-1],-1,2);z=a[...,0]+a[...,1]
    z=fp.tree(t,z[...,0],-1)
    return z[0,:,None],z[1,:,None]

def pv(t,e,v,mm):
    need(e.dtype==t.float32 and v.dtype==t.float16 and e.ndim==v.ndim==2 and e.shape[1]==v.shape[0] and v.device==e.device,'wrong two-limb PV')
    hi,lo,err=w.limbs(t,e);den,ae=tree_sums(t,e,err.abs());num=(mm(t,hi,v)*(1./w.S1)).add_(mm(t,lo,v)*(1./w.S2));return num/den,(ae/den)*1.001,den

def attention(t,q,k,v,*,n_pad,authorize,report,anchors=None,denominators=None):
    """Returns FP16 dense FA output or explicitly selected rows (diagnostic).
    Call only in a checked inference runtime and after limb + tree admission.
    Optionally provide an independent, empty FP32 [H,N] denominator destination
    for the full path; contents are not normalized/expanded or returned to host.
    """
    w._runtime(t,authorize);dev=t.device('npu:0');need(n_pad==w.N-w.L and all(a.device==dev and a.dtype==t.float16 and tuple(a.shape)==(1,w.H,w.N,w.D) and a.is_contiguous() for a in (q,k,v)),'wrong full D128 operands');ranges=w._indices(anchors)
    if denominators is not None:
        need(anchors is None and denominators.dtype==t.float32 and denominators.device==dev and tuple(denominators.shape)==(w.H,w.N) and denominators.is_contiguous() and denominators.storage_offset()==0 and all(denominators.untyped_storage().data_ptr()!=x.untyped_storage().data_ptr() for x in (q,k,v)),'denominator audit buffer ABI/alias')
    out=t.empty_like(q) if anchors is None else t.empty((len(anchors),w.D),dtype=t.float16,device=dev);checks=[];rows=calls=0;report.update(completed=False,mode='full' if anchors is None else 'sampled',key_rows=w.L,query_tile=w.Q_TILE,tree_chunk=CHUNK)
    for h,group in ranges:
        need(authorize() is True,'expired at head');kt=k[0,h,:w.L].contiguous().T;vv=v[0,h,:w.L].contiguous();vmax=vv.float().abs().amax();parts=[]
        for i,j in group:
            qs=q[0,h,i:j]*(w.D**-.5);add=(-(j-i))%16
            if add:qs=t.nn.functional.pad(qs,(0,0,0,add))
            s=w._mm(t,qs.contiguous(),kt);e=(s-s.amax(1,keepdim=True)).exp();del s
            y,ratio,den=pv(t,e,vv,w._mm);del e;z=y[:j-i].half();dd=den[:j-i];rr=ratio[:j-i]
            if anchors is None:
                out[0,h,i:j].copy_(z)
                if denominators is not None:denominators[h,i:j].copy_(dd[:,0])
            else:out[anchors.index((h,i))].copy_(z[0])
            parts.append(t.stack((rr.amax(),(rr*vmax).amax(),dd.amin(),dd.amax(),z.float().abs().amax())));rows+=j-i;calls+=3
        s=t.stack(parts);checks.append(t.stack((s[:,0].amax(),s[:,1].amax(),s[:,2].amin(),s[:,3].amax(),s[:,4].amax())));report.update(submitted_heads=len(checks),submitted_rows=rows,wide_mm_calls=calls)
    s=t.stack(checks);vals=t.stack((s[:,0].amax(),s[:,1].amax(),s[:,2].amin(),s[:,3].amax(),s[:,4].amax())).cpu().tolist();need(all(math.isfinite(x) for x in vals),'nonfinite row summary');rr,bound,small,large,mag=vals
    report.update(max_coefficient_error_fraction=rr,max_coefficient_component_bound=bound,den_min=small,den_max=large,max_abs_fp16_output=mag)
    need(rows==(w.H*w.N if anchors is None else len(anchors)) and rr<=w.COEFF_L1_REL and bound<=w.PV_COEFF_ABS and small>=1.-1e-6 and large<=w.L*(1+1e-6),'incomplete or out-of-domain row');report['completed']=True;return out

def _ordered(np,bits):
    # Map bit patterns monotonically: -0 and +0 remain different, distance 1.
    sign=1<<(bits.dtype.itemsize*8-1);a=bits.astype(np.int64);return np.where(a>=sign,2*sign-1-a,a+sign)

def diff_chunk(np,x,y):
    need(x.shape==y.shape and x.dtype==y.dtype and x.dtype in (np.dtype('<f2'),np.dtype('<f4')),'word diff shape/dtype');dt='<u2' if x.dtype.itemsize==2 else '<u4';a=x.view(dt);b=y.view(dt);mask=a!=b;bad=int(np.count_nonzero(mask));finite=np.isfinite(x)&np.isfinite(y);nonfinite=int(x.size-np.count_nonzero(finite));sel=mask&finite
    return dict(words=int(x.size),different=bad,nonfinite=nonfinite,max_abs=float(np.max(np.abs(x[sel].astype(np.float64)-y[sel].astype(np.float64)))) if np.any(sel) else 0.,max_ulp=int(np.max(np.abs(_ordered(np,a[sel])-_ordered(np,b[sel])))) if np.any(sel) else 0)

def compare_arrays(np,a,b,live,*,device_arrays):
    """Stream one head at a time, compare live AND pad queries. No array export."""
    h1,h2=hashlib.sha256(),hashlib.sha256();stats={name:dict(words=0,different=0,nonfinite=0,max_abs=0.,max_ulp=0) for name in ('live','pad')};need(len(a)==len(b)>0,'head count')
    for i in range(len(a)):
        x=a[i].detach().cpu().contiguous().numpy() if device_arrays else a[i];y=b[i].detach().cpu().contiguous().numpy() if device_arrays else b[i];need(0<live<=len(x),'invalid live rows');h1.update(x);h2.update(y)
        for tag,reg in [('live',slice(0,live)),('pad',slice(live,None))]:
            d=diff_chunk(np,x[reg],y[reg]);s=stats[tag]
            for key in ('words','different','nonfinite'):s[key]+=d[key]
            for key in ('max_abs','max_ulp'):s[key]=max(s[key],d[key])
    return dict(reference_sha256=h1.hexdigest(),actual_sha256=h2.hexdigest(),regions=stats,all_words_match=all(z['different']==z['nonfinite']==0 for z in stats.values()))

def _bank_hashes(q,k,v):
    return {name:p.all_words(tensor) for name,tensor in zip(('q','k','v'),(q,k,v))}

def synthetic(t,np,auth,old,r):
    old65=p.prior(c.read_generated(o.ROOT/'receipt.json',131072,root=o.ROOT));dev=t.device('npu:0');r['wide_witnesses']=w.witness(t,dev)
    # Small exact signed numerator and power-of-two denominator exercise C81's
    # new PV code rather than only the old witness path.
    e=t.zeros((16,16),device=dev,dtype=t.float32);v=t.zeros_like(e,dtype=t.float16);e[:,0]=.5+2**-13;e[:,1]=.5-2**-13;v[0]=4096.;v[1]=-4096.;y,err,den=pv(t,e,v,w._mm);need(bool((y==1.).all() and (err==0.).all() and (den==1.).all()),'fixed-tree two-limb cancellation witness');del e,v,y,err,den
    for tag in ('uniform','two_pop','last_valid'):
        need(auth(),'expired');r['phase']='synthetic_'+tag;row=r.setdefault('synthetic',{})[tag]={};q,k,v=o.make(t,tag);want=fp.independent(t,np,q,k,v,tag,old65,row);need(row['reference_sha256']==old['synthetic'][tag]['reference_sha256'],'C74 analytic reference changed');qs=[]
        for control in ('clean','poison'):
            if control=='poison':k[:,:,w.L:].fill_(64);v[:,:,w.L:].fill_(127)
            rr=row[control]={};z=attention(t,q,k,v,n_pad=2,authorize=auth,report=rr,anchors=o.ANCHORS);got=o.transfer(t,z,True);rr['oracle']=p.compare(np,got,want,tag);need(rr['oracle']['passed'],'C65 analytic gate failed');qs.append(got.view('<u2').copy());del z
        row['changed_words']=int(np.count_nonzero(qs[0]!=qs[1]));need(row['changed_words']==0,'masked keys changed fixture');del q,k,v;save('synthetic-'+tag,row)
    return old65

def measure(t,npu,lib,auth,r):
    import numpy as np,conditioning as con
    need(auth(),'no lease');ng=t.npu;ng.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});w._runtime(t,auth);old=prior(c.read_generated(fp.ROOT/'receipt.json',131072,root=fp.ROOT));g,_,history=p.b.golds(c.read_generated(prev.ROOT/'receipt.json',131072,root=prev.ROOT),c.read_generated(ref.ROOT/'03-full-block0.json',131072,root=ref.ROOT));r['c74_sha256']=C74
    with warnings.catch_warnings(),t.inference_mode():
        warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');old65=synthetic(t,np,auth,old,r);ng.synchronize();ng.empty_cache();r['phase']='packing_and_heads';kw,tags,proof=con.prepare_c31_text(authorize=auth);packed=ref.pf.prepare(t,kw['input_ids'],tags,proof);del kw,tags;r['packing']=packed.receipt();ref.check_plan(r['packing']);ts=time.perf_counter();passed=[]
        with ref.c43.ls.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False) as st:
            r['store_open_s']=time.perf_counter()-ts;ng.synchronize();ts=time.perf_counter();io=ref._head(st,t,auth);h,md,cl=prev.fixture(t,packed,io);del io;co,si,tv,seg,live=prev.prepare_inputs(t,st,h,md);ng.synchronize();r['input_heads_and_clock_setup_s']=time.perf_counter()-ts
            need(live==w.L and list(md['times'])==history['model_times'] and list(cl)==history['head_role_times'] and lb._proof(t,h,w.L)==g['input'],'different clock, length or primary input');r.update(fixture_seed=ref.SEED,model_times=md['times'],head_role_times=cl,input_live_sha256=g['input']);r['memory_admission']=ref.c43.ls._memory(t,lb.workspace_bytes(w.N,w.N),ref.RESERVE,ref.LIMIT);staged=st.stats['h2d_bytes'];calls=[];block_start=time.perf_counter();tail_start=[]
            def callback(q,k,v,n_pad):
                ng.synchronize();r['block0_pre_FA_ingress_s']=time.perf_counter()-block_start;need(n_pad==2 and not calls and auth(),'wrong FA callback');calls.append(1);r['phase']='reference';r['original_QKV_sha256']=_bank_hashes(q,k,v);want=fp.independent(t,np,q,k,v,p.KEY,old65,r.setdefault('strict_12_row_reference',{}));need(r['strict_12_row_reference']['reference_sha256']==old['real']['reference_sha256'],'strict fixed-tree reference changed');r['full_passes']={};r['kernel_limits']={'max_row_ratio':w.COEFF_L1_REL,'max_component_bound':w.PV_COEFF_ABS,'npu_peak_reserved_bytes':ref.LIMIT};a=base_den=None
                for leg in LEGS:
                    r['phase']='full_'+leg;need(auth(),'deadline before full call');row=r['full_passes'][leg]={};ng.reset_peak_memory_stats(0);poison=leg=='poison_tail';kk,vv=k,v
                    # Separate local K/V copies ONLY for the control. Original
                    # banks are never modified, replaced, regenerated or relaid out.
                    if poison:kk=k.clone();vv=v.clone();kk[:,:,w.L:].fill_(64.);vv[:,:,w.L:].fill_(127.)
                    ds=t.empty((w.H,w.N),device=q.device,dtype=t.float32);ng.synchronize();beg=time.perf_counter();z=attention(t,q,kk,vv,n_pad=2,authorize=auth,report=row.setdefault('math',{}),denominators=ds);ng.synchronize();row['attention_wall_s']=time.perf_counter()-beg;row.update(peak_allocated=ng.max_memory_allocated(0),peak_reserved=ng.max_memory_reserved(0));need(row['peak_reserved']<=ref.LIMIT,'HBM limit');del kk,vv
                    if leg=='clean_first':a=z;base_den=ds
                    row['oracle']=p.compare(np,p.sample(t,z),want,p.KEY);row['output_words']=compare_arrays(np,a[0],z[0],w.L,device_arrays=True);row['denominator_words']=compare_arrays(np,base_den,ds,w.L,device_arrays=True);row['c74_raw_first_equal_informational_only']=row['output_words']['actual_sha256']==old['real_passes']['first']['all_fp16_attention_sha256'];row['c74_raw_warm_equal_informational_only']=row['output_words']['actual_sha256']==old['real_passes']['warm']['all_fp16_attention_sha256'];row['passed']=row['oracle']['passed'] and row['output_words']['all_words_match'] and row['denominator_words']['all_words_match'];passed.append(row['passed']);save('full-'+leg,row);del z,ds
                r['clean_repeat_pass']=passed[0] and passed[1];r['clean_to_poison_pass']=passed[0] and passed[2];r['unchanged_QKV']=_bank_hashes(q,k,v)==r['original_QKV_sha256'];need(r['unchanged_QKV'] and all(passed),'full-word, row-oracle or immutable-bank gate failed; do not run block tail');ng.synchronize();tail_start.append(time.perf_counter());return a
            r['phase']='full_fixture';ng.synchronize();block_start=time.perf_counter()
            with st.layer(0) as layer:y,_,counts=lb._once(t,layer,h,co,si,tv,seg,w.L,callback,tile=lb.TILE,collect=False,poison=False)
            ng.synchronize();need(calls==[1] and len(tail_start)==1 and counts==dict.fromkeys(lb.OPS,13),'missing ingress/projection once');r['block0_post_FA_s']=time.perf_counter()-tail_start[0];r['block0_output_words']={'live':lb._proof(t,y,w.L),'all':lb._proof(t,y,w.N)};del y;need(st.stats['h2d_bytes']==staged and auth(),'unexpected staging or lease expiry');ng.synchronize();r['last_memory']=ref.c43.ls._memory(t,0,ref.RESERVE,ref.LIMIT)
    r.update(completed=True,phase='full_words_and_sampled_reference_passed',disposition='KEEP_PRIVATE_BLOCK0_FALLBACK_ONLY',reference_extent='12 complete output rows checked independently; exact repeat over all 56 x 12992 x 128 FP16 words and 56 x 12992 FP32 denominators; not a reference for another layer or an AV clip',compile=False,full_clip=False)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--diagnostic',action='store_true',required=True);ap.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'intent');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,completed=False,phase='lease',full_clip=False,production_admitted=False,disposition='NOT_ADMITTED',timing_scope='isolated complete FA on real block0 fixture, synchronized call incl rowwise checks, excluding bank/attention-word hashes, D2H comparison, poison copies, store open, input heads and block ingress/egress. No scheduling or speedup claim.');start=time.perf_counter()
    try:
        import round43_cases as cases
        from round43_guard import verified
        need(cases.parent('c81')=='e2e20261210c76' and cases.CASES['c81'][1:3]==(420,550),'wrong C81 registration/lease window');auth=verified(ROOT,'c81');need(auth(),'no admission');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'OMP pin');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p_,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:540],disposition='REJECT_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8500:].encode())
    r['attempt_s']=time.perf_counter()-start;save('receipt',r);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
