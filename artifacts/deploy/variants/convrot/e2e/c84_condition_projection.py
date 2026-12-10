"""C84: conditional, single-device admission of ONLY the condition projection.
The first C78 pass sampled both attention sites successfully but its projection
checksum differed from C67. Never promote either checksum to an accuracy oracle.
Fixed <=256 K fragments, FP16 round-trip-proven operands, wide products and an
explicit FP32 tree across partials; the original BF16 bias and RNE are unchanged.
No downstream refiner/FA/backbone, CUDA parity, CPU projection or installs.
"""
from __future__ import annotations
import argparse,ctypes,gc,hashlib,json,math,os,signal,struct,sys,time,traceback,warnings
from pathlib import Path
if __package__:
    from . import c78_short_refiner as p
else:
    import c78_short_refiner as p
need=p.need;gate=p.gate;enc=p.encoder
RUN='e2e20261210c84';ROOT=Path('/home/h3-convrot-i8-'+RUN)
P78='2011ee78972f07f72afaad9c8c5930fc07882ef21f8044aab0594d2cfca9adcc'
PINS={**p.PINS,'c78_short_refiner.py':'ee962375f5c57e7b21725ea40d30db42a61644b6eb80f4d0bd52952d41440603'}
M,K,N,KT,NT=734,5120,5376,256,256
A=tuple(zip((0,1,3,5,6,7,15,31,32,63,64,100,171,255,256,300,356,357,358,362,363,364,365,420,500,511,512,640,713,714,715,716,717,721,731,732,733),
            (0,256,513,770,1027,1284,1541,1798,2055,2312,2569,2826,3083,3340,3597,3854,4111,4368,4625,4882,5139,5375,255,512,1023,1536,2047,2560,3071,3584,4095,4608,5119,5359,64,2688,5374)))
ABS,REL,COND=2.e-4,2.e-5,2.e-5


def prior(raw,env):
    need(hashlib.sha256(raw).hexdigest()==P78==env.get('H3_C78_RECEIPT_SHA256'),'missing actual C78 control');r=json.loads(raw);need(r['completed'] is False and r['disposition']=='REJECT_OR_INCOMPLETE' and r['error']=='upstream station drift before attention' and r['actual_hidden']['words_sha256']==p.old.HIDDEN and set(r['passes'])=={'first'},'C84 is conditional on the projection-only C78 stopping condition');rr=r['passes']['first']['refiner'];need(rr['completed'] is True and all(rr['candidate_attention'][i]['passed'] is True for i in ('0','1')),'C78 had an additional attention failure');return r


def push(nodes,tensor):
    """Streaming left-to-right binary tree; O(log(number of blocks)) tensors."""
    i=0
    while i<len(nodes) and nodes[i] is not None:tensor=nodes[i]+tensor;nodes[i]=None;i+=1
    if i==len(nodes):nodes.append(tensor)
    else:nodes[i]=tensor


def finish(nodes):
    x=None
    for a in nodes:
        if a is not None:x=a if x is None else a+x
    need(x is not None,'empty projection tree');return x


def sliced(t,xp,wp,m,n,k,mm,prototype):
    nodes=[];calls=0
    for i in range(0,k,KT):
        e=min(i+KT,k);parts=[]
        for ax,ex in xp:
            for aw,ew in wp:
                shift=ex+ew;need(-126<=shift<=126,'scale product invalid');y=mm(t,ax[:,i:e].contiguous(),aw[:,i:e].contiguous().T);need(y.device==prototype.device and y.dtype==t.float32 and y.shape==(m,n),'wide cube ABI');push(parts,y*2.**shift if shift else y);calls+=1
        push(nodes,finish(parts) if parts else prototype.new_zeros((m,n)))
    return finish(nodes),calls


def _scalar_bf16(v):
    """Exact Python binary64 scalar -> nearest-even BF16 word (no intermediate FP32)."""
    need(math.isfinite(v),'nonfinite reference scalar');sign=0x8000 if math.copysign(1.,v)<0 else 0;v=abs(v)
    if v==0:return sign
    _,e=math.frexp(v);e=max(e-1,-126);mant=round(math.ldexp(v,7-e));
    if mant==256:e+=1;mant=128
    need(e<=127,'reference outside finite BF16');return sign|(mant if mant<128 else ((e+127)<<7)|(mant-128))


def independent(t,x,w,bias):
    """Full-K FP32 products and error-free transforms on device, no CPU dot.

    Products of two BF16 inputs are exact in FP32 when normal and finite. TwoSum
    produces an exact correction at each pair. The 13-level tree's leading sum
    plus the sum of all correction terms equals the exact dot+bias; bound rounding
    of the second sum by gamma(14) times the corrections' absolute sum, then
    require one unambiguous BF16 word throughout the resulting interval.
    """
    z=x.float()*w.float();need(x.ndim==1 and x.shape==w.shape and x.device==w.device==bias.device and bias.numel()==1 and bool(t.isfinite(z).all()),'invalid independent dot');need(bool(((x==0)|(w==0)|(z.abs()>=2.**-100)).all()),'unadmitted product underflow')
    v=t.cat((z,bias.reshape(1)));abss=p.tree(t,v.abs(),0);coarse=z.sum(dtype=t.float32)+bias;orig=v.numel();pad=(1<<(orig-1).bit_length())-orig
    if pad:v=t.cat((v,v.new_zeros(pad)))
    residuals=[]
    while v.numel()>1:
        pair=v.reshape(-1,2);a,b=pair[:,0],pair[:,1];hi=a+b;bv=hi-a;lo=(a-(hi-bv))+(b-bv);residuals.append(lo);v=hi
    tail=t.cat(residuals);summary=t.stack((v.reshape(()),p.tree(t,tail,0),p.tree(t,tail.abs(),0),coarse,abss)).detach().cpu().tolist();s,delta,l1,coarse,abss=summary
    need(all(math.isfinite(v) for v in summary),'oracle overflow');center=math.fsum((s,delta));rad=((orig-1).bit_length()+2)*2.**-23*max(0.,l1)+2*math.ulp(center) if l1 else 0.;low=_scalar_bf16(center-rad);high=_scalar_bf16(center+rad);return dict(center=center,radius=rad,coarse_f32=coarse,absolute_product_sum=abss,nearest_word=_scalar_bf16(center),unambiguous=(low==high))


def judge(ref,observed,word):
    e=abs(float(observed)-ref['center'])+ref['radius'];bound=ABS+REL*abs(ref['center']);cb=max(1.e-8,COND*ref['absolute_product_sum']);return dict(abs_error_upper=e,abs_rel_bound=bound,conditioned_bound=cb,old_style_reduction_error=abs(ref['coarse_f32']-ref['center']),word_match=word==ref['nearest_word'],passed=math.isfinite(e) and e<=bound and e<=cb and word==ref['nearest_word'] and ref['unambiguous'])


def fixed(t,weights,x,auth,proof):
    import text_refiner as ref
    need(x.shape==(M,K) and x.dtype==t.float32 and x.device==t.device('npu:0') and weights.expected['condition_proj.weight']==(N,K),'actual projection ABI');xp=ref._bands(t,x);out=x.new_empty((M,N));bias=weights.vector('condition_proj.bias');h=hashlib.sha256();proof.update(anchors=[],wide_calls=0,k_tile=KT,n_tile=NT,phase='read_weights',input_bands=len(xp));
    for i in range(0,N,NT):
        need(auth(),'lease expired at projection tile');e=min(N,i+NT);w=weights._read('condition_proj.weight',i,e,h);wp=ref._bands(t,w);y,ncall=sliced(t,xp,wp,M,e-i,K,p.wide._mm,x);proof['wide_calls']+=ncall;y=y+bias[i:e];need(bool(t.isfinite(y).all()),'nonfinite candidate pre-round');z=ref._bf(t,y);out[:,i:e].copy_(z)
        for row,col in A:
            if i<=col<e:
                v=independent(t,x[row],w[col-i],bias[col]);ww=int(ref.lane.word_store(t,z[row,col-i].reshape(1).contiguous())[0].item())&65535;chk=judge(v,float(y[row,col-i].item()),ww);proof['anchors'].append(dict(row=row,column=col,observed_bf16=ww,oracle_bf16=v['nearest_word'],oracle_radius=v['radius'],nearest_unambiguous=v['unambiguous'],**chk))
        del w,wp,y,z
    weights._done('condition_proj.weight',h);proof.update(phase='projection_done',all_anchors_passed=len(proof['anchors'])==len(A) and all(a['passed'] for a in proof['anchors']));return out


def measure(t,auth,r,base,c73,c78,save):
    import chain_c43 as chain,text_refiner as ref,conditioning as con
    t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});bp=chain.ls.bp;bp._runtime_guard(t);p.wide._runtime(t,auth);r.update(sample_coordinates=A,absolute_relative=[ABS,REL],conditioned_factor=COND,scope='only condition_proj on genuine Qwen layer-50 output. 37 distinct full-K reference dots + full-output repeat; no downstream attention/refinement/AV benchmark')
    def publish(md):need(md['hidden']['words_sha256']==p.old.HIDDEN and md['vision_calls']==54 and md['text_calls']==50,'genuine encoder drift');save('01-hidden',md)
    def sink(hidden,tags):
        gc.collect();t.npu.synchronize();con._permit(auth);need(con.inspect_native_hidden(authorize=auth,hidden=hidden,tags=tags)==base['actual_hidden'] and con._tensor_sha(tags)==base['presentation']['token_tags_sha256'],'bad actual inputs');need(t.npu.mem_get_info(0)[0]>=4<<30 and t.npu.memory_reserved(0)+(4<<30)<=12<<30,'insufficient projection memory');r['phase']='verify_dit_checkpoint';r['historical_projection_digests_information_only']={str(i):v['refiner']['stations']['condition_projection']['bf16_words_sha256'] for i,v in [(67,base),(73,c73),(78,c78['passes']['first'])]};dev=t.device('npu:0');x=ref._bf(t,hidden.to(dev).float());r['projection_input']=ref._stage(t,x);need(r['projection_input']==base['refiner']['stations']['qwen_rows_as_bf16'],'upstream BF16 from genuine FP16 differs');r['wide_witness']=ref._cube_proof(t,dev);refs={};words={}
        with bp.trusted_checkpoint() as ck:
            for leg in ('historical_control','candidate','repeat'):
                need(auth(),'expired before '+leg);r['phase']='projection_'+leg;rr=r.setdefault('legs',{})[leg]={};we=ref._Weights(t,ck,auth,rr);t.npu.synchronize();st=time.perf_counter();y=we.linear('condition_proj',x) if leg=='historical_control' else fixed(t,we,x,auth,rr);t.npu.synchronize();rr['wall_with_weight_reads_and_guards_s']=time.perf_counter()-st;rr['output']=ref._stage(t,y);need(rr['tensors']=={k:base['refiner']['tensors'][k] for k in ('condition_proj.weight','condition_proj.bias')},'original BF16 weight/bias mismatch');refs[leg]=y;words[leg]=ref.lane.word_store(t,y.contiguous());save('projection-'+leg,rr)
        diff=(words['historical_control']!=words['candidate']);r['old_new_different_bf16_words']=int(diff.sum());r['old_new_max_abs']=float((refs['historical_control']-refs['candidate']).abs().amax());r['candidate_repeat_different_bf16_words']=int((words['candidate']!=words['repeat']).sum());r['compared_bf16_words']=M*N;r['sampled_projection_pass']=r['candidate_repeat_different_bf16_words']==0 and all(r['legs'][s]['all_anchors_passed'] for s in ('candidate','repeat'));need(r['sampled_projection_pass'],'candidate failed independent projection admission');need(auth(),'expired during adjudication')
    enc.execute_joined(t,ROOT,auth,r,publish,sink)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--diagnostic',action='store_true',required=True);ap.parse_args();import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'marker');c.write_new(ROOT/'attempt.json',gate.packed(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,phase='gate',completed=False,runtime={},production_admitted=False,cuda_compared=False,full_clip=False);st=time.perf_counter()
    def save(name,z):
        b=gate.packed(z);need(len(b)<=131072,'oversize receipt');c.write_new(ROOT/(name+'.json'),b)
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c84');need(auth(),'expired handoff');raw=[]
        for key in ('c52','c53','c56','c59','c61','c62','c67','c65','c73','c78'):
            root=Path('/home/h3-convrot-i8-e2e20261210'+key);need(c.private_dir(root),'wrong prior directory');raw.append(c.read_small(root/'receipt.json',1<<20,private=True))
        enc.controls(raw[:6],os.environ);base=p.old.admit(raw[6],raw[7],os.environ);c73=p.control(raw[8],os.environ);c78=prior(raw[9],os.environ);ss=c78['passes']['first']['refiner']['stations'];need(ss['condition_projection']!=base['refiner']['stations']['condition_projection'] and ss['qwen_rows_as_bf16']==base['refiner']['stations']['qwen_rows_as_bf16'],'C78 not blocked on condition projection');r['prior_receipt_sha256']=[c.digest(b) for b in raw];r['caps']=dict(gate.CAPS)
        for f,h in PINS.items():need(c.digest(c.read_small(ROOT/f,1<<20,private=True))==h,'source identity mismatch: '+f)
        so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==gate.GOMP,'openmp pin');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['phase']='runtime'
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,*_:measure(t,auth,r,base,c73,c78,save))
        need(r['runtime']['process_math_modes_restored'] and auth(),'restore/lease failed');r.update(completed=True,phase='sampled_projection_and_full_repeat_pass',disposition='PASS_SAMPLED_PROJECTION_ONLY')
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:650],location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}' for f in traceback.extract_tb(e.__traceback__)[-8:]],disposition='REJECT_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.perf_counter()-st;save('receipt',r);return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
