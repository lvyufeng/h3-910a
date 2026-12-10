"""C96: genuine first/last keyframe VAE only, NOT a denoiser evaluation.

C50's native Conv3d lost a representable FP32 cancellation. Keep the C31
images, encoder-only float32 checkpoint, per-image seed, native padding,
nonlinearities, latent sampling and CPU scalar normalization/patchify. Replace
ONLY the encoder instance's Conv3d calculations. Use exact normal-Half limb
transport of both FP32 operands, all signed limb-pair products via wide cube,
and fixed addition order. Check actual patches vs independent device FP32
products/reductions. Release the two live rows only after restore and repeats.
"""
from __future__ import annotations
import argparse,ctypes,gc,hashlib,inspect,json,math,os,signal,sys,time,traceback,warnings
from contextlib import contextmanager
from pathlib import Path

RUN='e2e20261210c96'; ROOT=Path('/home/h3-convrot-i8-'+RUN)
C50='4fb9b4495638d72f091a03b810d21013ab9b7bb624a77b6eede24d0bb7d34376'
PAIR='60aebf2f22d762a2f9250ef581680c5b15cca40b67291b2df7a9d022ce199b6a'
CFG='3edd2cdd1ebc823c868be55ef917e1b3b8a398fde4d3150dae44a3bf05d9f627'
GOMP='611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43'
CONV='b3adee35f27e5d372543242aa86ce5e0138f13b794b6c81f919001e3e2346723'
CNN='3949b701e6893bd2ea070cd5b18ed8135a7c21d884290df449b1997212d65b11'
WRAPPER='b890a0e9a5558dbdaa8d3cc37ae2a6d4e4dc22305509b017c57043c20625eaf9'
PINS={'conditioning.py':'8c17dcd08a7a11dd1476fac8ea22bce0b366ec5903a816e09f9eb1709f6d2135','pair_c50.py':'0e0901fb3d6c55e3a8c3e25d349c655146e00a0d506691f7f78ebebd1ca6e174'}
ATOL,RTOL,COND=1.e-5,2.e-5,3.e-6
LIMIT=900


def need(ok,why):
    if not ok:raise ValueError(why)


def historical(raw,env):
    need(hashlib.sha256(raw).hexdigest()==C50==env.get('H3_C50_RECEIPT_SHA256'),'wrong original C50 receipt');r=json.loads(raw);w=r['conv3d_witness'];need(r['completed'] and r['precision_parity_proven'] is False and w['matches_narrowed'] and not w['matches_fp32'] and w['result']==0 and w['fp32_exact']==2.**-12 and r['pre_noise_pair_sha256']==PAIR and [f['key'] for f in r['frames']]==['first','last','first'],'wrong C50 precision failure or rows');return r


def tree(t,v):
    v=v.flatten();n=v.numel();pad=(1<<(n-1).bit_length())-n
    if pad:v=t.cat((v,v.new_zeros(pad)))
    while v.numel()>1:
        pair=v.reshape(-1,2);v=pair[:,0]+pair[:,1]
    return v[0]


def split(t,x):
    """Signed FP16 limbs with exact power-of-two scaling and normal values only.
    Pick scale per residual (preserves its upper 11 bits), never flush a value
    silently: verify exact reconstruction before returning anything to GEMM.
    """
    need(x.dtype==t.float32 and x.numel()>0,'requires nonempty FP32 tensor');rem=x;result=[]
    for _ in range(7):
        m=float(rem.abs().amax().item());need(math.isfinite(m),'nonfinite conv operand');
        if m==0:break
        exp=math.frexp(m)[1]-14;need(-106<=exp<=106,'unsupported limb exponent');scale=2.**exp;h=t.where(rem.abs()>=scale*2.**-14,rem/scale,0.).half().contiguous();rest=rem-h.float()*scale;result.append((h,exp));rem=rest
    need(bool((rem==0).all()),'FP32 tensor exceeds exact normal limb transport');back=t.zeros_like(x)
    for h,exp in reversed(result):back=back+h.float()*2.**exp
    need(t.equal(back,x),'inexact limb reconstruction');return result


def _mm(t,a,b):
    need(a.dtype==b.dtype==t.float16 and a.device==b.device==t.device('npu:0'),'wide cube ABI');y=t.mm(a,b,out_dtype=t.float32);need(y.dtype==t.float32 and y.device==a.device and y.shape==(a.shape[0],b.shape[1]),'cube output not wide');return y


def push(nodes,x):
    i=0
    while i<len(nodes) and nodes[i] is not None:x=nodes[i]+x;nodes[i]=None;i+=1
    if i==len(nodes):nodes.append(x)
    else:nodes[i]=x


def finish(nodes):
    out=None
    for v in nodes:
        if v is not None:out=v if out is None else v+out
    return out


def _patch(x,kt,kh,kw,st):
    return x.unfold(2,kt,st[0]).unfold(3,kh,st[1]).unfold(4,kw,st[2]).permute(0,2,3,4,1,5,6,7)


def calc(t,x,w,bias,stride,cache,mm,authorize,*,sample,stats):
    need(x.ndim==w.ndim==5 and x.dtype==w.dtype==t.float32 and x.device==w.device and x.shape[1]==w.shape[1] and (bias is None or bias.dtype==x.dtype and bias.device==x.device and bias.shape==(w.shape[0],)),'bad 3D conv ABI');oc,cin,kt,kh,kw=w.shape;inp=split(t,x);raw=_patch(x,kt,kh,kw,stride);bs,ot,oh,ow=raw.shape[:4];k=cin*kt*kh*kw
    if 'limbs' not in cache:cache['limbs']=split(t,w.reshape(oc,k).contiguous())
    wp=cache['limbs'];xp=[(_patch(a,kt,kh,kw,stride),s) for a,s in inp];out=x.new_empty((bs,ot,oh,ow,oc));calls=0
    # At most 2M Half patch coefficients per panel (~4MB); view windows never
    # materialize a whole-image unfold. All original valid spatial pixels used.
    tile=max(1,min(oh,(2<<20)//(ow*k)));need(ow*k<=(4<<20),'single patch row too large')
    for b in range(bs):
        for z in range(ot):
            for start in range(0,oh,tile):
                need(authorize(),'expired during conv');end=min(oh,start+tile);m=(end-start)*ow;nodes=[]
                for xs,ex in xp:
                    a=xs[b,z,start:end].reshape(m,k).contiguous()
                    for ws,ew in wp:
                        e=ex+ew;need(-126<=e<=126,'unsafe cube exponent');v=mm(t,a,ws.T);push(nodes,v*(2.**e) if e else v);calls+=1
                y=finish(nodes);y=x.new_zeros((m,oc)) if y is None else y
                if bias is not None:y=y+bias
                out[b,z,start:end].copy_(y.reshape(end-start,ow,oc))
    need(bool(t.isfinite(out).all()),'nonfinite convolution');stats['wide_mm']+=calls;stats['calls']+=1
    if sample:
        # Actual receptive field indexing direct from unrolled FP32 input,
        # independent of the candidate's strided-view packing and cube limbs.
        for b,z,y,x0,o in ((0,0,0,0,0),(0,ot//2,oh//2,ow//2,oc//2),(bs-1,ot-1,oh-1,ow-1,oc-1)):
            tz,ty,tx=(z*stride[0],y*stride[1],x0*stride[2]);p=x[b,:,tz:tz+kt,ty:ty+kh,tx:tx+kw]*w[o];v=tree(t,p);sa=tree(t,p.abs());
            if bias is not None:v=v+bias[o];sa=sa+bias[o].abs()
            got,ref,abs_sum=t.stack((out[b,z,y,x0,o],v,sa)).detach().cpu().tolist();err=abs(got-ref);bound=ATOL+RTOL*abs(ref);conditioned=ATOL+COND*abs_sum
            stats['max_abs_error']=max(stats['max_abs_error'],err);stats['samples']+=1
            need(all(math.isfinite(u) for u in (got,ref,abs_sum,err)) and err<=min(bound,conditioned),'actual conv FP32 patch oracle mismatch')
    return out.permute(0,4,1,2,3).contiguous()


def accum():return {'calls':0,'wide_mm':0,'samples':0,'max_abs_error':0.}


def witnesses(t,dev,mm,auth):
    # Same geometry/values as C50. Also distinguish FP32 operand mantissa in
    # weights, FP32 output range and value below FP16 subnormal range.
    observed={}
    for key,a,b,wa,wb,want in [('activation',1.+2.**-12,1.,1.,-1.,2.**-12),('weight',1.,1.,1.+2.**-12,-1.,2.**-12),('range',32768.,32768.,2.,2.,131072.),('small_negative',2.**-20,0.,-2.**-12,0.,-2.**-32)]:
        x=t.zeros((1,16,2,4,4),device=dev,dtype=t.float32);w=x.new_zeros((16,16,1,1,1));x[:,0]=a;x[:,1]=b;w[:,0]=wa;w[:,1]=wb;z=calc(t,x,w,None,(1,1,1),{},mm,auth,sample=True,stats=accum());need(bool((z==want).all()),'precision witness failed: '+key);observed[key]=float(z.flatten()[0].item())
    return observed


@contextmanager
def override(t,model,dev,auth,role,report):
    con=_conditioning();handles=[];seen={};instances={};cache={}
    try:
        for name,layer in model.named_modules():
            if not isinstance(layer,t.nn.Conv3d):continue
            need(name.startswith('encoder.') or name=='quant_conv','unexpected conv outside encode path');need(layer.groups==1 and tuple(layer.dilation)==(1,1,1) and not getattr(layer,'spatial_parallel',False),'unsupported conv geometry');remote=type(layer).__name__=='SpatialParallelConv3d'
            if remote:con._check_source(type(layer),CONV)
            else:need(type(layer) is t.nn.Conv3d and not any(layer.padding),'unrecognized plain conv padding')
            need('forward' not in layer.__dict__,'pre-existing instance override');instances[name]=layer;cache[name]={}
            def replace(x,*,owner=layer,site=name,rmt=remote):
                key=role[0];need(key in ('first:0','last:0','first:1','last:1') and x.device==dev,'incorrect image pass or device');s=report.setdefault(key,{}).setdefault(site,accum());new=not s['calls'];
                if new:s['first_geometry']=[list(x.shape),list(owner.weight.shape),list(owner.stride)]
                # Spatial padding semantics are the original module's reflect or
                # temporal causal modes, not generic zero padding reconstruction.
                actual=owner._apply_padding(x) if rmt and any(owner.padding) else x
                return calc(t,actual,owner.weight,owner.bias,tuple(owner.stride),cache[site],_mm,auth,sample=new,stats=s)
            layer.forward=replace;handles.append(layer)
        need('quant_conv' in instances and any(k.endswith('conv_in') for k in instances) and any(k.endswith('conv_out') for k in instances),'missing trained encoder projections');yield set(instances)
    finally:
        for obj in reversed(handles):del obj.forward
        cache.clear()


def _conditioning():
    if __package__:from . import conditioning as con
    else:import conditioning as con
    return con


def publish(t,auth,rows,stages,sites,dev,pair_sink,report):
    need(set(rows)==set(stages)=={'first:0','last:0','first:1','last:1'} and sites,'incomplete pair runs')
    for key,y in rows.items():
        need(y.dtype==t.float32 and y.shape==(350,96) and y.device.type=='cpu' and bool(t.isfinite(y).all()) and set(stages[key])==sites and all(s['calls']>0 and s['samples']==3 and s['wide_mm']>0 for s in stages[key].values()),'incomplete actual site/row oracle')
    diffs={i:int((rows[i+':0'].contiguous().view(t.int32)!=rows[i+':1'].contiguous().view(t.int32)).sum()) for i in ('first','last')};report['repeat_different_fp32_words']=diffs;need(not any(diffs.values()),'nondeterministic pair');a,b=rows['first:0'],rows['last:0'];need(not t.equal(a,b),'distinct images yielded identical pair');a,b=a.to(dev).contiguous(),b.to(dev).contiguous();need(a.device==b.device==dev and auth(),'expired or wrong output device');report['published_pair_sha256']=hashlib.sha256(t.cat((a,b)).detach().cpu().contiguous().numpy()).hexdigest();report['sampled_pair_qualified']=True
    if pair_sink is not None:pair_sink(a,b)


def execute_pair(t,root,authorize,report,save,pair_sink=None):
    """Isolated fresh default-mode worker first; verified in-process NPU [350,96] x2.
    Pair-only: excludes text, condition noise, sigma table, denoiser and decoder.
    call before strict DiT precision changes or the native control will reject.
    """
    import run_i8_micro as c,pair_c50 as prev
    from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE as VAE
    con=_conditioning();root=Path(root);con._target(authorize);need(root==Path.cwd()==Path(__file__).resolve().parent and c.private_dir(root),'private worker required');dev=t.device('npu:0');need(t.npu.device_count()==1 and t.npu.get_device_name(0)=='Ascend910A' and t.npu.current_device()==0 and t.is_inference_mode_enabled() and not t.is_autocast_enabled('npu') and not t.npu.matmul.allow_hf32 and not t.npu.conv.allow_hf32 and t.npu.is_jit_compile_false() and not t.distributed.is_initialized(),'unadmitted math mode/device')
    for n,h in PINS.items():need(c.digest(c.read_small(root/n,1<<20,private=True))==h,'unverified source '+n)
    old=historical(c.read_small(prev.ROOT/'receipt.json',131072,private=True),os.environ);report['c50_raw_sha256']=C50;con._check_source(VAE,WRAPPER);report['phase']='native_c50_witness';report['native_witness']=prev.witness(t,dev);need(report['native_witness']==old['conv3d_witness'],'not C50 default native mode');report['phase']='replacement_witness';report['corrected_witness']=witnesses(t,dev,_mm,authorize);save('01-witness',dict(native=report['native_witness'],corrected=report['corrected_witness']))
    report['phase']='verify_actual_weights';comp=con.MODEL/'video_vae';ck=comp/'source/model.safetensors';need(con._sha(con._small(comp/'config.json',1<<20))==CFG,'bad VAE config');stamp=con._weight_stamp(ck,con.VAE_WEIGHT,authorize);report['verified_weight_sha256']=con.VAE_WEIGHT[1];model=VAE(str(comp),device=dev,load_device=t.device('cpu'),encode_only=True,trust_remote_code=True);rows={};role=[None];stages={};control={}
    try:
        need(not hasattr(model.model,'decoder') and con._stamp(ck.stat())==stamp and all(p.device.type=='cpu' and p.dtype==t.float32 for p in model.parameters()) and sum(p.nbytes for p in model.parameters())==721351552,'invalid genuine encoder');con._check_source(type(model.model.encoder),CNN);model.encoder_component.load_to_device();t.npu.synchronize();need(all(p.device==dev and p.dtype==t.float32 for p in model.parameters()),'wrong resident encoder dtype/device')
        report['phase']='native_pair_control';report['historical_control']={}
        for key in ('first','last'):
            need(authorize(),'expired native control')
            with con._rgb(key) as image:y=model.encode_image(image)
            digest=con._check_rows(t,key,y);control[key]=y;report['historical_control'][key]=dict(input_sha256=con.INPUT[key],original_words_sha256=digest)
        need(con._tensor_sha(t.cat((control['first'],control['last'])))==PAIR,'C50 baseline not reproduced');t.npu.reset_peak_memory_stats(0)
        with override(t,model.model,dev,authorize,role,stages) as sites:
            for idx in (0,1):
                for key in ('first','last'):
                    label=key+':'+str(idx);role[0]=label;report['phase']='actual_'+label;st=time.perf_counter();need(authorize(),'lease expired')
                    try:
                        with con._rgb(key) as image:y=model.encode_image(image)
                        t.npu.synchronize();need(y.device.type=='cpu' and y.shape==(350,96) and y.dtype==t.float32 and bool(t.isfinite(y).all()),'bad authentic wrapper output');rows[label]=y;report.setdefault('actual',{})[label]=dict(wall_s=time.perf_counter()-st,image_sha256=con.INPUT[key],output_sha256=con._tensor_sha(y),max_abs_change_from_narrowed=float((y-control[key]).abs().amax()),changed_f32_words_from_narrowed=int((y.contiguous().view(t.int32)!=control[key].contiguous().view(t.int32)).sum()))
                    finally:save('sites-'+key+'-'+str(idx),stages.get(label,{}))
        report['corrected_conv_sites']=len(sites);report['sampled_per_site_per_encode']=3;report['peak_reserved_bytes']=t.npu.max_memory_reserved(0);need(report['peak_reserved_bytes']<=12<<30 and con._stamp(ck.stat())==stamp,'VAE memory/weights changed')
    finally:model.encoder_component.offload_to_cpu();t.npu.synchronize()
    del model;gc.collect();t.npu.empty_cache();publish(t,authorize,rows,stages,sites,dev,pair_sink,report)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--diagnostic',action='store_true',required=True);parser.parse_args();import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'bad marker');c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode());signal.signal(signal.SIGTERM,c.stop_on_term);st=time.monotonic();r=dict(run_id=RUN,completed=False,phase='gate',runtime={},production_admitted=False,cuda_compared=False,full_clip=False,denoiser_forwards=0)
    def save(name,x):
        data=(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();need(len(data)<=131072,'receipt too large');c.write_new(ROOT/(name+'.json'),data)
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c96');need(auth(),'expired');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==GOMP,'invalid openmp');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['phase']='checked_runtime'
        def run(t,*_):execute_pair(t,ROOT,lambda:auth() is True and time.monotonic()-st<LIMIT,r,save)
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),run)
        need(auth() and r.get('sampled_pair_qualified') is True and r['runtime']['process_math_modes_restored'] and time.monotonic()-st<LIMIT,'incomplete pair or runtime restoration');r.update(completed=True,phase='actual_pair_repeat_complete',disposition='PASS_SAMPLED_VAE_PAIR_ONLY')
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:650],location=[f'{Path(fr.filename).name}:{fr.name}:{fr.lineno}' for fr in traceback.extract_tb(e.__traceback__)[-8:]],disposition='REJECT_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.monotonic()-st;save('receipt',r);return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
