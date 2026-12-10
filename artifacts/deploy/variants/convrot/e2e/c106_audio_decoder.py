"""C106: isolated *native* FP32 audio VAE only, on a synthetic stereo latent.

Not terminal denoising, FL2VA/HEVC/AAC/mux, a CUDA comparison, or an audible
quality claim. No waveform/hidden/weights leave the worker. Check both native
convolution families *before* constructing the model, independent full-tap
samples on real operators outside timing, and require exact raw stereo repeats.
The original wrapper performs its own mean/std unnormalization exactly once.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,math,os,signal,statistics,sys,time,traceback,warnings
from contextlib import ExitStack,contextmanager
from pathlib import Path
if __package__:from . import decode_av as av
else:import decode_av as av
RUN='e2e20261210c106';PARENT='e2e20261210c100';ROOT=Path('/home/h3-convrot-i8-'+RUN)
BUDGET,MARGIN=300,420;MANIFEST={'_lzma.py','run_i8_micro.py','round43_guard.py','round43_cases.py','decode_av.py','vae_decode_r124.py','component-identities-323.json','c106_audio_decoder.py'}
FULL_CANN='bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12';OMP='611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43';DEC_SRC='347ff6062bbb848d9244fe8f257c76b622b4a3bf9b3aa6008d48b27b69612053'
LATENT='ec0a7134be06ce9aab8d7e4c7d3323d6f62ba3d2c353ee5821375018521eced6'
WEIGHT='37dddc2f3e6d5d5139d823d5ea283bbf304dadcb885b1ccda818aa13dade5ea2';SHAPE=(2,32,178);PCM=(1,2,142400);LIMIT=20<<30;RESERVE=3<<30;ABS=2**-18;REL=2**-18

def need(ok,reason):
    if not ok:raise ValueError(reason)

def save(name,row):
    import run_i8_micro as c
    b=(json.dumps(row,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();need(len(b)<131072,'oversize diagnostic');c.write_new(ROOT/(name+'.json'),b)

def registration(cases):
    need(cases.CASES['c106'][:3]==('c106_audio_decoder',BUDGET,MARGIN) and cases.parent('c106')==PARENT and set(cases.files('c106'))==MANIFEST,'C106 requires its own C100-parent registration/complete audio-only manifest')

def private_caches(c):
    for key,name in (('HF_HOME','hf'),('HF_MODULES_CACHE','hf_modules')):
        path=ROOT/name;need(os.environ.get(key) in (None,str(path)),'foreign HF cache');path.mkdir(mode=0o700,exist_ok=False);need(c.private_dir(path),'untrusted private cache');os.environ[key]=str(path)
    need(not any(os.environ.get(k) for k in ('RANK','WORLD_SIZE','LOCAL_RANK','ASCEND_CUSTOM_OPP_PATH','ASCEND_VISIBLE_DEVICES','LD_PRELOAD')) and not any(k.startswith('MINIMAX_H3_VAE_DECODER_') or k=='VLLM_OMNI_VAE_LEGACY_TEMPORAL' for k in os.environ),'ambient rank or decoder overrides');need(sys.dont_write_bytecode,'no dynamic pycache allowed')

def verify_audio(auth):
    roles={k:v for k,v in av._role_objects(ROOT/'component-identities-323.json').items() if k.startswith('audio_vae/')};need(len(roles)==13 and roles['audio_vae/model.safetensors']==dict(algorithm='sha256',bytes=605429308,digest=WEIGHT),'original audio component identity');av._check_role_names(av.MODEL,roles);stamps={}
    for k,row in roles.items():
        av._permit(auth);n=row['bytes'];a=row['algorithm'];need((a=='sha256' if k.endswith('.safetensors') else a=='git_blob_sha1' and n<=1<<20),'unbounded or unexpected audio object');p=av.MODEL/k;h,s,_=av._digest_file(p,maximum=n,exact=n,git_blob=a=='git_blob_sha1',authorize=auth);need(h==row['digest'],'audio input identity mismatch: '+k);stamps[p]=s
    av._verify_stamps(stamps);return roles,stamps

def free(t):
    f,total=t.npu.mem_get_info(0);a=t.npu.memory_allocated(0);r=t.npu.memory_reserved(0);need(0<=a<=r<=LIMIT<=total and RESERVE<=f<=total and r+RESERVE<=LIMIT,'device memory guard');return dict(free=f,total=total,allocated=a,reserved=r,process_limit=LIMIT,reserve=RESERVE)

def witness(t,dev,transpose,role,grp=1):
    # Exact FP32 products/differences. 16384 is representable in binary16;
    # (1+2^-16) is not distinguishable from 1 after a narrowing cast.
    need(role in ('activation','weight','range','tiny')and grp in (1,2),'unknown cancellation control');cin=32;cout=32;n=17;kw=9 if transpose else 7;stride=5 if transpose else 1;pad=2 if transpose else 3;tap=pad
    x=t.zeros((2,cin,n),device=dev,dtype=t.float32);w=t.zeros(((cin,cout//grp,kw) if transpose else (cout,cin//grp,kw)),device=dev,dtype=t.float32)
    if role=='activation':a,b,aa,bb,want=1.+2**-16,1.,16384.,-16384.,.25
    elif role=='weight':a,b,aa,bb,want=16384.,-16384.,1.+2**-16,1.,.25
    elif role=='range':a,b,aa,bb,want=131072.,0.,1.,0.,131072.
    else:a,b,aa,bb,want=-(2**-32),0.,1.,0.,-(2**-32)
    for group in range(grp):
        i=group*(cin//grp);o=group*(cout//grp);x[:,i,:].fill_(a);x[:,i+1,:].fill_(b)
        if transpose:w[i,:,tap].fill_(aa);w[i+1,:,tap].fill_(bb)
        else:w[o:o+cout//grp,0,tap].fill_(aa);w[o:o+cout//grp,1,tap].fill_(bb)
    fn=t.nn.functional.conv_transpose1d if transpose else t.nn.functional.conv1d;y=fn(x,w,None,stride=stride,padding=pad,groups=grp);need(y.device==dev and y.dtype==t.float32,'wrong native conv output type');a0=y[:,:,::stride] if transpose else y;need(a0.shape==(2,cout,n),'witness output geometry');a0=a0.contiguous();a_cpu=a0.detach().cpu().numpy();import numpy as np
    finite=bool(np.isfinite(a_cpu).all());return dict(expected=want,checked_values=a0.numel(),finite=finite,observed_first=float(a_cpu[0,0,0]) if math.isfinite(float(a_cpu[0,0,0])) else None,wrong_values=int(np.count_nonzero(a_cpu!=want)),passed=finite and bool(np.all(a_cpu==want)))

def tree(t,x):
    z=x.flatten();n=z.numel();need(n>0 and z.dtype==t.float32,'empty or non-FP32 reference terms');p=(1<<(n-1).bit_length())-n
    if p:z=t.cat((z,z.new_zeros((p,))))
    while z.numel()>1:pair=z.reshape(-1,2);z=pair[:,0]+pair[:,1]
    return z[0]

def tap_indices(n,out_index,kernel,stride,padding,dilation,transpose):
    need(all(type(v) is int for v in (n,out_index,kernel,stride,padding,dilation)) and min(n,kernel,stride,dilation)>0 and min(out_index,padding)>=0,'bad 1D geometry');pairs=[]
    for j in range(kernel):
        if transpose:
            i=out_index+padding-j*dilation
            if i%stride:continue
            i//=stride
        else:i=out_index*stride-padding+j*dilation
        if 0<=i<n:pairs.append((i,j))
    return pairs

def sample_layer(t,layer,x,y,transpose):
    # For each selected true output sum every contributing original input
    # channel and tap (including groups, stride, padding and dilation). No
    # CPU matmul/conv. A separate tree association can change FP32 low bits.
    w=layer.weight;bias=layer.bias;dev=x.device
    need(x.ndim==y.ndim==w.ndim==3 and all(z.device==dev and z.dtype==t.float32 for z in (w,y)) and x.dtype==t.float32 and layer.padding_mode=='zeros' and (bias is None or bias.dtype==t.float32 and bias.device==dev),'non-original FP32 convolution');cin=x.shape[1];cout=y.shape[1];cpg=cin//layer.groups;opg=cout//layer.groups;kw=w.shape[2];need((w.shape[:2]==(cin,opg) if transpose else w.shape[:2]==(cout,cpg)) and x.shape[0]==y.shape[0]==2,'bad convolution layout');vals=[]
    for b,o,ti in ((0,0,0),(1,cout//2,y.shape[2]//2),(0,cout-1,y.shape[2]-1),(1,0,1),(0,0,y.shape[2]//3),(1,cout-1,y.shape[2]-2)):
        i0=o//opg*cpg;terms=[]
        for src,j in tap_indices(x.shape[2],ti,kw,*[int(z[0]) for z in (layer.stride,layer.padding,layer.dilation)],transpose):
            weight=w[i0:i0+cpg,o%opg,j] if transpose else w[o,:,j];terms.append(x[b,i0:i0+cpg,src]*weight)
        val=tree(t,t.cat(terms)) if terms else x.new_zeros(());val=val+bias[o] if bias is not None else val;vals.append((b,o,ti,val,y[b,o,ti],sum(z.numel() for z in terms)))
    want=t.stack([z[3] for z in vals]);obs=t.stack([z[4] for z in vals]);need(bool(want.isfinite().all()) and bool(obs.isfinite().all()),'nonfinite sampled real conv');dr=(obs-want).abs();bad=dr>ABS+REL*want.abs();return dict(kind='ConvTranspose1d' if transpose else 'Conv1d',input_shape=list(x.shape),weight_shape=list(w.shape),output_shape=list(y.shape),groups=layer.groups,stride=list(layer.stride),dilation=list(layer.dilation),padding=list(layer.padding),max_abs=float(dr.max().item()),abs_tol=ABS,rel_tol=REL,violations=int(bad.sum().item()),anchors=[[z[0],z[1],z[2],z[5]] for z in vals])

def fixture(t,device):
    # Bounded dyadic FP32, two distinct channels with timewise and bandwise
    # variation, generated entirely on target device. Not a denoiser result.
    b=t.arange(32,device=device,dtype=t.float32)[:,None];i=t.arange(178,device=device,dtype=t.float32)[None,:];left=(((19*i+13*b)%251)-125)*2**-9;right=(((7*i+39*b+53)%223)-111)*2**-8;return t.stack((left,right)).contiguous()

def digest(t,x):return hashlib.sha256(x.detach().contiguous().cpu().numpy()).hexdigest()

def pcm_summary(t,pcm,dev):
    import numpy as np
    need(tuple(pcm.shape)==PCM and pcm.device==dev and pcm.dtype==t.float32 and pcm.is_contiguous(),'expected original native [1,2,142400] FP32 on card 0');a=pcm.detach().cpu().numpy();need(np.isfinite(a).all() and float(a.min())>=-1. and float(a.max())<=1.,'nonfinite or out-of-range PCM (no clipping after decode)');rows=[]
    for y in a[0]:
        rms=math.sqrt(float(np.mean(np.square(y,dtype=np.float64))));n=int(np.count_nonzero(y));need(n>av.SAMPLES//20 and rms>1e-6 and float(y.max())-float(y.min())>1e-6,'missing, constant or silent diagnostic channel');rows.append(dict(sha256=hashlib.sha256(y).hexdigest(),nonzero_samples=n,min=float(y.min()),max=float(y.max()),rms=rms,exactly_clipped_samples=int(np.count_nonzero(abs(y)==1.))))
    need(rows[0]['sha256']!=rows[1]['sha256'] and float(np.max(np.abs(a[0,0]-a[0,1])))>1e-6,'copied/equal stereo channels');return dict(sha256=hashlib.sha256(a).hexdigest(),shape=list(PCM),dtype='float32',sample_rate=32000,samples_per_channel=142400,channels=rows,native_seconds=4.45)

@contextmanager
def audit(t,model,auth,r):
    # Monitor entire native call for CPU model operations, non-FP32 ops and
    # device-only decoding (CPU arrays <=32 elements are wrapper mean/std
    # constants staged to NPU, not model computation). No dispatch rewrites.
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves
    dev=t.device('npu:0');counts={'conv':0,'transpose':0,'total_ops':0,'small_host_constant_ops':0};r['audit_dispatch']=counts;r['real_sites']={};actual={}
    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            kwargs=kwargs or {};ins=[x for x in tree_leaves((args,kwargs)) if isinstance(x,t.Tensor)];o=func(*args,**kwargs);outs=[x for x in tree_leaves(o) if isinstance(x,t.Tensor)];counts['total_ops']+=1
            for x in (*ins,*outs):
                if x.is_floating_point():need(x.dtype==t.float32 and (x.device==dev or (x.device.type=='cpu' and x.numel()<=32 and str(func) in ('aten.lift_fresh.default','aten._to_copy.default','aten.detach.default'))),'CPU/non-FP32 tensor in native decoder: '+str(func))
            if any(x.device.type=='cpu' for x in (*ins,*outs)):counts['small_host_constant_ops']+=1
            return o
    names=('dec_in_proj','decoder.conv_pre','decoder.ups.0.0','decoder.ups.3.0','decoder.ups.6.0','decoder.resblocks.0.convs1.0','decoder.resblocks.20.convs2.2','decoder.conv_post');mapping=dict(model.model.named_modules());need(all(k in mapping for k in names),'real topology does not contain selected release convolutions')
    with ExitStack() as hooks:
        for name,layer in mapping.items():
            tr=isinstance(layer,t.nn.ConvTranspose1d)
            if not tr and not isinstance(layer,t.nn.Conv1d):continue
            def hook(m,args,res,*,n=name,tr=tr):
                av._permit(auth);x=args[0];need(x.device==res.device==dev and x.dtype==res.dtype==t.float32,'conv not native FP32 NPU');counts['transpose' if tr else 'conv']+=1;actual[n]=actual.get(n,0)+1
                if n in names:
                    # Reference uses only independent elementwise NPU ops. Do
                    # not count its readbacks as an original CPU routing event.
                    from torch.utils._python_dispatch import _pop_mode_temporarily
                    with _pop_mode_temporarily():d=sample_layer(t,m,x,res,tr)
                    r['real_sites'][n]=d;need(d['violations']==0,'independent complete FP32 convolution mismatch: '+n)
            h=layer.register_forward_hook(hook);hooks.callback(h.remove)
        with Observe():yield
    need(set(r['real_sites'])==set(names) and counts['transpose']==7 and counts['conv']>=125 and all(v==1 for v in actual.values()),'incomplete original module coverage')

def measure(t,npu,auth,r):
    av._permit(auth);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});r['acl_precision_mode_observed']=av._runtime(t,npu);dev=t.device('npu:0');r['memory_before']=free(t);r['phase']='verify_audio_release';st=time.monotonic();roles,stamps=verify_audio(auth);r.update(verified_audio_objects=len(roles),verification_s=time.monotonic()-st,weight_sha256=WEIGHT,wrapper_sha256=av.WRAPPER_SHA,role_manifest_sha256=av.ROLE_MANIFEST_SHA);r['phase']='native_fp32_witness';w=r['native_controls']={}
    for tag,tr in [('conv1d',False),('conv_transpose1d',True)]:
        w[tag]={}
        for groups in (1,2):
            for role in ('activation','weight','range','tiny'):
                name='groups%d_%s'%(groups,role)
                try:w[tag][name]=witness(t,dev,tr,role,groups)
                except Exception as e:w[tag][name]=dict(passed=False,error_type=type(e).__name__,error=str(e)[:270])
    save('01-native-controls',w);need(not any('error' in z for section in w.values() for z in section.values()),'native control execution incomplete; no model decode attempted');need(all(w[k][role]['passed'] is True for k in w for role in w[k]),'native FP32 Conv1d/ConvTranspose1d precision gate rejected; no model decode attempted');r['phase']='load_original_decode_only';start=time.monotonic();wrapper=av._private_wrapper(ROOT);model=wrapper.MiniMaxH3AudioVAE(str(av.MODEL/'audio_vae'),device=dev,load_device=t.device('cpu'),encode_only=False,decode_only=True,trust_remote_code=True).eval();r['cpu_checkpoint_load_s']=time.monotonic()-start;r['loaded_parameter_bytes']=av._fp32_modules(t,model,t.device('cpu'));av._loaded_bundle(model,'audio_vae',roles,ROOT);av._verify_stamps(stamps);need(model.decode_only and not model.encode_only and not hasattr(model.model,'encoder') and model.sample_rate==32000 and model.config_dict['latent_channels']==32 and tuple(model.model.decoder.h.upsample_rates)==(5,5,2,2,2,2,2) and not model.model.decoder.use_tanh_at_final,'wrong original BigVGAN contract');r['weight_loaded']=True;av._permit(auth);r['phase']='stage_fp32'
    try:
        begin=time.monotonic();model.load_to_device();t.npu.synchronize();r['weight_stage_s']=time.monotonic()-begin;need(av._fp32_modules(t,model,dev)==r['loaded_parameter_bytes'],'different FP32 staging');r['memory_after_stage']=free(t);latent=fixture(t,dev);need(tuple(latent.shape)==SHAPE and latent.dtype==t.float32 and latent.is_contiguous(),'fixture shape mismatch');r['latent_sha256']=digest(t,latent);need(r['latent_sha256']==LATENT,'synthetic stereo fixture changed');r['phase']='first_native_decode';av._permit(auth);t.npu.synchronize();begin=time.perf_counter_ns();cold=model.decode_latent(latent);t.npu.synchronize();r['first_native_decode_ns']=time.perf_counter_ns()-begin;orig=pcm_summary(t,cold,dev);del cold;r['original_pcm']=orig;r['phase']='audited_decode';av._permit(auth);begin=time.monotonic()
        with audit(t,model,auth,r):first=model.decode_latent(latent)
        t.npu.synchronize();r['decode_with_layer_audits_s']=time.monotonic()-begin;need(pcm_summary(t,first,dev)==orig,'audited and untouched cold PCM differ');del first;save('02-audited-native',dict(pcm=orig,sites=r['real_sites']));r['phase']='warm_repeats';samples=r['warm']=[]
        for _ in range(3):
            av._permit(auth);need(not t.is_autocast_enabled('npu') and not t.npu.conv.allow_hf32,'native precision mode changed');t.npu.synchronize();start=time.perf_counter_ns();y=model.decode_latent(latent);t.npu.synchronize();elapsed=time.perf_counter_ns()-start;proof=pcm_summary(t,y,dev);need(proof==orig and digest(t,latent)==r['latent_sha256'],'nonrepeat PCM or mutated input');samples.append(dict(wall_ns=elapsed,pcm_sha256=proof['sha256']));del y
        r['phase']='swap_stereo_control';sw=latent.flip((0,)).contiguous();av._permit(auth);y=model.decode_latent(sw);t.npu.synchronize();swap=pcm_summary(t,y,dev);need([z['sha256'] for z in swap['channels']]==[z['sha256'] for z in reversed(orig['channels'])],'native stereo rows not independent/equivariant');del y;r['swapped_pcm']=swap;r['warm_median_s']=statistics.median(s['wall_ns'] for s in samples)/1e9;r['memory_after']=free(t);r['peak_allocated']=t.npu.max_memory_allocated(0);r['peak_reserved']=t.npu.max_memory_reserved(0);need(r['peak_reserved']<=LIMIT and av._fp32_modules(t,model,dev)==r['loaded_parameter_bytes'],'native peak or dtype guard');av._verify_stamps(stamps)
    finally:
        model.offload_to_cpu();t.npu.synchronize();r['offloaded']=av._fp32_modules(t,model,t.device('cpu'))==r['loaded_parameter_bytes']
    need(auth() and r['offloaded'],'late decode cleanup');r.update(completed=True,phase='native_audio_diagnostic_complete',disposition='QUALIFIED_AUDIO_FIXTURE_ONLY')

def main():
    import round43_cases as cases,round43_guard as guard,run_i8_micro as c
    pp=argparse.ArgumentParser(description=__doc__);pp.add_argument('--diagnostic',action='store_true',required=True);pp.parse_args();c.check_private_runtime_root(ROOT,__file__);registration(cases);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode());signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,completed=False,phase='gate',full_clip=False,terminal_sampler_output=False,cuda_compared=False,original_model_math_on_host=False,weight_loaded=False,synthetic_latent_shape=SHAPE,expected_pcm=PCM,scope='Isolated native normalized stereo synthetic latent; not a terminal generated audio track or matched quality/performance. FP32 controls must pass before decoding.');start=time.monotonic()
    try:
        auth=guard.verified(ROOT,'c106');need(auth() and guard.CANN==FULL_CANN and c.digest(c.read_small((c.SDK/'set_env.sh').resolve(),131072))==FULL_CANN,'CANN provenance');need(Path(av.__file__).resolve()==ROOT/'decode_av.py' and c.digest(c.read_small(ROOT/'decode_av.py',131072,private=True))==DEC_SRC and c.digest(c.read_small(ROOT/'vae_decode_r124.py',131072,private=True))==av.WRAPPER_SHA,'wrong private wrapper or helpers');private_caches(c);need(all(av._private_root(os.environ[k]).is_relative_to(ROOT) for k in ('HF_HOME','TMPDIR','ASCEND_CACHE_PATH','ASCEND_WORK_PATH')) and all(not os.environ.get(k) or av._private_root(os.environ[k]).is_relative_to(ROOT) for k in ('HF_MODULES_CACHE','HF_HUB_CACHE','TRANSFORMERS_CACHE')),'cache escaped worker');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==OMP,'OMP identity');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={}
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,auth,r))
        need(r['runtime']['process_math_modes_restored'] and auth(),'runtime restoration')
    except Exception as e:r.update(completed=False,phase_at_failure=r['phase'],disposition='REJECT_NATIVE_PRECISION' if r['phase']=='native_fp32_witness' and str(e).startswith('native FP32 Conv1d/ConvTranspose1d precision gate rejected') else 'UNRESOLVED_OR_REJECTED',error_type=type(e).__name__,error=str(e)[:500]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_wall_s']=time.monotonic()-start;save('receipt',r);return int(not r['completed'])
if __name__=='__main__':sys.exit(main())
