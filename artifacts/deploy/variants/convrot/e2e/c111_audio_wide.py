"""C111 – single-card repair of original R124 audio decoder convolutions.

Production callback only accepts FP32 on the physical NPU. Reuses C96's exact
signed normal-Half transport and C102's <=256-K FP32-output cube tree. For
one-channel FIRs all taps are summed explicitly by a fixed device FP32 tree.
Both convolutions gather a bounded window: transposed conv inserts exact zero
between input samples and reverses the logical tap ordering; no atomic sums.
No replacement of the wrapper, weights, weight-norm, Snake, padding or clamp.
No audio bytes published. This is NOT terminal sampler audio or CUDA parity.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,math,os,signal,statistics,sys,time,traceback,warnings
from contextlib import contextmanager,ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
if __package__:from . import c106_audio_decoder as base,c102_deterministic_pair as fixed
else:import c106_audio_decoder as base,c102_deterministic_pair as fixed
av,limb,need=base.av,fixed.old,base.need
RUN='e2e20261210c111';PARENT='e2e20261210c109';ROOT=Path('/home/h3-convrot-i8-'+RUN);LIMIT,MARGIN=900,1040;K=256;CAP=1<<20
P106='9870130fdd4fb8dcb879e9d497f752b22279b7232f20f69656efdef3a1fd88ce';SRC={'c106_audio_decoder.py':'f3a7e946b8c03b05d021fe6eee93d1a77785f1e55819ba3def59baabade4fbec','c96_real_input.py':'9d8b25d0f8b50845853f4916e1dc3e3bc97d22e6a06c5936a5833c1d7e6f4f99','c102_deterministic_pair.py':'d9c525c64a54bced1b8344dd6c942ace1f01539ff1a1cc2f150b86abbde58ac9','decode_av.py':base.DEC_SRC,'vae_decode_r124.py':av.WRAPPER_SHA,'component-identities-323.json':av.ROLE_MANIFEST_SHA}

def save(c,tag,data):
    b=(json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();need(len(b)<131072,'oversize C111 receipt');c.write_new(ROOT/(tag+'.json'),b)

def prior(b):
    need(hashlib.sha256(b).hexdigest()==P106,'C106 receipt changed');r=json.loads(b);need(r['run_id']==base.RUN and r['phase']=='native_fp32_witness' and r['completed'] is False and not r['weight_loaded'] and r['verified_audio_objects']==13 and r['weight_sha256']==base.WEIGHT and r['wrapper_sha256']==av.WRAPPER_SHA and r['role_manifest_sha256']==av.ROLE_MANIFEST_SHA and r['runtime']['process_math_modes_restored'] and r['runtime']['device_scope']=='Ascend910A/physical0','wrong C106 lineage');w=r['native_controls'];need(set(w)=={'conv1d','conv_transpose1d'} and all(len(cols)==8 and all(z['passed'] is False for z in cols.values()) for cols in w.values()) and w['conv1d']['groups1_activation']['error_type']=='RuntimeError','not original C106 numerical/dispatch rejection');return {'receipt':P106,'errors':sum('error' in z for cols in w.values() for z in cols.values()),'returned_wrong':sum(z.get('wrong_values',0)>0 for cols in w.values() for z in cols.values())}

def release(auth):
    rows={k:z for k,z in av._role_objects(ROOT/'component-identities-323.json').items() if k.startswith('audio_vae/')};av._check_role_names(av.MODEL,rows);need(len(rows)==13 and rows['audio_vae/model.safetensors']==dict(algorithm='sha256',bytes=605429308,digest=base.WEIGHT),'original audio payload');stamps={}
    for name,z in rows.items():
        av._permit(auth);p=av.MODEL/name;n=z['bytes'];h,s,_=av._digest_file(p,maximum=n,exact=n,git_blob=z['algorithm']=='git_blob_sha1',authorize=auth);need(h==z['digest'],'changed release member: '+name);stamps[p]=s
    av._verify_stamps(stamps);return rows,stamps

def one(v):
    if isinstance(v,(list,tuple)):
        need(len(v)==1,'not a 1D convolution');v=v[0]
    need(type(v) is int,'nonintegral 1D geometry');return v

def geometry(x,w,bias,s,p,d,tr,op,g):
    s,p,d,op=map(one,(s,p,d,op));need(x.ndim==w.ndim==3 and type(g) is int and g>0 and min(s,d)>0 and p>=0 and 0<=op<max(s,d) and (tr or not op),'unsupported convolution extent');b,ci,n=x.shape;kw=w.shape[2];co=w.shape[1]*g if tr else w.shape[0];cpg=ci//g;opg=co//g
    need(min(b,ci,n,kw,co)>0 and ci%g==co%g==0 and (tuple(w.shape[:2])==(ci,opg) if tr else tuple(w.shape[:2])==(co,cpg)) and (bias is None or tuple(bias.shape)==(co,)),'invalid native weight layout');m=((n-1)*s-2*p+d*(kw-1)+op+1) if tr else ((n+2*p-d*(kw-1)-1)//s+1);need(0<m<=600000 and b<=2,'unsupported audio output');return s,p,d,op,b,ci,co,cpg,opg,n,kw,m

def windows(t,z,s,p,d,kw,m,tr,op):
    # z=[batch,channels,time]. W(j) reads z[o + padding - j*d]
    # on the zero-inserted grid for transpose. Clamp by zero extension; support
    # negative transpose padding via crop, not a sign-dependent approximation.
    if tr:
        if s!=1:
            inter=z.new_zeros((*z.shape[:2],(z.shape[2]-1)*s+1));inter[:,:,::s].copy_(z);z=inter
        left=d*(kw-1)-p;right=left+op;z=z[:,:,max(0,-left):z.shape[2]-max(0,-right)];pad=(max(0,left),max(0,right));stride=1
    else:pad=(p,p);stride=s
    if any(pad):z=t.nn.functional.pad(z,pad)
    a=z.unfold(2,d*(kw-1)+1,stride)[...,::d];need(a.shape[2:]==(m,kw),'incorrect gather window length');return a

def projection(t,x,w,bias,s,p,d,tr,op,groups,*,dev,cube,auth,stats):
    need(x.dtype==w.dtype==t.float32 and x.device==w.device==dev and (bias is None or bias.device==dev and bias.dtype==t.float32),'invalid FP32 target operands');s,p,d,op,b,ci,co,cpg,opg,n,kw,m=geometry(x,w,bias,s,p,d,tr,op,groups);need(all(bool(z.isfinite().all()) for z in (x,w) if z is not None) and (bias is None or bool(bias.isfinite().all())),'nonfinite original convolution input');needs= b*(n*s*ci if tr else n*ci);need(needs<=64<<20 and b*co*m<=64<<20,'unbounded convolution activation extent');out=x.new_empty(b,co,m);isfir=(groups==ci==co and cpg==opg==1);stats.update(kind='fir_fp32_tree' if isfir else 'signed_limb_wide_cube',contractions=0,max_actual_k=0,panels=0)
    if isfir:
        a=windows(t,x,s,p,d,kw,m,tr,op);wc=w[:,0,:];step=max(1,CAP//(b*ci*kw))
        for lo in range(0,m,step):
            need(auth(),'deadline in FIR');hi=min(m,lo+step);nodes=[]
            for j in range(kw):limb.push(nodes,a[:,:,lo:hi,j]*wc[:,kw-1-j if tr else j].view(1,ci,1))
            z=limb.finish(nodes);out[:,:,lo:hi].copy_(z if bias is None else z+bias.view(1,ci,1));stats['panels']+=1
    else:
        inp=limb.split(t,x);xx=[(windows(t,z,s,p,d,kw,m,tr,op),e) for z,e in inp];step=max(1,min(8192,CAP//(b*max(kw*cpg,opg))));need(b*kw*cpg<=CAP,'audio panel K exceeds cap')
        for g in range(groups):
            ci0=g*cpg;co0=g*opg;ww=(w[ci0:ci0+cpg].permute(1,0,2).flip((2,)) if tr else w[co0:co0+opg]);weights=limb.split(t,ww.reshape(opg,cpg*kw).contiguous());bb=None if bias is None else bias[co0:co0+opg]
            def wide(tt,a,wm):
                need(auth() and 0<a.shape[1]==wm.shape[0]<=K,'expired/unbounded K panel');stats['max_actual_k']=max(stats['max_actual_k'],a.shape[1]);stats['contractions']+=1
                # Some CANN wide cube geometries require 16-aligned edge sizes.
                # Padding only occurs in the transport; trim to the true outputs.
                mr,kr=a.shape;nr=wm.shape[1];pa=(-mr)%16;pk=(-kr)%16;pn=(-nr)%16
                if pa or pk:a=tt.nn.functional.pad(a,(0,pk,0,pa))
                if pk or pn:wm=tt.nn.functional.pad(wm,(0,pn,0,pk)).T.contiguous().T
                y=cube(tt,a,wm);need(y.dtype==tt.float32 and y.device==dev and tuple(y.shape)==(mr+pa,nr+pn),'not a wide FP32 output');return y[:mr,:nr]
            for lo in range(0,m,step):
                need(auth(),'deadline inside projection');hi=min(m,lo+step);length=hi-lo;nodes=[]
                for a,ea in xx:
                    xm=a[:,ci0:ci0+cpg,lo:hi].permute(0,2,1,3).reshape(b*length,cpg*kw).contiguous()
                    for w16,ew in weights:
                        e=ea+ew;need(-126<=e<=126,'unsafe limb rescale');z=fixed.contract(t,xm,w16.T,wide);limb.push(nodes,z if e==0 else z*(2.**e))
                v=limb.finish(nodes);v=x.new_zeros((b*length,opg)) if v is None else v
                if bb is not None:v=v+bb
                out[:,co0:co0+opg,lo:hi].copy_(v.reshape(b,length,opg).transpose(1,2));stats['panels']+=1
    need(bool(out.isfinite().all()),'nonfinite corrected convolution');return out

def check_controls(t,dev,cube,auth,r):
    # Run the *unchanged* C106 stimulus/gold but pass no native callable: the
    # only function reachable through its functional namespace is projection.
    class TorchProxy:
        def __getattr__(self,k):return getattr(t,k)
    proxy=TorchProxy();rows=r['candidate_controls']={}
    for tr,tag in [(False,'conv1d'),(True,'conv_transpose1d')]:
        def run(x,w,bias,*,stride,padding,groups):return projection(t,x,w,bias,stride,padding,1,tr,0,groups,dev=dev,cube=cube,auth=auth,stats={})
        proxy.nn=NS(functional=NS(**{tag:run}));rows[tag]={}
        for groups in (1,2):
            for role in ('activation','weight','range','tiny'):
                need(auth(),'control deadline');key='groups%d_%s'%(groups,role);z=base.witness(proxy,dev,tr,role,groups);rows[tag][key]=z;need(z['passed'] and z['checked_values']==1088,'repaired control rejected: '+tag+' '+key)

def conv_args(func,args,kwargs):
    name=str(func);root=name.split('.')[1] if name.startswith('aten.') else '';args=list(args);kwargs=dict(kwargs);fields=[p.name for p in func._schema.arguments];need(len(args)<=len(fields) and not set(fields[:len(args)]).intersection(kwargs),'duplicate dispatcher arguments');data=dict(zip(fields,args));data.update(kwargs);v=lambda key,default=None:data.get(key,default)
    if root in ('convolution','_convolution'):return (v('input'),v('weight'),v('bias'),v('stride'),v('padding'),v('dilation'),v('transposed'),v('output_padding'),v('groups'))
    if root in ('conv1d','conv_transpose1d'):return (v('input'),v('weight'),v('bias'),v('stride',1),v('padding',0),v('dilation',1),root=='conv_transpose1d',v('output_padding',0),v('groups',1))
    return None

@contextmanager
def routing(t,model,dev,cube,auth,r,tag,writer,audit):
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves
    scope=[];counts={};trace=[];ledger={'conv':0,'transpose':0,'depthwise':0,'cube_calls':0,'oracle_words':0,'model_ops':0};r.update(ledger=ledger,last_completed=None,active=None);first=(tag=='cold_audited');known_module_calls=set()
    class Route(TorchDispatchMode):
        def __torch_dispatch__(self,fun,types,args=(),kwargs=None):
            name=str(fun);mod=scope[-1] if scope else '<wrapper>';kwargs=kwargs or {};r['current_module']=mod;r['current_op']=name;ledger['model_ops']+=1
            if 'conv' in name.lower():
                cm=conv_args(fun,args,kwargs);need(cm is not None,'unrouted convolution rejected before enqueue: '+name);x,w,bb,s,p,d,tr,op,g=cm;idx=len(trace);site=mod+':'+str(counts.get(mod,0));counts[mod]=counts.get(mod,0)+1;geom=dict(index=idx,module=mod,site=site,op=name,transpose=bool(tr),groups=g,x=list(x.shape),w=list(w.shape),stride=one(s),padding=one(p),dilation=one(d),output_padding=one(op));r['active']=geom
                need(idx<640 and type(tr) is bool and auth(),'unbounded/expired real decoder');
                if first:writer('site-%03d-start'%idx,geom)
                stats={};y=projection(t,*cm,dev=dev,cube=cube,auth=auth,stats=stats);kind='transpose' if tr else 'conv';ledger[kind]+=1;ledger['depthwise']+=int(stats['kind']=='fir_fp32_tree');ledger['cube_calls']+=stats['contractions'];stamp=dict(geom,output_shape=list(y.shape),arithmetic=stats)
                if audit:
                    proxy=NS(weight=w,bias=bb,groups=g,stride=(one(s),),padding=(one(p),),dilation=(one(d),),padding_mode='zeros');z=base.sample_layer(t,proxy,x,y,tr);stamp['proof']=z;r['active']=stamp;need(z['violations']==0,'complete FP32 receptive field mismatch at '+site);ledger['oracle_words']+=len(z['anchors']);writer('site-%03d-checked'%idx,stamp)
                trace.append((site,tuple(x.shape),tuple(y.shape),bool(tr),g));r['active']=None;r['last_completed']=stamp
                if mod in selected:known_module_calls.add(mod)
                return y
            ins=[u for u in tree_leaves((args,kwargs)) if isinstance(u,t.Tensor)]
            def check(xs):
                for u in xs:
                    if u.is_floating_point():need(u.dtype==t.float32 and (u.device==dev or (u.device.type=='cpu' and u.numel()<=32 and name in ('aten.lift_fresh.default','aten._to_copy.default','aten.detach.default'))),'non-FP32/device compute at '+mod+' '+name)
            check(ins);need(name!='aten._to_copy.default' or str(kwargs.get('device',''))!='cpu','forbidden model transfer to CPU');o=fun(*args,**kwargs);check([u for u in tree_leaves(o) if isinstance(u,t.Tensor)]);return o
    selected={name for name,m in model.model.named_modules() if isinstance(m,(t.nn.Conv1d,t.nn.ConvTranspose1d)) and (name=='dec_in_proj' or name.startswith('decoder.'))};need(len(selected)==136,'unexpected real original trained-convolution inventory')
    with ExitStack() as hs:
        def mark(n):
            def enter(m,args):scope.append(n)
            def exit(m,args,y):need(scope and scope[-1]==n,'module stack mismatch');scope.pop()
            return enter,exit
        for n,m in model.model.named_modules():
            enter,exit=mark(n);hs.callback(m.register_forward_pre_hook(enter).remove);hs.callback(m.register_forward_hook(exit).remove)
        with Route():yield
    need(not scope and known_module_calls==selected and ledger['transpose']>=7 and ledger['depthwise']>=2 and ledger['cube_calls']>0 and (not audit or ledger['oracle_words']==len(trace)*6),'not the complete original graph including FIRs');r['conv_trace_sha256']=hashlib.sha256(json.dumps(trace,separators=(',',':')).encode()).hexdigest();r['trained_sites']=len(selected);r['operations']=len(trace)

def measure(t,npu,auth,r,c,deadline):
    t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});dev=t.device('npu:0');r['effective_mode']=av._runtime(t,npu);r['hbm_before']=base.free(t);writer=lambda tag,v:save(c,tag,v)
    def permit():return auth() is True and time.monotonic()<deadline-55
    av._permit(permit);r['phase']='verify_release';roles,stamps=release(permit);r['phase']='corrected_controls';check_controls(t,dev,limb._mm,permit,r);writer('01-corrected-controls',r['candidate_controls']);r['phase']='load_original';wrapper=av._private_wrapper(ROOT);st=time.monotonic();model=wrapper.MiniMaxH3AudioVAE(str(av.MODEL/'audio_vae'),device=dev,load_device=t.device('cpu'),encode_only=False,decode_only=True,trust_remote_code=True).eval();r['cpu_read_s']=time.monotonic()-st;mods=av._loaded_bundle(model,'audio_vae',roles,ROOT);av._verify_stamps(stamps);nbytes=av._fp32_modules(t,model,t.device('cpu'));need(model.decode_only and not model.encode_only and not hasattr(model.model,'encoder') and model.sample_rate==32000 and model.config_dict['latent_channels']==32 and tuple(model.model.decoder.h.upsample_rates)==(5,5,2,2,2,2,2) and not model.model.decoder.use_tanh_at_final,'unexpected decoder');r['phase']='stage_fp32_weights';r['real_passes']={}
    try:
        model.load_to_device();t.npu.synchronize();need(nbytes==av._fp32_modules(t,model,dev),'changed resident FP32 weight bytes');r['hbm_after_stage']=base.free(t);latent=base.fixture(t,dev);need(base.digest(t,latent)==base.LATENT,'wrong normalized fixture');ref=None;topology=None;elapsed=[]
        for tag in ('cold_audited','warm_1','warm_2','warm_3','swapped'):
            r['phase']=tag;row=r['real_passes'][tag]={};av._permit(permit);v=latent.flip((0,)).contiguous() if tag=='swapped' else latent;beg=time.monotonic();t.npu.synchronize()
            with routing(t,model,dev,limb._mm,permit,row,tag,writer,audit=tag=='cold_audited'):y=model.decode_latent(v);t.npu.synchronize()
            sec=time.monotonic()-beg;row['wall_s']=sec;row['pcm']=base.pcm_summary(t,y,dev);del y;need(base.digest(t,latent)==base.LATENT and av._fp32_modules(t,model,dev)==nbytes,'latent/FP32 storage changed');proof=row['pcm'];r['actual_full_returns']+=1
            if ref is None:ref=proof;topology=row['conv_trace_sha256']
            need(row['conv_trace_sha256']==topology,'different real graph on repeat')
            if tag=='swapped':need([z['sha256'] for z in proof['channels']]==[z['sha256'] for z in reversed(ref['channels'])],'stereo swap not bit-exact')
            else:need(proof==ref,'nonrepeat full FP32 PCM')
            if tag.startswith('warm_'):elapsed.append(sec)
            row['peak_reserved']=t.npu.max_memory_reserved(0);need(row['peak_reserved']<=base.LIMIT,'audio memory limit');writer('pass-'+tag,row)
        need(r['actual_full_returns']==5 and len(elapsed)==3,'missing real decode');r.update(warm_median_s=statistics.median(elapsed),warm_samples_s=elapsed)
    finally:model.offload_to_cpu();t.npu.synchronize();r['offloaded']=av._fp32_modules(t,model,t.device('cpu'))==nbytes
    av._verify_stamps(stamps);need(r['offloaded'] and auth(),'weights/lease changed at teardown');r.update(completed=True,phase='qualified_corrected_full_audio_fixture',disposition='KEEP_SYNTHETIC_AUDIO_COMPONENT_ONLY')

def main():
    import round43_cases as cases,round43_guard as guard,run_i8_micro as c
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--diagnostic',required=True,action='store_true');ap.parse_args();c.check_private_runtime_root(ROOT,__file__);need(cases.CASES['c111'][:3]==('c111_audio_wide',LIMIT,MARGIN) and cases.parent('c111')==PARENT and set(cases.files('c111'))==base.MANIFEST|{'c96_real_input.py','c102_deterministic_pair.py','c111_audio_wide.py'},'incomplete C109 lease or manifest');need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',json.dumps({'pid':os.getpid(),'run_id':RUN}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);start=time.monotonic();r=dict(run_id=RUN,parent=PARENT,phase='historical_gate',completed=False,actual_full_returns=0,full_clip=False,terminal_latents=False,model_math_on_cpu=False,native_conv_calls=0,compiled_new_object=False,scope='Correct both real convolution families in original stereo synthesis on fixed nonterminal [2,32,178] synthetic diagnostic. No video, denoiser, resampling or media.')
    try:
        auth=guard.verified(ROOT,'c111');need(auth() and guard.CANN==base.FULL_CANN and all(c.digest(c.read_small(ROOT/n,131072,private=True))==h for n,h in SRC.items()),'source drift');r['prior']=prior(c.read_generated(base.ROOT/'receipt.json',131072,root=base.ROOT));r['source_pins']=SRC;r['weight_sha256']=base.WEIGHT;r['synthetic_latent_sha256']=base.LATENT
        for k,n in [('HF_HOME','hf'),('HF_MODULES_CACHE','hf_modules')]:
            p=ROOT/n;need(os.getenv(k) in (None,str(p)),'shared cache');p.mkdir(mode=0o700);need(c.private_dir(p),'nonprivate cache');os.environ[k]=str(p)
        need(all(not os.getenv(k) or av._private_root(os.environ[k]).is_relative_to(ROOT) for k in ('HF_HUB_CACHE','TRANSFORMERS_CACHE')) and not any(k.startswith('MINIMAX_H3_VAE_DECODER_') or k=='VLLM_OMNI_VAE_LEGACY_TEMPORAL' for k in os.environ),'ambient override');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==base.OMP,'OpenMP');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={}
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,auth,r,c,start+LIMIT))
        need(r['runtime']['process_math_modes_restored'] and auth(),'restore/lease failed')
    except Exception as e:r.update(completed=False,phase_at_failure=r['phase'],error_type=type(e).__name__,error=str(e)[:600],disposition='INCOMPLETE_OR_REJECTED_NO_ENROLLMENT');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['attempt_wall_s']=time.monotonic()-start;save(c,'receipt',r);return int(not r['completed'])
if __name__=='__main__':sys.exit(main())
