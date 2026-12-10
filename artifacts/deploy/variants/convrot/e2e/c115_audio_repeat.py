"""C115: deterministic full original stereo decoder; diagnose same-input drift.

C111's two hashes are evidence of divergence, not a pointwise error bound.
Only newly produced PCM buffers are compared by raw FP32 word. Two symmetric,
untimed traces observe tensors, true parameterizations, and each dispatched
original op. No trace hash or previously computed waveform enters the model.
Warm timings exclude hashing, local comparisons and independent audit oracles.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,math,os,signal,statistics,sys,time,traceback,warnings,weakref
from pathlib import Path
from contextlib import ExitStack,contextmanager
from types import SimpleNamespace as NS
if __package__:from . import c111_audio_wide as old
else:import c111_audio_wide as old
base,av,need=old.base,old.av,old.need
RUN='e2e20261210c115';ROOT=Path('/home/h3-convrot-i8-'+RUN);LIMIT,MARGIN=900,1040;PARENTS=('e2e20261210c113',RUN)
GATE='1be8abede2510af0299736d134b784e09a5d2214bf00756fa72dd1648fe8065f';PRIOR='0d14898f80e40e6de391d2459e6d1737cfa108f77637d87aba39848d02cdb039';SOURCE='8a4e12215b3c770d3b8c8b83c195502de1bf3743af30411bdc8c3aa22f6c94ff';MT,NT,KT=2048,256,256

def save(c,tag,row):
    b=(json.dumps(row,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();need(len(b)<262144,'oversize receipt');c.write_new(ROOT/(tag+'.json'),b)

def prior(b):
    need(hashlib.sha256(b).hexdigest()==PRIOR,'wrong original C111 rejection');r=json.loads(b);need(r['run_id']==old.RUN and r['completed'] is False and r['error']=='nonrepeat full FP32 PCM' and r['actual_full_returns']==2 and r['offloaded'] and r['runtime']['process_math_modes_restored'] and r['native_conv_calls']==0 and r['weight_sha256']==base.WEIGHT and r['prior']['receipt']==old.P106 and r['synthetic_latent_sha256']==base.LATENT,'requires failed full C111 repeat');a,b=r['real_passes']['cold_audited'],r['real_passes']['warm_1'];need(a['conv_trace_sha256']==b['conv_trace_sha256'] and all(z['operations']==390 and z['trained_sites']==136 and z['ledger']['depthwise']==254 and z['pcm']['shape']==list(base.PCM) for z in (a,b)) and a['ledger']['oracle_words']==2340 and b['ledger']['oracle_words']==0 and all(x['sha256']!=y['sha256'] for x,y in zip(a['pcm']['channels'],b['pcm']['channels'])),'wrong original coverage');return dict(receipt=PRIOR,gate=GATE,pcm_hashes=[z['pcm']['sha256'] for z in (a,b)],c111_pointwise_error_unknown=True)

def panels(t,a,b,cube):
    # Limit M/N and padded shape; use pristine, materialized, 16-aligned input
    # panels. Standard FP32-result Cube, not a CPU GEMM / not a cached result.
    m,k=a.shape;kk,n=b.shape;need(a.device==b.device and a.dtype==b.dtype==t.float16 and 0<k==kk<=KT and min(m,n)>0 and not any(v%16 for v in (m,n,k)),'bad wide transport')
    if m<=MT and n<=NT:
        y=cube(t,a.contiguous(),b.T.contiguous().T);need(y.dtype==t.float32 and y.device==a.device and tuple(y.shape)==(m,n),'wrong native cube extent');return y
    out=t.empty((m,n),device=a.device,dtype=t.float32)
    for i in range(0,m,MT):
        aa=a[i:i+MT].contiguous()
        for j in range(0,n,NT):
            bb=b[:,j:j+NT].T.contiguous().T;y=cube(t,aa,bb);need(y.dtype==t.float32 and y.device==a.device and tuple(y.shape)==(aa.shape[0],bb.shape[1]),'wrong cube output');out[i:i+aa.shape[0],j:j+bb.shape[1]].copy_(y)
    return out

def norm0(t,v,g,dim,interface):
    # Original weight normalization v*(g/||v||_2), dim=0. No approximation,
    # epsilon, precomputed normalized weight or reduced-precision arithmetic.
    need(dim==0 and v.ndim==3 and tuple(g.shape)==(v.shape[0],1,1) and v.dtype==g.dtype==t.float32 and v.device==g.device,'unsupported learned weight norm');z=v.reshape(v.shape[0],-1).square();p=(1<<(z.shape[1]-1).bit_length())-z.shape[1]
    if p:z=t.nn.functional.pad(z,(0,p))
    while z.shape[1]>1:q=z.reshape(z.shape[0],-1,2);z=q[:,:,0]+q[:,:,1]
    n=z.sqrt().reshape_as(g);need(bool((n>0).all()) and bool(n.isfinite().all()),'nonfinite/zero true weight norm');w=v*(g/n);return (w,n) if interface else w

def compare_words(a,b):
    import numpy as np
    a=np.asarray(a);b=np.asarray(b);need(a.shape==b.shape and a.dtype==b.dtype==np.dtype('<f4') and np.isfinite(a).all() and np.isfinite(b).all(),'finite raw FP32 buffers required');x=a.view('<u4').ravel();y=b.view('<u4').ravel();diff=x!=y;n=int(np.count_nonzero(diff));first=None if not n else int(diff.argmax());delta=np.abs(a.astype('float64')-b.astype('float64'));ix=int(delta.argmax()) if delta.size else 0
    if n and not diff[ix]:ix=first  # e.g. signed-zero-only mismatch, all absolute errors zero
    def desc(i):return dict(flat=i,index=[int(z) for z in np.unravel_index(i,a.shape)],first_word=int(x[i]),repeat_word=int(y[i]),first_value=float(a.flat[i]),repeat_value=float(b.flat[i]))
    return dict(words=int(x.size),different_words=n,max_abs=float(delta.flat[ix]),rms=float(np.sqrt(np.mean(delta*delta))),first_difference=None if first is None else desc(first),max_difference=None if not n else desc(ix))

def pcm_delta(a,b):
    need(tuple(a.shape)==tuple(b.shape)==base.PCM,'not the native PCM');return dict(overall=compare_words(a,b),channels=[compare_words(a[0,i],b[0,i]) for i in (0,1)])

def host(t,x):return x.detach().contiguous().cpu().numpy()

def anchor_ref(t,cm,y,where):
    x,w,b,s,p,d,tr,op,g=cm;nb,oc,tj=where;cpg=x.shape[1]//g;opg=y.shape[1]//g;ci=oc//opg*cpg;terms=[]
    for ti,j in base.tap_indices(x.shape[2],tj,w.shape[2],old.one(s),old.one(p),old.one(d),tr):terms.append(x[nb,ci:ci+cpg,ti]*(w[ci:ci+cpg,oc%opg,j] if tr else w[oc,:,j]))
    z=base.tree(t,t.cat(terms)) if terms else x.new_zeros(());z=z+b[oc] if b is not None else z;ref=float(z.item());obs=float(y[nb,oc,tj].item());return dict(index=list(where),full_terms=sum(v.numel() for v in terms),reference=ref,observed=obs,abs_error=abs(ref-obs),passed=abs(ref-obs)<=base.ABS+base.REL*abs(ref))

class Trace:
    def __init__(self,t,baseline=None):self.t=t;self.base=baseline;self.events=[];self.first=None;self.first_same=None;self.mismatches=0;self.memo={};self.bytes=0;self.retained={};self.saved_bytes=0
    def tensors(self,obj):
        # Per-pass identity memo only for observations. Invalidate the entire
        # map BEFORE every schema-declared write, including writes via aliases.
        # Weak references prevent allocator-address reuse corrupting a hash.
        from torch.utils._pytree import tree_leaves
        a=[]
        for x in tree_leaves(obj):
            if not isinstance(x,self.t.Tensor):continue
            k=id(x);hit=self.memo.get(k)
            if not hit or hit[0]() is not x:
                h=old.fixed.words(self.t,x,limit=4<<20) if x.numel() else hashlib.sha256(b'').hexdigest();d=(str(x.dtype),tuple(x.shape),h);self.memo[k]=(weakref.ref(x),d);self.bytes+=x.numel()*x.element_size()
            else:d=hit[1]
            a.append(d)
        return a
    def signature(self,fun,args,kw):
        # A factory's empty allocation does not define numeric output, and the
        # destination of a complete overwrite is not a mathematical input.
        # Hashing its stale allocator bytes would manufacture a false producer.
        from torch.utils._pytree import tree_map
        n=str(fun);over=n.startswith(('aten.fill_.','aten.zero_.','aten.copy_.','aten.resize_.'));arg=args[1:] if over else args
        def pack(x):
            if isinstance(x,self.t.Tensor):return self.tensors(x)[0]
            if x is None or isinstance(x,(str,int,bool,float)):return x
            return str(x)
        return tree_map(pack,(arg,kw))
    def outputs(self,fun,y):
        from torch.utils._pytree import tree_leaves
        if str(fun).startswith(('aten.empty.','aten.empty_like.','aten.empty_strided.','aten.new_empty.','aten.new_empty_strided.')):return [('uninitialized_allocation',str(z.dtype),tuple(z.shape)) for z in tree_leaves(y) if isinstance(z,self.t.Tensor)]
        desc=self.tensors(y);vals=[z for z in tree_leaves(y) if isinstance(z,self.t.Tensor)]
        # Untimed, worker-local first pass only. Keep at most 256 MiB of earliest
        # UNIQUE FP32 outputs for an exact early-producer A/B comparison. No
        # activation is exported or reused in compute. Later ops still have
        # complete hashes and the live duplicate probe, even beyond this cap.
        if self.base is None:
            for z,d in zip(vals,desc):
                size=z.numel()*z.element_size();key=(d[1],d[2]);
                if z.dtype==self.t.float32 and 0<size<=32<<20 and size+self.saved_bytes<=256<<20 and key not in self.retained:
                    self.retained[key]=host(self.t,z).copy();self.saved_bytes+=size
        return desc
    def retained_diff(self,y,alert):
        from torch.utils._pytree import tree_leaves
        vals=[z for z in tree_leaves(y) if isinstance(z,self.t.Tensor)];a=alert['first_outputs'];diff=[]
        for z,d in zip(vals,a):
            ref=self.base.retained.get((d[1],d[2]))
            if ref is not None and tuple(ref.shape)==tuple(z.shape) and z.dtype==self.t.float32:diff.append(compare_words(ref,host(self.t,z)))
            else:diff.append(None)
        return diff
    def event(self,scope,name,sig,outs):
        i=len(self.events);need(i<20000,'unbounded decoder trace');row=(scope,name,sig,outs);self.events.append(row);alert=None
        if self.base is not None:
            need(i<len(self.base.events) and self.base.events[i][:2]==row[:2],'operator/module order changed at '+str(i));a=self.base.events[i];same=a[2]==sig;equal=a[3]==outs
            if not (same and equal):
                self.mismatches+=1;d=dict(index=i,module=scope,op=name,same_inputs=same,same_outputs=equal,first_inputs=a[2],repeat_inputs=sig,first_outputs=a[3],repeat_outputs=outs)
                if self.first is None:self.first=d
                if same and not equal and self.first_same is None and not name.startswith('module.'):self.first_same=d;alert=d
        return alert
    def finish(self):
        need(self.base is None or len(self.events)==len(self.base.events),'short repeat trace');return dict(events=len(self.events),hashed_bytes=self.bytes,mismatches=self.mismatches,first_divergence=self.first,first_same_input_producer=self.first_same,digest=hashlib.sha256(json.dumps(self.events,separators=(',',':')).encode()).hexdigest())

def duplicate(t,fun,args,kwargs,cm,out,cube,permit,repair):
    # No re-execution of an opaque stateful, in-place, random or I/O op. A
    # duplicate response is diagnostic only and never fed downstream. Bound
    # extra activation memory so a failed diagnosis can't kill the worker.
    from torch.utils._pytree import tree_leaves
    vals=[z for z in tree_leaves(out) if isinstance(z,t.Tensor)];n=str(fun);safe=cm is not None or n in ('aten._weight_norm.default','aten._weight_norm_interface.default','aten.mul.Tensor','aten.add.Tensor','aten.div.Tensor','aten.sqrt.default','aten.sin.default','aten.pow.Tensor_Scalar','aten.exp.default','aten.clamp.default','aten.linalg_vector_norm.default','aten.sub.Tensor','aten.reciprocal.default')
    if not safe or fun._schema.is_mutable or not vals or any(z.dtype!=t.float32 for z in vals) or sum(z.numel()*4 for z in vals)>96<<20:return {'attempted':False,'reason':'unsafe, oversized or unsupported diagnostic duplicate'}
    need(permit(),'expired before duplicate');y=old.projection(t,*cm,dev=vals[0].device,cube=cube,auth=permit,stats={}) if cm is not None else repair(fun,args,kwargs);vv=[z for z in tree_leaves(y) if isinstance(z,t.Tensor)];need(len(vv)==len(vals),'duplicate arity');diff=[compare_words(host(t,z),host(t,j)) for z,j in zip(vals,vv)];r=dict(attempted=True,compared='repeat vs immediate same-operand duplicate (not historical run 1)',outputs=diff)
    if cm is not None:
        x,w,b,s,p,d,tr,op,g=cm;loc=diff[0]['first_difference'];coords=loc['index'] if loc else [0,0,0];r['direct_receptive_field_reference']=anchor_ref(t,cm,vals[0],coords);r['direct_receptive_field_duplicate']=anchor_ref(t,cm,vv[0],coords)
    return r

@contextmanager
def observed(t,model,trace,cube,permit,rep,writer):
    from torch.utils._python_dispatch import TorchDispatchMode,_disable_current_modes
    scope=[];counts={'norm':0,'direct_norm_checks':0};rep['candidate_math']=counts
    def repair(fun,args,kw):
        n=str(fun)
        if n in ('aten._weight_norm.default','aten._weight_norm_interface.default'):
            v,g=args[:2];dim=args[2] if len(args)>2 else kw.get('dim',0);need(permit() and v.device==g.device==t.device('npu:0'),'weight norm off device');return norm0(t,v,g,dim,n.endswith('_interface.default'))
        return fun(*args,**kw)
    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self,fun,types,args=(),kwargs=None):
            kw=kwargs or {};name=str(fun);loc=scope[-1] if scope else '<wrapper>';rep['active_operation']=[loc,name];norm=name in ('aten._weight_norm.default','aten._weight_norm_interface.default');
            if trace is not None:
                with _disable_current_modes():sig=trace.signature(fun,args,kw)
                if fun._schema.is_mutable:trace.memo.clear()
            if norm:
                with _disable_current_modes():
                    y=repair(fun,args,kw);counts['norm']+=1
                    if trace is not None:
                        v,g=args[:2];w=y[0] if isinstance(y,tuple) else y
                        # Independent true FP32 dot, full original channel row,
                        # not the FP16 transport or a sampled partial norm.
                        for ix in (0,v.shape[0]-1):
                            n=(v[ix].flatten()*v[ix].flatten()).sum(dtype=t.float32).sqrt();ref=v[ix]*(g[ix]/n);need(bool(t.isfinite(ref).all()) and bool(((w[ix]-ref).abs()<=base.ABS+base.REL*ref.abs()).all()),'weight normalization direct FP32 mismatch');counts['direct_norm_checks']+=1
            else:y=fun(*args,**kw) # lower C111 routing intercepts convolution, not raw native
            if trace is not None:
                with _disable_current_modes():
                    alert=trace.event(loc,name,sig,trace.outputs(fun,y))
                    if alert:
                        alert['first_vs_repeat_retained']=trace.retained_diff(y,alert)
                        cm=old.conv_args(fun,args,kw) if 'conv' in name.lower() else None
                        try:
                            point=next((z['first_difference'] for z in alert['first_vs_repeat_retained'] if z and z['different_words']),None)
                            if cm is not None and point is not None:alert['first_vs_repeat_index_oracle']=anchor_ref(t,cm,y,point['index'])
                            alert['fresh_operand_duplicate']=duplicate(t,fun,args,kw,cm,y,cube,permit,repair)
                        except Exception as e:alert['duplicate_error']=str(e)[:300]
                        writer('first-same-input-producer',alert)
            return y
    with ExitStack() as hs:
        def hooks(n):
            def pre(m,args):
                scope.append(n)
                with _disable_current_modes():trace.event(n,'module.enter',trace.tensors(args),[])
            def post(m,args,y):
                need(scope and scope[-1]==n,'scope corrupt')
                with _disable_current_modes():trace.event(n,'module.return',[],trace.tensors(y))
                scope.pop()
            return pre,post
        if trace is not None:
            for n,m in model.model.named_modules():
                enter,exit=hooks(n);hs.callback(m.register_forward_pre_hook(enter).remove);hs.callback(m.register_forward_hook(exit).remove)
        with Observe():yield
    need(not scope,'unterminated nested module')

def release(auth):
    roles={n:v for n,v in av._role_objects(ROOT/'component-identities-323.json').items() if n.startswith('audio_vae/')};need(len(roles)==13 and roles['audio_vae/model.safetensors']['digest']==base.WEIGHT,'unbound audio weights');av._check_role_names(av.MODEL,roles);stamps={}
    for n,v in roles.items():
        need(auth(),'expired release check');p=av.MODEL/n;h,s,_=av._digest_file(p,maximum=v['bytes'],exact=v['bytes'],git_blob=v['algorithm']=='git_blob_sha1',authorize=auth);need(h==v['digest'],'audio payload/source drift');stamps[p]=s
    return roles,stamps

def measure(t,npu,auth,r,c,deadline):
    t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});r['effective_mode']=av._runtime(t,npu);dev=t.device('npu:0');r['hbm_before']=base.free(t);writer=lambda k,v:save(c,k,v);permit=lambda:auth() is True and time.monotonic()<deadline-45;av._permit(permit);roles,stamps=release(permit);cube=lambda tt,a,b:panels(tt,a,b,old.limb._mm);r['phase']='sixteen_controls';old.check_controls(t,dev,cube,permit,r);writer('01-controls',r['candidate_controls']);wrapper=av._private_wrapper(ROOT);r['phase']='load_original_fp32';model=wrapper.MiniMaxH3AudioVAE(str(av.MODEL/'audio_vae'),device=dev,load_device=t.device('cpu'),encode_only=False,decode_only=True,trust_remote_code=True).eval();av._loaded_bundle(model,'audio_vae',roles,ROOT);av._verify_stamps(stamps);n=av._fp32_modules(t,model,t.device('cpu'));need(model.decode_only and not model.encode_only and not hasattr(model.model,'encoder') and model.sample_rate==32000 and model.config_dict['latent_channels']==32 and tuple(model.model.decoder.h.upsample_rates)==(5,5,2,2,2,2,2) and not model.model.decoder.use_tanh_at_final,'wrong original audio topology');ref=None;first=None;top=None;warm=[];before=t.are_deterministic_algorithms_enabled();warn=t.is_deterministic_algorithms_warn_only_enabled()
    try:
        t.use_deterministic_algorithms(True,warn_only=False);need(t.are_deterministic_algorithms_enabled() and not t.is_deterministic_algorithms_warn_only_enabled(),'deterministic dispatch unavailable');model.load_to_device();t.npu.synchronize();need(n==av._fp32_modules(t,model,dev),'FP32 parameter drift');r['memory_after_stage']=base.free(t);latent=base.fixture(t,dev);need(base.digest(t,latent)==base.LATENT,'fixture mismatch');r['passes']={}
        for tag in ('trace_A','trace_B','warm_1','warm_2','warm_3','swapped'):
            r['phase']=tag;row=r['passes'][tag]={};av._permit(permit);audit=tag.startswith('trace');tr=Trace(t,first) if audit else None;v=latent.flip((0,)).contiguous() if tag=='swapped' else latent;av._permit(permit);t.npu.synchronize()
            with old.routing(t,model,dev,cube,permit,row,tag,lambda k,v:None,audit),observed(t,model,tr,cube,permit,row,writer):
                beg=time.monotonic_ns();y=model.decode_latent(v);t.npu.synchronize();dt=time.monotonic_ns()-beg
            # Hash/compare retained original and NEW outputs only after fences and
            # outside each timed interval. Never use historical PCM as reference.
            row['wall_s']=dt/1e9;row['timing_includes_trace_and_oracles']=audit;proof=base.pcm_summary(t,y,dev);a=host(t,y).copy();del y;row['pcm']=proof;r['actual_full_returns']+=1
            if first is None:need(tag=='trace_A','missing audited initial run');first=tr;ref=a;top=row['conv_trace_sha256']
            av._permit(permit);row['pointwise']=pcm_delta(ref[:,::-1,:] if tag=='swapped' else ref,a);row['peak_reserved']=t.npu.max_memory_reserved(0);need(top==row['conv_trace_sha256'] and row['trained_sites']==136 and row['operations']==390 and row['ledger']['oracle_words']==(2340 if audit else 0) and row['peak_reserved']<=base.LIMIT and base.digest(t,latent)==base.LATENT,'coverage/fixture/memory mismatch')
            if audit:
                row['trace']=tr.finish()
                for off in range(0,len(tr.events),32):writer(tag+'-events-'+str(off//32),tr.events[off:off+32])
            writer('pass-'+tag,row);need(row['pointwise']['overall']['different_words']==0,'true PCM word drift: '+tag);need(not audit or tr.mismatches==0,'intermediate divergence despite PCM agreement');
            if tag.startswith('warm_'):warm.append(dt/1e9)
        need(len(warm)==3 and r['actual_full_returns']==6,'missing complete decode');r['warm_s']=warm;r['median_warm_s']=statistics.median(warm)
    finally:
        try:model.offload_to_cpu();t.npu.synchronize();r['offloaded']=av._fp32_modules(t,model,t.device('cpu'))==n
        finally:t.use_deterministic_algorithms(before,warn_only=warn);r['determinism_setting_restored']=(t.are_deterministic_algorithms_enabled(),t.is_deterministic_algorithms_warn_only_enabled())==(before,warn)
    av._verify_stamps(stamps);need(auth() and r['offloaded'] and r['determinism_setting_restored'],'unsafe cleanup');r.update(completed=True,phase='qualified_candidate_stereo_fixture',disposition='QUALIFIED_SYNTHETIC_AUDIO_ONLY')

def main():
    import round43_cases as cases,round43_guard as guard,run_i8_micro as c
    ap=argparse.ArgumentParser();ap.add_argument('--diagnostic',required=True,action='store_true');ap.parse_args();c.check_private_runtime_root(ROOT,__file__);parent=cases.parent('c115');need(parent in PARENTS and cases.CASES['c115'][:3]==('c115_audio_repeat',LIMIT,MARGIN) and set(cases.files('c115'))==set(cases.files('c111'))|{'c115_audio_repeat.py'},'requires fresh C113/self lease, 900/1040, complete source pins');need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);start=time.monotonic();r=dict(run_id=RUN,parent=parent,completed=False,phase='verify_original',actual_full_returns=0,full_clip=False,terminal_latents=False,native_conv_calls=0,synthetic_latent_sha256=base.LATENT,weight_sha256=base.WEIGHT,scope='Two symmetric candidate producer traces, real FP32 word comparison, three untouched warm timing intervals + swapped stereo. Fixed-order weight norms and bounded M/N/K; no asserted attribution for historical C111.')
    try:
        auth=guard.verified(ROOT,'c115');g=c.read_generated(old.ROOT/'execution-gate.json',16384,root=old.ROOT);need(auth() and c.digest(g)==GATE and json.loads(g)['run_id']==old.RUN and json.loads(g)['lease']['note']=='#30:'+old.PARENT and guard.CANN==base.FULL_CANN,'C111 gate or C115 runtime');r['prior']=prior(c.read_generated(old.ROOT/'receipt.json',131072,root=old.ROOT));r['c106']=old.prior(c.read_generated(base.ROOT/'receipt.json',131072,root=base.ROOT));need(all(c.digest(c.read_small(ROOT/n,131072,private=True))==h for n,h in dict(old.SRC,**{'c111_audio_wide.py':SOURCE}).items()),'C111 source moved');r['phase']='checked_runtime'
        for k,n in [('HF_HOME','hf'),('HF_MODULES_CACHE','hf_modules')]:
            p=ROOT/n;need(os.getenv(k) in (None,str(p)),'shared cache');p.mkdir(mode=0o700);need(c.private_dir(p),'cache privacy');os.environ[k]=str(p)
        need(all(not os.getenv(k) or av._private_root(os.environ[k]).is_relative_to(ROOT) for k in ('HF_HUB_CACHE','TRANSFORMERS_CACHE')) and not any(k.startswith('MINIMAX_H3_VAE_DECODER_') or k=='VLLM_OMNI_VAE_LEGACY_TEMPORAL' for k in os.environ),'ambient override');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==base.OMP,'OMP identity');op=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['runtime']={}
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,auth,r,c,start+LIMIT))
        need(auth() and r['runtime']['process_math_modes_restored'],'runtime restoration')
    except Exception as e:r.update(completed=False,error_type=type(e).__name__,error=str(e)[:600],phase_at_failure=r['phase'],disposition='INCOMPLETE_OR_REJECTED_NO_ENROLLMENT');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['attempt_wall_s']=time.monotonic()-start;save(c,'receipt',r);return int(not r['completed'])
if __name__=='__main__':sys.exit(main())
