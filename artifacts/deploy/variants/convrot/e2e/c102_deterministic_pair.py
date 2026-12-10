"""C102: isolate non-repeating C96 pair. Do not publish on *any* drift.

Use its exact FP32/normal-Half limbs, all genuine VAE weights and real images,
unchanged wrapper RNG, sampled Conv3d references and direct whole-output checks.
Replace only each limb-pair contraction by <=256 contiguous K products with
an explicit, fixed FP32 addition tree (including the short last slice). Track
whole-tensor digests in real execution order; record the first same-input fault
separately from propagated differences, sampling and normalization boundaries.
No CPU model GEMM, saved activations or decoder/sampler. Isolated worker only.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,os,signal,sys,time,traceback,warnings
from contextlib import contextmanager
from pathlib import Path
if __package__:from . import c96_real_input as old
else:import c96_real_input as old
need=old.need
RUN='e2e20261210c102';ROOT=Path('/home/h3-convrot-i8-'+RUN)
P96='3c8eaf3aebecc710cf097dafbf902804dea31579c972cce70525dd05650df429';ENGINE='9d8b25d0f8b50845853f4916e1dc3e3bc97d22e6a06c5936a5833c1d7e6f4f99';KT=256;LIMIT=900


def prior(raw,env):
    need(hashlib.sha256(raw).hexdigest()==P96==env.get('H3_C96_RECEIPT_SHA256'),'unverified C96 reject');r=json.loads(raw);need(r['completed'] is False and r['run_id']==old.RUN and r['disposition']=='REJECT_OR_INCOMPLETE' and r['error']=='nondeterministic pair' and r['repeat_different_fp32_words']=={'first':58,'last':51} and r['corrected_conv_sites']==34 and r['corrected_witness']=={'activation':2**-12,'weight':2**-12,'range':131072.,'small_negative':-2**-32} and 'published_pair_sha256' not in r,'wrong historical evidence');return r


def contract(t,a,b,cube):
    need(a.ndim==b.ndim==2 and a.shape[1]==b.shape[0] and a.shape[1]>0 and a.dtype==b.dtype==t.float16 and a.device==b.device,'invalid full-K contraction operands');nodes=[]
    for i in range(0,b.shape[0],KT):
        x=a[:,i:i+KT].contiguous();w=b[i:i+KT].T.contiguous().T;v=cube(t,x,w);need(v.dtype==t.float32 and v.device==a.device and v.shape==(a.shape[0],b.shape[1]),'cube output not wide');old.push(nodes,v)
    return old.finish(nodes)


def words(t,x,limit=2<<20):
    """Raw C-order SHA256; no host buffer or contiguous device copy above limit."""
    need(limit>=x.element_size() and x.numel()>0,'invalid digest input');h=hashlib.sha256()
    def add(z):
        if z.numel()*z.element_size()<=limit:
            # Reinterpret signed zero/half/bfloat words before NumPy conversion.
            h.update(z.detach().contiguous().cpu().reshape(-1).view(t.uint8).numpy());return
        while z.ndim>1 and z.shape[0]==1:z=z[0]
        slab=max(1,limit//(z[0].numel()*z.element_size()))
        for p in range(0,z.shape[0],slab):add(z[p:p+slab])
    add(x);return h.hexdigest()


class Trace:
    def __init__(self,save):self.rows={};self.summary={};self.save=save
    def event(self,role,name,x,y):
        image,leg=role.split(':');need(image in ('first','last') and leg in ('0','1'),'invalid trace role');index=len(self.rows.setdefault(role,[]));need(index<8192,'unbounded event count');z=[name,x,y];self.rows[role].append(z);s=self.summary.setdefault(image,dict(different_inputs=0,different_outputs=0,first_drift=None,first_same_input_drift=None,first_same_input_conv_drift=None))
        if leg=='1':
            before=self.rows[image+':0'];need(index<len(before) and before[index][0]==name,'trace topology drift: '+name);same=before[index][1]==x;equal=before[index][2]==y
            s['different_inputs']+=int(not same);s['different_outputs']+=int(not equal)
            if not (same and equal):
                row=dict(index=index,site=name,same_input=same,same_output=equal,previous_input=before[index][1],repeat_input=x,previous_output=before[index][2],repeat_output=y)
                if s['first_drift'] is None:s['first_drift']=row
                if same and not equal and s['first_same_input_drift'] is None:s['first_same_input_drift']=row
                if same and not equal and (name.startswith('encoder.') or name=='quant_conv') and s['first_same_input_conv_drift'] is None:s['first_same_input_conv_drift']=row
        if (index+1)%128==0:self.save('trace-'+image+'-'+leg+'-'+str(index//128),self.rows[role][-128:])
    def flush(self):
        for role,ev in self.rows.items():
            p=len(ev)//128
            if len(ev)%128:self.save('trace-'+role.replace(':','-')+'-'+str(p),ev[p*128:])
    def passed(self):
        return set(self.rows)=={'first:0','first:1','last:0','last:1'} and all(len(self.rows[k+':0'])==len(self.rows[k+':1']) and len(self.rows[k+':0'])>34 and not s['different_inputs'] and not s['different_outputs'] for k,s in self.summary.items())


def rng(t,dev):
    # No reseeding or advancing the stream. Sample from *inside* wrapper's
    # actual fork_rng / per-image seed. State recorded, not used as a golden.
    return words(t,t.random.get_rng_state())+':'+words(t,t.npu.get_rng_state(dev))


@contextmanager
def routed(t,root,trace):
    before=old._mm,old.override,old.publish
    calls={'full_limb_pairs':0,'split_cube_products':0,'max_k':0};origmm,origscope,origpublish=before
    def fixed(tt,a,b):
        calls['full_limb_pairs']+=1;calls['split_cube_products']+=(a.shape[1]+KT-1)//KT;calls['max_k']=max(calls['max_k'],min(KT,a.shape[1]));return contract(tt,a,b,origmm)
    @contextmanager
    def scope(tt,model,dev,auth,role,stages):
        from contextlib import ExitStack
        with origscope(tt,model,dev,auth,role,stages) as sites,ExitStack() as stack:
            need(len(sites)==34,'unexpected VAE topology')
            for name,layer in model.named_modules():
                if name not in sites:continue
                def hook(module,args,result,*,site=name):
                    need(len(args)==1,'invalid conv hook input');trace.event(role[0],site,words(tt,args[0]),words(tt,result))
                h=layer.register_forward_hook(hook);stack.callback(h.remove)
            moments={};sampled={}
            def wrap(name):
                need(name not in model.__dict__ and callable(getattr(model,name,None)),'missing native image boundary '+name);fn=getattr(model,name)
                def call(*a,**kw):
                    key=role[0];rs=rng(tt,dev);src=old._conditioning().INPUT[key.split(':')[0]] if name=='encode_images' else words(tt,a[0]);trace.event(key,name+'.entry',src,rs);y=fn(*a,**kw);z=y[0] if name=='encode_images' else y
                    need(z.device==dev and z.dtype in (tt.float16,tt.float32) and (name!='encode_images' or len(y)==1),'wrong real VAE latent');out=words(tt,z);after=rng(tt,dev)
                    if name=='_adaptive_encode':
                        # Actual assembled moments, after tile stitching and before sampling.
                        moments[key]=(out,after);trace.event(key,'assembled_moments',src,out)
                    elif name=='encode_base':
                        mh,mrng=moments[key];trace.event(key,'posterior_sample_and_trim',mh+':'+mrng,out+':'+after);sampled[key]=out
                    else:trace.event(key,'encode_images.exit',sampled[key],out+':'+after)
                    return y
                setattr(model,name,call);stack.callback(delattr,model,name)
            for name in ('encode_images','encode_base','_adaptive_encode'):wrap(name)
            yield sites
    def gated_publish(tt,auth,rows,stages,sites,dev,sink,report):
        # Attach native wrapper's *final* CPU normalization/patchify outputs to
        # the preceding Half latent. Distinguish post-conv drift, not just echo.
        for key,y in rows.items():
            prev=trace.rows[key][-1];need(prev[0]=='encode_images.exit','missing native latent boundary');trace.event(key,'native_normalize_patchify',prev[2].split(':')[0],words(tt,y))
        captured=[];origpublish(tt,auth,rows,stages,sites,dev,lambda a,b:captured.append((a,b)),report)
        need(len(captured)==1 and trace.passed(),'trace diverged; pair must stay held')
        if sink is not None:sink(*captured[0])
    try:
        old._mm,old.override,old.publish=fixed,scope,gated_publish;yield calls
    finally:old._mm,old.override,old.publish=before


def execute_pair(t,root,authorize,report,save,pair_sink=None):
    import run_i8_micro as c
    root=Path(root);old._conditioning()._target(authorize);need(root==Path.cwd()==Path(__file__).resolve().parent==Path(old.__file__).resolve().parent and c.private_dir(root),'not a private C102 root');need(c.digest(c.read_small(root/'c96_real_input.py',1<<20,private=True))==ENGINE,'C96 engine source mismatch');need(c.private_dir(old.ROOT),'missing real C96 control');prior(c.read_small(old.ROOT/'receipt.json',131072,private=True),os.environ);report.update(c96_receipt_sha256=P96,patch_k_limit=KT,trace_scope='all candidate conv calls, wrapper RNG entry/exit, pre/post latent rounding and native final rows');tr=Trace(save);held=[]
    try:
        with routed(t,root,tr) as counters:old.execute_pair(t,root,authorize,report,save,lambda a,b:held.append((a,b)))
        need(len(held)==1 and tr.passed() and authorize() is True and 0<counters['max_k']<=KT,'C102 gates incomplete');report['c102_qualified']=True
    finally:
        tr.flush();report['trace_counts']={k:len(v) for k,v in tr.rows.items()};report['trace_drift']=tr.summary;report['contractions']=counters
        if not report.get('c102_qualified'):
            report.pop('published_pair_sha256',None);report['sampled_pair_qualified']=False
    if pair_sink is not None:pair_sink(*held[0])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--diagnostic',action='store_true',required=True);ap.parse_args();import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'incorrect C102 marker');c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode());signal.signal(signal.SIGTERM,c.stop_on_term);st=time.monotonic();r=dict(run_id=RUN,completed=False,runtime={},phase='gate',production_admitted=False,cuda_compared=False,full_clip=False,denoiser_forwards=0)
    def save(name,obj):
        raw=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();need(len(raw)<=131072,'oversize diagnostic');c.write_new(ROOT/(name+'.json'),raw)
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c102');need(auth(),'expired')
        import round43_cases as cases
        need(cases.CASES['c102'][:3]==('c102_deterministic_pair',900,1040) and cases.parent('c102') in ('e2e20261210c100',RUN),'requires fresh preregistered C100/C102 lease and full 900/1040 budget');r['parent']=cases.parent('c102');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==old.GOMP,'wrong OpenMP');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));r['phase']='runtime'
        def run(t,*_):execute_pair(t,ROOT,lambda:auth() is True and time.monotonic()-st<LIMIT,r,save)
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message=r'(?is).*(fallback|fall\s*back|not.*supported).*CPU.*');c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),run)
        need(auth() and r.get('c102_qualified') is True and r['runtime']['process_math_modes_restored'] is True and time.monotonic()-st<LIMIT,'incomplete gate or restoration');r.update(completed=True,phase='all_traces_and_real_pair_repeated',disposition='PASS_SAMPLED_VAE_PAIR_ONLY')
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:650],location=[f'{Path(f.filename).name}:{f.name}:{f.lineno}' for f in traceback.extract_tb(e.__traceback__)[-9:]],disposition='REJECT_OR_INCOMPLETE');c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.monotonic()-st;save('receipt',r);return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
