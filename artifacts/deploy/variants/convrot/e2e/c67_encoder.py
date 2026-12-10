"""C67 reuses the C62 encoder/refiner contract. Only native RoPE line 513
(K=1 FP32 matmul) is changed to one FP32 elementwise outer product. The
special BF16 HF-math path is not replaced. No shared installs or dist group.
"""
import argparse,ctypes,gc,hashlib,json,math,os,signal,sys,time,traceback
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
if __package__:
    from . import c62_encoder as prev
else:
    import c62_encoder as prev
old,gate,w,need=prev.old,prev.gate,prev.w,prev.need
RUN='e2e20261210c67';ROOT=Path('/home/h3-convrot-i8-'+RUN);P62='b8db63d3a62c72cfcbb53f2d7c89238b7ada3cb4d48443b9f90ea89360319539'
PINS={**prev.PINS,'c62_encoder.py':'ff9d7519f8990063d842fa3b8f9475bb46b2c2edb8030eb5d1a18c736f50a23e'}

def controls(raw,env):
    prev.controls(raw[:5],env);b=raw[5];need(hashlib.sha256(b).hexdigest()==P62==env.get('H3_C62_RECEIPT_SHA256'),'C62 residue mismatch');r=json.loads(b);need(r['completed'] is False and r['hidden_states_available'] is False and r['payloads_verified'] is True and r['loader_sources']==902 and r['wide_attention']['vision_done']==54 and r['wide_attention']['text_done']==0 and r['blocks_completed']==r['blocks_entered']=={'text':[],'vision':list(range(27))} and r['callback_location'][-1].endswith(':forward:513') and '161002' in r['callback_error'],'not the verified singleton FP32 RoPE failure')

def _rot(t,n,m,x,pos,inv):
    need(inv.dtype==t.float32 and inv.device==pos.device==x.device and pos.ndim==3 and pos.shape[0:2]==(3,1) and inv.ndim==1 and 2*len(inv)==m.dim,'bad RoPE operands');f=pos[:,:,:,None].float()*inv[None,None,None,:].float();f=n._apply_interleaved_mrope(f,m.mrope_section);emb=t.cat((f,f),dim=-1);return emb.cos().to(dtype=x.dtype),emb.sin().to(dtype=x.dtype)

def _replace(t,n,m,x,pos,orig,stats):
    if n._text_hf_math_enabled() and x.device.type in ('npu','privateuseone') and x.dtype==t.bfloat16:
        stats['unchanged_bf16_calls']+=1;return orig(m,x,pos)
    need(x.dtype==t.float16 and pos.dtype in (t.int32,t.int64) and m.dim==128 and tuple(pos.shape)==(3,1,734),'unexpected true language RoPE ABI');out=_rot(t,n,m,x,pos,m._get_inv_freq(pos.device));need(all(z.shape==(1,734,128) and z.dtype==x.dtype and bool(t.isfinite(z).all()) for z in out),'invalid language RoPE result');stats['elementwise_calls']+=1;return out

def _probe(t,n,dev):
    # Exactly representable dyadic frequencies; distinct T/H/W positions expose
    # misinterleaving and repeated-half errors. Only a scalar analytic toy.
    m=SimpleNamespace(dim=128,mrope_section=[24,20,20]);p=[[0,1,2],[3,4,5],[6,7,8]];iv=[(i+1)/128 for i in range(64)];pos=t.tensor(p,dtype=t.int64,device=dev)[:,None,:];inv=t.tensor(iv,dtype=t.float32,device=dev);x=t.empty(1,dtype=t.float16,device=dev);a,b=_rot(t,n,m,x,pos,inv)
    for got,fn in ((a,math.cos),(b,math.sin)):
        ref=[[fn(p[(1 if i%3==1 and i<60 else 2 if i%3==2 and i<60 else 0)][j]*iv[i]) for i in range(64)]*2 for j in range(3)];gold=t.tensor([ref],dtype=t.float64).to(t.float16);need(t.equal(got.cpu(),gold),'RoPE independent trig/layout probe failed')
    return {'pairs_exact':384,'mrope_section':[24,20,20]}

@contextmanager
def _hooks(t,n,*,authorize,report):
    w.c._target(authorize);root=Path.cwd();need(root==Path(__file__).resolve().parent and n is sys.modules.get('NPU_encoder_FP16_executed124') and Path(n.__file__).resolve()==root/'NPU_encoder_FP16_executed124.py','only private native archive');w.c._check_source(n.MiniMaxH3Qwen3VLEncoder,w.c.NATIVE_ENCODER);cls=n.MiniMaxH3Qwen3VLTextRotaryEmbedding;orig=cls.forward;need(orig.__module__==n.__name__,'non-native RoPE');r=report['rope']={'elementwise_calls':0,'unchanged_bf16_calls':0};r['witness']=_probe(t,n,t.device('npu:0'))
    def f(m,x,pos):return _replace(t,n,m,x,pos,orig,r)
    try:
        cls.forward=f
        with prev.attach(t,n,authorize=authorize,report=report) as verify:
            def all_done():verify();need(r['elementwise_calls']==1 and r['unchanged_bf16_calls']==0 and cls.forward is f,'language RoPE was not executed as intended')
            yield all_done
    finally:cls.forward=orig;r['restored']=True


def execute_joined(torch,root,authorize,report,publish,hidden_sink):
    """Return same-process actual hidden via hidden_sink(out_cpu_fp16,tags_cpu_i64), after encoder cleanup."""
    import wide_encoder_lane as lane
    root=Path(root);w.c._target(authorize);need(root==Path.cwd()==Path(lane.__file__).resolve().parent==Path(__file__).resolve().parent==Path(prev.__file__).resolve().parent and lane.wide is w and root.parent==Path('/home') and root.name.startswith('h3-convrot-i8-'),'expected verified private runner');saved_root,saved=prev.ROOT,lane.wide
    try:
        prev.ROOT=root;lane.wide=SimpleNamespace(attach=_hooks);lane.execute(torch,authorize,report,gate.CAPS,publish=publish,hidden_sink=hidden_sink)
    finally:prev.ROOT=saved_root;lane.wide=saved


def refine_joined(t,root,auth,r,out,tags,refined_sink=None):
    import chain_c43 as chain,text_refiner as ref,conditioning as con
    root=Path(root);need(root==Path.cwd()==Path(__file__).resolve().parent,'private root mismatch');c=chain.common;bp=chain.ls.bp;bp._runtime_guard(t);con._permit(auth);need(con._tensor_sha(tags)==r['presentation']['token_tags_sha256'] and con.inspect_native_hidden(authorize=auth,hidden=out,tags=tags)==r['actual_hidden'],'hidden/tags changed');gc.collect();t.npu.synchronize();need(t.npu.mem_get_info(0)[0]>=4<<30 and t.npu.memory_reserved(0)+(4<<30)<=12<<30,'insufficient refiner headroom');fa=chain.configure_fa(root);r['phase']='verify_refiner_checkpoint';st=time.perf_counter();t.npu.reset_peak_memory_stats(0)
    with bp.trusted_checkpoint() as ck:
        con._permit(auth);r['phase']='refine_true_rows';rr=r['refiner']={'input_origin':'actual local language layer 50, FP16 diagnostic','input_rows_sha256':r['actual_hidden']['words_sha256']};x=ref.refine(t,ck,out.contiguous().to(t.device('npu:0')),authorize=auth,attention=fa.flash_attention_910a,report=rr);t.npu.synchronize();need(x.device==t.device('npu:0') and x.dtype==t.float32 and tuple(x.shape)==(734,5376) and rr['completed'] and len(rr['tensors'])==19 and len(rr['linear_gates'])==9 and set(rr['attention_gates'])=={'0','1'} and all(z['poisoned_tail_exact'] for z in rr['attention_gates'].values()),'refiner incomplete');z=rr['stations']['refined'];need(z['shape']==[734,5376] and len(z['bf16_words_sha256'])==64,'invalid refined station');con._permit(auth);r['refined_milestone_sha256']=old._publish(c,root,'02-refined.json',dict(run_id=r['run_id'],input_rows_sha256=rr['input_rows_sha256'],output=z,stage='actual_refined_prompt_rows',cuda_compared=False));r.update(refiner_wall_including_checkpoint_s=time.perf_counter()-st,refiner_peak_allocated=t.npu.max_memory_allocated(0),refiner_peak_reserved=t.npu.max_memory_reserved(0))
    if refined_sink is not None:refined_sink(x,tags)


def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',required=True,action='store_true');p.parse_args();import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',gate.packed(dict(run_id=RUN,pid=os.getpid())));signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,completed=False,phase='gate',runtime={},scope='true FP16 Qwen plus verified refiner; only native FP32 singleton text-RoPE product replaced vs C62',hidden_states_available=False,payloads_verified=False,cuda_compared=False,production_admitted=False,full_clip=False);st=time.perf_counter()
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c67');need(auth() is True,'expired handoff');r['phase']='prior_controls';raw=[]
        for key in ('c52','c53','c56','c59','c61','c62'):
            target=Path('/home/h3-convrot-i8-e2e20261210'+key);need(c.private_dir(target),'invalid prior root');raw.append(c.read_small(target/'receipt.json',1<<20,private=True))
        controls(raw,os.environ);r['prior_receipts_sha256']=[c.digest(b) for b in raw];r['caps']=dict(gate.CAPS);r['source_sha256']={};r['phase']='source_audit'
        for name,pin in PINS.items():r['source_sha256'][name]=c.digest(c.read_small(ROOT/name,1<<20,private=True));need(r['source_sha256'][name]==pin,'unexpected source '+name)
        r['phase']='runtime';so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==gate.GOMP,'libgomp identity');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'))
        def case(t,*_):
            try:
                t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'})
                def publish(m):r['hidden_milestone_sha256']=old._publish(c,ROOT,'01-hidden.json',dict(run_id=RUN,**m))
                execute_joined(t,ROOT,auth,r,publish,lambda x,tags:refine_joined(t,ROOT,auth,r,x,tags));need(r['hidden_milestone_sha256'] and r['refined_milestone_sha256'],'missing milestones')
            except BaseException as e:
                r.update(callback_error_type=type(e).__name__,callback_error=str(e)[:700],callback_location=[f'{Path(fr.filename).name}:{fr.name}:{fr.lineno}' for fr in traceback.extract_tb(e.__traceback__)[-9:]]);raise
        c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),case);need(auth() is True and r['runtime']['process_math_modes_restored'] is True,'lease/restore failed');r.update(completed=True,phase='actual_encoder_and_refiner_complete')
    except Exception as e:r.update(error_type=r.get('callback_error_type',type(e).__name__),error=r.get('callback_error',str(e)[:700]));c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.perf_counter()-st;c.write_new(ROOT/'receipt.json',gate.packed(r));return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
