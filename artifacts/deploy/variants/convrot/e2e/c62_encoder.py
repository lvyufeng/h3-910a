"""C62: guarded full FP16 diagnostic, replacing only C59 attention with C61.
No weights/rows leave private RAM. No shared/runtime or historical file mutation.
"""
import argparse,ctypes,gc,hashlib,json,os,signal,sys,time,traceback
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
if __package__:
    from . import c59_encoder as old,c61_causal_gate as cand,encoder_wide_attention as w
else:
    import c59_encoder as old,c61_causal_gate as cand,encoder_wide_attention as w
gate=old.gate;need=gate.need;RUN='e2e20261210c62';ROOT=Path('/home/h3-convrot-i8-'+RUN)
P61='5e720aea6c33b84cc7af218c13c88b8c647d7956feaefd01a82a86fae6d1833c'
PINS={**gate.SOURCES,**old.EXTRA,'c59_encoder.py':'e74b4b95cad4da214ddcb09dddd671b2903d48f97bf4063e1c67cc20b11a4d33','c61_causal_gate.py':'34cdf031c0f867ba04a818a5e2d86b968d3f454edc95ba6881412086b92dce54'}

def controls(raw,env):
    a,b,d,h,m=raw;old.controls(a,b,d,env);need(hashlib.sha256(h).hexdigest()==cand.P59==env.get('H3_C59_RECEIPT_SHA256') and hashlib.sha256(m).hexdigest()==P61==env.get('H3_C61_RECEIPT_SHA256'),'C59/C61 seal mismatch');hh=json.loads(h);r=json.loads(m);need(hh['completed'] is False and hh['callback_error']=='causal GQA witness failed' and hh['payloads_verified'] is False,'wrong C59 control');need(r['completed'] is True and r['candidate_passed'] is True and r['earliest_observed_failed_station']=='masked_score' and r['weights_read'] is False and r['c59_receipt_sha256']==cand.P59 and r['poison_prefix_exact'] is True and r['poison_suffix_changed'] is True and all(r['nonuniform'][k]['passed'] and r['candidate_uniform'][k]['all_half_words']['mismatches']==0 for k in ('True','False')),'C61 not admitted')

def witnesses(t,dev):
    checks={}
    for d in (72,128):
        # No on-card slice assignment. These are test inputs, not projections.
        a=t.tensor([[256.,.5]+[0.]*(d-2)]*32,dtype=t.float16,device=dev);s=w._scores(t,a,a,w._cube);need(bool((s==65536.25).all()),'QK wide score failed');checks[str(d)]=65536.25
    for label,p,v,g in [('residual',[[.5+2**-13,.5-2**-13]],[[4096.],[-4096.]],1.),('underflow',[[2**-26]],[[32768.]],2**-11)]:
        val=cand._pva(t,t.tensor(p,dtype=t.float32,device=dev),t.tensor(v,dtype=t.float16,device=dev));need(val.dtype==t.float32 and float(val.item())==g,'wide PV failed');checks[label]=g
    q=t.zeros((1,4,32,128),dtype=t.float16,device=dev);k=t.zeros((1,2,32,128),dtype=t.float16,device=dev);v=cand._values(t).to(dev);y=cand.attention(t,q,k,v,causal=True);z=cand.attention(t,q,k,v,causal=False)
    for h in range(4):
        need(bool((y[0,h,15]==(2 if h<2 else 4)).all()) and bool((y[0,h,31]==(18 if h<2 else 4)).all()) and bool((z[0,h]==(18 if h<2 else 4)).all()),'true C61 GQA control mismatch')
    return dict(wide=checks,binary_causal_and_full=True)

@contextmanager
def attach(t,native,*,authorize,report):
    w.c._target(authorize);name='NPU_encoder_FP16_executed124';need(native is sys.modules.get(name) and Path(native.__file__).resolve()==ROOT/(name+'.py') and Path.cwd()==ROOT and t.is_inference_mode_enabled() and not t.npu.matmul.allow_hf32 and not t.npu.conv.allow_hf32,'expected private checked worker');w.c._check_source(native.MiniMaxH3Qwen3VLEncoder,w.c.NATIVE_ENCODER)
    sv,sc=native._vision_sdpa_bf16_compatible,native._scaled_dot_product_attention;need(sv.__module__==sc.__module__==name and 'wide_attention' not in report,'wrong prior attention hooks');dev=t.device('npu:0');stats=report['wide_attention']=dict(phase='preload_admission',vision_done=0,text_done=0,control='C59 masked_fill(-inf) + softmax rejected at masked scores',candidate='sealed C61 FP16 Q/K -> FP32 MM, finite stable exp, exact zero invalid, normalized FP32, chunked FP32 PV, one final FP16 cast',c61_receipt_sha256=P61);stats['witnesses']=witnesses(t,dev);t.npu.synchronize()
    def run(kind,q,k,v):
        w.c._permit(authorize);w._call_contract(kind,q,k,v,t,dev,stats);stats['phase']=f"{kind}_{stats[kind+'_done']}";out=cand.attention(t,q,k,v,causal=kind=='text');need(out.shape==q.shape and out.dtype==t.float16 and out.device==dev and bool(t.isfinite(out).all()),'incorrect attention output');stats[kind+'_done']+=1;return out
    vision=lambda q,k,v:run('vision',q,k,v);text=lambda q,k,v:run('text',q,k,v)
    def verify():
        need(stats['vision_done']==54 and stats['text_done']==50 and native._vision_sdpa_bf16_compatible is vision and native._scaled_dot_product_attention is text,'incomplete/overridden attention');stats['phase']='actual_attention_complete'
    try:native._vision_sdpa_bf16_compatible=vision;native._scaled_dot_product_attention=text;yield verify
    finally:native._vision_sdpa_bf16_compatible=sv;native._scaled_dot_product_attention=sc;stats['restored']=True

@contextmanager
def private_lane(lane,root):
    need(root==Path.cwd() and Path(lane.__file__).resolve()==root/'wide_encoder_lane.py' and lane.wide is w,'unverified worker-local lane module');saved=lane.wide
    try:lane.wide=SimpleNamespace(attach=attach);yield
    finally:lane.wide=saved

def refine(t,auth,r,out,tags):
    import chain_c43 as chain,text_refiner as ref,conditioning as con
    c=chain.common;bp=chain.ls.bp;bp._runtime_guard(t);con._permit(auth);need(con._tensor_sha(tags)==r['presentation']['token_tags_sha256'] and con.inspect_native_hidden(authorize=auth,hidden=out,tags=tags)==r['actual_hidden'],'in-process handoff drift');gc.collect();t.npu.synchronize();free,total=t.npu.mem_get_info(0);need(free>=4<<30 and t.npu.memory_reserved(0)+(4<<30)<=12<<30,'insufficient refiner memory');fa=chain.configure_fa(ROOT);r['phase']='verify_refiner_checkpoint';st=time.perf_counter();t.npu.reset_peak_memory_stats(0)
    with bp.trusted_checkpoint() as ck:
        r['phase']='refine_true_rows';con._permit(auth);rr=r['refiner']={'input_origin':'C62 actual 50-layer diagnostic Qwen FP16; rounded at refiner entrance','input_rows_sha256':r['actual_hidden']['words_sha256']};x=ref.refine(t,ck,out.contiguous().to(t.device('npu:0')),authorize=auth,attention=fa.flash_attention_910a,report=rr);t.npu.synchronize();need(tuple(x.shape)==(734,5376) and x.device==t.device('npu:0') and x.dtype==t.float32 and rr['completed'] and len(rr['tensors'])==19 and len(rr['linear_gates'])==9 and set(rr['attention_gates'])=={'0','1'} and all(z['poisoned_tail_exact'] for z in rr['attention_gates'].values()),'incomplete refiner');result=rr['stations']['refined'];need(result['shape']==[734,5376] and len(result['bf16_words_sha256'])==64,'invalid final station');con._permit(auth);r['refined_milestone_sha256']=old._publish(c,ROOT,'02-refined.json',dict(run_id=RUN,stage='actual_refined_prompt_rows',input_from_c62=True,input_rows_sha256=rr['input_rows_sha256'],output=result,full_clip=False,cuda_compared=False));del x
    r.update(refiner_wall_including_checkpoint_s=time.perf_counter()-st,refiner_peak_allocated=t.npu.max_memory_allocated(0),refiner_peak_reserved=t.npu.max_memory_reserved(0))

def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',required=True,action='store_true');p.parse_args();import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',gate.packed({'run_id':RUN,'pid':os.getpid()}));signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,completed=False,phase='gate',runtime={},scope='actual C62 single-card diagnostic FP16 native encoder and real BF16-boundary refiner only',hidden_states_available=False,payloads_verified=False,production_admitted=False,cuda_compared=False,full_clip=False);st=time.perf_counter()
    try:
        from round43_guard import verified
        guard=verified(ROOT,'c62');need(guard() is True,'expired handoff');raw=[];r['phase']='prior_controls'
        for key in ('c52','c53','c56','c59','c61'):
            dd=Path('/home/h3-convrot-i8-e2e20261210'+key);need(c.private_dir(dd),'unverified prior root');raw.append(c.read_small(dd/'receipt.json',1<<20,private=True))
        controls(raw,os.environ);r['prior_receipts_sha256']=[c.digest(x) for x in raw];r['caps']=dict(gate.CAPS);r['phase']='source_audit';r['source_sha256']={}
        for f,h in PINS.items():r['source_sha256'][f]=c.digest(c.read_small(ROOT/f,1<<20,private=True));need(r['source_sha256'][f]==h,'unexpected staged source '+f)
        r['phase']='runtime';so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==gate.GOMP,'libgomp mismatch');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'))
        def callback(t,*_):
            import wide_encoder_lane as lane
            try:
                t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'})
                def publish(m):r['hidden_milestone_sha256']=old._publish(c,ROOT,'01-hidden.json',dict(run_id=RUN,**m))
                with private_lane(lane,ROOT):lane.execute(t,guard,r,gate.CAPS,publish=publish,hidden_sink=lambda out,tags:refine(t,guard,r,out,tags))
                need(r['hidden_milestone_sha256'] and r['refined_milestone_sha256'],'missing milestones')
            except BaseException as e:
                r.update(callback_error_type=type(e).__name__,callback_error=str(e)[:700],callback_location=[f'{Path(fr.filename).name}:{fr.name}:{fr.lineno}' for fr in traceback.extract_tb(e.__traceback__)[-9:]]);raise
        c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),callback);need(guard() is True and r['runtime']['process_math_modes_restored'] is True,'restore/lease failure');r.update(completed=True,phase='actual_encoder_and_refiner_complete')
    except Exception as e:r.update(error_type=r.get('callback_error_type',type(e).__name__),error=r.get('callback_error',str(e)[:700]));c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.perf_counter()-st;c.write_new(ROOT/'receipt.json',gate.packed(r));return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
