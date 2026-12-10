"""C59 actual private FP16 encoder + BF16-boundary two-block prompt refiner.
Persist bounded receipts only; never save tensors, weights, tokens or pixels.
There is no sampler, denoising backbone, VAE, audio generation or CUDA parity.
"""
import argparse,ctypes,gc,hashlib,json,os,signal,sys,time,traceback
from pathlib import Path
if __package__:
    from . import c52_encoder_probe as gate,c56_encoder as prior
else:
    import c52_encoder_probe as gate,c56_encoder as prior

RUN='e2e20261210c59';ROOT=Path('/home/h3-convrot-i8-'+RUN)
P56='08c6825be2337de56b46dc43e52ed45a89cd2b46140aaea9695baf3db3386cd7'
EXTRA={'c52_encoder_probe.py':'8afc9e599a5ee0714a06ac09bad67f0141e96f3ae76428ca65e7eea694ee4210',
       'c56_encoder.py':'94f22c90447f9d019172dadff8f54483718b156bc0a79554b8e6cdf4c338ca40',
       'plain_tp1_encoder.py':'c0306e5ee5cdb8ad6f01d8a0ffaa3be27ddef86ee183b101957cd8cfd7a57694',
       'encoder_wide_attention.py':'d61ba13c57b6d963c67c68aa11f62bc4000a79526e5b5d065b8f50328f51aed4',
       'wide_encoder_lane.py':'1aff0fa6ce1d4a06c8fa9a26e565055773eb8191292654308caa712b3a835504',
       'text_refiner.py':'bd5cdf0d01584d5148eb6cec0cba55550880bc8af6be591fefda74b38c728fd4'}

def controls(raw52,raw53,raw56,env):
    prior.control(raw52,raw53,env.get('H3_C52_RECEIPT_SHA256'),env.get('H3_C53_RECEIPT_SHA256'))
    gate.need(hashlib.sha256(raw56).hexdigest()==P56==env.get('H3_C56_RECEIPT_SHA256'),'missing or incorrect C56 control');r=json.loads(raw56)
    gate.need(r['run_id']=='e2e20261210c56' and r['completed'] is False and r['hidden_states_available'] is False and r['payloads_verified'] is True and len(r['verified_shards'])==14 and r['loader_sources']==902 and r['blocks_entered']=={'vision':[0],'text':[]} and r['blocks_completed']=={'vision':[],'text':[]} and r['callback_location'][-1].endswith(':_vision_sdpa_bf16_compatible:673') and '161002' in r['callback_error'],'not the C56 strict vision failure')

def _publish(c,root,file,body):
    raw=gate.packed(body);gate.need(len(raw)<=16<<10,'milestone must be bounded metadata');c.write_new(root/file,raw);return c.digest(raw)


def _actual_refine(t,auth,r,out,tags):
    import chain_c43 as chain,text_refiner as ref,conditioning as con
    bp=chain.ls.bp;bp._runtime_guard(t);con._permit(auth);gate.need(con._tensor_sha(tags)==r['presentation']['token_tags_sha256'] and con.inspect_native_hidden(authorize=auth,hidden=out,tags=tags)==r['actual_hidden'],'hidden/tags drifted during handoff')
    # Encoder object, layer hooks and immutable host masters went out of scope;
    # collect local cycles before asking the separate DiT checkpoint for tensors.
    gc.collect();t.npu.synchronize();free,total=t.npu.mem_get_info(0);gate.need(free>=4<<30 and t.npu.memory_reserved(0)+4*(1<<30)<=12<<30,'insufficient refiner headroom')
    fa=chain.configure_fa(ROOT);r['phase']='verify_refiner_checkpoint';c=chain.common;t.npu.reset_peak_memory_stats(0);start=time.perf_counter()
    with bp.trusted_checkpoint() as ck:
        con._permit(auth);r['phase']='refine_actual_rows';rr=r['refiner']={'input_origin':'actual C59 layer-50 raw FP16 rows (not stock CUDA BF16); rounded once at refiner entrance','input_rows_sha256':r['actual_hidden']['words_sha256']};rows=out.contiguous().to(t.device('npu:0'));x=ref.refine(t,ck,rows,authorize=auth,attention=fa.flash_attention_910a,report=rr);t.npu.synchronize()
        gate.need(x.dtype==t.float32 and x.device==t.device('npu:0') and tuple(x.shape)==(734,5376) and len(rr['tensors'])==19 and len(rr['linear_gates'])==9 and rr['completed'] is True and set(rr['attention_gates'])=={'0','1'} and all(g['poisoned_tail_exact'] is True for g in rr['attention_gates'].values()),'incomplete real text refiner')
        result=rr['stations']['refined'];gate.need(result['shape']==[734,5376] and len(result['bf16_words_sha256'])==64,'missing refined boundary');con._permit(auth)
        r['refined_milestone_sha256']=_publish(c,ROOT,'02-refined.json',dict(run_id=RUN,stage='actual_refined_prompt_rows',input_rows_sha256=rr['input_rows_sha256'],output=result,input_from_c59=True,full_clip=False,cuda_compared=False));del x,rows
    r.update(refiner_wall_including_checkpoint_s=time.perf_counter()-start,refiner_peak_allocated=t.npu.max_memory_allocated(0),refiner_peak_reserved=t.npu.max_memory_reserved(0))


def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',required=True,action='store_true');p.parse_args();import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);gate.need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong launch marker');c.write_new(ROOT/'attempt.json',gate.packed({'run_id':RUN,'pid':os.getpid()}));signal.signal(signal.SIGTERM,c.stop_on_term)
    r=dict(run_id=RUN,completed=False,phase='gate',scope='complete native FP16 multimodal text encoder and real two-block text refiner only, not CUDA-golden or audio/video inference',runtime={},hidden_states_available=False,payloads_verified=False,production_admitted=False,cuda_compared=False,full_clip=False);st=time.perf_counter()
    try:
        from round43_guard import verified
        guard=verified(ROOT,'c59');gate.need(guard() is True,'expired boot-bound handoff');r['phase']='prior_controls';raw=[]
        for key in ('c52','c53','c56'):
            root=Path('/home/h3-convrot-i8-e2e20261210'+key);gate.need(c.private_dir(root),'unverified prior root');raw.append(c.read_small(root/'receipt.json',1<<20,private=True))
        controls(*raw,os.environ);r['prior_receipts_sha256']=[prior.P52,prior.P53,P56];r['caps']=dict(gate.CAPS);r['phase']='source_audit';r['source_sha256']={}
        for name,pin in {**gate.SOURCES,**EXTRA}.items():
            got=c.digest(c.read_small(ROOT/name,1<<20,private=True));r['source_sha256'][name]=got;gate.need(got==pin,'unexpected staged source: '+name)
        r['phase']='runtime';so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';gate.need(c.digest(c.read_small(so,4<<20))==gate.GOMP,'libgomp identity');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'))
        def callback(t,*_):
            import wide_encoder_lane as wide
            try:
                t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'})
                def publish(m):r['hidden_milestone_sha256']=_publish(c,ROOT,'01-hidden.json',dict(run_id=RUN,**m))
                wide.execute(t,guard,r,gate.CAPS,publish=publish,hidden_sink=lambda out,tags:_actual_refine(t,guard,r,out,tags));gate.need(r['hidden_milestone_sha256'] and r['refined_milestone_sha256'],'missing diagnostic milestone')
            except BaseException as exc:
                r.update(callback_error_type=type(exc).__name__,callback_error=str(exc)[:700],callback_location=[f'{Path(frame.filename).name}:{frame.name}:{frame.lineno}' for frame in traceback.extract_tb(exc.__traceback__)[-9:]]);raise
        c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),callback);gate.need(guard() is True and r['runtime']['process_math_modes_restored'] is True,'incomplete restore or expired lease');r.update(completed=True,phase='actual_encoder_and_refiner_complete')
    except Exception as exc:
        r.update(error_type=r.get('callback_error_type',type(exc).__name__),error=r.get('callback_error',str(exc)[:700]));c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.perf_counter()-st;c.write_new(ROOT/'receipt.json',gate.packed(r));return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
