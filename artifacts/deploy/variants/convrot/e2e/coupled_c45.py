"""C45: connect the FP32 heads, real 50-block stack, and target AV outputs.
Single synthetic conditioning/timestep realization. No prompt encoder/refiner,
production geometry, sampler, decoder, or caller-visible AV latency. C43/C44
must have passed on this same lease before proceeding. Only summaries leave.
"""
from __future__ import annotations
import argparse,hashlib,json,math,os,signal,time,warnings
from pathlib import Path

RUN='e2e20261210c45';ROOT=Path('/home/h3-convrot-i8-'+RUN)
C43='a6e97c10dfaa5dc7b6161d86068792d05e67e3c6a81ae0fb9143fb9527d7b3db'
C44='5b48c3884f85c33735856d7d6340d9fff013ee9782c231f0eefe2c3020eaff51'

def need(v, why):
    if not v: raise ValueError(why)

def connected_receipts():
    import run_i8_micro as c
    for key,module,pin in [('c43','chain_c43',C43),('c44','dit_io',C44)]:
        old=Path('/home/h3-convrot-i8-e2e20261210'+key);need(c.private_dir(old),'invalid upstream root')
        need(c.digest(c.read_small(old/(module+'.py'),131072,private=True))==pin==c.digest(c.read_small(ROOT/(module+'.py'),131072,private=True)),'source mismatch '+module)
        d=json.loads(c.read_small(old/'receipt.json',262144,private=True));need(d.get('completed') is True and d.get('run_id')=='e2e20261210'+key,'prerequisite failed: '+key)
        if key=='c43':need(d['admission']['lease']['note']=='#30:e2e20261210c43' and d['final_live_words_sha256']=='8ced11130546254e4345274c5fdf581e2602b5f46c9784e2810c866802fdb313','unexpected C43 evidence')
        else:need(d['front']['words_checked']>0 and d['final']['dead_row_perturbation_word_exact'] and d['fp32_witness']==1 and d['full_sha256']=='e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a','unadmitted C44')

def digest(t):return hashlib.sha256(t.detach().contiguous().cpu().numpy()).hexdigest()

def run(t,npu,lib,auth,r):
    import chain_c43 as chain, real_block_c39 as c39, layer_staging as staging, dit_io
    bp=staging.bp;t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});chain.configure_fa(ROOT)
    dev=t.device('npu:0');layout=dit_io.Layout(text=105,cond=112,audio=224,video=560,pad=23)
    sigma=.437;base=sigma/(12.+sigma*(1.-12.));times=(1.-sigma,1.-3.*base/(1.+2.*base),.999);r['full_sha256']=bp.FULL_SHA
    need(auth(),'lease');start=time.perf_counter()
    with warnings.catch_warnings(),t.inference_mode():
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*')
        t.npu.reset_peak_memory_stats(0);r['phase']='open_store';
        with staging.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=4<<30,process_limit_bytes=14<<30,verify_upload=False) as store:
            r['staging']=store.stats;r['store_ready_s']=time.perf_counter()-start
            # Read the already-verified emitter's SAME open descriptor. Recheck
            # inode, stamped header and full offset table; no second full hash.
            store._identity();fd=store._fd;header,off,_=bp.rq.read_header(fd,os.fstat(fd).st_size,expected_length=bp.pins.HEADER_SIZE,expected_sha=bp.pins.HEADER_SHA)
            ck=(fd,bp.rq.tensor_table(header,off,os.fstat(fd).st_size));io=dit_io.load_heads(t,ck,authorize=auth);store._identity()
            r['head_pins']={name:v[2] for name,v in dit_io.PINS.items()};r['phase']='produce_inputs';g=t.Generator(device='cpu').manual_seed(4512026)
            # Source of all rows is explicitly synthetic; CPU generates fixture only.
            def fixture(rows,width):return (t.randn((rows,width),generator=g,device='cpu',dtype=t.float32).to(dev)*.125).contiguous()
            txt,cond,aud,vid=[fixture(m,k) for m,k in [(105,5376),(112,96),(224,32),(560,96)]]
            r['input_sha256']={k:digest(v) for k,v in zip(('refined_text_fixture','prepared_keyframe_fixture','audio_latent_fixture','video_latent_fixture'),(txt,cond,aud,vid))};t.npu.synchronize();ts=time.perf_counter()
            x=io.embed(layout,txt,cond,aud,vid);t.npu.synchronize();r['front_s']=time.perf_counter()-ts
            pos=t.tensor(c39.positions(),dtype=t.float32,device=dev);md=dict(live=c39.LIVE,segments=c39.SEG,position_ids=pos,times=times);need(tuple(x.shape)==(1024,5376),'wrong front shape');xhash=chain._words(t,x,c39.LIVE)
            r['phase']='50_connected_blocks';stage=r['chain']={};ts=time.perf_counter();y=chain.run_chain(t,npu,store,x,md,stage,anchor_c39=False);t.npu.synchronize();r['stack_including_transient_staging_and_station_checks_s']=time.perf_counter()-ts
            need(auth() and xhash==stage['initial_live_words_sha256'] and chain._words(t,y,c39.LIVE)==stage['final_live_words_sha256'] and xhash!=stage['final_live_words_sha256'],'front/stack/final boundary');need(store.stats['fills']==[1]*50 and all(v==50 for v in stage['projection_calls'].values()),'wrong coverage')
            r['phase']='two_raw_target_heads';ts=time.perf_counter();video,audio=io.finish(layout,y,times);t.npu.synchronize();r['final_s']=time.perf_counter()-ts
            need(tuple(video.shape)==(560,96) and tuple(audio.shape)==(224,32),'target shapes');r['outputs']={}
            for name,o in [('raw_video',video),('raw_audio',audio)]:
                need(o.device==dev and o.dtype==t.float32 and bool(o.isfinite().all()) and float(o.abs().max())>0,'degenerate '+name)
                r['outputs'][name]={'shape':list(o.shape),'sha256':digest(o),'rms':float(o.square().mean().sqrt()),'max_abs':float(o.abs().max())}
            # Alter rows no target head selects AFTER stack; both raw outputs
            # must remain byte-identical. This does not imply input conditioning
            # has no influence via attention inside the transformer.
            altered=y.clone();altered[:217].zero_();altered[c39.LIVE:].zero_();v2,a2=io.finish(layout,altered,times)
            need(digest(v2)==r['outputs']['raw_video']['sha256'] and digest(a2)==r['outputs']['raw_audio']['sha256'],'non-target head rows leaked');r['dead_head_row_check']=True
            # Four independent high precision scalar dot checks of the actual
            # modulated row and serialized FP32 weights; never a host model GEMM.
            h=io._modulated(layout,y,times);r['scalar_checks']=[]
            for name,o,offset in [('video',video,441),('audio',audio,217)]:
                w=io._a['final_layer.'+name+'_out.weight'];b=io._a['final_layer.'+name+'_out.bias']
                for row,col in ((0,0),(len(o)-1,o.shape[1]-1)):
                    a=h[offset+row].cpu().tolist();q=w[col].cpu().tolist();products=[u*v for u,v in zip(a,q,strict=True)];bias=float(b[col]); err=abs(math.fsum([*products,bias])-float(o[row,col]));bound=max(1e-8,3e-6*(math.fsum(map(abs,products))+abs(bias)));need(err<=bound,'head scalar check');r['scalar_checks'].append([name,row,col,err,bound])
            need(auth() and store.stats['d2h_audit_bytes']==0,'unexpected staging audit or lease');store._identity()
            r.update(peak_allocated=t.npu.max_memory_allocated(0),peak_reserved=t.npu.max_memory_reserved(0),coupled_audited_total_s=time.perf_counter()-start,phase='coupled_forward_complete',model_stack_calls=1)

def main():
    import run_i8_micro as c,lease_guard as guard
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term)
    r=dict(run_id=RUN,completed=False,phase='check_gate',full_clip=False,production_admitted=False,sampler_nfe_measured=False,cuda_compared=False,scope='one synthetic post-refiner/prepared-media forward through actual input projections, all 50 blocks, actual final dual logits, no latent update or decode')
    try:
        auth=guard.c45_guard(ROOT);need(auth(),'gate');connected_receipts();c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:run(t,n,lib,auth,r));r['completed']=True
    except Exception as e:
        import traceback;r.update(completed=False,error_type=type(e).__name__,error=str(e)[:550]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    c.write_new(ROOT/'receipt.json',(json.dumps(r,allow_nan=False,sort_keys=True,indent=2)+'\n').encode());return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
