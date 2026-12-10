"""C51: one full-geometry, connected H3 ConvRot diagnostic on physical 910A 0.
Real C31 PNG pair / C47 text presentation / C49 packed metadata, but *synthetic*
post-refiner and prepared-media values at a single illustrative timestep. Not
text conditioning, sampling, an AV clip, a reference CUDA run or warmed service
latency. No cache or host matrix multiply, compile locally, or weight relay.

Use full_step() for a future explicitly authorized scheduler diagnostic. It
returns positive raw target logits, not a latent update or signed slope. Caller
owns the true clock table, NFE, inputs and condition noise. CLI only --diagnostic.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,os,signal,sys,time,warnings
from pathlib import Path

if __package__:
    from . import chain_c43 as c43, long_block as lb, packed_fl2va as pf, dit_io as dit
else:
    import chain_c43 as c43, long_block as lb, packed_fl2va as pf, dit_io as dit

RUN='e2e20261210c51';ROOT=Path('/home/h3-convrot-i8-'+RUN);common=c43.common
OMP='611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43'
LIMIT=20<<30;RESERVE=3<<30;SEED=5112026
PACK_PINS={'input_ids_sha256':'507e8055b7cb3d599e5643c1ce6319bb9bd2358ba2235313ef078a28ffa09043','presentation_tags_sha256':'531108c31479259d96027d49aa98fb4ef94ec7965ba48f292a025c9421958216','fp32_position_sha256':'f956fc2ed4330489585f2d954388418bb8ef169d95e29cf1c235bdff67f72074','fp64_position_sha256':'7a4c535316a31e8d13832c79d4652d6adc725c66c4a92be41826fb7b026c5ea0','packed_tags_sha256':'234ea75c919647a03f47b80c83c7dd00d293fc22ea6b63ae3b588b9287ecbcec','target_video_pos_sha256':'bfa3d7d85e694607ba6ac31e6099658edb94ef7b18fe77c58f9ad4d361f29729','audio_pos_sha256':'a385ad526657326ee02c063093dd06162beb4a82a176f2351187a1a7c5c24ef6','update_mask_sha256':'6bb84e212cd39a07c36f6616d97e7848728810db66b39e6bf95d94b1958cb9c0'}

def need(ok,msg):
    if not ok:raise ValueError(msg)

def _record(tag,data):
    raw=(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();need(len(raw)<131072,'oversize summary');common.write_new(ROOT/(tag+'.json'),raw)

def check_plan(r):
    need(all(r.get(k)==v for k,v in PACK_PINS.items()) and r['cu_seqlens']==[0,12990,12992] and [r[k] for k in ('presentation_rows','presentation_visual_tag_rows','cond_rows','audio_rows','video_rows','pad_rows')]==[734,704,700,356,11200,2] and (r['width'],r['height'],r['frames'],r['fps'])==(800,448,107,24),'different primary packed fixture')

def fp32_receipt(torch,x):
    need(x.device==torch.device('npu:0') and x.dtype==torch.float32 and x.ndim==2,'expected FP32 NPU output matrix');h=hashlib.sha256()
    for i in range(0,len(x),256):
        rows=x[i:i+256].detach();need(bool(rows.isfinite().all()),'nonfinite FP32 result');h.update(rows.to('cpu').contiguous().numpy())
    return dict(shape=list(x.shape),dtype='FP32',sha256=h.hexdigest(),finite=True)

def _head(store,torch,auth):
    ls=c43.ls;bp=ls.bp;store._identity();fd=store._fd;h,off,_=bp.rq.read_header(fd,os.fstat(fd).st_size,expected_length=bp.pins.HEADER_SIZE,expected_sha=bp.pins.HEADER_SHA);ck=(fd,bp.rq.tensor_table(h,off,os.fstat(fd).st_size));io=dit.load_heads(torch,ck,authorize=auth);store._identity();return io

def _call_hidden(torch,engine,io,packed,hidden,md,clocks,report,*,verify):
    report['phase']='full_backbone';r=report['backbone']={};begin=time.perf_counter();last=engine.run(hidden,md,r,depth=50,verify=verify);torch.npu.synchronize();report['audited_full_stack_s']=time.perf_counter()-begin
    n=packed.layout.n;ntiles=(n+lb.TILE-1)//lb.TILE;need(r['depth']==r['global_attention_calls']==50 and len(r['layers'])==50 and r['valid_keys']==n-packed.layout.pad and r['projection_tile_calls']==dict.fromkeys(lb.OPS,ntiles*50),'incomplete FA/projection coverage')
    if verify:
        need(r['layers'][-1]['live_output_sha256']==lb._proof(torch,last,md['live']),'returned full geometry output changed')
        report['final_live_words_sha256']=r['layers'][-1]['live_output_sha256']
    report['phase']='both_final_heads';begin=time.perf_counter();v,a=io.finish(packed.layout,last,clocks);torch.npu.synchronize();report['final_heads_s']=time.perf_counter()-begin
    need(tuple(v.shape)==(packed.layout.video,96) and tuple(a.shape)==(packed.layout.audio,32),'wrong target logits geometry');report['video_logits']=fp32_receipt(torch,v);report['audio_logits']=fp32_receipt(torch,a);report['phase']='returned_raw_positive_logits';return v,a

def full_step(torch,engine,io,packed,position,refined_text,prepared_cond,audio,video,t_video,t_audio,imgvid_cond_noise_aug,report,*,verify=True):
    """Embed provided resident true/synthetic rows and run one positive raw model call.

    `engine` is a lease-checked admitted_long() engine that has passed admit_stack;
    `io` holds pinned C44 FP32 islands, `packed` is packed_fl2va.prepare(),
    `position` is its once-uploaded position_on('npu:0'), and model clocks aren't
    sigmas. Returned NPU (video,audio) are FP32 target-only raw logits. Neither
    this method nor the diagnostic performs or counts a scheduler update.
    """
    md,clocks=packed.step(t_video,t_audio,imgvid_cond_noise_aug,position);report['model_clock_rows']=md['times'];report['head_role_times']=clocks;report['phase']='input_heads'
    begin=time.perf_counter();h=io.embed(packed.layout,refined_text,prepared_cond,audio,video);torch.npu.synchronize();report['embed_s']=time.perf_counter()-begin
    return _call_hidden(torch,engine,io,packed,h,md,clocks,report,verify=verify)

def measure(t,npu,lib,auth,r):
    import conditioning as con
    need(auth(),'expired named lease');dev=t.device('npu:0');t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});c43.configure_fa(ROOT);r['phase']='tokenizer_pair';kw,tags,proof=con.prepare_c31_text(authorize=auth);p=pf.prepare(t,kw['input_ids'],tags,proof);del kw,tags;r['tokenizer']=proof;r['packing']=p.receipt();check_plan(r['packing']);_record('01-packing',r['packing']);r['phase']='initial_load';beg=time.perf_counter()
    with warnings.catch_warnings(),t.inference_mode(),c43.ls.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=RESERVE,process_limit_bytes=LIMIT,verify_upload=False) as store:
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');r['staging']=store.stats;r['store_open_s']=time.perf_counter()-beg;io=_head(store,t,auth);r['head_weight_pins']={k:v[2] for k,v in dit.PINS.items()};r['phase']='small_block_differentials';g=t.Generator(device='cpu').manual_seed(SEED)
        def fixture(rows,k):return (t.randn((rows,k),device='cpu',generator=g,dtype=t.float32).to(dev)*.125).contiguous()
        # CPU produces ONLY the deterministic diagnostic fixture, never a
        # projection, BF16 requantization, normalization or model operation.
        inputs=[fixture(rows,k) for rows,k in [(p.layout.text,5376),(p.layout.cond,96),(p.layout.audio,32),(p.layout.video,96)]];pos=p.position_on(dev);sg=.437;bs=sg/(12.+sg*(1.-12.));ts=(1.-sg,1.-3.*bs/(1.+2.*bs),.999)
        md,clocks=p.step(*ts,pos);r.update(fixture_seed=SEED,synthetic_video_sigma=sg,model_times=md['times'],head_role_times=clocks);small=r['small_block_gate']={}
        with lb.admitted_long(t,npu,store,authorize=auth,process_limit_bytes=LIMIT,extra_reserve_bytes=RESERVE,report=small) as engine:
            _record('02-small-block0',small);r['phase']='full_length_block0';beg=time.perf_counter();h=io.embed(p.layout,*inputs);t.npu.synchronize();r['embed_s']=time.perf_counter()-beg;r['large_block0']={};one=engine.run(h,md,r['large_block0'],depth=1,verify=True);del one;t.npu.synchronize();_record('03-full-block0',r['large_block0'])
            r['phase']='small_50_gate';small50=r['small_stack_gate']={};engine.admit_stack(small50);_record('04-small-stack',small50)
            r['phase']='full_length_forward';partial=r['full_forward']={};v,a=_call_hidden(t,engine,io,p,h,md,clocks,partial,verify=True);need(partial['backbone']['first_stations']==r['large_block0']['first_stations'],'block0 differs on same full-length input');del v,a
            need(store.stats['fills']==[1]*10+[2]*40 and auth(),'incomplete or expired store');r['peak_allocated']=t.npu.max_memory_allocated(0);r['peak_reserved']=t.npu.max_memory_reserved(0);need(r['peak_reserved']<=LIMIT,'observed allocator budget exceeded');_record('05-full-forward',partial)
    r.update(completed=True,phase='complete_full_geometry_fixture')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args();common.check_private_runtime_root(ROOT,__file__);need(common.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');common.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid())).encode());signal.signal(signal.SIGTERM,common.stop_on_term)
    r=dict(run_id=RUN,completed=False,full_clip=False,cuda_compared=False,quality_accepted=False,phase='gate',conditioning_source='Actual C31 first/last PNG pair and positive text IDs/tags; synthetic post-refiner/cond/audio/video tensors. No text encoder/refiner, VAE-conditioned values, denoise update, or AV',scope='One positive M12992 real-weight diagnostic; control forwards and large block0 also executed; timings include audits and are not warmed service/clip P95.');start=time.perf_counter()
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c51');need(auth(),'C51 lease denied');so=common.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(common.digest(common.read_small(so,4<<20))==OMP,'OMP identity');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(common.RUNTIME/'omni'));common.with_checked_runtime(r,common.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:
        import traceback
        r.update(completed=False,error_type=type(e).__name__,error=str(e)[:500]);common.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_wall_s']=time.perf_counter()-start;_record('receipt',r);return int(not r['completed'])

if __name__=='__main__':sys.exit(main())
