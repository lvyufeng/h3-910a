"""C55 private real primary-geometry block0: C51 fixture, retained C41 QKV vs dense.
No kernel construction; no sampler/text-refiner/media/clip or 50-block speed claim.
True C31 prompt/PNG packing and stock clocks; C51 post-refiner/media values synthetic.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,math,os,signal,statistics,sys,time,traceback,warnings
from pathlib import Path
if __package__:
    from . import fused_long_qkv as fq, c51_long as ref
else:
    import fused_long_qkv as fq, c51_long as ref
c=ref.common;lb=ref.lb;ls=ref.c43.ls;lane=lb.lane
RUN='e2e20261210c55';ROOT=Path('/home/h3-convrot-i8-'+RUN)
FA_NAME='b1_h56_n12992_d128_br112_bc224_c32_k12990_v3'
FA_PINS={'json':'8067f512f4d7dff3eca1fc96550eb47df798f3d6f779c65471ed42a0a62f8ae7','o':'9af2d0f9826f9f2f960d1d22b6c4d3b7dc85da5463e2e2c9d8ff51d32ee45bb2'}
C51_BLOCK='4e6f9c39cf87645dc97fa7445771b633daced9b29e54e55abb1b4cd6e0eef2ab'

def save(tag,r):
    b=(json.dumps(r,indent=2,allow_nan=False,sort_keys=True)+'\n').encode();fq.need(len(b)<131072,'oversize receipt');c.write_new(ROOT/(tag+'.json'),b)

def check_gold(raw):
    fq.need(c.digest(raw)==C51_BLOCK,'wrong original C51 block0 receipt');r=json.loads(raw)
    fq.need((r['depth'],r['live'],r['m'],r['pad_keys'],r['ntiles'],r['global_attention_calls'])==(1,12990,12992,2,13,1) and r['projection_tile_calls']==dict.fromkeys(lb.OPS,13) and r['layers'][0]['live_output_sha256']==r['first_stations']['block_output'],'C51 station metadata')
    return r['first_stations']

def prepare_fa(fa,live,m):
    """Materialize only two pin-checked artifacts into the new private FA cache.
    Match the actual wrapper's dynamic key before any attention call; never let it
    build a missing shape. Caller only passes one admitted geometry and mask.
    """
    n=fa._kernel_sequence_length(m,lb.D,enabled=fa._USE_TILE_PADDING);cores=fa._runtime_core_budget();key=fa._kernel_cache_key(1,lb.HEADS,n,lb.D,fa.pick_tile(n,128),fa.pick_tile(n,304),cores,live)
    fq.need(key==FA_NAME and Path(fa._KERNEL_DIR)==ROOT/'fa_cache' and not fa._CACHE,'unprobed FA target or nonempty cache')
    src=ref.ROOT/'fa_cache'/key;dest=ROOT/'fa_cache'/key;dest.mkdir(parents=True,mode=0o700,exist_ok=False)
    for ext,sha in FA_PINS.items():
        name=key+'.'+ext;b=c.read_generated(src/name,8<<20,root=ref.ROOT);fq.need(c.digest(b)==sha,'historical masked FA changed');c.write_new(dest/name,b)
    return key

def timing_result(samples):
    fq.need(len(samples)>=3 and all(math.isfinite(v) and v>0 for v in samples),'incomplete/nonpositive timing samples')
    return {'sync_wall_samples_s':samples,'median_s':statistics.median(samples)}

def fixture(t,p,io):
    """Exactly C51 input-generation order/dtype/seed and nonlinear clocks."""
    dev=t.device('npu:0');g=t.Generator(device='cpu').manual_seed(ref.SEED);dims=[(p.layout.text,5376),(p.layout.cond,96),(p.layout.audio,32),(p.layout.video,96)]
    ins=[(t.randn(sh,device='cpu',generator=g,dtype=t.float32).to(dev)*.125).contiguous() for sh in dims]
    sigma=.437;base=sigma/(12.+sigma*(1.-12.));ts=(1.-sigma,1.-3.*base/(1.+2.*base),.999);md,clocks=p.step(*ts,p.position_on(dev));h=io.embed(p.layout,*ins);t.npu.synchronize();return h,md,clocks

def prepare_inputs(t,policy,h,md):
    live,seg,times,pos=(md[k] for k in ('live','segments','times','position_ids'));m=len(h);rows=fq.extents(live,m)
    fq.need((live,m)==(12990,12992) and rows==[(1024,1024)]*12+[(704,702)],'wrong primary geometry/tail'); ref.c43.validate_layout(m,live,times,seg)
    fq.need(h.device==t.device('npu:0') and tuple(h.shape)==(m,5376) and h.dtype==t.float32 and h.is_contiguous() and pos.dtype==t.float32 and pos.device==h.device and tuple(pos.shape)==(m,3) and bool(pos.isfinite().all()),'unexpected C51 input')
    for x in h.split(1024):fq.need(bool(x.isfinite().all()) and t.equal(x,lane._bf16_rne(t,x.contiguous(),False)),'nonfinite or non-BF16 embedding')
    table,inv=policy.global_aux('adaln_t_table'),policy.global_aux('rope.inv_freq');ang=(pos[:,:,None]*inv).reshape(m,48);co=lane._bf16_rne(t,ang.cos().contiguous(),False)[:,None,:];si=lane._bf16_rne(t,ang.sin().contiguous(),False)[:,None,:];tv=[]
    for tm in times:
        v=t.tensor(tm,device=h.device,dtype=t.float32)*1024.;i=min(math.floor(tm*1024),1023);tv.append(t.lerp(table[i],table[i+1],v-i))
    return co,si,t.stack(tv),seg,live

def measure(t,npu,lib,auth,r):
    import conditioning as con
    fq.need(auth(),'expired gate');t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});fa=ref.c43.configure_fa(ROOT);gold=check_gold(c.read_generated(ref.ROOT/'03-full-block0.json',131072,root=ref.ROOT));r['c51_block0_sha256']=C51_BLOCK
    r['phase']='packing';kw,tags,proof=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,proof);del kw,tags;r['packing']=p.receipt();ref.check_plan(r['packing']);r['tokenizer']=proof
    r['masked_fa_object']=prepare_fa(fa,p.layout.n-p.layout.pad,p.layout.n);r['masked_fa_sha256']=FA_PINS.copy();save('01-packing',r['packing']);r['phase']='open_verified_resident_store';start=time.perf_counter()
    with warnings.catch_warnings(),t.inference_mode(),ls.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False) as st:
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');r['store_open_s']=time.perf_counter()-start;r['staging']=st.stats;r['phase']='C51_embedding';io=ref._head(st,t,auth);h,md,clocks=fixture(t,p,io);del io;r.update(fixture_seed=ref.SEED,model_times=md['times'],head_role_times=clocks,entry_h2d_bytes=st.stats['h2d_bytes'],entry_fills=list(st.stats['fills']))
        # Smallest allowed C48 cap, no transient fill or 15GB payload for the permanent block0.
        with fq.ipc.cached_transients(st,worker_cache_bytes=fq.ipc.BLOCK_PAYLOAD,cohort_budget_bytes=fq.ipc.BLOCK_PAYLOAD+fq.ipc.WORKER_SCRATCH,worker_count=1,host_reserve_bytes=32<<30,authorize=auth) as policy, fq.registered(policy,authorize=auth,receipt=r.setdefault('fused_object',{})) as ad:
            co,si,tv,seg,live=prepare_inputs(t,policy,h,md);m=len(h);r['memory_admission']=ls._memory(t,lb.workspace_bytes(m,m),ref.RESERVE,ref.LIMIT);expected_rows=[a for a,_ in fq.extents(live,m)]
            def forward(fused,*,audited=False,poison=False):
                fq.need(auth(),'expired borrow');trace=[] if audited else None;calls=[]
                def attention(q,k,v,n_pad):
                    fq.need(not calls and n_pad==2 and tuple(q.shape)==tuple(k.shape)==tuple(v.shape)==(1,56,12992,128),'incorrect FA mask/geometry');calls.append(n_pad);return fa.flash_attention_910a(q,k,v,n_pad=n_pad)
                with ad.layer(0,fused=fused,trace=trace) as layer:
                    y,stations,counts=lb._once(t,layer,h,co,si,tv,seg,live,attention,tile=lb.TILE,collect=audited,poison=poison);fq.need(layer.calls==expected_rows and counts==dict.fromkeys(lb.OPS,13) and calls==[2],'wrong tiled projection or global FA coverage')
                return y,stations,trace
            def proof_y(y):return {'live_sha256':lb._proof(t,y,live),'all_sha256':lb._proof(t,y,m)}
            r['admission']={};expected=qtrace=None
            for tag,fused in [('dense',False),('fused',True),('restored',False)]:
                r['phase']='admit_'+tag;row=r['admission'][tag]={};y,sts,trace=forward(fused,audited=True);wh=proof_y(y);del y
                row.update(stations=sts,qkv_tile_hashes=trace,output_words=wh);fq.need(sts==gold and wh['live_sha256']==gold['block_output'],'C51 full-length word mismatch')
                if expected is None:expected,qtrace=wh,trace
                fq.need(wh==expected and trace==qtrace,'full QKV/block output drift');bad,_,_=forward(fused,poison=True);row['poison_live_sha256']=lb._proof(t,bad,live);del bad;fq.need(row['poison_live_sha256']==wh['live_sha256'],'masked K/V changed valid words');save('admit-'+tag,row)
            r['warm_aba']={}
            for tag,fused in [('dense',False),('fused',True),('restored',False)]:
                r['phase']='measure_'+tag;y,_,_=forward(fused);del y;t.npu.synchronize();t.npu.reset_peak_memory_stats(0);samples=[];row=r['warm_aba'][tag]={}
                for j in range(3):
                    t.npu.synchronize();start=time.perf_counter();y,_,_=forward(fused);t.npu.synchronize();samples.append(time.perf_counter()-start);fq.need(proof_y(y)==expected,'warm result differs');del y
                row.update(**timing_result(samples),peak_allocated=t.npu.max_memory_allocated(0),peak_reserved=t.npu.max_memory_reserved(0));fq.need(row['peak_reserved']<=ref.LIMIT,'HBM budget exceeded');save('warm-'+tag,row)
            r['immutable_borrow']=policy.receipt();fq.need(r['immutable_borrow']['payload_bytes']==0 and st.stats['h2d_bytes']==r['entry_h2d_bytes'] and st.stats['fills']==r['entry_fills']==[1]*10+[0]*40,'unexpected resident refill or transient cache use');fq.need(auth(),'expired on exit')
        fq.need(policy.cache.closed and st._plan.active is None,'policy not restored')
    r.update(completed=True,phase='complete_block0_only',dense_dispatch_restored=True,scope='resident full primary-geometry block0 synchronized with original lease/borrow and C41 pre-submit fences; setup, embedding, hashes and poison probes not timed; not full 50-layer or AV inference')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--diagnostic',action='store_true',required=True);ap.parse_args();c.check_private_runtime_root(ROOT,__file__);fq.need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'intent');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term)
    r={'run_id':RUN,'completed':False,'phase':'gate','full_clip':False,'cuda_compared':False,'built_new_objects':False};start=time.perf_counter()
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c55');fq.need(auth(),'lease gate');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';fq.need(c.digest(c.read_small(so,4<<20))==ref.OMP,'OMP identity');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:r.update(completed=False,error_type=type(e).__name__,error=str(e)[:550]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_s']=time.perf_counter()-start;save('receipt',r);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
