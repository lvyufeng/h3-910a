"""C60: exact same global-attention problem, one physical Q tile plan, block0 only.
No windowing, truncation, approximation or profiling of device instructions. No
compile/host contact on import. C57 control; one private candidate build only.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,math,os,signal,statistics,sys,time,traceback,warnings
from contextlib import contextmanager
from pathlib import Path
if __package__:from . import c57_breakdown as b
else:import c57_breakdown as b
c,prev,ref,lb=b.c,b.prev,b.ref,b.lb
RUN='e2e20261210c60';ROOT=Path('/home/h3-convrot-i8-'+RUN)
SOURCE=12992;PHYS=13440;LIVE=12990;HEADS=56;D=128;BR=128;BC=224;CORES=32
CAND='b1_h56_n13440_d128_br128_bc224_c32_k12990_v3'
C57_SHA='9afbfa4d9cdfddd221884a2c7af4d0a4313fbafa7e4a86cfa9a025f4613d2fbc'
need=b.need

def save(tag,data):
    raw=(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+'\n').encode();need(len(raw)<=131072,'oversized receipt');c.write_new(ROOT/(tag+'.json'),raw)

def geometry(m=SOURCE,n=PHYS,live=LIVE,br=BR,bc=BC):
    need((m,n,live,br,bc)==(12992,13440,12990,128,224) and n%br==n%bc==m%112==m%bc==0,'unregistered tile geometry');return dict(logical_rows=m,physical_rows=n,valid_key_rows=live,extra_rows=n-m,all_masked_keys=n-live,q_blocks=n//br,kv_blocks=n//bc,baseline_kv_blocks=m//bc,baseline_q_blocks=m//112)

def baseline(fa):
    n=fa._kernel_sequence_length(SOURCE,D,enabled=fa._USE_TILE_PADDING);key=fa._kernel_cache_key(1,HEADS,n,D,fa.pick_tile(n,128),fa.pick_tile(n,304),fa._runtime_core_budget(),LIVE)
    need(n==SOURCE and key==prev.FA_NAME and Path(fa._KERNEL_DIR)==ROOT/'fa_cache' and not fa._CACHE,'control cache or runtime plan drift')
    orig=b.ROOT/'fa_cache'/key;dst=ROOT/'fa_cache'/key;dst.mkdir(parents=True,mode=0o700)
    for ext,sha in prev.FA_PINS.items():
        name=key+'.'+ext;raw=c.read_generated(orig/name,8<<20,root=b.ROOT);need(c.digest(raw)==sha,'C57 FA identity');c.write_new(dst/name,raw)

def build(fa,r):
    """Observe finalized TBE object after the original, unmodified mask installer.
    Never infer effective Br/Bc from a requested cap / cache filename alone.
    """
    need(fa._runtime_core_budget()==CORES and not (ROOT/'fa_cache'/CAND).exists(),'wrong hardware or reused candidate');instances=[];old=fa._install_key_sequence_limit
    def observe(i,limit):
        need(limit==LIVE and not instances,'unbound mask');old(i,limit);instances.append(i)
    env={k:os.environ.get(k) for k in ('FA_BR','FA_BC')};path=list(sys.path);fa._install_key_sequence_limit=observe;start=time.perf_counter()
    try: obj,sym,bd=fa._build(1,HEADS,PHYS,D,br_cap=BR,bc_cap=BC,key_seq_limit=LIVE)
    finally:
        fa._install_key_sequence_limit=old;sys.path[:]=path
        for k,v in env.items():
            if v is None:os.environ.pop(k,None)
            else:os.environ[k]=v
        r['build_wall_s']=time.perf_counter()-start
    need(len(instances)==1,'no newly built masked kernel');i=instances.pop();r.update(effective_Br=int(i.Br),effective_Bc=int(i.Bc),effective_Tr=int(i.Tr),effective_Tc=int(i.Tc));del i
    need((r['effective_Br'],r['effective_Bc'],r['effective_Tr'],r['effective_Tc'])==(BR,BC,PHYS//BR,PHYS//BC),'compiler changed physical problem')
    stem=ROOT/'fa_cache'/CAND/CAND;need(Path(obj)==stem.with_suffix('.o') and sym==CAND+'__kernel0' and 0<bd<=CORES,'wrong returned candidate binary');binary=c.read_generated(Path(obj),8<<20,root=ROOT);raw=c.read_generated(stem.with_suffix('.json'),65536,root=ROOT);md=json.loads(raw);sha=c.digest(binary)
    need(md['sha256']==sha and md['kernelName']==sym and md['blockDim']==bd and md['fa910a_key_seq_limit']==LIVE and md['fa910a_kernel_version']==3,'candidate object/meta binding');r.update(object_sha256=sha,metadata_sha256=c.digest(raw),symbol=sym,block_dim=bd,object_bytes=len(binary));return obj,sym,bd

def raw_words(t,out):
    # Exact, before the block reshapes FA or rounds to BF16. Host audit only,
    # at most one transfer chunk per head. No activation leaves this process.
    import numpy as np
    need(out.device==t.device('npu:0') and out.dtype==t.float16 and tuple(out.shape)==(1,HEADS,SOURCE,D),'wrong FA return');arr=np.empty((HEADS,SOURCE,D),'<u2')
    for h in range(HEADS):arr[h]=out[0,h].detach().cpu().contiguous().numpy().view('<u2')
    return arr

def word_proof(np,actual,expected,live):
    need(actual.dtype==np.dtype('<u2') and expected.dtype==actual.dtype and actual.shape==expected.shape and actual.ndim==3 and 0<live<=actual.shape[1],'invalid raw proof inputs');allhash=hashlib.sha256();livehash=hashlib.sha256();padhash=hashlib.sha256();bad=[0,0];nonfinite=0
    for a,e in zip(actual,expected):
        allhash.update(a);livehash.update(a[:live]);padhash.update(a[live:]);bad[0]+=int(np.count_nonzero(a[:live]!=e[:live]));bad[1]+=int(np.count_nonzero(a[live:]!=e[live:]));nonfinite+=int(np.count_nonzero((a&0x7c00)==0x7c00))
    return dict(all_sha256=allhash.hexdigest(),live_sha256=livehash.hexdigest(),original_pad_sha256=padhash.hexdigest(),all_words=actual.size,live_differences=bad[0],original_pad_differences=bad[1],nonfinite_words=nonfinite,exact=(not any(bad) and nonfinite==0))

def choose(legs):
    med=statistics.median; ms={k:dict(block_ms=med(v['block_ms']),fa_ms=med(v['fa_ms'])) for k,v in legs.items()};a,b,z=[ms[k] for k in ('baseline','candidate','restored')];better=b['block_ms']<min(a['block_ms'],z['block_ms']) and b['fa_ms']<min(a['fa_ms'],z['fa_ms']);separated=all(max(legs['candidate'][metric])<min(min(legs['baseline'][metric]),min(legs['restored'][metric])) for metric in ('block_ms','fa_ms'))
    return dict(medians=ms,median_faster_than_both=better,nonoverlapping_sample_ranges=separated,decision='Keep_for_fixture_only' if better and separated else 'Retain_baseline',no_stack_or_clip_claim=True)

def measure(t,npu,lib,auth,r):
    import conditioning as con
    import numpy as np
    need(auth(),'expired before runtime');t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});fa=ref.c43.configure_fa(ROOT);r['geometry']=geometry();old=c.read_generated(b.ROOT/'receipt.json',131072,root=b.ROOT);need(c.digest(old)==C57_SHA and json.loads(old)['completed'] is True,'C57 reference receipt');gold,words,historical=b.golds(c.read_generated(prev.ROOT/'receipt.json',131072,root=prev.ROOT),c.read_generated(ref.ROOT/'03-full-block0.json',131072,root=ref.ROOT));baseline(fa);r.update(c57_receipt_sha256=C57_SHA,control_objects_sha256=prev.FA_PINS)
    r['phase']='private_prebuild';need(auth(),'expired before build');spec=build(fa,r.setdefault('candidate_build',{}));save('01-build',r['candidate_build']);ck=(1,HEADS,PHYS,D,CORES,LIVE);need(ck not in fa._CACHE,'candidate cache collision');fa._CACHE[ck]=spec  # particular private shape; never replace baseline entry
    try:
        r['phase']='prepare_fixture';kw,tags,proof=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kw['input_ids'],tags,proof);del kw,tags;r['packing']=p.receipt();ref.check_plan(r['packing']);ng=t.npu
        with warnings.catch_warnings(),t.inference_mode(),ref.c43.ls.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False) as st:
            warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');io=ref._head(st,t,auth);h,md,clocks=prev.fixture(t,p,io);del io;co,si,tv,seg,live=prev.prepare_inputs(t,st,h,md);need(tuple(md['times'])==tuple(historical['model_times']) and tuple(clocks)==tuple(historical['head_role_times']) and live==LIVE,'fixture clock drift');fills=list(st.stats['fills']);h2d=st.stats['h2d_bytes'];r['fixture_seed']=ref.SEED;r['model_times']=md['times'];r['head_role_times']=clocks;r['memory_admission']=ref.c43.ls._memory(t,lb.workspace_bytes(SOURCE,PHYS),ref.RESERVE,ref.LIMIT)
            def release_scratch():
                ng.synchronize();fa._SCRATCH.clear();fa._PAD_BUFFERS.clear();ng.empty_cache()
            def budget():
                q=ng.max_memory_reserved(0);need(q<=ref.LIMIT,'20GiB cap exceeded');return dict(peak_allocated=ng.max_memory_allocated(0),peak_reserved=q)
            def run(candidate,*,verify=False,poison=False):
                need(auth(),'expired lease');capture=[];elapsed=[]
                def att(q,k,v,n_pad):
                    need(not elapsed and n_pad==2 and all(tuple(x.shape)==(1,HEADS,SOURCE,D) and x.dtype==t.float16 and x.device==t.device('npu:0') for x in (q,k,v)),'wrong global attention');ng.synchronize();ts=time.perf_counter_ns()
                    if candidate:
                        need(fa._CACHE.get(ck)==spec,'refuse fallback or wrong Bc');pq,pk,pv=fa._pad_qkv(q,k,v,PHYS)
                        if poison:pk[:,:,LIVE:,:].fill_(7.);pv[:,:,LIVE:,:].fill_(-11.)  # exercise all 450 masked keys, not just original 2
                        y=fa._flash_attention_core(pq,pk,pv,key_seq_limit=LIVE)[:,:,:SOURCE,:].contiguous()
                    else:y=fa.flash_attention_910a(q,k,v,n_pad=n_pad)
                    ng.synchronize();elapsed.append((time.perf_counter_ns()-ts)*1e-6);capture.append(y);return y
                with st.layer(0) as layer:y,sts,count=lb._once(t,layer,h,co,si,tv,seg,LIVE,att,tile=lb.TILE,collect=verify,poison=poison)
                need(len(elapsed)==1 and count==dict.fromkeys(lb.OPS,13),'lost global FA or projections');return y,sts,capture[0],elapsed[0]
            def output(y):return {'live_sha256':lb._proof(t,y,LIVE),'all_sha256':lb._proof(t,y,SOURCE)}
            r['admission']={};reference=None;failures=[]
            for key,candidate in [('baseline',False),('candidate',True),('restored',False)]:
                release_scratch();ng.reset_peak_memory_stats(0);r['phase']='admit_'+key;row=r['admission'][key]={}
                for tag,poison in [('clean',False),('poison',True)]:
                    y,sts,fo,_=run(candidate,verify=not poison,poison=poison);obs=raw_words(t,fo);del fo
                    if reference is None:reference=obs
                    rawproof=word_proof(np,obs,reference,LIVE);del obs;got=output(y);del y
                    ok=rawproof['exact'] and got==words and (poison or sts==gold);row[tag]=dict(raw_fa=rawproof,stations=sts,block_output=got,passed=ok,**budget());save('admit-'+key+'-'+tag,row[tag]);
                    if not ok:failures.append(key+'/'+tag)
                # If candidate differed still measure NO timings; restore and verify first.
            r['mismatched_proofs']=failures;need(not failures,'unqualified words or mask; restored checked; no timing')
            legs=r['legs']={}
            for key,candidate in [('baseline',False),('candidate',True),('restored',False)]:
                r['phase']='timing_'+key;release_scratch();ng.reset_peak_memory_stats(0);r0=time.perf_counter();y,_,fo,_=run(candidate);ng.synchronize();warm=time.perf_counter()-r0;del y,fo;row=legs[key]=dict(warmup_s=warm,block_ms=[],fa_ms=[],checked_calls=0)
                for _ in range(3):
                    ng.synchronize();start=time.perf_counter_ns();y,_,fo,fms=run(candidate);ng.synchronize();end=time.perf_counter_ns();row['block_ms'].append((end-start)*1e-6);row['fa_ms'].append(fms);rawproof=word_proof(np,raw_words(t,fo),reference,LIVE);got=output(y);del fo,y;row['last_raw_fa']=rawproof;row['last_block_words']=got;need(rawproof['exact'] and got==words,'timed output changed');row['checked_calls']+=1
                row.update(**budget());save('leg-'+key,row)
            r['summary']=choose(legs);r['staging']=st.stats;need(auth() and st.stats['fills']==fills and st.stats['h2d_bytes']==h2d,'lease or resident store changed');release_scratch()
    finally:fa._CACHE.pop(ck,None)
    r.update(completed=True,phase='exact_paired_block0_complete')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--diagnostic',action='store_true',required=True);ap.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term)
    r=dict(run_id=RUN,completed=False,phase='gate',full_clip=False,cuda_compared=False,scope='C51 primary shape/clock/seed; complete dense block0. Raw FP16 all 12992 rows, distinct valid/2-pad word counts and poison controls. Medians over 3 synchronized samples per leg. FA span includes physical padding, packing, scale, kernel and visible slice, not pure kernel time. No real clip/stack throughput.');start=time.perf_counter()
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c60');need(auth(),'no C60 admission');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'OMP identity');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:r.update(completed=False,error_type=type(e).__name__,error=str(e)[:500]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_s']=time.perf_counter()-start;save('receipt',r);return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
