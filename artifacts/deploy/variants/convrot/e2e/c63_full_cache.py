"""C63: source-only one-shot comparison of C48's immutable PACKED WEIGHTS.

One card, one private store, 10+1 unchanged. Same immutable C51 input, clocks,
exact full-mask FA object, warm FA path, all-layer audit, dense projection and
FP32 final heads in every timed call. Never caches outputs or activations. A
cold cache population pass is separate, not a B sample. No throughput/P95/AV.
Default two samples per leg; a one-sample plan is explicit BEFORE launch, never
selected in response to runtime, noise, errors, remaining time or observed speed.
"""
from __future__ import annotations
import argparse,ctypes,hashlib,json,os,signal,statistics,sys,time,warnings
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from . import c55_qkv as prev, cached_c46 as score, immutable_pack_cache as cache
else:
    import c55_qkv as prev, cached_c46 as score, immutable_pack_cache as cache
c,lb,ref=prev.c,prev.lb,prev.ref
RUN='e2e20261210c63';ROOT=Path('/home/h3-convrot-i8-'+RUN)
C51='75cb15c8ee3fce72bba96f9156624a109cb37907e3d448ec36a44a69e69f0fac'
SMALL='b1_h56_n1024_d128_br128_bc256_c32_k1001_v3'
FA={1024:(1001,ref.ROOT,SMALL,{'json':'d2d0c0227ba7516d29398871e48449913b81940859639a33a6209c124e8d2417','o':'45fef1d097dc10ea5005824a5a1c2a643e94d738c25245f04ea4ec0538b06088'}),12992:(12990,Path('/home/h3-convrot-i8-e2e20261210c57'),prev.FA_NAME,prev.FA_PINS)}
C48_ENTRIES='a532ace7aa2053bf6f1a097ab5d27afceabae4a6961557efd682114d5b9a7768'

def need(ok,reason):
    if not ok:raise ValueError(reason)

def save(name,d):
    raw=(json.dumps(d,sort_keys=True,allow_nan=False,indent=2)+'\n').encode();need(len(raw)<131072,'oversized bounded receipt');c.write_new(ROOT/(name+'.json'),raw)

def plan(n):
    need(type(n) is int and n in (1,2),'samples/leg must be fixed to one or two before launch')
    def names(k):return [f'{k}_{i+1}' for i in range(n)]
    return names('baseline')+['prime']+names('hot')+names('restored')

def gold(raw):
    need(c.digest(raw)==C51,'C51 raw receipt SHA mismatch');r=json.loads(raw);b=r['full_forward']['backbone'];f=r['full_forward'];ref.check_plan(r['packing'])
    need(r['completed'] is True and r['fixture_seed']==ref.SEED and (b['valid_keys'],b['m'],b['pad_keys'],b['depth'])==(12990,12992,2,50) and b['projection_tile_calls']==dict.fromkeys(lb.OPS,650),'wrong reference execution')
    hs=[row['live_output_sha256'] for row in b['layers']];need(len(hs)==50 and f['final_live_words_sha256']==hs[-1] and b['first_stations']['block_output']==hs[0] and [z['index'] for z in b['layers']]==list(range(50)),'incomplete reference layers')
    return dict(stations=b['first_stations'],layers=hs,logits={k:f[k] for k in ('video_logits','audio_logits')},times=r['model_times'],role_clocks=r['head_role_times'])

def numeric(r,g):
    need(r['depth']==r['global_attention_calls']==50 and (r['m'],r['valid_keys'],r['pad_keys'],r['ntiles'])==(12992,12990,2,13) and r['projection_tile_calls']==dict.fromkeys(lb.OPS,650),'wrong shape or projection count')
    need(r['first_stations']==g['stations'] and len(r['layers'])==len(g['layers'])==50,'block0 five-station or layer count mismatch');prev_h=g['stations']['input']
    for i,(row,h) in enumerate(zip(r['layers'],g['layers'])):
        need(row['index']==i and row['audited'] is True and row['previous_live_sha256']==prev_h and row['live_output_sha256']==h,'full layer '+str(i)+' differs from C51');prev_h=h

def admit_fa(fa):
    need(Path(fa._KERNEL_DIR)==ROOT/'fa_cache' and not fa._CACHE,'not a new FA context');receipt={}
    for m,(live,source,key,pins) in FA.items():
        n=fa._kernel_sequence_length(m,128,enabled=fa._USE_TILE_PADDING);cores=fa._runtime_core_budget();actual=fa._kernel_cache_key(1,56,n,128,fa.pick_tile(n,128),fa.pick_tile(n,304),cores,live)
        need(actual==key and n==m and cores==32,'FA layout/SoC not retained');dest=ROOT/'fa_cache'/key;dest.mkdir(parents=True,mode=0o700,exist_ok=False);pinned={}
        for ext,pin in pins.items():
            name=key+'.'+ext;b=c.read_generated(source/'fa_cache'/key/name,8<<20,root=source);need(c.digest(b)==pin,'retained FA pin mismatch');c.write_new(dest/name,b);pinned[ext]=b
        md=json.loads(pinned['json']);need(md['fa910a_key_seq_limit']==live and md['fa910a_kernel_version']==3 and type(md['blockDim']) is int and 1<=md['blockDim']<=cores,'masked object metadata')
        # Prepopulate only the known immutable handle recipe in the wrapper's
        # fresh private-process dict. The wrapper now short-circuits _build;
        # no missing-file compile fallback and no shared module/SDK file edit.
        fa._CACHE[(1,56,m,128,cores,live)]=(str(dest/(key+'.o')),key+'__kernel0',md['blockDim']);receipt[str(m)]={'key':key,'sha256':dict(pins),'block_dim':md['blockDim']}
    return receipt

@contextmanager
def policy_scope(engine,original,candidate,auth):
    need(auth() is True and engine.store is original and engine.stack_ok and not engine.busy and not engine.failed and not engine.closed,'not a validated original store')
    need(candidate.st is original and original._plan.active is None and not candidate.cache.closed,'wrong/unavailable candidate')
    engine.store=candidate
    try:yield
    finally:engine.store=original

def cache_snapshot(p,j):
    q=score.cache_gate(p.receipt(),j);need(q['entries_sha256']==C48_ENTRIES and q['temporary_copy_bytes']==(j+1)*score.PACK_BYTES and q['source_sha256']==ref.c43.ls.bp.FULL_SHA,'C48 materialization mismatch');return q

def select_summary(legs,n):
    need(list(legs)==plan(n),'incomplete/reordered warm A/B/A; no partial benchmark')
    values={k:[legs[f'{k}_{j+1}']['sync_full_step_s'] for j in range(n)] for k in ('baseline','hot','restored')};need(all(x>0 for xs in values.values() for x in xs),'nonpositive time')
    q={k:statistics.median(xs) for k,xs in values.items()};return dict(samples_per_leg=n,statistic='single sample/leg' if n==1 else 'median of two synchronized samples/leg',samples_s=values,baseline_hot_restored_s=q,prime_full_step_s=legs['prime']['sync_full_step_s'],before_to_hot=q['baseline']/q['hot'],restored_to_hot=q['restored']/q['hot'],no_tail_latency_estimate=True)

def measure(t,npu,lib,auth,r,n):
    import conditioning as con
    need(auth(),'lease');t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});fa=ref.c43.configure_fa(ROOT);r['retained_masked_fa']=admit_fa(fa);g=gold(c.read_generated(ref.ROOT/'receipt.json',131072,root=ref.ROOT));r['phase']='packing';kwargs,tags,proof=con.prepare_c31_text(authorize=auth);p=ref.pf.prepare(t,kwargs['input_ids'],tags,proof);del kwargs,tags;r['packing']=p.receipt();ref.check_plan(r['packing']);start=time.perf_counter();r['phase']='open_store'
    with warnings.catch_warnings(),t.inference_mode(),ref.c43.ls.open_store(t,npu,lib,authorize=auth,workspace_reserve_bytes=ref.RESERVE,process_limit_bytes=ref.LIMIT,verify_upload=False) as st:
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');r['store_open_s']=time.perf_counter()-start;io=ref._head(st,t,auth);h,md,clocks=prev.fixture(t,p,io);need(list(md['times'])==g['times'] and list(clocks)==g['role_clocks'],'C51 clock mismatch');r['phase']='small_admission';r['controls']={};r['legs']={}
        with lb.admitted_long(t,npu,st,authorize=auth,process_limit_bytes=ref.LIMIT,extra_reserve_bytes=ref.RESERVE,report=r['controls'].setdefault('small_block0',{})) as eng:
            # Warm global full-shape path and separately validate the exact
            # small *50-block* C43 stack (incl transient fills), outside A/B/A.
            r['phase']='full_block0_control';qq={};out=eng.run(h,md,qq,depth=1,verify=True);need(qq['first_stations']==g['stations'] and lb._proof(t,out,12990)==g['layers'][0],'full-length control differs');del out;r['controls']['full_block0']=qq
            r['phase']='small_stack_control';qq={};eng.admit_stack(qq);r['controls']['small_stack_final_sha256']=qq['layers'][-1]['live_output_sha256'];need(st.stats['fills']==[1]*50,'warmup staging coverage');r['control_exit_h2d_bytes']=st.stats['h2d_bytes'];save('controls',r['controls'])
            def walk(tag,j=None,policy=None):
                r['phase']=tag;need(auth(),'expired before '+tag);s0=score.snap(st);ng=t.npu;ng.synchronize();ng.reset_peak_memory_stats(0);w={};t0=time.perf_counter();y=eng.run(h,md,w,depth=50,verify=True);ng.synchronize();t1=time.perf_counter();v,a=io.finish(p.layout,y,clocks);ng.synchronize();t2=time.perf_counter()
                numeric(w,g);need(lb._proof(t,y,md['live'])==g['layers'][-1],'returned final residual');logits={'video_logits':ref.fp32_receipt(t,v),'audio_logits':ref.fp32_receipt(t,a)};need(logits==g['logits'],'C51 FP32 logits differ');del v,a,y
                d=score.delta(s0,score.snap(st));d.update(sync_full_step_s=t2-t0,sync_backbone_s=t1-t0,sync_heads_s=t2-t1,projection_tile_calls=w['projection_tile_calls'],global_attention_calls=w['global_attention_calls'],first_stations=w['first_stations'],observed_50_hashes=[a['live_output_sha256'] for a in w['layers']],logits=logits,peak_reserved=ng.max_memory_reserved(0),peak_allocated=ng.max_memory_allocated(0));need(d['peak_reserved']<=ref.LIMIT and auth(),'HBM/time limit')
                if policy is not None:
                    previous=before_cache[0];new=cache_snapshot(policy,j);d['cache_total']=new;d['cache_delta']={k:new[k]-previous[k] for k in previous};before_cache[0]={k:new[k] for k in previous}
                    need(d['cache_delta']['hits']==(160 if j else 0) and d['cache_delta']['misses']==(0 if j else 160) and d['cache_delta']['temporary_copy_bytes']==score.PACK_BYTES,'cache counters not per-pass')
                r['legs'][tag]=d;save('pass-'+tag,d)
            for j in range(1,n+1):walk('baseline_'+str(j))
            before_cache=[dict(hits=0,misses=0,hit_bytes=0,temporary_copy_bytes=0,cold_pack_freeze_verify_s=0.,temp_copy_and_h2d_sync_s=0.)]
            with cache.cached_transients(st,worker_cache_bytes=score.PACK_BYTES,cohort_budget_bytes=score.COHORT,worker_count=1,host_reserve_bytes=score.HOST_RESERVE,authorize=auth) as pol:
                with policy_scope(eng,st,pol,auth):
                    walk('prime',0,pol)
                    for j in range(1,n+1):walk('hot_'+str(j),j,pol)
            need(eng.store is st and pol.cache.closed and not pol.cache.bytes and not pol.cache.entries and st._plan.contents==list(range(10))+[None],'device/store/cache not restored');r['cache_released_before_restore']=True
            for j in range(1,n+1):walk('restored_'+str(j))
            need(st.stats['fills']==[1]*10+[2+3*n]*40 and st.stats['h2d_bytes']==r['control_exit_h2d_bytes']+(1+3*n)*score.H2D,'traffic/visit reconciliation');r['summary']=select_summary(r['legs'],n);r['staging']=st.stats
    need(auth(),'expired on exit');r.update(completed=True,phase='full_50_cache_aba_complete')

def main():
    pp=argparse.ArgumentParser(description=__doc__);pp.add_argument('--diagnostic',action='store_true',required=True);pp.add_argument('--samples-per-leg',type=int,choices=(1,2),default=2);args=pp.parse_args();tags=plan(args.samples_per_leg);c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',json.dumps(dict(run_id=RUN,pid=os.getpid(),samples_per_leg=args.samples_per_leg)).encode());signal.signal(signal.SIGTERM,c.stop_on_term);start=time.perf_counter();r=dict(run_id=RUN,completed=False,full_clip=False,cuda_compared=False,built_new_objects=False,c51_reference_sha256=C51,predeclared_samples_per_leg=args.samples_per_leg,predeclared_passes=tags,phase='gate',scope='Synthetic post-refiner/media values, actual C51 packed primary M12992 inputs; only prepacked host weights change. Timing covers 50 actual blocks and both FP32 heads, including original internal C51 layer hashes/finite checks and all H2D slot refills/fences; final numeric comparisons/readback and fixture/embed separately excluded. No clip/NFE/P95 claim.')
    try:
        import round43_cases as cases
        from round43_guard import verified
        need(cases.CASES['c63'][1:3]==(1080,1220),'incorrect C63 lease budget');auth=verified(ROOT,'c63');need(auth(),'gate');so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==ref.OMP,'OMP identity');_omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r,args.samples_per_leg))
    except Exception as e:
        import traceback
        r.update(completed=False,error_type=type(e).__name__,error=str(e)[:500]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_s']=time.perf_counter()-start;save('receipt',r);return int(not r['completed'])

if __name__=='__main__':sys.exit(main())
