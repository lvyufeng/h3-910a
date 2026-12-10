"""C48: separate in-process immutable-bytes candidate, no mmap/memfd. C46 was
rejected before any cache-hot observation. Use the original C46 admission and
station arithmetic; no edits to that runner, shared model, SDK or OS policy.
"""
import argparse,json,os,signal,statistics,time,warnings
from pathlib import Path
import cached_c46 as base, immutable_pack_cache as impl, lease_guard
c43=base.c43; c=base.common; RUN='e2e20261210c48'; ROOT=Path('/home/h3-convrot-i8-'+RUN)

def measure(t,n,lib,auth,r):
    gold=base.reference(c.read_generated(c43.ROOT/'receipt.json',131072,root=c43.ROOT));prior=Path('/home/h3-convrot-i8-e2e20261210c46');before=json.loads(c.read_generated(prior/'receipt.json',131072,root=prior));base.need(before['completed'] is False and before['phase']=='prime' and before['error']=='weights_io_failed','missing C46 reject')
    t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});c43.configure_fa(ROOT);ts=time.perf_counter();r['phase']='open_store';r['legs']={}
    with warnings.catch_warnings(),t.inference_mode(),c43.ls.open_store(t,n,lib,authorize=auth,workspace_reserve_bytes=4<<30,process_limit_bytes=14<<30,verify_upload=False) as st:
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*');x,md=c43.c39_fixture(t);t.npu.synchronize();r['initial_store_fixture_s']=time.perf_counter()-ts;base.need(st.stats['fills']==[1]*10+[0]*40,'initial slots')
        def walk(tag,policy,j=None):
            r['phase']=tag; base.need(auth(),'lease expired');s1=base.snap(st);w={};t.npu.synchronize();t.npu.reset_peak_memory_stats(0);t0=time.perf_counter();y=c43.run_chain(t,n,policy,x,md,w,anchor_c39=True);t.npu.synchronize();wall=time.perf_counter()-t0
            d=base.delta(s1,base.snap(st));base.check_words(w,gold);base.need(c43._words(t,y,md['live'])==gold[-1],'returned words');del y
            d.update(wall_s=wall,all_fifty_stations_match=True,final_live_words_sha256=gold[-1],peak_allocated=t.npu.max_memory_allocated(0),peak_reserved=t.npu.max_memory_reserved(0),projection_calls=w['projection_calls']);
            if j is not None:d['cache']=base.cache_gate(policy.receipt(),j)
            r['legs'][tag]=d;c.write_new(ROOT/('pass-'+tag+'.json'),json.dumps(d,sort_keys=True,allow_nan=False).encode());return d
        for tag in base.PHASES[:3]:walk(tag,st)
        with impl.cached_transients(st,worker_cache_bytes=base.PACK_BYTES,cohort_budget_bytes=base.COHORT,worker_count=1,host_reserve_bytes=base.HOST_RESERVE,authorize=auth) as policy:
            prime=walk('prime',policy,0)
            for j in (1,2):
                d=walk('hot_'+str(j),policy,j);base.need(d['cache']['entries_sha256']==prime['cache']['entries_sha256'],'entry identities changed')
        base.need(policy.cache.closed and not policy.cache.entries and policy.cache.bytes==0 and st._plan.contents==list(range(10))+[None],'cache not restored');r['closed_and_released_before_restore']=True
        for tag in base.PHASES[-2:]:walk(tag,st)
        base.need(tuple(r['legs'])==base.PHASES and st.stats['fills']==[1]*10+[8]*40 and auth(),'incomplete eight-walk comparison');r['median_s']={k:statistics.median(r['legs'][f'{k}_{i}']['wall_s'] for i in (1,2)) for k in ('baseline','hot','restored')}
        r.update(staging_h2d_bytes=st.stats['h2d_bytes'],phase='cache_aba_completed',completed=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',required=True,action='store_true');p.parse_args();c.check_private_runtime_root(ROOT,__file__);base.need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term)
    r=dict(run_id=RUN,completed=False,phase='gate',full_clip=False,cuda_compared=False,c43_reference_sha256=base.C43_RECEIPT,cache_storage='immutable process-local packed bytes; temporary writable source only for H2D',timing_scope='two measured 50-block walks per leg, M1024 C43 fixture, same per-layer readbacks, per-visit H2D, no sampler/heads/clip; warmup and cache prime separate');start=time.perf_counter()
    try:
        auth=lease_guard.c48_guard(ROOT);base.need(auth(),'gate');c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,auth,r))
    except Exception as e:
        import traceback;r.update(completed=False,error_type=type(e).__name__,error=str(e)[:550]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['attempt_wall_s']=time.perf_counter()-start;c.write_new(ROOT/'receipt.json',(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n').encode());return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
