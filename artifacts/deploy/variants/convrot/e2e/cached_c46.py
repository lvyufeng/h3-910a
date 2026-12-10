"""One private C46 single-910A 50-block host pack-cache A/B/A diagnostic.
One store / input / schedule / allocator and the same H2D per walk. In order:
uncached full warmup; A x2; full populate walk; B x2; close cache; restored A x2.
Setup, warmup and populate are reported separately. Finite checks, 50 live-row
activation fingerprints and stream synchronization are deliberately charged on
EVERY walk. No device-only latency, patched model, full-clip or parity claim.
Never relay weights/activations. An uncertain attempt is never replayed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import sys
import time
import warnings

if __package__:
    from . import chain_c43 as c43, host_pack_cache as cache
else:
    import chain_c43 as c43
    import host_pack_cache as cache

common=c43.common
RUN='e2e20261210c46'; ROOT=Path('/home/h3-convrot-i8-'+RUN)
C43_RECEIPT='a5c0fa8b49d9e118d58bf83e76d1569b0666f62a4b0938d78fd52948e3bc18c5'
N=50; OPS=['qkv','out','fc1','fc2']; H2D=15494369280; PACK_BYTES=15414067200; WORKERS=1; COHORT=16<<30; HOST_RESERVE=32<<30
PHASES=('warmup_uncached','baseline_1','baseline_2','prime','hot_1','hot_2','restored_1','restored_2')

def need(ok,msg):
    if not ok: raise ValueError(msg)

def record(tag,obj):
    raw=(json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+'\n').encode();need(len(raw)<=131072,'receipt too large');common.write_new(ROOT/(tag+'.json'),raw)

def reference(raw):
    need(hashlib.sha256(raw).hexdigest()==C43_RECEIPT,'original C43 receipt pin mismatch');r=json.loads(raw)
    need(r['run_id']==c43.RUN and r['completed'] is True and r['first_stations']==c43.PINS and r['projection_calls']==dict.fromkeys(OPS,N),'C43 reference not accepted')
    need(r['staging']['full_sha256']==c43.ls.bp.FULL_SHA and r['staging']['fills']==[1]*50,'C43 reference not same staging')
    need(r['m']==1024 and r['live']==1001 and len(r['layers'])==N,'C43 reference geometry')
    gold=[]; prev=c43.PINS['input']
    for i,row in enumerate(r['layers']):
        need(row['block']==i and row['initial_live_words_sha256']==prev and row['projection_calls']==OPS and row['changed_live_words'] is row['finite_all_rows'] is True,'invalid C43 layer')
        prev=row['output_live_words_sha256'];need(len(prev)==64,'invalid C43 hash');gold.append(prev)
    need(prev==r['final_live_words_sha256'] and gold[0]==c43.PINS['block_output'],'invalid C43 final hash')
    return tuple(gold)

def check_words(walk,gold):
    need(walk.get('first_stations')==c43.PINS and walk.get('initial_live_words_sha256')==c43.PINS['input'] and walk.get('projection_calls')==dict.fromkeys(OPS,N),'C43 input/first-layer/linear mismatch')
    need(len(walk['layers'])==len(gold)==N and walk['final_live_words_sha256']==gold[-1],'last digest/coverage')
    for i,(row,h) in enumerate(zip(walk['layers'],gold)):
        need(row['block']==i and row['projection_calls']==OPS and row['finite_all_rows'] is True and row['changed_live_words'] is True and row['initial_live_words_sha256']==(gold[i-1] if i else c43.PINS['input']) and row['output_live_words_sha256']==h,'C43 layer word mismatch at '+str(i))

def snap(store):
    s=store.stats
    return dict(fills=list(s['fills']),**{k:s[k] for k in ('h2d_bytes','d2h_audit_bytes','layout_read_pack_s','h2d_submit_sync_s','audit_s')})

def delta(before,after):
    need(len(before['fills'])==len(after['fills'])==50,'invalid fill count extent')
    d={k:after[k]-before[k] for k in after if k!='fills'}
    d['fills']=[a-b for b,a in zip(before['fills'],after['fills'])]
    need(d['fills']==[0]*10+[1]*40 and d['h2d_bytes']==H2D and d['d2h_audit_bytes']==0,'cache changed slot fills/traffic')
    return d

def cache_gate(snapshot,hot_count):
    need(snapshot['payload_bytes']==PACK_BYTES and snapshot['misses']==160 and snapshot['hits']==160*hot_count and snapshot['hit_bytes']==PACK_BYTES*hot_count and snapshot['bypass_fills']==0,'unexpected cache coverage')
    entries=snapshot['entries']; need(len(entries)==160 and sum(e['size'] for e in entries)==PACK_BYTES,'cache storage mismatch')
    need(len({(e['layer'],e['tensor']) for e in entries})==160 and {e['layer'] for e in entries}==set(range(10,50)),'bad cache entry coverage')
    digest=hashlib.sha256(json.dumps(entries,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {k:v for k,v in snapshot.items() if k!='entries'}|dict(entries_sha256=digest,entry_count=len(entries))

def measure(torch,npu,lib,guard,r):
    oldroot=c43.ROOT; raw=common.read_generated(oldroot/'receipt.json',131072,root=oldroot);gold=reference(raw)
    torch.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});c43.configure_fa(ROOT)
    started=time.perf_counter();r.update(phase='open_store',c43_reference_sha256=C43_RECEIPT,expected_hashes_50=gold,cache_plan=cache.cache_plan(worker_cache_bytes=PACK_BYTES,cohort_budget_bytes=COHORT,worker_count=1,host_reserve_bytes=HOST_RESERVE),legs={})
    with warnings.catch_warnings(),torch.inference_mode(),c43.ls.open_store(torch,npu,lib,authorize=guard,workspace_reserve_bytes=c43.WORKSPACE,process_limit_bytes=c43.PROCESS_LIMIT,verify_upload=False) as store:
        warnings.filterwarnings('error',message=r'(?is).*(fall\s*back|fallback|not.*supported).*CPU.*'); x,md=c43.c39_fixture(torch); torch.npu.synchronize();r['cold_initial_store_and_fixture_s']=time.perf_counter()-started
        need(store.stats['fills']==[1]*10+[0]*40 and store.stats['registrations']==4 and store.stats['marker_count']==200,'incorrect permanent set')
        def walk(tag,backend,policy=None,hot_count=None):
            r['phase']=tag;need(guard(),'expired C46 lease');before=snap(store);w={}; torch.npu.synchronize();torch.npu.reset_peak_memory_stats(0)
            t0=time.perf_counter(); y=c43.run_chain(torch,npu,backend,x,md,w,anchor_c39=True);torch.npu.synchronize();elapsed=time.perf_counter()-t0
            after=snap(store);check_words(w,gold);need(c43._words(torch,y,md['live'])==gold[-1],'returned NPU output changed');del y
            leg=dict(synchronized_walk_s=elapsed,**delta(before,after),peak_allocated=torch.npu.max_memory_allocated(0),peak_reserved=torch.npu.max_memory_reserved(0),all_50_station_hashes_match=True,projection_calls=w['projection_calls'],observed_hashes_50=[a['output_live_words_sha256'] for a in w['layers']],final_live_words_sha256=w['final_live_words_sha256'])
            if policy is not None:leg['cache']=cache_gate(policy.receipt(),hot_count)
            r['legs'][tag]=leg;record('pass-'+tag,leg);return leg
        walk('warmup_uncached',store);walk('baseline_1',store);walk('baseline_2',store)
        with cache.cached_transients(store,worker_cache_bytes=PACK_BYTES,cohort_budget_bytes=COHORT,worker_count=WORKERS,host_reserve_bytes=HOST_RESERVE,authorize=guard) as policy:
            prime=walk('prime',policy,policy,0)
            for i in (1,2):
                leg=walk('hot_'+str(i),policy,policy,i);need(leg['cache']['entries_sha256']==prime['cache']['entries_sha256'],'entry identities changed since priming')
        need(store._plan.contents==list(range(10))+[None] and policy.cache.closed and not policy.cache.entries and policy.cache.bytes==0,'cache not released')
        r['ephemeral_cache_closed_before_restore']=True;walk('restored_1',store);walk('restored_2',store)
        need(tuple(r['legs'])==PHASES and store.stats['fills']==[1]*10+[8]*40 and guard(),'incomplete A/B/A')
        r['total_staging_h2d_bytes']=store.stats['h2d_bytes'];r['median_walk_s']={k:statistics.median(r['legs'][k+'_'+str(i)]['synchronized_walk_s'] for i in (1,2)) for k in ('baseline','hot','restored')}
        r['median_before_to_hot']=r['median_walk_s']['baseline']/r['median_walk_s']['hot'];r['median_restored_to_hot']=r['median_walk_s']['restored']/r['median_walk_s']['hot']
    r.update(completed=True,phase='hot_cache_diagnostic_complete')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',required=True,action='store_true');p.parse_args()
    import lease_guard as lg
    common.check_private_runtime_root(ROOT,__file__);need(common.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');signal.signal(signal.SIGTERM,common.stop_on_term)
    r=dict(run_id=RUN,scope='convrot_ts58_card0_cached_transients',completed=False,full_clip=False,quality_or_cuda_parity=False,predeclared_walk_order=PHASES,timing_scope='one cold uncached warmup, uncached A x2, cache fill measured separately, hot B x2, restored A x2. Each walk includes all C43 per-layer D2H station/finite checks, curve preparation, H2D and fences; no end-to-end or warm clip claim')
    common.write_new(ROOT/'attempt.json',json.dumps({'pid':os.getpid(),'run_id':RUN}).encode()); start=time.perf_counter()
    try:
        guard=lg.c46_guard(ROOT);need(guard(),'refused C46 admission');common.with_checked_runtime(r,common.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,lib,guard,r))
    except Exception as e:
        r.update(completed=False,error_type=type(e).__name__,error=str(e)[:400]);import traceback
        common.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode(errors='replace'))
    r['attempt_wall_s']=time.perf_counter()-start;record('receipt',r);return int(not r['completed'])

if __name__=='__main__':sys.exit(main())
