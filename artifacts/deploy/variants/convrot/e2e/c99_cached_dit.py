"""C99 HOLD. Offline prerequisite review and a reusable experiment specification ONLY.

The original C92 run reached layer 45 but its independent full-key oracle failed;
there was no full forward return. Neither the C93 scanner witness nor the C48
short-stack cache result can repair that. There is no accepted C97. Consequently
this module has no device or cache entrypoint, approval override, or timer. Do not
register or replay as C99. A separately named successor needs independently pinned
successful parents, an admitted lease and the complete qualification below.

Integration design for such a successor: use C97's fixed_inputs and run_once on
one store in one process/stream, one freshly generated positive C51 fixture and
clock tuple, one copy of the real weights, exact C79 FA / C93 physical guard and
per-call certified bound. No per-layer readbacks in measured legs EXCEPT mandatory
fresh guard/certificate data. Use qualify=True for the untimed warmup only. Each
run_once starts from the same immutable inputs, computes input embedding + all
50 real layers + both FP32 heads, and verifies complete outputs after its end
fence. Baseline/restored pass store; candidate facade delegates global_aux and
layer to immutable_pack_cache.cached_transients, stats to SAME store. Do not
patch C97 or apply a correction for H2D time. Prime costs a full cold walk; close
cache, clear last transient slot, prove release before restoring baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

RUN='e2e20261210c99'
C48='1e6d3a32b4407f56e67628c03d2525c80d78ba2e183115256fdd4da41cde41b2'
C92_REJECTED='33c679193b02b633ccedf760997a666e29dcacf45f6d1000fd89af98d4cd4140'
C93='307c5b1bf6b759ea5d44aa1bc269d8866c34f53e2f604f9e90dce2b323cb801d'
ENTRY_ROLLUP='a532ace7aa2053bf6f1a097ab5d27afceabae4a6961557efd682114d5b9a7768'
WEIGHTS='e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a'
LIMIT,MARGIN=1500,1640
PACK_BYTES,H2D=15414067200,15494369280
SCRATCH=375390208
PHASES=('warmup_uncached','baseline_1','baseline_2','prime','hot_1','hot_2','restored_1','restored_2')
COUNTS={'int8_launches':2600,'fa_launches':50,'guard_launches':50,'h2d_bytes':H2D}


def need(ok,why):
    if not ok: raise ValueError(why)


def digest(b): return hashlib.sha256(b).hexdigest()


def original(raw,pin):
    need(type(raw) is bytes and 0<len(raw)<=262144 and digest(raw)==pin,'unreviewed/changed original')
    def unique(p):
        d=dict(p);need(len(d)==len(p),'duplicate field');return d
    return json.loads(raw,object_pairs_hook=unique)


def preflight(c48_raw,c92_raw,c93_raw):
    """Report why the existing, digest-pinned originals cannot enroll; NO hardware or execution."""
    c48,c92,c93=[original(raw,pin) for raw,pin in ((c48_raw,C48),(c92_raw,C92_REJECTED),(c93_raw,C93))]
    need(c48['run_id']=='e2e20261210c48' and c48['completed'] is True and c48['closed_and_released_before_restore'] is True and c48['phase']=='cache_aba_completed','wrong historical small cache')
    small=c48['legs'];need(set(small)==set(PHASES),'incomplete C48 experiment')
    for i,tag in enumerate(('prime','hot_1','hot_2')):check_cache(small[tag]['cache'],i)
    need(c93['run_id']=='e2e20261210c93' and c93['completed'] is True and c93['disposition']=='KEEP_PRIVATE_GUARD' and c93['witness_verdict']['candidate_witnesses_qualified'] is True,'wrong prior guard')
    need(c92['run_id']=='e2e20261210c92' and c92['completed'] is False and c92['actual_full_returns']==0 and c92['error']=='independent full-key row oracle failed','wrong C92 failure')
    rows=c92['walks']['first']['layers'];z=rows[-1];need(len(rows)==46 and z['index']==45 and z['domain']['certified'] is True and z['oracle']['passed'] is False and (z['oracle']['violations'],z['oracle']['words'])==(2,3328),'different failure')
    return dict(run_id=RUN,source_only=True,disposition='HOLD_NO_QUALIFIED_FULL_LENGTH_PARENT',eligible=False,
                blocked_at_zero_based_layer=z['index'],oracle_violations=z['oracle']['violations'],oracle_words=z['oracle']['words'],
                actual_c92_full_returns=0,c92_receipt=C92_REJECTED,c93_scanner_receipt=C93,c48_short_cache_receipt=C48,
                full_length_timing_available=False,reason='C92 full-key numerical rejection; no qualified C97 outputs/timings. No device run permitted under this identity.')


def schedule():
    """No timings. Requirement for a different, re-reviewed case; never a launch authorization."""
    return dict(order=list(PHASES),single_worker=True,full_shape=[1,56,12992,128],valid_keys=12990,seed=5112026,
                workload='positive post-refiner diagnostic, not a full AV request or generation NFE',
                permanently_resident_layers=10,transient_slots=1,counts_per_return=COUNTS.copy(),
                total_h2d_for_eight_returns=H2D*len(PHASES),host_reserve_bytes=32<<30,worker_cohort_budget=16<<30,
                max_worker_packed_bytes=PACK_BYTES,worker_scratch=SCRATCH,worker_count=1,
                actual_input_and_metadata_ref='reviewed C97 fixed_inputs + original C92 packing, row position SHA, clocks, seed; identical heads and input digests',
                retained_c97_source_sha256='76cbd455f7e06c5afe08e10a86d5f61ff0a62c7e2d8bad796ce089095b79eee9',
                decision='diagnostic gain only if all 8 returns match, per-leg fills/traffic/hits validate, cache closes before restore, and max(hot pair) < min(both baseline and restored pairs); report both ratios and cold break-even separately, no P95 inference',
                compare='synchronized wall per complete positive call (charge H2D, repacking, guard, fresh fallback certs, fences, head outputs); post-fence output SHA outside wall; report cold prime separately',
                new_case_limit_s=LIMIT,minimum_margin_s=MARGIN,cache_close_before_restoration=True,returns_are_generation_nfe=False)


def time_admission(*,remaining_s,prior_complete_walls_s,prior_qualification_wall_s,prime_extra_budget_s,setup_and_cleanup_budget_s):
    """Only for future reviewed C97. Conservative: no anticipated speedup credited.

    Budget *entire* pass wall including post-return checks and wave bookkeeping,
    NOT just the C97 inner timed forward. A measured prime surcharge or an explicit
    conservative reserve is needed. If this cannot fit, plan a longer approved
    lease/case instead of dropping trials, clipping shapes or using a partial median.
    """
    def pos(x):return type(x) in (int,float) and math.isfinite(x) and x>0
    need(len(prior_complete_walls_s)>=3 and all(pos(v) for v in prior_complete_walls_s),'need observed complete full-length warm walls')
    need(all(pos(v) for v in (remaining_s,prior_qualification_wall_s,prime_extra_budget_s,setup_and_cleanup_budget_s)),'missing explicit positive time reservations')
    estimate=1.20*(prior_qualification_wall_s+7*max(prior_complete_walls_s))+prime_extra_budget_s+setup_and_cleanup_budget_s
    return dict(required_s=estimate,fits=estimate<min(remaining_s,LIMIT),bound_s=min(remaining_s,LIMIT),constitutes_permission=False)


def check_cache(cache,hot_count):
    need(type(hot_count) is int and hot_count>=0,'hot_count');need(cache['source_sha256']==WEIGHTS and cache['entry_count']==160 and cache['entries_sha256']==ENTRY_ROLLUP,
        'changed cache tensor set or hashes')
    need((cache['misses'],cache['hits'],cache['hit_bytes'],cache['payload_bytes'],cache['temporary_copy_bytes'],cache['bypass_fills'])==
         (160,160*hot_count,PACK_BYTES*hot_count,PACK_BYTES,PACK_BYTES*(1+hot_count),0),'cache coverage differs')
    p=cache['plan'];need((p['worker_count'],p['cohort_budget_bytes'],p['host_reserve_bytes'],p['worker_payload_cap'],p['worker_scratch_allowance'],p['first_cached_layer'],p['stop_cached_layer'])==
        (1,16<<30,32<<30,PACK_BYTES,SCRATCH,10,50),'host cache admission changed')


def validate_leg(tag,w,refwalk,ref_outputs,*,cache=None):
    """Pure validation for a future driver; cannot authorize a run or create a positive receipt.

    w follows C97.run_once. refwalk must come from an independently validated
    2x full-role C92-equivalent receipt, ref_outputs from the genuine C97 success.
    Verify complete dual logits + last complete residual AFTER time boundary.
    """
    need(tag in PHASES and len(w['layers'])==len(refwalk['layers'])==50,'incomplete 50-block call')
    need(all(w[k]==v for k,v in COUNTS.items()) and w['fills']==[0]*10+[1]*40,'incomplete launch/transfer counts')
    need(w['per_layer_word_audit'] is (tag=='warmup_uncached') and w['wall_ns']>0 and w['wall_ns']==sum(w[k] for k in ('input_head_and_metadata_ns','backbone_ns','output_heads_ns')),'mixed scope/timing')
    need((w['video'],w['audio'],w['final_live_sha256'],w['final_all_sha256'])==
         (refwalk['video'],refwalk['audio'],refwalk['layers'][-1]['output_sha256'],refwalk['layers'][-1]['all_rows_sha256'])==
         tuple(ref_outputs[k] for k in ('video','audio','final_live_sha256','final_all_sha256')),'C92/C97 full outputs disagree')
    need(w['video']['shape']==[11200,96] and w['audio']['shape']==[356,32] and all(w[k]['dtype']=='FP32' and w[k]['finite'] is True for k in ('audio','video')),'incomplete head shapes')
    for i,(row,expected) in enumerate(zip(w['layers'],refwalk['layers'])):
        need(row['index']==i and (row['int8_launches'],row['guard_launches'],row['fa_launches'])==(52,1,1) and row['domain']['certified'] is True and row['domain']['limit']==16384 and 0<=row['domain']['cube_upper']<=16384,'unsafe guard/coverage')
        if tag=='warmup_uncached':
            need(row['domain']==expected['domain'] and row['independent_reference_and_sample_match'] is True and (row['output_sha256'],row['all_rows_sha256'])==(expected['output_sha256'],expected['all_rows_sha256']),'row audit/word mismatch')
        else:need('output_sha256' not in row and 'all_rows_sha256' not in row and 'independent_reference_and_sample_match' not in row,'host audit inside timed path')
    if tag in ('prime','hot_1','hot_2'):check_cache(cache,('prime','hot_1','hot_2').index(tag))
    else:need(cache is None,'cache escaped experimental leg')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--describe',action='store_true',required=True);ap.parse_args()
    # Controller-local existing evidence only; no target access, measurement or receipt creation.
    root=Path(__file__).resolve().parent
    files=[root/f'ts58_{k}_20261210.json' for k in ('c48','c92','c93')]
    print(json.dumps({'review':preflight(*(p.read_bytes() for p in files)),'future_plan':schedule()},indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
