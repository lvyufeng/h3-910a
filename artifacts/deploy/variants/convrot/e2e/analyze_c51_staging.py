"""Derive bounded, non-causal staging and residency facts from three pinned receipts.
Usage: python -B -S analyze_c51_staging.py (stdout JSON only). No target access,
hardware/framework import, model launch, or new benchmark.
"""
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
RECEIPTS={48:'1e6d3a32b4407f56e67628c03d2525c80d78ba2e183115256fdd4da41cde41b2',51:'75cb15c8ee3fce72bba96f9156624a109cb37907e3d448ec36a44a69e69f0fac',55:'36f2761fbbe9f924ba5dd2a17dd8e294ca97957ccfcc55a13f0ee2391ca0c45e'}
SOURCES={'layer_staging':'f116408b8243e431d517cf2382478aa27236c79635997c383df27d5a08b9b403','long_block':'a914ea4aa7c5b13cbd290e3ba5b59c4904ca1abb30b891dcfd754711294c5c40','c51_long':'698998de3b7d0774634835bb61d3e858981935443d38511c00a1824673daa8d2','immutable_c48':'ea03f4f7c9cfcb42bf06feb9541de8bc3fa4156d1ff5aa7e597b2d6d6a97e9e7','c55_qkv':'24cdf0be8fbb9c4afc62dd5b49bc73b9d67e2e0fc8a525b16ebe7463d3d36d56'}
SLOT=387359520-4*72  # serialized comfy_quant marker per projection is checked but never uploaded
GLOBALS=(1025*8+16)*4
AUX=2*32  # t.full on device: not a host copy
RESIDENT=10; TRANSIENT=1

def need(ok,why):
    if not ok: raise ValueError(why)

def pinned(path,expected):
    raw=path.read_bytes();need(hashlib.sha256(raw).hexdigest()==expected,'pin mismatch: '+path.name);return raw

def load(root=HERE):
    for name,h in SOURCES.items():pinned(root/(name+'.py'),h)
    return {i:json.loads(pinned(root/f'ts58_c{i}_20261210.json',h)) for i,h in RECEIPTS.items()}

def grouped(vals):
    def group(xs):return dict(n=len(xs),sum_s=sum(xs),median_s=statistics.median(xs),min_s=min(xs),max_s=max(xs))
    return {'block0_s':vals[0],'resident_1_9':group(vals[1:10]),'stream_10_49':group(vals[10:50]),'sum_layers_s':sum(vals)}

def elapsed(stack):
    rows=stack['layers'];need(len(rows)==50 and [r['index'] for r in rows]==list(range(50)) and all(r['audited'] is True for r in rows),'incomplete/reordered/non-audited walk')
    vals=[r['wall_with_requested_audits_s'] for r in rows];need(all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in vals),'invalid elapsed');return vals

def headroom(snap,extra,reserve,cap):
    # Mirrors layer_staging._memory_decision: no credit for allocator's cached blocks.
    free,total,al,res=(snap[k] for k in ('free','total','allocated','reserved'))
    need(all(type(x) is int for x in (free,total,al,res,extra,reserve,cap)) and 0<=free<=total and 0<=al<=res<=total and 0<reserve<=cap<=total and extra>=0,'bad memory inputs')
    physical=free-extra-reserve;process=cap-res-extra-reserve;need(min(physical,process)>=0,'historical admission would refuse')
    return dict(observed_device_free=free,observed_allocator_reserved=res,already_charged_extra_bytes=extra,required_reserve=reserve,physical_residual_bytes=physical,process_residual_bytes=process,max_additional_slots=min(physical,process)//SLOT)

def analyze(receipts):
    c48,c51,c55=[receipts[i] for i in (48,51,55)]
    need(all(r['completed'] is True and r['full_clip'] is False for r in (c48,c51,c55)),'wrong scope');s=c51['staging']; sm=c51['small_stack_gate']; full=c51['full_forward']['backbone']; et=c51['full_forward']['audited_full_stack_s'];sv,fv=elapsed(sm),elapsed(full)
    need((sm['m'],sm['live'],full['m'],full['live'])==(1024,1001,12992,12990),'wrong layout');need(s['slot_payload_bytes']==SLOT and s['planned_hbm_payload_bytes']==11*SLOT+GLOBALS+AUX and s['fills']==[1]*10+[2]*40 and s['d2h_audit_bytes']==0,'unexpected slot ledger')
    init_bytes=10*SLOT+GLOBALS;visit=40*SLOT;total=init_bytes+2*visit;need(total==s['h2d_bytes'] and total==sum(s['fills'])*SLOT+GLOBALS,'unreconciled staging H2D')
    small,large,paired=grouped(sv),grouped(fv),grouped([y-x for x,y in zip(sv,fv)])
    whole=s['layout_read_pack_s']+s['h2d_submit_sync_s'];small_stream=small['stream_10_49']['sum_s'];full_stream=large['stream_10_49']['sum_s'];lo=max(0.,whole-c51['store_open_s']-small_stream);hi=min(whole,full_stream);need(0<=lo<=hi<=et,'captured interval cannot contain timers')
    # In C51, `open_store` pays for 10 resident fills and the two global arrays.
    # Block0 controls never refill. Only the 40 streamed rows of each of the
    # two 50-block walks can accrue subsequent read/pack/copy time. The timer
    # inside long_block._run starts BEFORE borrowing, not after _fill.
    led={'slot_bytes':SLOT,'per_slot_file_bytes':387359520,'verified_metadata_not_copied_per_slot_bytes':288,'global_table_and_inv_freq_h2d_bytes':GLOBALS,'two_on_device_int8_aux_vectors_bytes':AUX,'allocated_slot_payload_11_plus_fixed':11*SLOT+GLOBALS+AUX,'initial_10_plus_globals_h2d':init_bytes,'per_40_streamed_blocks_each_walk_h2d':visit,'full_plus_small_walk_h2d':2*visit,'total_staging_h2d':total,'h2d_staging_does_not_count':'host-to-device only for the store; not front/head weights, sample tensors, auxiliary device clones, audit activation D2H or a whole-worker DMA trace'}
    time={'total_store_read_pack_s':s['layout_read_pack_s'],'total_store_h2d_submit_and_fence_s':s['h2d_submit_sync_s'],'whole_run_sum_of_disjoint_timers_s':whole,'whole_store_open_wall_s':c51['store_open_s'],'full_stack_entry_exit_s':et,'full_layers_sum_s':sum(fv),'full_entry_exit_less_layer_sum_s':et-sum(fv),'full_streamed_layers_wall_s':full_stream,'small_streamed_layers_wall_s':small_stream,'full_walk_read_pack_and_h2d_timer_bounds_s':[lo,hi],'full_stack_wall_minus_those_timers_bounds_s':[et-hi,et-lo],'bounds_derivation':'max(0,total timers - initialization wall - small streamed wall) <= full timers <= min(total timers, full streamed wall). The complementary interval includes compute, lease/identity/budget checks, fences, FA setup and activation audits; it is not device compute or achievable speedup.'}
    stages={'small_block0_one':c51['small_block_gate']['one_tile'],'small_block0_split':c51['small_block_gate']['two_tiles_tail_poison'],'full_block0':c51['large_block0'],'small_stack':sm,'full_stack':full};limit=s['process_limit_bytes'];reserve=s['workspace_reserve_bytes'];need((limit,reserve)==(20<<30,3<<30),'wrong memory limits')
    before=s['memory_before_slots'];gates={'initialize_11_plus_globals_plus_aux':headroom(before,s['planned_hbm_payload_bytes'],reserve,limit),'after_slots':headroom(s['memory_after_slots'],0,reserve,limit)}
    # Per-allocation and inter-borrow checks are NOT all recorded. Bound other
    # zero/one-slot checks conservatively by whole-attempt peak reserved and
    # lowest free recorded in store._budget. _memory(open_store) ran before
    # init; that unrecorded snapshot cannot be re-evaluated exactly offline.
    pseudo=dict(free=s['lowest_free'],total=before['total'],allocated=0,reserved=c51['peak_reserved']); gates['conservative_store_budget_zero_or_single_pending_slot']=headroom(pseudo,SLOT,reserve,limit)
    for name,st in stages.items():
        m=st['m'];k=st['kernel_rows'];outer=m*(4*56*128*2+2*5376*4+48*2*4);inner=k*(10*56*128*2+56*4);extra=outer+inner+(2<<30);need(extra==st['extra_workspace_est_bytes'],'long_block workspace formula drift');gates[name+'_dynamic_admission']=headroom(st['memory_admission'],extra,reserve,limit)
        # Same stage, extrema need not refer to same instant: conservative.
        post=dict(free=st['lowest_free_observed'],total=before['total'],allocated=0,reserved=st['highest_reserved_observed']);gates[name+'_post_layer_no_extra']=headroom(post,0,reserve,limit)
    # Final check in C51: process allocator peak <= LIMIT (separate from
    # store/long-block reserve); lower bound sufficient throughout unknown calls.
    n=min(row['max_additional_slots'] for row in gates.values());binding=[k for k,row in gates.items() if row['max_additional_slots']==n];max_resident=min(49,10+n);cut=(max_resident-10)*SLOT
    mem={'slot_payload_bytes':SLOT,'budget':limit,'reserve_at_runtime_gates':reserve,'observed_peak_allocated':c51['peak_allocated'],'observed_peak_reserved':c51['peak_reserved'],'nominal_actual_total':before['total'],'gates':gates,'final_allocator_peak_check_no_reserve_max_extra_slots':(limit-c51['peak_reserved'])//SLOT,'binding_observed_gate_names':binding,'extra_slot_payload_ceiling_at_recorded_boundaries':n,'hypothetical_resident_blocks_keep_one_transient':max_resident,'per_walk_h2d_byte_reduction_if_slots_really_fit':cut,'new_per_walk_stream_bytes_if_slots_fit':visit-cut,'extra_initial_h2d_byte_cost_if_slots_fit':cut,'unrecorded_gates':'open_store preflight before registration; _budget for each slot/borrow/fill not logged individually. initialize snapshot is present; peak-reserved/store-min-free proxy bounds postinitialize zero/one-slot checks. Final allocator check is peak_reserved<=cap, not a substitute for run-entry workspace admission.','scope':'Payload-only static sensitivity, holding measured allocator/driver overhead and free HBM fixed; not a new admission. Current implementation has exactly 10+1. More slots alter allocation rounding, topology, peak live bytes, reserve and other workers; all gates must be measured again. No CPU cache or multi-worker memory implied.'}
    need(c48['closed_and_released_before_restore'] and c48['staging_h2d_bytes']==init_bytes+8*visit,'C48 staging provenance');legs=c48['legs'];need(all(x['h2d_bytes']==visit and x['fills']==[0]*10+[1]*40 and x['all_fifty_stations_match'] is True for x in legs.values()),'C48 shape drift');need(all(legs[f'hot_{i}']['cache']['hits']==i*160 for i in (1,2)),'missing cache hits')
    c48_m={k:statistics.median(legs[f'{k}_{i}']['wall_s'] for i in (1,2)) for k in ('baseline','hot','restored')};need(c48_m==c48['median_s'],'C48 median')
    c55_m={k:statistics.median(v['sync_wall_samples_s']) for k,v in c55['warm_aba'].items()};need(all(c55['warm_aba'][k]['median_s']==v for k,v in c55_m.items()) and c55['staging']['h2d_bytes']==init_bytes and c55['staging']['fills']==[1]*10+[0]*40,'C55 scope')
    return {'kind':'offline reanalysis of existing receipts; no new execution or benchmark','receipt_sha256':{f'ts58_c{i}_20261210.json':h for i,h in RECEIPTS.items()},'operation_source_sha256':{k+'.py':v for k,v in SOURCES.items()},'c51_layer_wall_s':{'scope':'C51 one sequence per geometry, paired same block index; block0 separately because it hashes extra stations. Medians describe layer populations, not repeated statistical trials. Same block index at different M does not hold activations/audit cost fixed.','small':small,'full':large,'paired_full_minus_small_same_layer':paired,'paired_deltas_s_by_block':[y-x for x,y in zip(sv,fv)]},'c51_store_ledger':led,'c51_timer_bounds':time,'hypothetical_residency_headroom':mem,'other_isolated_evidence':{'c48':{'scope':c48['timing_scope'],'median_s':c48_m,'warmup_s':legs['warmup_uncached']['wall_s'],'prime_s':legs['prime']['wall_s'],'hot_samples_s':[legs[f'hot_{i}']['wall_s'] for i in (1,2)],'per_walk_h2d_bytes_unchanged':visit,'hot_cache_payload_bytes':legs['hot_1']['cache']['payload_bytes'],'finding':'Same M1024 50-block diagnostic and same H2D, process-local immutable host prepacking helped after paying a separate cold fill. No full-length cached walk or observed overlap with GPU computation.'},'c55':{'scope':c55['scope'],'median_s':c55_m,'difference_from_dense_s':c55_m['dense']-c55_m['fused'],'n_per_leg':{k:len(v['sync_wall_samples_s']) for k,v in c55['warm_aba'].items()},'changed_slot_transfers_during_ABA':0,'finding':'Full-geometry resident block0 only, fused QKV vs original dense. Tiny isolated delta, not weight staging/50-block or AV measurement.'}},'decision':{'conclusion':'Neither differences between layers nor the smaller C48 cached walk or C55 block0 A/B supplies a full-length caching/residency speedup. Measurements in these scopes cannot establish 4090, full-sampler or AV parity.','next_control':'Compare uncached vs byte-identical cache vs restored on the same warmed full-length 50 real blocks with 10+1 unchanged, same inputs/clocks/full-word checks, and separately clock setup, host read/pack, H2D+fence and synchronized forward. If testing more resident slots, vary that policy alone in a separate matched A/B/A; measure live memory and account for increased cold H2D before claiming benefit.'}}

def main():print(json.dumps(analyze(load()),sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':main()
