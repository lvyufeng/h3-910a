"""Package a completed C01 reconciliation. Reads only locally saved, filtered receipts.

A failure/uncertain reply is not a pass. On failure inspect the saved evidence
and write a rejection, rather than using this utility to produce a success.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

RUN = 'realqkv20261208c01'
SCOPE = 'convrot_ts58_card0_block0_real_i8'
SCOPE_URL = 'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7502648910'
HERE = Path(__file__).resolve().parent
INPUT_KEYS = ('header_sha256', 'weight_sha256', 'weight_scale_sha256', 'activation_sha256',
              'packed_weight_sha256', 'packed_activation_sha256', 'measured_oracle_sha256')
TIMING_KEYS = ('fixture_prepare_wall_s', 'registration_wall_s', 'staging_h2d_wall_s',
               'input_prelaunch_d2h_wall_s', 'input_audit_d2h_wall_s')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(root, name):
    data = (root/name).read_bytes()
    require(len(data) <= 65536, 'oversized local receipt')
    return json.loads(data)


def summarize(root):
    pin = read(HERE, 'ts58_realqkv_block0_audit_20261208.json')
    b05 = read(HERE, 'ts58_qkv20261208b05.json')['kernel']
    reg = read(root, 'registration.json'); result = read(root, 'result.json'); lease = read(root, 'lease.json')
    intent = read(root, 'one-launch-intent.json'); pre = read(root, 'preflight.json'); rec = read(root, 'reconcile.json')
    files = rec['files']; a, f, launcher = [files[k]['summary'] for k in ('attempt.json','receipt.json','launcher-result.json')]
    require(all(t['exists'] is True and 0 < t['bytes'] <= 65536 and re.fullmatch('[0-9a-f]{64}',t['sha256'])
                for t in files.values()), 'missing target receipt')
    require(result['success'] is True and result['stage_or_launch_sent'] is True and result['lease_disposition']=='released_verified'
            and result['cleanup_safe'] is True, 'no completed/released successful run')
    require(all(x['run_id']==RUN for x in (result,a,f,launcher,pre,rec)) and a['scope']==f['scope']==reg['scope']==SCOPE,
            'wrong run or scope')
    require(reg['consent_comment']==SCOPE_URL and reg['start_comment']==a['start_comment']==intent['start_comment']==result['start_comment']
            and reg['review']==intent['review']==result['review'] and intent['no_replay'] is True, 'registration or intent changed')
    require(lease['host']=='ts-58' and lease['pool']=='dormant' and lease['note']=='#30:'+RUN
            and a['sources']=={k:v for k,v in reg['pins'].items() if k!='ts58_host_audit.py'}, 'source or lease mismatch')
    require(rec['ok'] is True and pre['ok'] is True and rec['cleanup_safe'] is True and
            rec['errors']==pre['errors']==rec['scoped_pids']==rec['root_ipc']==rec['unix_sockets']==[]
            and rec['attempt_pid_present'] is False and a['boot_id']==rec['boot_id']==pre['boot_id'], 'unverified cleanup')
    require(pre['npu']==rec['npu']=={'device_count':8,'healthy':True,'model_by_npu':['910A']*8,
                                    'util_by_npu':[0]*8,'compute_pid_count':0}, 'not healthy and idle at boundaries')
    require(launcher['exit_code']==0 and launcher['no_replay'] is True and launcher['timeout_marker'] is False and
            f['completed'] is True and f['model_asset_loaded'] is True and f['weight_scale_applied'] is False and
            f['exact_accumulator_match'] is True and f['process_math_modes_restored'] is True and
            f['precision_accepted'] is False and f['service_started'] is False and f['collectives']==f['model_forwards']==0,
            'diagnostic did not complete in registered scope')
    require(len(f['trials'])==1, 'expected one shape')
    t=f['trials'][0]; launches=t['launches']; oracle=pin['expected_i32_mn_sha256']
    require(t['reused_b05_object'] is True and t['build_cce_returned'] is False and t['block_dim']==24 and
            t['shape_mkn']==[16,5376,21504] and t['explicit_five_gm_abi_verified'] is True and
            t['registered_from_sealed_bytes'] is True and t['registration_nonnull'] is True and
            all(t[k]==b05[k] for k in ('object_sha256','metadata_sha256','disassembly_sha256','generated_signature_cce_sha256')),
            'kernel identity or scope mismatch')
    require(t['weight_sha256']==pin['qkv_weight']['sha256'] and t['weight_scale_sha256']==pin['qkv_scale']['sha256'] and
            (t['activation_sha256'],t['header_sha256'],t['measured_oracle_sha256'])==(pin['activation_sha256'],pin['header_sha256'],oracle),
            'weight, activation or reference mismatch')
    require(len(launches)==2 and t['input_prelaunch_exact'] is True and t['operands_unchanged'] is True and
            t['repeat_i32_words_identical'] is True and t['input_prelaunch_d2h_bytes']==t['input_audit_d2h_bytes']==t['staging_h2d_payload_bytes']==115691584,
            'operand integrity or transfer counts missing')
    for l,i,mark in zip(launches,(1,2),(1<<29,-(1<<29)),strict=True):
        require((l['sequence'],l['sentinel'],l['words'])==(i,mark,344064) and l['sentinel_prelaunch_exact'] is True and
                l['exact_accumulator_match'] is True and l['witness_match'] is True and
                l['expected_i32_mn_sha256']==l['got_i32_mn_sha256']==oracle and
                l['mismatching_i32_words']==l['max_abs_i32_difference']==l['sentinel_words_remaining']==l['launch_rc']==l['sync_rc']==0 and
                [l['witness_first_i32'],l['witness_last_i32']]==pin['witness_first_last'] and
                l['readback_d2h_bytes']==l['sentinel_prelaunch_d2h_bytes']==l['sentinel_h2d_bytes']==1376256,
                'incomplete two-sentinel full-slab proof')
    require(all(math.isfinite(v) and v>=0 for v in [*(t[k] for k in TIMING_KEYS),*(l['launch_and_sync_wall_s'] for l in launches)]), 'timing')
    return {
        'schema':'h3.convrot.real_block0_device_result/v1','run_id':RUN,'executed_review_commit':reg['review'],
        'scope_comment':SCOPE_URL, 'start_comment':reg['start_comment'],
        'scope':'One real block-0 QKV weight; one fixed, diagnostic 16-row activation. Integer accumulator only.',
        'result':{'decision':'Keep for this real-weight I8×I8→I32 accumulator', 'total_words_compared':sum(l['words'] for l in launches),
                  'total_mismatching_words':sum(l['mismatching_i32_words'] for l in launches),
                  'max_abs_i32_difference':max(l['max_abs_i32_difference'] for l in launches),
                  'per_launch':[ {k:l[k] for k in ('sequence','words','exact_accumulator_match','sentinel','sentinel_prelaunch_exact',
                       'sentinel_words_remaining','got_i32_mn_sha256','expected_i32_mn_sha256','witness_first_i32','witness_last_i32',
                       'launch_rc','sync_rc','launch_and_sync_wall_s','readback_d2h_bytes','readback_wall_s')} for l in launches]},
        'inputs':{'block':0,'shape_mkn':t['shape_mkn'],'weight_name':pin['qkv_weight']['name'],
                  'weight_scale_name':pin['qkv_scale']['name'],'weight_scale_applied':False,**{k:t[k] for k in INPUT_KEYS}},
        'kernel':{k:t[k] for k in ('kernel_symbol','object_sha256','metadata_sha256','disassembly_sha256','generated_signature_cce_sha256',
                  'b05_receipt_sha256','reused_b05_object','build_cce_returned','block_dim','core_count','elf_kernel_text_bytes',
                  'mmad_instruction_lines','writeback_instruction_lines','ub_to_gm_instruction_lines','isa_token_pattern')},
        'transfer_and_memory':{k:t[k] for k in ('operands','staging_h2d_payload_bytes','input_prelaunch_exact','input_prelaunch_d2h_bytes',
                  'operands_unchanged','input_audit_d2h_bytes','peak_allocated_bytes','peak_reserved_bytes')},
        'host_wall_s':{**{k:t[k] for k in TIMING_KEYS},'diagnostic':f['diagnostic_wall_s'],'wrapper':launcher['wall_s'],
                       'timing_scope':f['timing_scope']},
        'runtime':{k:f[k] for k in ('device_scope','actual_compile_full_soc','actual_compile_arch','torch','torch_npu','amp_enabled',
                  'compiler_tool_sha256','sdk_env_sha256','bridge_sha256','original_modes','process_math_modes_restored',
                  'collectives','model_asset_loaded','model_forwards','service_started','precision_accepted')},
        'dispatch':{'one_job':True,'launch_intent_utc':intent['at_utc'],'controller_sha256':reg['controller_sha256'],'pins':reg['pins'],
                    'handoff_age_ns':a['handoff_age_ns'],'lease_remaining_lower_bound_ns':a['lease_remaining_lower_bound_ns'],
                    'wrapper_exit_code':launcher['exit_code'],'no_replay':True,'timeout_marker':False},
        'target_receipts':{k:{'sha256':v['sha256'],'bytes':v['bytes']} for k,v in files.items()},
        'lease':dict(lease,released_and_verified=True),'cleanup':{k:rec[k] for k in ('cleanup_safe','errors','attempt_pid_present',
                       'scoped_pids','root_ipc','unix_sockets','npu')},
        'limits':['Activation generated for comparison; not a native CUDA capture. Scale payload identified but not applied.',
                  'No dequantization, bias, output conversion, actual block forward, offload integration, A/V generation or 8-vs-8 benchmark.',
                  'Launch times are two host submit + stream sync measurements, not kernel-only times, P95 or clip latency.']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('controller_receipts', type=Path)
    print(json.dumps(summarize(parser.parse_args().controller_receipts), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
