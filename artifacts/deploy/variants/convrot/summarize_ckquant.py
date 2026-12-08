"""Package a completed C02 reconciliation into a publishable receipt.

Reads only locally saved, already filtered controller receipts. A failure or an
uncertain reply is never turned into a pass: the caller inspects the evidence
and writes a rejection instead.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

RUN = 'ckquant20261208c02'
SCOPE = 'convrot_ts58_card0_block0_ck_contract'
CONTRACT = 'comfy-kitchen-0.2.42-cuda-activation-int8'
SCOPE_URL = 'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7511530583'
HERE = Path(__file__).resolve().parent
STATIONS = ('float_input', 'activation_i8', 'activation_row_scale', 'accumulator_i32', 'output')
PINS = {'weight_sha256': 'dd89453b4fafaac7aa6b3431b08b9dc3c2a65880396da10a21d445f89f64ff83',
        'weight_scale_sha256': '2ce37d1796e822f7ee809aa21f04bd075c1ac6943caebbc86a61d63baac4e90e',
        'header_sha256': 'c1a65ff59085cbed8a6ea7c935ae7e58b1d2f870239df54c58a68fb7989e1cd8'}
TIMING_KEYS = ('prepare_wall_s', 'registration_wall_s', 'staging_h2d_wall_s',
               'input_prelaunch_d2h_wall_s', 'input_audit_d2h_wall_s')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(root, name):
    data = (root / name).read_bytes()
    require(len(data) <= 65536, 'oversized local receipt')
    return json.loads(data)


def summarize(root):
    b05 = read(HERE, 'ts58_qkv20261208b05.json')['kernel']
    reg = read(root, 'registration.json')
    result = read(root, 'result.json')
    lease = read(root, 'lease.json')
    intent = read(root, 'one-launch-intent.json')
    pre = read(root, 'preflight.json')
    rec = read(root, 'reconcile.json')
    files = rec['files']
    attempt, finish, launcher = (files[name]['summary']
                                 for name in ('attempt.json', 'receipt.json', 'launcher-result.json'))
    require(all(row['exists'] is True and 0 < row['bytes'] <= 65536 and
                re.fullmatch(r'[0-9a-f]{64}', row['sha256']) for row in files.values()),
            'missing_target_receipt')
    require(result['success'] is True and result['stage_or_launch_sent'] is True and
            result['lease_disposition'] == 'released_verified' and result['cleanup_safe'] is True,
            'no_completed_released_success')
    require(all(row['run_id'] == RUN for row in (result, attempt, finish, launcher, pre, rec)) and
            attempt['scope'] == finish['scope'] == reg['scope'] == SCOPE, 'wrong_run_or_scope')
    require(reg['consent_comment'] == SCOPE_URL and
            reg['start_comment'] == attempt['start_comment'] == intent['start_comment'] ==
            result['start_comment'] and reg['review'] == intent['review'] == result['review'] and
            intent['no_replay'] is True, 'registration_or_intent_changed')
    require(lease['host'] == 'ts-58' and lease['pool'] == 'dormant' and
            lease['note'] == '#30:' + RUN and
            attempt['sources'] == {k: v for k, v in reg['pins'].items()
                                   if k != 'ts58_host_audit.py'}, 'source_or_lease_mismatch')
    require(rec['ok'] is True and pre['ok'] is True and rec['cleanup_safe'] is True and
            rec['errors'] == pre['errors'] == rec['scoped_pids'] == rec['root_ipc'] ==
            rec['unix_sockets'] == [] and rec['attempt_pid_present'] is False and
            attempt['boot_id'] == rec['boot_id'] == pre['boot_id'], 'unverified_cleanup')
    require(pre['npu'] == rec['npu'] == {'device_count': 8, 'healthy': True,
                                         'model_by_npu': ['910A'] * 8, 'util_by_npu': [0] * 8,
                                         'compute_pid_count': 0}, 'not_healthy_and_idle')
    require(launcher['exit_code'] == 0 and launcher['no_replay'] is True and
            launcher['timeout_marker'] is False and finish['completed'] is True and
            finish['model_asset_loaded'] is True and finish['weight_scale_applied'] is True and
            finish['exact_accumulator_match'] is True and
            finish['process_math_modes_restored'] is True and
            finish['precision_accepted'] is False and finish['service_started'] is False and
            finish['collectives'] == finish['model_forwards'] == 0 and
            finish['activation_contract'] == CONTRACT and finish['out_dtype'] == 'bf16',
            'diagnostic_not_completed_in_scope')
    require(len(finish['trials']) == 1, 'expected_one_trial')
    trial = finish['trials'][0]
    launches = trial['launches']
    require(trial['reused_b05_object'] is True and trial['build_cce_returned'] is False and
            trial['block_dim'] == 24 and trial['shape_mkn'] == [16, 5376, 21504] and
            trial['explicit_five_gm_abi_verified'] is True and
            trial['registered_from_sealed_bytes'] is True and
            trial['registration_nonnull'] is True and
            all(trial[key] == b05[key] for key in
                ('object_sha256', 'metadata_sha256', 'disassembly_sha256',
                 'generated_signature_cce_sha256')) and
            trial['b05_receipt_sha256'] == 'e1199e0f8f900315a1fc863f5ce8d18c712baf6c53f9805ce1eee0347704595e',
            'kernel_identity_mismatch')
    require(all(trial[key] == value for key, value in PINS.items()), 'input_pin_mismatch')
    for key in ('float_input_sha256', 'activation_i8_sha256', 'activation_row_scale_sha256',
                'packed_weight_sha256', 'packed_activation_sha256', 'expected_i32_mn_sha256'):
        require(re.fullmatch(r'[0-9a-f]{64}', trial.get(key) or '') is not None,
                'missing_hash:' + key)
    require(len(launches) == 2 and trial['input_prelaunch_exact'] is True and
            trial['operands_unchanged'] is True and trial['repeat_i32_words_identical'] is True and
            trial['input_prelaunch_d2h_bytes'] == trial['input_audit_d2h_bytes'] ==
            trial['staging_h2d_payload_bytes'] == 115691584, 'operand_integrity_missing')
    for launch, mark in zip(launches, (1 << 29, -(1 << 29)), strict=True):
        require(launch['sentinel'] == mark and launch['words'] == 344064 and
                launch['sentinel_prelaunch_exact'] is True and
                launch['exact_accumulator_match'] is True and launch['witness_match'] is True and
                launch['expected_i32_mn_sha256'] == launch['got_i32_mn_sha256'] ==
                trial['expected_i32_mn_sha256'] and
                launch['mismatching_i32_words'] == launch['max_abs_i32_difference'] ==
                launch['sentinel_words_remaining'] == launch['launch_rc'] == launch['sync_rc'] == 0 and
                launch['readback_d2h_bytes'] == launch['sentinel_prelaunch_d2h_bytes'] ==
                launch['sentinel_h2d_bytes'] == 1376256, 'incomplete_two_sentinel_proof')
    stations = trial['stations']
    require(stations['schema'] == 'h3.convrot.projection_stations/v1' and
            stations['activation_contract'] == CONTRACT and stations['out_dtype'] == 'bf16' and
            stations['shape'] == {'m': 16, 'n': 21504, 'k': 5376} and
            set(stations['stations']) == set(STATIONS) and
            all(re.fullmatch(r'[0-9a-f]{64}', stations['stations'][key]) for key in STATIONS) and
            all(stations['pins'][key] == value for key, value in PINS.items()) and
            stations['blocked_accumulator_bytes'] == 1376256, 'station_manifest_invalid')
    require(trial['output_sha256'] == stations['stations']['output'] and
            trial['output_bytes'] == 16 * 21504 * 2 and trial['epilogue_rows'] == 16,
            'epilogue_output_mismatch')
    require(all(math.isfinite(trial[key]) and trial[key] >= 0 for key in TIMING_KEYS),
            'missing_host_timings')
    return {
        'schema': 'h3.convrot.ck_contract_device_result/v1',
        'run_id': RUN,
        'executed_review_commit': reg['review'],
        'scope_comment': SCOPE_URL,
        'start_comment': reg['start_comment'],
        'scope': 'One real block-0 QKV weight under the published 4090 activation and epilogue contracts; '
                 'host reference quantiser and epilogue, device INT8 accumulation only.',
        'activation_contract': CONTRACT,
        'out_dtype': 'bf16',
        'stations': stations,
        'accumulator': {
            'total_words_compared': sum(launch['words'] for launch in launches),
            'total_mismatching_words': sum(launch['mismatching_i32_words'] for launch in launches),
            'max_abs_i32_difference': max(launch['max_abs_i32_difference'] for launch in launches),
            'expected_i32_mn_sha256': trial['expected_i32_mn_sha256'],
            'per_launch': [{key: launch[key] for key in
                            ('sequence', 'sentinel', 'words', 'exact_accumulator_match',
                             'sentinel_prelaunch_exact', 'sentinel_words_remaining',
                             'got_i32_mn_sha256', 'expected_i32_mn_sha256',
                             'witness_first_i32', 'witness_last_i32', 'witness_match',
                             'launch_rc', 'sync_rc', 'launch_and_sync_wall_s',
                             'readback_d2h_bytes', 'readback_wall_s')}
                           for launch in launches],
        },
        'kernel': {key: trial[key] for key in
                   ('kernel_symbol', 'object_sha256', 'metadata_sha256', 'disassembly_sha256',
                    'generated_signature_cce_sha256', 'b05_receipt_sha256', 'reused_b05_object',
                    'build_cce_returned', 'block_dim', 'core_count', 'elf_kernel_text_bytes',
                    'mmad_instruction_lines', 'writeback_instruction_lines',
                    'ub_to_gm_instruction_lines', 'isa_token_pattern')},
        'input_pins': PINS,
        'transfer_and_memory': {key: trial[key] for key in
                                ('operands', 'staging_h2d_payload_bytes', 'input_prelaunch_exact',
                                 'input_prelaunch_d2h_bytes', 'operands_unchanged',
                                 'input_audit_d2h_bytes', 'peak_allocated_bytes',
                                 'peak_reserved_bytes')},
        'host_wall_s': {**{key: trial[key] for key in TIMING_KEYS},
                        'diagnostic': finish['diagnostic_wall_s'],
                        'wrapper': launcher['wall_s'],
                        'timing_scope': finish['timing_scope']},
        'runtime': {key: finish[key] for key in
                    ('device_scope', 'actual_compile_full_soc', 'actual_compile_arch', 'torch',
                     'torch_npu', 'amp_enabled', 'compiler_tool_sha256', 'sdk_env_sha256',
                     'bridge_sha256', 'original_modes', 'process_math_modes_restored',
                     'collectives', 'model_asset_loaded', 'model_forwards', 'service_started',
                     'precision_accepted', 'weight_scale_applied')},
        'dispatch': {'one_job': True, 'launch_intent_utc': intent['at_utc'],
                     'controller_sha256': reg['controller_sha256'], 'pins': reg['pins'],
                     'handoff_age_ns': attempt['handoff_age_ns'],
                     'lease_remaining_lower_bound_ns': attempt['lease_remaining_lower_bound_ns'],
                     'wrapper_exit_code': launcher['exit_code'], 'no_replay': True,
                     'timeout_marker': False},
        'target_receipts': {name: {'sha256': row['sha256'], 'bytes': row['bytes']}
                            for name, row in files.items()},
        'lease': dict(lease, released_and_verified=True),
        'cleanup': {key: rec[key] for key in ('cleanup_safe', 'errors', 'attempt_pid_present',
                                              'scoped_pids', 'root_ipc', 'unix_sockets', 'npu')},
        'not_claimed': ['the activation quantiser and epilogue ran on the host as diagnostics, not on the device',
                        'no 4090 execution, no paired comparison, no production activation or output',
                        'no full layer, offload integration, audio/video clip, concurrency or throughput result',
                        'launch timings are two host submit+sync measurements, not kernel or clip latency'],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('controller_receipts', type=Path)
    print(json.dumps(summarize(parser.parse_args().controller_receipts), indent=2,
                     sort_keys=True, ensure_ascii=False, allow_nan=False))