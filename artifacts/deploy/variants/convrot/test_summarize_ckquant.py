"""Offline checks for the C02 receipt packager: fail-closed on every gate.

Builds synthetic controller state in a temporary directory; never touches a
device, the real receipts, weights or the network.
"""
import copy
import json
import tempfile
from pathlib import Path
import unittest

if __package__:
    from . import summarize_ckquant as pack
else:
    import summarize_ckquant as pack

HERE = Path(__file__).resolve().parent
BOOT = '33359844-dcaa-491b-93a6-da58abd75340'
IDLE = {'device_count': 8, 'healthy': True, 'model_by_npu': ['910A'] * 8,
        'util_by_npu': [0] * 8, 'compute_pid_count': 0}
COMMENT = 'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7512000000'


def pins():
    staged = ('run_convrot_ckquant.sh', 'run_ckquant.py', 'ck_activation_contract.py',
              'ck_epilogue_contract.py', 'ck_projection_model.py', 'run_real_qkv.py',
              'real_qkv.py', 'real_qkv_inputs.py', 'run_qkv_slab.py', 'run_i8_micro.py',
              'qkv_i8_slab.py', 'qkv_i8_fixture.py')
    return {name: ('%064x' % (index + 1)) for index, name in enumerate(staged)}, \
        {'ts58_host_audit.py': '%064x' % 99}


def state():
    staged, extra = pins()
    b05 = json.loads((HERE / 'ts58_qkv20261208b05.json').read_text())['kernel']
    stations = {
        'schema': 'h3.convrot.projection_stations/v1',
        'activation_contract': pack.CONTRACT, 'out_dtype': 'bf16',
        'shape': {'m': 16, 'n': 21504, 'k': 5376},
        'stations': {'float_input': 'a' * 64, 'activation_i8': 'b' * 64,
                     'activation_row_scale': 'c' * 64, 'accumulator_i32': 'd' * 64,
                     'output': 'e' * 64},
        'pins': dict(pack.PINS), 'blocked_accumulator_bytes': 1376256,
    }
    launches = [{'sequence': 1, 'sentinel': 1 << 29, 'words': 344064,
                 'sentinel_prelaunch_exact': True, 'sentinel_words_remaining': 0,
                 'sentinel_h2d_bytes': 1376256, 'sentinel_prelaunch_d2h_bytes': 1376256,
                 'readback_d2h_bytes': 1376256, 'got_i32_mn_sha256': 'f' * 64,
                 'expected_i32_mn_sha256': 'f' * 64, 'mismatching_i32_words': 0,
                 'max_abs_i32_difference': 0, 'exact_accumulator_match': True,
                 'witness_first_i32': 138414, 'witness_last_i32': 180631,
                 'witness_match': True, 'launch_rc': 0, 'sync_rc': 0,
                 'launch_and_sync_wall_s': 0.5, 'readback_wall_s': 0.1},
                {'sequence': 2, 'sentinel': -(1 << 29), 'words': 344064,
                 'sentinel_prelaunch_exact': True, 'sentinel_words_remaining': 0,
                 'sentinel_h2d_bytes': 1376256, 'sentinel_prelaunch_d2h_bytes': 1376256,
                 'readback_d2h_bytes': 1376256, 'got_i32_mn_sha256': 'f' * 64,
                 'expected_i32_mn_sha256': 'f' * 64, 'mismatching_i32_words': 0,
                 'max_abs_i32_difference': 0, 'exact_accumulator_match': True,
                 'witness_first_i32': 138414, 'witness_last_i32': 180631,
                 'witness_match': True, 'launch_rc': 0, 'sync_rc': 0,
                 'launch_and_sync_wall_s': 0.3, 'readback_wall_s': 0.1}]
    trial = {
        'phase': 'complete', 'shape_mkn': [16, 5376, 21504], 'block_dim': 24,
        'kernel_symbol': b05['symbol'] if 'symbol' in b05 else b05.get('kernel_symbol'),
        'reused_b05_object': True, 'build_cce_returned': False,
        'b05_receipt_sha256': 'e1199e0f8f900315a1fc863f5ce8d18c712baf6c53f9805ce1eee0347704595e',
        'object_sha256': b05['object_sha256'], 'metadata_sha256': b05['metadata_sha256'],
        'disassembly_sha256': b05['disassembly_sha256'],
        'generated_signature_cce_sha256': b05['generated_signature_cce_sha256'],
        'explicit_five_gm_abi_verified': True, 'registered_from_sealed_bytes': True,
        'registration_nonnull': True, 'input_prelaunch_exact': True,
        'operands_unchanged': True, 'repeat_i32_words_identical': True,
        'staging_h2d_payload_bytes': 115691584, 'input_prelaunch_d2h_bytes': 115691584,
        'input_audit_d2h_bytes': 115691584,
        'float_input_sha256': '1' * 64, 'activation_i8_sha256': '2' * 64,
        'activation_row_scale_sha256': '3' * 64, 'packed_weight_sha256': '4' * 64,
        'packed_activation_sha256': '5' * 64, 'expected_i32_mn_sha256': 'f' * 64,
        'activation_contract': pack.CONTRACT, 'out_dtype': 'bf16',
        **pack.PINS,
        'operands': [{'shape': [168, 16, 32], 'dtype': 'torch.int8', 'bytes': 86016, 'format': 2}],
        'core_count': 32, 'elf_kernel_text_bytes': 1220, 'mmad_instruction_lines': 12,
        'writeback_instruction_lines': 1, 'ub_to_gm_instruction_lines': 2,
        'isa_token_pattern': 'DMMMMMMMMMMMMWD',
        'peak_allocated_bytes': 117528576, 'peak_reserved_bytes': 119537664,
        'core_count': 32, 'compiler_core_count': 32,
        'prepare_wall_s': 1.0, 'registration_wall_s': 0.001,
        'staging_h2d_wall_s': 0.01, 'input_prelaunch_d2h_wall_s': 0.15,
        'input_audit_d2h_wall_s': 0.15,
        'stations': stations, 'output_sha256': stations['stations']['output'],
        'output_bytes': 16 * 21504 * 2, 'epilogue_rows': 16,
        'launches': launches,
    }
    finish = {
        'schema': 'h3.convrot.integer_probe/v1', 'run_id': pack.RUN, 'scope': pack.SCOPE,
        'completed': True, 'exact_accumulator_match': True, 'process_math_modes_restored': True,
        'model_asset_loaded': True, 'weight_scale_applied': True, 'precision_accepted': False,
        'service_started': False, 'collectives': 0, 'model_forwards': 0,
        'activation_contract': pack.CONTRACT, 'out_dtype': 'bf16',
        'diagnostic_wall_s': 35.0,
        'timing_scope': 'host wall incl sync; explicit copies separately; no profiler or kernel event time',
        'device_scope': 'Ascend910A/physical0', 'actual_compile_full_soc': 'Ascend910A',
        'actual_compile_arch': 'dav-c100', 'torch': '2.10.0+cpu',
        'torch_npu': '2.10.0.post7', 'amp_enabled': False,
        'compiler_tool_sha256': '%064x' % 7, 'sdk_env_sha256': '%064x' % 8,
        'bridge_sha256': '%064x' % 9, 'original_modes': [False, True, False],
        'trials': [trial],
    }
    attempt = {'run_id': pack.RUN, 'scope': pack.SCOPE, 'start_comment': COMMENT,
               'boot_id': BOOT, 'sources': staged, 'boottime_ns': 5_619_340_758_306_150,
               'handoff_age_ns': 15_095_149_810,
               'lease_remaining_lower_bound_ns': 2_376_928_864_190}
    launcher = {'schema': 'h3.convrot.integer_launcher_result/v1', 'run_id': pack.RUN,
                'no_replay': True, 'exit_code': 0, 'wall_s': 45, 'timeout_marker': False}
    lease = {'host': 'ts-58', 'pool': 'dormant', 'note': '#30:' + pack.RUN,
             'claimed_at': '2026-12-08T07:27:01+00:00',
             'expires_at': '2026-12-08T08:07:01+00:00'}
    return {
        'registration.json': {'review': 'f' * 40, 'consent_comment': pack.SCOPE_URL,
                              'start_comment': COMMENT, 'scope': pack.SCOPE,
                              'pins': dict(staged, **extra),
                              'controller_sha256': '%064x' % 6},
        'result.json': {'run_id': pack.RUN, 'review': 'f' * 40, 'start_comment': COMMENT,
                        'success': True, 'receipt_gate_passed': True,
                        'stage_or_launch_sent': True, 'stage_markers': ['C01_STAGED_SHA_VERIFIED'],
                        'outcome': 'real_qkv_gate_passed', 'lease_disposition': 'released_verified',
                        'transport_return_code': 0, 'cleanup_safe': True, 'verified_cases': 1,
                        'verified_launches': 2, 'exact_i32_words_per_launch': 344064},
        'lease.json': lease,
        'one-launch-intent.json': {'review': 'f' * 40, 'start_comment': COMMENT,
                                   'no_replay': True, 'target_admit_until_ns': 1,
                                   'at_utc': '2026-12-08T07:27:08+00:00'},
        'preflight.json': {'schema': 1, 'mode': 'preflight', 'run_id': pack.RUN,
                           'host': 'ascend58', 'root': str(pack) and
                           '/home/h3-convrot-i8-ckquant20261208c02', 'ok': True, 'errors': [],
                           'boot_id': BOOT, 'boottime_ns': 5_619_340_000_000_000,
                           'npu': copy.deepcopy(IDLE), 'cann_env_sha256': '%064x' % 8,
                           'bridge_sha256': '%064x' % 9},
        'reconcile.json': {'schema': 1, 'mode': 'reconcile', 'run_id': pack.RUN,
                           'host': 'ascend58', 'root': '/home/h3-convrot-i8-ckquant20261208c02',
                           'ok': True, 'errors': [], 'cleanup_safe': True,
                           'attempt_pid_present': False, 'scoped_pids': [], 'root_ipc': [],
                           'unix_sockets': [], 'boot_id': BOOT,
                           'boottime_ns': 5_619_400_000_000_000, 'npu': copy.deepcopy(IDLE),
                           'files': {'attempt.json': {'exists': True, 'bytes': 1333,
                                                      'sha256': 'a' * 64, 'summary': attempt},
                                     'receipt.json': {'exists': True, 'bytes': 5639,
                                                      'sha256': 'b' * 64, 'summary': finish},
                                     'launcher-result.json': {'exists': True, 'bytes': 147,
                                                              'sha256': 'c' * 64,
                                                              'summary': launcher}}},
    }


class Packager(unittest.TestCase):
    def write(self, directory, files):
        for name, body in files.items():
            (Path(directory) / name).write_text(json.dumps(body))

    def test_valid_state_is_packed_with_the_five_stations(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write(directory, state())
            receipt = pack.summarize(Path(directory))
        self.assertEqual(receipt['run_id'], pack.RUN)
        self.assertEqual(receipt['activation_contract'], pack.CONTRACT)
        self.assertEqual(set(receipt['stations']['stations']), set(pack.STATIONS))
        self.assertEqual(receipt['accumulator']['total_words_compared'], 688128)
        self.assertEqual(receipt['accumulator']['total_mismatching_words'], 0)
        self.assertTrue(receipt['lease']['released_and_verified'])
        self.assertTrue(receipt['runtime']['weight_scale_applied'])

    def test_every_gate_is_fail_closed(self):
        mutations = {
            'not_released': lambda files: files['result.json'].update(lease_disposition='held'),
            'wrong_contract': lambda files: files['reconcile.json']['files']['receipt.json']
            ['summary'].update(activation_contract='c01-diagnostic-binary64-int8'),
            'mismatching_words': lambda files: files['reconcile.json']['files']['receipt.json']
            ['summary']['trials'][0]['launches'][0].update(mismatching_i32_words=1),
            'station_output_mismatch': lambda files: files['reconcile.json']['files']['receipt.json']
            ['summary']['trials'][0].update(output_sha256='0' * 64),
            'cleanup_not_safe': lambda files: files['reconcile.json'].update(cleanup_safe=False),
            'device_busy': lambda files: files['reconcile.json']['npu'].update(util_by_npu=[7] + [0] * 7),
            'wrong_scope': lambda files: files['reconcile.json']['files']['receipt.json']
            ['summary'].update(scope='convrot_ts58_card0_block0_real_i8'),
            'missing_pin': lambda files: files['reconcile.json']['files']['receipt.json']
            ['summary']['trials'][0].pop('activation_row_scale_sha256'),
            'kernel_rebuilt': lambda files: files['reconcile.json']['files']['receipt.json']
            ['summary']['trials'][0].update(build_cce_returned=True),
            'b05_identity_changed': lambda files: files['reconcile.json']['files']['receipt.json']
            ['summary']['trials'][0].update(object_sha256='0' * 64),
            'sentinel_missing': lambda files: files['reconcile.json']['files']['receipt.json']
            ['summary']['trials'][0]['launches'][1].update(sentinel_prelaunch_exact=False),
            'output_extent_wrong': lambda files: files['reconcile.json']['files']['receipt.json']
            ['summary']['trials'][0].update(output_bytes=1),
            'intent_changed': lambda files: files['one-launch-intent.json'].update(no_replay=False),
            'sources_changed': lambda files: files['reconcile.json']['files']['attempt.json']
            ['summary']['sources'].update(run_ckquant='0' * 64),
        }
        for name, mutate in mutations.items():
            with self.subTest(gate=name), tempfile.TemporaryDirectory() as directory:
                files = state()
                mutate(files)
                self.write(directory, files)
                with self.assertRaises(ValueError):
                    pack.summarize(Path(directory))

    def test_missing_receipt_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            files = state()
            (Path(directory) / 'reconcile.json').write_text(json.dumps(files['reconcile.json']))
            with self.assertRaises(FileNotFoundError):
                pack.summarize(Path(directory))


if __name__ == '__main__':
    unittest.main()