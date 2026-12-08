#!/usr/bin/env python3
"""C02: the 910A side of one QKV projection under the published 4090 contracts.

Reads the pinned real block-0 weight, quantises the frozen float rows with the
Comfy Kitchen activation contract, runs the already verified B05 integer kernel
(no recompile), applies the CUTLASS dequant epilogue on the host as a
diagnostic, and freezes the five station digests a paired run compares.

Not a deployment path: the quantiser and epilogue here are host-side reference
implementations, and no 4090 execution or timing is implied.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import struct
import sys
import time
from hashlib import sha256
from pathlib import Path

if __package__:
    from . import ck_activation_contract as ck
    from . import ck_epilogue_contract as epi
    from . import ck_projection_model as model
    from . import real_qkv as reference
    from . import real_qkv_inputs as c01_inputs
    from . import run_i8_micro as common
    from . import run_qkv_slab as slab_run
    from . import run_real_qkv as c01
else:
    import ck_activation_contract as ck
    import ck_epilogue_contract as epi
    import ck_projection_model as model
    import real_qkv as reference
    import real_qkv_inputs as c01_inputs
    import run_i8_micro as common
    import run_qkv_slab as slab_run
    import run_real_qkv as c01

need = common.require
RUN_ID = 'ckquant20261208c02'
SCOPE = 'convrot_ts58_card0_block0_ck_contract'
ROOT = Path('/home/h3-convrot-i8-' + RUN_ID)
CONTRACT = model.CK_CONTRACT
SOURCES = ('run_convrot_ckquant.sh', 'run_ckquant.py', 'ck_activation_contract.py',
           'ck_epilogue_contract.py', 'ck_projection_model.py', 'run_real_qkv.py',
           'real_qkv.py', 'real_qkv_inputs.py', 'run_qkv_slab.py', 'run_i8_micro.py',
           'qkv_i8_slab.py', 'qkv_i8_fixture.py')
K, N, M = reference.K, reference.N, reference.M
OUT_DTYPE = 'bf16'


def frozen_rows():
    """The exact float rows behind the frozen C01 diagnostic activation."""
    rows = [[__import__('math').sin(0.001 * ((m + 1) * (i + 3)) + 0.37 * 20261208 % 1.0)
             for i in range(K)] for m in range(M)]
    need(all(len(row) == K for row in rows), 'frozen_row_shape')
    return rows


def quantise(rows):
    """Independent CK-contract reference quantiser (offline code path, host only)."""
    out, scales = model.quantize_rows(rows, CONTRACT)
    need(len(out) == M and all(len(row) == K for row in out) and len(scales) == M, 'quantiser_shape')
    return out, scales


def unpack_weight(readonly_view):
    """Repack every saved I8 panel into the kernel's GM layout without changing bytes."""
    packed = bytearray(N * K)
    dst = memoryview(packed)
    end = 0
    for start, panel in slab_run.slab.iter_weight_panels(readonly_view):
        need(start == end and len(panel) == slab_run.slab.PANEL_BYTES, 'weight_panel_extent')
        end += len(panel)
        dst[start:end] = panel
    need(end == N * K, 'packed_weight_extent')
    return packed


def read_operands():
    """Read the pinned block-0 tensors and build CK-contract operands plus the oracle."""
    rows = frozen_rows()
    with reference.checked_file(c01_inputs.WEIGHTS_PATH, c01_inputs._check_file) as (fd, st):
        header, offset, header_sha = reference.read_header(
            fd, st.st_size, expected_length=c01_inputs.HEADER_SIZE,
            expected_sha=c01_inputs.HEADER_SHA)
        table = reference.tensor_table(header, offset, st.st_size)
        (wname, wmeta), (sname, smeta) = reference.locate_qkv(table, block=0)
        need((wname, sname) == (c01_inputs.WEIGHT_NAME, c01_inputs.SCALE_NAME),
             'block0_tensor_name_changed')
        need(wmeta['shape'] == [N, K] and wmeta['dtype'] == 'I8' and
             smeta['shape'] == [N, 1] and smeta['dtype'] == 'F32', 'block0_tensor_layout')
        weight_bytes = reference.read_range(fd, wmeta)
        scale_bytes = reference.read_range(fd, smeta)
    need(sha256(weight_bytes).hexdigest() == c01_inputs.WEIGHT_SHA, 'weight_hash_changed')
    need(sha256(scale_bytes).hexdigest() == c01_inputs.SCALE_SHA, 'weight_scale_hash_changed')
    q8, row_scales = quantise(rows)
    weight_scales = [epi.f32(value) for (value,) in struct.iter_unpack('<f', scale_bytes)]
    need(len(weight_scales) == N, 'weight_scale_extent')
    expected = reference.reference_i32(model_bytes(q8), weight_bytes)
    activation = slab_run.slab.pack_activation_i8(model_bytes(q8))
    packed_weight = unpack_weight(memoryview(weight_bytes).cast('B'))
    facts = {
        'weight_sha256': c01_inputs.WEIGHT_SHA, 'weight_scale_sha256': c01_inputs.SCALE_SHA,
        'header_sha256': header_sha, 'activation_contract': CONTRACT,
        'float_input_sha256': model.digest(model.float_bytes(rows)),
        'activation_i8_sha256': model.digest(model_bytes(q8)),
        'activation_row_scale_sha256': model.digest(model.scale_bytes(row_scales)),
        'packed_weight_sha256': model.digest(packed_weight),
        'packed_activation_sha256': model.digest(activation),
    }
    return (activation, packed_weight, bytearray([17]) * 32, bytearray([237]) * 32), \
        expected, weight_scales, row_scales, facts


def model_bytes(signed_rows):
    return bytes(value & 0xFF for row in signed_rows for value in row)


def stations(facts, expected, row_scales, weight_scales, output_bytes):
    need(len(expected) == M and all(len(row) == N for row in expected) and
         len(output_bytes) == M * N * 2, 'station_shapes')
    return {
        'schema': 'h3.convrot.projection_stations/v1', 'activation_contract': CONTRACT,
        'out_dtype': OUT_DTYPE, 'shape': {'m': M, 'n': N, 'k': K},
        'stations': {
            'float_input': facts['float_input_sha256'],
            'activation_i8': facts['activation_i8_sha256'],
            'activation_row_scale': facts['activation_row_scale_sha256'],
            'accumulator_i32': model.digest(
                b''.join(struct.pack('<i', value) for row in expected for value in row)),
            'output': model.digest(output_bytes),
        },
        'pins': {'weight_sha256': facts['weight_sha256'],
                 'weight_scale_sha256': facts['weight_scale_sha256'],
                 'header_sha256': facts['header_sha256']},
        'blocked_accumulator_bytes': M * N * 4,
    }


def epilogue(expected, row_scales, weight_scales):
    rows = epi.finalize_matrix(expected, row_scales, weight_scales, bias=None, out_dtype=OUT_DTYPE)
    return rows, epi.as_bytes(rows, OUT_DTYPE)


def run_case(torch, torch_npu, plat, lib, report, row):
    row['phase'] = 'ck_contract_capacity'
    row.update(slab_run.capacity(plat, lib))
    row['phase'] = 'verify_saved_b05_object'
    with c01.existing_kernel(row) as (path, symbol):
        row['phase'] = 'read_block0_and_quantise'
        report['weight_read_attempted'] = True
        start = time.perf_counter()
        raw, expected, weight_scales, row_scales, facts = read_operands()
        row['prepare_wall_s'] = time.perf_counter() - start
        report['model_asset_loaded'] = True
        row['out_dtype'] = OUT_DTYPE
        row.update({k: facts[k] for k in ('weight_sha256', 'weight_scale_sha256', 'header_sha256',
                                          'activation_contract', 'float_input_sha256',
                                          'activation_i8_sha256', 'activation_row_scale_sha256',
                                          'packed_weight_sha256', 'packed_activation_sha256')})
        witnesses = (int(expected[0, 0]), int(expected[0, N - 1]))
        expected_sha = sha256(expected.astype('<i4').tobytes()).hexdigest()
        row['expected_i32_mn_sha256'] = expected_sha
        row['witness_first_i32'], row['witness_last_i32'] = witnesses

        def compare_readback(y):
            result = reference.compare(y, expected)
            result['witness_first_i32'], result['witness_last_i32'] = (
                result.pop('witness_first'), result.pop('witness_last'))
            result['witness_match'] = (result['witness_first_i32'], result['witness_last_i32']) == witnesses
            return result

        handle = slab_run.register_verified(lib, path, symbol, row)
        slab_run.measure_registered(torch, torch_npu, lib, handle, symbol, raw, compare_readback,
                                    expected_sha, 'witness_match', row)
        row['phase'] = 'ck_epilogue_and_stations'
        epilogue_rows, output = epilogue(expected, row_scales, weight_scales)
        row['stations'] = stations(facts, expected, row_scales, weight_scales, output)
        row['output_sha256'] = model.digest(output)
        row['output_bytes'] = len(output)
        row['epilogue_rows'] = len(epilogue_rows)
    row['phase'] = 'complete'


def record(name, data):
    common.write_new(ROOT / name, (json.dumps(data, sort_keys=True, allow_nan=False) + '\n').encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--describe', action='store_true')
    mode.add_argument('--diagnostic-only', action='store_true')
    if parser.parse_args().describe:
        print(json.dumps(dict(run_id=RUN_ID, scope=SCOPE, shape_mkn=[M, K, N], physical_card=0,
                              activation_contract=CONTRACT, out_dtype=OUT_DTYPE, not_executed=True,
                              new_compile=False, full_model=False, uses_real_weights=True),
                         sort_keys=True))
        return 0
    common.check_private_runtime_root(ROOT, __file__)
    need(__debug__ and all(Path(mod.__file__).resolve() == ROOT / name for mod, name in (
        (common, 'run_i8_micro.py'), (slab_run, 'run_qkv_slab.py'), (slab_run.fx, 'qkv_i8_fixture.py'),
        (slab_run.slab, 'qkv_i8_slab.py'), (reference, 'real_qkv.py'),
        (c01_inputs, 'real_qkv_inputs.py'), (ck, 'ck_activation_contract.py'),
        (epi, 'ck_epilogue_contract.py'), (model, 'ck_projection_model.py'),
        (c01, 'run_real_qkv.py'))), 'wrong_staged_source')
    need(common.read_small(ROOT / 'launcher-started', 64, private=True) == (RUN_ID + '\n').encode(),
         'wrong_launch_intent')
    started = time.perf_counter()
    boot = common.BOOT.read_text().strip()
    signal.signal(signal.SIGTERM, common.stop_on_term)
    report = dict(schema='h3.convrot.integer_probe/v1', scope=SCOPE, run_id=RUN_ID, completed=False,
                  exact_accumulator_match=False, phase='lease_and_sources', trials=[],
                  precision_accepted=False, model_forwards=0, model_asset_loaded=False,
                  weight_read_attempted=False, weight_scale_applied=True, service_started=False,
                  collectives=0, activation_contract=CONTRACT, out_dtype=OUT_DTYPE,
                  timing_scope='host wall incl sync; explicit copies separately; no profiler or kernel event time')
    rc = 1
    try:
        pins = {name: common.digest(common.read_small(ROOT / name, common.SOURCE_LIMIT, private=True))
                for name in SOURCES}
        gate = json.loads(common.read_small(ROOT / 'execution-gate.json', 8192, private=True))
        now_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        admission = common.checked_handoff(gate, boot_id=boot, now_ns=now_ns, source_hashes=pins,
                                           scope=SCOPE, run_id=RUN_ID, sources=SOURCES)
        c01.check_deadline(os.environ.get('CONVROT_ADMIT_UNTIL_NS'),
                           gate['clock']['target_boottime_ns'], now_ns)
        record('attempt.json', dict(schema='h3.convrot.integer_attempt/v1', scope=SCOPE,
                                    run_id=RUN_ID, pid=os.getpid(), boot_id=boot,
                                    boottime_ns=now_ns, sources=pins, **admission))
        sdk = common.SDK.resolve(strict=True)
        need(common.digest(common.read_small((common.SDK / 'set_env.sh').resolve(strict=True),
                                             common.SOURCE_LIMIT))
             == gate['cann_env_sha256'] == slab_run.CANN_SHA and
             common.digest(common.read_small(common.BRIDGE, 4 << 20)) == common.BRIDGE_SHA,
             'ck_contract_sdk_or_bridge_changed')
        report.update(sdk_env_sha256=slab_run.CANN_SHA, bridge_sha256=common.BRIDGE_SHA)

        def measure(torch, torch_npu, plat, _tik_not_used, _llvm_not_used, lib):
            report['phase'] = 'block0_ck_contract'
            row = {'shape_mkn': [M, K, N], 'launches': []}
            report['trials'].append(row)
            run_case(torch, torch_npu, plat, lib, report, row)

        common.with_checked_runtime(report, sdk, measure)
        report.update(completed=True, exact_accumulator_match=True,
                      phase='ck_contract_complete_not_approved')
        rc = 0
    except Exception as exc:
        report['error_type'] = type(exc).__name__
        report['error_code'] = (str(exc) if isinstance(exc, reference.AuditError)
                                else common.native_failure_code(exc))
        common.write_new(ROOT / 'private-error.txt',
                         (type(exc).__name__ + ': ' + str(exc)).encode(errors='replace')[:8192])
    report['diagnostic_wall_s'] = time.perf_counter() - started
    record('receipt.json', report)
    return rc


if __name__ == '__main__':
    sys.exit(main())