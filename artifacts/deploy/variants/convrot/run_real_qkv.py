#!/usr/bin/env python3
"""One C01 device comparison: block-0 real I8 weights, diagnostic activation, no model forward.

Consumes the previously verified B05 binary, not a freshly built or alternate
kernel. A missing artifact or a different oracle is a refusal, not a fallback.
No weight, activation, disassembly, or full output leaves the asset host.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import sys
import time

if __package__:
    from . import real_qkv as reference, real_qkv_inputs as inputs, run_qkv_slab as slab_run
else:
    import real_qkv as reference
    import real_qkv_inputs as inputs
    import run_qkv_slab as slab_run

common = slab_run.common
need = common.require
RUN_ID = 'realqkv20261208c01'
SCOPE = 'convrot_ts58_card0_block0_real_i8'
ROOT = Path('/home/h3-convrot-i8-' + RUN_ID)
B05_RUN = 'qkv20261208b05'
B05_ROOT = Path('/home/h3-convrot-i8-' + B05_RUN)
B05_RECEIPT = 'e1199e0f8f900315a1fc863f5ce8d18c712baf6c53f9805ce1eee0347704595e'
OBJECT = '21ade38e1353f7d6d54a64e1b3bb56265d5ed51a07ef38daa89f2dc492b9659b'
METADATA = '65d3c677caccb008df903fe7b9ffdf248f93e9c875ad56877a4a000b7a8e3b0d'
DISASSEMBLY = '5c32daffd35ddcf3dedf34900b50aaed83782adfb2c6a1279423e8ab5ffce7d6'
GENERATED_CCE = '7cf2b8773831b130c156539a488d8b06b716c954f500d96833a6f0f4c4ab93d0'
ORACLE = '897ca992d6c425498bb32b75cc252d62afca2f93d3226585a5dc980521b16412'
SOURCES = ('run_convrot_real_qkv.sh', 'run_real_qkv.py', 'real_qkv.py', 'real_qkv_inputs.py',
           'run_qkv_slab.py', 'run_i8_micro.py', 'qkv_i8_slab.py', 'qkv_i8_fixture.py')
EVIDENCE_PINS = {
    'weight_sha256': 'dd89453b4fafaac7aa6b3431b08b9dc3c2a65880396da10a21d445f89f64ff83',
    'weight_scale_sha256': '2ce37d1796e822f7ee809aa21f04bd075c1ac6943caebbc86a61d63baac4e90e',
    'header_sha256': 'c1a65ff59085cbed8a6ea7c935ae7e58b1d2f870239df54c58a68fb7989e1cd8',
    'activation_sha256': '0ecd9f86d72e561048f2967a829919f27b5c224875fd6d22d2a349c9cc8712fd',
    'measured_oracle_sha256': ORACLE,
}


def pinned_generated(root, relative, limit, expected):
    data = common.read_generated(root / relative, limit, root=root)
    need(common.digest(data) == expected, 'b05_artifact_digest_mismatch')
    return data


def inspect_b05(root):
    """Verify immutable identities *before* registration; old files are never changed."""
    rcpt = json.loads(pinned_generated(root, 'receipt.json', 65536, B05_RECEIPT))
    need(rcpt['schema'] == 'h3.convrot.integer_probe/v1' and rcpt['run_id'] == B05_RUN
         and rcpt['completed'] is True and rcpt['exact_accumulator_match'] is True
         and rcpt['process_math_modes_restored'] is True and len(rcpt['trials']) == 1, 'b05_receipt_not_passed')
    old = rcpt['trials'][0]
    need(old.get('object_sha256') == OBJECT and old.get('metadata_sha256') == METADATA
         and old.get('disassembly_sha256') == DISASSEMBLY and old.get('generated_signature_cce_sha256') == GENERATED_CCE
         and old.get('explicit_five_gm_abi_verified') is True and old.get('registered_from_sealed_bytes') is True
         and old.get('repeat_i32_words_identical') is True and len(old['launches']) == 2
         and all(t.get('exact_accumulator_match') is True for t in old['launches']), 'b05_evidence_not_bound')
    name = slab_run.slab.KERNEL
    stem = Path('build-qkv/kernel_meta') / name
    obj = pinned_generated(root, stem.with_suffix('.o'), 2 << 20, OBJECT)
    meta = pinned_generated(root, stem.with_suffix('.json'), 65536, METADATA)
    dump = pinned_generated(root, 'build-qkv/device-disassembly.txt', 2 << 20, DISASSEMBLY)
    symbol = common.exact_kernel_metadata(obj, json.loads(meta), name, block_dim=24)
    span = common.device_kernel_span(obj, symbol)
    isa = common.isa_chain_evidence(dump.decode('ascii'), span, obj)
    need(symbol == old['kernel_symbol'] and span.size == 1220 and
         all(old[k] == v for k, v in isa.items()), 'b05_binary_or_isa_mismatch')
    return obj, symbol, dict(isa, kernel_symbol=symbol, object_sha256=OBJECT, metadata_sha256=METADATA,
                             disassembly_sha256=DISASSEMBLY, generated_signature_cce_sha256=GENERATED_CCE,
                             b05_receipt_sha256=B05_RECEIPT, explicit_five_gm_abi_verified=True,
                             reused_b05_object=True, build_cce_returned=False)


@contextmanager
def existing_kernel(row):
    obj, symbol, facts = inspect_b05(B05_ROOT)
    with common.sealed_kernel_object(obj) as (_, path):
        row.update(facts)
        yield path, symbol


def validate_inputs(raw, facts):
    need(len(raw) == 4 and all(type(buf) is bytearray for buf in raw)
         and tuple(map(len, raw)) == (86016, 115605504, 32, 32), 'real_packed_input_extent')
    need(all(facts.get(k) == pin for k, pin in EVIDENCE_PINS.items()), 'real_input_or_oracle_not_pinned')
    need(facts.get('packed_activation_sha256') == common.digest(raw[0])
         and facts.get('packed_weight_sha256') == common.digest(raw[1])
         and raw[2] == bytes([17])*32 and raw[3] == bytes([237])*32, 'real_packed_operand_hash')


def run_case(torch, torch_npu, plat, lib, report, row):
    row['phase'] = 'real_qkv_capacity'
    row.update(slab_run.capacity(plat, lib))
    row['phase'] = 'verify_saved_b05_object'
    with existing_kernel(row) as (path, symbol):
        row['phase'] = 'verify_block0_weight_and_reference'
        report['weight_read_attempted'] = True
        start = time.perf_counter()
        raw, expected, facts = inputs.prepare()
        validate_inputs(raw, facts)
        row.update({key: facts[key] for key in (*EVIDENCE_PINS, 'packed_activation_sha256', 'packed_weight_sha256')})
        row['fixture_prepare_wall_s'] = time.perf_counter() - start
        report['model_asset_loaded'] = True
        handle = slab_run.register_verified(lib, path, symbol, row)
        def compare_readback(y):
            result = inputs.compare_output(y, expected)
            # Check the logical coordinate witnesses too; these are two positive
            # real-weight values, not the B05 synthetic ± witness construction.
            result['witness_match'] = (result['witness_match'] is True and
                                       (result['witness_first_i32'], result['witness_last_i32']) == (138414, 180631))
            return result
        slab_run.measure_registered(torch, torch_npu, lib, handle, symbol, raw, compare_readback,
                                    ORACLE, 'witness_match', row)


def check_deadline(text, sample_ns, now_ns):
    # C01 narrows the common 90 s freshness limit to a 30 s final handoff;
    # every comparison uses the same boot clock as the initial preflight.
    need(isinstance(text, str) and text.isascii() and text.isdigit() and 0 < len(text) <= 19,
         'real_admission_deadline_missing')
    need(sample_ns <= now_ns < int(text) <= sample_ns + 30 * common.NS, 'real_admission_deadline_expired')


def record(name, data):
    common.write_new(ROOT / name, (json.dumps(data, sort_keys=True, allow_nan=False) + '\n').encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--describe', action='store_true'); mode.add_argument('--diagnostic-only', action='store_true')
    if parser.parse_args().describe:
        print(json.dumps(dict(run_id=RUN_ID, scope=SCOPE, shape_mkn=[16, 5376, 21504], physical_card=0,
                              expected_i32_mn_sha256=ORACLE, object_sha256=OBJECT, not_executed=True,
                              new_compile=False, full_model=False, uses_real_weights=True), sort_keys=True)); return 0
    common.check_private_runtime_root(ROOT, __file__)
    need(__debug__ and all(Path(mod.__file__).resolve() == ROOT / name for mod, name in (
        (common, 'run_i8_micro.py'), (slab_run, 'run_qkv_slab.py'), (slab_run.fx, 'qkv_i8_fixture.py'),
        (slab_run.slab, 'qkv_i8_slab.py'), (reference, 'real_qkv.py'), (inputs, 'real_qkv_inputs.py'))), 'wrong_staged_source')
    need(common.read_small(ROOT / 'launcher-started', 64, private=True) == (RUN_ID+'\n').encode(), 'wrong_launch_intent')
    started = time.perf_counter(); boot = common.BOOT.read_text().strip(); signal.signal(signal.SIGTERM, common.stop_on_term)
    report = dict(schema='h3.convrot.integer_probe/v1', scope=SCOPE, run_id=RUN_ID, completed=False,
                  exact_accumulator_match=False, phase='lease_and_sources', trials=[], precision_accepted=False,
                  model_forwards=0, model_asset_loaded=False, weight_read_attempted=False, weight_scale_applied=False,
                  service_started=False, collectives=0,
                  timing_scope='host wall incl sync; explicit copies separately; no profiler or kernel event time')
    rc = 1
    try:
        pins = {name: common.digest(common.read_small(ROOT/name, common.SOURCE_LIMIT, private=True)) for name in SOURCES}
        gate = json.loads(common.read_small(ROOT/'execution-gate.json', 8192, private=True))
        now_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        admission = common.checked_handoff(gate, boot_id=boot, now_ns=now_ns,
                                           source_hashes=pins, scope=SCOPE, run_id=RUN_ID, sources=SOURCES)
        check_deadline(os.environ.get('CONVROT_ADMIT_UNTIL_NS'), gate['clock']['target_boottime_ns'], now_ns)
        record('attempt.json', dict(schema='h3.convrot.integer_attempt/v1', scope=SCOPE, run_id=RUN_ID,
                                    pid=os.getpid(), boot_id=boot, boottime_ns=now_ns,
                                    sources=pins, **admission))
        sdk = common.SDK.resolve(strict=True)
        need(common.digest(common.read_small((common.SDK/'set_env.sh').resolve(strict=True), common.SOURCE_LIMIT))
             == gate['cann_env_sha256'] == slab_run.CANN_SHA and
             common.digest(common.read_small(common.BRIDGE, 4 << 20)) == common.BRIDGE_SHA, 'real_sdk_or_bridge_changed')
        report.update(sdk_env_sha256=slab_run.CANN_SHA, bridge_sha256=common.BRIDGE_SHA)
        def measure(torch, torch_npu, plat, _tik_not_used, _llvm_not_used, lib):
            report['phase'] = 'block0_real_i32'
            row = {'shape_mkn': [16, 5376, 21504], 'launches': []}; report['trials'].append(row)
            run_case(torch, torch_npu, plat, lib, report, row)
        common.with_checked_runtime(report, sdk, measure)
        report.update(completed=True, exact_accumulator_match=True, phase='real_block0_i32_complete_not_approved'); rc = 0
    except Exception as exc:
        report['error_type'] = type(exc).__name__
        report['error_code'] = (str(exc) if isinstance(exc, reference.AuditError) else common.native_failure_code(exc))
        common.write_new(ROOT / 'private-error.txt', (type(exc).__name__+': '+str(exc)).encode(errors='replace')[:8192])
    report['diagnostic_wall_s'] = time.perf_counter() - started
    record('receipt.json', report)
    return rc


if __name__ == '__main__':
    sys.exit(main())
