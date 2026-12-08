#!/usr/bin/env python3
"""C03: production-shape K-chunked INT8 projection on ts-58 card 0.

Builds the chunked kernel for the `out` projection at M=256 (K=7168, N=5376,
BLOCKS=21, K_chunk=896), launches it on real packed operands, checks a bounded
int32 slice against the host integer oracle, then measures sustained TOPS from
repeated launches. Source only until it runs; no model forward, no service.
"""
from __future__ import annotations

import argparse
import json
import os
import traceback
import sys
import time
from pathlib import Path

if __package__:
    from . import run_i8_micro as common
    from . import production_i8_chunked as chunked
    from . import production_i8_core as core
    from . import production_packer as packer
else:
    import run_i8_micro as common
    import production_i8_chunked as chunked
    import production_i8_core as core
    import production_packer as packer

need = common.require
RUN_ID = 'i8prod20261208c03p'
SCOPE = 'convrot_ts58_card0_production_i8'
ROOT = Path('/home/h3-convrot-i8-' + RUN_ID)
M, K, N, BLOCKS, K_CHUNK = 1024, 14336, 5376, 21, 256
KERNEL = f'h3_convrot_i8_m{M}_k{K}_n{N}_b{BLOCKS}_kc{K_CHUNK}'
WARMUP, MEASURE = 2, 5
SEED = 20261208
VERIFY_ROWS, VERIFY_COLS = 4, 256
clock = time.perf_counter


def record(name, data):
    common.write_new(ROOT / name, (json.dumps(data, sort_keys=True, allow_nan=False) + '\n').encode())


def activation_bytes(rows, k, seed=SEED):
    state = seed & 0xFFFFFFFF
    out = bytearray()
    for _ in range(rows):
        for _ in range(k):
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            out.append(((state % 127) - 63) & 0xFF)
    return bytes(out)


def weight_row_bytes(column, k, period=251):
    offset = (column * period) % 127
    return bytes((((offset + index) % 127) - 63) & 0xFF for index in range(k))


def oracle_slice(activation_raw, weight_raw, rows, cols, k):
    total = []
    for row in rows:
        a = activation_raw[row * k:(row + 1) * k]
        row_values = []
        for column in cols:
            w = weight_raw[column * k:(column + 1) * k]
            acc = 0
            for x, y in zip(a, w):
                acc += ((x if x < 128 else x - 256) * (y if y < 128 else y - 256))
            row_values.append(acc)
        total.append(row_values)
    return total


def build(tik, row):
    work = ROOT / 'build-prod'
    work.mkdir(mode=0o700)
    row['phase'] = 'emit_and_build'
    os.chdir(work)
    try:
        row['phase'] = 'emit'
        instance, name, inputs, outputs = chunked.emit_chunked_kernel(
            tik, M, K, N, BLOCKS, K_CHUNK, KERNEL)
        need(name == KERNEL and len(inputs) == 4 and len(outputs) == 1, 'emitter_shape_changed')
        start = clock()
        row['phase'] = 'build_cce'
        instance.BuildCCE(kernel_name=name, inputs=list(inputs), outputs=list(outputs),
                          config={'dump_cce_code': False, 'save_temp_cce_file': True})
        row['build_cce_returned'] = True
        row['build_wall_s'] = clock() - start
    finally:
        os.chdir(ROOT)
    stem = work / 'kernel_meta' / name
    obj = common.read_generated(stem.with_suffix('.o'), 2 << 20, root=ROOT)
    meta = common.read_generated(stem.with_suffix('.json'), 65536, root=ROOT)
    row.update(object_sha256=common.digest(obj), metadata_sha256=common.digest(meta),
               object_bytes=len(obj))
    sym = common.exact_kernel_metadata(obj, json.loads(meta), name, block_dim=BLOCKS)
    row['kernel_symbol'] = sym
    return obj, sym


def measure(torch, torch_npu, plat, tik, llvm, lib):
    report['phase'] = 'build'
    row = {'phase': 'build', 'shape_mkn': [M, K, N], 'k_chunk': K_CHUNK,
           'blocks': BLOCKS, 'launches': []}
    report['trials'].append(row)
    obj, sym = build(tik, row)
    with common.sealed_kernel_object(obj) as (_fd, path):
        row['phase'] = 'register'
        start = clock()
        handle = lib.fa910a_register(os.fsencode(path), sym.encode('ascii'))
        row['registration_wall_s'] = clock() - start
        need(bool(handle), 'registration_failed')
        row['phase'] = 'operands'
        start = clock()
        activation = activation_bytes(M, K)
        weight = b''.join(weight_row_bytes(c, K) for c in range(N))
        x_gm = packer.pack_activation(activation, M, K)
        w_gm = packer.pack_weight(weight, N, K)
        aux0 = bytes([17]) * 32
        aux1 = bytes([237]) * 32
        row['operand_wall_s'] = clock() - start
        row['operand_bytes'] = {'activation': len(activation), 'weight': len(weight),
                                'x_gm': len(x_gm), 'w_gm': len(w_gm)}
        need(len(x_gm) == M * K and len(w_gm) == N * K, 'packed_size_mismatch')
        dev = torch.device('npu', 0)
        shapes = (core.derive(M, K, N, BLOCKS)['x_gm_shape'],
                  core.derive(M, K, N, BLOCKS)['w_gm_shape'], (32,), (32,),
                  core.derive(M, K, N, BLOCKS)['y_gm_shape'])
        torch.npu.reset_peak_memory_stats(0)
        start = clock()
        tensors = (torch.frombuffer(x_gm, dtype=torch.int8).reshape(shapes[0]).to(dev),
                   torch.frombuffer(w_gm, dtype=torch.int8).reshape(shapes[1]).to(dev),
                   torch.frombuffer(aux0, dtype=torch.int8).reshape(shapes[2]).to(dev),
                   torch.frombuffer(aux1, dtype=torch.int8).reshape(shapes[3]).to(dev),
                   torch.zeros(shapes[4], dtype=torch.int32, device=dev))
        torch.npu.synchronize()
        row['staging_h2d_wall_s'] = clock() - start
        row['staging_h2d_bytes'] = len(x_gm) + len(w_gm) + 64
        stream = __import__('ctypes').c_void_p(torch.npu.current_stream().npu_stream)
        need(bool(stream.value), 'no_npu_stream')
        row['phase'] = 'first_launch'
        start = clock()
        rc = lib.fa910a_launch(handle, sym.encode('ascii'), BLOCKS,
                               *(t.data_ptr() for t in tensors), stream)
        need(rc == 0, 'launch_failed')
        rc = lib.fa910a_sync(stream)
        need(rc == 0, 'sync_failed')
        row['first_launch_wall_s'] = clock() - start
        row['phase'] = 'verify_slice'
        start = clock()
        out_cpu = tensors[4].cpu()
        words = out_cpu.flatten().tolist()
        raw = bytearray(len(words) * 4)
        for index, value in enumerate(words):
            raw[index * 4:index * 4 + 4] = (value & 0xFFFFFFFF).to_bytes(4, 'little')
        dense = packer.unpack_output(bytes(raw), M, N)
        got = [[int.from_bytes(dense[(row_index * N + column) * 4:(row_index * N + column) * 4 + 4],
                               'little', signed=True) for column in range(VERIFY_COLS)]
               for row_index in range(VERIFY_ROWS)]
        expected = oracle_slice(activation, weight, range(VERIFY_ROWS), range(VERIFY_COLS), K)
        row['verify_wall_s'] = clock() - start
        mismatched = sum(1 for first, second in zip(got, expected)
                         for a, b in zip(first, second) if a != b)
        row['verification'] = {'rows': VERIFY_ROWS, 'columns': VERIFY_COLS,
                               'evaluated': VERIFY_ROWS * VERIFY_COLS,
                               'mismatched': mismatched, 'exact': mismatched == 0}
        need(mismatched == 0, 'verify_slice_mismatch')
        row['phase'] = 'measure'
        times = []
        for _ in range(WARMUP + MEASURE):
            start = clock()
            rc = lib.fa910a_launch(handle, sym.encode('ascii'), BLOCKS,
                                   *(t.data_ptr() for t in tensors), stream)
            need(rc == 0, 'measure_launch_failed')
            rc = lib.fa910a_sync(stream)
            need(rc == 0, 'measure_sync_failed')
            times.append(clock() - start)
        measured = times[WARMUP:]
        median = sorted(measured)[len(measured) // 2]
        adds = M * K * N
        row['timing'] = {'first': times[:WARMUP], 'measured': measured, 'median_s': median,
                         'min_s': min(measured), 'max_s': max(measured)}
        row['tops'] = {'sustained_tops': 2 * adds / median,
                       'integer_multiply_adds_per_launch': adds}
        row['peak_allocated_bytes'] = torch.npu.max_memory_allocated(0)
        row['peak_reserved_bytes'] = torch.npu.max_memory_reserved(0)
        row['phase'] = 'complete'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--describe', action='store_true')
    mode.add_argument('--execute', action='store_true')
    if parser.parse_args().describe:
        print(json.dumps(dict(run_id=RUN_ID, scope=SCOPE, shape_mkn=[M, K, N], blocks=BLOCKS,
                              k_chunk=K_CHUNK, kernel=KERNEL, not_executed=True), sort_keys=True))
        return 0
    common.check_private_runtime_root(ROOT, __file__)
    report.clear()
    report.update(schema='h3.convrot.production_i8_probe/v1', scope=SCOPE, run_id=RUN_ID,
                  completed=False, kernel=KERNEL, shape_mkn=[M, K, N], blocks=BLOCKS,
                  k_chunk=K_CHUNK, warmup=WARMUP, measure=MEASURE, trials=[],
                  model_forward=False, full_model=False, service_started=False)
    started = clock()
    rc = 1
    try:
        common.with_checked_runtime(report, common.SDK, measure)
        report.update(completed=True, phase='complete')
        rc = 0
    except Exception as exc:
        report['error_type'] = type(exc).__name__
        report['error_code'] = common.native_failure_code(exc)
        common.write_new(ROOT / 'traceback.txt',
                         traceback.format_exc().encode(errors='replace')[:8192])
    report['wall_s'] = clock() - started
    record('receipt.json', report)
    return rc


report = {}

if __name__ == '__main__':
    sys.exit(main())
