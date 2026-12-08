"""Offline pipeline joining the two published 4090 contracts, plus its station manifest.

The 4090 computes one INT8 linear as: activation contract (FHT + row scale +
bf16 rounding + clamp) -> INT8xINT8->INT32 GEMM -> CUTLASS dequant epilogue.
Each stage is modelled separately elsewhere; this module joins them on small
synthetic shapes so the joint model can be self-checked and so a paired
910A-vs-4090 run has a fixed station list to fill in.

Nothing here is a GPU trace, timing, or a production activation.
"""
from __future__ import annotations

import hashlib
import math
import struct

if __package__:
    from . import ck_activation_contract as act, ck_epilogue_contract as epi, real_qkv as rq
else:
    import ck_activation_contract as act
    import ck_epilogue_contract as epi
    import real_qkv as rq

GROUP = 256
CK_CONTRACT = 'comfy-kitchen-0.2.42-cuda-activation-int8'
DIAGNOSTIC_CONTRACT = 'c01-diagnostic-binary64-int8'
STATIONS = ('float_input', 'activation_i8', 'activation_row_scale', 'accumulator_i32', 'output')


class StationError(RuntimeError):
    """A manifest that cannot be compared, with a constant code."""


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def float_bytes(rows):
    """Canonical little-endian float32 bytes of a row-major matrix."""
    return b''.join(struct.pack('<f', act.f32(value)) for row in rows for value in row)


def _group_columns():
    cached = getattr(_group_columns, 'value', None)
    if cached is None:
        hadamard = rq.group_hadamard(GROUP)
        cached = tuple(tuple(column) for column in zip(*hadamard))
        _group_columns.value = cached
    return cached


def quantize_rows(rows, contract=CK_CONTRACT):
    """Float rows -> (signed I8 rows, float32 row scales) under one named contract."""
    if contract == CK_CONTRACT:
        out, scales = [], []
        for row in rows:
            if len(row) % GROUP:
                raise StationError('row width must be a multiple of 256')
            rotated = []
            for start in range(0, len(row), GROUP):
                rotated.extend(act.fht_group(row[start:start + GROUP]))
            scale = act.scale_for(rotated, 'bf16')
            out.append(act.quantize(rotated, scale, 'bf16'))
            scales.append(scale)
        return out, scales
    if contract == DIAGNOSTIC_CONTRACT:
        out, scales = [], []
        columns = _group_columns()
        for row in rows:
            rotated = []
            for start in range(0, len(row), GROUP):
                group = row[start:start + GROUP]
                for column in columns:
                    rotated.append(math.fsum(value * sign for value, sign in zip(group, column)))
            scale = max(max(map(abs, rotated)) / 127.0, 2.0 ** -20)
            out.append([max(-127, min(127, round(value / scale))) for value in rotated])
            scales.append(scale)
        return out, scales
    raise StationError('unknown_activation_contract')


def int32_matmul(i8_rows, weight_nk):
    """Exact signed I8 products in int32 (Python ints: cannot wrap)."""
    n = len(weight_nk)
    out = []
    for row in i8_rows:
        acc = [0] * n
        for column in range(n):
            w_row = weight_nk[column]
            total = 0
            for a, b in zip(row, w_row):
                total += a * b
            acc[column] = total
        out.append(acc)
    return out


def finalize(acc_rows, x_scales, w_scales, bias=None, out_dtype='bf16'):
    return epi.finalize_matrix(acc_rows, x_scales, w_scales, bias=bias, out_dtype=out_dtype)


def int32_bytes(rows):
    return b''.join(struct.pack('<i', value) for row in rows for value in row)


def scale_bytes(scales):
    return b''.join(struct.pack('<f', act.f32(value)) for value in scales)


def output_bytes(rows, out_dtype='bf16'):
    return epi.as_bytes(rows, out_dtype)


def manifest(rows, weight_nk, w_scales, contract=CK_CONTRACT, out_dtype='bf16', bias=None):
    """Run the joint model and freeze every station a paired run must reproduce."""
    i8_rows, x_scales = quantize_rows(rows, contract)
    acc = int32_matmul(i8_rows, weight_nk)
    out = finalize(acc, x_scales, w_scales, bias=bias, out_dtype=out_dtype)
    return {
        'schema': 'h3.convrot.projection_stations/v1',
        'activation_contract': contract,
        'out_dtype': out_dtype,
        'shape': {'m': len(rows), 'n': len(weight_nk), 'k': len(rows[0]) if rows else 0},
        'stations': {
            'float_input': digest(float_bytes(rows)),
            'activation_i8': digest(bytes(value & 0xFF for row in i8_rows for value in row)),
            'activation_row_scale': digest(scale_bytes(x_scales)),
            'accumulator_i32': digest(int32_bytes(acc)),
            'output': digest(output_bytes(out, out_dtype)),
        },
        'values': {'i8_rows': i8_rows, 'x_scales': x_scales, 'acc': acc, 'out': out},
    }


def compare(first, second):
    """Compare two manifests. Contracts must match before any station is judged."""
    for name, value in (('first', first), ('second', second)):
        if not isinstance(value, dict) or value.get('schema') != 'h3.convrot.projection_stations/v1':
            raise StationError('not_a_station_manifest')
        if value.get('shape') != first.get('shape'):
            raise StationError('shape_mismatch')
        if not isinstance(value.get('stations'), dict) or set(value['stations']) != set(STATIONS):
            raise StationError('station_set_mismatch')
        if any(not isinstance(v, str) or len(v) != 64 for v in value['stations'].values()):
            raise StationError('station_digest_shape')
    if first['activation_contract'] != second['activation_contract']:
        raise StationError('activation_contracts_differ')
    if first['out_dtype'] != second['out_dtype']:
        raise StationError('output_dtypes_differ')
    result = {'schema': 'h3.convrot.projection_station_compare/v1',
              'activation_contract': first['activation_contract'], 'per_station': {},
              'all_equal': True}
    for station in STATIONS:
        equal = first['stations'][station] == second['stations'][station]
        result['per_station'][station] = {'equal': equal,
                                          'first': first['stations'][station],
                                          'second': second['stations'][station]}
        result['all_equal'] &= equal
    return result


def difference_statistics(actual, expected):
    """Exact int comparison of two equally shaped matrices of ints."""
    if len(actual) != len(expected) or any(len(a) != len(b) for a, b in zip(actual, expected)):
        raise StationError('matrix_shape_mismatch')
    differing = 0
    worst = 0
    total = 0
    for row_a, row_b in zip(actual, expected):
        for a, b in zip(row_a, row_b):
            total += 1
            if a != b:
                differing += 1
                worst = max(worst, abs(int(a) - int(b)))
    return {'compared': total, 'differing': differing, 'max_abs_difference': worst,
            'exact': differing == 0}


def synthetic_case(m=2, k=256, n=8, seed=20261208):
    """Deterministic small case: float rows, synthetic int8 weights and w_scales."""
    rows = [[math.sin(0.001 * ((row + 1) * (i + 3)) + 0.37 * seed % 1.0) for i in range(k)]
            for row in range(m)]
    weight = [[((row * 31 + column * 17 + row * column) % 255) - 127 for column in range(k)]
              for row in range(n)]
    w_scales = [act.f32(1.0 / (512.0 * (index + 1))) for index in range(n)]
    return rows, weight, w_scales


def joint_receipt():
    rows, weight, w_scales = synthetic_case()
    ck = manifest(rows, weight, w_scales, CK_CONTRACT)
    diag = manifest(rows, weight, w_scales, DIAGNOSTIC_CONTRACT)
    self_check = compare(ck, ck)
    contract_delta = difference_statistics(ck['values']['acc'], diag['values']['acc'])
    activation_delta = difference_statistics(ck['values']['i8_rows'], diag['values']['i8_rows'])
    return {
        'schema': 'h3.convrot.projection_model/v1',
        'pipeline': ['activation contract -> I8 rows + float32 row scales',
                     'exact signed INT8xINT8->INT32 accumulation',
                     'CUTLASS dequant epilogue -> output dtype'],
        'stations': list(STATIONS),
        'synthetic_case': {'shape': ck['shape'], 'seed': 20261208},
        'self_consistency': {'all_stations_equal': self_check['all_equal']},
        'contract_delta_on_identical_floats': {
            'activation_i8': activation_delta,
            'accumulator_i32': contract_delta,
            'note': 'Same float rows and same weights, only the activation contract differs: the I8 inputs and the '
                    'int32 accumulators diverge, so a paired run must agree on the contract before comparing numbers.',
        },
        'limits': [
            'Synthetic 256-wide case only; no production activation, weight, scale or bias is loaded.',
            'No GPU ran: both contracts are source-fidelity emulators, and timings are absent by construction.',
            'The cuBLAS INT32 + separate-dequant fallback route is not modelled.',
        ],
    }