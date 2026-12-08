#!/usr/bin/env python3
"""Quantify what the 4090 CUDA ConvRot activation contract does to the C01 input.

Reproduces the frozen diagnostic activation first (it must hash to the committed
SHA), then runs the published-kernel emulator on the same float rows. The
output is an offline contract comparison, not a GPU measurement.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math

if __package__:
    from . import ck_activation_contract as ck, real_qkv as rq
else:
    import ck_activation_contract as ck
    import real_qkv as rq

SEED = 20261208
DIAGNOSTIC_SHA = '0ecd9f86d72e561048f2967a829919f27b5c224875fd6d22d2a349c9cc8712fd'


def source_rows():
    """The row generator already frozen inside real_qkv.build_activation."""
    return [[math.sin(0.001 * ((m + 1) * (i + 3)) + 0.37 * SEED % 1.0) for i in range(rq.K)]
            for m in range(rq.M)]


def diagnostic_bytes(rows):
    """The C01 diagnostic contract, reproduced from real_qkv primitives."""
    columns = tuple(zip(*rq.group_hadamard(rq.GROUP)))
    out = []
    for row in rows:
        rotated = []
        for start in range(0, rq.K, rq.GROUP):
            group = row[start:start + rq.GROUP]
            for column in columns:
                rotated.append(math.fsum(value * sign for value, sign in zip(group, column)))
        scale = max(max(map(abs, rotated)) / 127.0, 2.0 ** -20)
        out.append(bytes(max(-127, min(127, round(value / scale))) & 0xFF for value in rotated))
    return b''.join(out)


def compare():
    rows = source_rows()
    ours = diagnostic_bytes(rows)
    if sha256(ours).hexdigest() != DIAGNOSTIC_SHA:
        raise SystemExit('diagnostic activation reproduction changed')

    groups = 0
    worst_transform = 0.0
    for row in rows:
        for start in range(0, rq.K, ck.GROUP):
            emulated = ck.fht_group(row[start:start + ck.GROUP])
            exact = ck.exact_hadamard_group(row[start:start + ck.GROUP])
            for got, want in zip(emulated, exact):
                worst_transform = max(worst_transform, abs(float(want) - got))
            groups += 1
    magnitude = max(max(abs(v) for v in ck.fht_group(rows[0][:ck.GROUP])), 1e-30)

    variants = {}
    for dtype in ('bf16', 'float'):
        encoded, scales = [], []
        for row in rows:
            signed, scale = ck.row_to_i8(row, dtype)
            encoded.append(ck.as_bytes(signed))
            scales.append(scale)
        joined = b''.join(encoded)
        steps = [abs((a - 256 if a > 127 else a) - (b - 256 if b > 127 else b))
                 for a, b in zip(ours, joined)]
        per_row = [sum(1 for x, y in zip(ours[m * rq.K:(m + 1) * rq.K], encoded[m]) if x != y)
                   for m in range(rq.M)]
        variants[dtype] = {
            'activation_sha256': sha256(joined).hexdigest(),
            'first_row_scale_f32': scales[0],
            'first_row_scale_bf16': ck.bf16(scales[0]),
            'differing_i8_values': sum(per_row),
            'compared_i8_values': len(ours),
            'differing_fraction': round(sum(per_row) / len(ours), 6),
            'max_step_difference': max(steps),
            'differing_per_row': per_row,
        }

    return {
        'schema': 'h3.convrot.activation_contract_compare/v1',
        'scope': 'Offline arithmetic comparison of two activation contracts on the frozen C01 test rows.',
        'diagnostic_contract': {
            'rotation': 'exact binary64 fsum per output over the regular Hadamard, normalised by 1/16',
            'scale': 'max(abs(row))/127 in binary64, floored at 2**-20',
            'quantisation': 'round(value/scale) in binary64 (ties to even), clamp [-127,127]',
            'activation_sha256': DIAGNOSTIC_SHA,
            'reproduced_from_committed_source': True,
        },
        'emulated_4090_contract': ck.emulation_contract(),
        'transform_fidelity': {
            'groups_checked': groups,
            'max_abs_difference_vs_exact_rational': worst_transform,
            'relative_to_row_magnitude': worst_transform / magnitude,
            'interpretation': 'Four-stage FP32 FHT reproduces the exact normalised Hadamard to about 1e-6 relative, so the emulation models the source arithmetic rather than a different transform.',
        },
        'same_input_comparison': variants,
        'conclusion': [
            'The C01 diagnostic quantiser is not the 4090 contract: at bf16 activation width about a fifth of the I8 inputs differ by one step; even with float activations a small fraction differ.',
            'Therefore a 910A I32 slab computed from the diagnostic activation cannot be compared against a 4090 I32 slab until both sides use the same activation contract on the same float bytes.',
            'The divergence sources are the FP32 four-stage FHT, the bf16 rounding of each value and of the row scale, the [-128,127] clamp, and the 1e-30 scale floor.',
        ],
        'limits': [
            'No GPU ran; this is a source-fidelity emulator of comfy-kitchen v0.2.42, not a trace or timing.',
            'The deployed activation dtype of this DiT is taken as bf16 from the frozen static defaults; the float variant is shown for contrast.',
            'The INT8 GEMM, tensorwise weight scale, bias, output conversion and all layer/offload behaviour are outside this comparison.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='emit the comparison receipt')
    args = parser.parse_args()
    result = compare()
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())