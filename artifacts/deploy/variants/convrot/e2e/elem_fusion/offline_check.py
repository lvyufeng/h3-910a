#!/usr/bin/env python3
"""Offline (no torch, no device) bit-level proof for the C166 BF16 RNE variants.

Emulates the two pinned reference formulations on every 16-bit high halfword
crossed with a set of low halfwords (plus random 32-bit patterns) and checks
that:

  * the signed-int16 parity used by activation_aicore._bf16_rne is identical
    to the unsigned-int32 parity used by activation_lane._bf16_rne;
  * the expanded FP32 word (high halfword kept, low halfword zero) is identical
    for both references and for the experimental integer identity.

Usage:  python elem_fusion/offline_check.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys

LOW_WORDS = (0x0000, 0x0001, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF)


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def signed32(u):
    u &= 0xFFFFFFFF
    return u - 0x100000000 if u & 0x80000000 else u


def high16(u):
    return (u >> 16) & 0xFFFF


def signed16(u):
    h = high16(u)
    return h - 0x10000 if h & 0x8000 else h


def odd_unsigned_lane(u):
    """activation_lane._parts: unsigned high halfword -> f32*0.5 parity."""
    h = high16(u)
    half = f32(h * 0.5)
    return int(f32((half - math.floor(half)) * 2.0))


def odd_signed_aicore(u):
    """activation_aicore.word_store: signed int16 -> f32*0.5 parity."""
    h = signed16(u)
    half = f32(h * 0.5)
    return int(f32((half - math.floor(half)) * 2.0))


def expanded_reference(u, odd):
    r = (signed32(u) + 0x7FFF + odd) & 0xFFFFFFFF
    return r & 0xFFFF0000


def expanded_integer(u):
    b = signed32(u)
    odd = (b >> 16) & 1
    r = (b + 0x7FFF + odd) & 0xFFFFFFFF
    return r & 0xFFFF0000


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default=None)
    ap.add_argument('--random', type=int, default=200000)
    args = ap.parse_args(argv)

    checked = 0
    odd_mismatch = 0
    ref_mismatch = 0
    int_mismatch = 0
    for h in range(65536):
        for lo in LOW_WORDS:
            u = (h << 16) | lo
            ou = odd_unsigned_lane(u)
            os_ = odd_signed_aicore(u)
            if ou != os_:
                odd_mismatch += 1
            er = expanded_reference(u, ou)
            ei = expanded_integer(u)
            if er != expanded_reference(u, os_):
                ref_mismatch += 1
            if ei != er:
                int_mismatch += 1
            checked += 1
    rng = random.Random(166166)
    for _ in range(args.random):
        u = rng.getrandbits(32)
        ou = odd_unsigned_lane(u)
        os_ = odd_signed_aicore(u)
        if ou != os_:
            odd_mismatch += 1
        er = expanded_reference(u, ou)
        if er != expanded_reference(u, os_):
            ref_mismatch += 1
        if expanded_integer(u) != er:
            int_mismatch += 1
        checked += 1

    result = dict(
        scope='offline bit-level check; no torch, no device',
        patterns_checked=checked,
        odd_parity_mismatches=odd_mismatch,
        reference_cross_mismatches=ref_mismatch,
        integer_identity_mismatches=int_mismatch,
        all_equal=bool(odd_mismatch == ref_mismatch == int_mismatch == 0),
        note=('emulates every 16-bit high halfword x 8 low halfwords plus '
              'random 32-bit patterns; float32 rounding is emulated with '
              'struct for the 0.5/floor/2 parity path'),
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.json:
        with open(args.json, 'w') as f:
            f.write(text + '\n')
    print(text)
    return 0 if result['all_equal'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
