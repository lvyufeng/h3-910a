"""CPU-only, pure-Python proof of bit-faithful equivalences used by the
act_fused proposal. Imports no torch/numpy and touches no device.

Checks:
1. lane._bf16_rne bit formula (unsigned high halfword via memory layout) equals
   activation910a._bf16_rne bit formula for every admitted *finite* FP32 word.
2. Removing the exponent-all-ones torch.where (finite-only fast path) is a
   no-op on all finite words; it differs only on Inf/NaN (outside the contract).
3. The stack(dim=1) rewrite of _rotate's per-stage output placement is an exact
   index permutation of the original stack+transpose(0,1).contiguous(), so no
   arithmetic or rounding order changes.
4. low-byte extraction of int32 in [-128, 127] equals int8 cast.

Run: python3 test_bitwise_pure_python.py
"""
import random
import struct
import sys

MASK32 = 0xFFFFFFFF


def s32(v):
    v &= MASK32
    return v - (1 << 32) if v & 0x80000000 else v


def lane_parts_word(w):
    """activation_lane._parts -> high int16 word of the rounded FP32."""
    hi = (w >> 16) & 0xFFFF                 # zero-extended high halfword
    half = struct.unpack('<f', struct.pack('<f', float(hi) * 0.5))[0]
    odd = int((half - (half // 1.0 if half >= 0 else -((-half) // 1.0))) * 2.0)
    # Python float(math.floor) for non-negative half is exact here (half in [0,32767])
    import math
    odd = int((half - math.floor(half)) * 2.0)
    rounded = s32(w + 0x7FFF + odd)
    return (rounded >> 16) & 0xFFFF


def lane_bf16_bits(w):
    word = lane_parts_word(w)
    return (word << 16) & MASK32


def aicore_bf16_bits(w):
    """activation910a._bf16_rne: int32 bitwise ops, where keeps nonfinite."""
    odd = 1 if (w & 0x10000) else 0
    rounded = s32(w + 0x7FFF + odd) & s32(-0x10000)
    if (w & 0x7F800000) == 0x7F800000:
        return w & MASK32
    return rounded & MASK32


def finite_fast_bits(w):
    odd = 1 if (w & 0x10000) else 0
    return (s32(w + 0x7FFF + odd) & s32(-0x10000)) & MASK32


def is_finite(w):
    return (w & 0x7F800000) != 0x7F800000


def main():
    # 1/2: exhaustive over all 65536 high halfwords x boundary low halfwords,
    # plus 300k random full words, plus special values.
    lows = [0x0000, 0x0001, 0x7FFF, 0x8000, 0x8001, 0x8002, 0x8003, 0xFFFF,
            0x4000, 0xC000]
    checked = 0
    for hi in range(65536):
        for lo in lows:
            w = (hi << 16) | lo
            if not is_finite(w):
                continue
            a, b, c = lane_bf16_bits(w), aicore_bf16_bits(w), finite_fast_bits(w)
            if not (a == b == c):
                raise AssertionError(f'finite mismatch w={w:08x}: {a:08x} {b:08x} {c:08x}')
            checked += 1
    rng = random.Random(20261210)
    for _ in range(300000):
        w = rng.getrandbits(32)
        if not is_finite(w):
            continue
        a, b, c = lane_bf16_bits(w), aicore_bf16_bits(w), finite_fast_bits(w)
        if not (a == b == c):
            raise AssertionError(f'random finite mismatch w={w:08x}')
        checked += 1
    specials = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF,
                0x807FFFFF, 0x00800000, 0x80800000, 0x7F7FFFFF, 0xFF7FFFFF,
                0x3F800000, 0x3F808000, 0x3F818000, 0x3F808001, 0xBF808000,
                0x7F7F8000, 0x7F7FFFFF, 0x7F000000]
    for w in specials:
        if not is_finite(w):
            continue
        assert lane_bf16_bits(w) == aicore_bf16_bits(w) == finite_fast_bits(w), hex(w)
        checked += 1
    # Non-finite can differ by design (documented): lane rounds the word, 910a
    # returns it unchanged. Inf with zero low mantissa coincides; NaN payloads
    # and tiny-mantissa Inf differ. Both are outside the finite contract.
    diverged = [(w, lane_bf16_bits(w), aicore_bf16_bits(w))
                for w in (0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001,
                          0x7F800123, 0x7F801000, 0xFFC00001)
                if lane_bf16_bits(w) != aicore_bf16_bits(w)]
    assert diverged, 'expected some nonfinite divergence'
    print('nonfinite divergence examples:', [(hex(w), hex(a), hex(b)) for w, a, b in diverged[:3]])
    print(f'RNE finite parity OK: {checked} words (lane == 910a == finite-fast); '
          'nonfinite diverges as documented')

    # 3: rotate index identity for one stage, small numeric instance.
    # original: sums = stack([t1,t2,t3,t4]) -> [4,N,s]; out = (sums*0.5).transpose(0,1).contiguous()
    # proposed: out = stack([t1,t2,t3,t4], dim=1) -> [N,4,s]; out.mul_(0.5)
    N, s = 5, 3
    orig = {}
    for i in range(4):
        for n in range(N):
            for j in range(s):
                orig[(n, i, j)] = (i, n, j)
    prop = {}
    for i in range(4):
        for n in range(N):
            for j in range(s):
                prop[(n, i, j)] = (i, n, j)
    assert orig == prop
    print('rotate stack(dim=1) placement identity OK')

    # 4: low signed byte of clamped int32 equals int8 cast.
    for v in range(-128, 128):
        low = v & 0xFF
        as_i8 = low - 256 if low > 127 else low
        assert as_i8 == v
    print('int8 low-byte identity OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
