"""Offline model of Comfy Kitchen v0.2.42's CUDA ConvRot activation contract.

This reproduces, in exact IEEE-754 arithmetic order, what the published CUDA
source does to one activation row before the INT8 GEMM: four radix-4 FHT stages
with ordered FP32 adds, row absmax, the kernel's scale expression, then
per-element division, dtype rounding, ``nearbyintf`` and clamp.

It is an *emulator of the public source*, not a GPU trace: no device, no
comfy_kitchen import, no compiled artefact is used or produced. The point is
to make the 4090 contract explicit so a 910A candidate can be compared against
it station by station instead of assuming the diagnostic quantizer matches.
"""
from __future__ import annotations

import math
import struct
from fractions import Fraction

GROUP = 256
K_FEATURES = 5376
SCALE_FLOOR = 1.0e-30
INV127 = 1.0 / 127.0
BF16_MAX = 3.38953139e38
F32_MAX = 3.4028234663852886e38
# H4 rows, exactly as published in int8_linear.cu.
H4 = ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1))


def f32(value):
    """Round a Python float to the nearest binary32 (ties to even), saturating."""
    try:
        return struct.unpack('<f', struct.pack('<f', value))[0]
    except OverflowError:            # beyond the binary32 range: IEEE overflow to infinity
        return math.copysign(math.inf, value)


def f32_add(a, b):
    return f32(a + b)


def f32_mul(a, b):
    return f32(a * b)


def _f32_bits(value):
    return struct.unpack('<I', struct.pack('<f', f32(value)))[0]


def _bits_f32(bits):
    return struct.unpack('<f', struct.pack('<I', bits & 0xFFFFFFFF))[0]


def bf16(value):
    """__float2bfloat16_rn: round a float32 to bfloat16, ties to even."""
    value = f32(value)
    bits = _f32_bits(value)
    if (bits & 0x7F800000) == 0x7F800000:      # inf/NaN pass through
        return value
    lsb = (bits >> 16) & 1
    bits = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return _bits_f32(bits)


def f32_div(a, b):
    """Correctly rounded binary32 division of two binary32 values.

    Fast path: divide in binary64 and round once, which is exact unless the
    true quotient sits within a hair of a binary32 midpoint. That ambiguity is
    detected with a wide margin and only then is the exact rational path taken,
    so the result is still the correctly rounded binary32 value.
    """
    a, b = f32(a), f32(b)
    if b == 0.0:
        raise ZeroDivisionError('convrot activation scale is zero')
    if abs(a) < 2.0 ** 120 and abs(b) > 2.0 ** -120:
        quotient = a / b
        candidate = f32(quotient)
        if candidate != 0.0 and not math.isinf(candidate):
            # Distance from the true quotient to the nearby binary32 midpoint.
            # Binary64 division is accurate to ~2**-53 relative, so a margin of
            # 2**-40 ulp cannot mis-classify a genuinely ambiguous case.
            ulp = math.ldexp(1.0, math.frexp(abs(candidate))[1] - 24)
            mid = candidate - math.copysign(ulp / 2.0, quotient - candidate)
            if abs(quotient - mid) > 2.0 ** -40 * ulp:
                return candidate
    return _f32_div_exact(a, b)


def _f32_div_exact(a, b):
    """Exact rational rounding; only reached on a midpoint ambiguity."""
    exact = Fraction(a) / Fraction(b)
    if exact == 0:
        return 0.0
    sign = -1.0 if exact < 0 else 1.0
    exact = abs(exact)
    exponent = exact.numerator.bit_length() - exact.denominator.bit_length()
    if Fraction(2) ** exponent > exact:
        exponent -= 1
    shift = exponent - 23
    if shift < -126:                            # subnormal: no crafted case needs it
        return f32(sign * float(exact))
    mantissa = exact / Fraction(2) ** shift
    whole = mantissa.numerator // mantissa.denominator
    remainder = mantissa - whole
    if remainder > Fraction(1, 2) or (remainder == Fraction(1, 2) and whole & 1):
        whole += 1
    if whole >= 1 << 24:
        whole >>= 1
        shift += 1
    return f32(sign * whole * 2.0 ** shift)


def nearbyint(value):
    """C nearbyintf in the default rounding mode: nearest, ties to even."""
    value = f32(value)
    if value - int(value) == 0.0:
        return value
    lower = float(int(value // 1))
    remainder = value - lower
    if remainder > 0.5:
        return lower + 1.0
    if remainder < 0.5:
        return lower
    return lower if int(lower) % 2 == 0 else lower + 1.0


def _h4_sums(x0, x1, x2, x3):
    """The four published H4 rows, each summed left to right in FP32.

    C evaluates ``x0 + x1 + x2 - x3`` as ``((x0 + x1) + x2) - x3``; the final
    0.5f is an exact power-of-two multiply.
    """
    s01 = f32_add(x0, x1)
    s012 = f32_add(s01, x2)
    return (f32_mul(0.5, f32_add(s012, f32(-x3))),
            f32_mul(0.5, f32_add(f32_add(s01, f32(-x2)), x3)),
            f32_mul(0.5, f32_add(f32_add(f32_add(x0, f32(-x1)), x2), x3)),
            f32_mul(0.5, f32_add(f32_add(f32_add(f32(-x0), x1), x2), x3)))


def fht_group(values):
    """Four radix-4 stages (strides 1, 4, 16, 64) over one 256-wide group."""
    if len(values) != GROUP:
        raise ValueError('a ConvRot group is exactly 256 values')
    src = [f32(v) for v in values]
    # Stage 1: stride 1, four adjacent elements per lane.
    dst = [0.0] * GROUP
    for lane in range(64):
        base = 4 * lane
        y = _h4_sums(src[base], src[base + 1], src[base + 2], src[base + 3])
        dst[base:base + 4] = y
    src = dst
    # Stages 2-4: strides 4, 16 and the final 64-wide store back into the row.
    for stride in (4, 16, 64):
        nxt = [0.0] * GROUP
        for lane in range(64):
            base = (lane % stride) + (lane // stride) * (4 * stride)
            y = _h4_sums(src[base], src[base + stride], src[base + 2 * stride],
                         src[base + 3 * stride])
            nxt[base] = y[0]
            nxt[base + stride] = y[1]
            nxt[base + 2 * stride] = y[2]
            nxt[base + 3 * stride] = y[3]
        src, dst = nxt, None
    return src


def exact_hadamard_group(values):
    """The same transform in exact rationals, for auditing the emulation."""
    coeff = [[Fraction(0)] * GROUP for _ in range(GROUP)]
    for row in range(GROUP):
        for column in range(GROUP):
            product = Fraction(1)
            for group in range(4):
                product *= H4[(row >> (2 * group)) & 3][(column >> (2 * group)) & 3]
            coeff[row][column] = Fraction(product, 16)
    exact = [Fraction(0)] * GROUP
    for row in range(GROUP):
        total = Fraction(0)
        for column in range(GROUP):
            total += coeff[row][column] * Fraction(f32(values[column]))
        exact[row] = total
    return exact


def rotate_row(row):
    """Whole-row rotation: one FHT per contiguous 256-wide group."""
    if len(row) != K_FEATURES:
        raise ValueError('this diagnostic models one 5376-feature row')
    out = []
    for start in range(0, K_FEATURES, GROUP):
        out.extend(fht_group(row[start:start + GROUP]))
    return out


def scale_for(rotated, dtype='bf16'):
    """fmaxf(finite_absmax_for_int8_scale<T>(abs_max) * (1/127), 1e-30f)."""
    abs_max = 0.0
    for value in rotated:
        magnitude = abs(value)
        if magnitude > abs_max:
            abs_max = magnitude
    if dtype == 'bf16':
        abs_max = min(abs_max, bf16(BF16_MAX))
    elif dtype == 'float':
        abs_max = min(abs_max, F32_MAX)
    else:
        raise ValueError('unsupported activation dtype')
    return f32(max(f32_mul(abs_max, f32(INV127)), f32(SCALE_FLOOR)))


def quantize(rotated, scale, dtype='bf16'):
    """Per-element division, dtype rounding, nearbyintf and clamp to [-128,127]."""
    if dtype == 'bf16':
        scale_arg = bf16(scale)
    elif dtype == 'float':
        scale_arg = f32(scale)
    else:
        raise ValueError('unsupported activation dtype')
    out = []
    for value in rotated:
        scaled = f32_div(bf16(value) if dtype == 'bf16' else f32(value), scale_arg)
        if dtype == 'bf16':
            scaled = bf16(scaled)
        integer = nearbyint(scaled)
        integer = min(127.0, max(-128.0, integer))
        out.append(int(integer))
    return out


def row_to_i8(row, dtype='bf16'):
    """One float row -> (signed I8 list, float32 row scale), kernel order."""
    rotated = rotate_row(row)
    scale = scale_for(rotated, dtype)
    return quantize(rotated, scale, dtype), scale


def as_bytes(signed):
    return bytes(value & 0xFF for value in signed)


def emulation_contract():
    """Everything a reader needs to judge what this model does and does not prove."""
    return {
        'schema': 'h3.convrot.ck_activation_contract/v1',
        'upstream': {
            'package': 'comfy-kitchen', 'version': '0.2.42',
            'commit': '6022b48b7e39fdd31f0124de268a8267af46d4e0',
            'adapter_sha256': 'd4cb1f927496ca92fe1a88a98e35d67246f9a9a9c2b571b966779af381279909',
            'kernel_source': 'comfy_kitchen/backends/cuda/ops/int8_linear.cu',
            'kernel_blob_sha': 'b67d3f8396a6ee0468134ff03136473769b93947',
            'kernel_file_sha256': '91bb911d639f55512e40060446805755654f90ce849a3372c5fed7ca7c77e791',
        },
        'modelled': [
            'four radix-4 FHT stages, stride 1/4/16/64, each row summed left to right in FP32 and scaled by exact 0.5',
            'row absmax over the rotated float32 row',
            'scale = fmaxf(min(absmax, bf16_max) * (1.0f/127.0f), 1e-30f)',
            'bf16 activation path: bf16(value), bf16(scale), divide, bf16 again, nearbyintf, clamp [-128,127]',
            'float activation path for contrast: no intermediate bf16 rounding',
        ],
        'not_modelled': [
            'no GPU was contacted and no compiled CUDA kernel ran; this is a source-fidelity emulator',
            'which CUDA GEMM/epilogue variant a request selects (CUTLASS vs cuBLAS vs GEMV)',
            'the tensorwise INT8 GEMM accumulation and the post-GEMM scale/bias/output conversion',
            'production activation values, the deployed bf16 storage of any real layer input',
        ],
    }