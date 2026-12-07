"""Bounded stdlib ConvRot diagnostics: synthetic not native parity.

The fixed GEMM fixture starts *after* quantization and exercises signed I8,
integer accumulation and two scale axes. The independent rotation helpers
model the regular group transform and one diagnostic dynamic quantizer in
binary64. Neither path loads artifacts or specifies the behavior of CK/NPU
kernels, the 4090 execution, or FL2VA precision.
"""

from __future__ import annotations

import math
import struct
from typing import Sequence


SCOPE = "synthetic not native parity"
GEMM_SHAPE = (8, 256, 32)  # (M, K, N), test dimensions, not a device support claim
DYNAMIC_SCALE_FLOOR = 2.0 ** -20  # Only for the synthetic dynamic quantizer
_GROUP_SIZES = (16, 256)
_MAX_ROWS = 32
_MAX_FEATURES = 512
_R4 = (
    (1, 1, 1, -1),
    (1, 1, -1, 1),
    (1, -1, 1, 1),
    (-1, 1, 1, 1),
)


def _check_i8_matrix(matrix: Sequence[Sequence[int]], rows: int, cols: int, name: str) -> None:
    if len(matrix) != rows or any(len(row) != cols for row in matrix):
        raise ValueError(f"{name} must have shape [{rows},{cols}]")
    if any(type(value) is not int or not -128 <= value <= 127 for row in matrix for value in row):
        raise ValueError(f"{name} must contain signed I8 integers")


def _check_f32_powers(scales: Sequence[float], length: int, name: str) -> None:
    if len(scales) != length:
        raise ValueError(f"{name} must have length {length}")
    # A power of two in this exponent range is exactly representable in FP32,
    # including its subnormal powers. The fixed fixture only uses normal scales.
    for scale in scales:
        if not (2.0 ** -149 <= scale <= 2.0 ** 127 and math.frexp(scale)[0] == 0.5):
            raise ValueError(f"{name} must contain positive FP32 powers of two")


def reference_gemm_i8(
    x_i8: Sequence[Sequence[int]],
    weight_nk_i8: Sequence[Sequence[int]],
    token_scale_f32: Sequence[float],
    weight_scale_f32: Sequence[float],
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], bytes]:
    """Return (exact accumulators, unsigned FP16 words, FP16 bytes) for GEMM_SHAPE.

    Dot X[m,:] with stored W[n,:] as Python ints, multiply the exact dot by
    token_scale_f32[m] and then weight_scale_f32[n], then use struct '<e' once.
    With these dyadic scales both multiplies are exact in binary64. There
    is no bias, integer zero point, wrapping/saturation, or intermediate F16
    cast. This epilogue order is a diagnostic choice, not a native contract.
    An overflowing F16 conversion is rejected, not replaced with infinity.
    Outputs are all [M,N], with the bytes concatenated in row-major order.
    """
    m, k, n = GEMM_SHAPE
    _check_i8_matrix(x_i8, m, k, "x_i8")
    _check_i8_matrix(weight_nk_i8, n, k, "weight_nk_i8")
    _check_f32_powers(token_scale_f32, m, "token_scale_f32")
    _check_f32_powers(weight_scale_f32, n, "weight_scale_f32")

    # K * 128**2 <= 2**22 for this fixed K; every possible signed-I8 dot fits I32.
    acc_i32 = tuple(
        tuple(sum(a * b for a, b in zip(x_row, w_row)) for w_row in weight_nk_i8)
        for x_row in x_i8
    )
    try:
        packed_rows = tuple(
            b"".join(
                struct.pack("<e", dot * token_scale_f32[i] * weight_scale_f32[j])
                for j, dot in enumerate(row)
            )
            for i, row in enumerate(acc_i32)
        )
    except OverflowError as exc:
        raise ValueError("scaled GEMM result does not fit finite FP16") from exc
    words = tuple(struct.unpack(f"<{n}H", row) for row in packed_rows)
    return acc_i32, words, b"".join(packed_rows)


def make_gemm_fixture() -> dict[str, object]:
    """Return fixed inputs and expected results for a standalone canary import.

    Keys: scope, shape=(M,K,N), x_i8[M,K], weight_nk_i8[N,K] (stored layout),
    weight_kn_i8[K,N] (matmul operand), token_scale_f32[M], weight_scale_f32[N],
    acc_i32[M,N], expected_f16_words[M,N] (unsigned ints), expected_f16_bytes
    (little-endian half words in [M,N] row-major order). Arrays are tuples.
    The canary must choose supported API dtypes and supply both scale axes;
    these inputs do not assert that a given device or runtime accepts them.
    """
    m, k, n = GEMM_SHAPE
    signed = (-128, 127, -127, 126)
    opposite = (127, -128, 126, -127)
    x_i8 = ((0,) * k, signed * (k // 4)) + tuple(
        tuple((p * (53 + 12 * i) + (p // 7) * (17 + 3 * i) + 37 * i) % 256 - 128 for p in range(k))
        for i in range(2, m)
    )
    weight_nk_i8 = (signed * (k // 4), opposite * (k // 4)) + tuple(
        tuple((p * (67 + 16 * j) + (p // 11) * (29 + 5 * j) + 59 * j) % 256 - 128 for p in range(k))
        for j in range(2, n)
    )
    # Keep nonzero fixture outputs in the normal F16 range so this first
    # canary does not conflate the two scale axes with subnormal flushing.
    token_scale_f32 = tuple(2.0 ** e for e in (-12, -8, -10, -9, -11, -13, -7, -14))
    weight_scale_f32 = tuple(2.0 ** (-8 - (7 * j + 2) % 5) for j in range(n))
    acc_i32, words, packed = reference_gemm_i8(x_i8, weight_nk_i8, token_scale_f32, weight_scale_f32)
    return {
        "scope": SCOPE,
        "shape": GEMM_SHAPE,
        "x_i8": x_i8,
        "weight_nk_i8": weight_nk_i8,
        "weight_kn_i8": tuple(zip(*weight_nk_i8)),
        "token_scale_f32": token_scale_f32,
        "weight_scale_f32": weight_scale_f32,
        "acc_i32": acc_i32,
        "expected_f16_words": words,
        "expected_f16_bytes": packed,
    }


def _check_group(group_size: int) -> None:
    if type(group_size) is not int or group_size not in _GROUP_SIZES:
        raise ValueError("synthetic group_size must be 16 or 256")


def regular_hadamard(group_size: int) -> tuple[tuple[float, ...], ...]:
    """H = R4 ⊗ ... ⊗ R4 / sqrt(group_size), in CK's Kronecker order.

    Aligns the matrix convention only with comfy-kitchen int8_utils.py at
    08ef2216d097fb33cbcf0287a9413dd3167de675 (not its kernel or compute dtype).
    The normalization is exact in binary64 for both supported group sizes.
    """
    _check_group(group_size)
    signs = ((1,),)
    while len(signs) < group_size:
        signs = tuple(
            tuple(a * b for a in row for b in r4_row)
            for row in signs
            for r4_row in _R4
        )
    norm = 1.0 / math.isqrt(group_size)
    return tuple(tuple(norm * sign for sign in row) for row in signs)


def _finite_rows(rows: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    if not 1 <= len(rows) <= _MAX_ROWS:
        raise ValueError(f"expected 1..{_MAX_ROWS} rows")
    width = len(rows[0])
    if not 1 <= width <= _MAX_FEATURES or any(len(row) != width for row in rows):
        raise ValueError(f"rows must be rectangular with 1..{_MAX_FEATURES} features")
    if any(type(value) not in (int, float) for row in rows for value in row):
        raise ValueError("rows must contain Python int/float values")
    result = tuple(tuple(float(value) for value in row) for row in rows)
    if any(not math.isfinite(value) for row in result for value in row):
        raise ValueError("rows must contain finite binary64 values")
    return result


def rotate_rows(rows: Sequence[Sequence[float]], group_size: int) -> tuple[tuple[float, ...], ...]:
    """Compute each contiguous group's row @ H with binary64 math.fsum.

    Activation rows multiply H; weight rows multiply H.T, which is identical
    here because regular_hadamard is symmetric. No low-precision intermediate
    cast or cross-group mixing. At most 32 rows of up to 512 features.
    """
    _check_group(group_size)
    rows_f64 = _finite_rows(rows)
    width = len(rows_f64[0])
    if width % group_size:
        raise ValueError("feature count must be divisible by group_size")
    columns = tuple(zip(*regular_hadamard(group_size)))
    return tuple(
        tuple(
            math.fsum(row[start + j] * h for j, h in enumerate(column))
            for start in range(0, width, group_size)
            for column in columns
        )
        for row in rows_f64
    )


def dynamic_quantize_rows(
    rows: Sequence[Sequence[float]],
) -> tuple[tuple[tuple[int, ...], ...], tuple[float, ...]]:
    """Return (symmetric signed I8 rows, one binary64 scale per whole row).

    Apply this *after* rotation when modeling that path. The diagnostic
    ordering is s=max(max(abs(row))/127, DYNAMIC_SCALE_FLOOR), then binary64
    value/s, ties-to-even round of the *effective* binary64 quotient, then
    clamp to [-127,127]. This is not a reciprocal multiply or rounding an
    exact rational. An all-zero row stores the positive floor and all q=0.
    The scale floor, zero rule, rounding, and no intermediate F16/FP32 cast
    are synthetic choices. This helper does not perform a GEMM epilogue or
    assume the same quantizer for on-disk weights or any native backend.
    """
    rows_f64 = _finite_rows(rows)
    scales = tuple(max(max(map(abs, row)) / 127.0, DYNAMIC_SCALE_FLOOR) for row in rows_f64)
    quantized = tuple(
        tuple(max(-127, min(127, round(value / scale))) for value in row)
        for row, scale in zip(rows_f64, scales)
    )
    return quantized, scales
