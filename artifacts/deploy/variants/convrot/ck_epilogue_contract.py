"""Offline model of the 4090's post-GEMM epilogue for the ConvRot INT8 linear.

The published CUTLASS kernel states its contract in its own header and builds it
from explicit EVT visitors, so the rounding order is checkable:

    D[m,n] = (sum_k A[m,k]*B[n,k]) * x_scale[m] * w_scale[n] + bias[n]  -> out dtype

with ``ElementAcc=int32_t`` and ``ElementCompute=float``: each multiply rounds
to binary32, the bias is read in the *output* dtype, and the final store
converts to the output dtype once. This module reproduces exactly that on the
host with integer/Fraction arithmetic; it is not a GPU trace and not timing.
"""
from __future__ import annotations

import struct
from fractions import Fraction

# The adapter's own dispatch conditions (comfy_kitchen/backends/cuda/__init__.py).
_CAPABILITY_TURING = (7, 5)


def f32(value):
    try:
        return struct.unpack('<f', struct.pack('<f', value))[0]
    except OverflowError:
        import math
        return math.copysign(math.inf, value)


def f32_add(a, b):
    return f32(a + b)


def f32_mul(a, b):
    return f32(a * b)


def _bits(value):
    return struct.unpack('<I', struct.pack('<f', f32(value)))[0]


def _from_bits(bits):
    return struct.unpack('<f', struct.pack('<I', bits & 0xFFFFFFFF))[0]


def bf16(value):
    value = f32(value)
    bits = _bits(value)
    if (bits & 0x7F800000) == 0x7F800000:
        return value
    lsb = (bits >> 16) & 1
    return _from_bits((bits + 0x7FFF + lsb) & 0xFFFF0000)


def f16(value):
    value = f32(value)
    try:
        return struct.unpack('<e', struct.pack('<e', value))[0]
    except OverflowError:
        import math
        return math.copysign(math.inf, value)


ROUND = {'float': f32, 'bf16': bf16, 'f16': f16}
EXACT_ACC_LIMIT = 1 << 24      # every int32 below this converts to float32 exactly


def accumulator_to_float(acc):
    """int32 accumulator -> float32, exact for the magnitudes this projection sees."""
    value = int(acc)
    exact = -EXACT_ACC_LIMIT < value < EXACT_ACC_LIMIT
    if exact:
        return float(value)
    return f32(Fraction(value))          # documented loss of low bits above 2**24


def finalize(acc, x_scale, w_scale, bias=None, out_dtype='bf16'):
    """One output value: (acc * x_scale) * w_scale + bias, in the source's order.

    ``acc`` is one int32 from the GEMM; ``x_scale`` is the float32 row scale;
    ``w_scale`` the float32 per-channel weight scale; ``bias`` the optional
    output-dtype bias (read in the output dtype, as the kernel does). Each
    multiply is a binary32 operation and the final value is converted to the
    output dtype exactly once.
    """
    convert = ROUND[out_dtype]
    value = f32_mul(accumulator_to_float(acc), f32(x_scale))
    value = f32_mul(value, f32(w_scale))
    addend = 0.0 if bias is None else f32(convert(bias))   # bias lives in the output dtype
    return convert(f32_add(value, addend))


def finalize_matrix(acc_rows, x_scales, w_scales, bias=None, out_dtype='bf16'):
    """Finalize a whole [M,N] int32 matrix; rows are lists of int32."""
    out = []
    for row, row_scale in zip(acc_rows, x_scales):
        out.append([finalize(acc, row_scale, w_scales[column],
                             None if bias is None else bias[column], out_dtype)
                    for column, acc in enumerate(row)])
    return out


def as_bytes(rows, out_dtype='bf16'):
    """Serialise finalized values to the device/output byte order."""
    if out_dtype == 'bf16':
        return b''.join(struct.pack('<H', _bits(value) >> 16) for row in rows for value in row)
    if out_dtype == 'f16':
        return b''.join(struct.pack('<e', value) for row in rows for value in row)
    if out_dtype == 'float':
        return b''.join(struct.pack('<f', value) for row in rows for value in row)
    raise ValueError('unsupported output dtype')


def dispatch_path(m, n, k, capability, *, has_cutlass=True, disable_cutlass=False):
    """Which published route this shape takes on a device of ``capability``.

    Conditions follow the adapter verbatim: the Turing branch is capability
    (7,5) only; the cuBLAS preference helper always returns False; the CUTLASS
    epilogue needs capability major >= 8, a built extension and the env switch
    off. If CUTLASS is unavailable the adapter falls back to cuBLAS INT32 plus
    a separate dequantisation kernel, whose own rounding order is not modelled
    here.
    """
    turing = capability == _CAPABILITY_TURING
    if turing and 16 <= n and m <= 128:
        return 'turing_fused_int8'
    if capability[0] >= 8 and has_cutlass and not disable_cutlass:
        return 'cutlass_int8_dequant'
    return 'cublas_int8_plus_separate_dequant'


def receipt(audit):
    """Deterministic receipt: source pins, this shape's route, and applicability bound."""
    worst = int(audit['worst_abs_accumulator'])
    return {
        'schema': 'h3.convrot.ck_epilogue_contract_receipt/v1',
        'contract': epilogue_contract(),
        'shape': {'m': 16, 'n': 21504, 'k': 5376, 'weight_name': audit['qkv_weight']['name'],
                  'scale_name': audit['qkv_scale']['name'], 'weight_dtype': 'I8',
                  'scale_dtype': 'F32'},
        'ada_route': {
            'device': 'ts-133 RTX 4090, compute capability (8, 9) as declared by the production stack',
            'path': dispatch_path(16, 21504, 5376, (8, 9)),
            'reason': 'Turing branch is capability (7,5) only; the cuBLAS preference helper always returns False; '
                      'the CUTLASS epilogue needs capability major >= 8 and a built extension with the env switch off',
            'unobserved_dependencies': ['extension built with CUTLASS', 'COMFY_KITCHEN_DISABLE_CUTLASS is unset in the worker',
                                        'the request selects this int8_linear route for the projection'],
        },
        'applicability': {
            'worst_abs_accumulator_in_c01_reference': worst,
            'exact_int32_to_float32_limit': EXACT_ACC_LIMIT,
            'conversion_is_exact_for_this_reference': worst < EXACT_ACC_LIMIT,
        },
        'bias_evidence': {
            'audited_tensor_pair': ['weight', 'weight_scale'],
            'bias_tensor_observed': False,
            'treatment': 'broadcast output-dtype zero, which equals the no-bias path in this model',
            'scope': 'block 0 QKV only; other projections were not audited for a bias tensor',
        },
    }


def epilogue_contract():
    return {
        'schema': 'h3.convrot.ck_epilogue_contract/v1',
        'upstream': {
            'package': 'comfy-kitchen', 'version': '0.2.42',
            'commit': '6022b48b7e39fdd31f0124de268a8267af46d4e0',
            'kernel_source': 'comfy_kitchen/backends/cuda/ops/cutlass_gemm_int8.cu',
            'kernel_blob_sha': '48c8fbfc05c67ef66d68af85d9467b07921d42cf',
            'kernel_file_sha256': 'c7077eddd751b008122f7637893da9cda3032de8d794e31e34542ad3b0428a02',
            'adapter_sha256': 'd4cb1f927496ca92fe1a88a98e35d67246f9a9a9c2b571b966779af381279909',
        },
        'formula': 'D[m,n] = (f32(f32(acc) * x_scale[m]) * w_scale[n]) + output_dtype(bias[n]), converted once to the output dtype',
        'types': {'ElementAcc': 'int32_t', 'ElementCompute': 'float', 'ElementOutput': 'bfloat16 for this model'},
        'modelled': [
            'int32 accumulator -> float32 conversion, exact below 2**24',
            'two separate binary32 multiplies in the published order (active row scale first, then weight scale)',
            'bias read in the output dtype, summed in binary32, then one conversion to the output dtype',
            'bfloat16 and float16 output conversion with round-to-nearest-even',
        ],
        'not_modelled': [
            'no GPU ran and no compiled CUDA kernel was executed; this is source fidelity only',
            'the cuBLAS INT32 + separate dequantisation fallback has its own kernel and is not modelled',
            'which route a live request takes is not observed; it depends on the built extension, the env switch and the device',
            'production scales, bias tensors and real layer activations',
        ],
    }