"""C35 resident candidate: exact finite FP32 -> BF16/INT8 via byte lanes.

Same finite little-endian C02 contract as C34. RNE parity is derived from an
unsigned high halfword zero-extended by *memory layout*, never an int16 cast.
The optional finite gate reads a scalar and is for an untimed pass only. The
measured path does not read or move activation data to the host. Task residency
must still be established with a hardware trace on the specific runtime.
"""
from __future__ import annotations

import sys

if __package__:
    from .activation910a import K, _rotate
else:
    from activation910a import K, _rotate


def _parts(torch, work, check_finite):
    if sys.byteorder != 'little' or work.dtype != torch.float32 or not work.is_contiguous():
        raise ValueError('RNE store requires little-endian contiguous float32')
    bits = work.reshape(-1).view(torch.int32)
    hi = bits.view(torch.int16).view(-1, 2)[:, 1].contiguous()
    # bits-bits is EXACT zero even for words that encode FP32 NaNs. Extract a
    # halfword without ZerosLike(int16), and reinterpret [hi, zero] as uint16
    # zero-extended to int32. Every resulting integer is <=65535, exact in FP32.
    zero = (bits - bits).view(torch.int16).view(-1, 2)[:, 0].contiguous()
    unsigned = torch.stack((hi, zero), dim=1).contiguous().view(torch.int32).reshape(-1)
    if check_finite:
        # Exponent-all-ones ranges in unsigned high words, + and - respectively.
        ok = (unsigned < 32640).logical_or((unsigned >= 32768).logical_and(unsigned < 65408))
        if not bool(ok.all()):
            raise ValueError('nonfinite operand at BF16 RNE word store')
    half = unsigned.to(torch.float32) * 0.5
    odd = ((half - half.floor()) * 2.0).to(torch.int32)
    rounded = (bits + 0x7fff).add_(odd)
    result = rounded.view(torch.int16).view(-1, 2)[:, 1].contiguous()
    return result.reshape(work.shape), zero.reshape(work.shape)


def word_store(torch, work, *, check_finite=False):
    """Non-destructive finite FP32 -> little-endian signed int16 BF16 words."""
    return _parts(torch, work, check_finite)[0]


def _bf16_rne(torch, x, check_finite):
    high, zero = _parts(torch, x, check_finite)
    return torch.stack((zero, high), dim=-1).contiguous().view(torch.float32).reshape(x.shape)


def _activation_math(torch, x, check_finite=False):
    rotated = _rotate(x)
    absmax = rotated.abs().amax(dim=1).clamp(max=float.fromhex('0x1.fep+127'))
    scales = (absmax * (1.0 / 127.0)).clamp(min=1e-30)
    ratio = _bf16_rne(torch, rotated, check_finite) / _bf16_rne(torch, scales, check_finite).reshape(-1, 1)
    integers = _bf16_rne(torch, ratio, check_finite).round().clamp(-128, 127).to(torch.int32)
    q = integers.contiguous().view(torch.int8).reshape(-1, 4)[:, 0].contiguous().reshape(x.shape)
    return q, scales.contiguous()


def ck_activation_i8(x, *, check_finite=False):
    """NPU [M,5376] FP32 -> dense I8 [M,5376], FP32 row scales [M]."""
    import torch
    if (not isinstance(x, torch.Tensor) or x.device.type != 'npu' or x.dtype != torch.float32
            or x.ndim != 2 or x.shape[1] != K or not x.shape[0] or not x.is_contiguous()):
        raise ValueError('expected contiguous FP32 NPU [M,5376], M>0')
    if torch.is_autocast_enabled('npu') or not torch.npu.is_jit_compile_false():
        raise RuntimeError('CK activation requires autocast and JIT off')
    with torch.inference_mode():
        return _activation_math(torch, x, check_finite)
