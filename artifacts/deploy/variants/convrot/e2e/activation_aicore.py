"""C34 candidate: C33 CK arithmetic with a finite-only RNE BF16 word store.

No integer bitwise ops or BF16/Half kernels. Device task placement is a
profiler gate, not established by the choice of ATen operators. Inputs and
all RNE operands must be finite little-endian FP32. Use check_finite=True
in an untimed admission pass; this explicitly reads a boolean scalar. Never
include that pass (or any host readback) in the measured resident region.
"""
from __future__ import annotations

import sys

if __package__:
    from .activation910a import K, _rotate
else:
    from activation910a import K, _rotate


def word_store(torch, work, *, check_finite=False):
    """Finite contiguous FP32 -> same-shape BF16 words (int16), non-destructive."""
    if sys.byteorder != 'little' or work.dtype != torch.float32 or not work.is_contiguous():
        raise ValueError('RNE store requires little-endian contiguous float32')
    bits = work.reshape(-1).view(torch.int32)
    high = bits.view(torch.int16).view(-1, 2)[:, 1].contiguous().to(torch.int32)
    if check_finite:
        # Exponent-all-ones high halfwords: [0x7f80,0x7fff], [0xff80,0xffff].
        ok = (high < 32640).logical_and((high >= 0).logical_or(high < -128))
        if not bool(ok.all()):
            raise ValueError('nonfinite operand at BF16 RNE word store')
    # Every signed i16/2 and its floor is exactly representable in FP32.
    # Fractional part is 0 or 1/2, also for *negative* odd high words.
    half = high.to(torch.float32) * 0.5
    odd = ((half - half.floor()) * 2.0).to(torch.int32)
    # New int32 allocation: the unrounded FP32 row scales are returned by CK.
    rounded = (bits + 0x7fff).add_(odd)
    return rounded.view(torch.int16).view(-1, 2)[:, 1].contiguous().reshape(work.shape)


def _bf16_rne(torch, x, check_finite):
    high = word_store(torch, x, check_finite=check_finite)
    # Explicit low=0, high=rounded BF16. A numeric int16->FP32 cast is wrong.
    words = torch.stack((torch.zeros_like(high), high), dim=-1).contiguous()
    return words.view(torch.float32).reshape(x.shape)


def _activation_math(torch, x, check_finite=False):
    rotated = _rotate(x)
    absmax = rotated.abs().amax(dim=1).clamp(max=float.fromhex('0x1.fep+127'))
    scales = (absmax * (1.0 / 127.0)).clamp(min=1e-30)
    r = _bf16_rne(torch, rotated, check_finite) / _bf16_rne(torch, scales, check_finite).reshape(-1, 1)
    q = _bf16_rne(torch, r, check_finite).round().clamp(-128, 127).to(torch.int8)
    return q.contiguous(), scales.contiguous()


def ck_activation_i8(x, *, check_finite=False):
    """NPU-only C33-compatible interface. No host read with check_finite=False."""
    import torch
    if (not isinstance(x, torch.Tensor) or x.device.type != 'npu' or x.dtype != torch.float32
            or x.ndim != 2 or x.shape[1] != K or not x.shape[0] or not x.is_contiguous()):
        raise ValueError('expected contiguous FP32 NPU [M,5376], M>0')
    if torch.is_autocast_enabled('npu') or not torch.npu.is_jit_compile_false():
        raise RuntimeError('CK activation requires autocast and JIT off')
    with torch.inference_mode():
        return _activation_math(torch, x, check_finite)
