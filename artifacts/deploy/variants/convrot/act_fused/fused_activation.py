"""act_fused candidate: bit-faithful torch-chain rewrite of
activation_lane._activation_math, plus a reference-preserving word_store.

PROPOSAL ONLY -- not measured, not admitted, no device import at import time.
Every arithmetic operation, its operand order and its rounding point match
activation_lane._activation_math exactly; only materialization/layout and
redundant intermediate tensors change. See ANALYSIS.md for the byte/kernel
accounting and the on-device admission plan.

Drop-in: q, scales = activate_math(torch, block)  # [M,K] FP32 -> int8, FP32[M]
"""
from __future__ import annotations


def _rotate(torch, x):
    """Same four stages, same stride order, same left-associated expressions.

    Original per stage: lanes = reshape(-1,4,s).transpose(0,1).contiguous();
      sums = stack([(ab+c)-d, (ab-c)+d, ((a-b)+c)+d, ((b-a)+c)+d]);   # [4,N,s]
      x = (sums*0.5).transpose(0,1).contiguous()                       # [N,4,s]
    Proposed: stack the four [N,s] leaves along dim=1 -> [N,4,s] directly and
    mul_(0.5) in place. This is the same index map out[n,i,j]=leaf_i[n,j] and
    the same single FP32 multiply; the transpose/contiguous copy disappears.
    """
    shape = x.shape
    for stride in (1, 4, 16, 64):
        lanes = x.reshape(-1, 4, stride).transpose(0, 1).contiguous()
        a, b, c, d = (lanes[i] for i in range(4))
        ab = a + b
        t0 = (ab + c) - d
        t1 = (ab - c) + d
        t2 = ((a - b) + c) + d
        t3 = ((b - a) + c) + d
        x = torch.stack((t0, t1, t2, t3), dim=1)
        x.mul_(0.5)
    return x.reshape(shape)


def _bf16_rne(torch, x, *, finite_only):
    """Bit formula of activation910a._bf16_rne.

    finite_only=True omits the exponent-all-ones torch.where: on admitted finite
    values the predicate is false for every element, so the branch is provably
    identity (test_bitwise_pure_python.py). finite_only=False is exactly 910a.
    """
    w = x.contiguous().view(torch.int32)
    odd = (w & 0x10000).ne(0).to(torch.int32)
    rounded = (w + 0x7FFF + odd) & -0x10000
    if not finite_only:
        rounded = torch.where((w & 0x7F800000) == 0x7F800000, w, rounded)
    return rounded.view(torch.float32)


def activate_math(torch, x, *, finite_only=True):
    """Bit-identical to activation_lane._activation_math on finite FP32 input."""
    rotated = _rotate(torch, x)
    absmax = rotated.abs().amax(dim=1).clamp(max=float.fromhex('0x1.fep+127'))
    scales = (absmax * (1.0 / 127.0)).clamp(min=1e-30)
    ratio = (_bf16_rne(torch, rotated, finite_only=finite_only)
             / _bf16_rne(torch, scales, finite_only=finite_only).reshape(-1, 1))
    integers = _bf16_rne(torch, ratio, finite_only=finite_only).round().clamp(-128, 127).to(torch.int8)
    return integers.contiguous(), scales.contiguous()


def word_store(torch, work, *, check_finite=False):
    """Optional: RNE BF16 words as int16 with the 910a bit formula.

    Kept for reference; the measured 0.123 s word_store stays the baseline
    until the same differential test admits this form on device.
    """
    bits = work.contiguous().view(torch.int32)
    odd = (bits & 0x10000).ne(0).to(torch.int32)
    rounded = (bits + 0x7FFF + odd) & -0x10000
    high = (rounded.view(torch.int16).view(-1, 2)[:, 1]).contiguous()
    if check_finite:
        u = (high.to(torch.int32) & 0xFFFF)
        ok = (u < 32640) | ((u >= 32768) & (u < 65408))
        if not bool(ok.all()):
            raise ValueError('nonfinite operand at BF16 RNE word store')
    return high.reshape(work.shape)
