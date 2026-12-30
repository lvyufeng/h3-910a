"""Bit-exact elementwise primitives for the MiniMax-H3 DiT block driver.

Every function takes the ``torch`` module explicitly.  Importing this module
performs no device access and imports no torch/torch_npu.

Design constraints learned from the existing 910A path
(``activation_aicore.py``, ``activation_lane.py``, ``bench_packed_qkv.py``):

* signed int32 shifts and bitwise-and are avoided on the timed path (the repo
  records them hitting AI_CPU on 910A);
* BF16/Half casts are not assumed to match the pinned RNE contract;
* the pinned reference is ``activation_lane._bf16_rne``.

The default ``bf16_rne_expanded`` is the same bitwise-free, shift-free RNE that
``activation_aicore._bf16_rne`` uses on this card (signed int16 high halfword ->
FP32 parity -> add 0x7fff -> stack with a zero low halfword), with the same
output words as ``activation_lane._bf16_rne`` for every 32-bit pattern.  The
probe also times the leaner variants (nozero, integer identity, native cast)
and reports their bit-exactness; only the default is used by the driver.

The other functions change only *how* the same FP32 arithmetic is dispatched:

* ``shifted``/``gated`` write into one preallocated tile buffer per segment
  instead of building a Python list of segment tensors and calling ``cat``.
  Each element still sees the exact same multiply and add in the exact same
  order.
* ``one_plus`` precomputes ``1. + mod`` once per block (it is otherwise
  recomputed once per segment in every tile).
* ``bank_copy`` casts the contiguous [rows, heads, D] tensor before the
  transpose; the cast is elementwise so the FP16 words are unchanged.
"""
from __future__ import annotations

__all__ = [
    'bf16_rne_expanded',
    'bf16_rne_expanded_nozero',
    'bf16_rne_expanded_nocast',
    'bf16_rne_expanded_remainder',
    'bf16_rne_expanded_integer',
    'bf16_rne_expanded_cast',
    'BF16_VARIANTS',
    'make_one_plus',
    'rms',
    'shifted',
    'gated',
    'rotate',
    'swiglu_act',
    'attention_local',
    'bank_copy',
]


def _prepare_fp32(torch, x, where):
    if x.dtype != torch.float32:
        raise ValueError('%s expects float32' % (where,))
    return x if x.is_contiguous() else x.contiguous()


def bf16_rne_expanded(torch, x):
    """FP32 -> expanded BF16 (round-to-nearest-even) as FP32 words.

    Default candidate: signed-int16 high halfword extraction, FP32 parity, add
    0x7fff, stack with a zero low halfword.  No signed right shift and no
    bitwise-and.  Bit-identical to
    ``activation_lane._bf16_rne(torch, x.contiguous(), False)`` for every FP32
    pattern (including NaN payloads and signed zero).
    """
    x = _prepare_fp32(torch, x, 'bf16_rne_expanded')
    bits = x.reshape(-1).view(torch.int32)
    high = bits.view(torch.int16).view(-1, 2)[:, 1].contiguous().to(torch.int32)
    half = high.to(torch.float32) * 0.5
    odd = ((half - half.floor()) * 2.0).to(torch.int32)
    rounded = (bits + 0x7FFF).add_(odd)
    word = rounded.view(torch.int16).view(-1, 2)[:, 1].contiguous()
    return (torch.stack((torch.zeros_like(word), word), dim=-1)
            .contiguous().view(torch.float32).reshape(x.shape))


def bf16_rne_expanded_nozero(torch, x):
    """Experimental: same RNE, zero the low halfword in place (one less stack)."""
    x = _prepare_fp32(torch, x, 'bf16_rne_expanded_nozero')
    bits = x.view(torch.int32)
    high = bits.view(torch.int16).view(-1, 2)[:, 1].contiguous().to(torch.int32)
    half = high.to(torch.float32) * 0.5
    odd = ((half - half.floor()) * 2.0).to(torch.int32)
    rounded = (bits + 0x7FFF).add_(odd)
    rounded.view(torch.int16).view(-1, 2)[:, 0].zero_()
    return rounded.view(torch.float32)


def bf16_rne_expanded_nocast(torch, x):
    """Experimental: like the default but casts int16 high directly to float32."""
    x = _prepare_fp32(torch, x, 'bf16_rne_expanded_nocast')
    bits = x.reshape(-1).view(torch.int32)
    high = bits.view(torch.int16).view(-1, 2)[:, 1].contiguous()
    half = high.to(torch.float32) * 0.5
    odd = ((half - half.floor()) * 2.0).to(torch.int32)
    rounded = (bits + 0x7FFF).add_(odd)
    word = rounded.view(torch.int16).view(-1, 2)[:, 1].contiguous()
    return (torch.stack((torch.zeros_like(word), word), dim=-1)
            .contiguous().view(torch.float32).reshape(x.shape))


def bf16_rne_expanded_remainder(torch, x):
    """Experimental: parity via integer remainder instead of FP32 floor."""
    x = _prepare_fp32(torch, x, 'bf16_rne_expanded_remainder')
    bits = x.reshape(-1).view(torch.int32)
    high = bits.view(torch.int16).view(-1, 2)[:, 1].contiguous().to(torch.int32)
    odd = torch.remainder(high, 2)
    rounded = (bits + 0x7FFF).add_(odd)
    word = rounded.view(torch.int16).view(-1, 2)[:, 1].contiguous()
    return (torch.stack((torch.zeros_like(word), word), dim=-1)
            .contiguous().view(torch.float32).reshape(x.shape))


def bf16_rne_expanded_integer(torch, x):
    """Experimental: integer identity using a signed right shift and bitwise-and.

    Mathematically bit-identical to the default for every 32-bit pattern, but the
    repo notes record bitwise/shift kernels hitting AI_CPU on 910A; the probe
    measures both and never promotes this variant automatically.
    """
    x = _prepare_fp32(torch, x, 'bf16_rne_expanded_integer')
    bits = x.view(torch.int32)
    odd = (bits >> 16) & 1
    rounded = bits + 0x7FFF
    rounded += odd
    rounded &= -65536
    return rounded.view(torch.float32)


def bf16_rne_expanded_cast(torch, x):
    """Experimental: native BF16 cast round trip (rounding mode to be proved)."""
    return x.to(torch.bfloat16).to(torch.float32)


BF16_VARIANTS = {
    'aicore_stack': bf16_rne_expanded,
    'aicore_nozero': bf16_rne_expanded_nozero,
    'aicore_nocast': bf16_rne_expanded_nocast,
    'aicore_remainder': bf16_rne_expanded_remainder,
    'integer_identity': bf16_rne_expanded_integer,
    'native_cast': bf16_rne_expanded_cast,
}


def make_one_plus(torch, mod):
    """Precompute ``1. + mod`` once for the whole block (tiny [T,3,6,H])."""
    return 1.0 + mod


def rms(torch, u, w, eps, bf=bf16_rne_expanded):
    """Same expression as the block driver's ``rms``; only ``bf`` is replaced."""
    return bf(torch, (u * torch.rsqrt(u.square().mean(-1, keepdim=True) + eps)) * w)


def shifted(torch, v, w, shift_index, scale_index, seg, mod, one_plus, eps,
            bf=bf16_rne_expanded):
    """``bf(cat(v*(1.+mod[t,k,scale])+mod[t,k,shift]))`` -> one buffer.

    Per element, the multiply by ``(1.+mod)`` is evaluated first and the shift is
    added second, exactly like the reference expression.  ``one_plus`` must be
    ``1. + mod`` (see :func:`make_one_plus`).
    """
    v = rms(torch, v, w, eps, bf)
    out = torch.empty_like(v)
    for a, z, t, k in seg:
        torch.mul(v[a:z], one_plus[t, k, scale_index], out=out[a:z])
        out[a:z].add_(mod[t, k, shift_index])
    return bf(torch, out)


def gated(torch, v, other, gate_index, seg, mod, bf=bf16_rne_expanded):
    """``bf(cat(v + mod[t,k,gate]*other))`` -> one buffer.

    Preserves the reference operand order: ``prod = mod * other`` first, then
    ``v + prod``.  No addition is reassociated.
    """
    out = torch.empty_like(v)
    for a, z, t, k in seg:
        prod = torch.mul(mod[t, k, gate_index], other[a:z])
        torch.add(v[a:z], prod, out=out[a:z])
    return bf(torch, out)


def rotate(torch, v, w, bb, ee, co, si, eps, bf=bf16_rne_expanded):
    """Same 48-wide complex rotation as the driver, with the fast BF16 RNE."""
    v = rms(torch, v, w, eps, bf)
    lo, hi = v[..., :48], v[..., 48:96]
    lhs, rhs = co[bb:ee], si[bb:ee]
    return torch.cat((bf(torch, lo * lhs - hi * rhs),
                      bf(torch, hi * lhs + lo * rhs),
                      v[..., 96:]), -1)


def swiglu_act(torch, gate, up, bf=bf16_rne_expanded):
    """Same SwiGLU expression as the driver: bf(bf(gate/(1+exp(-gate)))*up)."""
    return bf(torch, bf(torch, gate / (1. + torch.exp(-gate))) * up)


def attention_local(torch, attn, b, e, n, heads, d, bf=bf16_rne_expanded):
    """Same attention-output unpack as the driver, with the fast BF16 RNE."""
    return bf(torch, attn[0, :, b:e, :].transpose(0, 1).contiguous()
              .reshape(n, heads * d).float())


def bank_copy(torch, banks, index, b, e, v, *, mode='cast_then_transpose'):
    """Write one Q/K/V tile into its FP16 bank.

    ``cast_then_transpose`` casts the contiguous [rows, heads, D] tile before
    transposing.  The cast is elementwise and therefore produces the same FP16
    words as the reference ``v.transpose(0,1).to(torch.float16)``.  The other
    modes are kept for the probe's A/B comparison only.
    """
    dest = banks[index][0, :, b:e, :]
    if mode == 'cast_then_transpose':
        dest.copy_(v.to(torch.float16).transpose(0, 1))
    elif mode == 'transpose_then_cast':
        dest.copy_(v.transpose(0, 1).to(torch.float16))
    elif mode == 'copy_cast_only':
        dest.copy_(v.transpose(0, 1))
    else:
        raise ValueError('unknown bank_copy mode: %r' % (mode,))
