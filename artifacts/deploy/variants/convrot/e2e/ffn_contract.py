"""Offline FC1→FC2 witnesses for SGLang v0.5.23 H3; NOT a CUDA expf oracle.

Only finite, moderate BF16 input words are accepted. The test values avoid
expf boundary ambiguities; host libm is not a model of the CUDA binary.
"""
import math
import struct

from .. import ck_activation_contract as ck


def unpack(word):
    if type(word) is not int or not 0 <= word <= 0xffff or word & 0x7f80 == 0x7f80:
        raise ValueError('requires a finite BF16 storage word')
    return struct.unpack('<f', struct.pack('<I', word << 16))[0]


def word(x):
    return struct.unpack('<I', struct.pack('<f', ck.bf16(x)))[0] >> 16


def pair(gate_word, up_word):
    """Host experiment at rounds in `ActivationKernel<...,kRoundActivation=true>`.

    Returns (rounded SiLU word, FC2 input word, single-round alternative word,
    FP32 product with neither BF16 narrowing). No tensors, model, or fallback.
    """
    gate, up = unpack(gate_word), unpack(up_word)
    if abs(gate) > 32 or abs(up) > 32:
        raise ValueError('diagnostic CPU exp proxy limited to |input| <= 32')
    den = ck.f32_add(1.0, ck.f32(math.exp(-gate)))
    s = ck.f32_div(gate, den)
    sw = word(s)
    product = ck.f32_mul(s, up)
    return sw, word(ck.f32_mul(unpack(sw), up)), word(product), product


def station(value):
    """One 256-feature diagnostic group (or tile repeated across full width).

    For a real K=14336 input use 56 FHT groups, but *one* full-row scale.
    Calling this on real groups separately would silently change quantization.
    """
    rot = ck.fht_group(value)
    scale = ck.scale_for(rot, 'bf16')
    return ck.as_bytes(ck.quantize(rot, scale, 'bf16')), scale
