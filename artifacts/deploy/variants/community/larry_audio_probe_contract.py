"""Pure byte/config checks for the standalone Larry audio projection diagnostic.

The caller owns file provenance, bounds on reads, and execution. This module
never opens files, imports a tensor runtime, or validates the full checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct

LATENT_SHAPE = (2, 32, 207)
PROJECTION_SHAPE = (2048, 32, 1)

__all__ = [
    "LATENT_SHAPE", "PROJECTION_SHAPE", "fixture_half_bytes", "compare_words",
    "projection_offsets", "audio_config",
]

_JSON_LIMIT = 1 << 20
_HALF_FINITE_LIMIT = 65504
_AUDIO_CLASS = "minimax_h3_audio_vae.MiniMaxH3AudioVAE"
_F16 = struct.Struct("<e")
_F32 = struct.Struct("<f")
_WORD_FORMATS = {
    "float16": (_F16, struct.Struct("<H"), 0x7C00),
    "float32": (_F32, struct.Struct("<I"), 0x7F800000),
}
_PROJECTION_TENSORS = {
    "dec_in_proj.weight": PROJECTION_SHAPE,
    "dec_in_proj.bias": (PROJECTION_SHAPE[0],),
}


def fixture_half_bytes() -> bytes:
    """Return little-endian Half bytes for a fixed, finite synthetic latent."""
    n = math.prod(LATENT_SHAPE)
    # The first pair distinguishes signed zeros. The other values are exact
    # binary fractions even in Half and need neither a RNG nor a backend.
    return b"\x00\x00\x00\x80" + struct.pack(
        f"<{n - 2}e", *(((73 * i) % 509 - 254) / 512 for i in range(2, n)),
    )


def compare_words(a: bytes, b: bytes, *, dtype: str) -> dict:
    """Compare aligned, finite little-endian FP16/FP32 words without exposing values."""
    if type(dtype) is not str or dtype not in _WORD_FORMATS:
        raise ValueError("dtype must be float16 or float32")
    scalar, word, exponent_mask = _WORD_FORMATS[dtype]
    if type(a) is not bytes or type(b) is not bytes:
        raise ValueError("word buffers must be bytes")
    if not a or len(a) != len(b) or len(a) % word.size:
        raise ValueError("word buffers must have equal nonzero aligned lengths")
    mismatches = 0
    max_abs = 0.0
    for i, ((left,), (right,)) in enumerate(zip(word.iter_unpack(a), word.iter_unpack(b))):
        if (left & exponent_mask) == exponent_mask or (right & exponent_mask) == exponent_mask:
            raise ValueError("word buffers must contain only finite values")
        if left != right:
            mismatches += 1  # Counts even +0/-0, whose numeric difference is zero.
            offset = i * word.size
            delta = scalar.unpack_from(a, offset)[0] - scalar.unpack_from(b, offset)[0]
            max_abs = max(max_abs, abs(delta))
    return {
        "words": len(a) // word.size,
        "word_mismatches": mismatches,
        "max_abs": max_abs,
        "left_sha256": hashlib.sha256(a).hexdigest(),
        "right_sha256": hashlib.sha256(b).hexdigest(),
    }


def _unique_object(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("duplicate JSON key")
        obj[k] = v
    return obj


def _nonfinite_constant(_token):
    raise ValueError("non-finite JSON number")


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _json_object(raw, *, label):
    if type(raw) is not bytes or not 0 < len(raw) <= _JSON_LIMIT:
        raise ValueError(f"{label} requires nonempty bytes within 1 MiB")
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                         parse_constant=_nonfinite_constant, parse_float=_finite_float)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"{label} must be a strict UTF-8 JSON object") from exc
    if type(obj) is not dict:
        raise ValueError(f"{label} must be a JSON object")
    return obj


def projection_offsets(header: bytes, payload_bytes: int) -> dict[str, tuple[int, int]]:
    """Select only the pinned FP32 projection's two half-open payload ranges.

    ``header`` is the JSON header without its length prefix and ``payload_bytes``
    excludes both. This does not follow or validate unrelated tensor offsets.
    """
    if type(payload_bytes) is not int or payload_bytes <= 0:
        raise ValueError("payload_bytes must be a positive integer")
    doc = _json_object(header, label="checkpoint header")
    ranges = {}
    for name, expected in _PROJECTION_TENSORS.items():
        record = doc.get(name)
        if type(record) is not dict or record.get("dtype") != "F32":
            raise ValueError(f"expected exact F32 projection entry: {name}")
        shape = record.get("shape")
        if type(shape) is not list or any(type(dim) is not int for dim in shape) or tuple(shape) != expected:
            raise ValueError(f"unexpected projection shape: {name}")
        offsets = record.get("data_offsets")
        if type(offsets) is not list or len(offsets) != 2 or any(type(i) is not int for i in offsets):
            raise ValueError(f"projection offsets must be a pair of integers: {name}")
        start, end = offsets
        if not 0 <= start < end <= payload_bytes or end - start != _F32.size * math.prod(expected):
            raise ValueError(f"invalid projection offset bounds or byte length: {name}")
        ranges[name] = (start, end)
    first, second = sorted(ranges.values())
    if first[1] > second[0]:
        raise ValueError("projection ranges overlap")
    return ranges


def audio_config(raw: bytes) -> tuple[list[float], list[float]]:
    """Read the pinned local VAE identity and the 32 means/scales as Python floats."""
    doc = _json_object(raw, label="audio config")
    channels = LATENT_SHAPE[1]
    for key, expected in (("latent_channels", channels), ("sample_rate", 32000)):
        if type(doc.get(key)) is not int or doc[key] != expected:
            raise ValueError(f"audio config has unexpected {key}")
    auto = doc.get("auto_map")
    if type(auto) is not dict or auto.get("AutoModel") != _AUDIO_CLASS:
        raise ValueError("expected the exact local audio AutoModel")

    def vector(key, *, positive=False):
        values = doc.get(key)
        if type(values) is not list or len(values) != channels:
            raise ValueError(f"expected a {channels}-entry {key} array")
        for value in values:
            if (type(value) not in (int, float) or not -_HALF_FINITE_LIMIT <= value <= _HALF_FINITE_LIMIT
                    or (positive and value <= 0)):
                raise ValueError(f"invalid finite bounded audio config value: {key}")
        return [float(value) for value in values]

    return vector("latents_mean"), vector("latents_std", positive=True)
