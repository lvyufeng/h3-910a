"""Deterministic, Torch-free tensor stand-in for the Pika scheduler tests.

The point is to execute the *control flow and arithmetic* of the re-noise
sampler on a machine with no Torch and no NPU. Values are flat Python lists
behind a shape, ``affine`` rounds each element like the declared output dtype,
and the RNG is a reproducible LCG so re-noise draws are identifiable.

This is a test double, not a numeric model: it proves the scheduler moves data
the way the released code moves data, and proves nothing about video quality.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass


def to_f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def to_f16(value: float) -> float:
    return struct.unpack("<e", struct.pack("<e", float(value)))[0]


_DTYPES = {"float32": to_f32, "float16": to_f16, "float64": float}


@dataclass(frozen=True)
class FakeTensor:
    shape: tuple[int, ...]
    values: tuple[float, ...]

    @property
    def numel(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total


class LCG:
    """Tiny reproducible generator; ``tag`` makes draws attributable."""

    _MOD = 2**31 - 1
    _MUL = 1103515245
    _INC = 12345

    def __init__(self, seed: int, tag: str = "") -> None:
        self.state = (int(seed) % self._MOD) or 1
        self.tag = tag
        self.draws = 0

    def next_value(self) -> float:
        self.state = (self._MUL * self.state + self._INC) % self._MOD
        self.draws += 1
        # Map to (-1, 1) so it is obviously not a Gaussian; distribution is irrelevant here.
        return 2.0 * (self.state / self._MOD) - 1.0


class FakeBackend:
    """Implements the ``TensorBackend`` protocol over ``FakeTensor``."""

    def __init__(self) -> None:
        self.affine_calls = 0
        self.randn_calls: list[tuple[tuple[int, ...], str]] = []

    @staticmethod
    def shape(tensor: FakeTensor) -> tuple[int, ...]:
        if not isinstance(tensor, FakeTensor):
            raise TypeError(f"expected FakeTensor, got {type(tensor).__name__}")
        return tensor.shape

    def randn(self, shape: tuple[int, ...], seed_generator: LCG) -> FakeTensor:
        shape = tuple(shape)
        total = 1
        for dim in shape:
            total *= dim
        values = tuple(seed_generator.next_value() for _ in range(total))
        self.randn_calls.append((shape, seed_generator.tag))
        return FakeTensor(shape, values)

    def affine(self, x0: FakeTensor, eps: FakeTensor, coef_x0: float, coef_eps: float, dtype: str) -> FakeTensor:
        if x0.shape != eps.shape:
            raise ValueError(f"shape mismatch {x0.shape} vs {eps.shape}")
        quantise = _DTYPES[dtype]
        values = tuple(quantise(coef_x0 * a + coef_eps * b) for a, b in zip(x0.values, eps.values))
        self.affine_calls += 1
        return FakeTensor(x0.shape, values)

    def stack(self, tensors: list[FakeTensor]) -> FakeTensor:
        if not tensors:
            raise ValueError("cannot stack an empty list")
        first = tensors[0].shape
        if any(t.shape != first for t in tensors):
            raise ValueError("stack requires identical shapes")
        return FakeTensor((len(tensors), *first), tuple(v for t in tensors for v in t.values))


def constant(shape: tuple[int, ...], value: float) -> FakeTensor:
    total = 1
    for dim in shape:
        total *= dim
    return FakeTensor(tuple(shape), tuple(float(value) for _ in range(total)))