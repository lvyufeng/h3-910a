#!/usr/bin/env python3
"""Validate a Turbo safetensors checkpoint and build the tensors the manager needs.

This mirrors upstream ``_validate_and_convert_tensors`` at commit ``8656334235``
step by step, but is written against a small ops interface so it can be proven
on CPU without torch and then run on the deployed runtime with torch tensors:

* caller supplies a ``Checkpoint`` (``keys``, ``get_tensor``, ``metadata``);
* caller supplies ``Ops`` (``ndim``, ``shape``, ``chunk_cat``) for its tensor type.

Checks, all fail-closed:

1. only ``.lora_A.default.weight`` / ``.lora_B.default.weight`` / ``.alpha``
   tensors are consumed -- anything else raises;
2. every non-AdaLN target tail must be one of ``to_q/to_k/to_v/out_proj/fc1/fc2``;
3. factors are 2-D and match the published ``(rank, in)`` / ``(out, rank)``;
4. fc1's B is swapped ``(value, gate) -> (gate, value)`` before packing;
5. pairs must be complete, the target set must equal the published set
   (with or without the AdaLN branch), AdaLN A/B ranks must agree;
6. per-target alphas are all-or-nothing, rank-128 pairs share one value, and a
   v1.2 file must carry AdaLN alphas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

try:  # package import
    from . import mapping as m
except ImportError:  # direct script/module execution
    import mapping as m


class InvalidTurboArtifact(ValueError):
    """The checkpoint does not match the published artifact layout."""


class Ops:
    """Tensor operations the validator needs; subclass per tensor library."""

    def ndim(self, tensor) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def shape(self, tensor) -> tuple[int, ...]:  # pragma: no cover - interface
        raise NotImplementedError

    def chunk_cat(self, tensor, parts: int):  # pragma: no cover - interface
        raise NotImplementedError

    def as_float(self, scalar_like) -> float:  # pragma: no cover - interface
        raise NotImplementedError


class Checkpoint:
    """Minimal read-only view of a safetensors checkpoint."""

    def keys(self):  # pragma: no cover - interface
        raise NotImplementedError

    def get_tensor(self, name):  # pragma: no cover - interface
        raise NotImplementedError

    def metadata(self) -> Mapping[str, str]:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class Converted:
    """What the LoRA manager needs, plus the contract facts."""

    spec: dict
    tensors: dict[str, Any] = field(default_factory=dict)
    alpha: float | None = None
    adaln: dict[str, tuple[int, float]] = field(default_factory=dict)
    gate_swapped: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "filename": self.spec["filename"],
            "denoise_steps": self.spec["denoise_steps"],
            "sigma_points": self.spec["sigma_points"],
            "video_shift": self.spec["video_shift"],
            "audio_shift": self.spec["audio_shift"],
            "rank": self.spec["rank"],
            "alpha": self.alpha,
            "main_pair_count": len(self.tensors) // 2 - len(self.adaln),
            "adaln_pair_count": len(self.adaln),
            "adaln_modules": sorted(self.adaln)[:3],
            "gate_swapped": self.gate_swapped[:3],
        }


def _strip(name: str) -> tuple[str, str] | None:
    for suffix, side in ((m.LORA_A_SUFFIX, "a"), (m.LORA_B_SUFFIX, "b"), (m.ALPHA_SUFFIX, "alpha")):
        if name.endswith(suffix):
            return name[: -len(suffix)], side
    return None


def swap_gate_value(tensor, ops: Ops, parts: int = 2):
    """Swap Diffusers ``(value, gate)`` block order to native ``(gate, value)``.

    Upstream does this to the fc1 B factor only; ``mapping.needs_gate_swap`` is
    the single source of truth for which targets it applies to.
    """

    return ops.chunk_cat(tensor, parts)


def _read_alpha(checkpoint: Checkpoint, ops: Ops, name: str) -> float:
    tensor = checkpoint.get_tensor(name)
    if ops.ndim(tensor) != 0 and tuple(ops.shape(tensor)) not in ((), (1,)):
        raise InvalidTurboArtifact(f"Turbo alpha must be scalar, got {name}={ops.shape(tensor)}")
    value = float(ops.as_float(tensor))
    if not math.isfinite(value) or value <= 0:
        raise InvalidTurboArtifact(f"Turbo alpha must be a positive number, got {name}={value!r}")
    return value


def validate_and_convert(
    checkpoint: Checkpoint,
    ops: Ops,
    *,
    filename: str,
    require_adaln: bool | None = None,
    accept_rank1_alpha: bool = False,
) -> Converted:
    """Validate one artifact and return manager-ready tensors.

    ``require_adaln=None`` means "infer from the file"; a v1.2 filename forces it
    on, and a file that carries AdaLN pairs without being asked is still checked
    as complete (upstream behaves the same way).
    """

    spec = m.parse_turbo_filename(filename)
    if spec is None:
        raise InvalidTurboArtifact(f"{filename!r} is not a Turbo artifact filename")
    if not spec["supported_by_overlay"]:
        raise InvalidTurboArtifact(
            f"{filename!r} is outside this overlay's supported set {m.SUPPORTED_FILENAMES}"
        )
    if require_adaln is None:
        require_adaln = filename == m.V1_2_8STEP_FILENAME

    tensors: dict[str, Any] = {}
    pairs: dict[str, set[str]] = {}
    raw_targets: set[str] = set()
    alphas: dict[str, float] = {}
    adaln_ranks: dict[str, dict[str, int]] = {}
    adaln_raw: dict[str, str] = {}
    gate_swapped: list[str] = []

    for name in checkpoint.keys():
        split = _strip(name)
        if split is None:
            raise InvalidTurboArtifact(f"unconsumed MiniMax-H3 Turbo tensor: {name!r}")
        target, side = split
        if side == "alpha":
            alphas[target] = _read_alpha(checkpoint, ops, name)
            continue
        raw_targets.add(target)
        is_adaln = m.is_adaln(target)
        mapped = m.map_raw_to_native(target)
        mapped_target = mapped
        if not is_adaln and mapped_target.rsplit(".", 1)[-1] not in m.MANAGER_TARGET_TAILS:
            raise InvalidTurboArtifact(f"unsupported Turbo target: {target!r}")

        sides = pairs.setdefault(mapped_target, set())
        if side in sides:
            raise InvalidTurboArtifact(f"duplicate Turbo tensor for {mapped_target}.{side}")
        sides.add(side)

        tensor = checkpoint.get_tensor(name)
        if ops.ndim(tensor) != 2:
            raise InvalidTurboArtifact(f"Turbo factors must be matrices, got {name}={ops.shape(tensor)}")
        in_dim, out_dim = m.raw_dims(target)
        rank = m.TURBO_RANK
        if is_adaln:
            declared = ops.shape(tensor)[0 if side == "a" else 1]
            if declared <= 0 or declared > m.TURBO_RANK:
                raise InvalidTurboArtifact(f"{name}: AdaLN rank {declared} outside 1..{m.TURBO_RANK}")
            rank = declared
            adaln_ranks.setdefault(mapped_target, {})[side] = rank
            adaln_raw[mapped_target] = target
        expected = (rank, in_dim) if side == "a" else (out_dim, rank)
        if tuple(ops.shape(tensor)) != expected:
            raise InvalidTurboArtifact(
                f"{name}={tuple(ops.shape(tensor))} does not match expected {expected}"
            )
        if side == "b" and m.needs_gate_swap(target):
            tensor = swap_gate_value(tensor, ops)
            gate_swapped.append(target)
        # Upstream drops the adapter-name segment because the manager re-parses
        # raw tensor names and rejects ``lora_A.<adapter>.weight``.
        tensors[f"{target}.lora_{'A' if side == 'a' else 'B'}.weight"] = tensor

    incomplete = sorted(t for t, s in pairs.items() if s != {"a", "b"})
    if incomplete:
        raise InvalidTurboArtifact(f"incomplete Turbo LoRA pairs: {incomplete[:5]}")

    has_adaln = not raw_targets.isdisjoint(m.ADALN_RAW_TARGETS)
    expected = set(m.expected_raw_targets(require_adaln=bool(require_adaln or has_adaln)))
    missing = sorted(expected - raw_targets)
    unexpected = sorted(raw_targets - expected)
    if missing or unexpected:
        raise InvalidTurboArtifact(
            "Turbo target set does not match the published layout: "
            f"missing={len(missing)} {missing[:5]}, unexpected={len(unexpected)} {unexpected[:5]}"
        )
    mismatched = [t for t, ranks in adaln_ranks.items() if ranks["a"] != ranks["b"]]
    if mismatched:
        raise InvalidTurboArtifact(f"AdaLN pairs disagree on rank: {mismatched[:5]}")

    if alphas and set(alphas) != raw_targets:
        without = sorted(raw_targets - set(alphas))
        stray = sorted(set(alphas) - raw_targets)
        raise InvalidTurboArtifact(
            f"per-target alphas do not match the pairs: missing={len(without)} {without[:3]}, "
            f"unexpected={len(stray)} {stray[:3]}"
        )
    if has_adaln and not alphas:
        raise InvalidTurboArtifact("AdaLN pairs require per-target alpha tensors")

    alpha: float | None = None
    main_targets = raw_targets - set(m.ADALN_RAW_TARGETS)
    if alphas:
        shared = {alphas[t] for t in main_targets}
        if len(shared) != 1:
            raise InvalidTurboArtifact(f"rank-128 pairs must share one alpha, got {sorted(shared)}")
        (alpha,) = shared

    meta_alpha = _metadata_alpha(checkpoint.metadata())
    if meta_alpha is not None:
        if alpha is not None and abs(alpha - meta_alpha) > 1e-6:
            raise InvalidTurboArtifact(
                f"{filename} declares alpha={meta_alpha:g} in metadata but alpha={alpha:g} on its tensors"
            )
        alpha = meta_alpha
    if alpha is None:
        alpha = spec["alpha"]      # 8 default only when nothing declares a value

    adaln = {
        module: (ranks["a"], alphas[adaln_raw[module]])
        for module, ranks in adaln_ranks.items()
    }
    for module, (rank, pair_alpha) in adaln.items():
        if rank != m.ADALN_RANK:
            raise InvalidTurboArtifact(f"{module}: AdaLN rank {rank} != published {m.ADALN_RANK}")
        if abs(pair_alpha - m.ADALN_ALPHA) > 1e-6:
            raise InvalidTurboArtifact(f"{module}: AdaLN alpha {pair_alpha:g} != published 16")

    spec = dict(spec)
    spec["alpha"] = alpha
    return Converted(spec=spec, tensors=tensors, alpha=alpha, adaln=adaln, gate_swapped=gate_swapped)


def _metadata_alpha(metadata: Mapping[str, str]) -> float | None:
    raw = (metadata or {}).get("alpha")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise InvalidTurboArtifact(f"metadata alpha must be numeric, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise InvalidTurboArtifact(f"metadata alpha must be positive, got {value!r}")
    return value


def pack_fc1_plan(converted: Converted) -> dict:
    """Describe the packed gate/up representation the manager must receive.

    Upstream calls ``_pack_h3_turbo_fc1`` after the model is built: it replaces
    each ``.mlp.fc1`` module's weights with ``PackedLoRALayerWeights`` whose B is
    split into gate/up halves (native checkpoint is gate-first).
    """

    fc1_modules = sorted(k for k in converted.tensors if k.startswith("transformer_blocks.")
                         or k.startswith("token_refiner.refiner_blocks."))
    fc1_modules = [
        key for key in fc1_modules
        if m.map_raw_to_native(key.rsplit(".lora_", 1)[0]).endswith(".mlp.fc1")
    ]
    return {"modules": fc1_modules, "halves": ["gate", "up"]} if fc1_modules else {"modules": []}


__all__ = [
    "Checkpoint",
    "Converted",
    "InvalidTurboArtifact",
    "Ops",
    "pack_fc1_plan",
    "swap_gate_value",
    "validate_and_convert",
]