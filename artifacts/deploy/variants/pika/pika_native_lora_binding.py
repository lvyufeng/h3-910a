#!/usr/bin/env python3
"""Bind a Pika H3-Flex adapter onto the native vLLM-Omni MiniMax-H3 DiT.

Two hard problems, both answered from the pinned v0.30 sources rather than
guessed:

1. **Names and packing differ.** The native model exposes grouped kernels
   (``attn.qkv_proj``, ``mlp.fc1``, ``mlp.fc2``, ``attn.out_proj``,
   ``adaln_proj.linear``) while the published Pika adapter is trained against
   diffusers-style module names (``to_q``, ``to_k``, ``to_v``, ``to_out.0``,
   ``ff.net.0.proj``, ``ff.net.2``). ``q/k/v`` must be interleaved into the
   native grouped layout at 128-row granularity; the rest copy straight over.
2. **The native LoRA loader refuses this artifact on four separate gates** (see
   :func:`assess_adapter_fit`). That is a policy/loader limit, not a shape
   impossibility, so it is reported explicitly instead of being worked around by
   pretending the adapter is the flashgen one.

Ground truth: ``/private/tmp/.../npu_lora_old.py`` (v0.30) —
``_NATIVE_*`` architecture constants, ``_NATIVE_TARGET_SUFFIXES``,
``_NATIVE_EXPECTED_TARGETS``, ``_pack_h3_native_qkv``,
``_reorder_grouped_qkv_to_qkv`` and ``load_minimax_h3_native_lora``'s gates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

try:  # numpy is enough to test the regroup; torch is only needed to load weights
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


class AdapterBindingError(RuntimeError):
    """The adapter cannot be bound to the native model without a decision."""


# ------------------------------------------------------- native H3 architecture
@dataclass(frozen=True)
class NativeH3Arch:
    """Architecture constants read from the pinned native LoRA module."""

    hidden_size: int = 5376
    attention_inner_size: int = 7168
    ffn_hidden_size: int = 14336
    time_embed_dim: int = 2688
    block_adaln_out: int = 96768
    final_adaln_out: int = 10752
    num_query_groups: int = 56
    heads_per_group: int = 1
    head_dim: int = 128
    native_rank: int = 64
    native_alpha: int = 64
    num_blocks: int = 50
    num_refiner_blocks: int = 2
    native_filename: str = "minimax_h3_t2va_flashgen_4step_v1.0_768p_bf16.safetensors"
    native_inference_steps: int = 4
    key_format: str = "minimax-h3-native"

    @property
    def qkv_out(self) -> int:
        return self.num_query_groups * (self.heads_per_group + 2) * self.head_dim

    @property
    def qkv_group_rows(self) -> int:
        """Rows per modality per group in the grouped layout."""
        return self.heads_per_group * self.head_dim

    def validate(self) -> None:
        if self.qkv_out != 3 * self.attention_inner_size:
            raise AdapterBindingError(
                f"qkv grouped width {self.qkv_out} != 3 * attention inner {self.attention_inner_size}"
            )
        if self.attention_inner_size != self.num_query_groups * self.heads_per_group * self.head_dim:
            raise AdapterBindingError("attention inner size disagrees with groups/heads/head_dim")


ARCH = NativeH3Arch()


# ------------------------------------------------------------ name translation
#: Pika/diffusers suffix -> native suffix. ``repack`` says how the B matrix maps.
PIKA_TO_NATIVE = {
    "to_q": ("attn.qkv_proj", "qkv"),
    "to_k": ("attn.qkv_proj", "qkv"),
    "to_v": ("attn.qkv_proj", "qkv"),
    "to_out.0": ("attn.out_proj", "direct"),
    "ff.net.0.proj": ("mlp.fc1", "direct"),
    "ff.net.2": ("mlp.fc2", "direct"),
}

#: Native suffixes the flashgen loader expects but the Pika adapter does not carry.
NATIVE_ONLY_SUFFIXES = ("adaln_proj.linear",)


def split_pika_target(key: str) -> tuple[str, str] | None:
    """Split ``...blocks.7.to_q.lora_A.weight`` into (``blocks.7``, ``to_q``)."""
    for marker in (".lora_A.", ".lora_B."):
        if marker in key:
            stem, tail = key.split(marker, 1)
            break
    else:
        return None
    suffix = None
    for candidate in sorted(PIKA_TO_NATIVE, key=len, reverse=True):
        if stem.endswith("." + candidate):
            suffix = candidate
            stem = stem[: -(len(candidate) + 1)]
            break
    if suffix is None:
        return None
    return stem, f"{suffix}{marker}{tail}"


def translate_adapter_keys(keys: Sequence[str]) -> dict[str, Any]:
    """Map Pika adapter keys to native keys, reporting anything unmapped.

    Returns ``{"mapped": {pika_key: native_key}, "unmapped": [...], "needs_repack": {native_key: kind}}``.
    """
    mapped: dict[str, str] = {}
    unmapped: list[str] = []
    groups: dict[tuple[str, str], dict[str, str]] = {}
    for key in keys:
        parsed = split_pika_target(key)
        if parsed is None:
            unmapped.append(key)
            continue
        stem, tail = parsed
        suffix, kind = None, None
        for candidate, (native_suffix, native_kind) in PIKA_TO_NATIVE.items():
            if tail.startswith(candidate + ".lora_"):
                suffix, kind = native_suffix, native_kind
                tail = native_suffix + tail[len(candidate) :]
                break
        if suffix is None:
            unmapped.append(key)
            continue
        native_key = f"{stem}.{tail}" if stem else tail
        if kind == "qkv":
            groups.setdefault((stem, "qkv"), {})[key] = native_key
            continue
        mapped[key] = native_key
    repack: dict[str, str] = {}
    a_sharing: dict[str, list[str]] = {}
    for (stem, kind), members in groups.items():
        # One grouped qkv projection takes 6 adapter rows: three modalities x {A, B}.
        if len(members) != 6:
            unmapped.extend(sorted(members))
            continue
        a_keys = {k: v for k, v in members.items() if ".lora_A." in k}
        b_keys = {k: v for k, v in members.items() if ".lora_B." in k}
        if len(a_keys) != 3 or len(b_keys) != 3:
            unmapped.extend(sorted(members))
            continue
        native_a = next(iter(a_keys.values()))
        # The native grouped layout has ONE A per qkv projection while diffusers
        # keeps three. They may only be merged if they are numerically identical;
        # that is checked against real tensors, not assumed here.
        a_sharing.setdefault(native_a, []).extend(sorted(a_keys))
        for key, native_key in a_keys.items():
            mapped[key] = native_a
        for key, native_key in b_keys.items():
            mapped[key] = native_key
            repack[native_key] = kind
    return {
        "mapped": mapped,
        "unmapped": sorted(unmapped),
        "needs_repack": repack,
        "qkv_a_sharing_required": {native: keys for native, keys in a_sharing.items() if len(keys) > 1},
    }


def verify_qkv_a_shared(to_q_a: Any, to_k_a: Any, to_v_a: Any, *, atol: float = 0.0) -> bool:
    """The native grouped qkv projection shares one LoRA A across q/k/v.

    diffusers trains three independent A matrices. Binding them to one grouped
    projection is only valid when they are numerically identical; if they differ,
    either the adapter must be retrained with a shared A or the merge changes the
    math and needs an explicit decision. This function refuses rather than
    averaging or picking one.
    """
    base = to_q_a
    for name, tensor in (("to_k", to_k_a), ("to_v", to_v_a)):
        if _shape(tensor) != _shape(base):
            raise AdapterBindingError(f"{name} lora_A shape {_shape(tensor)} != to_q {_shape(base)}")
        if atol == 0.0:
            same = bool(_all_equal(base, tensor))
        else:
            same = bool(_allclose(base, tensor, atol))
        if not same:
            raise AdapterBindingError(
                f"{name} lora_A is not identical to to_q lora_A, but the native grouped attn.qkv_proj "
                "applies a single A to q, k and v. Merging would silently change the adapter's function; "
                "either confirm the three are equal, retrain with a shared A, or get an explicit decision "
                "on the numeric change."
            )
    return True


def _all_equal(a: Any, b: Any) -> bool:
    if hasattr(a, "equal"):
        return bool(a.equal(b))
    if _np is None:  # pragma: no cover
        raise AdapterBindingError("neither torch nor numpy is available to compare tensors")
    return bool(_np.array_equal(a, b))


def _allclose(a: Any, b: Any, atol: float) -> bool:
    if hasattr(a, "allclose"):
        return bool(a.allclose(b, atol=atol))
    if _np is None:  # pragma: no cover
        raise AdapterBindingError("neither torch nor numpy is available to compare tensors")
    return bool(_np.allclose(a, b, atol=atol))


# --------------------------------------------------------------- qkv regrouping
def regroup_qkv_lora_b(to_q_b: Any, to_k_b: Any, to_v_b: Any, arch: NativeH3Arch = ARCH) -> Any:
    """Interleave separate q/k/v LoRA B rows into the native grouped layout.

    The native ``attn.qkv_proj`` stores, per query group, ``[q_group | k_group |
    v_group]`` with ``heads_per_group * head_dim`` rows each. diffusers keeps q/k/v
    as three tensors, so the native order is a per-group interleave — not a
    concatenation. Getting this wrong loads silently wrong weights.
    """
    rows = arch.qkv_group_rows
    expected = (arch.attention_inner_size, None)
    for name, tensor in (("to_q", to_q_b), ("to_k", to_k_b), ("to_v", to_v_b)):
        shape = _shape(tensor)
        if shape[0] != expected[0]:
            raise AdapterBindingError(f"{name} lora_B has {shape[0]} rows, expected {expected[0]}")
        if shape[1:] != _shape(to_q_b)[1:]:
            raise AdapterBindingError("q/k/v lora_B rank/columns disagree")
    pieces = []
    for group in range(arch.num_query_groups):
        start = group * rows
        stop = start + rows
        pieces.extend([to_q_b[start:stop], to_k_b[start:stop], to_v_b[start:stop]])
    return _concat(pieces, axis=0)


def ungroup_qkv_lora_b(grouped_b: Any, arch: NativeH3Arch = ARCH) -> tuple[Any, Any, Any]:
    """Inverse of :func:`regroup_qkv_lora_b`; used to prove the mapping round-trips."""
    rows = arch.qkv_group_rows
    per_group = (arch.heads_per_group + 2) * arch.head_dim
    if _shape(grouped_b)[0] != arch.qkv_out:
        raise AdapterBindingError(f"grouped qkv lora_B has {_shape(grouped_b)[0]} rows, expected {arch.qkv_out}")
    q, k, v = [], [], []
    for group in range(arch.num_query_groups):
        block = grouped_b[group * per_group : (group + 1) * per_group]
        q.append(block[0:rows])
        k.append(block[rows : rows + rows])
        v.append(block[rows + rows : rows + 2 * rows])
    return _concat(q, axis=0), _concat(k, axis=0), _concat(v, axis=0)


def _shape(value: Any) -> tuple[int, ...]:
    shape = getattr(value, "shape", None)
    if shape is None:
        raise AdapterBindingError(f"{type(value).__name__} has no shape")
    return tuple(int(v) for v in shape)


def _concat(pieces: Sequence[Any], axis: int) -> Any:
    if hasattr(pieces[0], "new_empty") or type(pieces[0]).__module__.startswith("torch"):
        import torch  # noqa: PLC0415

        return torch.cat(list(pieces), dim=axis)
    if _np is None:  # pragma: no cover
        raise AdapterBindingError("neither torch nor numpy is available to concatenate")
    return _np.concatenate(list(pieces), axis=axis)


# ------------------------------------------------------------- git the fit check
@dataclass
class AdapterFit:
    """Verdict on binding one adapter artifact to the native model."""

    bindable: bool
    blockers: list[dict[str, str]] = field(default_factory=list)
    mapping: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "bindable_through_native_loader": self.bindable,
            "blocker_count": len(self.blockers),
            "blockers": self.blockers,
            "mapped_module_count": len(self.mapping),
            "notes": self.notes,
        }


def assess_adapter_fit(
    *,
    filename: str,
    rank: int,
    alpha: int,
    inference_steps: int,
    partition: str,
    target_suffixes: Sequence[str],
    arch: NativeH3Arch = ARCH,
) -> AdapterFit:
    """Check a Pika adapter against every gate the native loader enforces."""
    blockers: list[dict[str, str]] = []

    if str(filename) != arch.native_filename:
        blockers.append(
            {
                "gate": "filename",
                "native_requirement": arch.native_filename,
                "adapter": str(filename),
                "why": "load_minimax_h3_native_lora raises unless the file is exactly the flashgen artifact",
            }
        )
    if int(rank) != arch.native_rank:
        blockers.append(
            {
                "gate": "lora_rank",
                "native_requirement": str(arch.native_rank),
                "adapter": str(int(rank)),
                "why": "_validate_native_metadata raises on rank mismatch; tensors also differ in shape",
            }
        )
    if int(alpha) != arch.native_alpha:
        blockers.append(
            {
                "gate": "lora_alpha",
                "native_requirement": str(arch.native_alpha),
                "adapter": str(int(alpha)),
                "why": "_validate_native_metadata raises on alpha mismatch",
            }
        )
    if int(inference_steps) != arch.native_inference_steps:
        blockers.append(
            {
                "gate": "base_schedule_steps",
                "native_requirement": str(arch.native_inference_steps),
                "adapter": str(int(inference_steps)),
                "why": "the native loader requires a 4-interval base_schedule (5 sigma positions)",
            }
        )
    if str(partition).lower() == "ref2va":
        blockers.append(
            {
                "gate": "partition",
                "native_requirement": "t2va only",
                "adapter": "ref2va",
                "why": "the native loader explicitly rejects ref2va",
            }
        )

    mapping: dict[str, str] = {}
    unmapped: list[str] = []
    for suffix in target_suffixes:
        if suffix in PIKA_TO_NATIVE:
            native, _ = PIKA_TO_NATIVE[suffix]
            mapping[suffix] = native
        else:
            unmapped.append(suffix)
    if unmapped:
        blockers.append(
            {
                "gate": "target_name",
                "native_requirement": ", ".join(sorted(PIKA_TO_NATIVE)),
                "adapter": ", ".join(sorted(unmapped)),
                "why": "no native module to bind these adapter targets to",
            }
        )

    notes = [
        "q/k/v bind to one grouped attn.qkv_proj and need a per-group interleave of B rows",
        "to_out.0 -> attn.out_proj, ff.net.0.proj -> mlp.fc1, ff.net.2 -> mlp.fc2 are direct copies",
        "the Pika adapter carries no adaln_proj.linear rows; a partial LoRA is fine, not a blocker",
        "q/k/v LoRA A matrices must be verified identical before merging into the single grouped A",
        "native architecture: hidden 5376, attention inner 7168, ffn 14336, 56 groups x 1 head x 128",
    ]
    return AdapterFit(bindable=not blockers, blockers=blockers, mapping=mapping, notes=notes)


def fit_pika_fl2va(arch: NativeH3Arch = ARCH) -> AdapterFit:
    """Fit check for the published FL2VA artifact, from its manifest facts."""
    return assess_adapter_fit(
        filename="fl2va/adapter.safetensors",
        rank=128,
        alpha=128,
        inference_steps=6,
        partition="fl2va",
        target_suffixes=(
            "to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2",
        ),
        arch=arch,
    )


def binding_path_ahead() -> list[str]:
    """The concrete work needed to make the adapter loadable, in order."""
    return [
        "decide whether to add a second native LoRA loader path for non-flashgen artifacts "
        "(the current one is filename-, rank- and step-gated), or relax those gates behind an audit switch",
        "declare the Pika 6-step base_schedule in safetensors metadata (sigma positions, comma separated) "
        "and confirm DMD2SigmaSchedule.from_positions reproduces the FL2VA ladder",
        "map the checkpoint's diffusers module names to native grouped names and regroup q/k/v B rows "
        "per query group (implemented here, exercised once real tensors are available)",
        "audit the numeric consequence of rank 128 vs the native rank-64 fast path before any quality claim "
        "(gate G1 stays open)",
        "keep Ref2VA out: the native loader rejects it and its layout builder is still unported",
    ]


if __name__ == "__main__":
    import json

    fit = fit_pika_fl2va()
    print(json.dumps({"fit": fit.summary(), "binding_path": binding_path_ahead()}, indent=2))