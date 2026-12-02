#!/usr/bin/env python3
"""Bind the original Pika FL2VA adapter through the real Omni diffusion LoRA manager.

Diffusers-layout adapter -> private v0.30 ``DiffusionLoRAManager`` binding plan.
Torch-free: everything here is key mapping, shape/rank/alpha enforcement and
safetensors-header parsing. The only torch use is an optional guarded CPU reader.

Pinned facts this module encodes, each traceable to a source read from
``/private/tmp/h3-overlay-321-source.8CR79RRC``:

* ``transformer_old.py:1257`` ``stacked_params_mapping`` =
  ``(".attn.qkv_proj", ".attn.to_q", "q"), (..., ".attn.to_k", "k"), (..., ".attn.to_v", "v")``.
  The manager derives ``packed_modules_mapping`` from exactly this, so
  ``qkv_proj`` becomes a 3-slice ``MergedQKVParallelLinearWithLoRA`` and the
  LoRA is resolved *per sub-suffix* -- three **independent** A matrices, no
  grouped on-disk A, no A-sharing requirement.
* ``omni_vllm_omni_diffusion_lora_manager.py:587-640`` implements that sub-suffix
  resolution: ``sub_full_name = f"{prefix}.{sub_suffix}"`` then
  ``lora_a_list.append(sub_lora.lora_a)`` per slice.
* The Pika manifest declares ``rank=128, alpha=128`` and targets
  ``to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2`` (``pika_contract``); the
  diffusers H3 module names are ``transformer_blocks.N.*`` /
  ``token_refiner.refiner_blocks.N.*`` (``lora_old.py:_TURBO_EXPECTED_RAW_TARGETS``).
* NATIVE dims: hidden 5376, attention inner 7168, ffn 14336.

Deliberately **not** done here: no Turbo or FlashGen filename is constructed or
accepted, and no ``base_schedule`` gate is imposed -- this adapter is neither.

ONE OPEN PIN: the Diffusers SwiGLU half order. ``transformer_old.py:1554`` picks
``gate, up = (second, first) if layout == "swap_halves" else (first, second)``
where ``layout`` comes from ``fasth3._resolve_native_target`` -- **that module is
not in the pinned snapshot**. So the order is a required explicit declaration,
not a default, and it is recorded in the plan.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# --------------------------------------------------------------------- pins
#: manifest short name -> diffusers module leaf used in adapter tensor keys
MANIFEST_TO_DIFFUSERS_LEAF = {
    "to_q": "attn.to_q",
    "to_k": "attn.to_k",
    "to_v": "attn.to_v",
    "to_out.0": "attn.to_out.0",
    "ff.net.0.proj": "ff.net.0.proj",
    "ff.net.2": "ff.net.2",
}
DIFFUSERS_LEAF_TO_MANIFEST = {v: k for k, v in MANIFEST_TO_DIFFUSERS_LEAF.items()}

#: native leaf module <- adapter (diffusers) leaf module
DIFFUSERS_TO_NATIVE = {
    "attn.to_q": "attn.to_q",
    "attn.to_k": "attn.to_k",
    "attn.to_v": "attn.to_v",
    "attn.to_out.0": "attn.out_proj",
    "ff.net.0.proj": "mlp.fc1",
    "ff.net.2": "mlp.fc2",
}

#: native module that owns each adapter leaf, and how the manager binds it
NATIVE_BINDING = {
    "attn.to_q": ("attn.qkv_proj", "qkv_slice"),
    "attn.to_k": ("attn.qkv_proj", "qkv_slice"),
    "attn.to_v": ("attn.qkv_proj", "qkv_slice"),
    "attn.out_proj": ("attn.out_proj", "single"),
    "mlp.fc1": ("mlp.fc1", "fc1_swiglu"),
    "mlp.fc2": ("mlp.fc2", "single"),
}

#: diffusers block prefixes -> native block prefixes
PREFIX_MAP = {
    "transformer_blocks": "blocks",
    "token_refiner.refiner_blocks": "token_refiner.blocks",
}

#: verbatim from transformer_old.py:1257
STACKED_PARAMS_MAPPING = (
    (".attn.qkv_proj", ".attn.to_q", "q"),
    (".attn.qkv_proj", ".attn.to_k", "k"),
    (".attn.qkv_proj", ".attn.to_v", "v"),
)
DERIVED_PACKED_MODULES_MAPPING = {"qkv_proj": ["to_q", "to_k", "to_v"]}

HIDDEN_SIZE = 5376
ATTENTION_INNER_SIZE = 7168
FFN_HIDDEN_SIZE = 14336
NUM_BLOCKS = 50
NUM_REFINER_BLOCKS = 2
LORA_RANK = 128
LORA_ALPHA = 128
TARGET_MODULES = ("to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2")

#: (input_dim, output_dim) per adapter leaf, from the native architecture
TARGET_DIMS = {
    "attn.to_q": (HIDDEN_SIZE, ATTENTION_INNER_SIZE),
    "attn.to_k": (HIDDEN_SIZE, ATTENTION_INNER_SIZE),
    "attn.to_v": (HIDDEN_SIZE, ATTENTION_INNER_SIZE),
    "attn.to_out.0": (ATTENTION_INNER_SIZE, HIDDEN_SIZE),
    "ff.net.0.proj": (HIDDEN_SIZE, 2 * FFN_HIDDEN_SIZE),
    "ff.net.2": (FFN_HIDDEN_SIZE, HIDDEN_SIZE),
}

SWIGLU_ORDERS = ("gate_up", "up_gate")

#: Ref2VA is a different artifact and a different trunk; refused until reviewed.
REF2VA_TARGET_ATTR = "transformer_ref"
REF2VA_ADAPTER_SHA256 = "eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5"
FL2VA_ADAPTER_SHA256 = "8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327"

#: names this module must never emit or accept (no spoofing another release)
FORBIDDEN_ARTIFACT_MARKERS = (
    "turbo",
    "flashgen",
    "minimax_h3_t2va_flashgen_4step",
    "minimax-h3-native",
    "lightx2v",
)


class PikaBindingError(RuntimeError):
    """The adapter cannot be bound to the dynamic manager as configured."""


# ------------------------------------------------------------------- the spec
@dataclass(frozen=True)
class PikaAdapterSpec:
    """Identity of one adapter artifact. Everything is enforced, nothing assumed."""

    partition: str
    filename: str
    sha256: str
    rank: int = LORA_RANK
    alpha: int = LORA_ALPHA
    target_modules: tuple[str, ...] = TARGET_MODULES
    release_source: str = "ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56"
    key_format: str = "diffusers-peft"
    swiglu_order: str | None = None
    #: When True (the deploy default) the declared sha256 must equal the pinned
    #: release digest. Tests that read synthetic files opt out explicitly.
    enforce_release_sha: bool = True

    def validate(self) -> None:
        lowered = self.filename.lower()
        for marker in FORBIDDEN_ARTIFACT_MARKERS:
            if marker in lowered:
                raise PikaBindingError(
                    f"refusing filename {self.filename!r}: it carries the {marker!r} marker. "
                    "This adapter must not be presented as a Turbo or FlashGen artifact."
                )
        if self.key_format in {"minimax-h3-native", "minimax-h3-turbo"}:
            raise PikaBindingError(
                f"key_format {self.key_format!r} belongs to another release's loader; "
                "the Pika adapter is a Diffusers PEFT layout"
            )
        if int(self.rank) != LORA_RANK:
            raise PikaBindingError(f"rank must be {LORA_RANK} per the manifest, got {self.rank}")
        if int(self.alpha) != LORA_ALPHA:
            raise PikaBindingError(f"alpha must be {LORA_ALPHA} per the manifest, got {self.alpha}")
        if tuple(self.target_modules) != TARGET_MODULES:
            raise PikaBindingError(
                f"target_modules must be {list(TARGET_MODULES)}, got {list(self.target_modules)}"
            )
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise PikaBindingError(f"sha256 must be 64 lowercase hex chars, got {self.sha256!r}")
        if self.swiglu_order is not None and self.swiglu_order not in SWIGLU_ORDERS:
            raise PikaBindingError(f"swiglu_order must be one of {SWIGLU_ORDERS}, got {self.swiglu_order!r}")
        if self.enforce_release_sha:
            pinned = FL2VA_ADAPTER_SHA256 if str(self.partition).lower() == "fl2va" else REF2VA_ADAPTER_SHA256
            if self.sha256 != pinned:
                raise PikaBindingError(
                    f"adapter sha256 {self.sha256!r} != pinned release digest {pinned!r} for "
                    f"partition {self.partition!r}; set enforce_release_sha=False only for synthetic inputs"
                )
        self._reject_ref2va()

    def _reject_ref2va(self) -> None:
        if str(self.partition).lower() != "ref2va":
            return
        raise PikaBindingError(
            "Ref2VA is explicitly denied until reviewed. It is a different artifact "
            f"(sha256 {REF2VA_ADAPTER_SHA256}) bound to the {REF2VA_TARGET_ATTR} trunk with "
            "fp32_conditioning_v1; the FL2VA binding plan below does not apply to it."
        )

    @property
    def expected_sha256(self) -> str:
        """The digest this spec expects to read from the artifact."""
        return self.sha256


def fl2va_spec(*, swiglu_order: str) -> PikaAdapterSpec:
    """The pinned FL2VA artifact, with the SwiGLU order declared explicitly."""
    spec = PikaAdapterSpec(
        partition="fl2va",
        filename="fl2va/adapter.safetensors",
        sha256=FL2VA_ADAPTER_SHA256,
        swiglu_order=swiglu_order,
    )
    spec.validate()
    return spec


# ---------------------------------------------------------------- key mapping
def split_adapter_key(key: str) -> tuple[str, str, str]:
    """``transformer_blocks.7.attn.to_q.lora_A.weight`` -> (prefix, leaf, side)."""
    side = None
    stem = None
    for marker, name in ((".lora_A.", "a"), (".lora_B.", "b")):
        if marker in key:
            stem, tail = key.split(marker, 1)
            # PEFT exports use both ".lora_A.weight" and the adapter-name form
            # ".lora_A.default.weight"; accept either rather than assuming one.
            if tail not in ("weight", "default.weight"):
                raise PikaBindingError(f"unexpected tensor tail {tail!r} in {key!r}")
            side = name
            break
    if side is None or stem is None:
        raise PikaBindingError(f"{key!r} is not a lora_A/lora_B weight")
    for leaf in sorted(DIFFUSERS_TO_NATIVE, key=len, reverse=True):
        suffix = "." + leaf
        if stem.endswith(suffix):
            return stem[: -len(suffix)], leaf, side
    raise PikaBindingError(f"{key!r} has no recognised adapter target")


def map_prefix(prefix: str) -> str:
    """Map a diffusers block prefix to the native one."""
    for source, target in PREFIX_MAP.items():
        if prefix == source:
            return target
        if prefix.startswith(source + "."):
            rest = prefix[len(source) :]
            if source == "token_refiner.refiner_blocks":
                return target + rest
            return target + rest
        if source == "token_refiner.refiner_blocks" and prefix.startswith("token_refiner.refiner_blocks."):
            return prefix.replace("token_refiner.refiner_blocks.", "token_refiner.blocks.", 1)
    raise PikaBindingError(
        f"unmapped block prefix {prefix!r}; expected one of {sorted(PREFIX_MAP)} (optionally with an index)"
    )


@dataclass
class BindingEntry:
    adapter_key: str
    native_module: str          # module the manager binds (packed or single)
    bound_module: str           # module name LoRA weights are registered under
    leaf: str
    side: str                   # "a" | "b"
    repack: str                 # "direct" | "qkv_slice" | "fc1_swiglu"
    slice_index: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "adapter_key": self.adapter_key,
            "native_module": self.native_module,
            "bound_module": self.bound_module,
            "leaf": self.leaf,
            "side": self.side,
            "repack": self.repack,
            "slice_index": self.slice_index,
        }


def plan_binding(spec: PikaAdapterSpec, keys: Sequence[str]) -> dict[str, Any]:
    """Build the manager binding plan, keeping q/k/v A and B independent.

    The manager resolves ``qkv_proj`` to ``["to_q", "to_k", "to_v"]`` and gathers
    one LoRA per sub-suffix, so each of the three keeps its own A. This function
    therefore never merges them; it only names the native target and the action.
    """
    spec.validate()
    if spec.swiglu_order is None:
        raise PikaBindingError(
            "swiglu_order must be declared: the Diffusers SwiGLU half order for the H3 "
            "ff.net.0.proj output is decided by fasth3._resolve_native_target, which is not in "
            "the pinned snapshot. Pass swiglu_order='gate_up' or 'up_gate' explicitly."
        )
    entries: list[BindingEntry] = []
    seen: set[tuple[str, str, str]] = set()
    for key in keys:
        prefix, leaf, side = split_adapter_key(key)
        mapped_prefix = map_prefix(prefix)
        native_leaf = DIFFUSERS_TO_NATIVE[leaf]
        owner, action = NATIVE_BINDING[native_leaf]
        native_module = f"{mapped_prefix}.{owner}"
        # For qkv the manager looks up the *sub-suffix* name under the packed module.
        bound_module = native_module if action == "qkv_slice" else native_module
        if action == "qkv_slice":
            bound_module = f"{mapped_prefix}.{native_leaf}"
        slice_index = None
        if action == "qkv_slice":
            slice_index = {"attn.to_q": 0, "attn.to_k": 1, "attn.to_v": 2}[native_leaf]
        repack = "direct"
        if action == "qkv_slice":
            repack = "qkv_slice"
        elif action == "fc1_swiglu":
            repack = "fc1_swiglu"
        identity = (native_module, side, str(slice_index))
        if identity in seen:
            raise PikaBindingError(f"duplicate binding for {native_module} side {side}")
        seen.add(identity)
        entries.append(
            BindingEntry(
                adapter_key=key,
                native_module=native_module,
                bound_module=bound_module,
                leaf=native_leaf,
                side=side,
                repack=repack,
                slice_index=slice_index,
            )
        )
    if not entries:
        raise PikaBindingError("adapter declares no bindable tensors")
    a_entries = [e for e in entries if e.side == "a"]
    b_entries = [e for e in entries if e.side == "b"]
    a_keys = {(e.native_module, e.slice_index) for e in a_entries}
    b_keys = {(e.native_module, e.slice_index) for e in b_entries}
    if a_keys != b_keys:
        raise PikaBindingError(
            f"adapter has unmatched A/B coverage: A-only={sorted(a_keys - b_keys)} B-only={sorted(b_keys - a_keys)}"
        )
    return {
        "partition": spec.partition,
        "adapter_sha256": spec.sha256,
        "swiglu_order": spec.swiglu_order,
        "packed_modules_mapping": dict(DERIVED_PACKED_MODULES_MAPPING),
        "qkv_strategy": "independent A per q/k/v slice via manager sub-suffix resolution",
        "entries": [entry.as_dict() for entry in entries],
        "fc1_swiglu_entries": [e.adapter_key for e in entries if e.repack == "fc1_swiglu"],
        "notes": [
            "q/k/v stay as three independent A and B matrices; nothing is merged or replicated",
            "ff.net.0.proj B rows are reordered according to swiglu_order before handing to manager",
            "no Turbo/FlashGen filename, key_format or base_schedule gate is applied",
        ],
    }


def peft_helper_dict(spec: PikaAdapterSpec) -> dict[str, Any]:
    """The plain dict ``PEFTHelper.from_dict`` consumes. Torch-free by construction."""
    spec.validate()
    return {
        "r": int(spec.rank),
        "lora_alpha": int(spec.alpha),
        "target_modules": [leaf for leaf in ("to_q", "to_k", "to_v", "out_proj", "fc1", "fc2")],
    }


# ------------------------------------------------------- SwiGLU half reordering
def reorder_swiglu_half(rows: Any, order: str, ffn_hidden: int = FFN_HIDDEN_SIZE) -> Any:
    """Apply the Diffusers -> native SwiGLU half order to ``ff.net.0.proj`` B rows.

    Native stores ``[gate ; up]`` and computes ``silu(gate) * up``
    (``transformer_old.py:737``). If the Diffusers source stores the opposite
    order, the halves must be swapped; the inverse is its own swap.
    """
    if order not in SWIGLU_ORDERS:
        raise PikaBindingError(f"order must be one of {SWIGLU_ORDERS}, got {order!r}")
    shape = tuple(int(v) for v in getattr(rows, "shape", ()))
    if not shape or shape[0] != 2 * ffn_hidden:
        raise PikaBindingError(f"expected {2 * ffn_hidden} rows for fused fc1, got {shape}")
    if order == "gate_up":
        return rows
    if _is_torch_tensor(rows):
        return _torch_cat([rows[ffn_hidden:], rows[:ffn_hidden]], dim=0)
    try:
        import numpy as _np  # noqa: PLC0415
    except ImportError as error:  # pragma: no cover
        raise PikaBindingError("neither torch nor numpy is available to swap halves") from error
    array = _np.asarray(rows)
    return _np.concatenate([array[ffn_hidden:], array[:ffn_hidden]], axis=0)


def _is_torch_tensor(value: Any) -> bool:
    return type(value).__module__.split(".")[0] == "torch"


def _torch_cat(parts: Sequence[Any], dim: int) -> Any:
    import torch  # noqa: PLC0415

    return torch.cat(list(parts), dim=dim)


# ------------------------------------------------------- safetensors headers
def read_safetensors_header(path: str | Path) -> dict[str, Any]:
    """Parse a safetensors header with stdlib only (no torch, no data read)."""
    path = Path(path)
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise PikaBindingError(f"{path} is too short to be a safetensors file")
        (length,) = struct.unpack("<Q", prefix)
        if length <= 0 or length > 100 * 1024 * 1024:
            raise PikaBindingError(f"{path} declares an implausible header length {length}")
        raw = handle.read(length)
    if len(raw) != length:
        raise PikaBindingError(f"{path} header is truncated ({len(raw)}/{length} bytes)")
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PikaBindingError(f"{path} header is not valid JSON: {error}") from error
    metadata = header.pop("__metadata__", {}) or {}
    return {"tensors": header, "metadata": metadata, "path": str(path)}


def verify_header_against_spec(
    header: Mapping[str, Any], spec: PikaAdapterSpec
) -> dict[str, Any]:
    """Enforce rank/alpha/shape/target/key-format from the real tensors, not assumptions."""
    spec.validate()
    tensors = header.get("tensors") or {}
    metadata = header.get("metadata") or {}
    problems: list[dict[str, str]] = []

    key_format = metadata.get("key_format")
    if key_format is not None and key_format != spec.key_format:
        problems.append(
            {"item": "key_format", "expected": spec.key_format, "actual": str(key_format)}
        )
    declared_rank = metadata.get("rank", metadata.get("r"))
    if declared_rank is not None and int(declared_rank) != spec.rank:
        problems.append({"item": "metadata.rank", "expected": str(spec.rank), "actual": str(declared_rank)})
    declared_alpha = metadata.get("alpha", metadata.get("lora_alpha"))
    if declared_alpha is not None and int(declared_alpha) != spec.alpha:
        problems.append({"item": "metadata.alpha", "expected": str(spec.alpha), "actual": str(declared_alpha)})

    actual_leaves: set[str] = set()
    for key, info in tensors.items():
        try:
            prefix, leaf, side = split_adapter_key(key)
            map_prefix(prefix)
        except PikaBindingError as error:
            problems.append({"item": "key", "expected": "<known adapter target>", "actual": f"{key}: {error}"})
            continue
        actual_leaves.add(leaf)
        shape = tuple(int(v) for v in info.get("shape") or ())
        input_dim, output_dim = TARGET_DIMS[leaf]
        expected = (spec.rank, input_dim) if side == "a" else (output_dim, spec.rank)
        if shape != expected:
            problems.append(
                {"item": f"shape:{key}", "expected": str(expected), "actual": str(shape)}
            )
    actual_manifest_leaves = {DIFFUSERS_LEAF_TO_MANIFEST[leaf] for leaf in actual_leaves}
    missing = sorted(set(TARGET_MODULES) - actual_manifest_leaves)
    if missing:
        problems.append({"item": "target_modules", "expected": str(list(TARGET_MODULES)), "actual": f"missing {missing}"})
    return {
        "ok": not problems,
        "problems": problems,
        "tensor_count": len(tensors),
        "leaves_present": sorted(actual_leaves),
        "metadata": dict(metadata),
    }


def verify_adapter_file(path: str | Path, spec: PikaAdapterSpec) -> dict[str, Any]:
    """Full-artifact check: sha256, then header structure. No torch required."""
    spec.validate()
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    header = read_safetensors_header(path)
    report = verify_header_against_spec(header, spec)
    report["sha256_ok"] = actual == spec.expected_sha256
    report["sha256"] = actual
    report["expected_sha256"] = spec.expected_sha256
    report["ok"] = bool(report["ok"]) and report["sha256_ok"]
    return report


def read_adapter_tensors_cpu(path: str | Path) -> dict[str, Any]:
    """Guarded real-torch CPU reader; raises a clear error when torch is missing."""
    try:
        import torch  # noqa: PLC0415
        from safetensors.torch import load_file  # noqa: PLC0415
    except ImportError as error:  # pragma: no cover
        raise PikaBindingError(
            "the real-tensor reader needs torch + safetensors; this host cannot load weights. "
            "Header-only checks (read_safetensors_header / verify_adapter_file) still work."
        ) from error
    tensors = load_file(str(path), device="cpu")
    return {key: value for key, value in tensors.items() if torch.is_tensor(value)}


def apply_qkv_regroup(*_args: Any, **_kwargs: Any) -> Any:
    """Intentionally absent: q/k/v must stay independent under the dynamic manager."""
    raise PikaBindingError(
        "no qkv regrouping exists on this path. stacked_params_mapping makes qkv_proj a 3-slice "
        "layer whose A matrices are resolved per sub-suffix, so merging q/k/v would change the adapter."
    )


def deny_ref2va() -> None:
    """Explicit Ref2VA refusal with the reason and the target attribute it would need."""
    raise PikaBindingError(
        "Ref2VA denied until reviewed: it uses a different artifact "
        f"(sha256 {REF2VA_ADAPTER_SHA256}) against the {REF2VA_TARGET_ATTR} trunk with "
        "fp32_conditioning_v1. The source-only single-image probe does not verify a private native layout or bind a model."
    )


def binding_summary(spec: PikaAdapterSpec, keys: Iterable[str] | None = None) -> dict[str, Any]:
    """Everything a reviewer needs, without touching weights."""
    default_keys = [
        f"transformer_blocks.0.{MANIFEST_TO_DIFFUSERS_LEAF[leaf]}.lora_{side}.weight"
        for leaf in TARGET_MODULES
        for side in ("A", "B")
    ]
    plan = plan_binding(spec, list(keys) if keys is not None else default_keys)
    return {
        "spec": {
            "partition": spec.partition,
            "filename": spec.filename,
            "sha256": spec.sha256,
            "rank": spec.rank,
            "alpha": spec.alpha,
            "swiglu_order": spec.swiglu_order,
            "key_format": spec.key_format,
            "release_source": spec.release_source,
        },
        "peft_helper": peft_helper_dict(spec),
        "plan": plan,
    }


# ===========================================================================
# Real v322 header: the actual Pika FL2VA artifact's tensor census
# ===========================================================================
#: Metadata read from ``pika_fl2va_realheader_322.json`` (no weight payload).
REAL_HEADER_TENSOR_COUNT = 624
REAL_HEADER_MODULE_COUNT = 312
REAL_HEADER_DTYPE = "F32"
REAL_BASE_MODEL = "MiniMaxAI/MiniMax-H3"
REAL_BASE_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"
REAL_ALPHA = 128
REAL_SUFFIX = ".lora_{side}.default.weight"
REAL_BLOCKS = 50
REAL_REFINER_BLOCKS = 2

#: ``fasth3_old_322.py:174-185`` — the diffusers export is VALUE-first while the
#: native ``mlp.fc1`` is gate-first, so a delta/Adapters must be swapped. This is
#: the pinned answer, not an assumption: ``_BLOCK_TARGETS["ff.net.0.proj"] =
#: ("mlp.fc1", _SWAP_HALVES)``.
REAL_SWIGLU_ORDER = "up_gate"

#: Verbatim from ``lightx2v/runtime_overlay/overlay.py`` (deployed code path).
WEIGHTS_MAPPER_SUBSTR = {
    "token_refiner.refiner_blocks.": "token_refiner.blocks.",
    "transformer_blocks.": "blocks.",
    "norm_out.linear.": "final_layer.adaln_proj.linear.",
    ".attn.to_out.0.": ".attn.out_proj.",
    ".ff.net.0.proj.": ".mlp.fc1.",
    ".ff.net.2.": ".mlp.fc2.",
    ".lora_A.default.": ".lora_A.",
    ".lora_B.default.": ".lora_B.",
}

#: Numeric candidate: the 910A stack runs FP16 matrices, the artifact ships F32.
FP16_CANDIDATE = "float16"
DTYPE_CANDIDATES = {"float32": "float32", "float16": "float16"}


def derive_rank(header: Mapping[str, Any]) -> int:
    """Derive the LoRA rank from the real A-matrix shapes (no metadata declares it)."""
    tensors = _header_tensors(header)
    ranks: set[int] = set()
    for key, info in tensors.items():
        if ".lora_A." not in key:
            continue
        shape = tuple(int(v) for v in info.get("shape") or ())
        if len(shape) != 2:
            raise PikaBindingError(f"{key} lora_A must be 2-D, got {shape}")
        ranks.add(shape[0])
    if len(ranks) != 1:
        raise PikaBindingError(f"lora_A shapes disagree on rank: {sorted(ranks)}")
    return ranks.pop()


def _header_tensors(header: Mapping[str, Any]) -> Mapping[str, Any]:
    tensors = header.get("tensors")
    if tensors is None:
        tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    return tensors


def _header_metadata(header: Mapping[str, Any]) -> Mapping[str, Any]:
    return header.get("metadata") or header.get("__metadata__") or {}


def spec_from_real_header(
    header: Mapping[str, Any],
    *,
    filename: str = "fl2va/adapter.safetensors",
    sha256: str = FL2VA_ADAPTER_SHA256,
    partition: str = "fl2va",
    enforce_release_sha: bool = False,
    full_census: bool = True,
) -> PikaAdapterSpec:
    """Build the spec from the REAL header: derived rank, publisher alpha, pinned base."""
    report = validate_real_header(header, full_census=full_census)
    if not report["ok"]:
        raise PikaBindingError(f"real header does not satisfy the pinned contract: {report['problems']}")
    spec = PikaAdapterSpec(
        partition=partition,
        filename=filename,
        sha256=sha256,
        rank=report["rank"],
        alpha=REAL_ALPHA,
        key_format="diffusers-peft",
        swiglu_order=REAL_SWIGLU_ORDER,
        enforce_release_sha=enforce_release_sha,
    )
    spec.validate()
    return spec


def validate_real_header(header: Mapping[str, Any], *, full_census: bool = True) -> dict[str, Any]:
    """Structural check of the real artifact header against the pinned facts.

    ``full_census=False`` keeps every shape/dtype/metadata rule but skips the
    624-tensor / 52-modules-per-target census, so a small header can exercise the
    same contract in tests.
    """
    tensors = _header_tensors(header)
    metadata = _header_metadata(header)
    problems: list[dict[str, str]] = []

    if full_census and len(tensors) != REAL_HEADER_TENSOR_COUNT:
        problems.append({"item": "tensor_count", "expected": str(REAL_HEADER_TENSOR_COUNT), "actual": str(len(tensors))})
    dtypes = {info.get("dtype") for info in tensors.values()}
    if dtypes != {REAL_HEADER_DTYPE}:
        problems.append({"item": "dtype", "expected": REAL_HEADER_DTYPE, "actual": str(sorted(dtypes))})
    if metadata.get("base_model") != REAL_BASE_MODEL:
        problems.append({"item": "base_model", "expected": REAL_BASE_MODEL, "actual": str(metadata.get("base_model"))})
    if metadata.get("base_revision") != REAL_BASE_REVISION:
        problems.append(
            {"item": "base_revision", "expected": REAL_BASE_REVISION, "actual": str(metadata.get("base_revision"))}
        )
    for forbidden in ("rank", "r", "lora_alpha", "alpha", "key_format"):
        if forbidden in metadata:
            problems.append(
                {"item": f"metadata.{forbidden}", "expected": "<absent>", "actual": str(metadata[forbidden])}
            )

    modules: dict[str, dict[str, str]] = {}
    try:
        rank = derive_rank(header)
    except PikaBindingError as error:
        problems.append({"item": "rank", "expected": "single derived rank", "actual": str(error)})
        rank = -1
    for key, info in tensors.items():
        try:
            prefix, leaf, side = split_adapter_key(key)
            mapped_prefix = map_prefix(prefix)
        except PikaBindingError as error:
            problems.append({"item": "key", "expected": "<known adapter target>", "actual": f"{key}: {error}"})
            continue
        if ".default.weight" not in key:
            problems.append({"item": "key_suffix", "expected": ".lora_X.default.weight", "actual": key})
        shape = tuple(int(v) for v in info.get("shape") or ())
        input_dim, output_dim = TARGET_DIMS[leaf]
        expected = (rank, input_dim) if side == "a" else (output_dim, rank)
        if shape != expected:
            problems.append({"item": f"shape:{key}", "expected": str(expected), "actual": str(shape)})
        modules.setdefault(f"{mapped_prefix}.{leaf}", {})

    counts: dict[str, int] = {}
    for key in tensors:
        try:
            _, leaf, side = split_adapter_key(key)
        except PikaBindingError:
            continue
        if side == "a":
            counts[leaf] = counts.get(leaf, 0) + 1
    expected_per_target = REAL_BLOCKS + REAL_REFINER_BLOCKS
    for leaf in DIFFUSERS_TO_NATIVE:
        if full_census and counts.get(leaf, 0) != expected_per_target:
            problems.append(
                {"item": f"count:{leaf}", "expected": str(expected_per_target), "actual": str(counts.get(leaf, 0))}
            )
    return {
        "ok": not problems,
        "problems": problems,
        "rank": rank,
        "tensor_count": len(tensors),
        "module_count": len(modules),
        "alpha": REAL_ALPHA,
        "swiglu_order": REAL_SWIGLU_ORDER,
        "base_revision": metadata.get("base_revision"),
    }


def native_key(adapter_key: str) -> str:
    """Apply the deployed WeightsMapper substitution set to one tensor name."""
    name = adapter_key
    for source, target in WEIGHTS_MAPPER_SUBSTR.items():
        name = name.replace(source, target)
    return name


# ------------------------------------------------------- executable conversion
@dataclass
class ManagerBundle:
    """Manager-ready objects, built exactly as ``runtime_overlay/overlay.py`` does."""

    spec: "PikaAdapterSpec"
    peft_helper_dict: dict[str, Any]
    weights_mapper_substr: dict[str, str]
    dtype: str
    loras: dict[str, Any]                 # native module name -> LoRA weights object
    fc1_packed: dict[str, Any]            # native fc1 modules -> PackedLoRALayerWeights
    qkv_independent: dict[str, Any]       # q/k/v modules -> LoRALayerWeights (one each)
    converted_tensor_names: dict[str, str]

    def summary(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "rank": self.spec.rank,
            "alpha": self.spec.alpha,
            "swiglu_order": self.spec.swiglu_order,
            "lora_count": len(self.loras),
            "fc1_packed_count": len(self.fc1_packed),
            "qkv_independent_count": len(self.qkv_independent),
            "peft_helper": self.peft_helper_dict,
            "weights_mapper_substr": self.weights_mapper_substr,
        }


def convert_tensor(leaf: str, side: str, tensor: Any, *, order: str = REAL_SWIGLU_ORDER) -> Any:
    """Convert one adapter tensor to native layout. The only real numeric change."""
    if leaf == "ff.net.0.proj" and side == "b":
        # value-first (diffusers) -> gate-first (native). A is untouched.
        return reorder_swiglu_half(tensor, order)
    return tensor


def build_manager_ready(
    library: Any,
    header: Mapping[str, Any],
    load_tensor: Any,
    *,
    dtype: str = FP16_CANDIDATE,
    spec: "PikaAdapterSpec | None" = None,
    verify: bool = True,
) -> ManagerBundle:
    """Build real manager objects from the artifact.

    ``library`` is the imported Omni LoRA module (``LoRALayerWeights``,
    ``PackedLoRALayerWeights``) or a stub exposing the same constructors.
    ``load_tensor(adapter_key)`` returns the F32 tensor. Fail-closed at every step.
    """
    if dtype not in DTYPE_CANDIDATES:
        raise PikaBindingError(f"dtype candidate must be one of {sorted(DTYPE_CANDIDATES)}, got {dtype!r}")
    spec = spec or spec_from_real_header(header, full_census=False)
    if verify:
        report = validate_real_header(header, full_census=False)
        if not report["ok"]:
            raise PikaBindingError(f"refusing to convert an invalid header: {report['problems']}")

    converted: dict[str, str] = {}
    loras: dict[str, Any] = {}
    fc1: dict[str, Any] = {}
    qkv: dict[str, Any] = {}
    pairs: dict[str, dict[str, Any]] = {}

    for adapter_key in _header_tensors(header):
        prefix, leaf, side = split_adapter_key(adapter_key)
        native_module = PIKA_NATIVE_MODULE[leaf].format(prefix=map_prefix(prefix))
        bound = native_module
        tensor = load_tensor(adapter_key)
        tensor = convert_tensor(leaf, side, tensor)
        pairs.setdefault(bound, {})[side] = (leaf, tensor, native_key(adapter_key))
        converted[adapter_key] = native_key(adapter_key)

    for bound, sides in pairs.items():
        if set(sides) != {"a", "b"}:
            raise PikaBindingError(f"module {bound} is missing its lora_{ {'a','b'} - set(sides) } matrix")
        leaf = sides["a"][0]
        a = sides["a"][1]
        b = sides["b"][1]
        alpha = int(spec.alpha)
        rank = int(spec.rank)
        scaling = alpha / rank
        if leaf == "ff.net.0.proj":
            gate_b, up_b = _split_halves(b)
            packed = library.PackedLoRALayerWeights(
                module_name=bound,
                rank=rank,
                lora_alphas=[alpha, alpha],
                lora_a=[a, a],
                lora_b=[gate_b, up_b],
                scaling=[scaling, scaling],
            )
            fc1[bound] = packed
            loras[bound] = packed
            continue
        weights = library.LoRALayerWeights(
            module_name=bound,
            rank=rank,
            lora_alpha=alpha,
            lora_a=a,
            lora_b=b,
            scaling=scaling,
        )
        loras[bound] = weights
        if leaf in ("attn.to_q", "attn.to_k", "attn.to_v"):
            qkv[bound] = weights       # three separate objects, never merged
    return ManagerBundle(
        spec=spec,
        peft_helper_dict=peft_helper_dict(spec),
        weights_mapper_substr=dict(WEIGHTS_MAPPER_SUBSTR),
        dtype=dtype,
        loras=loras,
        fc1_packed=fc1,
        qkv_independent=qkv,
        converted_tensor_names=converted,
    )


#: adapter leaf -> native module template (``prefix`` is already native-mapped)
PIKA_NATIVE_MODULE = {
    "attn.to_q": "{prefix}.attn.to_q",
    "attn.to_k": "{prefix}.attn.to_k",
    "attn.to_v": "{prefix}.attn.to_v",
    "attn.to_out.0": "{prefix}.attn.out_proj",
    "ff.net.0.proj": "{prefix}.mlp.fc1",
    "ff.net.2": "{prefix}.mlp.fc2",
}


def _split_halves(tensor: Any) -> tuple[Any, Any]:
    shape = tuple(int(v) for v in getattr(tensor, "shape", ()))
    if not shape or shape[0] % 2:
        raise PikaBindingError(f"fused gate/up matrix must split evenly, got {shape}")
    half = shape[0] // 2
    if _is_torch_tensor(tensor):
        gate, up = tensor[:half], tensor[half:]
        return gate.contiguous(), up.contiguous()
    try:
        import numpy as _np  # noqa: PLC0415
    except ImportError as error:  # pragma: no cover
        raise PikaBindingError("neither torch nor numpy is available to split halves") from error
    array = _np.asarray(tensor)
    return _np.ascontiguousarray(array[:half]), _np.ascontiguousarray(array[half:])


def conversion_receipt(header: Mapping[str, Any], *, load_tensor: Any = None) -> dict[str, Any]:
    """Executable conversion result over the real header (no weights required).

    With ``load_tensor=None`` this reports the full name/shape/role conversion and
    the fc1 pack shape plan; with a loader it additionally returns attached objects.
    """
    report = validate_real_header(header)
    spec = spec_from_real_header(header)
    tensors = _header_tensors(header)
    entries = []
    per_target: dict[str, int] = {}
    for adapter_key in sorted(tensors):
        prefix, leaf, side = split_adapter_key(adapter_key)
        per_target[leaf] = per_target.get(leaf, 0) + (1 if side == "a" else 0)
        entries.append(
            {
                "adapter_key": adapter_key,
                "native_key": native_key(adapter_key),
                "native_module": PIKA_NATIVE_MODULE[leaf].format(prefix=map_prefix(prefix)),
                "leaf": leaf,
                "side": side,
                "repack": "swap_halves" if (leaf == "ff.net.0.proj" and side == "b") else "direct",
            }
        )
    fc1_modules = sorted(
        {
            PIKA_NATIVE_MODULE["ff.net.0.proj"].format(prefix=map_prefix(split_adapter_key(k)[0]))
            for k in tensors
            if split_adapter_key(k)[1] == "ff.net.0.proj"
        }
    )
    return {
        "header_ok": report["ok"],
        "problems": report["problems"],
        "rank": report["rank"],
        "alpha": REAL_ALPHA,
        "dtype_source": REAL_HEADER_DTYPE,
        "dtype_candidate": FP16_CANDIDATE,
        "swiglu_order": REAL_SWIGLU_ORDER,
        "base_revision": REAL_BASE_REVISION,
        "tensor_count": len(tensors),
        "module_count": len(tensors) // 2,
        "per_target_module_counts": per_target,
        "fc1_modules": fc1_modules,
        "fc1_pack": {
            "slices": ["gate", "value"],
            "rows_per_slice": FFN_HIDDEN_SIZE,
            "lora_a": "same A replicated to both slices (diffusers has one fused A)",
        },
        "entries": entries,
    }


if __name__ == "__main__":
    import sys as _sys

    if len(_sys.argv) > 1:
        # Executable conversion over a real safetensors header:
        #   python3 pika_peft_dynamic.py pika_fl2va_realheader_322.json
        _header = json.loads(Path(_sys.argv[1]).read_text(encoding="utf-8"))
        _receipt = conversion_receipt(_header)
        _out = {key: value for key, value in _receipt.items() if key != "entries"}
        _out["entries"] = [
            {"adapter_key": e["adapter_key"], "native_key": e["native_key"],
             "native_module": e["native_module"], "repack": e["repack"]}
            for e in _receipt["entries"]
        ]
        print(json.dumps(_out, indent=2))
    else:
        print(json.dumps(binding_summary(fl2va_spec(swiglu_order=REAL_SWIGLU_ORDER)), indent=2))
