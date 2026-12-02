#!/usr/bin/env python3
"""CPU-only FastH3 V2 native VSA provider adapter: Omni NPU ABI -> bounded engine.

Why this module exists
----------------------
The pinned vLLM-Omni release routes MiniMax-H3 attention through the
``FASTVIDEO_VSA`` backend and the H3-specific implementation
``MiniMaxH3VSAImpl``.  On HPU/GPU the H3 subclass implements the learned V2
sparse+gated operator in ``forward_cuda``.  On NPU it inherits
``FastVideoVSAImpl.forward_npu``, whose entire body is::

    return self.sdpa_fallback.forward_npu(query, key, value, attn_metadata)

i.e. **plain dense SDPA that also ignores the learned compression gate**.  The
lane already records this as ``upstream_contract.VSA_910A_BLOCKER``.  This module
is the missing NPU entry point: an ABI-compatible adapter that takes exactly the
arguments the vendored method takes and routes the one attention call to the
prior D128 bounded strategies in ``vsa_910a_stream_candidate`` (bounded selected
KV gather / FP32 streaming softmax + the pinned all-block learned gate), or
refuses.  It never calls dense attention and never has a dense path to fall back
to.

What is stageable here, and what is not
---------------------------------------
* Stageable contract kept verbatim from the vendored source: the
  ``FastVideoVSAImpl.__init__`` argument surface and the
  ``FastVideoVSAImpl.forward_npu(query, key, value, attn_metadata=None)``
  signature, plus the metadata keys the H3 subclass reads
  (``vsa_h3_prefix_segments``, ``vsa_h3_sparsity``, ``vsa_h3_tile_size``,
  ``vsa_h3_ref_policy``, ``vsa_h3_ref_keep_rate``, ``gate_compress``,
  ``packed_padding``, ``video_layout``).  :class:`NpuVsaProviderMixin` is meant to
  be mixed into the real ``MiniMaxH3VSAImpl`` in the production worktree, so the
  CUDA/XPU paths and every other method stay upstream.
* Not stageable here: this module never imports vLLM/torch at import time, never
  writes or patches the production tree, never launches a runtime, and makes no
  latency or true-compatibility claim.  The lead owns the stage.
* Geometry legality is explicit.  :data:`LEGAL_PRODUCTION_PROFILE` is the exact
  released V2 profile (tile64 ``(4,4,4)`` blocks, sparsity 0.8, learned gate,
  head dim 128, MHA, fp16, single packed document).  :data:`UNSUPPORTED` lists
  everything else with a reason; :func:`prepare_npu_attention` collects **all**
  applicable refusals and raises :class:`NpuVsaRefusal` instead of degrading.

Data flow of one staged attention call
--------------------------------------
``MiniMaxH3VSAImpl.forward_npu`` (patched with this mixin)
  -> :func:`prepare_npu_attention` (pure python, CPU-testable)
     - duck-typed metadata -> prefix segments, target latent grid, target start
     - exact shipped geometry checks -> :class:`PreparedNpuAttention`
       (bounds via ``vsa_910a_stream_candidate.build_tile64_layout`` +
       ``plan_stream``, explicit ``vsa_temp_budget_bytes``)
  -> ``vsa_910a_stream_candidate.stream_vsa_forward(q, k, v, gate, layout, plan)``
  -> packed-padding restore (zeros on the structural pad rows)
  -> receipt on ``self.last_npu_vsa_receipt``

Nothing here is executed on a device: this workspace has no torch/torch_npu.
"""

from __future__ import annotations

import math
import types as _types
from dataclasses import dataclass, field
from typing import Any, Final, Mapping, Sequence

# ---------------------------------------------------------------------------
# Provenance (must stay equal to the lane pins; the tests assert it)
# ---------------------------------------------------------------------------

PINNED_VLLM_OMNI_REPO: Final = "vllm-project/vllm-omni"
PINNED_VLLM_OMNI_COMMIT: Final = "8656334235dcd1c034dc61443fbcf6e3c4550ce3"
PINNED_OPERATOR_GIT_BLOB: Final = "1c1af46a829f5fceefa0db8b60f85d0487134b3c"
PINNED_V2_MODEL_ID: Final = "FastVideo/FastVideo-FastH3-8-Step-V2"
PINNED_V2_REVISION: Final = "3da2ddfe1954d9cda4c05b643dc0f26007a655c5"
PINNED_FASTVIDEO_KERNEL_VERSION: Final = "0.3.4"

#: Vendor sources this adapter's ABI is transcribed from (all committed here).
VENDORED_BACKEND: Final = (
    "artifacts/deploy/variants/fastvideo/upstream_vllm_omni/vllm_omni/"
    "diffusion/attention/backends/fastvideo_vsa.py")
VENDORED_H3_IMPL: Final = (
    "artifacts/deploy/variants/fastvideo/upstream_vllm_omni/vllm_omni/"
    "diffusion/models/minimax_h3/attention/fastvideo_h3.py")
VENDORED_H3_BLOCKS: Final = (
    "artifacts/deploy/variants/fastvideo/upstream_vllm_omni/vllm_omni/"
    "diffusion/models/minimax_h3/minimax_h3_blocks.py")

#: Exact anchors (1-based lines in the pinned vendored files).
ANCHOR_BASE_FORWARD_NPU: Final = 433          # def forward_npu( ... dense SDPA
ANCHOR_BASE_SDPA_NPU_CALL: Final = 440        # return self.sdpa_fallback.forward_npu(...)
ANCHOR_H3_IMPL_CLASS: Final = 152             # class MiniMaxH3VSAImpl(FastVideoVSAImpl)
ANCHOR_H3_FORWARD_CUDA: Final = 271           # def forward_cuda (H3-only; no forward_npu)
ANCHOR_H3_IMPL_OVERRIDES: Final = 274         # impl_overrides={"FASTVIDEO_VSA": ...}
ANCHOR_H3_GATE_PROJECTION: Final = 253        # self.to_gate_compress
ANCHOR_H3_GATE_METADATA: Final = 445          # extra["gate_compress"]
ANCHOR_H3_PREFIX_METADATA: Final = 447        # extra["vsa_h3_prefix_segments"]

#: The released V2 serving backend/tile/sparsity/gate facts.
RELEASED_SERVING_BACKEND: Final = "FASTVIDEO_VSA"
RELEASED_CHECKPOINT_BACKEND: Final = "VIDEO_SPARSE_ATTN_H3"
RELEASED_VSA_SPARSITY: Final = 0.8
RELEASED_VSA_TILE_SIZE: Final = 64
RELEASED_BLOCK_SHAPE: Final = (4, 4, 4)
RELEASED_HEAD_DIM: Final = 128
RELEASED_RATE: Final = 1.0 - RELEASED_VSA_SPARSITY

#: Bounded strategies this adapter routes to (R323/R324 D128 engine).
ENGINE_MODULE: Final = "vsa_910a_stream_candidate"
ENGINE_FUNCTIONS: Final = ("build_tile64_layout", "plan_stream", "stream_vsa_forward")

DEFAULT_TEMP_BUDGET_BYTES: Final = 64 << 20
ENGINE_BUDGET_FLOOR_BYTES: Final = 1 << 20
ENGINE_BUDGET_CAP_BYTES: Final = 1 << 30
MIN_PACKED_ROWS: Final = 2 * 64               # min_seq_len semantics of tile64
MAX_HEADS: Final = 256


class NpuVsaError(RuntimeError):
    """Base class for adapter refusals and stage-contract violations."""


class NpuVsaUnavailable(RuntimeError):
    """torch/torch_npu or the bounded engine is unavailable, so no call can run."""


class NpuVsaRefusal(NpuVsaError):
    """The attention request is outside the legal released geometry."""

    def __init__(self, refusals: Sequence[Mapping[str, str]]):
        self.refusals = tuple(dict(item) for item in refusals)
        codes = ", ".join(item["code"] for item in self.refusals)
        super().__init__(
            f"refusing the NPU attention call ({codes}); the adapter has no "
            "dense fallback and does not approximate an unsupported geometry")
        for item in self.refusals:
            if not str(item.get("reason", "")).strip():
                raise ValueError(f"refusal {item.get('code')!r} has no reason")

    def receipt(self) -> list[dict[str, str]]:
        return [dict(item) for item in self.refusals]


# ---------------------------------------------------------------------------
# Duck-typed tensor descriptors (pure python: usable with no torch installed)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorSpec:
    """Shape/dtype/device of one attention input, without importing torch."""

    shape: tuple[int, ...]
    dtype: str
    device: str
    contiguous: bool = True

    @classmethod
    def from_tensor(cls, tensor: Any, name: str = "tensor") -> "TensorSpec":
        if tensor is None:
            raise NpuVsaUnavailable(f"{name} is None")
        try:
            shape = tuple(int(dim) for dim in tensor.shape)
        except Exception as exc:  # noqa: BLE001 - non-tensor supplied
            raise NpuVsaUnavailable(f"{name} is not a tensor-like object: {exc}") from exc
        dtype = str(getattr(tensor, "dtype", "unknown"))
        device = str(getattr(tensor, "device", "unknown"))
        contiguous = bool(getattr(tensor, "is_contiguous", lambda: True)())
        return cls(shape=shape, dtype=dtype, device=device, contiguous=contiguous)

    def receipt(self) -> dict[str, object]:
        return {"shape": list(self.shape), "dtype": self.dtype,
                "device": self.device, "contiguous": self.contiguous}


def _dtype_name(dtype: Any) -> str:
    """Normalize ``torch.float16``/``float16`` to the bare dtype name."""
    text = str(dtype).strip().lower()
    return text.rsplit(".", 1)[-1] if text else ""


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


#: Device labels.  The adapter's NPU entry may also be exercised on CPU for
#: staging parity, but that run is labelled a simulation and never claimed as an
#: NPU execution.
NPU_DEVICE_TYPES: Final = ("npu", "privateuseone")
CPU_SIMULATION_DEVICE_TYPES: Final = ("cpu",)
UNSUPPORTED_DEVICE_TYPES: Final = ("cuda", "xpu", "mps", "meta")


def _device_type(device: Any) -> str:
    text = str(device).strip().lower()
    return text.split(":", 1)[0]


def dispatch_label(device: Any) -> str:
    """Classify a device for the NPU entry: ``npu`` / ``cpu-simulation`` / etc.

    ``cpu-simulation`` is an explicitly non-NPU label: a staging/parity run on CPU
    tensors through ``forward_npu`` is allowed, but it must never be reported as
    an NPU execution.
    """
    kind = _device_type(device)
    if kind in NPU_DEVICE_TYPES:
        return "npu"
    if kind in CPU_SIMULATION_DEVICE_TYPES:
        return "cpu-simulation"
    if kind in UNSUPPORTED_DEVICE_TYPES:
        return "unsupported-device"
    return "unknown-device"


def check_dispatch_device(device: Any) -> str:
    """Return the dispatch label or refuse a device the NPU entry must not fake."""
    label = dispatch_label(device)
    if label in ("npu", "cpu-simulation"):
        return label
    raise NpuVsaRefusal([{
        "code": "device_path",
        "reason": (f"device {device!r} resolves to {label!r}; the NPU entry only "
                   "runs on npu/privateuseone tensors, or on cpu as a labelled "
                   "cpu-simulation for staging parity. It does not pretend to be a "
                   "CUDA/XPU/MPS attention provider"),
    }])


# ---------------------------------------------------------------------------
# Duck-typed AttentionMetadata access (the metadata types are not vendored)
# ---------------------------------------------------------------------------

_TARGET_ROLE: Final = "target"


def _extra(attn_metadata: Any) -> Mapping[str, Any]:
    extra = getattr(attn_metadata, "extra", None)
    return extra if isinstance(extra, Mapping) else {}


def _span_field(span: Any, name: str) -> Any:
    if isinstance(span, Mapping):
        return span.get(name)
    return getattr(span, name, None)


def _target_span(attn_metadata: Any) -> Any | None:
    video_layout = getattr(attn_metadata, "video_layout", None)
    spans = getattr(video_layout, "video_spans", None) if video_layout is not None else None
    if not isinstance(spans, (list, tuple)):
        return None
    for span in reversed(spans):
        if _span_field(span, "role") == _TARGET_ROLE:
            return span
    return None


def _layout_from_metadata(attn_metadata: Any) -> tuple[tuple[int, ...], tuple[int, int, int], int] | None:
    """Mirror of the vendored ``_get_h3_layout`` (prefix, video grid, start)."""
    if attn_metadata is None or getattr(attn_metadata, "video_layout", None) is None:
        return None
    prefix = _extra(attn_metadata).get("vsa_h3_prefix_segments")
    if not isinstance(prefix, (tuple, list)):
        return None
    target = _target_span(attn_metadata)
    if target is None:
        return None
    grid = _span_field(target, "latent_grid")
    start = _span_field(target, "start")
    try:
        prefix_segments = tuple(int(value) for value in prefix if int(value) > 0)
        if len(prefix_segments) != len(prefix):
            raise ValueError("non-positive prefix segment")
        video_shape = tuple(int(value) for value in grid)
        target_start = int(start)
    except (TypeError, ValueError):
        return None
    if len(video_shape) != 3:
        return None
    return prefix_segments, video_shape, target_start  # type: ignore[return-value]


def _gate_from_metadata(attn_metadata: Any) -> Any | None:
    gate = _extra(attn_metadata).get("gate_compress")
    return gate


def _packed_padding(attn_metadata: Any) -> tuple[int, int] | None:
    packed = getattr(attn_metadata, "packed_padding", None)
    if packed is None:
        return None
    try:
        return int(getattr(packed, "q_length")), int(getattr(packed, "kv_length"))
    except (AttributeError, TypeError, ValueError):
        return None


def _parallel_split_reason(extra: Mapping[str, Any]) -> str | None:
    """Reject row/sequence-sharded parallel layouts this single-call engine cannot eat."""
    if extra.get("sp_active") is True:
        return "sequence-parallel forward context is active"
    for key in ("sequence_parallel", "sequence_parallel_active",
                "ulysses_sequence_shard", "ring_sequence_shard",
                "vsa_h3_parallel_sequence_shard"):
        if extra.get(key) is True:
            return f"metadata marks sequence-sharded parallel layout ({key})"
    ring = extra.get("ring_degree")
    if ring is not None and int(ring) > 1:
        return f"ring_degree={ring} shards the sequence across ranks"
    request_count = extra.get("num_requests")
    if request_count is not None and int(request_count) != 1:
        return (f"num_requests={request_count}; the engine serves one packed "
                "document")
    return None


# ---------------------------------------------------------------------------
# Provider configuration transcribed from the vendored __init__ ABI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProviderConfig:
    """Effective configuration for one provider instance."""

    num_heads: int
    head_size: int
    softmax_scale: float
    causal: bool = False
    num_kv_heads: int | None = None
    provider: str = "auto"
    precision: str = "bf16"
    temp_budget_bytes: int = DEFAULT_TEMP_BUDGET_BYTES
    require_learned_gate: bool = True
    allow_bfloat16: bool = False

    @property
    def effective_provider(self) -> str:
        return "fastvideo" if self.provider == "auto" else self.provider

    @property
    def effective_kv_heads(self) -> int:
        return self.num_heads if self.num_kv_heads is None else self.num_kv_heads

    def receipt(self) -> dict[str, object]:
        return {
            "num_heads": self.num_heads,
            "head_size": self.head_size,
            "softmax_scale": self.softmax_scale,
            "causal": self.causal,
            "num_kv_heads": self.effective_kv_heads,
            "provider": self.effective_provider,
            "precision_label": self.precision,
            "temp_budget_bytes": self.temp_budget_bytes,
            "require_learned_gate": self.require_learned_gate,
            "allow_bfloat16": self.allow_bfloat16,
        }


def provider_config_from_object(provider: Any) -> ProviderConfig:
    """Read the config the vendored ``AttentionImpl`` base would have stored."""
    required = ("num_heads", "head_size", "softmax_scale")
    missing = [name for name in required if not hasattr(provider, name)]
    if missing:
        raise NpuVsaUnavailable(
            "provider instance lacks the vendored AttentionImpl attributes "
            f"{missing}; mix this adapter into FastVideoVSAImpl/MiniMaxH3VSAImpl")
    num_heads = int(provider.num_heads)
    head_size = int(provider.head_size)
    num_kv_heads = getattr(provider, "num_kv_heads", num_heads)
    return ProviderConfig(
        num_heads=num_heads,
        head_size=head_size,
        softmax_scale=float(provider.softmax_scale),
        causal=bool(getattr(provider, "causal", False)),
        num_kv_heads=int(num_kv_heads),
        provider=str(getattr(provider, "provider", "auto")),
        precision=str(getattr(provider, "precision", "bf16")),
        temp_budget_bytes=int(getattr(provider, "vsa_temp_budget_bytes",
                                      DEFAULT_TEMP_BUDGET_BYTES)),
        require_learned_gate=bool(getattr(provider, "vsa_require_learned_gate", True)),
        allow_bfloat16=bool(getattr(provider, "vsa_allow_bfloat16", False)),
    )


# ---------------------------------------------------------------------------
# Legal released profile vs unsupported surface
# ---------------------------------------------------------------------------

LEGAL_PRODUCTION_PROFILE: Final[dict[str, object]] = {
    "release": {"model_id": PINNED_V2_MODEL_ID, "revision": PINNED_V2_REVISION,
                "checkpoint_attention_backend": RELEASED_CHECKPOINT_BACKEND,
                "serving_backend": RELEASED_SERVING_BACKEND},
    "attention": {
        "family": "learned V2 sparse attention + compression gate (tile64)",
        "block_shape": list(RELEASED_BLOCK_SHAPE),
        "block_elements": 64,
        "tile_size": RELEASED_VSA_TILE_SIZE,
        "sparsity": RELEASED_VSA_SPARSITY,
        "keep_rate": RELEASED_RATE,
        "topk": "ceil((1-sparsity) * video_blocks) clamped to [1, video_blocks]",
        "routing": "dense prefix query/key blocks + per-target top-k video cubes",
    },
    "tensors": {
        "dtype": "float16 (910A has no native BF16 compute; the staged lane is FP16)",
        "layout": "BSND packed [1, packed_rows, heads_local, 128]",
        "batch": 1,
        "head_dim": RELEASED_HEAD_DIM,
        "gqa": False,
        "causal": False,
        "attention_mask": None,
        "full_attn_spans": None,
        "batch_packed_documents": 1,
    },
    "geometry": {
        "rows": "prefix_len + prod(target.latent_grid)",
        "prefix": "metadata vsa_h3_prefix_segments: positive ints, 64-row chunks, sum == target.start",
        "target": "last video span with role='target': latent_grid=(t,h,w), start=prefix_len",
        "resolved_by": "vsa_910a_stream_candidate.build_tile64_layout (same math as "
                       "vendored _get_h3_tile_metadata)",
    },
    "parallel": {
        "accepted": "post-dispatch per-rank call: full packed sequence rows, rank-local head "
                    "shard (the shape the R76 [FA910A] log shows: N=41792, H=7, D=128)",
        "rejected": "sequence/ring-sharded rows, SP-active context, multi-document packs",
    },
    "gate": {
        "source": "metadata extra['gate_compress'] from the to_gate_compress projection",
        "required": True,
        "shape": "[1, S_gate >= rows, heads_local, 128]; residual applied in output dtype",
        "note": "the adapter never substitutes a zero gate for a missing V2 gate",
    },
    "budget": {
        "argument": "backend_kwargs['vsa_temp_budget_bytes'] (default 64 MiB)",
        "floor_bytes": ENGINE_BUDGET_FLOOR_BYTES,
        "cap_bytes": ENGINE_BUDGET_CAP_BYTES,
        "engine": f"{ENGINE_MODULE}: bounded selected KV gather / FP32 streaming softmax",
    },
}

#: Every unsupported surface, with the reason and the fail-closed code.
UNSUPPORTED: Final[dict[str, str]] = {
    "tile128_p2": "tile_size=128 requires the P2 multi-region layout "
                  "(_get_h3_multiregion_tile_metadata); the bounded tile64 engine "
                  "does not implement it",
    "unsupported_tile": "the released V2 operator is tile64 with (4,4,4) blocks; "
                        "other tile sizes are a different operator",
    "non_release_sparsity": "the released V2 profile pins vsa_h3_sparsity=0.8; "
                            "topk-only or other sparsity layouts are a different "
                            "checkpoint contract",
    "ref_policy": "vsa_h3_ref_policy is only meaningful for the unsupported P2 "
                  "multi-region layout",
    "ref_keep_rate": "the released V2 profile has vsa_h3_ref_keep_rate=None",
    "unsupported_head_dim": "the staged D128 engine only covers head_dim=128",
    "unsupported_dtype": "910A has no native BF16 compute and the staged lane is FP16; "
                         "BF16 tensors are refused rather than silently downcast",
    "gqa": "GQA/MQA is not part of the released H3 attention (num_kv_heads==num_heads)",
    "causal": "causal attention is not the H3 operator",
    "attention_mask": "the packed H3 contract is mask-free; an explicit mask means the "
                      "caller is in a different attention mode",
    "full_attn_spans": "piecewise/full attention spans are not the V2 VSA operator",
    "batch": "the engine serves one packed document (batch=1)",
    "packed_qkv_mismatch": "packed q_length must equal kv_length for the sparse operator",
    "packed_prefix_mismatch": "the valid packed prefix must equal the layout row count",
    "shape_mismatch": "tensors must be self-attention [1, rows, heads, 128] with Sq==Skv",
    "missing_layout": "vsa_h3_prefix_segments and a target video span are required; a "
                      "gateless/layout-less call is the dense path this adapter replaces",
    "prefix_sum_mismatch": "prefix segments must sum to target.start",
    "gate_missing": "the released V2 artifact carries to_gate_compress; a missing gate "
                    "is refused instead of being replaced with zeros",
    "gate_shape": "gate_compress must cover every packed row with matching heads/head_dim",
    "gate_dtype_device": "gate_compress dtype/device must match query",
    "parallel_split": "sequence/ring-sharded or SP-active layouts are outside the "
                      "single-call engine contract",
    "unsupported_provider": "only the fastvideo/auto provider maps to the bounded engine; "
                            "cudnn/triton/flashinfer/sage imply the CUDA kernels",
    "unsupported_precision": "sage precision requires the FlashInfer provider",
    "softmax_scale": "the operator scale must be head_dim**-0.5",
    "min_seq_len": "the packed sequence is below the tile64 minimum",
    "unsupported_heads": "the provider head count is outside the engine envelope",
    "geometry_too_large": "the packed rows/blocks exceed the engine's shape caps",
    "budget_refused": "the supplied temporary-byte budget cannot hold even the minimal "
                      "streaming unit, or is above the prototype cap",
    "budget_invalid": "vsa_temp_budget_bytes must be a positive int",
    "device_path": "non-NPU dispatch belongs to the upstream impl; this provider "
                   "only replaces forward_npu",
}


def _refusal(code: str, reason: str | None = None) -> dict[str, str]:
    return {"code": code, "reason": reason or UNSUPPORTED[code]}


# ---------------------------------------------------------------------------
# Prepared call (pure python: every check before any tensor touches the engine)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedNpuAttention:
    """One validated, budget-planned NPU attention call."""

    rows: int                     # layout rows == valid packed rows
    original_rows: int            # rows in the supplied tensors (pad included)
    heads: int
    head_dim: int
    prefix_segments: tuple[int, ...]
    video_shape: tuple[int, int, int]
    prefix_blocks: int
    video_blocks: int
    topk: int
    padded_rows: int
    temp_budget_bytes: int
    layout: Any                   # vsa_910a_stream_candidate.Tile64Layout
    plan: Any                     # vsa_910a_stream_candidate.StreamPlan
    config: ProviderConfig
    gate_rows: int
    restore_padded_rows: bool
    admission_receipt: dict[str, object] = field(default_factory=dict)

    def receipt(self) -> dict[str, object]:
        layout = self.layout.receipt()
        plan = self.plan.receipt()
        return {
            "adapter": "v2_native_vsa_adapter",
            "abi": {
                "entry_point": "forward_npu(query, key, value, attn_metadata=None)",
                "base": "FastVideoVSAImpl.forward_npu (vendored)",
                "h3_class": "MiniMaxH3VSAImpl (inherits the dense NPU entry)",
            },
            "engine": {
                "module": ENGINE_MODULE,
                "strategy_receipt": plan,
                "dense_fallback_available": False,
                "dense_fallback_allowed": False,
            },
            "geometry": {
                "rows": self.rows,
                "original_rows": self.original_rows,
                "prefix_segments": list(self.prefix_segments),
                "video_shape": list(self.video_shape),
                "prefix_blocks": self.prefix_blocks,
                "video_blocks": self.video_blocks,
                "topk": self.topk,
                "padded_rows": self.padded_rows,
                "heads": self.heads,
                "head_dim": self.head_dim,
            },
            "layout": layout,
            "admission": self.admission_receipt,
            "gate": {"rows": self.gate_rows,
                     "learned_gate_required": self.config.require_learned_gate},
            "budget": {"temp_budget_bytes": self.temp_budget_bytes,
                       "max_chunk_bytes": plan["max_chunk_bytes"],
                       "within_budget": plan["within_budget"]},
            "packed_padding": {"restore_padded_rows": self.restore_padded_rows,
                               "structural_pad_rows": self.original_rows - self.rows},
            "config": self.config.receipt(),
            "refusals": [],
            "claims": {
                "cpu_preparation_executed": True,
                "device_execution_performed": False,
                "latency_or_throughput_claimed": False,
                "true_release_compatibility_claimed": False,
            },
        }


def _validate_config(config: ProviderConfig, refusals: list[dict[str, str]]) -> None:
    if config.effective_provider not in ("fastvideo",):
        refusals.append(_refusal(
            "unsupported_provider",
            f"provider={config.provider!r} resolves to {config.effective_provider!r}; "
            "only fastvideo/auto route to the bounded NPU engine"))
    if config.precision not in ("bf16", "fp16"):
        refusals.append(_refusal("unsupported_precision",
                                 f"precision={config.precision!r}"))
    if config.causal:
        refusals.append(_refusal("causal"))
    if config.effective_kv_heads != config.num_heads:
        refusals.append(_refusal(
            "gqa", f"num_heads={config.num_heads} num_kv_heads={config.effective_kv_heads}"))
    if not 1 <= config.num_heads <= MAX_HEADS:
        refusals.append(_refusal("unsupported_heads", f"num_heads={config.num_heads}"))
    if config.head_size != RELEASED_HEAD_DIM:
        refusals.append(_refusal(
            "unsupported_head_dim",
            f"head_size={config.head_size}; the staged D128 engine covers 128"))
    expected_scale = float(config.head_size) ** -0.5
    if abs(float(config.softmax_scale) - expected_scale) > 1e-6:
        refusals.append(_refusal(
            "softmax_scale",
            f"softmax_scale={config.softmax_scale} != head_size**-0.5={expected_scale}"))
    budget = config.temp_budget_bytes
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        refusals.append(_refusal("budget_invalid", f"vsa_temp_budget_bytes={budget!r}"))
    elif budget < ENGINE_BUDGET_FLOOR_BYTES or budget > ENGINE_BUDGET_CAP_BYTES:
        refusals.append(_refusal(
            "budget_refused",
            f"vsa_temp_budget_bytes={budget} outside "
            f"[{ENGINE_BUDGET_FLOOR_BYTES}, {ENGINE_BUDGET_CAP_BYTES}]"))


def _validate_layout_flags(extra: Mapping[str, Any],
                           refusals: list[dict[str, str]]) -> None:
    tile_size = extra.get("vsa_h3_tile_size", RELEASED_VSA_TILE_SIZE)
    try:
        tile_size = int(tile_size)
    except (TypeError, ValueError):
        tile_size = -1
    if tile_size != RELEASED_VSA_TILE_SIZE:
        refusals.append(_refusal(
            "tile128_p2" if tile_size == 128 else "unsupported_tile",
            f"vsa_h3_tile_size={tile_size}; the released V2 tile is 64 "
            "(tile 128 is the unsupported P2 multi-region layout)"))
    sparsity = extra.get("vsa_h3_sparsity")
    if sparsity is None:
        refusals.append(_refusal(
            "non_release_sparsity",
            "vsa_h3_sparsity missing; a gateless/topk-only H3 layer is not the "
            "released V2 0.8 sparsity contract"))
    else:
        try:
            sparsity_value = float(sparsity)
        except (TypeError, ValueError):
            sparsity_value = float("nan")
        if not math.isclose(sparsity_value, RELEASED_VSA_SPARSITY, rel_tol=0.0, abs_tol=1e-9):
            refusals.append(_refusal(
                "non_release_sparsity",
                f"vsa_h3_sparsity={sparsity!r}; the released V2 profile pins 0.8"))
    ref_policy = extra.get("vsa_h3_ref_policy")
    if ref_policy is not None and str(ref_policy) not in ("none", "single_region"):
        refusals.append(_refusal("ref_policy", f"vsa_h3_ref_policy={ref_policy!r}"))
    ref_keep_rate = extra.get("vsa_h3_ref_keep_rate")
    if ref_keep_rate is not None:
        refusals.append(_refusal("ref_keep_rate",
                                 f"vsa_h3_ref_keep_rate={ref_keep_rate!r}"))


def _validate_specs(query: TensorSpec, key: TensorSpec, value: TensorSpec,
                    gate: TensorSpec | None,
                    config: ProviderConfig,
                    expected_rows: int,
                    refusals: list[dict[str, str]]) -> None:
    for name, spec in (("query", query), ("key", key), ("value", value)):
        if len(spec.shape) != 4:
            refusals.append(_refusal("shape_mismatch",
                                     f"{name}.shape={spec.shape} is not [B, S, H, D]"))
    if len(query.shape) != 4:
        return
    batch, rows, heads, head_dim = query.shape
    if batch != 1:
        refusals.append(_refusal("batch", f"query.shape[0]={batch}"))
    for name, spec in (("key", key), ("value", value)):
        if spec.shape != query.shape:
            refusals.append(_refusal(
                "shape_mismatch", f"{name}.shape={spec.shape} != query.shape={query.shape}"))
    if heads != config.num_heads:
        refusals.append(_refusal(
            "unsupported_heads",
            f"query heads {heads} != provider num_heads {config.num_heads}"))
    if head_dim != RELEASED_HEAD_DIM:
        refusals.append(_refusal("unsupported_head_dim", f"query head_dim={head_dim}"))
    admitted_dtypes = ("float16",) if not config.allow_bfloat16 else ("float16", "bfloat16")
    query_dtype = _dtype_name(query.dtype)
    for name, spec in (("query", query), ("key", key), ("value", value)):
        if _dtype_name(spec.dtype) not in admitted_dtypes:
            refusals.append(_refusal(
                "unsupported_dtype",
                f"{name}.dtype={spec.dtype}; admitted={list(admitted_dtypes)}"))
        if _dtype_name(spec.dtype) != query_dtype:
            refusals.append(_refusal(
                "unsupported_dtype", f"{name}.dtype={spec.dtype} != query.dtype={query.dtype}"))
    if rows < MIN_PACKED_ROWS:
        refusals.append(_refusal(
            "min_seq_len", f"packed rows {rows} < {MIN_PACKED_ROWS}"))
    if rows < expected_rows:
        refusals.append(_refusal(
            "shape_mismatch",
            f"query rows {rows} < layout rows {expected_rows}"))
    if gate is not None:
        if len(gate.shape) != 4:
            refusals.append(_refusal("gate_shape", f"gate.shape={gate.shape}"))
        else:
            gate_batch, gate_rows, gate_heads, gate_dim = gate.shape
            if gate_batch != 1 or gate_heads != heads or gate_dim != head_dim:
                refusals.append(_refusal(
                    "gate_shape",
                    f"gate.shape={gate.shape} must be [1, >=rows, {heads}, {head_dim}]"))
            if gate_rows < expected_rows:
                refusals.append(_refusal(
                    "gate_shape",
                    f"gate rows {gate_rows} < layout rows {expected_rows}"))
        if _dtype_name(gate.dtype) != _dtype_name(query.dtype):
            refusals.append(_refusal(
                "gate_dtype_device", f"gate.dtype={gate.dtype} != query.dtype={query.dtype}"))
        if gate.device != query.device:
            refusals.append(_refusal(
                "gate_dtype_device", f"gate.device={gate.device} != query.device={query.device}"))


def _engine_module():
    """Import the bounded engine lazily (stageable: no import-time torch)."""
    import importlib

    try:
        return importlib.import_module(ENGINE_MODULE)
    except Exception as exc:  # noqa: BLE001 - missing staged module
        raise NpuVsaUnavailable(
            f"bounded engine module {ENGINE_MODULE!r} is not importable from this "
            f"process ({type(exc).__name__}: {exc}); stage it next to this adapter "
            "or put it on PYTHONPATH") from exc


def _engine_functions():
    module = _engine_module()
    missing = [name for name in ENGINE_FUNCTIONS if not hasattr(module, name)]
    if missing:
        raise NpuVsaUnavailable(
            f"engine module {ENGINE_MODULE!r} lacks {missing}; this adapter needs "
            "the R323/R324 D128 bounded strategy surface")
    return tuple(getattr(module, name) for name in ENGINE_FUNCTIONS)


def prepare_npu_attention(
    query: TensorSpec,
    key: TensorSpec,
    value: TensorSpec,
    gate: TensorSpec | None,
    attn_metadata: Any,
    *,
    config: ProviderConfig,
) -> PreparedNpuAttention:
    """Validate one NPU attention call and plan the bounded strategy, on CPU.

    Collects every applicable refusal, then raises :class:`NpuVsaRefusal` with all
    of them; never degrades to dense attention.  Returns a frozen
    :class:`PreparedNpuAttention` whose receipts can be recorded before any
    device execution.
    """
    refusals: list[dict[str, str]] = []
    _validate_config(config, refusals)

    extra = _extra(attn_metadata)
    if attn_metadata is None:
        refusals.append(_refusal("missing_layout", "attn_metadata is None"))
    if getattr(attn_metadata, "attn_mask", None) is not None:
        refusals.append(_refusal("attention_mask"))
    if getattr(attn_metadata, "full_attn_spans", None) is not None:
        refusals.append(_refusal("full_attn_spans"))
    parallel_reason = _parallel_split_reason(extra)
    if parallel_reason is not None:
        refusals.append(_refusal("parallel_split", parallel_reason))

    layout_facts = _layout_from_metadata(attn_metadata)
    prefix_segments: tuple[int, ...] = ()
    video_shape: tuple[int, ...] = ()
    target_start = 0
    expected_rows = 0
    if layout_facts is None:
        refusals.append(_refusal(
            "missing_layout",
            "attn_metadata lacks vsa_h3_prefix_segments or a role='target' video span"))
    else:
        prefix_segments, video_shape, target_start = layout_facts
        if sum(prefix_segments) != target_start:
            refusals.append(_refusal(
                "prefix_sum_mismatch",
                f"prefix segments {prefix_segments} sum to {sum(prefix_segments)} "
                f"but the target starts at {target_start}"))
        expected_rows = sum(prefix_segments) + math.prod(video_shape)
    _validate_layout_flags(extra, refusals)

    gate_tensor = _gate_from_metadata(attn_metadata)
    if config.require_learned_gate and gate_tensor is None and gate is None:
        refusals.append(_refusal(
            "gate_missing",
            "the released V2 artifact carries to_gate_compress; pass its projection "
            "through attn_metadata['gate_compress']"))

    if expected_rows:
        _validate_specs(query, key, value, gate, config, expected_rows, refusals)
        original_rows = query.shape[1] if len(query.shape) == 4 else 0
        packed = _packed_padding(attn_metadata)
        valid_rows = expected_rows
        restore = False
        if packed is not None:
            q_length, kv_length = packed
            if q_length != kv_length:
                refusals.append(_refusal(
                    "packed_qkv_mismatch",
                    f"packed q_length={q_length} kv_length={kv_length}"))
            elif not 0 < q_length <= original_rows:
                refusals.append(_refusal(
                    "packed_prefix_mismatch",
                    f"packed q_length={q_length} outside (0, {original_rows}]"))
            elif q_length != expected_rows:
                refusals.append(_refusal(
                    "packed_prefix_mismatch",
                    f"valid packed prefix {q_length} != layout rows {expected_rows}; "
                    "the sparse operator runs on exactly the valid packed prefix"))
            else:
                valid_rows = expected_rows
                restore = original_rows > expected_rows
        elif original_rows != expected_rows:
            refusals.append(_refusal(
                "shape_mismatch",
                f"query rows {original_rows} != layout rows {expected_rows}"))

    if refusals:
        raise NpuVsaRefusal(refusals)

    build_tile64_layout, plan_stream, stream_vsa_forward = _engine_functions()
    if not callable(stream_vsa_forward):
        raise NpuVsaUnavailable("engine stream_vsa_forward is not callable")
    try:
        layout = build_tile64_layout(video_shape, prefix_segments, RELEASED_VSA_SPARSITY)
    except Exception as exc:  # noqa: BLE001 - engine cap/geometry refusal
        raise NpuVsaRefusal([_refusal("geometry_too_large", str(exc))]) from exc
    try:
        plan = plan_stream(layout, config.num_heads, config.head_size,
                           temp_budget_bytes=config.temp_budget_bytes)
    except Exception as exc:  # noqa: BLE001 - engine budget refusal
        raise NpuVsaRefusal([_refusal("budget_refused", str(exc))]) from exc

    packed = _packed_padding(attn_metadata)
    gate_rows = gate.shape[1] if gate is not None else 0
    admission = {
        "legal": True,
        "profile": LEGAL_PRODUCTION_PROFILE["attention"],
        "released_sparsity": RELEASED_VSA_SPARSITY,
        "tile_size": RELEASED_VSA_TILE_SIZE,
        "target_start": target_start,
        "expected_rows": expected_rows,
        "valid_rows": expected_rows,
        "packed_padding": list(packed) if packed is not None else None,
        "engine_plan_within_budget": plan.receipt()["within_budget"],
    }
    return PreparedNpuAttention(
        rows=expected_rows,
        original_rows=query.shape[1],
        heads=config.num_heads,
        head_dim=config.head_size,
        prefix_segments=prefix_segments,
        video_shape=video_shape,  # type: ignore[arg-type]
        prefix_blocks=layout.prefix_blocks,
        video_blocks=layout.video_blocks,
        topk=layout.topk,
        padded_rows=layout.padded_rows,
        temp_budget_bytes=config.temp_budget_bytes,
        layout=layout,
        plan=plan,
        config=config,
        gate_rows=gate_rows,
        restore_padded_rows=bool(packed is not None and query.shape[1] > expected_rows),
        admission_receipt=admission,
    )


def admission_report(
    query: TensorSpec,
    key: TensorSpec,
    value: TensorSpec,
    gate: TensorSpec | None,
    attn_metadata: Any,
    *,
    config: ProviderConfig,
) -> dict[str, object]:
    """Classify the call as legal or unsupported with every refusal reason."""
    try:
        prepared = prepare_npu_attention(query, key, value, gate, attn_metadata,
                                         config=config)
    except NpuVsaRefusal as refusal:
        return {
            "legal": False,
            "refusals": refusal.receipt(),
            "profile": LEGAL_PRODUCTION_PROFILE["attention"],
            "claims": {"device_execution_performed": False},
        }
    return {"legal": True, "refusals": [], "prepared": prepared.receipt()}


# ---------------------------------------------------------------------------
# Legal released geometries (exact shipped/aimed shapes)
# ---------------------------------------------------------------------------


def legal_production_geometries() -> tuple[dict[str, object], ...]:
    """The two exact shapes the lane has evidence for, plus their formula bounds.

    Neither row is marked executed: ``R76`` is the observed 1344x768 packed length
    (video patch rows from the formula do not reconcile with it locally), and the
    864x480 row is the R324 arithmetic aim.  Both are legal *inputs* to the
    adapter once the release metadata supplies the matching prefix segments.
    """
    from vsa_910a_stream_candidate import build_tile64_layout, latent_geometry

    released = latent_geometry(768, 1344, 124)          # 1344x768 width x height
    aimed = latent_geometry(480, 864, 124)              # 864x480 width x height
    rows: list[dict[str, object]] = []
    for name, geometry, observed, prior_evidence in (
        ("R76_FL2VA_1344x768_124f", released, 41792,
         "R76 whole-request 910A generation (FA910A log); not this adapter"),
        ("R324_aim_864x480_124f", aimed, None, None),
    ):
        example_prefix = (128,)
        layout = build_tile64_layout(geometry.video_shape, example_prefix,
                                     RELEASED_VSA_SPARSITY)
        rows.append({
            "name": name,
            "request": {"height": geometry.height, "width": geometry.width,
                        "frames": geometry.requested_frames,
                        "aligned_frames": geometry.aligned_frames,
                        "task": "FL2VA"},
            "video_latent_grid": list(geometry.video_shape),
            "video_latent_t": geometry.latent_t,
            "example_prefix_segments": list(example_prefix),
            "packed_rows_formula": layout.rows,
            "prefix_blocks": layout.prefix_blocks,
            "video_blocks": layout.video_blocks,
            "logical_blocks": layout.logical_blocks,
            "topk": layout.topk,
            "video_selected_rows_bound": layout.video_selected_rows_bound,
            "head_dim": RELEASED_HEAD_DIM,
            "heads_per_rank_observed": 7 if observed else None,
            "observed_packed_rows": observed,
            "formula_reconciles_observation": (
                None if observed is None else layout.rows == observed),
            "prior_lane_evidence": prior_evidence,
            "executed_by_this_adapter": False,
            "note": ("the adapter consumes whatever prefix/rows the release "
                     "metadata supplies; these rows are the exact released "
                     "request geometries, not a claim that the prefix is 128"),
        })
    return tuple(rows)


# ---------------------------------------------------------------------------
# Stageable runtime: mixin + standalone provider
# ---------------------------------------------------------------------------


def _require_torch():
    try:
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - missing torch on CPU-only stage
        raise NpuVsaUnavailable(
            f"forward_npu needs torch/torch_npu on the staged host "
            f"({type(exc).__name__}: {exc}); the adapter itself is importable "
            "without it, and this refusal is never converted to a dense fallback"
        ) from exc
    return torch


class NpuVsaProviderMixin:
    """NPU ``forward_npu`` for the real upstream ``MiniMaxH3VSAImpl``.

    Bind it so ``forward_cuda`` and every other upstream method stay untouched,
    and so the upstream dense ``forward_npu`` cannot win by MRO.  Preferred
    (order-independent, explicit alias)::

        MiniMaxH3VSAImplNpu = stage_npu_provider(MiniMaxH3VSAImpl)

    Equivalent explicit form::

        class MiniMaxH3VSAImplNpu(MiniMaxH3VSAImpl):
            forward_npu = NpuVsaProviderMixin.forward_npu

    ``class MiniMaxH3VSAImplNpu(MiniMaxH3VSAImpl, NpuVsaProviderMixin)`` is the
    trap: MRO resolves ``forward_npu`` from ``FastVideoVSAImpl`` (dense SDPA)
    before the mixin.  Mixin-first order also works, but the explicit alias is the
    documented primary form because it does not depend on base ordering.

    The mixin reads only the attributes the vendored ``FastVideoVSAImpl.__init__``
    stores (``num_heads``, ``head_size``, ``softmax_scale``, ``causal``,
    ``num_kv_heads``, ``provider``, ``precision``) plus the optional stage knobs
    ``vsa_temp_budget_bytes`` / ``vsa_require_learned_gate`` / ``vsa_allow_bfloat16``.
    """

    dense_fallback_available = False
    _npu_vsa_dense_fallback = False
    _supports_tile64_provider = True

    # -- stage knobs (harmless defaults; upstream instances need no re-init) --
    last_npu_vsa_receipt: dict[str, object] | None = None

    def _npu_vsa_config(self) -> ProviderConfig:
        return provider_config_from_object(self)

    def prepare_npu_vsa(self, query: Any, key: Any, value: Any, attn_metadata: Any = None):
        """Validate + plan without executing a device call (CPU-safe staging check)."""
        config = self._npu_vsa_config()
        gate_tensor = _gate_from_metadata(attn_metadata)
        return prepare_npu_attention(
            TensorSpec.from_tensor(query, "query"),
            TensorSpec.from_tensor(key, "key"),
            TensorSpec.from_tensor(value, "value"),
            TensorSpec.from_tensor(gate_tensor, "gate_compress") if gate_tensor is not None else None,
            attn_metadata,
            config=config,
        )

    def forward_npu(
        self,
        query: Any,
        key: Any,
        value: Any,
        attn_metadata: Any | None = None,
    ) -> Any:
        """Vendored-compatible NPU entry: one bounded V2 sparse+gate attention call.

        Raises :class:`NpuVsaRefusal` for anything outside the legal released
        geometry or :class:`NpuVsaUnavailable` if torch/engine is missing.  There
        is no dense path, so no exception can be "recovered" into SDPA.
        """
        torch = _require_torch()
        label = check_dispatch_device(getattr(query, "device", "unknown"))
        engine = _engine_module()
        config = self._npu_vsa_config()
        gate_tensor = _gate_from_metadata(attn_metadata)
        if config.require_learned_gate and gate_tensor is None:
            raise NpuVsaRefusal([_refusal(
                "gate_missing",
                "the released V2 artifact carries to_gate_compress; pass its "
                "projection through attn_metadata['gate_compress']")])
        prepared = self.prepare_npu_vsa(query, key, value, attn_metadata)

        valid_rows = prepared.rows
        q = query[:, :valid_rows]
        k = key[:, :valid_rows]
        v = value[:, :valid_rows]
        gate = gate_tensor[:, :valid_rows]

        result = engine.stream_vsa_forward(q, k, v, gate,
                                           prepared.layout, prepared.plan)
        output = result.output
        receipt = prepared.receipt()
        receipt["engine_receipt"] = result.receipt
        receipt["packed_padding"]["restored"] = bool(query.shape[1] > valid_rows)
        if query.shape[1] > valid_rows:
            restored = torch.zeros_like(query)
            restored[:, :valid_rows] = output
            output = restored
        receipt["claims"]["device_execution_performed"] = True
        receipt["claims"]["npu_execution_performed"] = label == "npu"
        receipt["runtime"] = {
            "device_type": str(getattr(query, "device", "unknown")),
            "dispatch_label": label,
            "non_npu_simulation": label != "npu",
            "input_dtype": str(getattr(query, "dtype", "unknown")),
            "output_shape": list(output.shape),
            "note": ("cpu-simulation is a staging/parity label: the same bounded "
                     "engine runs, but this is not an NPU execution claim"),
        }
        self.last_npu_vsa_receipt = receipt
        return output


def stage_npu_provider(upstream_cls: type) -> type:
    """Return the upstream impl class with this adapter as its NPU entry.

    The returned subclass carries an **explicit** ``forward_npu`` alias in its own
    class dict, so the base MRO cannot resolve the upstream dense
    ``FastVideoVSAImpl.forward_npu`` first. This is an impl-only binding::

        MiniMaxH3VSAImplNpu = stage_npu_provider(MiniMaxH3VSAImpl)
        # impl_overrides={"FASTVIDEO_VSA": MiniMaxH3VSAImplNpu}

    ``forward_cuda``/``forward_xpu``/``forward_musa`` and every other upstream
    method stay exactly as the pinned release defines them. The override does
    not change the effective backend's padding capability or the upstream
    startup checks. It is not a complete runtime/serving integration.
    """
    if not isinstance(upstream_cls, type):
        raise NpuVsaError(
            "stage_npu_provider() needs the real upstream implementation class, "
            f"got {upstream_cls!r}")
    attrs = {
        # explicit alias: class-dict attribute beats any base in the MRO
        "forward_npu": NpuVsaProviderMixin.forward_npu,
        "dense_fallback_available": False,
        "_npu_vsa_dense_fallback": False,
        "_supports_tile64_provider": True,
        "last_npu_vsa_receipt": None,
        "__module__": __name__,
        "__doc__": (f"{upstream_cls.__name__} with the bounded FastH3 V2 NPU VSA "
                    "entry (explicit forward_npu alias; no dense fallback)."),
    }
    def _populate(namespace: dict[str, Any]) -> None:
        namespace.update(attrs)

    # ``types.new_class`` resolves the most-derived metaclass, so an upstream
    # implementation whose bases use ABCMeta/custom metaclasses still stages.
    return _types.new_class(f"{upstream_cls.__name__}Npu",
                            (upstream_cls, NpuVsaProviderMixin), {}, _populate)


class MiniMaxH3NpuVSAImpl(NpuVsaProviderMixin):
    """Standalone CPU-testable provider with the vendored ``__init__`` ABI.

    This class exists so the adapter can be constructed and prepared without the
    production tree (staging dry runs, CPU receipts, tests).  Production binding
    should prefer the mixin on the real ``MiniMaxH3VSAImpl`` so the CUDA path
    stays upstream; installing this class in ``impl_overrides`` would make the
    CUDA path refuse.
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        qkv_layout: str | None = None,
        backend_kwargs: Mapping[str, Any] | None = None,
        **extra_impl_args: Any,
    ) -> None:
        backend_kwargs = dict(backend_kwargs or {})
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads) if num_kv_heads is not None else self.num_heads
        self.head_size = int(head_size)
        self.softmax_scale = float(softmax_scale)
        self.causal = bool(causal)
        self.prefix = prefix
        self.qkv_layout = qkv_layout
        self.extra_impl_args = dict(extra_impl_args)
        self.provider = str(backend_kwargs.get("provider", "auto"))
        self.precision = str(backend_kwargs.get("precision", "bf16"))
        # ABI keys the vendored FastVideoVSAImpl reads; accepted for compatibility.
        self.block_size = backend_kwargs.get("block_size", (4, 4, 4))
        self.topk = int(backend_kwargs.get("topk", 64))
        self.min_seq_len = int(backend_kwargs.get("min_seq_len", MIN_PACKED_ROWS))
        self.fallback_on_error = bool(backend_kwargs.get("fallback_on_error", True))
        self.disable_when_sp_active = bool(backend_kwargs.get("disable_when_sp_active", True))
        # Stage knobs owned by this adapter.
        self.vsa_temp_budget_bytes = int(
            backend_kwargs.get("vsa_temp_budget_bytes", DEFAULT_TEMP_BUDGET_BYTES))
        self.vsa_require_learned_gate = bool(
            backend_kwargs.get("vsa_require_learned_gate", True))
        self.vsa_allow_bfloat16 = bool(backend_kwargs.get("vsa_allow_bfloat16", False))
        self.last_npu_vsa_receipt = None

    #: This provider has no dense path; accepting the ABI flag cannot enable one.
    dense_fallback_available = False

    def _not_a_dense_path(self, device: str) -> NpuVsaRefusal:
        if device == "CPU":
            reason = ("the vendored impl has no forward_cpu; CPU staging parity "
                      "runs through forward_npu on CPU tensors and is labelled "
                      "cpu-simulation (not an NPU claim). Non-NPU dispatch "
                      "belongs to the upstream MiniMaxH3VSAImpl")
        else:
            reason = (f"{device} dispatch belongs to the upstream "
                      "MiniMaxH3VSAImpl; this provider only replaces forward_npu. "
                      "Bind it with stage_npu_provider(MiniMaxH3VSAImpl) so "
                      "non-NPU paths stay upstream")
        return NpuVsaRefusal([{"code": "device_path", "reason": reason}])

    def forward_cuda(self, query: Any, key: Any, value: Any,
                     attn_metadata: Any | None = None) -> Any:
        raise self._not_a_dense_path("CUDA")

    def forward_xpu(self, query: Any, key: Any, value: Any,
                    attn_metadata: Any | None = None) -> Any:
        raise self._not_a_dense_path("XPU")

    def forward_musa(self, query: Any, key: Any, value: Any,
                     attn_metadata: Any | None = None) -> Any:
        raise self._not_a_dense_path("MUSA")

    def forward_cpu(self, query: Any, key: Any, value: Any,
                    attn_metadata: Any | None = None) -> Any:
        raise self._not_a_dense_path("CPU")


# ---------------------------------------------------------------------------
# Installation plan (exact binding prerequisites; lead owns the stage)
# ---------------------------------------------------------------------------


def installation_plan() -> dict[str, object]:
    """One-attention provider installation plan with exact anchors and gates."""
    return {
        "scope": "one attention call only: replace the NPU entry point of "
                 "MiniMaxH3VSAImpl, not a complete runtime backend or serving patch",
        "release": {
            "model_id": PINNED_V2_MODEL_ID,
            "revision": PINNED_V2_REVISION,
            "checkpoint_attention_backend": RELEASED_CHECKPOINT_BACKEND,
            "serving_backend": RELEASED_SERVING_BACKEND,
            "vllm_omni_repo": PINNED_VLLM_OMNI_REPO,
            "vllm_omni_commit": PINNED_VLLM_OMNI_COMMIT,
            "operator_git_blob": PINNED_OPERATOR_GIT_BLOB,
            "fastvideo_kernel_pin": PINNED_FASTVIDEO_KERNEL_VERSION,
            "vsa": {"tile_size": RELEASED_VSA_TILE_SIZE,
                    "block_shape": list(RELEASED_BLOCK_SHAPE),
                    "sparsity": RELEASED_VSA_SPARSITY,
                    "learned_gate": True},
        },
        "gap": {
            "blocker_recorded_in_lane": "upstream_contract.VSA_910A_BLOCKER",
            "base_entry": {
                "file": VENDORED_BACKEND,
                "line": ANCHOR_BASE_FORWARD_NPU,
                "body_line": ANCHOR_BASE_SDPA_NPU_CALL,
                "current": "return self.sdpa_fallback.forward_npu(...) -- dense SDPA, "
                           "ignores the learned compression gate",
            },
            "h3_subclass": {
                "file": VENDORED_H3_IMPL,
                "line": ANCHOR_H3_IMPL_CLASS,
                "forward_cuda_line": ANCHOR_H3_FORWARD_CUDA,
                "current": "MiniMaxH3VSAImpl overrides forward_cuda only; forward_npu "
                           "is inherited from FastVideoVSAImpl and is dense",
            },
        },
        "binding": {
            "production_class": "vllm_omni.diffusion.models.minimax_h3.attention."
                                "fastvideo_h3.MiniMaxH3VSAImpl",
            "production_base": "vllm_omni.diffusion.attention.backends."
                               "fastvideo_vsa.FastVideoVSAImpl",
            "impl_override_site": {
                "file": VENDORED_H3_BLOCKS,
                "line": ANCHOR_H3_IMPL_OVERRIDES,
                "current": 'impl_overrides={"FASTVIDEO_VSA": MiniMaxH3VSAImpl}',
            },
            "gate_metadata_site": {
                "file": VENDORED_H3_BLOCKS,
                "line": ANCHOR_H3_GATE_METADATA,
                "current": 'extra["gate_compress"] = gate_compress.unsqueeze(0)',
            },
            "prefix_metadata_site": {
                "file": VENDORED_H3_BLOCKS,
                "line": ANCHOR_H3_PREFIX_METADATA,
                "current": 'extra["vsa_h3_prefix_segments"] = vsa_prefix_segments',
            },
            "backend_capability_gap": (
                "impl_overrides changes only the implementation; the effective "
                "FastVideoVSABackend remains CUDA-only for mask-free packed padding. "
                "v2_native_backend_proof.py exercises a paired class/impl on CPU "
                "only. It neither registers a live backend nor clears startup."),
            "recommended_shim": (
                "# One-attention CPU/diagnostic impl override, not a pipeline patch.\n"
                "from vllm_omni.diffusion.models.minimax_h3.attention."
                "fastvideo_h3 import MiniMaxH3VSAImpl\n"
                "from v2_native_vsa_adapter import stage_npu_provider\n\n"
                "MiniMaxH3VSAImplNpu = stage_npu_provider(MiniMaxH3VSAImpl)\n\n"
                "# impl_overrides={'FASTVIDEO_VSA': MiniMaxH3VSAImplNpu}"),
            "explicit_alias_form": (
                "class MiniMaxH3VSAImplNpu(MiniMaxH3VSAImpl):\n"
                "    forward_npu = NpuVsaProviderMixin.forward_npu\n"
                "# (class-dict attribute, so MRO cannot pick the dense base)"),
            "mro_rule": (
                "TRAP: class MiniMaxH3VSAImplNpu(MiniMaxH3VSAImpl, "
                "NpuVsaProviderMixin) resolves forward_npu from "
                "FastVideoVSAImpl (dense SDPA) before the mixin and silently runs "
                "dense attention. Use stage_npu_provider() (explicit alias) or put "
                "NpuVsaProviderMixin first. Never rely on upstream-first base "
                "order without the alias."),
        },
        "prerequisites": [
            "vllm_omni tree at the pinned commit (the vendored subset in this lane "
            "matches: fastvideo_vsa.py, fastvideo_h3.py, minimax_h3_blocks.py)",
            "torch + torch_npu matching CANN 9.2 on Ascend 910A (Ascend910B suffixless)",
            "FP16 attention tensors: 910A has no native BF16 compute and the staged "
            "lane is FP16; vsa_allow_bfloat16 must stay False for the stage",
            "vsa_910a_stream_candidate.py staged next to the shim (or on PYTHONPATH): "
            "build_tile64_layout, plan_stream, stream_vsa_forward",
            "D128 prior evidence: the lead's smoke_vsa_d128_910a.py one-attention "
            "diagnostic on the reserved device, plus the CPU Torch parity suite",
            "vsa_temp_budget_bytes chosen for the rank (default 64 MiB, floor 1 MiB, "
            "cap 1 GiB); the engine plans every chunk inside it or refuses",
            "release metadata supplying vsa_h3_prefix_segments and the target video "
            "span (latent_grid/start) -- the adapter does not guess geometry",
        ],
        "exact_binding_prerequisites": {
            "ctor": "FastVideoVSAImpl.__init__(num_heads, head_size, softmax_scale, "
                    "causal=False, num_kv_heads=None, prefix='', qkv_layout=None, "
                    "backend_kwargs=None, **extra_impl_args)",
            "entry": "forward_npu(query, key, value, attn_metadata=None) -> tensor "
                     "[1, rows, heads, head_dim]",
            "metadata_in": ["attn_metadata.video_layout.video_spans[role='target']"
                            ".latent_grid/.start",
                            "attn_metadata.extra['vsa_h3_prefix_segments']",
                            "attn_metadata.extra['vsa_h3_sparsity'] == 0.8",
                            "attn_metadata.extra['vsa_h3_tile_size'] == 64",
                            "attn_metadata.extra['gate_compress'] "
                            "[1, S>=rows, heads, 128]",
                            "attn_metadata.packed_padding.q_length/.kv_length"],
            "metadata_rejected": ["attn_mask", "full_attn_spans", "sp_active",
                                  "ring/sequence-shard markers", "multi-request packs"],
            "instance_knobs": ["vsa_temp_budget_bytes",
                               "vsa_require_learned_gate",
                               "vsa_allow_bfloat16"],
            "abi_compat_note": "fallback_on_error/disable_when_sp_active are accepted "
                               "for constructor compatibility only; there is no dense "
                               "path that fallback_on_error could enable",
        },
        "staged_steps": [
            "1. (CPU, this lane) run the adapter preparation tests: geometry "
            "admission, metadata extraction, refusals, ABI parity, MRO safety",
            "2. (lead, CPU Torch) run the adapter torch tests and the existing D128 "
            "parity suite; confirm no dense symbol is imported",
            "3. (offline) verify the native padding producer and paired backend "
            "capability/impl against v2_native_backend_proof.py; the impl-only "
            "shim above is insufficient and cannot clear the CUDA startup gate",
            "4. (after authorization) verify the private V2 initializer, real "
            "FP16 single-block padded geometry and learned gate, and compare "
            "the NPU sparse result/strategy against the fixed precision oracle",
            "5. (after those gates) verify loaded bindings and TP on all ranks "
            "before any isolated full eight-evaluation request",
        ],
        "verification_gates": [
            "adapter refuses every row of UNSUPPORTED with a code (CPU tests)",
        "MRO regression: a base class defining dense forward_npu must not win; "
        "stage_npu_provider() keeps forward_npu = adapter entry",
            "no dense fallback symbol exists in the adapter or its engine path",
            "gate is always the metadata's learned gate, never zeros",
            "budget: plan.receipt()['within_budget'] is True before execution",
            "receipt records geometry, budget, strategy counts and non-claims",
            "packed pad rows are restored as zeros, matching upstream H3 behavior",
        ],
        "host_operations": [],
        "requires_user_approval": [
            "modifying the production vllm_omni tree (lead owns the stage)",
            "running on the reserved 910A device",
        ],
        "non_claims": non_claims(),
    }


def non_claims() -> list[str]:
    return [
        "no device/torch execution in this module's workspace; CPU preparation only",
        "no latency, throughput or memory-residency claim",
        "no true release-compatibility claim: the adapter reproduces the pinned "
        "operator semantics, but stage validation is still required",
        "no production tree modification, no runtime launch, no remote operation",
        "no dense fallback: unsupported input is refused, never approximated",
        "no BF16 support on 910A and no claim that the released BF16 path matches",
        "CPU mode runs the same bounded engine but is labelled cpu-simulation: it "
        "is staging parity, not an NPU execution claim",
        "tile128 P2 multi-region and multi-document packs are explicitly unsupported",
        "the 1344x768 observed packed length 41792 is recorded, not reconciled with "
        "the local row formula",
    ]


HANDOFF: Final[dict[str, object]] = {
    "scope": "CPU-only pinned FastH3 V2 native VSA provider adapter: Omni "
             "MiniMaxH3VSAImpl.forward_npu ABI -> vsa_910a_stream_candidate bounded "
             "D128 strategies; no dense fallback",
    "files": ["artifacts/deploy/variants/fastvideo/v2_native_vsa_adapter.py",
              "artifacts/deploy/variants/fastvideo/tests/test_v2_native_vsa_adapter.py"],
    "executed_here": {
        "abi_parity_against_vendored_source": "executed (stdlib ast/source checks)",
        "metadata_extraction_and_admission": "executed (stdlib)",
        "refusal_matrix": "executed (stdlib)",
        "installation_plan_shape": "executed (stdlib)",
        "forward_npu": "NOT executed: no torch/torch_npu in this workspace; the "
                       "device call is the lead's stage",
    },
    "lead_owns": ["production shim/stage", "device run", "timing scope",
                  "any claim of release conformance"],
    "non_claims": non_claims(),
}


def handoff_note() -> dict[str, object]:
    return {
        "scope": HANDOFF["scope"],
        "files": list(HANDOFF["files"]),
        "executed_here": dict(HANDOFF["executed_here"]),
        "lead_owns": list(HANDOFF["lead_owns"]),
        "non_claims": list(HANDOFF["non_claims"]),
        "engine_available": _engine_probe(),
    }


def _engine_probe() -> dict[str, object]:
    try:
        module = _engine_module()
    except NpuVsaUnavailable as exc:
        return {"module": ENGINE_MODULE, "importable": False, "error": str(exc)}
    return {
        "module": ENGINE_MODULE,
        "importable": True,
        "functions": {name: callable(getattr(module, name, None))
                      for name in ENGINE_FUNCTIONS},
    }


__all__ = [
    "ANCHOR_BASE_FORWARD_NPU",
    "ANCHOR_H3_IMPL_CLASS",
    "ANCHOR_H3_IMPL_OVERRIDES",
    "DEFAULT_TEMP_BUDGET_BYTES",
    "ENGINE_FUNCTIONS",
    "ENGINE_MODULE",
    "HANDOFF",
    "LEGAL_PRODUCTION_PROFILE",
    "MiniMaxH3NpuVSAImpl",
    "NpuVsaError",
    "NpuVsaProviderMixin",
    "NpuVsaRefusal",
    "NpuVsaUnavailable",
    "PINNED_V2_MODEL_ID",
    "PINNED_V2_REVISION",
    "PINNED_VLLM_OMNI_COMMIT",
    "PINNED_VLLM_OMNI_REPO",
    "ProviderConfig",
    "RELEASED_BLOCK_SHAPE",
    "RELEASED_HEAD_DIM",
    "RELEASED_SERVING_BACKEND",
    "RELEASED_VSA_SPARSITY",
    "RELEASED_VSA_TILE_SIZE",
    "TensorSpec",
    "UNSUPPORTED",
    "VENDORED_BACKEND",
    "VENDORED_H3_BLOCKS",
    "VENDORED_H3_IMPL",
    "admission_report",
    "check_dispatch_device",
    "dispatch_label",
    "handoff_note",
    "installation_plan",
    "legal_production_geometries",
    "non_claims",
    "prepare_npu_attention",
    "provider_config_from_object",
    "stage_npu_provider",
]