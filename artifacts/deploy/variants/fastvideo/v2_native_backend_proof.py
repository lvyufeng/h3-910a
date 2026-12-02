#!/usr/bin/env python3
"""Per-instance FastH3 V2 padding dispatch proof, not a registered backend.

The pinned H3 producer asks *the effective backend class* whether it can omit
its padding mask. Replacing just the impl cannot change that answer. This
module binds the backend/impl pair on synthetic CPU main-block instances only.
It neither changes the global selector nor bypasses the upstream startup gate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from hashlib import sha256
from types import SimpleNamespace

import v2_native_vsa_adapter as vsa
from upstream_contract import RELEASE_METADATA_PINS, V2_CONTRACT_FILENAME, V2_REVISION

MAIN_BLOCKS = 50
TOTAL_HEADS = 56
SHAPE_PROOF_TP = 8
LOCAL_HEADS = TOTAL_HEADS // SHAPE_PROOF_TP
ALIGNMENT = 64
# CPU proof bounds, not device or service sequence limits. The long case is
# a separate, exact-shape opt-in; it does not increase the default ceiling.
CPU_MAX_PACKED_ROWS = 512
CPU_832_GRID = (37, 15, 26)
CPU_832_PREFIX = (49, 414)
CPU_832_VALID_ROWS = sum(CPU_832_PREFIX) + math.prod(CPU_832_GRID)
CPU_832_PACKED_ROWS = (CPU_832_VALID_ROWS + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
SCOPE = "public_v2_gated_main_packed_dispatch_cpu_only"


class DispatchProofError(ValueError):
    """Could not bind or execute the narrow CPU V2 proof."""


@dataclass(frozen=True)
class CpuBinding:
    backend_cls: type
    impl_cls: type
    block_count: int

    def receipt(self) -> dict[str, object]:
        return {
            "scope": SCOPE,
            "revision": V2_REVISION,
            "gated_blocks_bound": self.block_count,
            "head_shape": [LOCAL_HEADS, vsa.RELEASED_HEAD_DIM],
            "tp_shape_only": SHAPE_PROOF_TP,
            "text_refiner_replaced": False,
            "backend_registered": False,
            "npu_execution_performed": False,
            "service_enabled": False,
        }


# The pinned native producer populates these keys. Unknown keys might select
# another attention/communication path in the generic layer (e.g. MixFusion).
_MAIN_EXTRA = frozenset({
    "cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k",
    "valid_kv_length", "npu_attn_varlen", "laser_input_scale", "gate_compress",
    "vsa_h3_tile_size", "vsa_h3_sparsity", "vsa_h3_ref_policy",
    "vsa_h3_ref_keep_rate", "vsa_h3_prefix_segments",
})


def _cpu_qkv_gate(query, key, value, gate, torch, *, full_832_fixture: bool) -> int:
    if type(query) is not torch.Tensor:
        raise DispatchProofError("expected a CPU query tensor")
    shape = query.shape
    if (len(shape) != 4 or shape[0] != 1 or tuple(shape[2:]) != (LOCAL_HEADS, vsa.RELEASED_HEAD_DIM)
            or shape[1] % ALIGNMENT
            or (shape[1] != CPU_832_PACKED_ROWS if full_832_fixture
                else not vsa.MIN_PACKED_ROWS <= shape[1] <= CPU_MAX_PACKED_ROWS)):
        raise DispatchProofError("expected one CPU packed document at the bounded TP8 head shape")
    for x in (query, key, value, gate):
        if (type(x) is not torch.Tensor or x.device.type != "cpu" or x.layout != torch.strided
                or x.dtype != torch.float16 or x.shape != shape):
            raise DispatchProofError("Q/K/V and the aligned gate projection must be matching CPU strided Half tensors")
    return shape[1]


def _cu_matches(cu, expected, torch) -> bool:
    return (isinstance(cu, torch.Tensor) and cu.device.type == "cpu" and cu.layout == torch.strided
            and cu.dtype == torch.int32 and tuple(cu.shape) == (len(expected),) and cu.tolist() == expected)


def _validate_packed_call(args, torch, *, full_832_fixture: bool) -> None:
    if len(args) != 4:
        raise DispatchProofError("expected pinned BSND call with positional attention metadata")
    query, key, value, meta = args
    if meta is None or any(getattr(meta, f, None) is not None for f in (
        "attn_mask", "joint_attn_mask", "joint_query", "joint_key", "joint_value",
        "full_attn_spans", "query_ranges", "cross_query_mask",
    )) or getattr(meta, "cross_kv_rows_validated", False) or getattr(meta, "cross_pair_mask_validated", False):
        raise DispatchProofError("masks, joint/piecewise/cross attention, and missing metadata are not V2 T2VA")
    extra = getattr(meta, "extra", None)
    if not isinstance(extra, dict) or set(extra) != _MAIN_EXTRA:
        raise DispatchProofError("expected only the pinned single-document V2 main-block metadata")
    if (extra["vsa_h3_tile_size"] != vsa.RELEASED_VSA_TILE_SIZE
            or extra["vsa_h3_sparsity"] != vsa.RELEASED_VSA_SPARSITY
            or extra["vsa_h3_ref_policy"] is not None or extra["vsa_h3_ref_keep_rate"] is not None):
        raise DispatchProofError("expected the V2 tile64/0.8 profile, not a reference or PDD profile")
    total = _cpu_qkv_gate(query, key, value, extra["gate_compress"], torch, full_832_fixture=full_832_fixture)
    layout = getattr(meta, "video_layout", None)
    spans = getattr(layout, "video_spans", ())
    segments = extra["vsa_h3_prefix_segments"]
    if (not isinstance(spans, tuple) or len(spans) != 1 or getattr(spans[0], "role", None) != "target"
            or type(segments) is not tuple or len(segments) != 2
            or any(type(n) is not int or n <= 0 for n in segments)):
        raise DispatchProofError("expected text/audio prefix and exactly one target video span")
    span = spans[0]
    start, grid = getattr(span, "start", None), getattr(span, "latent_grid", None)
    if (type(start) is not int or start != sum(segments) or segments[1] % 2
            or type(grid) is not tuple or len(grid) != 3
            or any(type(n) is not int or n <= 0 for n in grid)):
        raise DispatchProofError("target start/grid and stereo prefix must describe the exact valid rows")
    if full_832_fixture and (grid != CPU_832_GRID or segments != CPU_832_PREFIX):
        raise DispatchProofError("the full CPU fixture requires the exact 832x480/124f grid and text/stereo prefix")
    used = start + math.prod(grid)
    packed = getattr(meta, "packed_padding", None)
    q_len, kv_len = getattr(packed, "q_length", None), getattr(packed, "kv_length", None)
    if (getattr(layout, "used_len", None) != used or not vsa.MIN_PACKED_ROWS <= used <= total < used + ALIGNMENT
            or type(q_len) is not int or type(kv_len) is not int or q_len != used or kv_len != used
            or any(type(extra[k]) is not int or extra[k] != used
                   for k in ("max_seqlen_q", "max_seqlen_k", "valid_kv_length"))):
        raise DispatchProofError("canonical structural suffix lengths disagree with the target extent")
    if (not _cu_matches(getattr(packed, "cu_seqlens_q", None), [0, used], torch)
            or not _cu_matches(getattr(packed, "cu_seqlens_k", None), [0, used], torch)
            or not _cu_matches(extra["cu_seqlens_q"], [0, used, total], torch)
            or not _cu_matches(extra["cu_seqlens_k"], [0, used, total], torch)):
        raise DispatchProofError("cumulative lengths must be [0, valid, physical] with a [0, valid] view")


def _stage_classes(upstream_backend: type, upstream_h3_impl: type, torch, *, full_832_fixture: bool) -> tuple[type, type]:
    # Type-compatible with the H3 impl, but does not construct its CUDA/dense
    # fallback. Its NPU-named entry may only run the CPU simulation here.
    class CpuV2Impl(vsa.MiniMaxH3NpuVSAImpl, upstream_h3_impl):
        def forward(self, query, key, value, attn_metadata=None):
            return self.forward_npu(query, key, value, attn_metadata)

        def forward_npu(self, query, key, value, attn_metadata=None):
            _validate_packed_call((query, key, value, attn_metadata), torch, full_832_fixture=full_832_fixture)
            return super().forward_npu(query, key, value, attn_metadata)

    class CpuV2Backend(upstream_backend):
        @classmethod
        def supports_packed_mask_free(cls) -> bool:
            return True

        @staticmethod
        def get_impl_cls() -> type:
            return CpuV2Impl

        @classmethod
        def validate_available(cls) -> None:
            raise DispatchProofError("CPU dispatch proof cannot be registered or used for serving")

    return CpuV2Backend, CpuV2Impl


def _require_main_layer(layer) -> None:
    if (layer.role != "self" or layer.qkv_layout != "BSND" or layer.causal or layer.use_ring
            or not layer.backend_explicit or layer._schedule_configured or layer._schedule_candidates
            or layer._has_custom_attention or layer.paged_kv_cache_role is not None
            or layer._scheduler_paged_kv or layer._get_active_parallel_strategy().name != "none"
            or layer._kv_cache_dtype not in (None, "float") or layer.allow_fp32_fallback):
        raise DispatchProofError("proof requires explicit local unquantized self attention, without schedule or KV modes")


def bind_cpu_v2_main_blocks(
    transformer: SimpleNamespace, *, release_metadata: bytes, revision: str,
    upstream_backend: type, upstream_h3_impl: type,
    full_832_fixture: bool = False,
) -> CpuBinding:
    """Attach a private test pair after the upstream gate modules exist.

    Uses the native [backend, impl] instance slots; the public snapshot tests
    supply the actual class bodies/methods. Does not instantiate the real
    model or resolve a backend for any other worker. Attach only to dedicated
    synthetic CPU fixtures; discard instances on exit, never reuse as service.
    ``full_832_fixture`` opts into one exact larger CPU geometry instead of the
    tiny default, with the same operator, dtype and per-chunk budget.
    """
    if type(full_832_fixture) is not bool:
        raise DispatchProofError("full_832_fixture must be an explicit bool")
    if (revision != V2_REVISION or not isinstance(release_metadata, bytes)
            or sha256(release_metadata).hexdigest() != RELEASE_METADATA_PINS[V2_CONTRACT_FILENAME][2]):
        raise DispatchProofError("expected exact public FastH3 V2 T2VA release metadata and revision")
    if type(transformer) is not SimpleNamespace:
        raise DispatchProofError("CPU proof accepts only a synthetic transformer namespace")
    if (upstream_backend.get_name() != vsa.RELEASED_SERVING_BACKEND
            or not issubclass(upstream_h3_impl, upstream_backend.get_impl_cls())):
        raise DispatchProofError("expected the pinned FastVideo backend and H3 implementation classes")
    try:
        import torch
    except ImportError as exc:
        raise DispatchProofError("CPU Torch is required for the isolated proof") from exc
    blocks = list(transformer.blocks)
    refiners = list(transformer.token_refiner.blocks)
    if (len(blocks) != MAIN_BLOCKS or not transformer.vsa_gates_enabled or not refiners
            or not all(b.attn.to_gate_compress is None for b in refiners)
            or getattr(transformer.arch, "pdd_steps", None) is not None):
        raise DispatchProofError("expected fifty V2 gated main blocks and an ungated text refiner")
    layers = [block.attn.attention for block in blocks]
    if (len({id(layer) for layer in layers}) != MAIN_BLOCKS
            or {id(b.attn.attention) for b in refiners}.intersection(map(id, layers))):
        raise DispatchProofError("main block ownership must not alias other blocks or the text refiner")
    backend, impl_cls = _stage_classes(upstream_backend, upstream_h3_impl, torch, full_832_fixture=full_832_fixture)
    replacements = []
    for i, (block, layer) in enumerate(zip(blocks, layers, strict=True)):
        _require_main_layer(layer)
        attn = block.attn
        if (block.layer_index != i or layer.prefix != f"blocks.{i}.attn"
                or attn.to_gate_compress is None or attn.vsa_sparsity != vsa.RELEASED_VSA_SPARSITY
                or attn.vsa_tile_size != vsa.RELEASED_VSA_TILE_SIZE
                or (attn.vsa_ref_policy, attn.vsa_ref_keep_rate) != (None, None)
                or layer.attn_backend is not upstream_backend
                or not isinstance(layer.attention, upstream_h3_impl)
                or (layer.head_size, layer.num_heads, layer.num_kv_heads) != (vsa.RELEASED_HEAD_DIM, LOCAL_HEADS, LOCAL_HEADS)
                or layer.softmax_scale != vsa.RELEASED_HEAD_DIM ** -0.5):
            raise DispatchProofError(f"{layer.prefix}: not the expected gated V2 TP8-shaped main attention")
        replacements.append(impl_cls(
            num_heads=layer.num_heads, head_size=layer.head_size, num_kv_heads=layer.num_kv_heads,
            softmax_scale=layer.softmax_scale, prefix=layer.prefix, qkv_layout=layer.qkv_layout,
            backend_kwargs={"precision": "fp16", "fallback_on_error": False},
        ))

    def guard(layer, args):
        _require_main_layer(layer)
        active, active_backend, _ = layer.effective_attention()
        if (active_backend is not backend or type(active) is not impl_cls or active is not layer.attention
                or layer.attn_impl_cls is not impl_cls or layer.sdpa_fallback is not None):
            raise DispatchProofError("paired V2 CPU dispatcher changed after binding")
        # Refuse unsupported metadata before generic dispatch can take a
        # different path. Direct impl calls are checked separately above.
        _validate_packed_call(args, torch, full_832_fixture=full_832_fixture)

    # All fifty were checked before the first replacement. No mutation of
    # backend classes, registry, text refiner, plain H3 or Omni/PDD instances.
    for layer, impl in zip(layers, replacements, strict=True):
        layer.attn_backend = backend
        layer.attn_impl_cls = impl_cls
        layer.attention = impl
        layer.sdpa_fallback = None
        layer.register_forward_pre_hook(guard)
    return CpuBinding(backend, impl_cls, len(layers))
