"""Isolated CPU execution of the pinned public FastH3 V2 dispatch boundary.

Extract only definitions whose dependencies we provide below. No vLLM, NPU,
custom-op registration, weights, service, or distributed group is imported.
Native packing, branch metadata, H3 gate projection handoff, backend capability
and generic Attention dispatch use the vendored method bodies.
"""
from __future__ import annotations

import ast
import functools
import json
import math
import os
import sys
import unittest
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar, Generic, Literal, TypeVar, cast
from unittest.mock import patch

LANE = Path(__file__).resolve().parents[1]
VENDOR = LANE / "upstream_vllm_omni/vllm_omni/diffusion"
H3 = "models/minimax_h3"
sys.path.insert(0, str(LANE))

import upstream_contract as upstream
import v2_native_backend_proof as proof
import v2_native_vsa_adapter as adapter
import vsa_910a_stream_candidate as engine

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None


def _load(relative, namespace, *, names=(), methods=None, constants=()):
    """Compile selected pinned AST definitions, never top-level runtime imports."""
    path = VENDOR / relative
    tree = ast.parse(path.read_bytes(), filename=str(path))
    wanted = set(names) | set(constants) | set(methods or {})
    seen = set()
    body = [ast.parse("from __future__ import annotations").body[0]]
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            key = node.name
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            key = node.target.id
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
        else:
            continue
        if key not in wanted:
            continue
        seen.add(key)
        if key in (methods or {}):
            selected = set(methods[key])
            node.body = [child for child in node.body if isinstance(child, (ast.Assign, ast.AnnAssign))
                         or (isinstance(child, ast.FunctionDef) and child.name in selected)]
            if selected != {child.name for child in node.body if isinstance(child, ast.FunctionDef)}:
                raise AssertionError(f"source methods changed: {relative}:{key}")
        body.append(node)
    if seen != wanted:
        raise AssertionError(f"source definitions changed: {relative}: {wanted - seen}")
    module = ModuleType(f"_h3_v2_cpu_{path.stem}")
    vars(module).update(namespace)
    with patch.dict(sys.modules, {module.__name__: module}):
        exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(path), "exec"), vars(module))
    return module


def _full_shape_oracle(tensors, rows):
    """Public tile geometry and an independent sampled FP64 sparse/gate oracle."""
    tiles = _load("attention/ops/video_tiles.py", dict(torch=torch, math=math, functools=functools), names=(
        "get_tile_partition_indices", "construct_variable_block_sizes", "get_non_pad_index",
    ))
    h3 = _load(f"{H3}/attention/fastvideo_h3.py", dict(
        torch=torch, math=math, functools=functools,
        get_tile_partition_indices=tiles.get_tile_partition_indices,
        construct_variable_block_sizes=tiles.construct_variable_block_sizes,
        get_non_pad_index=tiles.get_non_pad_index,
    ), names=("_get_h3_tile_metadata",))
    road = h3._get_h3_tile_metadata((49, 414), (37, 15, 26), torch.device("cpu"))
    permutation, sizes, non_pad, untile, prefix_blocks, video_blocks = road
    permutation, sizes = permutation.numpy(), sizes.numpy()
    groups = np.split(permutation, np.cumsum(sizes)[:-1])
    block_of_row = np.empty(permutation.shape, dtype=np.int64)
    block_of_row[permutation] = np.repeat(np.arange(len(groups)), sizes)
    q, k, v, g = (x[:14893].numpy() for x in tensors)
    scale = 128 ** -0.5
    keep = math.ceil((1.0 - 0.8) * video_blocks)
    rows_and_heads = (len(rows), 7, 128)
    half = np.empty(rows_and_heads, dtype=np.float16)
    unrounded = np.empty(rows_and_heads, dtype=np.float64)
    ungated = np.empty_like(half)
    selected_only_gate = np.empty_like(half)
    keys_by_head_block = {}
    min_margin = math.inf

    def softmax(x):
        w = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return w / np.sum(w, axis=-1, keepdims=True)

    for h in range(7):
        qh, kh, vh = (x[:, h].astype(np.float64) for x in (q, k, v))
        qp, kp, vp = (np.stack([a[idx].mean(axis=0) for idx in groups]) for a in (qh, kh, vh))
        for i, r in enumerate(rows):
            block = block_of_row[r]
            scores = (qp[block] @ kp.T) * scale
            if block < prefix_blocks:
                selected = np.arange(len(groups))
            else:
                ordered = np.argsort(-scores[prefix_blocks:], kind="stable") + prefix_blocks
                min_margin = min(min_margin, float(scores[ordered[keep - 1]] - scores[ordered[keep]]))
                selected = np.r_[np.arange(prefix_blocks), ordered[:keep]]
            indices = keys_by_head_block.setdefault((h, int(block)), np.concatenate([groups[b] for b in selected]))
            core = softmax((qh[r] @ kh[indices].T) * scale) @ vh[indices]
            comp = softmax(scores) @ vp  # all pools, including dropped video keys
            ungated[i, h] = core.astype(np.float16)
            # Half core and Half compressed; then the Half multiply and Half add.
            half[i, h] = ungated[i, h] + g[r, h] * comp.astype(np.float16)
            masked_comp = softmax(scores[selected]) @ vp[selected]
            selected_only_gate[i, h] = ungated[i, h] + g[r, h] * masked_comp.astype(np.float16)
            unrounded[i, h] = core + g[r, h].astype(np.float64) * comp
    return SimpleNamespace(partition=permutation, sizes=sizes, non_pad=non_pad.numpy(), untile=untile.numpy(),
                           keep=keep, half=half, unrounded=unrounded, ungated=ungated,
                           selected_only_gate=selected_only_gate, keys=keys_by_head_block, min_margin=min_margin)


class _DenseSentinel:
    def __init__(self, **_kwargs):
        pass

    def forward_npu(self, *_args):
        raise AssertionError("dense fallback reached the V2 gated path")

    forward = forward_npu


class _LocalStrategy:
    name = "none"

    def pre_attention(self, q, k, v, metadata):
        return q, k, v, metadata, None

    def post_attention(self, output, context):
        if context is not None:
            raise AssertionError("unexpected parallel context")
        return output


class _ProjectionFixture:
    def __init__(self, gate):
        self.gate = gate
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return (self.gate.reshape(x.shape[0], -1), None)


@unittest.skipIf(torch is None, "CPU Torch and NumPy required for native-source proof")
class NativeDispatchProofTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        upstream.verify_vendored_upstreams()
        platform = SimpleNamespace(is_cuda=lambda: False, is_npu=lambda: True, is_rocm=lambda: False)
        base_ns = dict(torch=torch, nn=torch.nn, np=np, math=math, Any=Any, cast=cast,
                       current_omni_platform=platform, is_forward_context_available=lambda: False)
        abstract = _load("attention/backends/abstract.py", base_ns | dict(
            ABC=ABC, abstractmethod=abstractmethod, dataclass=dataclass, field=field, Generic=Generic,
            Literal=Literal, TypeVar=TypeVar,
        ), names=("AttentionBackend", "AttentionMetadata", "AttentionImpl", "PackedPaddingMetadata",
                  "VideoTokenLayout", "VideoTokenSpan"), constants=("T",))
        common = base_ns | {name: getattr(abstract, name) for name in (
            "AttentionBackend", "AttentionImpl", "AttentionMetadata", "PackedPaddingMetadata",
            "VideoTokenLayout", "VideoTokenSpan",
        )}
        cls.abi = abstract
        fast = _load("attention/backends/fastvideo_vsa.py", common | dict(
            logger=SimpleNamespace(warning=lambda *_: None), SDPAImpl=_DenseSentinel,
        ), names=("FastVideoVSABackend", "FastVideoVSAImpl"))
        cls.original_backend = fast.FastVideoVSABackend
        impl_module = _load(f"{H3}/attention/fastvideo_h3.py", common | dict(
            FastVideoVSAImpl=fast.FastVideoVSAImpl,
        ), names=("MiniMaxH3VSAImpl",))
        cls.original_impl = impl_module.MiniMaxH3VSAImpl
        cls.attention = _load("attention/layer.py", common | dict(
            replace=replace, REFERENCE_ISOLATION="reference_isolation", MIXFUSION_PLAN_KEY="mixfusion_plan",
        ), names=("_select_impl_cls",), methods={"Attention": (
            "_get_active_parallel_strategy", "_active_paged_kv_adapter", "_effective_kv_cache_dtype",
            "_with_kv_cache_dtype", "forward", "_forward_impl", "_ulysses_ce_overlap_chunks",
            "_run_local_attention", "effective_attention", "_assert_metadata_compatible",
        )})
        cls.blocks = _load(f"{H3}/minimax_h3_blocks.py", common, names=(
            "_ring_sequence_parallel_is_active", "_attention_isolates_packed_requests",
            "_candidate_excludes_packed_padding", "_fasth3_requires_vsa_candidate",
        ), constants=("MINIMAX_H3_LASER_INPUT_SCALE",), methods={"MiniMaxH3Attention": (
            "_run_packed_attention", "forward",
        )})
        cls.packer = _load(f"{H3}/packed_sequence.py", common, names=(
            "minimax_h3_packed_sequence", "_resolve_padded_seq_len", "_keyframe_cond_frame_indices",
            "_resolve_keyframe_frame_indices", "_axis_from_sqrt_area", "_video_t_grid", "_temporal_position_span",
        ), constants=("MINIMAX_H3_FL2VA_KEYFRAME_SIGNATURES", "MINIMAX_H3_TEXT_ID", "MINIMAX_H3_IMGVID_COND_ID",
                      "MINIMAX_H3_AUDIO_FIRST_ID", "MINIMAX_H3_AUDIO_ID", "MINIMAX_H3_VIDEO_FIRST_ID",
                      "MINIMAX_H3_VIDEO_ID", "MINIMAX_H3_VIDEO_LAST_ID", "MINIMAX_H3_PAD_ID",
                      "MINIMAX_H3_SEQ_ALIGN", "_PATCH_H", "_PATCH_W", "_FRAME_RESCALE", "_T_GROUP",
                      "_FRAME_PER_TOKEN", "_INTERP"))
        cls.branch = _load(f"{H3}/denoise_loop.py", common, methods={"MiniMaxH3DenoiseBranch": ("__init__",)},
                           constants=("MINIMAX_H3_VIDEO_ROW_WIDTH", "MINIMAX_H3_AUDIO_ROW_WIDTH"))
        cls.metadata = (LANE / "release_metadata" / upstream.V2_CONTRACT_FILENAME).read_bytes()

    def _make_attention(self, prefix, role="self"):
        # These instance slots are normally filled by Attention.__init__ after
        # platform selection. Importing the platform/selector is not in scope.
        layer = self.attention.Attention()
        strategy = _LocalStrategy()
        size = adapter.RELEASED_HEAD_DIM
        heads = proof.LOCAL_HEADS
        args = dict(num_heads=heads, num_kv_heads=heads, head_size=size, softmax_scale=size ** -0.5,
                    causal=False, qkv_layout="BSND", prefix=prefix)
        impl_cls = self.attention._select_impl_cls(self.original_backend, {"FASTVIDEO_VSA": self.original_impl})
        impl = impl_cls(**args, backend_kwargs={"block_size": (4, 8, 8)})
        # Baseline SDPA and fake SDPA shared fallback are tripwires, not substitutes.
        for key, value in (args | dict(
            role=role, attn_backend=self.original_backend, attn_impl_cls=impl_cls, attention=impl,
            sdpa_fallback=_DenseSentinel(), attn_spec=None, backend_explicit=True,
            use_ring=False, paged_kv_cache_role=None, skip_sequence_parallel=role != "self",
            allow_fp32_fallback=False, _explicit_cross_contract=False,
            _kv_cache_dtype=None, _schedule_candidates={}, parallel_strategy=strategy, _no_parallel_strategy=strategy,
        )).items():
            setattr(layer, key, value)
        attn = self.blocks.MiniMaxH3Attention()
        attn.attention = layer
        attn.num_heads, attn.head_dim = heads, size
        attn.to_gate_compress = None
        attn.vdn = None
        attn.vsa_sparsity = adapter.RELEASED_VSA_SPARSITY if role == "self" else None
        attn.vsa_tile_size = adapter.RELEASED_VSA_TILE_SIZE
        attn.vsa_ref_policy = attn.vsa_ref_keep_rate = None
        attn.out_proj = lambda out: (out, None)
        return attn

    def _fixture(self):
        blocks = [SimpleNamespace(layer_index=i, attn=self._make_attention(f"blocks.{i}.attn"))
                  for i in range(proof.MAIN_BLOCKS)]
        for block in blocks:
            block.attn.to_gate_compress = _ProjectionFixture(torch.empty(0, device="cpu"))
        refiners = [SimpleNamespace(attn=self._make_attention(f"token_refiner.blocks.{i}.attn", "minimax_h3.token_refiner"))
                    for i in range(2)]
        return SimpleNamespace(blocks=blocks, token_refiner=SimpleNamespace(blocks=refiners),
                               vsa_gates_enabled=True, arch=SimpleNamespace(pdd_steps=None))

    def _bind(self, fixture, **changes):
        return proof.bind_cpu_v2_main_blocks(fixture, **(dict(
            release_metadata=self.metadata, revision=upstream.V2_REVISION,
            upstream_backend=self.original_backend, upstream_h3_impl=self.original_impl,
        ) | changes))

    def _native_layout(self, *, prompt=17, audio_t=8, grid=(5, 5, 5)):
        f, h, w = grid
        pack = self.packer.minimax_h3_packed_sequence(text_len=prompt, audio_t=audio_t, latent_t=f,
                                                     latent_h=2*h, latent_w=2*w, include_keyframe_cond=False)
        branch = self.branch.MiniMaxH3DenoiseBranch(
            packed=pack, text_embeddings=torch.zeros((prompt, 4), dtype=torch.float16, device="cpu"),
            token_tags=pack["token_tags"], device=torch.device("cpu"),
        )
        psp = branch.static_kwargs["packed_seq_params"]
        span = branch.static_kwargs["video_token_layout"]
        args = dict(cu_seqlens=psp["cu_seqlens_q"], max_seqlen=psp["max_seqlen_q"], packed_total=branch.seq_len,
                    num_requests=psp["num_requests"], vsa_prefix_segments=psp["vsa_prefix_segments"], video_layout=span,
                    rope_table=None)
        self.assertEqual(args["max_seqlen"], prompt + 2*audio_t + math.prod(grid))
        self.assertEqual(args["vsa_prefix_segments"], (prompt, 2*audio_t))
        self.assertTrue((pack["token_tags"][branch.used_len:] == -1).all())
        self.assertTrue((pack["document_id"][branch.used_len:] == 1).all())
        self.assertEqual(args["packed_total"] % proof.ALIGNMENT, 0)
        return args

    def _qkv_and_gate(self, total):
        rng = torch.Generator(device="cpu").manual_seed(6301)
        shape = (total, proof.LOCAL_HEADS, adapter.RELEASED_HEAD_DIM)
        return tuple(torch.randn(shape, dtype=torch.float32, generator=rng, device="cpu").half() * 0.25
                     for _ in range(4))

    def _run_block(self, attn, layout, tensors):
        q, k, v, gate = tensors
        attn._project_qkv = lambda *unused: (q, k, v, None, None)
        attn.to_gate_compress = _ProjectionFixture(gate)
        return attn(q.flatten(1), **layout).reshape(q.shape)

    def test_impl_override_alone_keeps_mask_and_refuses_padded_native_call(self):
        attn = self._fixture().blocks[0].attn
        layer = attn.attention
        subclass = adapter.stage_npu_provider(self.original_impl)
        layer.attn_impl_cls = subclass
        layer.attention = subclass(num_heads=proof.LOCAL_HEADS, head_size=128, softmax_scale=128 ** -0.5)
        metadata = []
        layer.register_forward_pre_hook(lambda _, args: metadata.append(args[3]))
        layout = self._native_layout()
        with self.assertRaisesRegex(ValueError, "does not support attn_mask"):
            self._run_block(attn, layout, self._qkv_and_gate(layout["packed_total"]))
        self.assertIs(layer.effective_attention()[1], self.original_backend)
        self.assertIsNone(metadata[0].packed_padding)
        self.assertEqual(metadata[0].attn_mask.shape, (1, layout["packed_total"]))
        self.assertEqual(int(metadata[0].attn_mask.sum()), layout["max_seqlen"])
        self.assertIsNone(layer.attention.last_npu_vsa_receipt)

    def test_all_50_pair_bindings_leave_text_and_other_instances_untouched(self):
        fixture, other = self._fixture(), self._fixture()
        untouched = [b.attn.attention for b in fixture.token_refiner.blocks + other.blocks]
        old = [layer.effective_attention() for layer in untouched]
        binding = self._bind(fixture)
        self.assertEqual(binding.receipt(), dict(
            scope=proof.SCOPE, revision=upstream.V2_REVISION, gated_blocks_bound=50, head_shape=[7, 128],
            tp_shape_only=8, text_refiner_replaced=False, backend_registered=False,
            npu_execution_performed=False, service_enabled=False,
        ))
        self.assertEqual([layer.effective_attention() for layer in untouched], old)
        self.assertFalse(self.original_backend.supports_packed_mask_free())
        self.assertIs(self.original_backend.get_impl_cls(), self.original_impl.__bases__[0])
        self.assertIs(self.attention._select_impl_cls(binding.backend_cls, None), binding.impl_cls)
        with self.assertRaisesRegex(proof.DispatchProofError, "cannot be registered"):
            binding.backend_cls.validate_available()
        for block in fixture.blocks:
            layer = block.attn.attention
            impl, backend, _ = layer.effective_attention()
            self.assertIs(backend, binding.backend_cls)
            self.assertIs(type(impl), binding.impl_cls)
            self.assertFalse(backend.supports_multi_doc_packed_varlen())
            self.assertIsNone(layer.sdpa_fallback)
            self.assertIsNone(impl.last_npu_vsa_receipt)  # bound != executed
            candidate = SimpleNamespace(backend_cls=backend, spec=None)
            self.assertIsNone(self.blocks._candidate_excludes_packed_padding(candidate))
            self.assertIsNone(self.blocks._fasth3_requires_vsa_candidate(candidate))

    def test_pinned_pipeline_metadata_masks_only_suffix_and_uses_the_gate(self):
        fixture = self._fixture()
        self._bind(fixture)
        attn = fixture.blocks[0].attn
        layer = attn.attention
        layout = self._native_layout()
        total, used = layout["packed_total"], layout["max_seqlen"]
        self.assertEqual((used, total), (158, 192))
        tensors = self._qkv_and_gate(total)
        snapshots = []
        layer.register_forward_pre_hook(lambda _, args: snapshots.append(args[3]))
        with torch.inference_mode(), patch.object(engine, "stream_vsa_forward", wraps=engine.stream_vsa_forward) as stream:
            a = self._run_block(attn, layout, tensors)
            self.assertEqual(attn.to_gate_compress.calls, 1)
            q, k, v, gate, structure, plan = stream.call_args.args
            for sliced, original in zip((q, k, v, gate), tensors, strict=True):
                self.assertTrue(torch.equal(sliced.squeeze(0), original[:used]))
            self.assertEqual((structure.rows, structure.video_blocks, structure.topk, plan.heads), (158, 8, 2, 7))
            padded = tuple(t.clone() for t in tensors)
            for tensor in padded:
                tensor[used:] = float("nan")  # must be sliced before any attention arithmetic
            b = self._run_block(attn, layout, padded)
            without_gate = self._run_block(attn, layout, (*tensors[:3], torch.zeros_like(tensors[3])))
            self.assertEqual(stream.call_count, 3)
        for meta in snapshots:
            self.assertIsNone(meta.attn_mask)
            self.assertIsInstance(meta.packed_padding, self.abi.PackedPaddingMetadata)
            self.assertEqual((meta.packed_padding.q_length, meta.packed_padding.kv_length), (used, used))
            self.assertEqual(meta.packed_padding.cu_seqlens_q.tolist(), [0, used])
            self.assertEqual(meta.extra["cu_seqlens_q"].tolist(), [0, used, total])
        self.assertTrue(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))
        self.assertTrue(torch.equal(a[used:].view(torch.int16), torch.zeros_like(a[used:], dtype=torch.int16)))
        self.assertGreater(int(torch.count_nonzero(a[:used] != without_gate[:used])), 0)
        receipt = layer.attention.last_npu_vsa_receipt
        self.assertFalse(receipt["claims"]["npu_execution_performed"])
        self.assertEqual(receipt["runtime"]["dispatch_label"], "cpu-simulation")
        self.assertTrue(receipt["packed_padding"]["restored"])

    def test_aligned_document_still_carries_packed_metadata_without_restore(self):
        fixture = self._fixture()
        self._bind(fixture)
        attn = fixture.blocks[-1].attn
        layout = self._native_layout(prompt=19, audio_t=24)
        self.assertEqual((layout["packed_total"], layout["max_seqlen"]), (192, 192))
        with torch.inference_mode():
            out = self._run_block(attn, layout, self._qkv_and_gate(192))
        self.assertEqual(tuple(out.shape), (192, 7, 128))
        self.assertFalse(attn.attention.attention.last_npu_vsa_receipt["packed_padding"]["restored"])

    def test_missing_final_gate_and_wrong_release_refused_before_any_binding(self):
        fixture = self._fixture()
        first = fixture.blocks[0].attn.attention
        baseline = first.effective_attention()
        for case in ({"revision": "not-v2"}, {"release_metadata": self.metadata + b"\n"}):
            with self.subTest(case=tuple(case)), self.assertRaisesRegex(proof.DispatchProofError, "exact public"):
                self._bind(fixture, **case)
            self.assertEqual(first.effective_attention(), baseline)
        fixture.blocks[-1].attn.to_gate_compress = None
        with self.assertRaisesRegex(proof.DispatchProofError, r"blocks.49.attn"):
            self._bind(fixture)
        self.assertEqual(first.effective_attention(), baseline)
        self.assertFalse(first._forward_pre_hooks)

    def test_non_local_schedule_quantization_or_pdd_cannot_bind(self):
        for attr, value in (("use_ring", True), ("_scheduler_paged_kv", True), ("_schedule_configured", True),
                            ("_kv_cache_dtype", "fp8"), ("_has_custom_attention", True),
                            ("parallel_strategy", SimpleNamespace(name="ulysses"))):
            fixture = self._fixture()
            setattr(fixture.blocks[0].attn.attention, attr, value)
            with self.subTest(attr=attr), self.assertRaises(proof.DispatchProofError):
                self._bind(fixture)
        fixture = self._fixture()
        fixture.arch.pdd_steps = 32
        with self.assertRaises(proof.DispatchProofError):
            self._bind(fixture)

    def test_inconsistent_suffix_multidoc_and_wrong_dtype_fail_before_engine(self):
        fixture = self._fixture()
        self._bind(fixture)
        attn = fixture.blocks[0].attn
        layout = self._native_layout()
        total, used = layout["packed_total"], layout["max_seqlen"]
        tensors = self._qkv_and_gate(total)
        invalid = ({"cu_seqlens": torch.tensor([1, used, total], dtype=torch.int32, device="cpu")},
                   {"cu_seqlens": torch.tensor([0, used, total], dtype=torch.int64, device="cpu")},
                   {"max_seqlen": used - 1}, {"num_requests": 2}, {"vsa_prefix_segments": (10, 8)})
        with patch.object(engine, "stream_vsa_forward", side_effect=AssertionError("engine called")) as stream:
            for changes in invalid:
                with self.subTest(changes=tuple(changes)), self.assertRaises(ValueError):
                    self._run_block(attn, layout | changes, tensors)
            for wrong in (tensors[0].bfloat16(), torch.empty(tensors[0].shape, dtype=torch.float16, device="meta")):
                with self.assertRaisesRegex(proof.DispatchProofError, "matching CPU"):
                    self._run_block(attn, layout, (wrong, *tensors[1:]))
            stream.assert_not_called()
        self.assertIsNone(attn.attention.attention.last_npu_vsa_receipt)

    def test_default_and_full_cpu_geometries_do_not_overlap(self):
        small = self._fixture()
        self._bind(small)
        native = self._native_layout(prompt=49, audio_t=207, grid=(37, 15, 26))
        self.assertEqual((native["max_seqlen"], native["packed_total"]), (14893, 14912))
        large = self._fixture()
        self._bind(large, full_832_fixture=True)
        with patch.object(engine, "stream_vsa_forward", side_effect=AssertionError("engine called")) as stream:
            # Use expanded views and call the impl directly to avoid a real
            # long gate projection in a rejection test.
            row = torch.zeros((1, 7, 128), dtype=torch.float16, device="cpu")
            q = row.expand(14912, -1, -1)[None]
            wrong_grid = self._native_layout(prompt=49, audio_t=207, grid=(37, 26, 15))
            self.assertEqual(wrong_grid["packed_total"], 14912)

            def make_meta(layout):
                cu = layout["cu_seqlens"]
                return self.abi.AttentionMetadata(
                    packed_padding=self.abi.PackedPaddingMetadata(
                        q_length=14893, kv_length=14893, cu_seqlens_q=cu[:2], cu_seqlens_k=cu[:2]),
                    video_layout=layout["video_layout"],
                    extra={"cu_seqlens_q": cu, "cu_seqlens_k": cu, "max_seqlen_q": 14893,
                           "max_seqlen_k": 14893, "valid_kv_length": 14893, "npu_attn_varlen": True,
                           "laser_input_scale": self.blocks.MINIMAX_H3_LASER_INPUT_SCALE,
                           "gate_compress": q, "vsa_h3_tile_size": 64, "vsa_h3_sparsity": 0.8,
                           "vsa_h3_ref_policy": None, "vsa_h3_ref_keep_rate": None,
                           "vsa_h3_prefix_segments": (49, 414)},
                )

            with self.assertRaisesRegex(proof.DispatchProofError, "bounded TP8 head shape"):
                small.blocks[0].attn.attention.attention.forward_npu(q, q, q, make_meta(native))
            with self.assertRaisesRegex(proof.DispatchProofError, "bounded TP8 head shape"):
                tiny = self._native_layout()
                self._run_block(large.blocks[0].attn, tiny, self._qkv_and_gate(tiny["packed_total"]))
            with self.assertRaisesRegex(proof.DispatchProofError, "exact 832x480/124f grid"):
                large.blocks[0].attn.attention.attention.forward_npu(q, q, q, make_meta(wrong_grid))
            stream.assert_not_called()

    def test_r324_target_geometry_from_native_pack_is_plan_only(self):
        # 864x480/124f planning example, not a real request: 49 synthetic text
        # rows; audio length rounded on the documented 40 Hz, 24 fps axes.
        geometry = engine.latent_geometry(480, 864, 124)
        layout = self._native_layout(prompt=49, audio_t=round(124 / 24 * 40), grid=geometry.video_shape)
        used, total = layout["max_seqlen"], layout["packed_total"]
        self.assertEqual((geometry.video_rows, used, total), (14985, 15448, 15488))
        self.assertEqual(layout["vsa_prefix_segments"], (49, 414))
        self.assertEqual(layout["cu_seqlens"].tolist(), [0, 15448, 15488])
        tiled = engine.build_tile64_layout(geometry.video_shape, layout["vsa_prefix_segments"], 0.8)
        self.assertEqual((tiled.prefix_blocks, tiled.video_blocks, tiled.topk), (8, 280, 56))
        plan = engine.plan_stream(tiled, proof.LOCAL_HEADS, 128, temp_budget_bytes=64 << 20)
        self.assertTrue(plan.receipt()["within_budget"])
        self.assertEqual(plan.total_units, 7 * (8 + 280))

    @unittest.skipUnless(os.environ.get("H3_V2_CPU_FULL_832") == "1", "opt-in synthetic 832x480 CPU block")
    def test_full_832_geometry_one_cpu_block_with_sampled_fp64(self):
        fixture = self._fixture()
        binding = self._bind(fixture, full_832_fixture=True)
        attn = fixture.blocks[0].attn
        layer = attn.attention
        geom = engine.latent_geometry(480, 832, 124)
        native = self._native_layout(prompt=49, audio_t=207, grid=geom.video_shape)
        used, physical = native["max_seqlen"], native["packed_total"]
        self.assertEqual((geom.video_shape, geom.video_rows, used, physical), ((37, 15, 26), 14430, 14893, 14912))
        self.assertEqual(native["cu_seqlens"].tolist(), [0, used, physical])
        self.assertEqual(native["vsa_prefix_segments"], (49, 414))
        tensors = self._qkv_and_gate(physical)
        probes = (0, 48, 49, 112, 462, 463, 466, 488, 852, 853, 14496, 14892)
        oracle = _full_shape_oracle(tensors, probes)
        self.assertEqual((oracle.keep, len(oracle.sizes)), (56, 288))
        self.assertGreater(oracle.min_margin, 0.0)
        original_engine = engine.stream_vsa_forward
        original_gather = engine._attend_gather
        engine_calls, metadata = [], []
        layer.register_forward_pre_hook(lambda _, args: metadata.append(args[3]))

        def check_engine(q, k, v, gate, tiled, plan):
            for got, entire in zip((q, k, v, gate), tensors, strict=True):
                self.assertEqual((tuple(got.shape), got.dtype, got.device.type), ((1, used, 7, 128), torch.float16, "cpu"))
                # Same owning valid-prefix view; no padded input can enter.
                self.assertEqual(got.data_ptr(), entire.data_ptr())
                self.assertEqual(got.stride()[1:], entire.stride())
            self.assertEqual((tiled.prefix_blocks, tiled.video_blocks, tiled.topk), (8, 280, 56))
            for array, expected in ((tiled.partition, oracle.partition), (tiled.sizes, oracle.sizes),
                                    (tiled.non_pad, oracle.non_pad), (tiled.untile, oracle.untile)):
                np.testing.assert_array_equal(array, expected)
            self.assertEqual(plan.total_units, 2016)
            self.assertEqual(plan.temp_budget_bytes, 64 << 20)
            self.assertEqual(plan.unit_strategy_counts, {"gather": 2016, "stream": 0})
            pending = iter(plan.chunks)
            inspected = set()

            def check_gather(queries, indices, valid, key, value, head, scale):
                chunk = next(pending)
                self.assertEqual(head, chunk.head)
                self.assertEqual(tuple(queries.shape), (chunk.query_blocks, chunk.query_rows_max, 128))
                self.assertEqual(tuple(indices.shape), (chunk.query_blocks, chunk.selected_rows_max))
                self.assertEqual(tuple(valid.shape), tuple(indices.shape))
                self.assertLess(queries.shape[0] * queries.shape[1], used)
                self.assertLessEqual(chunk.temporary_bytes, plan.temp_budget_bytes)
                for offset, block in enumerate(range(chunk.query_block_start, chunk.query_block_stop)):
                    sample = head, block
                    if sample in oracle.keys:
                        actual = indices[offset, valid[offset]].numpy()
                        np.testing.assert_array_equal(np.sort(actual), np.sort(oracle.keys[sample]))
                        inspected.add(sample)
                return original_gather(queries, indices, valid, key, value, head, scale)

            with patch.object(engine, "_attend_gather", new=check_gather):
                result = original_engine(q, k, v, gate, tiled, plan)
            self.assertIsNone(next(pending, None))
            self.assertEqual(inspected, set(oracle.keys))
            self.assertEqual(result.receipt["cells"]["materialised_gather_cells"], plan.total_gather_cells)
            self.assertEqual(result.receipt["cells"]["block_score_cells"], 7 * 288 * 288)
            self.assertEqual(result.receipt["cells"]["gathered_units"], 2016)
            self.assertTrue(result.receipt["structure"]["gate_over_all_pools_per_head"])
            self.assertFalse(result.receipt["structure"]["dense_fallback_used"])
            engine_calls.append(result.receipt)
            return result

        with torch.inference_mode(), patch.object(engine, "stream_vsa_forward", new=check_engine):
            baseline = self._run_block(attn, native, tensors)
            for t in tensors:
                t[used:] = float("nan")
            poisoned_suffix = self._run_block(attn, native, tensors)
        self.assertEqual(attn.to_gate_compress.calls, 1)  # each call used its own projection fixture
        self.assertEqual(len(engine_calls), 2)
        self.assertEqual(engine_calls[0]["cells"], engine_calls[1]["cells"])
        self.assertEqual(tuple(baseline.shape), (physical, 7, 128))
        self.assertTrue(torch.isfinite(baseline).all())
        self.assertTrue(torch.equal(baseline.view(torch.int16), poisoned_suffix.view(torch.int16)))
        self.assertEqual(int(torch.count_nonzero(baseline[used:].view(torch.int16))), 0)
        for meta in metadata:
            self.assertIsNone(meta.attn_mask)
            self.assertEqual(meta.packed_padding.cu_seqlens_q.tolist(), [0, used])
            self.assertEqual(meta.packed_padding.cu_seqlens_k.tolist(), [0, used])
        self.assertFalse(layer.attention.last_npu_vsa_receipt["claims"]["npu_execution_performed"])
        self.assertTrue(layer.attention.last_npu_vsa_receipt["packed_padding"]["restored"])
        for other in fixture.blocks[1:]:
            self.assertIsNone(other.attn.attention.attention.last_npu_vsa_receipt)

        sample = baseline[list(probes)].numpy()
        max_abs = float(np.max(np.abs(sample.astype(np.float64) - oracle.unrounded)))
        half_error = float(np.max(np.abs(sample.astype(np.float64) - oracle.half.astype(np.float64))))
        # The differential must be far smaller than either wrong gate rule.
        no_gate_abs = float(np.max(np.abs(sample.astype(np.float64) - oracle.ungated.astype(np.float64))))
        masked_gate_abs = float(np.max(np.abs(sample.astype(np.float64) - oracle.selected_only_gate.astype(np.float64))))
        words = sample.view(np.uint16)
        self.assertGreater(min(no_gate_abs, masked_gate_abs), half_error * 10)
        # Local synthetic math sanity only; not permission to adopt any threshold on 910A.
        self.assertLessEqual(max_abs, 2 ** -12)
        stats = engine_calls[0]
        print("H3_V2_FULL_CPU " + json.dumps({
            "scope": "one_synthetic_cpu_attention_block_not_910a_or_cuda_kernel",
            "shape": [1, physical, 7, 128], "valid_rows": used, "pad_rows": physical - used,
            "output_sha256": sha256(baseline.numpy().tobytes()).hexdigest(),
            "pad_nan_ab_matched": True, "assumed_tp_shape_only": binding.receipt()["tp_shape_only"],
            "sample_rows": list(probes), "sampled_head_blocks_with_exact_selected_sets": len(oracle.keys),
            "sampled_words": sample.size, "half_words_differ": int(np.count_nonzero(words != oracle.half.view(np.uint16))),
            "max_abs_vs_fp64": max_abs, "max_abs_vs_rounded_fp64": half_error,
            "no_gate_words_differ": int(np.count_nonzero(words != oracle.ungated.view(np.uint16))),
            "selected_only_gate_words_differ": int(np.count_nonzero(words != oracle.selected_only_gate.view(np.uint16))),
            "min_sampled_topk_gap": oracle.min_margin, "plan_budget": stats["budget"],
            "plan_chunks": len(stats["plan"]["actions"]), "cells": stats["cells"],
            "largest_gather_logit_rectangle_cells": max(a["materialised_logit_cells"] for a in stats["structure"]["actions"]),
            "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        }, sort_keys=True), flush=True)

    def test_provider_error_propagates_without_dense_retry(self):
        fixture = self._fixture()
        self._bind(fixture)
        attn = fixture.blocks[0].attn
        layout = self._native_layout()
        with patch.object(engine, "stream_vsa_forward", side_effect=RuntimeError("sentinel sparse failure")) as stream:
            with self.assertRaisesRegex(RuntimeError, "sentinel sparse failure"):
                self._run_block(attn, layout, self._qkv_and_gate(layout["packed_total"]))
            stream.assert_called_once()
        self.assertIsNone(attn.attention.attention.last_npu_vsa_receipt)

    def test_original_serving_contract_still_refuses_missing_cuda_provider(self):
        schedule = _load("sched/sigma_schedule.py", dict(math=math, dataclass=dataclass),
                         names=("DMD2SigmaSchedule",), constants=("BASE_SCHEDULE_KEY",))
        import_attempts, did_resolve = [], []

        def import_missing(name):
            import_attempts.append(name)
            raise ImportError("fixture has no CUDA fastvideo dependency")

        provider = _load("attention/ops/block_sparse.py", dict(
            torch=torch, functools=functools, importlib=SimpleNamespace(import_module=import_missing),
        ), names=("resolve_block_sparse_provider", "require_fastvideo_sparse"))

        def trace_resolve(name, precision, device, dtype, head_size, *, block_size):
            did_resolve.append((name, precision, device.type, dtype, head_size, block_size))
            return provider.resolve_block_sparse_provider(name, precision, device, dtype, head_size, block_size)

        spec_module = _load(f"{H3}/fasth3_checkpoint.py", dict(
            torch=torch, DMD2SigmaSchedule=schedule.DMD2SigmaSchedule, dataclass=dataclass,
            ClassVar=ClassVar, FASTH3_V2=object(), get_local_device=lambda: torch.device("cpu"),
            resolve_block_sparse_provider=trace_resolve, require_fastvideo_sparse=provider.require_fastvideo_sparse,
        ), names=("FastH3CheckpointSpec", "check_base_vsa_provider", "_resolve_vsa_provider"),
           constants=("FASTH3_V2_MODEL_ID", "FASTH3_V2_BASE_SCHEDULE", "_H3_ATTENTION_DTYPE"))
        parsed = spec_module.FastH3CheckpointSpec.from_metadata(json.loads(self.metadata))
        attention = SimpleNamespace(backend="FASTVIDEO_VSA", fastvideo_vsa_topk=None,
                                    fastvideo_vsa_provider="auto", fastvideo_vsa_precision="bf16")
        config = SimpleNamespace(lora_path=None, parallel_config=SimpleNamespace(ring_degree=1, allgather_degree=1),
                                 diffusion_attention_config=SimpleNamespace(resolve_with_source=lambda _: (attention, None)))
        with self.assertRaisesRegex(ValueError, "cannot run its base attention: FastVideo tile64 requires fastvideo-kernel"):
            parsed.check_serving_contract(partition="fl2va", od_config=config)
        self.assertEqual(did_resolve, [("auto", "bf16", "cpu", torch.bfloat16, 128, 64)])
        self.assertEqual(import_attempts, ["fastvideo_kernel.block_sparse_attn"])


if __name__ == "__main__":
    unittest.main()
