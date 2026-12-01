#!/usr/bin/env python3
"""CPU-only tests for the FastH3 V2 native VSA provider adapter.

The adapter must be storable and reviewable without a device: this suite checks
the stageable ABI against the vendored Omni source, the legal-vs-unsupported
geometry admission, the refusal matrix (no dense fallback), the installation
plan anchors and the runtime contract.  The torch/device call tests are authored
and skipped when torch is absent; they are the lead's post-stage verification.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve()
LANE = HERE.parent.parent
REPO = LANE.parents[3]
sys.path.insert(0, str(LANE))

import v2_native_vsa_adapter as adapter  # noqa: E402
import vsa_910a_stream_candidate as engine  # noqa: E402

try:
    import torch
except ImportError:  # pragma: no cover - toolchain-dependent
    torch = None
TORCH_AVAILABLE = torch is not None
TORCH_SKIP_REASON = (
    "torch is not importable here; the adapter's device call tests run on the "
    "lead's staged host")

ENGINE_TORCH_IMPORTED = engine.TORCH_AVAILABLE

VENDORED_BACKEND = REPO / adapter.VENDORED_BACKEND
VENDORED_H3_IMPL = REPO / adapter.VENDORED_H3_IMPL
VENDORED_H3_BLOCKS = REPO / adapter.VENDORED_H3_BLOCKS

AIM_PREFIX = (128,)
AIM_GRID = (37, 15, 27)                      # 864x480 / 124f arithmetic aim
AIM_ROWS = sum(AIM_PREFIX) + math.prod(AIM_GRID)   # 15,113
AIM_HEADS = 7                                # R76 per-rank head shard under USP8


# ---------------------------------------------------------------------------
# Fake metadata / tensor helpers (no torch required)
# ---------------------------------------------------------------------------


def fake_span(role="target", latent_grid=AIM_GRID, start=128):
    return SimpleNamespace(role=role, latent_grid=latent_grid, start=start)


def fake_metadata(
    prefix=AIM_PREFIX,
    grid=AIM_GRID,
    start=None,
    sparsity=0.8,
    tile_size=64,
    gate=True,
    ref_policy=None,
    ref_keep_rate=None,
    packed=None,
    attn_mask=None,
    full_attn_spans=None,
    video_layout="default",
    extra_overrides=None,
    span_role="target",
):
    if start is None:
        start = sum(prefix) if prefix else 0
    extra = {}
    if sparsity is not None:
        extra["vsa_h3_sparsity"] = sparsity
    extra["vsa_h3_tile_size"] = tile_size
    extra["vsa_h3_ref_policy"] = ref_policy
    extra["vsa_h3_ref_keep_rate"] = ref_keep_rate
    if prefix is not None:
        extra["vsa_h3_prefix_segments"] = tuple(prefix)
    if gate:
        extra["gate_compress"] = object()
    if extra_overrides:
        extra.update(extra_overrides)
    if video_layout == "default":
        layout = SimpleNamespace(video_spans=[fake_span(span_role, grid, start)])
    else:
        layout = video_layout
    packed_obj = None
    if packed is not None:
        packed_obj = SimpleNamespace(q_length=packed[0], kv_length=packed[1])
    return SimpleNamespace(extra=extra, video_layout=layout, attn_mask=attn_mask,
                           full_attn_spans=full_attn_spans,
                           packed_padding=packed_obj)


def spec(rows, heads=AIM_HEADS, head_dim=128, dtype="torch.float16",
         device="npu:0", batch=1):
    return adapter.TensorSpec((batch, rows, heads, head_dim), dtype, device)


def config(heads=AIM_HEADS, head_dim=128, **overrides):
    values = dict(
        num_heads=heads,
        head_size=head_dim,
        softmax_scale=float(head_dim) ** -0.5,
        num_kv_heads=heads,
        provider="auto",
        precision="bf16",
        temp_budget_bytes=64 << 20,
    )
    values.update(overrides)
    return adapter.ProviderConfig(**values)


def legal_inputs(heads=AIM_HEADS, prefix=AIM_PREFIX, grid=AIM_GRID, **meta_kwargs):
    metadata = fake_metadata(prefix=prefix, grid=grid, **meta_kwargs)
    rows = sum(prefix) + math.prod(grid)
    tensors = (spec(rows, heads), spec(rows, heads), spec(rows, heads), spec(rows, heads))
    return metadata, tensors


def refusal_codes(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except adapter.NpuVsaRefusal as exc:
        return [item["code"] for item in exc.refusals]
    raise AssertionError("expected NpuVsaRefusal, the call was admitted")


class FakeTensor:
    """Duck-typed tensor descriptor for prepare-only adapter coverage."""

    def __init__(self, shape, dtype="torch.float16", device="npu:0", contiguous=True):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._contiguous = contiguous

    def is_contiguous(self):
        return self._contiguous


# ---------------------------------------------------------------------------
# Stageable ABI parity against the vendored Omni source (stdlib)
# ---------------------------------------------------------------------------


def _parse(path: Path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _class(tree, name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name} not found")


def _method(class_node, name):
    for node in class_node.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def _ast_signature(function: ast.FunctionDef):
    args = function.args
    positional = list(args.posonlyargs) + list(args.args)
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    result = []
    for index, (arg, default) in enumerate(zip(positional, defaults)):
        if index == 0 and arg.arg in ("self", "cls"):
            continue
        result.append((arg.arg, "default" if default is not None else "required",
                       ast.unparse(default) if default is not None else None))
    if args.vararg:
        result.append((args.vararg.arg, "var_positional", None))
    if args.kwarg:
        result.append((args.kwarg.arg, "var_keyword", None))
    return result


def _py_signature(function):
    result = []
    for index, parameter in enumerate(
            inspect.signature(function).parameters.values()):
        if index == 0 and parameter.name in ("self", "cls"):
            continue
        kind = parameter.kind
        if kind is inspect.Parameter.VAR_POSITIONAL:
            result.append((parameter.name, "var_positional", None))
        elif kind is inspect.Parameter.VAR_KEYWORD:
            result.append((parameter.name, "var_keyword", None))
        elif parameter.default is inspect.Parameter.empty:
            result.append((parameter.name, "required", None))
        else:
            result.append((parameter.name, "default", repr(parameter.default)))
    return result


def _identifiers(tree) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.rsplit(".", 1)[-1])
                names.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.name)
    return names


class AbiParityTests(unittest.TestCase):
    def test_base_constructor_abi_matches_the_vendored_class(self) -> None:
        vendored = _class(_parse(VENDORED_BACKEND), "FastVideoVSAImpl")
        expected = _ast_signature(_method(vendored, "__init__"))
        actual = _py_signature(adapter.MiniMaxH3NpuVSAImpl.__init__)
        self.assertEqual(actual, expected)

    def test_forward_npu_abi_matches_the_vendored_method(self) -> None:
        vendored = _class(_parse(VENDORED_BACKEND), "FastVideoVSAImpl")
        expected = _ast_signature(_method(vendored, "forward_npu"))
        actual = _py_signature(adapter.NpuVsaProviderMixin.forward_npu)
        self.assertEqual(actual, expected)

    def test_vendored_npu_entry_is_dense_sdpa_and_the_h3_subclass_inherits_it(self) -> None:
        backend = _parse(VENDORED_BACKEND)
        base = _class(backend, "FastVideoVSAImpl")
        forward_npu = _method(base, "forward_npu")
        self.assertIsNotNone(forward_npu)
        body = ast.unparse(forward_npu)
        self.assertIn("sdpa_fallback.forward_npu", body)
        self.assertTrue(base.name == "FastVideoVSAImpl")

        h3 = _class(_parse(VENDORED_H3_IMPL), "MiniMaxH3VSAImpl")
        self.assertIsNone(_method(h3, "forward_npu"),
                          "the pinned H3 impl must not override forward_npu; the "
                          "inherited dense entry is the gap this adapter replaces")
        self.assertIsNotNone(_method(h3, "forward_cuda"))
        self.assertIn("FastVideoVSAImpl", ast.unparse(h3.bases[0]))

    def test_adapter_has_no_dense_symbol_and_no_network_imports(self) -> None:
        tree = _parse(Path(adapter.__file__))
        names = _identifiers(tree)
        forbidden = {"sdpa", "SDPA", "scaled_dot_product_attention", "flash_attn",
                     "npu_fusion_attention", "requests", "urllib", "socket",
                     "subprocess", "http", "urlopen"}
        self.assertEqual(sorted(names & forbidden), [])
        source = Path(adapter.__file__).read_text(encoding="utf-8")
        # the only dense references are documentation of the gap it replaces
        self.assertIn("dense_fallback_available = False", source)
        self.assertIn("_npu_vsa_dense_fallback = False", source)

    def test_anchor_lines_pin_the_vendored_evidence(self) -> None:
        backend_lines = VENDORED_BACKEND.read_text(encoding="utf-8").splitlines()
        h3_lines = VENDORED_H3_IMPL.read_text(encoding="utf-8").splitlines()
        blocks_lines = VENDORED_H3_BLOCKS.read_text(encoding="utf-8").splitlines()
        self.assertIn("def forward_npu(",
                      backend_lines[adapter.ANCHOR_BASE_FORWARD_NPU - 1])
        self.assertIn("sdpa_fallback.forward_npu",
                      backend_lines[adapter.ANCHOR_BASE_SDPA_NPU_CALL - 1])
        self.assertIn("class MiniMaxH3VSAImpl",
                      h3_lines[adapter.ANCHOR_H3_IMPL_CLASS - 1])
        self.assertIn("def forward_cuda(",
                      h3_lines[adapter.ANCHOR_H3_FORWARD_CUDA - 1])
        self.assertIn("impl_overrides",
                      blocks_lines[adapter.ANCHOR_H3_IMPL_OVERRIDES - 1])
        self.assertIn("to_gate_compress",
                      blocks_lines[adapter.ANCHOR_H3_GATE_PROJECTION - 1])
        self.assertIn('extra["gate_compress"]',
                      blocks_lines[adapter.ANCHOR_H3_GATE_METADATA - 1])
        self.assertIn('extra["vsa_h3_prefix_segments"]',
                      blocks_lines[adapter.ANCHOR_H3_PREFIX_METADATA - 1])

    def test_provenance_pins_match_the_lane_manifest(self) -> None:
        manifest = json.loads((LANE / "manifest.json").read_text(encoding="utf-8"))
        upstream = manifest["upstream"]
        self.assertEqual(adapter.PINNED_VLLM_OMNI_REPO, upstream["vllm_omni_repo"])
        self.assertEqual(adapter.PINNED_VLLM_OMNI_COMMIT, upstream["vllm_omni_commit"])
        self.assertEqual(adapter.PINNED_V2_MODEL_ID, upstream["model_id"])
        self.assertEqual(adapter.PINNED_V2_REVISION, upstream["revision"])
        self.assertEqual(adapter.RELEASED_VSA_SPARSITY, upstream["vsa_sparsity"])
        self.assertEqual(adapter.RELEASED_VSA_TILE_SIZE, upstream["vsa_tile_size"])
        self.assertEqual(adapter.RELEASED_SERVING_BACKEND,
                         upstream["serving_backend"])
        self.assertEqual(adapter.RELEASED_CHECKPOINT_BACKEND,
                         upstream["checkpoint_attention_backend"])


# ---------------------------------------------------------------------------
# Metadata extraction (stdlib)
# ---------------------------------------------------------------------------


class MetadataExtractionTests(unittest.TestCase):
    def test_target_span_is_the_last_target_and_layout_is_transcribed(self) -> None:
        layout = SimpleNamespace(video_spans=[
            fake_span("reference", (7, 15, 27), 128),
            fake_span("target", AIM_GRID, 128 + 7 * 15 * 27),
        ])
        metadata = fake_metadata(prefix=(128, 7 * 15 * 27), video_layout=layout,
                                 start=128 + 7 * 15 * 27)
        facts = adapter._layout_from_metadata(metadata)
        self.assertEqual(facts, ((128, 2835), AIM_GRID, 2963))

    def test_missing_layout_returns_none(self) -> None:
        self.assertIsNone(adapter._layout_from_metadata(None))
        self.assertIsNone(adapter._layout_from_metadata(
            fake_metadata(video_layout=None)))
        self.assertIsNone(adapter._layout_from_metadata(
            fake_metadata(prefix=None)))
        self.assertIsNone(adapter._layout_from_metadata(
            fake_metadata(video_layout=SimpleNamespace(video_spans=[]))))

    def test_non_positive_or_non_integer_prefix_is_rejected(self) -> None:
        for prefix in ((0, 128), (128, -1), ("x",), (128, 0)):
            with self.subTest(prefix=prefix):
                metadata = fake_metadata(prefix=prefix, start=128)
                self.assertIsNone(adapter._layout_from_metadata(metadata))

    def test_parallel_split_markers(self) -> None:
        self.assertIsNone(adapter._parallel_split_reason({}))
        for payload in ({"sp_active": True}, {"sequence_parallel": True},
                        {"ring_sequence_shard": True}, {"ring_degree": 2},
                        {"num_requests": 2}, {"ulysses_sequence_shard": True}):
            with self.subTest(payload=payload):
                self.assertTrue(adapter._parallel_split_reason(payload))

    def test_packed_padding_and_gate_extraction(self) -> None:
        metadata = fake_metadata(packed=(192, 192))
        self.assertEqual(adapter._packed_padding(metadata), (192, 192))
        self.assertIsNone(adapter._packed_padding(fake_metadata()))
        self.assertIsNotNone(adapter._gate_from_metadata(fake_metadata()))
        self.assertIsNone(adapter._gate_from_metadata(fake_metadata(gate=False)))

    def test_provider_config_reads_the_vendored_attributes(self) -> None:
        instance = SimpleNamespace(num_heads=7, head_size=128,
                                   softmax_scale=128 ** -0.5, causal=False,
                                   num_kv_heads=7, provider="auto",
                                   precision="bf16")
        config = adapter.provider_config_from_object(instance)
        self.assertEqual(config.effective_provider, "fastvideo")
        self.assertEqual(config.effective_kv_heads, 7)
        self.assertEqual(config.temp_budget_bytes, adapter.DEFAULT_TEMP_BUDGET_BYTES)
        with self.assertRaises(adapter.NpuVsaUnavailable):
            adapter.provider_config_from_object(SimpleNamespace(num_heads=7))


# ---------------------------------------------------------------------------
# Geometry admission and the refusal matrix (stdlib)
# ---------------------------------------------------------------------------


class AdmissionTests(unittest.TestCase):
    def test_released_aim_geometry_is_legal(self) -> None:
        metadata, tensors = legal_inputs()
        prepared = adapter.prepare_npu_attention(*tensors, metadata,
                                                 config=config())
        self.assertEqual(prepared.rows, AIM_ROWS)
        self.assertEqual(prepared.video_shape, AIM_GRID)
        self.assertEqual(prepared.prefix_blocks, 2)
        self.assertEqual(prepared.video_blocks, 280)
        self.assertEqual(prepared.topk, 56)
        plan = prepared.plan.receipt()
        self.assertTrue(plan["within_budget"])
        self.assertFalse(plan["no_dense_fallback"] is False)
        receipt = prepared.receipt()
        self.assertFalse(receipt["engine"]["dense_fallback_available"])
        self.assertEqual(receipt["refusals"], [])
        self.assertFalse(receipt["claims"]["device_execution_performed"])
        self.assertEqual(receipt["geometry"]["rows"], AIM_ROWS)
        self.assertTrue(receipt["admission"]["legal"])

    def test_r76_formula_geometry_is_also_legal(self) -> None:
        metadata, tensors = legal_inputs(grid=(37, 24, 42))
        prepared = adapter.prepare_npu_attention(*tensors, metadata,
                                                 config=config())
        self.assertEqual(prepared.rows, 128 + 37 * 24 * 42)
        self.assertEqual(prepared.video_blocks, 660)
        self.assertEqual(prepared.topk, 132)
        self.assertTrue(prepared.plan.receipt()["within_budget"])

    def test_admission_report_legal_and_unsupported(self) -> None:
        metadata, tensors = legal_inputs()
        report = adapter.admission_report(*tensors, metadata, config=config())
        self.assertTrue(report["legal"])
        self.assertEqual(report["refusals"], [])
        bad = fake_metadata(tile_size=128)
        report = adapter.admission_report(*tensors, bad, config=config())
        self.assertFalse(report["legal"])
        self.assertEqual([item["code"] for item in report["refusals"]],
                         ["tile128_p2"])

    def test_refusal_matrix_codes(self) -> None:
        metadata, tensors = legal_inputs(heads=AIM_HEADS)
        cases = [
            ("tile 128", dict(meta=fake_metadata(tile_size=128)), ["tile128_p2"]),
            ("tile 32", dict(meta=fake_metadata(tile_size=32)), ["unsupported_tile"]),
            ("sparsity missing", dict(meta=fake_metadata(sparsity=None)),
             ["non_release_sparsity"]),
            ("sparsity 0.9", dict(meta=fake_metadata(sparsity=0.9)),
             ["non_release_sparsity"]),
            ("ref policy", dict(meta=fake_metadata(ref_policy="p2_multi_region")),
             ["ref_policy"]),
            ("ref keep rate", dict(meta=fake_metadata(ref_keep_rate=0.9)),
             ["ref_keep_rate"]),
            ("head dim 64", dict(cfg=config(head_dim=64)), None),
            ("causal", dict(cfg=config(causal=True)), ["causal"]),
            ("gqa", dict(cfg=config(num_kv_heads=1)), ["gqa"]),
            ("provider cudnn", dict(cfg=config(provider="cudnn")),
             ["unsupported_provider"]),
            ("precision sage", dict(cfg=config(precision="sage")),
             ["unsupported_precision"]),
            ("softmax scale", dict(cfg=config(softmax_scale=0.5)),
             ["softmax_scale"]),
            ("wrong dtype", dict(tensors=(spec(AIM_ROWS, AIM_HEADS, dtype="torch.float32"),)
                                 + tensors[1:]), ["unsupported_dtype"]),
            ("bf16", dict(tensors=(spec(AIM_ROWS, AIM_HEADS, dtype="torch.bfloat16"),)
                          + tensors[1:]), ["unsupported_dtype"]),
            ("batch 2", dict(tensors=(spec(AIM_ROWS, AIM_HEADS, batch=2),) + tensors[1:]),
             ["batch"]),
            ("mask", dict(meta=fake_metadata(attn_mask=object())),
             ["attention_mask"]),
            ("full spans", dict(meta=fake_metadata(full_attn_spans=object())),
             ["full_attn_spans"]),
            ("sp active", dict(meta=fake_metadata(extra_overrides={"sp_active": True})),
             ["parallel_split"]),
            ("ring degree", dict(meta=fake_metadata(extra_overrides={"ring_degree": 2})),
             ["parallel_split"]),
            ("multi request", dict(meta=fake_metadata(extra_overrides={"num_requests": 2})),
             ["parallel_split"]),
            ("no gate", dict(meta=fake_metadata(gate=False),
                             tensors=tensors[:3] + (None,)), ["gate_missing"]),
            ("bad gate shape", dict(tensors=tensors[:3] + (spec(AIM_ROWS, AIM_HEADS, 64),)),
             ["gate_shape"]),
            ("gate dtype", dict(tensors=tensors[:3]
                                + (spec(AIM_ROWS, AIM_HEADS, dtype="torch.bfloat16"),)),
             ["gate_dtype_device"]),
            ("packed mismatch", dict(meta=fake_metadata(packed=(AIM_ROWS, AIM_ROWS - 64))),
             ["packed_qkv_mismatch"]),
            ("packed prefix", dict(meta=fake_metadata(packed=(AIM_ROWS - 64, AIM_ROWS - 64))),
             ["packed_prefix_mismatch"]),
            ("budget invalid", dict(cfg=config(temp_budget_bytes=0)),
             ["budget_invalid"]),
            ("budget cap", dict(cfg=config(temp_budget_bytes=adapter.ENGINE_BUDGET_CAP_BYTES + 1)),
             ["budget_refused"]),
        ]
        for name, kwargs, expected in cases:
            with self.subTest(case=name):
                kwargs = dict(kwargs)
                meta = kwargs.pop("meta", metadata)
                cfg = kwargs.pop("cfg", config())
                values = kwargs.pop("tensors", tensors)
                codes = refusal_codes(adapter.prepare_npu_attention, *values,
                                      meta, config=cfg)
                if expected is None:
                    self.assertIn("unsupported_head_dim", codes)
                else:
                    self.assertIn(expected[0], codes)

    def test_missing_layout_and_prefix_mismatch(self) -> None:
        metadata, tensors = legal_inputs()
        codes = refusal_codes(adapter.prepare_npu_attention, *tensors, None,
                              config=config())
        self.assertIn("missing_layout", codes)
        mismatch = fake_metadata(prefix=(128, 64), grid=AIM_GRID, start=128)
        codes = refusal_codes(adapter.prepare_npu_attention, *tensors, mismatch,
                              config=config())
        self.assertIn("prefix_sum_mismatch", codes)

    def test_multiple_refusals_are_all_reported(self) -> None:
        metadata = fake_metadata(tile_size=128, sparsity=None, gate=False)
        _, tensors = legal_inputs()
        codes = refusal_codes(adapter.prepare_npu_attention,
                              *tensors[:3], None, metadata,
                              config=config(causal=True))
        self.assertGreaterEqual(len(codes), 4)
        self.assertIn("tile128_p2", codes)
        self.assertIn("non_release_sparsity", codes)
        self.assertIn("causal", codes)
        self.assertIn("gate_missing", codes)

    def test_engine_budget_refusal_becomes_a_stage_refusal(self) -> None:
        metadata, tensors = legal_inputs(grid=(37, 24, 42))
        codes = refusal_codes(adapter.prepare_npu_attention, *tensors, metadata,
                              config=config(temp_budget_bytes=adapter.ENGINE_BUDGET_FLOOR_BYTES))
        self.assertEqual(codes, ["budget_refused"])

    def test_geometry_too_large_is_refused_by_the_engine_caps(self) -> None:
        huge_grid = (200, 200, 200)
        metadata = fake_metadata(prefix=(128,), grid=huge_grid, start=128)
        rows = 128 + math.prod(huge_grid)
        tensors = tuple(spec(rows) for _ in range(4))
        codes = refusal_codes(adapter.prepare_npu_attention, *tensors, metadata,
                              config=config())
        self.assertEqual(codes, ["geometry_too_large"])

    def test_packed_padding_that_covers_the_layout_is_legal(self) -> None:
        metadata, tensors = legal_inputs(packed=(AIM_ROWS, AIM_ROWS))
        prepared = adapter.prepare_npu_attention(*tensors, metadata,
                                                 config=config())
        self.assertEqual(prepared.rows, AIM_ROWS)
        padded = (spec(AIM_ROWS + 64), spec(AIM_ROWS + 64),
                  spec(AIM_ROWS + 64), spec(AIM_ROWS + 64))
        metadata = fake_metadata(packed=(AIM_ROWS, AIM_ROWS))
        prepared = adapter.prepare_npu_attention(*padded, metadata,
                                                 config=config())
        self.assertTrue(prepared.restore_padded_rows)
        self.assertEqual(prepared.original_rows, AIM_ROWS + 64)


# ---------------------------------------------------------------------------
# Legal released profile vs unsupported surface (stdlib)
# ---------------------------------------------------------------------------


class LegalGeometryTests(unittest.TestCase):
    def test_legal_profile_is_the_released_v2_operator(self) -> None:
        profile = adapter.LEGAL_PRODUCTION_PROFILE
        self.assertEqual(profile["release"]["model_id"], adapter.PINNED_V2_MODEL_ID)
        attention = profile["attention"]
        self.assertEqual(attention["block_shape"], [4, 4, 4])
        self.assertEqual(attention["block_elements"], 64)
        self.assertEqual(attention["tile_size"], 64)
        self.assertEqual(attention["sparsity"], 0.8)
        self.assertEqual(profile["tensors"]["head_dim"], 128)
        self.assertEqual(profile["tensors"]["batch"], 1)
        self.assertFalse(profile["tensors"]["gqa"])
        self.assertTrue(profile["gate"]["required"])

    def test_geometry_table_matches_the_lane_arithmetic(self) -> None:
        rows = {row["name"]: row for row in adapter.legal_production_geometries()}
        r76 = rows["R76_FL2VA_1344x768_124f"]
        self.assertEqual(r76["video_latent_grid"], [37, 24, 42])
        self.assertEqual(r76["packed_rows_formula"], 37424)
        self.assertEqual(r76["observed_packed_rows"], 41792)
        self.assertFalse(r76["formula_reconciles_observation"])
        self.assertEqual(r76["topk"], 132)
        self.assertFalse(r76["executed_by_this_adapter"])
        aim = rows["R324_aim_864x480_124f"]
        self.assertEqual(aim["packed_rows_formula"], AIM_ROWS)
        self.assertEqual(aim["topk"], 56)
        self.assertFalse(aim["executed_by_this_adapter"])
        self.assertIsNone(aim["prior_lane_evidence"])

    def test_every_refusal_code_used_by_the_module_is_documented(self) -> None:
        source = Path(adapter.__file__).read_text(encoding="utf-8")
        codes = set()
        for fragment in source.split('_refusal(')[1:]:
            start = fragment.find('"')
            if start != 0:
                continue
            end = fragment.find('"', start + 1)
            codes.add(fragment[start + 1:end])
        codes.discard("")
        unknown = codes - set(adapter.UNSUPPORTED)
        self.assertEqual(unknown, set())
        self.assertGreaterEqual(len(codes), 10)


# ---------------------------------------------------------------------------
# Installation plan / stageability (stdlib)
# ---------------------------------------------------------------------------


class InstallationPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.plan = adapter.installation_plan()

    def test_plan_names_the_exact_gap_and_binding_sites(self) -> None:
        gap = self.plan["gap"]
        self.assertEqual(gap["blocker_recorded_in_lane"],
                         "upstream_contract.VSA_910A_BLOCKER")
        self.assertEqual(gap["base_entry"]["line"],
                         adapter.ANCHOR_BASE_FORWARD_NPU)
        self.assertIn("sdpa_fallback.forward_npu", gap["base_entry"]["current"])
        self.assertEqual(gap["h3_subclass"]["line"], adapter.ANCHOR_H3_IMPL_CLASS)
        self.assertIn("forward_cuda only", gap["h3_subclass"]["current"])
        binding = self.plan["binding"]
        self.assertEqual(binding["impl_override_site"]["line"],
                         adapter.ANCHOR_H3_IMPL_OVERRIDES)
        self.assertIn("impl_overrides", binding["impl_override_site"]["current"])
        self.assertIn("MiniMaxH3VSAImplNpu", binding["recommended_shim"])
        self.assertIn("stage_npu_provider", binding["recommended_shim"])
        self.assertIn("NpuVsaProviderMixin", binding["explicit_alias_form"])
        self.assertIn("forward_npu", self.plan["exact_binding_prerequisites"]["entry"])

    def test_plan_uses_the_mro_safe_binding_not_upstream_first_order(self) -> None:
        binding = self.plan["binding"]
        self.assertIn("stage_npu_provider", binding["recommended_shim"])
        self.assertIn("forward_npu = NpuVsaProviderMixin.forward_npu",
                      binding["explicit_alias_form"])
        mro_rule = binding["mro_rule"]
        self.assertIn("FastVideoVSAImpl", mro_rule)
        self.assertIn("dense", mro_rule)
        self.assertIn("stage_npu_provider", mro_rule)
        # the trap form must never be presented as the recommended binding
        self.assertNotIn("(MiniMaxH3VSAImpl, NpuVsaProviderMixin)",
                         binding["recommended_shim"])

    def test_plan_steps_are_ordered_and_host_free(self) -> None:
        steps = self.plan["staged_steps"]
        self.assertGreaterEqual(len(steps), 4)
        self.assertTrue(steps[0].startswith("1."))
        self.assertTrue(all(step.startswith(f"{index}.") for index, step
                            in enumerate(steps, start=1)))
        self.assertEqual(self.plan["host_operations"], [])
        self.assertTrue(self.plan["requires_user_approval"])
        self.assertIn("production", " ".join(self.plan["requires_user_approval"]))

    def test_plan_prerequisites_name_the_engine_and_d128_prior(self) -> None:
        prerequisites = " ".join(self.plan["prerequisites"])
        self.assertIn("vsa_910a_stream_candidate", prerequisites)
        self.assertIn("smoke_vsa_d128_910a.py", prerequisites)
        self.assertIn("D128", prerequisites)
        self.assertIn("FP16", prerequisites)
        self.assertIn("vsa_temp_budget_bytes", prerequisites)

    def test_non_claims_are_explicit(self) -> None:
        joined = " ".join(adapter.non_claims())
        for fragment in ("no latency", "no true release-compatibility",
                         "no dense fallback", "no device/torch execution",
                         "no production tree modification"):
            self.assertIn(fragment, joined)
        plan_claims = " ".join(self.plan["non_claims"])
        self.assertIn("no dense fallback", plan_claims)

    def test_handoff_marks_the_device_call_as_not_executed(self) -> None:
        handoff = adapter.handoff_note()
        self.assertIn("NOT executed", handoff["executed_here"]["forward_npu"])
        self.assertEqual(handoff["files"], [
            "artifacts/deploy/variants/fastvideo/v2_native_vsa_adapter.py",
            "artifacts/deploy/variants/fastvideo/tests/test_v2_native_vsa_adapter.py",
        ])
        self.assertEqual(handoff["engine_available"]["module"],
                         "vsa_910a_stream_candidate")
        self.assertTrue(handoff["engine_available"]["importable"])


# ---------------------------------------------------------------------------
# MRO safety: the upstream base already defines a dense forward_npu
# ---------------------------------------------------------------------------


class _DenseSDPAStub:
    """Stand-in for the vendored SDPA fallback with its dense forward_npu."""

    dense_calls = 0

    def forward_npu(self, query, key, value, attn_metadata=None):
        type(self).dense_calls += 1
        return "dense-sdpa"


class _FastVideoVSAImplStub(_DenseSDPAStub):
    """Mirrors vendored FastVideoVSAImpl: ctor attributes + dense NPU entry."""

    _supports_tile64_provider = False

    def __init__(self, num_heads=7, head_size=128, softmax_scale=None,
                 causal=False, num_kv_heads=None, prefix="", qkv_layout=None,
                 backend_kwargs=None, **extra_impl_args):
        self.num_heads = num_heads
        self.head_size = head_size
        self.softmax_scale = (head_size ** -0.5 if softmax_scale is None
                              else softmax_scale)
        self.causal = causal
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.provider = (backend_kwargs or {}).get("provider", "auto")
        self.precision = (backend_kwargs or {}).get("precision", "bf16")

    def forward_cuda(self, query, key, value, attn_metadata=None):
        return "upstream-cuda"


class _MiniMaxH3VSAImplStub(_FastVideoVSAImplStub):
    """Mirrors vendored MiniMaxH3VSAImpl: H3 override, no forward_npu of its own."""

    _supports_tile64_provider = True

    def forward_cuda(self, query, key, value, attn_metadata=None):
        return "h3-upstream-cuda"


class MroSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        _DenseSDPAStub.dense_calls = 0

    def test_upstream_first_base_order_silently_resolves_dense_forward_npu(self) -> None:
        # Regression for the reported trap: this is exactly why the stage must
        # not bind `class X(MiniMaxH3VSAImpl, NpuVsaProviderMixin)` without an
        # explicit alias.  If upstream ever stops defining forward_npu this test
        # will fail loudly and the trap note can be revisited.
        naive = type("NaiveBind", (_MiniMaxH3VSAImplStub, adapter.NpuVsaProviderMixin), {})
        self.assertIs(naive.forward_npu, _FastVideoVSAImplStub.forward_npu)
        self.assertIsNot(naive.forward_npu, adapter.NpuVsaProviderMixin.forward_npu)
        result = naive().forward_npu(object(), object(), object(), None)
        self.assertEqual(result, "dense-sdpa")
        self.assertEqual(naive.dense_calls, 1)

    def test_stage_npu_provider_wins_over_the_dense_base(self) -> None:
        staged = adapter.stage_npu_provider(_MiniMaxH3VSAImplStub)
        self.assertTrue(issubclass(staged, _MiniMaxH3VSAImplStub))
        self.assertIn("forward_npu", staged.__dict__)
        self.assertIs(staged.forward_npu, adapter.NpuVsaProviderMixin.forward_npu)
        self.assertIsNot(staged.forward_npu, _FastVideoVSAImplStub.forward_npu)
        instance = staged(num_heads=7, head_size=128,
                          backend_kwargs={"provider": "fastvideo",
                                          "precision": "fp16"})
        # a no-torch call must fail closed through the adapter, never dense
        if not TORCH_AVAILABLE:
            with self.assertRaises(adapter.NpuVsaUnavailable):
                instance.forward_npu(object(), object(), object(), None)
            self.assertEqual(_DenseSDPAStub.dense_calls, 0)
        # upstream methods survive the binding
        self.assertEqual(instance.forward_cuda(None, None, None), "h3-upstream-cuda")
        self.assertFalse(staged.dense_fallback_available)

    def test_mixin_first_order_also_wins(self) -> None:
        mixin_first = type("MixinFirstBind",
                           (adapter.NpuVsaProviderMixin, _MiniMaxH3VSAImplStub), {})
        self.assertIs(mixin_first.forward_npu,
                      adapter.NpuVsaProviderMixin.forward_npu)
        self.assertEqual(mixin_first().forward_cuda(None, None, None),
                         "h3-upstream-cuda")

    def test_stage_npu_provider_rejects_non_classes(self) -> None:
        for value in (None, object(), "MiniMaxH3VSAImpl"):
            with self.subTest(value=value):
                with self.assertRaises(adapter.NpuVsaError):
                    adapter.stage_npu_provider(value)

    def test_staging_survives_an_abc_metaclass_upstream(self) -> None:
        # The pinned AttentionImpl chain may use ABCMeta; staging must not raise a
        # metaclass conflict.  types.new_class resolves the derived metaclass.
        import abc

        class AbcUpstream(abc.ABC):
            def forward_npu(self, query, key, value, attn_metadata=None):
                return "dense-abc"

            def forward_cuda(self, query, key, value, attn_metadata=None):
                return "abc-cuda"

        staged = adapter.stage_npu_provider(AbcUpstream)
        self.assertIs(staged.forward_npu, adapter.NpuVsaProviderMixin.forward_npu)
        self.assertEqual(staged().forward_cuda(None, None, None), "abc-cuda")

    def test_staging_works_even_if_the_base_has_no_forward_npu(self) -> None:
        class Bare:
            def forward_cuda(self, query, key, value, attn_metadata=None):
                return "bare-cuda"

        staged = adapter.stage_npu_provider(Bare)
        self.assertIs(staged.forward_npu, adapter.NpuVsaProviderMixin.forward_npu)
        self.assertEqual(staged().forward_cuda(None, None, None), "bare-cuda")


# ---------------------------------------------------------------------------
# CPU mode is a labelled simulation, never an NPU claim
# ---------------------------------------------------------------------------


class CpuModeTests(unittest.TestCase):
    def test_dispatch_labels(self) -> None:
        cases = {
            "cpu": "cpu-simulation",
            "cpu:0": "cpu-simulation",
            "npu": "npu",
            "npu:3": "npu",
            "privateuseone:0": "npu",
            "cuda:0": "unsupported-device",
            "xpu:0": "unsupported-device",
            "mps": "unsupported-device",
            "meta": "unsupported-device",
            "weird-device": "unknown-device",
        }
        for device, expected in cases.items():
            with self.subTest(device=device):
                self.assertEqual(adapter.dispatch_label(device), expected)

    def test_check_dispatch_device_accepts_npu_and_cpu_only(self) -> None:
        self.assertEqual(adapter.check_dispatch_device("npu:0"), "npu")
        self.assertEqual(adapter.check_dispatch_device("cpu"), "cpu-simulation")
        for device in ("cuda:0", "xpu:0", "mps"):
            with self.subTest(device=device):
                with self.assertRaises(adapter.NpuVsaRefusal) as caught:
                    adapter.check_dispatch_device(device)
                self.assertEqual(caught.exception.refusals[0]["code"], "device_path")
                self.assertIn("does not pretend", caught.exception.refusals[0]["reason"])

    def test_cpu_dispatch_method_refusal_explains_the_simulation_path(self) -> None:
        provider = adapter.MiniMaxH3NpuVSAImpl(
            num_heads=2, head_size=128, softmax_scale=128 ** -0.5,
            backend_kwargs={"provider": "fastvideo", "precision": "fp16"})
        with self.assertRaises(adapter.NpuVsaRefusal) as caught:
            provider.forward_cpu(None, None, None, None)
        reason = caught.exception.refusals[0]["reason"]
        self.assertIn("cpu-simulation", reason)
        self.assertIn("not an NPU", reason)


# ---------------------------------------------------------------------------
# Runtime contract (CPU-safe parts; no torch needed)
# ---------------------------------------------------------------------------


class RuntimeContractTests(unittest.TestCase):
    def _provider(self, **backend_kwargs):
        values = dict(provider="fastvideo", precision="fp16",
                      vsa_temp_budget_bytes=64 << 20)
        values.update(backend_kwargs)
        return adapter.MiniMaxH3NpuVSAImpl(
            num_heads=AIM_HEADS, head_size=128, softmax_scale=128 ** -0.5,
            causal=False, num_kv_heads=AIM_HEADS, qkv_layout="BSND",
            backend_kwargs=values)

    def test_standalone_provider_accepts_the_vendored_constructor(self) -> None:
        provider = self._provider()
        self.assertEqual(provider.num_heads, AIM_HEADS)
        self.assertEqual(provider.head_dim if hasattr(provider, "head_dim")
                         else provider.head_size, 128)
        self.assertFalse(provider.dense_fallback_available)
        self.assertFalse(provider._npu_vsa_dense_fallback)
        self.assertFalse(hasattr(provider, "sdpa_fallback"))

    def test_mixin_does_not_define_its_own_constructor(self) -> None:
        self.assertNotIn("__init__", adapter.NpuVsaProviderMixin.__dict__)

    def test_prepare_works_on_duck_typed_tensors(self) -> None:
        provider = self._provider()
        metadata = fake_metadata()
        tensors = tuple(FakeTensor((1, AIM_ROWS, AIM_HEADS, 128)) for _ in range(4))
        metadata.extra["gate_compress"] = tensors[3]
        prepared = provider.prepare_npu_vsa(*tensors[:3], metadata)
        self.assertEqual(prepared.rows, AIM_ROWS)
        self.assertEqual(prepared.topk, 56)

    def test_non_npu_dispatch_refuses_instead_of_running_dense(self) -> None:
        provider = self._provider()
        for method in ("forward_cuda", "forward_xpu", "forward_musa", "forward_cpu"):
            with self.subTest(method=method):
                with self.assertRaises(adapter.NpuVsaRefusal) as caught:
                    getattr(provider, method)(None, None, None, None)
                self.assertEqual(caught.exception.refusals[0]["code"], "device_path")

    @unittest.skipIf(TORCH_AVAILABLE, "torch present: the device path is exercised")
    def test_forward_npu_without_torch_fails_closed(self) -> None:
        provider = self._provider()
        with self.assertRaises(adapter.NpuVsaUnavailable) as caught:
            provider.forward_npu(object(), object(), object(), fake_metadata())
        self.assertIn("torch", str(caught.exception))
        self.assertIn("never converted to a dense fallback", str(caught.exception))

    def test_mixin_forward_npu_never_mentions_a_fallback_return(self) -> None:
        source = inspect.getsource(adapter.NpuVsaProviderMixin.forward_npu)
        self.assertNotIn("sdpa_fallback", source)
        self.assertIn("NpuVsaRefusal", source)
        self.assertIn("stream_vsa_forward", source)


# ---------------------------------------------------------------------------
# Device-call tests (authored; skipped when torch is absent)
# ---------------------------------------------------------------------------


@unittest.skipUnless(TORCH_AVAILABLE, TORCH_SKIP_REASON)
class TorchForwardTests(unittest.TestCase):
    SMALL_PREFIX = (128,)
    SMALL_GRID = (4, 4, 4)          # 64 video rows + 128 prefix = 192 rows
    SMALL_HEADS = 2
    SMALL_BUDGET = 8 << 20

    def _tensors(self, rows, heads=None, dtype=None, seed=7):
        heads = heads or self.SMALL_HEADS
        dtype = dtype or torch.float16
        generator = torch.Generator().manual_seed(seed)
        return tuple(torch.randn((1, rows, heads, 128), generator=generator,
                                 dtype=torch.float32).to(dtype) for _ in range(4))

    def _provider(self):
        return adapter.MiniMaxH3NpuVSAImpl(
            num_heads=self.SMALL_HEADS, head_size=128,
            softmax_scale=128 ** -0.5, causal=False,
            num_kv_heads=self.SMALL_HEADS, qkv_layout="BSND",
            backend_kwargs={"provider": "fastvideo", "precision": "fp16",
                            "vsa_temp_budget_bytes": self.SMALL_BUDGET})

    def _metadata(self, gate, rows, packed=None):
        metadata = fake_metadata(prefix=self.SMALL_PREFIX, grid=self.SMALL_GRID,
                                 packed=packed)
        metadata.extra["gate_compress"] = gate
        return metadata

    def _rows(self):
        return sum(self.SMALL_PREFIX) + math.prod(self.SMALL_GRID)

    def test_legal_forward_runs_the_bounded_engine_and_reports(self) -> None:
        rows = self._rows()
        query, key, value, gate = self._tensors(rows)
        provider = self._provider()
        metadata = self._metadata(gate, rows)
        output = provider.forward_npu(query, key, value, metadata)
        self.assertEqual(tuple(output.shape), (1, rows, self.SMALL_HEADS, 128))
        self.assertEqual(output.dtype, torch.float16)
        self.assertTrue(bool(torch.isfinite(output).all().item()))
        receipt = provider.last_npu_vsa_receipt
        self.assertTrue(receipt["claims"]["device_execution_performed"])
        self.assertFalse(receipt["claims"]["npu_execution_performed"])
        self.assertEqual(receipt["runtime"]["dispatch_label"], "cpu-simulation")
        self.assertTrue(receipt["runtime"]["non_npu_simulation"])
        self.assertFalse(receipt["engine"]["dense_fallback_available"])
        self.assertNotIn("sdpa_fallback", receipt["engine"])
        # same engine, same tensors: wiring must be value-identical
        prepared = provider.prepare_npu_vsa(query, key, value, metadata)
        expected = engine.stream_vsa_forward(query, key, value, gate,
                                             prepared.layout, prepared.plan).output
        self.assertTrue(torch.equal(output, expected))

    def test_cpu_mode_is_labelled_cpu_simulation(self) -> None:
        rows = self._rows()
        query, key, value, gate = self._tensors(rows)
        provider = self._provider()
        receipt_metadata = self._metadata(gate, rows)
        provider.forward_npu(query, key, value, receipt_metadata)
        receipt = provider.last_npu_vsa_receipt
        self.assertEqual(receipt["runtime"]["dispatch_label"], "cpu-simulation")
        self.assertTrue(receipt["runtime"]["non_npu_simulation"])
        self.assertFalse(receipt["claims"]["npu_execution_performed"])
        self.assertIn("staging", receipt["runtime"]["note"])
        self.assertEqual(receipt["runtime"]["device_type"], "cpu")

    def test_packed_padding_is_sliced_and_restored_with_zeros(self) -> None:
        rows = self._rows()
        padded_rows = rows + 64
        query, key, value, gate = self._tensors(padded_rows)
        provider = self._provider()
        metadata = self._metadata(gate, rows, packed=(rows, rows))
        output = provider.forward_npu(query, key, value, metadata)
        self.assertEqual(tuple(output.shape), (1, padded_rows, self.SMALL_HEADS, 128))
        self.assertTrue(bool((output[:, rows:] == 0).all().item()))
        self.assertTrue(provider.last_npu_vsa_receipt["packed_padding"]["restored"])
        unpadded = provider.forward_npu(query[:, :rows], key[:, :rows],
                                        value[:, :rows], self._metadata(gate, rows))
        self.assertTrue(torch.equal(output[:, :rows], unpadded))
        self.assertFalse(provider.last_npu_vsa_receipt["packed_padding"]["restored"])

    def test_mixin_staged_on_an_upstream_like_class(self) -> None:
        rows = self._rows()
        query, key, value, gate = self._tensors(rows)

        class UpstreamLike:
            def __init__(self):
                self.num_heads = self.SMALL_HEADS = 2
                self.head_size = 128
                self.softmax_scale = 128 ** -0.5
                self.causal = False
                self.num_kv_heads = 2
                self.provider = "fastvideo"
                self.precision = "fp16"

            def forward_cuda(self, query, key, value, attn_metadata=None):
                return "upstream-cuda"

        class Staged(UpstreamLike, adapter.NpuVsaProviderMixin):
            pass

        staged = Staged()
        output = staged.forward_npu(query, key, value, self._metadata(gate, rows))
        self.assertEqual(tuple(output.shape), (1, rows, 2, 128))
        self.assertEqual(staged.forward_cuda(None, None, None), "upstream-cuda",
                         "the mixin must not replace the upstream CUDA path")
        receipt = staged.last_npu_vsa_receipt
        self.assertEqual(receipt["geometry"]["rows"], rows)
        self.assertFalse(receipt["engine"]["dense_fallback_available"])

    def test_refusals_propagate_from_the_device_entry(self) -> None:
        rows = self._rows()
        query, key, value, gate = self._tensors(rows)
        provider = self._provider()
        bad_tile = fake_metadata(prefix=self.SMALL_PREFIX, grid=self.SMALL_GRID,
                                 tile_size=128)
        bad_tile.extra["gate_compress"] = gate
        with self.assertRaises(adapter.NpuVsaRefusal) as caught:
            provider.forward_npu(query, key, value, bad_tile)
        self.assertEqual([item["code"] for item in caught.exception.refusals],
                         ["tile128_p2"])
        no_gate = fake_metadata(prefix=self.SMALL_PREFIX, grid=self.SMALL_GRID,
                                gate=False)
        with self.assertRaises(adapter.NpuVsaRefusal) as caught:
            provider.forward_npu(query, key, value, no_gate)
        self.assertIn("gate_missing", [item["code"] for item in
                                       caught.exception.refusals])
        self.assertIsNone(provider.last_npu_vsa_receipt)


__all__ = [
    "AbiParityTests",
    "AdmissionTests",
    "CpuModeTests",
    "InstallationPlanTests",
    "LegalGeometryTests",
    "MetadataExtractionTests",
    "MroSafetyTests",
    "RuntimeContractTests",
    "TorchForwardTests",
]


if __name__ == "__main__":
    print(json.dumps(adapter.handoff_note(), indent=2, default=str))
    unittest.main()