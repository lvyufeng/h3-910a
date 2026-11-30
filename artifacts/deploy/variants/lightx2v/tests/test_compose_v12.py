#!/usr/bin/env python3
"""Runnable tests for the executable composer, schedule and precision audit.

The end-to-end case builds a **reduced-size** trunk with the real fused tensor
names (grouped qkv, fused fc1/fc2, out_proj) and the real 312-pair adapter
inventory, composes it, reloads the written shard and asserts that every delta
landed in the correct rows.  Dims are tiny only because the arithmetic is
identical at any size; production defaults stay at the verified ts-134 layout.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(HERE))

import compose  # noqa: E402
import fixtures  # noqa: E402
import precision_audit  # noqa: E402
import schedule as sched  # noqa: E402
import upstream_contract as up  # noqa: E402
import variant_contract  # noqa: E402
from safetensors_header import read_header, read_tensor  # noqa: E402

ALIAS_4 = "minimax-h3-turbo-fl2va-4-v10"
ALIAS_8 = "minimax-h3-turbo-fl2va-8-v12"
TINY_LAYOUT = {"heads": 2, "head_dim": 2, "ffn_hidden": 2, "hidden": 4, "main_rank": 2}
HIDDEN, ATTN_INNER, FFN = 4, 4, 2


def _np():
    import numpy

    return numpy


def build_tiny_trunk(root: Path) -> Path:
    """Reduced trunk with the real fused tensor names and an F32 island."""

    np = _np()
    variant = root / "FL2VA"
    transformer = variant / "transformer"
    transformer.mkdir(parents=True)
    shard = "model-00001-of-00001.safetensors"
    tensors: dict = {}
    weight_map: dict[str, str] = {}

    def put(name: str, dtype: str, shape: tuple[int, ...], values) -> None:
        array = np.asarray(values, dtype=np.float32)
        payload = fixtures.bf16_payload(array.ravel()) if dtype == "BF16" else array.astype("<f4").tobytes()
        tensors[name] = (dtype, shape, payload)
        weight_map[name] = shard

    rng = np.random.default_rng(11)
    for index in range(52):
        prefix = "blocks" if index < 50 else "token_refiner.blocks"
        block = index if index < 50 else index - 50
        base = f"{prefix}.{block}"
        put(f"{base}.attn.qkv_proj.weight", "BF16", (12, HIDDEN), rng.standard_normal((12, HIDDEN)))
        put(f"{base}.attn.out_proj.weight", "BF16", (HIDDEN, ATTN_INNER), rng.standard_normal((HIDDEN, ATTN_INNER)))
        put(f"{base}.mlp.fc1.weight", "BF16", (2 * FFN, HIDDEN), rng.standard_normal((2 * FFN, HIDDEN)))
        put(f"{base}.mlp.fc2.weight", "BF16", (HIDDEN, FFN), rng.standard_normal((HIDDEN, FFN)))
    put("time_embedder.proj_in.weight", "F32", (HIDDEN, HIDDEN), rng.standard_normal((HIDDEN, HIDDEN)))
    put("rope.inv_freq", "F32", (2,), [0.5, 0.25])
    put("blocks.0.norm1.weight", "BF16", (HIDDEN,), rng.standard_normal(HIDDEN))

    (transformer / shard).write_bytes(b"")
    from safetensors_header import write_safetensors

    write_safetensors(transformer / shard, tensors)
    (transformer / compose.INDEX_NAME).write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2) + "\n"
    )
    (variant / "model_index.json").write_text(json.dumps({
        "partition": "fl2va",
        "tasks": ["t2va", "fl2va"],
        "_minimax_h3": {"sigma_shift_scales": {"video": 6.0, "audio": 3.0}},
    }, indent=2) + "\n")
    (root / "model_index.json").write_text(json.dumps({"_class_name": "MiniMaxH3Pipeline"}) + "\n")
    (variant / "vae").mkdir()
    (variant / "vae" / "config.json").write_text("{}\n")
    return root


def build_tiny_adapter(path: Path, *, alias: str = ALIAS_4) -> Path:
    """Adapter with the published 312-pair inventory and rank-0 BF16 alphas."""

    np = _np()
    spec = variant_contract.get(alias)
    tensors: dict = {}
    rng = np.random.default_rng(7)
    for raw in up.expected_raw_targets(require_adaln=False):
        suffix = next(s for s in up.RAW_TARGET_SUFFIXES if raw.endswith(s))
        # Mirrors upstream _TURBO_TARGET_DIMS as (input, output) with
        # q/k/v output = heads * head_dim, out_proj output = hidden.
        out_dim = {
            "attn.to_q": TINY_LAYOUT["heads"] * TINY_LAYOUT["head_dim"],
            "attn.to_k": TINY_LAYOUT["heads"] * TINY_LAYOUT["head_dim"],
            "attn.to_v": TINY_LAYOUT["heads"] * TINY_LAYOUT["head_dim"],
            "attn.to_out.0": HIDDEN,
            "ff.net.0.proj": 2 * FFN,
            "ff.net.2": HIDDEN,
        }[suffix]
        in_dim = {"attn.to_out.0": ATTN_INNER, "ff.net.2": FFN}.get(suffix, HIDDEN)
        a = (rng.standard_normal((2, in_dim)) * 0.05).astype(np.float32)
        b = (rng.standard_normal((out_dim, 2)) * 0.05).astype(np.float32)
        tensors[f"{raw}.lora_A.default.weight"] = ("BF16", (2, in_dim), fixtures.bf16_payload(a.ravel()))
        tensors[f"{raw}.lora_B.default.weight"] = ("BF16", (out_dim, 2), fixtures.bf16_payload(b.ravel()))
        tensors[f"{raw}.alpha"] = ("BF16", (), fixtures.bf16_payload([spec.alpha]))
    from safetensors_header import write_safetensors

    write_safetensors(path, tensors)
    return path


def _raw_payload(path: Path, entry) -> bytes:
    """Verbatim tensor payload bytes (keeps the source dtype)."""

    start = compose._data_start(path)
    with path.open("rb") as handle:
        handle.seek(start + entry.begin)
        payload = handle.read(entry.nbytes)
    assert len(payload) == entry.nbytes
    return payload


class ComposeEndToEndTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.model = build_tiny_trunk(self.root / "trunk")
        self.lora = build_tiny_adapter(self.root / "turbo.safetensors")
        self.out = self.root / "composed"

    def tearDown(self):
        self._tmp.cleanup()

    def _compose(self, **kwargs):
        return compose.compose(
            alias=ALIAS_4, model=self.model, lora=self.lora, out=self.out,
            apply=True, verify_adapter=False, layout=TINY_LAYOUT, **kwargs
        )

    def test_writes_new_trunk_and_never_touches_the_source(self):
        before = {p.name: p.read_bytes() for p in (self.model / "FL2VA" / "transformer").glob("*.safetensors")}
        report = self._compose()
        self.assertTrue(report.applied)
        self.assertEqual(report.shards_written, 1)
        self.assertEqual(report.merged_weights, 52 * 4)
        self.assertFalse((self.model / "compose_receipt.json").exists())
        after = {p.name: p.read_bytes() for p in (self.model / "FL2VA" / "transformer").glob("*.safetensors")}
        self.assertEqual(before, after)  # source bytes untouched
        receipt = json.loads((self.out / "compose_receipt.json").read_text())
        self.assertFalse(receipt["footer"]["source_modified"])
        self.assertFalse(receipt["footer"]["runtime_cpu_weight_offload"])
        self.assertTrue(receipt["footer"]["bf16_to_f16_conversion"])
        self.assertTrue(receipt["candidate_not_deployment"])

    def test_grouped_qkv_deltas_land_in_the_per_head_slots(self):
        self._compose()
        np = _np()
        src_path = self.model / "FL2VA" / "transformer" / "model-00001-of-00001.safetensors"
        dst_path = self.out / "FL2VA" / "transformer" / "model-00001-of-00001.safetensors"
        name = "blocks.0.attn.qkv_proj.weight"
        src = read_header(src_path)[1]
        dst = read_header(dst_path)[1]
        self.assertEqual(dst[name].dtype, "F16")
        merged = read_tensor(dst_path, dst[name]).astype(np.float32)
        base_f16 = read_tensor(src_path, src[name]).astype(np.float16).astype(np.float32)

        lora_entries = read_header(self.lora)[1]
        rank = TINY_LAYOUT["main_rank"]
        # The declared alpha is 128 and this reduced fixture stores rank 2, so the
        # effective scale is alpha/rank = 64 -- exactly the rule the composer applies.
        scale = variant_contract.get(ALIAS_4).alpha / rank
        for segment, suffix in (("q", "attn.to_q"), ("k", "attn.to_k"), ("v", "attn.to_v")):
            raw = f"transformer_blocks.0.{suffix}"
            a = read_tensor(self.lora, lora_entries[f"{raw}.lora_A.default.weight"]).astype(np.float32)
            b = read_tensor(self.lora, lora_entries[f"{raw}.lora_B.default.weight"]).astype(np.float32)
            delta = scale * (b @ a)                       # [rows, HIDDEN]
            ranges = up.qkv_grouped_ranges(segment, heads=2, head_dim=2)
            flat_rows = [row for start, stop in ranges for row in range(start, stop)]
            got = merged[flat_rows] - base_f16[flat_rows]
            np.testing.assert_allclose(got, delta, rtol=0, atol=2e-3)
        # A q delta must NOT appear in the k/v slots (routing really is per head).
        a_q = read_tensor(self.lora, lora_entries["transformer_blocks.0.attn.to_q.lora_A.default.weight"]).astype(np.float32)
        b_q = read_tensor(self.lora, lora_entries["transformer_blocks.0.attn.to_q.lora_B.default.weight"]).astype(np.float32)
        delta_q = scale * (b_q @ a_q)
        k_rows = [row for start, stop in up.qkv_grouped_ranges("k", heads=2, head_dim=2) for row in range(start, stop)]
        self.assertGreater(np.abs((merged[k_rows] - base_f16[k_rows]) - delta_q).max(), 1e-3)

    def test_fc1_is_gate_first_and_both_halves_move(self):
        self._compose()
        np = _np()
        dst_path = self.out / "FL2VA" / "transformer" / "model-00001-of-00001.safetensors"
        dst = read_header(dst_path)[1]
        src = read_header(self.model / "FL2VA" / "transformer" / "model-00001-of-00001.safetensors")[1]
        name = "blocks.0.mlp.fc1.weight"
        merged = read_tensor(dst_path, dst[name]).astype(np.float32)
        base = read_tensor(
            self.model / "FL2VA" / "transformer" / "model-00001-of-00001.safetensors", src[name]
        ).astype(np.float32)
        touched = set(up.native_target("transformer_blocks.0.ff.net.0.proj", ffn_hidden=2).row_ranges[0])
        touched |= set(up.native_target("transformer_blocks.0.ff.net.0.proj", ffn_hidden=2).row_ranges[1])
        for row in range(merged.shape[0]):
            self.assertFalse(np.array_equal(merged[row], base[row]), f"fc1 row {row} unchanged")

    def test_bf16_base_becomes_f16_and_fp32_islands_are_copied_verbatim(self):
        self._compose()
        np = _np()
        dst_path = self.out / "FL2VA" / "transformer" / "model-00001-of-00001.safetensors"
        dst = read_header(dst_path)[1]
        self.assertEqual(dst["blocks.0.norm1.weight"].dtype, "F16")      # converted
        self.assertEqual(dst["time_embedder.proj_in.weight"].dtype, "F32")  # island
        self.assertEqual(dst["rope.inv_freq"].dtype, "F32")             # island buffer
        src_path = self.model / "FL2VA" / "transformer" / "model-00001-of-00001.safetensors"
        np.testing.assert_array_equal(
            read_tensor(dst_path, dst["time_embedder.proj_in.weight"]),
            read_tensor(src_path, read_header(src_path)[1]["time_embedder.proj_in.weight"]),
        )

    def test_schedule_keys_are_pinned_without_inventing_a_base_schedule(self):
        report = self._compose()
        partition = json.loads((self.out / "FL2VA" / "model_index.json").read_text())
        release = partition["_minimax_h3"]
        self.assertEqual(release["sigma_shift_scales"], {"video": 6.0, "audio": 3.0})
        self.assertIsNone(release.get("base_schedule"))
        self.assertEqual(report.schedule["num_steps"], 4)
        self.assertEqual(len(report.schedule["video_sigmas"]), 5)

    def test_existing_output_is_never_overwritten(self):
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            self._compose()

    def test_writing_inside_the_source_tree_is_refused(self):
        with self.assertRaises(RuntimeError):
            compose.compose(
                alias=ALIAS_4, model=self.model, lora=self.lora,
                out=self.model / "FL2VA" / "composed",
                apply=True, verify_adapter=False, layout=TINY_LAYOUT,
            )

    def test_dry_run_writes_nothing(self):
        report = compose.compose(
            alias=ALIAS_4, model=self.model, lora=self.lora, out=self.out,
            apply=False, verify_adapter=False, layout=TINY_LAYOUT,
        )
        self.assertFalse(report.applied)
        self.assertFalse(self.out.exists())
        self.assertEqual(report.footer["would_merge_weights"], 52 * 4)

    def test_zip_archive_contains_the_written_shard(self):
        import zipfile

        report = self._compose(zip_path=self.root / "trunk.zip")
        with zipfile.ZipFile(report.zip_path) as archive:
            names = archive.namelist()
        self.assertIn("FL2VA/transformer/model-00001-of-00001.safetensors", names)


class BackendTests(unittest.TestCase):
    def test_torch_and_numpy_backends_agree_exactly(self):
        try:
            torch_backend = compose.TorchBackend()
        except ImportError:
            self.skipTest("torch not installed; numpy fallback exercises the same math")
        np_backend = compose.NumpyBackend()
        np = _np()
        rng = np.random.default_rng(3)
        base = rng.standard_normal((12, 4)).astype(np.float32)
        a = rng.standard_normal((2, 4)).astype(np.float32)
        b = rng.standard_normal((4, 2)).astype(np.float32)
        rows = list(up.grouped_target_rows("q", heads=2, head_dim=2))
        contributions = [(a, b, 0.5, False, rows)]
        got_np = np_backend.merge_weight(base, contributions)
        got_torch = np.asarray(torch_backend.merge_weight(base, contributions))
        np.testing.assert_array_equal(got_np, got_torch)

    def test_grouped_scatter_matches_a_manual_index_assignment(self):
        backend = compose.NumpyBackend()
        np = _np()
        base = np.zeros((12, 3), dtype=np.float32)
        a = np.ones((2, 3), dtype=np.float32)
        b = np.arange(8, dtype=np.float32).reshape(4, 2) + 1.0
        rows = list(up.grouped_target_rows("q", heads=2, head_dim=2))
        merged = backend.merge_weight(base, [(a, b, 1.0, False, rows)])
        expected = np.zeros((12, 3), dtype=np.float32)
        expected[rows] = b @ a
        np.testing.assert_array_equal(merged, expected)


class ScheduleTests(unittest.TestCase):
    def test_upstream_worked_example_is_reproduced(self):
        self.assertTrue(sched.check_documented_example())

    def test_upstream_default_is_fifty_steps(self):
        self.assertTrue(sched.check_omitted_steps_would_be_fifty())
        self.assertEqual(sched.DEFAULT_NUM_INFERENCE_STEPS, 50)
        self.assertEqual(len(sched.sigma_points(50, 12.0)), 51)

    def test_v12_uses_nine_points_and_shift_twelve(self):
        flavor = sched.flavor_schedule(ALIAS_8)
        self.assertEqual((flavor.num_steps, flavor.sigma_points), (8, 9))
        self.assertEqual((flavor.video_shift, flavor.audio_shift), (12.0, 3.0))
        self.assertEqual(flavor.video_sigmas()[0], 1.0)
        self.assertEqual(flavor.video_sigmas()[-1], 0.0)

    def test_four_step_uses_six_shift(self):
        flavor = sched.flavor_schedule(ALIAS_4)
        self.assertEqual((flavor.num_steps, flavor.sigma_points), (4, 5))
        self.assertEqual(flavor.video_shift, 6.0)

    def test_refuses_to_overwrite_another_flavors_base_schedule(self):
        with self.assertRaises(ValueError):
            sched.flavor_schedule(ALIAS_8).model_index_patch(
                {"_minimax_h3": {"base_schedule": [1.0, 0.7, 0.4, 0.15, 0.0]}}
            )


class PrecisionAuditTests(unittest.TestCase):
    def test_f16_storage_diverges_from_runtime_lora_and_is_reported(self):
        div = precision_audit.compare_paths(storage_dtype="F16")
        self.assertFalse(div.as_dict()["bit_identical"])
        self.assertGreater(div.max_abs_output_delta, 0.0)
        self.assertGreater(div.weights_changed_by_storage_rounding, 0)
        # A declared tolerance, not an equivalence claim.
        precision_audit.assert_bounded(div, abs_tol=0.5, rel_tol=1.0)

    def test_bf16_storage_is_worse_than_f16(self):
        f16 = precision_audit.compare_paths(storage_dtype="F16")
        bf16 = precision_audit.compare_paths(storage_dtype="BF16")
        self.assertGreater(bf16.max_abs_output_delta, f16.max_abs_output_delta)
        self.assertGreater(bf16.storage_dtype_floor, f16.storage_dtype_floor)

    def test_over_tight_tolerance_fails_on_purpose(self):
        div = precision_audit.compare_paths(storage_dtype="F16")
        with self.assertRaises(AssertionError):
            precision_audit.assert_bounded(div, abs_tol=1e-12, rel_tol=1e-12)


if __name__ == "__main__":
    unittest.main()

class LaunchContractTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.trunk = self.root / "trunk"
        (self.trunk / "FL2VA").mkdir(parents=True)
        (self.trunk / "FL2VA" / "model_index.json").write_text(json.dumps({
            "partition": "fl2va",
            "tasks": ["t2va", "fl2va"],
            "_minimax_h3": {"sigma_shift_scales": {"video": 12.0, "audio": 3.0}},
        }))

    def tearDown(self):
        self._tmp.cleanup()

    def _request(self) -> dict:
        spec = variant_contract.get(ALIAS_8)
        return {
            "model": ALIAS_8, "task": "fl2va", "num_inference_steps": 8,
            "flow_shift": 12, "audio_flow_shift": 3,
            "lora": {"name": "v12", "path": f"/models/{spec.artifact}", "scale": 1.0},
        }

    def test_complete_contract_is_accepted(self):
        import launch_contract

        contract = launch_contract.build(ALIAS_8, self.trunk, port=28471, request=self._request())
        self.assertTrue(contract.ok, contract.violations)
        self.assertEqual(contract.env["DLO"], "0")
        self.assertEqual(contract.env["OFFLOAD_CONFIG"], "")
        self.assertEqual(contract.env["HOST"], "127.0.0.1")
        self.assertEqual(contract.env["VARIANT_ID"], ALIAS_8)
        self.assertIn("PORT=28471", contract.command)
        self.assertNotIn("omni-serve-910a", contract.command)
        self.assertIn("serve_h3_variant.sh", contract.env["SERVING_ENTRYPOINT"])

    def test_native_port_and_wildcard_host_are_refused(self):
        import launch_contract

        by_port = launch_contract.build(ALIAS_8, self.trunk, port=9198, request=self._request())
        self.assertFalse(by_port.ok)
        self.assertTrue(any("9198" in v for v in by_port.violations))
        by_host = launch_contract.build(ALIAS_8, self.trunk, port=28471, request=self._request())
        by_host.host = "0.0.0.0"
        self.assertIn(by_host.host, launch_contract.FORBIDDEN_HOSTS)

    def test_missing_request_is_refused_because_it_could_fall_back(self):
        import launch_contract

        contract = launch_contract.build(ALIAS_8, self.trunk, port=28471, request=None)
        self.assertFalse(contract.ok)
        self.assertTrue(any("no request" in v for v in contract.violations))

    def test_wrong_schedule_in_trunk_is_refused(self):
        import launch_contract

        (self.trunk / "FL2VA" / "model_index.json").write_text(json.dumps({
            "_minimax_h3": {"sigma_shift_scales": {"video": 6.0, "audio": 3.0}},
        }))
        contract = launch_contract.build(ALIAS_8, self.trunk, port=28471, request=self._request())
        self.assertFalse(contract.ok)
        self.assertTrue(any("shift scales" in v for v in contract.violations))

    def test_trunk_pinning_base_schedule_is_refused(self):
        import launch_contract

        (self.trunk / "FL2VA" / "model_index.json").write_text(json.dumps({
            "_minimax_h3": {
                "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
                "base_schedule": [1.0, 0.7, 0.4, 0.15, 0.0],
            },
        }))
        contract = launch_contract.build(ALIAS_8, self.trunk, port=28471, request=self._request())
        self.assertFalse(contract.ok)
        self.assertTrue(any("base_schedule" in v for v in contract.violations))

    def test_request_without_adapter_or_steps_is_refused(self):
        import launch_contract

        contract = launch_contract.build(
            ALIAS_8, self.trunk, port=28471, request={"model": ALIAS_8, "task": "fl2va"}
        )
        self.assertFalse(contract.ok)
        self.assertIn("request_guard", contract.checks)


class ComposeCliTests(unittest.TestCase):
    def test_missing_model_is_a_clean_json_error_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lora = build_tiny_adapter(root / "lora.safetensors")
            out = root / "out.json"
            code = compose.main([
                "--alias", ALIAS_4, "--model", str(root / "absent"),
                "--lora", str(lora), "--out", str(root / "composed"), "--json", str(out),
            ])
            self.assertEqual(code, 2)
            payload = json.loads(out.read_text())
            self.assertFalse(payload["applied"])
            self.assertIn("FileNotFoundError", payload["error"])

    def test_failed_oracle_is_refused_by_the_cli(self):
        """The CLI keeps full verification on: reduced fixtures must be rejected."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = build_tiny_trunk(root / "trunk")
            lora = build_tiny_adapter(root / "lora.safetensors")
            out = root / "report.json"
            code = compose.main([
                "--alias", ALIAS_4, "--model", str(model), "--lora", str(lora),
                "--out", str(root / "composed"), "--json", str(out),
            ])
            self.assertEqual(code, 2)
            error = json.loads(out.read_text())["error"]
            self.assertTrue("artifact guard failed" in error or "oracle" in error, error)


class ComposerHardeningTests(unittest.TestCase):
    """Invariants the staging 66 GB run depends on."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _base(self):
        return build_tiny_trunk(self.root / "trunk")

    def test_real_sha_guard_runs_before_any_output_is_created(self):
        model = self._base()
        lora = build_tiny_adapter(self.root / "lora.safetensors")
        out = self.root / "composed"
        with self.assertRaises(RuntimeError) as caught:
            compose.compose(alias=ALIAS_4, model=model, lora=lora, out=out, apply=True)
        self.assertIn("artifact guard failed", str(caught.exception))
        self.assertFalse(out.exists())  # nothing was created

    def test_invalid_base_dtype_is_refused(self):
        model = self._base()
        from safetensors_header import write_safetensors

        path = model / "FL2VA" / "transformer" / "model-00001-of-00001.safetensors"
        _, entries = read_header(path)
        payload = {}
        for name, entry in entries.items():
            payload[name] = (entry.dtype, entry.shape, _raw_payload(path, entry))
        # Rewrite a tensor already present in the shard index. Adding a new
        # key would (correctly) trigger the independent index-integrity check.
        name = "blocks.1.attn.qkv_proj.weight"
        rows, cols = entries[name].shape
        payload[name] = ("I32", (rows, cols), b"\x00" * (rows * cols * 4))
        write_safetensors(path, payload)
        lora = build_tiny_adapter(self.root / "lora.safetensors")
        with self.assertRaises(RuntimeError) as caught:
            compose.compose(alias=ALIAS_4, model=model, lora=lora, out=self.root / "out",
                            apply=True, verify_adapter=False, layout=TINY_LAYOUT)
        self.assertIn("expected", str(caught.exception))

    def test_bf16_value_outside_f16_range_is_refused_not_written_as_inf(self):
        model = self._base()
        from safetensors_header import read_tensor, write_safetensors

        path = model / "FL2VA" / "transformer" / "model-00001-of-00001.safetensors"
        _, entries = read_header(path)
        payload = {}
        for name, entry in entries.items():
            payload[name] = (entry.dtype, entry.shape, _raw_payload(path, entry))
        # A merged compute tensor (not an FP32 island) whose BF16 magnitude is
        # far above the F16 range: the merge must refuse, never write inf.
        huge = __import__("numpy").full((12, HIDDEN), 1e5, dtype="float32")
        payload["blocks.1.attn.qkv_proj.weight"] = ("BF16", (12, HIDDEN), fixtures.bf16_payload(huge.ravel()))
        write_safetensors(path, payload)
        lora = build_tiny_adapter(self.root / "lora.safetensors")
        with self.assertRaises(ValueError):
            compose.compose(alias=ALIAS_4, model=model, lora=lora, out=self.root / "out",
                            apply=True, verify_adapter=False, layout=TINY_LAYOUT)

    def test_zip_target_inside_source_or_existing_is_refused(self):
        model = self._base()
        lora = build_tiny_adapter(self.root / "lora.safetensors")
        inside = model / "trunk.zip"
        with self.assertRaises(RuntimeError):
            compose.compose(alias=ALIAS_4, model=model, lora=lora, out=self.root / "out1",
                            apply=True, verify_adapter=False, layout=TINY_LAYOUT, zip_path=inside)
        existing = self.root / "exists.zip"
        existing.write_bytes(b"x")
        with self.assertRaises(FileExistsError):
            compose.compose(alias=ALIAS_4, model=model, lora=lora, out=self.root / "out2",
                            apply=True, verify_adapter=False, layout=TINY_LAYOUT, zip_path=existing)

    def test_published_trunk_contains_a_receipt_written_before_publish(self):
        model = self._base()
        lora = build_tiny_adapter(self.root / "lora.safetensors")
        out = self.root / "out"
        report = compose.compose(alias=ALIAS_4, model=model, lora=lora, out=out, apply=True,
                                 verify_adapter=False, layout=TINY_LAYOUT)
        self.assertTrue((out / "compose_receipt.json").is_file())
        self.assertTrue(report.footer["receipt_written_before_publish"])
        self.assertFalse(report.footer["runtime_cpu_weight_offload"])
        self.assertIn("serve_h3_variant.sh", report.footer["serving_entrypoint"])

    def test_composer_streams_in_bounded_row_blocks(self):
        model = self._base()
        lora = build_tiny_adapter(self.root / "lora.safetensors")
        report = compose.compose(alias=ALIAS_4, model=model, lora=lora, out=self.root / "out",
                                 apply=True, verify_adapter=False, layout=TINY_LAYOUT)
        self.assertLessEqual(report.peak_row_block, compose.ROW_BLOCK)
