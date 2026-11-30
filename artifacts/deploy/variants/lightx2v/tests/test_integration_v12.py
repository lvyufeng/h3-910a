#!/usr/bin/env python3
"""Integration tests for the verified v1.2 mapping, oracle and request guard.

These use header *facts* (name -> dtype/shape), so the full 312 + 51 tensor
inventory of the published artifact is exercised without any weight payload, any
accelerator, or any dependency beyond the standard library.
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

import fixtures  # noqa: E402
import oracle  # noqa: E402
import request_guard  # noqa: E402
import upstream_contract as up  # noqa: E402
import variant_contract  # noqa: E402

ALIAS_8 = oracle.ALIAS_8
ALIAS_4 = oracle.ALIAS_4


class UpstreamMappingTests(unittest.TestCase):
    def test_published_inventory_counts_match_the_verified_artifact(self):
        # 50 transformer blocks + 2 token-refiner blocks, six targets each.
        self.assertEqual(len(up.expected_raw_targets(require_adaln=False)), 312)
        self.assertEqual(len(up.expected_raw_targets(require_adaln=True)), 363)
        self.assertEqual(len(up.ADALN_RAW_TARGETS), 51)
        self.assertEqual(up.ADALN_BLOCK_TARGETS[0], "transformer_blocks.0.adaln_proj.linear")
        self.assertEqual(up.ADALN_RAW_TARGETS[-1], "norm_out.linear")

    def test_spec_pins_v12_to_eight_steps_and_shift_twelve(self):
        spec = up.turbo_spec_from_filename(up.V1_2_8STEP_FILENAME)
        self.assertEqual(spec["denoise_steps"], 8)
        self.assertEqual(spec["sigma_points"], 9)
        self.assertEqual(spec["video_shift"], 12.0)   # breaks the 768p=6 rule
        self.assertEqual(spec["audio_shift"], 3.0)
        self.assertEqual(spec["supported_tasks"], ("t2va", "fl2va"))
        four = up.turbo_spec_from_filename("minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors")
        self.assertEqual((four["denoise_steps"], four["video_shift"]), (4, 6.0))

    def test_every_native_target_matches_the_round122_base_layout(self):
        q = up.qkv_grouped_ranges("q")
        k = up.qkv_grouped_ranges("k")
        v = up.qkv_grouped_ranges("v")
        cases = {
            "transformer_blocks.3.attn.to_q": ("blocks.3.attn.qkv_proj.weight", q, False),
            "transformer_blocks.3.attn.to_k": ("blocks.3.attn.qkv_proj.weight", k, False),
            "transformer_blocks.3.attn.to_v": ("blocks.3.attn.qkv_proj.weight", v, False),
            "transformer_blocks.3.attn.to_out.0": ("blocks.3.attn.out_proj.weight", (), False),
            "transformer_blocks.3.ff.net.0.proj": (
                "blocks.3.mlp.fc1.weight", ((0, 14336), (14336, 28672)), True),
            "transformer_blocks.3.ff.net.2": ("blocks.3.mlp.fc2.weight", (), False),
            "norm_out.linear": ("final_layer.adaln_proj.linear.weight", (), False),
            "transformer_blocks.3.adaln_proj.linear": ("blocks.3.adaln_proj.linear.weight", (), False),
            "token_refiner.refiner_blocks.1.attn.to_v": (
                "token_refiner.blocks.1.attn.qkv_proj.weight", v, False),
        }
        for raw, (weight, ranges, swap) in cases.items():
            target = up.native_target(raw)
            self.assertEqual(target.weight, weight, raw)
            self.assertEqual(target.row_ranges, ranges, raw)
            self.assertEqual(target.b_needs_gate_swap, swap, raw)

    def test_adaln_pairs_are_rank16_alpha16_and_need_no_row_reordering(self):
        for raw in up.ADALN_RAW_TARGETS:
            target = up.native_target(raw)
            self.assertEqual(target.rank, 16, raw)
            self.assertEqual(target.alpha, 16.0, raw)
            self.assertEqual(target.row_ranges, (), raw)

    def test_qkv_layout_is_proven_per_head_grouped_from_round124_source(self):
        self.assertTrue(up.QKV_GROUPED_LAYOUT_PROVEN)
        self.assertEqual((up.NUM_ATTENTION_HEADS, up.ATTENTION_HEAD_DIM), (56, 128))
        self.assertEqual(up.QKV_GROUP_STRIDE, 384)
        self.assertEqual(56 * 384, 21504)  # fused qkv rows
        self.assertTrue(up.FC1_GATE_FIRST and up.FC1_SAFE_MERGE_PROVEN)
        self.assertIn("round124", up.QKV_LAYOUT_SOURCE)
        # Grouped rows are NOT the contiguous [Q|K|V] blocks a naive merge assumes.
        self.assertNotEqual(up.grouped_target_rows("q"), tuple(range(7168)))
        self.assertEqual(up.grouped_target_rows("q")[128], 384)   # head 1 q
        self.assertEqual(up.grouped_target_rows("k")[0], 128)     # head 0 k
        self.assertEqual(up.grouped_target_rows("v")[0], 256)     # head 0 v

    def test_grouped_packed_round_trip_is_identity_and_contiguous_is_wrong(self):
        perm = up.grouped_row_permutation()
        self.assertEqual(len(perm), 21504)
        self.assertEqual(len(set(perm)), 21504)  # a permutation, no duplicates
        grouped = [f"row{i}" for i in range(21504)]
        packed = [grouped[i] for i in perm]      # runtime reorder (round124)
        rebuilt = [None] * 21504
        for slot, row in enumerate(perm):
            rebuilt[row] = packed[slot]          # inverse, as a merge must scatter
        self.assertEqual(rebuilt, grouped)
        # Contrast: writing adapter q rows contiguously is observably wrong.
        contiguous = list(range(7168))
        correct = list(up.grouped_target_rows("q"))
        self.assertNotEqual(contiguous, correct)
        wrong = [None] * 21504
        for j, row in enumerate(contiguous[:7168]):
            wrong[row] = f"q{j}"
        right = [None] * 21504
        for j, row in enumerate(correct):
            right[row] = f"q{j}"
        self.assertNotEqual(wrong, right)
        # q row 128 (head 1) belongs at checkpoint row 384; row 128 is head-0 K,
        # so the contiguous rule writes Q into K's slot and leaves head-1 Q empty.
        self.assertEqual(right[0], "q0")
        self.assertEqual(right[384], "q128")
        self.assertIsNone(right[128])
        self.assertEqual(wrong[128], "q128")
        # Row 384 is head-1 Q, where the contiguous rule puts q384 but the
        # grouped rule puts q128; both are wrong for the other's layout.
        self.assertEqual(wrong[384], "q384")
        self.assertEqual(right[384], "q128")


class OracleArtifactTests(unittest.TestCase):
    def test_verified_v12_facts_pass(self):
        payload = fixtures.v12_header_facts()
        report = oracle.check_artifact(
            ALIAS_8, payload["artifact"], metadata=payload["metadata"], filename=payload["filename"])
        self.assertTrue(report.passed, report.as_dict()["findings"][:5])
        self.assertEqual(report.facts["target_counts"]["observed"], 363)

    def test_missing_adaln_branch_is_refused(self):
        payload = fixtures.v12_header_facts(with_adaln=False)
        report = oracle.check_artifact(ALIAS_8, payload["artifact"], metadata=payload["metadata"])
        self.assertFalse(report.passed)
        self.assertIn("missing_targets", {f["code"] for f in report.findings})

    def test_alias_and_filename_disagree_is_refused(self):
        payload = fixtures.v12_header_facts(filename="minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors")
        report = oracle.check_artifact(ALIAS_8, payload["artifact"], filename=payload["filename"])
        self.assertFalse(report.passed)
        self.assertIn("filename_is_the_contract", {f["code"] for f in report.findings})

    def test_wrong_adaln_rank_is_refused(self):
        payload = fixtures.v12_header_facts(adaln_rank=128)
        report = oracle.check_artifact(ALIAS_8, payload["artifact"])
        self.assertFalse(report.passed)
        codes = {f["code"] for f in report.findings}
        self.assertTrue({"adaln_rank_wrong", "shape_mismatch"} & codes, codes)

    def test_wrong_main_rank_is_refused(self):
        payload = fixtures.v12_header_facts(main_rank=64)
        report = oracle.check_artifact(ALIAS_8, payload["artifact"])
        self.assertFalse(report.passed)
        self.assertIn("main_rank_wrong", {f["code"] for f in report.findings})

    def test_unexpected_target_is_refused(self):
        payload = fixtures.v12_header_facts()
        payload["artifact"]["transformer_blocks.0.attn.to_extra.lora_A.default.weight"] = ("BF16", (128, 5376))
        payload["artifact"]["transformer_blocks.0.attn.to_extra.lora_B.default.weight"] = ("BF16", (7168, 128))
        report = oracle.check_artifact(ALIAS_8, payload["artifact"])
        self.assertFalse(report.passed)
        self.assertIn("unexpected_targets", {f["code"] for f in report.findings})

    def test_metadata_alpha_disagreeing_with_artifact_is_refused(self):
        payload = fixtures.v12_header_facts()
        report = oracle.check_artifact(ALIAS_8, payload["artifact"], metadata={"alpha": "8"})
        self.assertFalse(report.passed)
        self.assertIn("alpha_pin_mismatch", {f["code"] for f in report.findings})

    def test_rank0_bf16_alphas_are_the_verified_shape(self):
        payload = fixtures.v12_header_facts()
        report = oracle.check_artifact(ALIAS_8, payload["artifact"], metadata=payload["metadata"])
        self.assertTrue(report.passed)
        self.assertNotIn("alpha_not_scalar", {f["code"] for f in report.findings})

    def test_rank1_alpha_is_rejected_unless_the_legacy_contract_is_opted_into(self):
        payload = fixtures.v12_header_facts(alpha_shape=(1,))
        strict = oracle.check_artifact(ALIAS_8, payload["artifact"])
        self.assertIn("alpha_not_scalar", {f["code"] for f in strict.findings})
        legacy = oracle.check_artifact(ALIAS_8, payload["artifact"], accept_legacy_vector_alpha=True)
        self.assertNotIn("alpha_not_scalar", {f["code"] for f in legacy.findings})
        self.assertIn("alpha_rank1_legacy", {f["code"] for f in legacy.findings})

    def test_literal_alpha_values_are_decoded_from_the_file_with_the_stdlib(self):
        import tempfile

        from safetensors_header import read_header
        import oracle as _oracle

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "alphas.safetensors"
            fixtures.write_alpha_probe(path, main=128.0, adaln=16.0)
            facts, _ = _oracle._facts_from_file(path)
            values = _oracle.read_alpha_values(path, facts)
            self.assertEqual(values["ok_main"], 128.0)
            self.assertEqual(values["ok_adaln"], 16.0)
            self.assertEqual(values["bad_main"], 64.0)
            report = oracle.check_artifact(
                ALIAS_4,
                facts,
                filename=oracle.EXPECTED_FILENAMES[ALIAS_4],
                alpha_values={"ok_main": 128.0, "bad_main": 64.0},
            )
            self.assertIn("alpha_value_mismatch", {f["code"] for f in report.findings})

    def test_missing_alpha_tensors_are_refused_for_v12(self):
        payload = fixtures.v12_header_facts()
        for name in [n for n in payload["artifact"] if n.endswith(".alpha")]:
            del payload["artifact"][name]
        report = oracle.check_artifact(ALIAS_8, payload["artifact"])
        self.assertFalse(report.passed)
        self.assertIn("adaln_alpha_missing", {f["code"] for f in report.findings})

    def test_four_step_artifact_does_not_need_adaln(self):
        facts = fixtures.v12_header_facts(with_adaln=False)
        four = oracle.check_artifact(ALIAS_4, facts["artifact"], metadata={"alpha": "128"},
                                     filename=oracle.EXPECTED_FILENAMES[ALIAS_4])
        self.assertTrue(four.passed, four.as_dict()["findings"][:4])


class ComposePlanTests(unittest.TestCase):
    def test_plan_derives_fused_targets_and_keeps_base_dtypes_untouched(self):
        artifact = fixtures.v12_header_facts()["artifact"]
        base = fixtures.native_base_facts()  # raw ts-134 reference: BF16 merged targets
        report = oracle.compose_plan(ALIAS_8, artifact, base, main_alpha=128.0)
        plan = report.facts["plan"]
        # 50 transformer blocks + 2 token-refiner blocks, 4 fused-in weights each,
        # plus 50 block AdaLN pairs and 1 output-norm AdaLN pair.
        self.assertEqual(plan["target_weights"], 50 * 4 + 2 * 4 + 51)
        self.assertEqual(plan["fused_qkv_weights"], 50 + 2)
        self.assertEqual(plan["fused_fc1_weights"], 50 + 2)
        # The raw ts-134 base is BF16 for every adapter target; the enumerated
        # FP32 islands are patch/time/final projections the adapter never touches.
        self.assertEqual(plan["dtype_policy"]["fp32_declared_by_header"], 0)
        self.assertEqual(plan["dtype_policy"]["observed_dtypes"], {"BF16": 259})
        self.assertEqual(plan["dtype_policy"]["adapter_targets_overlapping_fp32_islands"], [])
        self.assertEqual(plan["dtype_policy"]["fp32_island_names_enumerated"], 12)
        self.assertTrue(plan["dtype_policy"]["preserve_base_dtype"])
        self.assertEqual(report.facts["qkv_native_layout"]["row_ranges_per_projection"], 56)
        # Mapping is proven, but adaptation is still gated on a hardware test.
        self.assertEqual(report.exit_code, 3)
        self.assertTrue(any("hardware equivalence" in f["detail"] for f in report.findings))

    def test_dtype_policy_never_invents_fp32_islands_and_rejects_f32_targets(self):
        artifact = fixtures.v12_header_facts()["artifact"]
        # A base header that claims FP32 for an adapter target contradicts the
        # enumerated island list, so it must be refused rather than "preserved".
        base = fixtures.native_base_facts(adaln_dtype="F32")
        report = oracle.compose_plan(ALIAS_8, artifact, base, main_alpha=128.0)
        self.assertIn("merged_target_dtype_unexpected", {f["code"] for f in report.findings})
        self.assertEqual(report.facts["plan"]["dtype_policy"]["fp32_declared_by_header"], 51)

    def test_fp16_910a_conversion_base_is_accepted(self):
        artifact = fixtures.v12_header_facts()["artifact"]
        base = fixtures.native_base_facts(qkv_dtype="F16", merged_dtype="F16", adaln_dtype="F16")
        report = oracle.compose_plan(ALIAS_8, artifact, base, main_alpha=128.0)
        self.assertNotIn("merged_target_dtype_unexpected", {f["code"] for f in report.findings})
        self.assertEqual(report.facts["plan"]["dtype_policy"]["observed_dtypes"], {"F16": 259})

    def test_plan_fails_when_a_base_weight_is_missing(self):
        artifact = fixtures.v12_header_facts()["artifact"]
        base = fixtures.native_base_facts()
        del base["blocks.7.attn.qkv_proj.weight"]
        report = oracle.compose_plan(ALIAS_8, artifact, base, main_alpha=128.0)
        self.assertIn("base_weight_missing", {f["code"] for f in report.findings})

    def test_plan_rejects_a_non_compute_dtype_on_a_merged_target(self):
        artifact = fixtures.v12_header_facts()["artifact"]
        base = fixtures.native_base_facts(qkv_dtype="F32")
        report = oracle.compose_plan(ALIAS_8, artifact, base, main_alpha=128.0)
        self.assertIn("merged_target_dtype_unexpected", {f["code"] for f in report.findings})

    def test_cli_runs_from_synthetic_facts_file(self):
        payload = fixtures.v12_header_facts()
        payload["base"] = fixtures.native_base_facts()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "facts.json"
            path.write_text(json.dumps(payload))
            out = Path(tmp) / "report.json"
            code = oracle.main(["--alias", ALIAS_8, "--facts", str(path), "--json", str(out)])
            self.assertEqual(code, 3)  # verified mapping, qkv order still unproven
            report = json.loads(out.read_text())
            self.assertTrue(report["facts"]["target_counts"]["observed"] == 363)


class RequestGuardTests(unittest.TestCase):
    def _good(self, alias=ALIAS_8) -> dict:
        spec = variant_contract.get(alias)
        return {
            "model": alias,
            "task": "fl2va",
            "num_inference_steps": spec.num_inference_steps,
            "flow_shift": spec.flow_shift,
            "audio_flow_shift": spec.audio_flow_shift,
            "lora": {"name": "h3-turbo", "path": f"/models/{spec.artifact}", "scale": 1.0},
        }

    def test_complete_request_is_accepted_for_both_variants(self):
        for alias in (ALIAS_4, ALIAS_8):
            verdict = request_guard.enforce(alias, self._good(alias))
            self.assertTrue(verdict.ok, (alias, verdict.as_dict()))

    def test_nested_fields_cannot_override_or_supply_activation(self):
        request = self._good()
        verdict = request_guard.enforce(ALIAS_8, request, extra_params={"num_inference_steps": 4})
        self.assertTrue(any("conflicting" in v for v in verdict.violations))
        actual_lora = request.pop("lora")
        verdict = request_guard.enforce(ALIAS_8, request, extra_params={"lora": actual_lora})
        self.assertTrue(any("lora must be a top-level field" in v for v in verdict.violations))

    def test_missing_model_is_refused_instead_of_defaulting(self):
        request = self._good()
        del request["model"]
        verdict = request_guard.enforce(ALIAS_8, request)
        self.assertIn("missing explicit model", " ".join(verdict.violations))

    def test_missing_lora_is_refused_because_the_adapter_would_be_inactive(self):
        request = self._good()
        del request["lora"]
        verdict = request_guard.enforce(ALIAS_8, request)
        self.assertTrue(any("stays inactive" in v for v in verdict.violations))

    def test_missing_steps_would_fall_back_to_49_and_is_refused(self):
        request = self._good()
        del request["num_inference_steps"]
        verdict = request_guard.enforce(ALIAS_8, request)
        self.assertTrue(any("49-step" in v for v in verdict.violations))

    def test_missing_flow_shift_is_refused(self):
        request = self._good()
        del request["flow_shift"]
        verdict = request_guard.enforce(ALIAS_8, request)
        self.assertTrue(any("missing flow_shift" in v for v in verdict.violations))

    def test_wrong_shift_and_steps_are_refused(self):
        request = self._good()
        request["flow_shift"] = 6.0
        request["num_inference_steps"] = 4
        verdict = request_guard.enforce(ALIAS_8, request)
        self.assertEqual(len([v for v in verdict.violations if "flow_shift" in v or "num_inference_steps" in v]), 2)

    def test_ref2va_task_on_fl2va_artifact_is_refused(self):
        request = self._good()
        request["task"] = "ref2va"
        self.assertIn("not served by", " ".join(request_guard.enforce(ALIAS_8, request).violations))

    def test_substituted_or_renamed_artifact_is_refused(self):
        request = self._good()
        request["lora"]["path"] = "/models/renamed-turbo.safetensors"
        self.assertTrue(any("does not name the pinned artifact" in v
                            for v in request_guard.enforce(ALIAS_8, request).violations))

    def test_non_unity_scale_is_refused(self):
        request = self._good()
        request["lora"]["scale"] = 0.5
        self.assertTrue(any("scale" in v for v in request_guard.enforce(ALIAS_8, request).violations))

    def test_known_traps_are_refused(self):
        for field, value, hint in (
            ("base_schedule", [1.0, 0.7, 0.4, 0.15, 0.0], "base_schedule"),
            ("lora_application", "merged", "lora_application=merged"),
            ("quantization", "fp8", "quantization"),
        ):
            request = self._good()
            request[field] = value
            verdict = request_guard.enforce(ALIAS_8, request)
            self.assertTrue(any(hint in v for v in verdict.violations), (field, verdict.violations))

    def test_task_and_shift_can_be_in_extra_params(self):
        request = {"model": ALIAS_8, "num_inference_steps": 8,
                   "lora": {"path": f"/m/{variant_contract.get(ALIAS_8).artifact}", "scale": 1.0}}
        extra = {"task": "t2va", "flow_shift": 12, "audio_flow_shift": 3}
        self.assertTrue(request_guard.enforce(ALIAS_8, request, extra_params=extra).ok)

    def test_cli_rejects_with_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "req.json"
            path.write_text(json.dumps({"model": ALIAS_8}))  # nothing else supplied
            self.assertEqual(request_guard.main(["--alias", ALIAS_8, "--request", str(path)]), 2)


if __name__ == "__main__":
    unittest.main()