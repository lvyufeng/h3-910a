#!/usr/bin/env python3
"""Unit tests for the LightX2V Turbo variant guard and premerge.

No real weights, no accelerator, no server.  Run with:

    python3 -m unittest discover -s artifacts/deploy/variants/lightx2v/tests -v
"""

from __future__ import annotations

import hashlib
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
import inspect_artifact as guard  # noqa: E402
import premerge  # noqa: E402
import variant_contract as contract  # noqa: E402


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ContractTests(unittest.TestCase):
    def test_public_aliases_are_the_ones_promised_to_users(self):
        self.assertEqual(
            sorted(contract.VARIANTS),
            ["minimax-h3-turbo-fl2va-4-v10", "minimax-h3-turbo-fl2va-8-v12"],
        )

    def test_the_two_variants_differ_exactly_where_the_publisher_says(self):
        four = contract.get("minimax-h3-turbo-fl2va-4-v10")
        eight = contract.get("minimax-h3-turbo-fl2va-8-v12")
        # 768p artefacts are shift 6, except 8step_v1.2 which is shift 12.
        self.assertEqual(four.flow_shift, 6.0)
        self.assertEqual(eight.flow_shift, 12.0)
        self.assertEqual(four.num_inference_steps, 4)
        self.assertEqual(eight.num_inference_steps, 8)
        self.assertEqual(four.denoiser_forwards, four.num_inference_steps)
        self.assertEqual(eight.denoiser_forwards, eight.num_inference_steps)
        self.assertEqual((four.audio_flow_shift, eight.audio_flow_shift), (3.0, 3.0))
        self.assertEqual((four.rank, eight.rank), (128, 128))
        # Only v1.2 carries the timestep-modulation branch.
        self.assertFalse(four.adaln.present)
        self.assertTrue(eight.adaln.present)
        self.assertEqual(eight.adaln.rank, 16)
        self.assertEqual(eight.adaln.expected_pairs, 51)  # 50 blocks + output layer
        self.assertTrue(eight.adaln.key_prefix_known)  # verified against upstream rev 8656334235
        self.assertEqual(eight.adaln.norm_module, "norm_out.linear")
        self.assertEqual(eight.adaln.block_module_template,
                         "transformer_blocks.{index}.adaln_proj.linear")

    def test_delta_scale_is_alpha_over_rank_not_a_bare_alpha(self):
        for alias, spec in contract.VARIANTS.items():
            self.assertEqual(spec.effective_delta_scale, spec.alpha / 128, alias)

    def test_each_variant_pins_a_distinct_file_and_digest(self):
        artifacts = {spec.artifact for spec in contract.VARIANTS.values()}
        digests = {spec.sha256 for spec in contract.VARIANTS.values()}
        self.assertEqual(len(artifacts), 2)
        self.assertEqual(len(digests), 2)
        for spec in contract.VARIANTS.values():
            self.assertEqual(len(spec.sha256), 64)
            self.assertEqual(spec.revision, contract.PINNED_REVISION)
            self.assertNotIn("_comfyui_", spec.artifact)

    def test_runtime_support_check_fails_closed_when_absent(self):
        with self.assertRaises(RuntimeError):
            contract.require_supported_by_runtime("minimax-h3-turbo-fl2va-8-v12", {})
        spec = contract.get("minimax-h3-turbo-fl2va-8-v12")
        contract.require_supported_by_runtime(spec.alias, {spec.artifact: object()})


class InspectTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _lora(self, alias: str = "minimax-h3-turbo-fl2va-4-v10", **kwargs) -> Path:
        spec = contract.get(alias)
        return fixtures.lora_file(self.root / spec.artifact, **kwargs)

    def test_matching_four_step_artifact_passes_and_reports_observed_evidence(self):
        spec = contract.get("minimax-h3-turbo-fl2va-4-v10")
        path = self._lora()
        report = guard.inspect_artifact(spec.alias, path, expected_sha256=_digest(path))
        self.assertEqual(report.exit_code, 0, report.as_dict())
        obs = report.observations
        self.assertEqual(obs["rank_histogram"], {"128": 3})
        self.assertEqual(obs["adaln_pairs_by_rank"], 0) if "adaln_pairs_by_rank" in obs else None
        self.assertIn("sha256_verified", {f.code for f in report.findings})

    def test_wrong_digest_is_a_hard_stop(self):
        spec = contract.get("minimax-h3-turbo-fl2va-4-v10")
        path = self._lora()
        report = guard.inspect_artifact(spec.alias, path)  # uses the locked digest
        self.assertEqual(report.exit_code, 2)
        self.assertIn("sha256_mismatch", {f.code for f in report.findings})

    def test_fused_comfyui_export_is_refused_by_name(self):
        spec = contract.get("minimax-h3-turbo-fl2va-4-v10")
        path = fixtures.lora_file(self.root / spec.artifact.replace("_bf16", "_comfyui_bf16"))
        report = guard.inspect_artifact(spec.alias, path, expected_sha256=_digest(path))
        self.assertEqual(report.exit_code, 2)
        codes = {f.code for f in report.findings}
        self.assertIn("fused_comfyui_export", codes)
        self.assertIn("artifact_filename_mismatch", codes)

    def test_renamed_file_is_refused_because_filename_is_the_contract(self):
        spec = contract.get("minimax-h3-turbo-fl2va-8-v12")
        path = fixtures.lora_file(self.root / "my-renamed-turbo.safetensors", modules=2)
        report = guard.inspect_artifact(spec.alias, path, expected_sha256=_digest(path))
        self.assertEqual(report.exit_code, 2)
        self.assertIn("artifact_filename_mismatch", {f.code for f in report.findings})

    def test_orphan_factor_and_bad_layout_are_caught(self):
        spec = contract.get("minimax-h3-turbo-fl2va-4-v10")
        path = self.root / spec.artifact
        import safetensors_header as st

        st.write_safetensors(
            path,
            {
                "transformer.blocks.0.attn.qkv_proj.lora_A.weight": ("F16", (128, 8), bytes(128 * 8 * 2)),
            },
        )
        report = guard.inspect_artifact(spec.alias, path, expected_sha256=_digest(path))
        self.assertEqual(report.exit_code, 2)
        self.assertIn("orphan_lora_factor", {f.code for f in report.findings})

    def test_corrupt_header_is_reported_not_crashed(self):
        spec = contract.get("minimax-h3-turbo-fl2va-4-v10")
        path = self._lora()
        fixtures.corrupt_offsets(path)
        report = guard.inspect_artifact(spec.alias, path, expected_sha256=_digest(path))
        self.assertEqual(report.exit_code, 2)
        self.assertIn("header_unreadable", {f.code for f in report.findings})

    def test_v12_requires_the_genuine_rank16_adaln_branch(self):
        alias = "minimax-h3-turbo-fl2va-8-v12"
        spec = contract.get(alias)
        path = fixtures.lora_file(self.root / spec.artifact, modules=3, adaln_pairs=0)
        report = guard.inspect_artifact(alias, path, expected_sha256=_digest(path))
        self.assertEqual(report.exit_code, 2)
        self.assertIn("adaln_branch_missing", {f.code for f in report.findings})

    def test_v12_accepts_a_complete_adaln_branch_with_its_own_alpha(self):
        alias = "minimax-h3-turbo-fl2va-8-v12"
        spec = contract.get(alias)
        # 51 pairs is the published count (50 blocks + output layer).
        path = fixtures.lora_file(self.root / spec.artifact, modules=3, adaln_pairs=51, adaln_alpha=16.0)
        report = guard.inspect_artifact(alias, path, expected_sha256=_digest(path))
        self.assertEqual(report.exit_code, 0, report.as_dict())
        self.assertEqual(report.observations["adaln_pairs_by_rank"], 51)
        self.assertEqual(report.observations["adaln_pairs_by_name"], 51)
        self.assertEqual(report.observations["adaln_pairs_with_own_alpha"], 51)

    def test_v12_matches_the_verified_adaln_key_names_exactly(self):
        """50 block pairs + ``norm_out.linear`` are now verified, not guessed."""

        alias = "minimax-h3-turbo-fl2va-8-v12"
        spec = contract.get(alias)
        path = self.root / spec.artifact
        import sys

        sys.path.insert(0, str(PACKAGE))
        import safetensors_header as st
        import upstream_contract as up

        tensors: dict = {}
        for index in range(3):
            tensors.update(
                fixtures.pair_tensors(f"transformer_blocks.{index}.attn.to_q", 128, 8, 6)
            )
        for raw in up.ADALN_RAW_TARGETS:
            tensors.update(fixtures.pair_tensors(raw, 16, 8, 6, alpha=16.0))
        st.write_safetensors(path, tensors)

        report = guard.inspect_artifact(alias, path, expected_sha256=_digest(path))
        # The rank-128 main branch is intentionally partial here; what matters is
        # that the 51 modulation pairs are recognised by their real names.
        self.assertEqual(report.observations["adaln_pairs_by_rank"], 51)
        self.assertEqual(report.observations["adaln_pairs_by_name"], 51)
        self.assertEqual(report.observations["adaln_pairs_with_own_alpha"], 51)
        self.assertNotIn("adaln_names_partially_undisclosed", {f.code for f in report.findings})

    def test_v12_partial_adaln_branch_is_refused(self):
        alias = "minimax-h3-turbo-fl2va-8-v12"
        spec = contract.get(alias)
        path = fixtures.lora_file(self.root / spec.artifact, modules=3, adaln_pairs=17)
        report = guard.inspect_artifact(alias, path, expected_sha256=_digest(path))
        self.assertEqual(report.exit_code, 2)
        self.assertIn("adaln_pair_count_mismatch", {f.code for f in report.findings})

    def test_v12_adaln_without_its_own_alpha_is_unverifiable_not_accepted(self):
        alias = "minimax-h3-turbo-fl2va-8-v12"
        spec = contract.get(alias)
        path = fixtures.lora_file(self.root / spec.artifact, modules=3, adaln_pairs=51, adaln_alpha=None)
        report = guard.inspect_artifact(alias, path, expected_sha256=_digest(path))
        self.assertEqual(report.exit_code, 3, report.as_dict())
        self.assertIn("adaln_alpha_missing", {f.code for f in report.findings})

    def test_four_step_file_must_not_smuggle_an_adaln_branch(self):
        spec = contract.get("minimax-h3-turbo-fl2va-4-v10")
        path = fixtures.lora_file(self.root / spec.artifact, modules=3, adaln_pairs=51)
        report = guard.inspect_artifact(spec.alias, path, expected_sha256=_digest(path))
        self.assertEqual(report.exit_code, 2)
        self.assertIn("unexpected_adaln_branch", {f.code for f in report.findings})

    def test_contract_rank_absent_is_refused(self):
        spec = contract.get("minimax-h3-turbo-fl2va-4-v10")
        path = fixtures.lora_file(self.root / spec.artifact, modules=3, rank=64)
        report = guard.inspect_artifact(spec.alias, path, expected_sha256=_digest(path))
        self.assertEqual(report.exit_code, 2)
        self.assertIn("contract_rank_absent", {f.code for f in report.findings})

    def test_receipt_cli_round_trip(self):
        spec = contract.get("minimax-h3-turbo-fl2va-4-v10")
        path = self._lora()
        receipt = self.root / "receipt.json"
        code = guard.main(["--alias", spec.alias, "--artifact", str(path), "--receipt", str(receipt)])
        self.assertEqual(code, 2)  # locked digest cannot match a synthetic file
        payload = json.loads(receipt.read_text())
        self.assertFalse(payload["passed"])
        self.assertEqual(payload["exit_code"], 2)


class RequestTests(unittest.TestCase):
    def test_four_step_request_matches(self):
        report = guard.check_request(
            "minimax-h3-turbo-fl2va-4-v10", steps=4, flow_shift=6, task="fl2va", scale=1.0
        )
        self.assertEqual(report.exit_code, 0)

    def test_eight_step_v12_request_matches(self):
        report = guard.check_request(
            "minimax-h3-turbo-fl2va-8-v12", steps=8, flow_shift=12, task="fl2va", scale=1.0
        )
        self.assertEqual(report.exit_code, 0)

    def test_the_common_mistakes_are_all_rejected(self):
        cases = {
            "steps_mismatch": dict(steps=49, flow_shift=6, task="fl2va", scale=1.0),
            "flow_shift_mismatch": dict(steps=4, flow_shift=12, task="fl2va", scale=1.0),
            "task_mismatch": dict(steps=4, flow_shift=6, task="ref2va", scale=1.0),
            "scale_not_unity": dict(steps=4, flow_shift=6, task="fl2va", scale=0.5),
        }
        for code, kwargs in cases.items():
            report = guard.check_request("minimax-h3-turbo-fl2va-4-v10", **kwargs)
            self.assertEqual(report.exit_code, 2, code)
            self.assertIn(code, {f.code for f in report.findings})

    def test_v12_must_not_be_run_on_the_six_shift_recipe(self):
        report = guard.check_request(
            "minimax-h3-turbo-fl2va-8-v12", steps=8, flow_shift=6, task="fl2va", scale=1.0
        )
        self.assertEqual(report.exit_code, 2)
        self.assertIn("flow_shift_mismatch", {f.code for f in report.findings})


class MergeAuditTests(unittest.TestCase):
    """The merge is audit-only: ``--apply`` is hard-disabled by design."""

    ALIAS = "minimax-h3-turbo-fl2va-4-v10"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _artifact(self, **kwargs) -> Path:
        spec = contract.get(self.ALIAS)
        return fixtures.lora_file(self.root / spec.artifact, **kwargs)

    def _audit(self, artifact: Path, model: Path, variant: str = "FL2VA"):
        return premerge.audit(self.ALIAS, artifact, model, variant, expected_sha256=_digest(artifact))

    def test_apply_is_hard_disabled_and_writes_nothing(self):
        spec = contract.get(self.ALIAS)
        artifact = self._artifact()
        out = self.root / "audit.json"
        code = premerge.main([
            "--alias", spec.alias, "--artifact", str(artifact),
            "--model", str(self.root / "model"), "--apply", "--json", str(out)])
        self.assertEqual(code, 2)
        payload = json.loads(out.read_text())
        self.assertFalse(payload["merge_applied"])
        self.assertIn("hard-disabled", payload["error"])
        self.assertFalse((self.root / "model").exists())

    def test_all_three_shard_layouts_are_discovered(self):
        for index_name, expected in (
            ("model.safetensors.index.json", "hf_index"),
            ("diffusion_pytorch_model.safetensors.index.json", "diffusers_index"),
        ):
            model = fixtures.base_model(self.root / f"m-{expected}", index_name=index_name)
            layout = premerge.discover_layout(model / "FL2VA" / "transformer")
            self.assertTrue(layout["found"], index_name)
            self.assertEqual(layout["format"], expected)
            self.assertEqual(len(layout["shards"]), 1)

        bare = fixtures.base_model(self.root / "m-bare")
        for stale in (bare / "FL2VA" / "transformer").glob("*.index.json"):
            stale.unlink()
        layout = premerge.discover_layout(bare / "FL2VA" / "transformer")
        self.assertTrue(layout["found"])
        self.assertEqual(layout["format"], "bare_glob")
        self.assertIsNone(layout["index"])

    def test_missing_transformer_directory_is_reported_not_crashed(self):
        layout = premerge.discover_layout(self.root / "absent")
        self.assertFalse(layout["found"])
        self.assertIn("not a directory", layout["reason"])

    def test_resolve_handles_both_prefix_spellings_and_never_guesses(self):
        base = {"blocks.0.attn.qkv_proj.weight", "transformer.blocks.1.attn.qkv_proj.weight"}
        self.assertEqual(
            premerge.resolve("transformer.blocks.0.attn.qkv_proj", base),
            "blocks.0.attn.qkv_proj.weight")
        self.assertEqual(
            premerge.resolve("blocks.1.attn.qkv_proj", base),
            "transformer.blocks.1.attn.qkv_proj.weight")
        self.assertIsNone(premerge.resolve("blocks.9.attn.qkv_proj", base))

    def test_projection_style_separates_fused_from_split(self):
        fused = premerge.projection_style(["a.attn.qkv_proj", "a.fc1"])
        split = premerge.projection_style(["a.attn.q_proj", "a.mlp.gate_proj", "a.mlp.up_proj"])
        self.assertEqual(set(fused), {"fused"})
        self.assertEqual(set(split), {"split"})

    def test_audit_blocks_a_complete_but_unpinnable_plan(self):
        artifact = self._artifact()
        model = fixtures.base_model(self.root / "model")
        report = self._audit(artifact, model)
        self.assertFalse(report.ok)
        self.assertFalse(report.as_dict()["merge_applied"])
        joined = " ".join(report.blockers)
        # The adapter carries no schedule, and writing is disabled.
        self.assertIn("base_schedule", joined)
        self.assertIn("hard-disabled", joined)
        # Layout and mapping must still be reported as evidence.
        self.assertEqual(report.facts["layout"]["format"], "hf_index")
        self.assertEqual(report.facts["adapter"]["mapped"], 3)
        self.assertEqual(report.facts["adapter"]["unmapped"], [])

    def test_audit_blocks_when_base_and_adapter_group_projections_differently(self):
        artifact = self._artifact(projection="split")
        model = fixtures.base_model(self.root / "model", projection="fused")
        report = self._audit(artifact, model)
        self.assertTrue(any("different projection grouping" in b for b in report.blockers))

    def test_audit_blocks_without_unioning_dtype_exceptions(self):
        artifact = self._artifact()
        model = fixtures.base_model(self.root / "model", weight_dtype="F32")
        report = self._audit(artifact, model)
        self.assertTrue(any("not FP16 in the base" in b for b in report.blockers))
        self.assertEqual(report.facts["target_weights"]["dtype_histogram"], {"F32": 3})

    def test_audit_blocks_when_source_already_pins_a_distilled_schedule(self):
        artifact = self._artifact()
        model = fixtures.base_model(self.root / "model", pin_base_schedule=[1.0, 0.7, 0.4, 0.15, 0.0])
        report = self._audit(artifact, model)
        self.assertTrue(any("already pins _minimax_h3.base_schedule" in b for b in report.blockers))

    def test_audit_reports_missing_partition_index(self):
        artifact = self._artifact()
        model = fixtures.base_model(self.root / "model")
        (model / "FL2VA" / "model_index.json").unlink()
        report = self._audit(artifact, model)
        self.assertTrue(any("partition index missing" in b for b in report.blockers))

    def test_audit_blocks_on_unmapped_modules(self):
        artifact = fixtures.lora_file(
            self.root / contract.get(self.ALIAS).artifact, modules=1,
            prefix="transformer.nonexistent_blocks.")
        model = fixtures.base_model(self.root / "model")
        report = self._audit(artifact, model)
        self.assertTrue(any("do not resolve to a base weight" in b for b in report.blockers))

    def test_audit_blocks_when_the_artifact_guard_fails(self):
        artifact = self._artifact()
        model = fixtures.base_model(self.root / "model")
        # No expected digest injected: the locked pin cannot match a synthetic file.
        report = premerge.audit(self.ALIAS, artifact, model, "FL2VA")
        self.assertFalse(report.ok)
        self.assertTrue(any("artefact guard did not pass" in b for b in report.blockers))
        self.assertIn("artifact_guard", report.facts)


class RuntimeProbeTests(unittest.TestCase):
    def test_probe_reports_without_the_module_instead_of_crashing(self):
        import runtime_probe

        report = runtime_probe.probe()
        if not report["imported"]:
            self.assertEqual(report["exit_code"], 3)
            self.assertEqual(report["decision"], "cannot-probe-use-premerge")
        else:  # pragma: no cover - only on a server that has vllm-omni installed
            self.assertIn("TurboSpec", report)


if __name__ == "__main__":
    unittest.main()