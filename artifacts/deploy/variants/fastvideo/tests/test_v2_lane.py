#!/usr/bin/env python3
"""Contract, schedule and fail-closed tests for the FastH3 V2 lane."""

from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent.parent))

import fixtures  # noqa: E402
import upstream_contract as upstream  # noqa: E402
import v2_contract as v2  # noqa: E402
import v2_launcher as launcher  # noqa: E402

EXPECTED_VIDEO_LADDER = (
    0.9998999099189271,
    0.985788405143244,
    0.9675752486758817,
    0.94316807738815,
    0.9090909090909091,
    0.8571428571428571,
    0.7692307692307693,
    0.5882352941176471,
    0.0,
)
EXPECTED_AUDIO_LADDER = (
    0.9996664442961973,
    0.9541484716157204,
    0.8995196156925539,
    0.8327402135231315,
    0.75,
    0.6428571428571429,
    0.5,
    0.3,
    0.0,
)


def _metadata_with(**overrides: object) -> dict[str, object]:
    metadata = fixtures.v2_metadata()
    metadata.update(overrides)
    return metadata


class PinnedEvidenceTests(unittest.TestCase):
    def test_all_pinned_sources_hash_match(self) -> None:
        verified = upstream.verify_pinned_sources()
        self.assertEqual(len(verified), len(upstream.pinned_sources()))
        self.assertIn("artifacts/deploy/fasth3/fasth3_checkpoint_pdd.py", verified)
        self.assertIn("docs/h3-910a-variant-roadmap.md", verified)

    def test_pinned_source_sha_changes_are_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for source in upstream.pinned_sources():
                target = root / source.path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                upstream.verify_pinned_sources(root)

    def test_exact_public_release_uses_eight_actual_forwards(self) -> None:
        pinned = upstream.verify_release_metadata()
        self.assertEqual(set(pinned), {upstream.V2_CONTRACT_FILENAME, upstream.V2_MODEL_INDEX_FILENAME})
        release = Path(upstream.__file__).resolve().parent/'release_metadata'
        params = json.loads((release/upstream.V2_CONTRACT_FILENAME).read_bytes())
        self.assertEqual(params['num_inference_steps'], 9)
        self.assertEqual(v2.parse_v2_metadata(params).transformer_forwards, 8)
        self.assertEqual(params['vsa_kernel'], 'sm100a')
        mod = json.loads((release/upstream.V2_MODEL_INDEX_FILENAME).read_bytes())
        self.assertEqual(mod['_class_name'], 'MiniMaxH3ModularPipeline')
        self.assertEqual(mod['transformer'][2]['pretrained_model_name_or_path'], upstream.V2_MODEL_ID)
        self.assertNotEqual(mod['transformer_ref'][2]['pretrained_model_name_or_path'], upstream.V2_MODEL_ID)

    def test_v2_pins_are_the_expected_release(self) -> None:
        self.assertEqual(upstream.V2_MODEL_ID, "FastVideo/FastVideo-FastH3-8-Step-V2")
        self.assertEqual(upstream.V2_REVISION,
                         "3da2ddfe1954d9cda4c05b643dc0f26007a655c5")
        self.assertEqual(upstream.VSA_BACKEND, "FASTVIDEO_VSA")
        self.assertEqual(upstream.VSA_CHECKPOINT_BACKEND, "VIDEO_SPARSE_ATTN_H3")
        self.assertEqual(upstream.V2_VIDEO_SHIFT, 10.0)
        self.assertEqual(upstream.V2_AUDIO_SHIFT, 3.0)

    def test_vsa_policy_discrepancy_is_recorded(self) -> None:
        record = upstream.VSA_POLICY_DISCREPANCY
        self.assertEqual(record["v2_contract"], {"vsa_sparsity": 0.8, "vsa_tile_size": 64})
        self.assertEqual(record["pdd_reference_note"]["vsa_tile_size"], 128)
        self.assertIn("0.8 / 64", str(record["resolved_for_this_lane"]))

    def test_vsa_operator_source_is_vendored_and_verified(self) -> None:
        verified = upstream.verify_vendored_upstreams()
        self.assertEqual(set(verified), {"upstream_vllm_omni",
                                         "upstream_fastvideo_kernel"})
        vllm = verified["upstream_vllm_omni"]
        self.assertEqual(vllm["commit"], upstream.VLLM_OMNI_COMMIT)
        paths = {record["path"] for record in vllm["files"]}
        self.assertEqual(len(paths), 12)
        for name in (
            "attention/backends/abstract.py", "attention/layer.py",
            "models/minimax_h3/packed_sequence.py", "models/minimax_h3/denoise_loop.py",
        ):
            self.assertIn(f"vllm_omni/diffusion/{name}", paths)
        kernel = verified["upstream_fastvideo_kernel"]
        self.assertEqual(kernel["version"], upstream.FASTVIDEO_KERNEL_VERSION)
        self.assertEqual(kernel["sdist_sha256"],
                         upstream.FASTVIDEO_KERNEL_SDIST_SHA256)
        self.assertEqual(len(kernel["files"]), 3)
        self.assertTrue(upstream.VSA_OPERATOR_SOURCE_PROVEN)
        self.assertTrue(upstream.SCHEDULE_INTERPRETATION_VERIFIED)
        self.assertTrue(upstream.VSA_KEEP_RULE_PROVEN)
        maths = " ".join(upstream.VSA_OPERATOR_MATH)
        for fragment in ("mean pooling", "ceil(rate", "compression gate",
                         "shifted_sigmas", "require_fastvideo_sparse"):
            self.assertIn(fragment, maths)

    def test_tampered_vendored_source_is_detected(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(upstream.REPO_ROOT / "artifacts/deploy/variants/fastvideo",
                            root / "lane")
            target = root / "lane" / "upstream_vllm_omni" / "vllm_omni/diffusion/" \
                "models/minimax_h3/attention/fastvideo_h3.py"
            target.write_bytes(target.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                upstream.verify_vendored_upstreams(root / "lane")


class V2MetadataTests(unittest.TestCase):
    def test_fixture_parses_into_the_pinned_contract(self) -> None:
        contract = v2.parse_v2_metadata(fixtures.v2_metadata())
        self.assertEqual(contract.model_id, upstream.V2_MODEL_ID)
        self.assertEqual(contract.schema_version, "fasth3-inference-contract-v1")
        self.assertEqual(contract.transformer_forwards, 8)
        self.assertEqual(contract.num_inference_steps, 8)
        self.assertEqual(contract.task, "t2av")
        self.assertEqual(contract.partition, "fl2va")
        self.assertEqual(contract.tasks, ("t2va",))
        self.assertEqual(contract.video_scheduler_shift, 10.0)
        self.assertEqual(contract.audio_scheduler_shift, 3.0)
        self.assertEqual(contract.guidance_scale, 1.0)
        self.assertEqual(contract.vsa_sparsity, 0.8)
        self.assertEqual(contract.vsa_tile_size, 64)
        self.assertEqual(contract.attention_backend, "VIDEO_SPARSE_ATTN_H3")
        self.assertEqual(contract.dmd_denoising_steps,
                         (999, 874, 749, 624, 500, 375, 250, 125))
        self.assertEqual(contract.sigma_positions, upstream.V2_SIGMA_POSITIONS)

    def test_release_metadata_matches_the_pinned_pipeline_schema(self) -> None:
        contract = v2.parse_v2_metadata(fixtures.v2_metadata())
        self.assertEqual(contract.release_metadata(), upstream.V2_RELEASE_METADATA)

    def test_each_required_key_is_enforced(self) -> None:
        for key in upstream.V2_REQUIRED_METADATA:
            broken = fixtures.v2_metadata()
            del broken[key]
            with self.assertRaises(v2.ContractViolation, msg=key):
                v2.parse_v2_metadata(broken)

    def test_each_required_value_is_enforced(self) -> None:
        wrong_values = {
            "model_id": "FastVideo/Other",
            "schema_version": "fasth3-inference-contract-v2",
            "dmd_denoising_steps": [999, 874, 749, 624, 500, 375, 250],
            "transformer_forwards": 4,
            "video_scheduler_shift": 12.0,
            "audio_scheduler_shift": 6.0,
            "guidance_scale": 1.5,
            "attention_backend": "TORCH_SDPA",
            "vsa_sparsity": 0.9,
            "vsa_tile_size": 128,
            "task": "ref2va",
        }
        for key, value in wrong_values.items():
            with self.subTest(key=key):
                with self.assertRaises(v2.ContractViolation):
                    v2.parse_v2_metadata(_metadata_with(**{key: value}))

    def test_bool_steps_are_rejected(self) -> None:
        metadata = fixtures.v2_metadata()
        metadata["dmd_denoising_steps"] = [True] + list(metadata["dmd_denoising_steps"])[1:]
        with self.assertRaises(v2.ContractViolation):
            v2.parse_v2_metadata(metadata)

    def test_pdd_metadata_is_rejected_with_a_dedicated_error(self) -> None:
        with self.assertRaises(v2.PddContractRejected):
            v2.parse_v2_metadata(fixtures.pdd_metadata())

    def test_pdd_discriminators_are_rejected_individually(self) -> None:
        for key in ("pdd_steps", "model_type", "conditioning"):
            case = fixtures.v2_metadata()
            case[key] = upstream.PDD_REJECTED_VALUES[key]
            with self.subTest(key=key):
                with self.assertRaises(v2.PddContractRejected):
                    v2.parse_v2_metadata(case)

    def test_schema_key_is_the_pdd_discriminator(self) -> None:
        case = fixtures.v2_metadata()
        case["schema"] = upstream.PDD_SCHEMA
        with self.assertRaises(v2.PddContractRejected):
            v2.parse_v2_metadata(case)

    def test_non_mapping_input_is_rejected(self) -> None:
        with self.assertRaises(v2.ContractViolation):
            v2.parse_v2_metadata(["not", "a", "mapping"])  # type: ignore[arg-type]


class ScheduleTests(unittest.TestCase):
    def test_ladder_has_eight_intervals_for_both_modalities(self) -> None:
        ladders = v2.v2_sigma_ladders()
        self.assertEqual(len(ladders["video"]) - 1, 8)
        self.assertEqual(len(ladders["audio"]) - 1, 8)
        self.assertEqual(len(ladders["video"]), len(upstream.V2_SIGMA_POSITIONS))

    def test_video_ladder_exact_values(self) -> None:
        video = v2.v2_sigma_ladders()["video"]
        for actual, expected in zip(video, EXPECTED_VIDEO_LADDER):
            self.assertAlmostEqual(actual, expected, places=15)
        self.assertEqual(video[-1], 0.0)

    def test_audio_ladder_exact_values(self) -> None:
        audio = v2.v2_sigma_ladders()["audio"]
        for actual, expected in zip(audio, EXPECTED_AUDIO_LADDER):
            self.assertAlmostEqual(actual, expected, places=15)
        self.assertEqual(audio[-1], 0.0)

    def test_ladders_are_strictly_decreasing(self) -> None:
        for name, ladder in v2.v2_sigma_ladders().items():
            with self.subTest(name=name):
                for left, right in zip(ladder, ladder[1:]):
                    self.assertGreater(left, right)

    def test_shift_map_properties(self) -> None:
        for scale in (1.0, 3.0, 10.0):
            self.assertEqual(v2._shift_unit(0.0, scale), 0.0)
            self.assertEqual(v2._shift_unit(1.0, scale), 1.0)
            previous = -1.0
            for step in range(101):
                value = v2._shift_unit(step / 100.0, scale)
                self.assertGreaterEqual(value, previous)
                previous = value

    def test_documented_alternative_is_not_applied(self) -> None:
        # The lane applies the shift; using the release positions unchanged would
        # give a different ladder, so the choice is visible in the numbers.
        raw = list(upstream.V2_SIGMA_POSITIONS)
        shifted = list(v2.v2_sigma_ladders()["video"])
        self.assertNotEqual(raw, shifted)
        self.assertGreater(shifted[0], raw[0])

    def test_duplicate_and_pinned_validation(self) -> None:
        # Source-proven DMD2 validation: finite, first in (0,1], last == 0.0,
        # strictly decreasing; duplicates are rejected, not folded.
        with self.assertRaises(v2.ScheduleError):
            v2.shifted_sigmas((0.9, 0.9, 0.0), 3.0)
        with self.assertRaises(v2.ScheduleError):
            v2.shifted_sigmas((0.0, 0.0), 3.0)
        self.assertEqual(v2.shifted_sigmas((1.0, 0.0), 3.0), (1.0, 0.0))

    def test_invalid_positions_are_rejected(self) -> None:
        for bad in ((0.5, 0.6, 0.0), (0.9, 0.5), (1.2, 0.0), (0.9, -0.1)):
            with self.subTest(bad=bad):
                with self.assertRaises(v2.ScheduleError):
                    v2.time_shift_sigmas(bad, 10.0)
        with self.assertRaises(v2.ScheduleError):
            v2.time_shift_sigmas((1.0, 0.0), 0.0)
        with self.assertRaises(v2.ScheduleError):
            v2.time_shift_sigmas((0.5,), 3.0)


class KeepBlockTests(unittest.TestCase):
    def test_source_proven_ceil_rule(self) -> None:
        # ceil((1 - 0.8) * 63) = ceil(12.6) = 13; ceil(0.2 * 8) = 2.
        self.assertEqual(v2.keep_blocks(63, 0.8), 13)
        self.assertEqual(v2.keep_blocks(8, 0.8), 2)
        self.assertEqual(v2.keep_blocks(4, 0.8), 1)
        self.assertEqual(v2.keep_blocks(1, 0.8), 1)

    def test_rate_variant_matches_the_pinned_operator(self) -> None:
        self.assertEqual(v2.keep_blocks_for_rate(8, 0.2), 2)
        self.assertEqual(v2.keep_blocks_for_rate(63, 0.9), 57)
        self.assertEqual(v2.keep_blocks_for_rate(10, 0.0), 1)

    def test_keep_is_clamped_to_one_and_all(self) -> None:
        self.assertEqual(v2.keep_blocks(10, 0.99), 1)
        self.assertEqual(v2.keep_blocks(10, 0.0), 10)
        self.assertEqual(v2.keep_blocks(1, 0.8), 1)

    def test_keep_never_exceeds_the_block_count(self) -> None:
        for sparsity in (0.0, 0.1, 0.5, 0.8, 0.95):
            for blocks in (1, 2, 7, 63, 64):
                keep = v2.keep_blocks(blocks, sparsity)
                self.assertGreaterEqual(keep, 1)
                self.assertLessEqual(keep, blocks)

    def test_invalid_keep_inputs_are_rejected(self) -> None:
        for blocks, sparsity in ((0, 0.8), (-1, 0.8), (63, -0.1)):
            with self.subTest(blocks=blocks, sparsity=sparsity):
                with self.assertRaises(v2.ContractViolation):
                    v2.keep_blocks(blocks, sparsity)
        with self.assertRaises(v2.ContractViolation):
            v2.keep_blocks_for_rate(8, 1.5)

    def test_keep_rule_is_source_proven(self) -> None:
        self.assertTrue(v2.VSA_KEEP_RULE_PROVEN)
        self.assertTrue(upstream.VSA_KEEP_RULE_PROVEN)


class ServingContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = v2.parse_v2_metadata(fixtures.v2_metadata())

    def test_valid_serving_configuration_passes(self) -> None:
        result = v2.check_serving_contract(
            self.contract, partition="fl2va", attention_backend="FASTVIDEO_VSA")
        self.assertEqual(result["attention_backend"], "FASTVIDEO_VSA")
        self.assertIsNone(result["fastvideo_vsa_topk"])

    def test_ref2va_partition_is_rejected(self) -> None:
        with self.assertRaises(v2.ContractViolation):
            v2.check_serving_contract(
                self.contract, partition="ref2va", attention_backend="FASTVIDEO_VSA")

    def test_dense_backends_are_refused_with_dedicated_error(self) -> None:
        for backend in ("TORCH_SDPA", "FLASH_ATTN", "AUTO", "dense", "SDPA"):
            with self.subTest(backend=backend):
                with self.assertRaises(v2.DenseSubstitutionForbidden):
                    v2.check_serving_contract(
                        self.contract, partition="fl2va", attention_backend=backend)

    def test_topk_override_is_rejected(self) -> None:
        with self.assertRaises(v2.ContractViolation):
            v2.check_serving_contract(
                self.contract, partition="fl2va", attention_backend="FASTVIDEO_VSA",
                fastvideo_vsa_topk=8)

    def test_lora_and_hybrid_parallel_are_rejected(self) -> None:
        with self.assertRaises(v2.ContractViolation):
            v2.check_serving_contract(
                self.contract, partition="fl2va", attention_backend="FASTVIDEO_VSA",
                lora_path="/tmp/adapter")
        with self.assertRaises(v2.ContractViolation):
            v2.check_serving_contract(
                self.contract, partition="fl2va", attention_backend="FASTVIDEO_VSA",
                ring_degree=2)

    def test_request_defaults_follow_the_contract(self) -> None:
        result = v2.check_request_contract(self.contract)
        self.assertEqual(result, {
            "num_inference_steps": 8,
            "flow_shift": 10.0,
            "audio_flow_shift": 3.0,
            "guidance_scale": 1.0,
        })

    def test_request_deviations_are_rejected(self) -> None:
        cases = (
            {"num_inference_steps": 4},
            {"flow_shift": 12.0},
            {"audio_flow_shift": 6.0},
            {"guidance_scale": 3.0},
            {"timesteps": [999, 500, 1]},
            {"sigmas": [0.9, 0.5, 0.0]},
            {"lora_request": object()},
        )
        for case in cases:
            with self.subTest(case=tuple(case)):
                with self.assertRaises(v2.ContractViolation):
                    v2.check_request_contract(self.contract, **case)


class FailClosedTests(unittest.TestCase):
    def test_910a_is_recorded_as_unavailable(self) -> None:
        self.assertFalse(upstream.VSA_910A_AVAILABLE)
        availability = v2.target_vsa_availability("910A")
        self.assertFalse(availability["trained_vsa_available"])
        self.assertTrue(availability["fail_closed"])

    def test_sparse_execution_raises_on_910a(self) -> None:
        with self.assertRaises(v2.SparseBackendUnavailable):
            v2.require_sparse_execution(target="910A")

    def test_910a_cannot_be_upgraded_by_a_flag(self) -> None:
        with self.assertRaises(v2.SparseBackendUnavailable):
            v2.require_sparse_execution(
                target="910A", backend_available=True,
                implementation_sha256="0" * 64)

    def test_unproven_claim_outside_910a_is_refused(self) -> None:
        with self.assertRaises(v2.SparseBackendUnavailable):
            v2.require_sparse_execution(target="other", backend_available=True)
        verified = v2.require_sparse_execution(
            target="other", backend_available=True, implementation_sha256="a" * 64)
        self.assertTrue(verified["trained_vsa_available"])
        self.assertFalse(verified["dense_fallback"])

    def test_vsa_policy_must_match_the_release(self) -> None:
        self.assertEqual(v2.validate_vsa_policy(0.8, 64),
                         {"vsa_sparsity": 0.8, "vsa_tile_size": 64,
                          "topk_override": None, "keep_rule": "ceil",
                          "keep_rule_proven": True})
        with self.assertRaises(v2.ContractViolation):
            v2.validate_vsa_policy(0.9, 64)
        with self.assertRaises(v2.ContractViolation):
            v2.validate_vsa_policy(0.8, 128)

    def test_public_v2_export_uses_the_official_vae_pin(self) -> None:
        # The pinned adapter: public V2 exports omit provenance.json and fall
        # back to FASTH3_V2_NATIVE_VAE_REVISION.
        with tempfile.TemporaryDirectory() as tmp:
            root = fixtures.write_v2_checkpoint(Path(tmp) / "ckpt",
                                                with_provenance=False)
            resolved = v2.resolve_v2_native_vaes(root)
            self.assertEqual(resolved["base_model"], "MiniMaxAI/MiniMax-H3")
            self.assertEqual(resolved["base_revision"],
                             upstream.V2_NATIVE_VAE_REVISION)
            self.assertEqual(resolved["revision_source"],
                             "v2_adapter_compatibility_pin")
            self.assertFalse(resolved["download_performed"])
            self.assertEqual(resolved["vae_components_required"],
                             ["FL2VA/video_vae", "FL2VA/audio_vae"])

    def test_explicit_provenance_is_honored_and_validated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = fixtures.write_v2_checkpoint(Path(tmp) / "ckpt",
                                                with_provenance=True)
            resolved = v2.resolve_v2_native_vaes(root)
            self.assertEqual(resolved["base_revision"],
                             "12253298adb81e36757eabebb81d2ba1c0cc70cc")
            self.assertEqual(resolved["revision_source"], "provenance.json")
            bad = fixtures.write_v2_checkpoint(
                Path(tmp) / "ckpt2", with_provenance=True,
                provenance={"base_model": "hf://Other/Model@abc"})
            with self.assertRaises(v2.ContractViolation):
                v2.resolve_v2_native_vaes(bad)


class LauncherPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = v2.parse_v2_metadata(fixtures.v2_metadata())

    def test_910a_plan_fails_closed_without_dense_fallback(self) -> None:
        with self.assertRaises(v2.SparseBackendUnavailable) as caught:
            launcher.plan_v2_launch(self.contract, launcher.VSA_ON_910A)
        message = str(caught.exception)
        self.assertIn("910A", message)
        self.assertIn("fails closed", message)

    def test_capability_claims_need_full_evidence(self) -> None:
        with self.assertRaises(v2.SparseBackendUnavailable):
            launcher.SparseBackendCapability(target="other", available=True)
        with self.assertRaises(v2.SparseBackendUnavailable):
            launcher.SparseBackendCapability(
                target="other", available=True, implementation_sha256="a" * 64)
        with self.assertRaises(v2.SparseBackendUnavailable):
            launcher.SparseBackendCapability(
                target="other", available=True, implementation_sha256="a" * 64,
                gate_weights_verified=True)
        with self.assertRaises(v2.SparseBackendUnavailable):
            launcher.SparseBackendCapability(
                target="other", available=True, implementation_sha256="a" * 64,
                gate_weights_verified=True, reference_numerics_verified=True)

    def test_plan_for_a_verified_target_keeps_the_sparse_contract(self) -> None:
        capability = launcher.SparseBackendCapability(
            target="other",
            available=True,
            implementation_sha256="b" * 64,
            gate_weights_verified=True,
            reference_numerics_verified=True,
            evidence="unit-test evidence",
        )
        plan = launcher.plan_v2_launch(self.contract, capability)
        self.assertTrue(launcher.verify_plan_has_no_dense_fallback(plan))
        self.assertEqual(plan["lane"], "fasth3-v2-8-step-t2va")
        self.assertEqual(plan["attention_backend"], "FASTVIDEO_VSA")
        self.assertEqual(plan["service_args"]["--num-inference-steps"], 8)
        self.assertEqual(plan["service_args"]["flow_shift"], 10.0)
        self.assertEqual(plan["service_args"]["audio_flow_shift"], 3.0)
        self.assertEqual(plan["schedule"]["video_intervals"], 8)
        self.assertEqual(plan["schedule"]["audio_intervals"], 8)
        self.assertEqual(plan["vsa"]["vsa_sparsity"], 0.8)
        self.assertEqual(plan["vsa"]["keep_rule"], "ceil")
        self.assertEqual(plan["upstream_pins"]["vllm_omni_commit"],
                         upstream.VLLM_OMNI_COMMIT)
        self.assertTrue(plan["requires_fastvideo_kernel"])
        self.assertIn("dense SDPA", plan["official_npu_path"])
        self.assertTrue(plan["planned"])
        self.assertFalse(plan["executed"])
        self.assertFalse(plan["weights_read"])

    def test_plan_checks_request_and_serving_gates(self) -> None:
        capability = launcher.SparseBackendCapability(
            target="other", available=True, implementation_sha256="b" * 64,
            gate_weights_verified=True, reference_numerics_verified=True,
            evidence="unit-test evidence")
        with self.assertRaises(v2.ContractViolation):
            launcher.plan_v2_launch(self.contract, capability, num_inference_steps=4)
        with self.assertRaises(v2.ContractViolation):
            launcher.plan_v2_launch(self.contract, capability, fastvideo_vsa_topk=4)
        with self.assertRaises(v2.ContractViolation):
            launcher.plan_v2_launch(self.contract, capability, partition="ref2va")

    def test_checkpoint_loader_reads_metadata_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = fixtures.write_v2_checkpoint(Path(tmp) / "ckpt")
            checkpoint = launcher.load_private_checkpoint(root)
            self.assertEqual(checkpoint.contract.model_id, upstream.V2_MODEL_ID)
            receipt = checkpoint.receipt()
            self.assertFalse(receipt["weights_read"])
            self.assertFalse(receipt["network_used"])
            self.assertEqual(receipt["metadata_files"],
                             ["modular_model_index.json",
                              "fastvideo_inference.json"])
            self.assertEqual(receipt["native_vaes"]["revision_source"],
                             "v2_adapter_compatibility_pin")

    def test_missing_contract_files_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ckpt"
            root.mkdir()
            with self.assertRaises(v2.ContractViolation):
                launcher.load_private_checkpoint(root)

    def test_plan_from_checkpoint_root_records_provenance(self) -> None:
        capability = launcher.SparseBackendCapability(
            target="other", available=True, implementation_sha256="b" * 64,
            gate_weights_verified=True, reference_numerics_verified=True,
            evidence="unit-test evidence")
        with tempfile.TemporaryDirectory() as tmp:
            root = fixtures.write_v2_checkpoint(Path(tmp) / "ckpt")
            plan = launcher.plan_from_checkpoint_root(root, capability)
            self.assertEqual(plan["checkpoint_root"], str(root))
            self.assertEqual(plan["checkpoint_native_vaes"]["base_model"],
                             "MiniMaxAI/MiniMax-H3")
            self.assertTrue(launcher.verify_plan_has_no_dense_fallback(plan))

    def test_pdd_checkpoint_is_rejected_by_the_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = fixtures.write_v2_checkpoint(
                Path(tmp) / "ckpt", metadata=fixtures.pdd_metadata())
            with self.assertRaises(v2.PddContractRejected):
                launcher.load_private_checkpoint(root)

    def test_dense_label_and_guidance_are_explicit(self) -> None:
        with self.assertRaises(v2.ContractViolation):
            launcher.refuse_dense_label("fasth3-v2-dense-8step")
        launcher.refuse_dense_label("fasth3-v2-8step-t2va")
        guidance = launcher.dense_control_guidance()
        self.assertFalse(guidance["same_lane"])
        self.assertFalse(guidance["may_be_presented_as_v2"])
        self.assertIn("V1", guidance["requirements"])
        self.assertIn("no FastH3 V1 checkpoint contract", guidance["blocked_reason"])

    def test_plan_digest_is_stable(self) -> None:
        capability = launcher.SparseBackendCapability(
            target="other", available=True, implementation_sha256="b" * 64,
            gate_weights_verified=True, reference_numerics_verified=True,
            evidence="unit-test evidence")
        first = launcher.plan_v2_launch(self.contract, capability)
        second = launcher.plan_v2_launch(self.contract, capability)
        self.assertEqual(launcher.plan_digest(first), launcher.plan_digest(second))
        self.assertEqual(len(launcher.plan_digest(first)), 64)


class ModuleHygieneTests(unittest.TestCase):
    def test_lane_modules_do_not_import_torch_numpy_or_network(self) -> None:
        lane = HERE.parent.parent
        for name in ("upstream_contract.py", "v2_contract.py", "vsa_tiles.py",
                     "vsa_reference.py", "vsa_h3_replay.py", "v2_launcher.py",
                     "fixtures.py"):
            source = (lane / name).read_text(encoding="utf-8")
            with self.subTest(name=name):
                for forbidden in ("import torch", "import numpy", "import requests",
                                  "import urllib", "import socket", "from numpy",
                                  "from torch"):
                    self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()