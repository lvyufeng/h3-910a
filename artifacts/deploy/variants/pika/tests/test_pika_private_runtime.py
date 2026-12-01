"""Torch-free tests for the all-312 private request-mode binder.

Nothing here imports the private runtime or touches a device. What is tested is
the contract that decides whether a real run may happen: the pinned-source check,
the classification guard, the 312-module completeness proof, the activation
routing audit that catches hidden partial binding, and the request declaration.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import pika_peft_dynamic as P  # noqa: E402
import pika_private_runtime as R  # noqa: E402

PRIVATE = Path("/private/tmp/h3-overlay-321-source.8CR79RRC")
PIPELINE = PRIVATE / "pipeline_old.py"
REAL_HEADER = PRIVATE / "pika_fl2va_realheader_322.json"


def synthetic_header(blocks: int = 52, refiner: int = 0) -> dict:
    """A header with the real metadata and shape rules, full census by default."""
    header = {
        "__metadata__": {"base_model": P.REAL_BASE_MODEL, "base_revision": P.REAL_BASE_REVISION}
    }
    prefixes = [f"transformer_blocks.{index}" for index in range(blocks)]
    prefixes += [f"token_refiner.refiner_blocks.{index}" for index in range(refiner)]
    for prefix in prefixes:
        for leaf in P.MANIFEST_TO_DIFFUSERS_LEAF.values():
            input_dim, output_dim = P.TARGET_DIMS[leaf]
            header[f"{prefix}.{leaf}.lora_A.default.weight"] = {"dtype": "F32", "shape": [128, input_dim]}
            header[f"{prefix}.{leaf}.lora_B.default.weight"] = {"dtype": "F32", "shape": [output_dim, 128]}
    return header


class PinnedSourceTests(unittest.TestCase):
    @unittest.skipUnless(PIPELINE.exists(), "pinned pipeline source not present")
    def test_pinned_pipeline_verifies_by_sha_and_abi(self):
        report = R.verify_pinned_pipeline(PIPELINE)
        self.assertEqual(report["sha256"], R.PINNED_PIPELINE_SHA256)
        for name in R.REQUIRED_PIPELINE_METHODS:
            self.assertIn(name, report["verified_methods"])

    @unittest.skipUnless(PIPELINE.exists(), "pinned pipeline source not present")
    def test_edited_pipeline_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / "pipeline_old.py"
            copy.write_text(PIPELINE.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
            with self.assertRaises(R.PrivateRuntimeError) as raised:
                R.verify_pinned_pipeline(copy)
            self.assertIn("unpinned runtime", str(raised.exception))

    def test_missing_source_is_refused(self):
        with self.assertRaises(R.PrivateRuntimeError):
            R.verify_pinned_pipeline(Path("/nonexistent/pipeline_old.py"))

    def test_abi_gap_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pipeline_old.py"
            path.write_text("class Pipeline:\n    def diffuse(self):\n        pass\n", encoding="utf-8")
            # SHA differs first, which is the right refusal order.
            with self.assertRaises(R.PrivateRuntimeError) as raised:
                R.verify_pinned_pipeline(path)
            self.assertIn("SHA256", str(raised.exception))


class ClassificationTests(unittest.TestCase):
    def test_pika_is_not_distilled(self):
        R.assert_not_distilled(filename="fl2va/adapter.safetensors", key_format="diffusers-peft",
                               denoise_steps=6)

    def test_distilled_names_are_refused(self):
        for name in ("lightx2v_turbo_4step.safetensors",
                     "minimax_h3_t2va_flashgen_4step_v1.0_768p_bf16.safetensors",
                     "pika_distilled.safetensors"):
            with self.assertRaises(R.PrivateRuntimeError):
                R.assert_not_distilled(filename=name)

    def test_distilled_key_format_and_step_count_are_refused(self):
        with self.assertRaises(R.PrivateRuntimeError):
            R.assert_not_distilled(filename="a.safetensors", key_format="minimax-h3-native")
        with self.assertRaises(R.PrivateRuntimeError):
            R.assert_not_distilled(filename="a.safetensors", denoise_steps=4)

    def test_classifier_state_must_stay_empty(self):
        class Pipeline:
            _turbo_lora_specs: dict = {}
            _native_lora_adapter_ids: set = set()
            _lora_sigma_schedules: dict = {}

        pipeline = Pipeline()
        before = R.classifier_snapshot(pipeline)
        R.assert_classifiers_untouched(pipeline, before, adapter_id=131)
        pipeline._turbo_lora_specs[131] = object()
        with self.assertRaises(R.PrivateRuntimeError) as raised:
            R.assert_classifiers_untouched(pipeline, before, adapter_id=131)
        self.assertIn("must not be registered as distilled", str(raised.exception))


class AllModulePlanningTests(unittest.TestCase):
    def test_full_census_plans_312_modules(self):
        plan = R.plan_all_312(synthetic_header())
        self.assertEqual(plan["module_count"], 312)
        self.assertEqual(plan["fc1_count"], 52)
        self.assertEqual(plan["block_count"], 52)
        self.assertEqual(plan["rank"], 128)
        self.assertEqual(plan["swiglu_order"], "up_gate")

    def test_partial_census_is_refused(self):
        with self.assertRaises(R.PrivateRuntimeError) as raised:
            R.plan_all_312(synthetic_header(blocks=4))
        self.assertIn("contract", str(raised.exception))

    @unittest.skipUnless(REAL_HEADER.exists(), "real header not present")
    def test_real_artifact_plans_312(self):
        plan = R.plan_all_312(json.loads(REAL_HEADER.read_text(encoding="utf-8")))
        self.assertEqual(plan["module_count"], 312)
        self.assertEqual(plan["fc1_count"], 52)
        self.assertEqual(plan["block_count"], 52)
        self.assertIn("blocks.0.mlp.fc1", plan["modules"])
        self.assertIn("token_refiner.blocks.1.attn.to_v", plan["modules"])


    @unittest.skipUnless(REAL_HEADER.exists(), "real header not present")
    def test_real_312_logical_names_map_to_208_native_wrappers(self):
        plan = R.plan_all_312(json.loads(REAL_HEADER.read_bytes()))
        physical = R.physical_wrapper_names(plan['modules'])
        self.assertEqual(len(physical),208)
        self.assertEqual(sum(x.endswith('.attn.qkv_proj') for x in physical),52)
        self.assertEqual(sum(x.endswith('.mlp.fc1') for x in physical),52)
        self.assertNotIn('transformer.blocks.0.attn.to_q',physical)
        with self.assertRaisesRegex(R.PrivateRuntimeError,'three distinct'):
            R.physical_wrapper_names([x for x in plan['modules'] if x!='blocks.0.attn.to_q'])

    def test_three_logical_slices_are_not_three_registered_wrappers(self):
        self.assertEqual(R.physical_wrapper_names(['blocks.0.attn.to_'+x for x in 'qkv'],require_full_census=False),
                         frozenset({'transformer.blocks.0.attn.qkv_proj'}))


class ExpectedSliceTests(unittest.TestCase):
    def test_slice_expectations(self):
        self.assertEqual(R.expected_slices("blocks.0.attn.qkv_proj"), 3)
        self.assertEqual(R.expected_slices("blocks.0.mlp.fc1"), 2)
        self.assertEqual(R.expected_slices("blocks.0.attn.out_proj"), 1)
        self.assertEqual(R.expected_slices("blocks.0.mlp.fc2"), 1)


class _Wrapper:
    def __init__(self, active):
        self._diffusion_lora_active_slices = tuple(active)


class RoutingAuditTests(unittest.TestCase):
    def test_complete_routing_passes(self):
        manager = type("M", (), {"_lora_modules": {
            "blocks.0.attn.qkv_proj": _Wrapper([True, True, True]),
            "blocks.0.mlp.fc1": _Wrapper([True, True]),
            "blocks.0.mlp.fc2": _Wrapper([True]),
        }})()
        audit = R.audit_live_manager(manager, [
            "blocks.0.attn.qkv_proj", "blocks.0.mlp.fc1", "blocks.0.mlp.fc2",
        ])
        self.assertTrue(audit.ok, audit.summary())
        R.require_routing(audit)

    def test_missing_module_is_hidden_invalid_routing(self):
        # The LoRAModel carries 312 names but the live manager registered fewer.
        manager = type("M", (), {"_lora_modules": {
            "blocks.0.attn.qkv_proj": _Wrapper([True, True, True]),
        }})()
        audit = R.audit_live_manager(manager, ["blocks.0.attn.qkv_proj", "blocks.49.mlp.fc2"])
        self.assertFalse(audit.ok)
        self.assertEqual(audit.missing, ["blocks.49.mlp.fc2"])
        with self.assertRaises(R.PrivateRuntimeError) as raised:
            R.require_routing(audit)
        self.assertIn("hidden invalid activation routing", str(raised.exception))

    def test_inactive_slice_is_refused(self):
        manager = type("M", (), {"_lora_modules": {
            "blocks.0.attn.qkv_proj": _Wrapper([True, False, True]),
        }})()
        audit = R.audit_live_manager(manager, ["blocks.0.attn.qkv_proj"])
        self.assertFalse(audit.ok)
        self.assertEqual(audit.inactive_slices, {"blocks.0.attn.qkv_proj": [1]})

    def test_slice_count_mismatch_is_refused(self):
        manager = type("M", (), {"_lora_modules": {
            "blocks.0.attn.qkv_proj": _Wrapper([True, True]),
        }})()
        audit = R.audit_live_manager(manager, ["blocks.0.attn.qkv_proj"])
        self.assertFalse(audit.ok)
        self.assertEqual(audit.slice_count_mismatch["blocks.0.attn.qkv_proj"], (2, 3))

    def test_unexpected_wrapper_is_refused(self):
        manager = type("M", (), {"_lora_modules": {
            "blocks.0.attn.qkv_proj": _Wrapper([True, True, True]),
            "blocks.3.mlp.fc1": _Wrapper([True, True]),
        }})()
        audit = R.audit_live_manager(manager, ["blocks.0.attn.qkv_proj"])
        self.assertFalse(audit.ok)
        self.assertEqual(audit.unexpected, ["blocks.3.mlp.fc1"])

    def test_manager_without_registry_is_refused(self):
        with self.assertRaises(R.PrivateRuntimeError):
            R.audit_live_manager(object(), ["blocks.0.attn.qkv_proj"])


class RequestDeclarationTests(unittest.TestCase):
    def test_t2va_on_fl2va_is_the_declared_first_scope(self):
        declaration = R.request_declaration(task="t2va", request_seed=7)
        summary = declaration.summary()
        self.assertEqual(summary["partition"], "fl2va")
        self.assertEqual(summary["renoise_seed"], 8)
        self.assertEqual(summary["forward_calls"], 6)
        self.assertEqual(summary["sampler"], "renoise")
        self.assertEqual(summary["shifts"], {"video": 12.0, "audio": 3.0})
        self.assertIn("ref2va_not_claimed", summary["fl2va_status"])

    def test_ref2va_partition_is_refused(self):
        declaration = R.request_declaration(task="t2va", request_seed=1)
        broken = R.RequestDeclaration(task="t2va", partition="ref2va",
                                      request_seed=1, renoise_seed=2)
        with self.assertRaises(R.PrivateRuntimeError):
            broken.validate()

    def test_distilled_schedule_is_refused(self):
        for overrides in ({"forward_calls": 4}, {"sampler": "euler"},
                          {"video_shift": 6.0}, {"renoise_seed": 1}):
            fields = {"task": "t2va", "partition": "fl2va", "request_seed": 1, "renoise_seed": 2}
            fields.update(overrides)
            declaration = R.RequestDeclaration(**fields)
            with self.assertRaises(R.PrivateRuntimeError):
                declaration.validate()

    def test_native_same_seed_substitution_is_refused(self):
        declaration = R.request_declaration(task="t2va", request_seed=11)
        R.assert_no_seed_substitution(declaration, native_seed=None)
        R.assert_no_seed_substitution(declaration, native_seed=99)
        with self.assertRaises(R.PrivateRuntimeError) as raised:
            R.assert_no_seed_substitution(declaration, native_seed=11)
        self.assertIn("seed+1", str(raised.exception))


class InstallTests(unittest.TestCase):
    def _pipeline(self, calls):
        class Pipeline:
            _turbo_lora_specs: dict = {}
            _native_lora_adapter_ids: set = set()
            _lora_sigma_schedules: dict = {}

            def _load_diffusion_lora_adapter(self, *, lora_request, lora_path, dtype):
                calls.append(int(getattr(lora_request, "lora_int_id", -1)))
                return None

        return Pipeline()

    def test_install_routes_only_the_pika_id_and_restores(self):
        calls: list[int] = []
        pipeline = self._pipeline(calls)
        declaration = R.request_declaration(task="t2va", request_seed=3)
        binding = R.install_pika_loader(
            pipeline, lora_model=object(), peft_helper=object(),
            declaration=declaration, adapter_id=131,
        )
        self.assertTrue(binding.installed)
        self.assertEqual(binding.classification, "pika-original-fl2va")

        class Request:
            def __init__(self, ident):
                self.lora_int_id = ident

        ours = pipeline._load_diffusion_lora_adapter(lora_request=Request(131), lora_path="a", dtype=None)
        self.assertEqual(len(ours), 2)              # (lora_model, peft_helper)
        self.assertIs(ours[0], binding.lora_model)
        self.assertIs(ours[1], binding.peft_helper)
        other = pipeline._load_diffusion_lora_adapter(lora_request=Request(999), lora_path="a", dtype=None)
        self.assertIsNone(other)                     # deferred to the previous loader
        self.assertEqual(calls, [999])

        binding.uninstall()
        self.assertFalse(binding.installed)
        pipeline._load_diffusion_lora_adapter(lora_request=Request(131), lora_path="a", dtype=None)
        self.assertEqual(calls, [999, 131])

    def test_install_refuses_distilled_artifact_name(self):
        pipeline = self._pipeline([])
        declaration = R.request_declaration(task="t2va", request_seed=1)
        with self.assertRaises(R.PrivateRuntimeError):
            R.install_pika_loader(pipeline, lora_model=object(), peft_helper=object(),
                                  declaration=declaration, adapter_id=1,
                                  artifact_name="lightx2v_turbo_4step.safetensors")

    def test_install_refuses_pipeline_without_abi(self):
        with self.assertRaises(R.PrivateRuntimeError):
            R.install_pika_loader(object(), lora_model=object(), peft_helper=object(),
                                  declaration=R.request_declaration(task="t2va", request_seed=1),
                                  adapter_id=1)

    def test_binding_report_states_scope_and_hands_off(self):
        calls: list[int] = []
        pipeline = self._pipeline(calls)
        binding = R.install_pika_loader(
            pipeline, lora_model=type("L", (), {"loras": {f"blocks.{i}.mlp.fc2": 1 for i in range(312)}})(),
            peft_helper=object(), declaration=R.request_declaration(task="t2va", request_seed=5),
            adapter_id=131,
        )
        plan = R.plan_all_312(synthetic_header())
        routing = R.audit_live_manager(
            type("M", (), {"_lora_modules": {"blocks.0.attn.qkv_proj": _Wrapper([True, True, True]),
                                              "blocks.0.mlp.fc1": _Wrapper([True, True]),
                                              "blocks.0.mlp.fc2": _Wrapper([True])}})(),
            ["blocks.0.attn.qkv_proj", "blocks.0.mlp.fc1", "blocks.0.mlp.fc2"],
        )
        report = R.binding_report(binding=binding, plan=plan, routing=routing)
        self.assertEqual(report["classification"], "pika-original-fl2va")
        self.assertFalse(report["distilled_classification"])
        self.assertFalse(report["native_same_seed_substitution"])
        self.assertFalse(report["reference_flows_present"])
        self.assertIn("Singularity", report["hands_off"])
        self.assertEqual(report["modules_planned"], 312)
        self.assertIsNone(report["sampler"])


class SamplerAuditTests(unittest.TestCase):
    def _result(self, **overrides):
        base = {"sampler": "renoise", "forward_calls": 6, "renoise_draws": 10, "records": [0] * 6}
        base.update(overrides)
        return type("Result", (), base)()

    def test_six_forward_contract_matches(self):
        report = R.run_six_forward(sampler=lambda **_: self._result())
        self.assertEqual(report["forward_calls"], 6)
        self.assertEqual(report["renoise_draws"], 10)
        self.assertEqual(report["records"], 6)

    def test_distilled_sampler_is_refused(self):
        for bad in ({"forward_calls": 4}, {"renoise_draws": 0}, {"sampler": "euler"}):
            with self.assertRaises(R.PrivateRuntimeError):
                R.run_six_forward(sampler=lambda _overrides=bad, **_: self._result(**_overrides))


class StandaloneTests(unittest.TestCase):
    def test_only_new_files_and_no_runtime_mutation(self):
        source = (PACKAGE_DIR / "pika_private_runtime.py").read_text(encoding="utf-8")
        # Instance-scoped hook, no class patching, no other runtime touched.
        self.assertIn("object.__setattr__(pipeline,", source)
        for banned in ("overlay.install", "load_minimax_h3_turbo_lora",
                       "_load_diffusion_lora_adapter = ", "MonkeyPatch", "setattr(Pipeline"):
            self.assertNotIn(banned, source)
        for hands_off in ("Singularity", "Larry"):
            self.assertIn(hands_off, source)

    def test_no_tolerance_or_mock_language(self):
        source = (PACKAGE_DIR / "pika_private_runtime.py").read_text(encoding="utf-8")
        for banned in ("allclose", "rtol", "atol", "fake", "stub", "placeholder"):
            self.assertNotIn(banned, source)


if __name__ == "__main__":
    unittest.main(verbosity=2)