"""Adapter tests: the preflight must stay un-approved and refuse unsafe configs."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import pika_contract as contract  # noqa: E402
import pika_runtime_adapter as adapter  # noqa: E402


class PreflightStatusTests(unittest.TestCase):
    def test_preflight_is_never_approved(self):
        report = adapter.preflight()
        self.assertEqual(report["status"], "wiring_only")
        self.assertFalse(report["approved"])
        self.assertFalse(report["executed"])

    def test_all_five_gates_are_open_and_named(self):
        report = adapter.preflight()
        self.assertEqual(report["open_gate_count"], 5)
        ids = [gate["id"] for gate in report["open_gates"]]
        self.assertEqual(
            ids, ["G1-precision-policy", "G2-base-revision", "G3-sharding", "G4-environment", "G5-adapter-hash-not-yet-verified-locally"]
        )
        for gate in report["open_gates"]:
            self.assertEqual(gate["status"], "open")
            self.assertTrue(gate["recovery"])

    def test_precision_gate_names_the_actual_conflict(self):
        report = adapter.preflight()
        gate = next(g for g in report["open_gates"] if g["id"] == "G1-precision-policy")
        text = (gate["summary"] + gate["why_blocking"]).lower()
        self.assertIn("fp16", text)
        self.assertIn("bf16", text)

    def test_cuda_only_knobs_are_reported_not_portable(self):
        report = adapter.preflight()
        self.assertEqual(
            report["cuda_only_knobs_not_portable"],
            {"torch.backends.cuda.matmul.allow_tf32": False, "torch.backends.cudnn.allow_tf32": True},
        )


class SafetyRefusalTests(unittest.TestCase):
    def test_runtime_cpu_offload_refused(self):
        with self.assertRaises(adapter.RuntimeGateError) as raised:
            adapter.preflight(cpu_offload=True)
        self.assertIn("offload", str(raised.exception))

    def test_cuda_tf32_flags_refused(self):
        for settings in (
            {"torch.backends.cuda.matmul.allow_tf32": False},
            {"torch.backends.cudnn.allow_tf32": True},
        ):
            with self.assertRaises(adapter.RuntimeGateError, msg=str(settings)):
                adapter.preflight(requested_settings=settings)

    def test_non_six_step_counts_refused(self):
        for steps in (1, 2, 4, 8, 49):
            with self.assertRaises(contract.ContractError, msg=str(steps)):
                adapter.assert_six_step_original(
                    partition=contract.FL2VA,
                    steps=steps,
                    adapter_sha256=contract.PINNED[contract.FL2VA]["adapter_sha256"],
                )

    def test_cross_partition_adapter_refused(self):
        with self.assertRaises(adapter.RuntimeGateError):
            adapter.assert_six_step_original(
                partition=contract.FL2VA,
                steps=6,
                adapter_sha256=contract.PINNED[contract.REF2VA]["adapter_sha256"],
            )

    def test_unknown_adapter_refused(self):
        with self.assertRaises(contract.ContractError):
            adapter.assert_six_step_original(partition=contract.FL2VA, steps=6, adapter_sha256="b" * 64)

    def test_unknown_partition_refused(self):
        with self.assertRaises(adapter.RuntimeGateError):
            adapter.build_step_plan("t2va")


class StepPlanTests(unittest.TestCase):
    def test_both_partitions_produce_six_entries(self):
        for partition in (contract.FL2VA, contract.REF2VA):
            plan = adapter.build_step_plan(partition)
            self.assertEqual(plan.num_eval_steps, 6)
            self.assertEqual(len(plan.entries), 6)
            self.assertEqual([entry.index for entry in plan.entries], [0, 1, 2, 3, 4, 5])

    def test_plan_uses_the_published_ladders(self):
        plan = adapter.build_step_plan(contract.FL2VA)
        video = [round(entry.video_sigma, 6) for entry in plan.entries]
        audio = [round(entry.audio_sigma, 6) for entry in plan.entries]
        self.assertEqual(video, [1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333])
        self.assertEqual(audio, [1.0, 0.9, 0.75, 0.5, 0.25, 0.111111])

    def test_only_the_last_entry_is_terminal_and_unrenoised(self):
        plan = adapter.build_step_plan(contract.FL2VA)
        for entry in plan.entries[:-1]:
            self.assertFalse(entry.terminal)
            self.assertIsNotNone(entry.renoise_to_video_sigma)
            self.assertIsNotNone(entry.renoise_to_audio_sigma)
        last = plan.entries[-1]
        self.assertTrue(last.terminal)
        self.assertIsNone(last.renoise_to_video_sigma)
        self.assertIsNone(last.renoise_to_audio_sigma)

    def test_ten_fresh_draws_expected(self):
        plan = adapter.build_step_plan(contract.FL2VA)
        self.assertEqual(plan.fresh_noise_draws_expected, 10)

    def test_timesteps_are_complements_of_sigmas(self):
        plan = adapter.build_step_plan(contract.REF2VA)
        for entry in plan.entries:
            self.assertAlmostEqual(entry.video_timestep, 1.0 - entry.video_sigma, places=12)
            self.assertAlmostEqual(entry.audio_timestep, 1.0 - entry.audio_sigma, places=12)

    def test_plan_carries_partition_specific_policy_and_trunk(self):
        fl2va = adapter.build_step_plan(contract.FL2VA)
        ref2va = adapter.build_step_plan(contract.REF2VA)
        self.assertIn("bf16_conditioning_v1", " ".join(fl2va.notes))
        self.assertIn("fp32_conditioning_v1", " ".join(ref2va.notes))
        self.assertIn("trunk: transformer", " ".join(fl2va.notes))
        self.assertIn("trunk: transformer_ref", " ".join(ref2va.notes))

    def test_aliases_are_the_prospective_variant_ids(self):
        self.assertEqual(adapter.build_step_plan(contract.FL2VA).alias, "pika-h3-flex-fl2va-6")
        self.assertEqual(adapter.build_step_plan(contract.REF2VA).alias, "pika-h3-flex-ref2va-6")

    def test_plan_serialises_to_plain_data(self):
        import json

        plan = adapter.build_step_plan(contract.FL2VA)
        payload = plan.as_dict()
        text = json.dumps(payload)
        self.assertIn("pika-h3-flex-fl2va-6", text)
        self.assertEqual(len(payload["entries"]), 6)
        self.assertEqual(payload["renoise_noise_version"], "pika-flex-noise-v1")

    def test_plan_contains_no_tensor_or_callable(self):
        plan = adapter.build_step_plan(contract.REF2VA).as_dict()
        allowed = (str, int, float, bool, type(None), list, dict)

        def walk(node):
            self.assertIsInstance(node, allowed)
            if isinstance(node, dict):
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)

        walk(plan)


class IsolationTests(unittest.TestCase):
    def test_adapter_does_not_import_the_runtime_stack(self):
        source = (PACKAGE_DIR / "pika_runtime_adapter.py").read_text(encoding="utf-8")
        for forbidden in ("import vllm", "from vllm", "import torch", "import torch_npu", "from vllm_omni"):
            self.assertNotIn(forbidden, source)

    def test_scheduler_does_not_import_torch(self):
        source = (PACKAGE_DIR / "pika_scheduler.py").read_text(encoding="utf-8")
        for forbidden in ("import torch", "from torch", "import torch_npu"):
            self.assertNotIn(forbidden, source)

    def test_no_variant_artifact_asserts_approval(self):
        report = adapter.preflight()
        text = str(report).lower()
        for forbidden in ("\"approved\": true", "launchable", "quality_pass", "verified_on_npu"):
            self.assertNotIn(forbidden, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)