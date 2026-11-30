"""Contract tests: both partitions are pinned, validated, and not interchangeable."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import pika_contract as contract  # noqa: E402

# SHA-256 of the snapshot files in ``manifests/`` as committed to this repo.
# Re-pinning requires re-reading the upstream file at the pinned revision and
# updating both the snapshot and this constant deliberately.
MANIFEST_FILE_SHA256 = {
    "fl2va.manifest.json": "6abe9e9b921edb655fdd867db6587b1f39cb991b6f0ed2377ef51cfd35badc45",
    "ref2va.manifest.json": "7250a672f3d302807d9eab1f82a1f66c6ad620cfd669274751c2a48f0fb5fda8",
    "release.json": "0e8227bb6e10795a44fbea938c06bcf454c573520541d5334108206a019726f3",
}


class ManifestPinTests(unittest.TestCase):
    def test_snapshot_files_match_pinned_hashes(self):
        for name, expected in MANIFEST_FILE_SHA256.items():
            path = contract.MANIFEST_DIR / name
            self.assertTrue(path.is_file(), name)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, name)

    def test_manifest_snapshot_is_not_reordered_by_reserialisation(self):
        # The snapshots are byte-for-byte what upstream serves, so a reader can
        # diff them against the pinned URL. Re-dumping with json.dumps would
        # still parse but would silently break that property.
        raw = (contract.MANIFEST_DIR / "fl2va.manifest.json").read_text(encoding="utf-8")
        parsed = json.loads(raw)
        self.assertIn('"release_id": "pika-flex-fl2va-v1"', raw)
        self.assertEqual(parsed["release_id"], "pika-flex-fl2va-v1")


class BothPartitionsContractTests(unittest.TestCase):
    def test_both_partitions_validate(self):
        for partition in (contract.FL2VA, contract.REF2VA):
            validated = contract.validate_manifest(contract.load_manifest(partition), partition)
            self.assertEqual(validated["num_eval_steps"], 6)
            self.assertEqual(validated["base"], contract.BASE)
            self.assertEqual(validated["tasks"], list(contract.TASKS_BY_PARTITION[partition]))

    def test_partitions_have_distinct_adapter_hashes(self):
        fl2va = contract.PINNED[contract.FL2VA]["adapter_sha256"]
        ref2va = contract.PINNED[contract.REF2VA]["adapter_sha256"]
        self.assertNotEqual(fl2va, ref2va)
        self.assertEqual(len(fl2va), 64)
        self.assertEqual(len(ref2va), 64)

    def test_partitions_have_distinct_trunks_and_numerics_policy(self):
        fl2va = contract.load_manifest(contract.FL2VA)
        ref2va = contract.load_manifest(contract.REF2VA)
        self.assertEqual(fl2va["trunk"], "transformer")
        self.assertEqual(ref2va["trunk"], "transformer_ref")
        self.assertNotEqual(fl2va["trunk"], ref2va["trunk"])
        # The pair is NOT one numeric mode: FL2VA is BF16 conditioning, Ref2VA is FP32.
        self.assertEqual(fl2va["numerics_policy"], "bf16_conditioning_v1")
        self.assertEqual(ref2va["numerics_policy"], "fp32_conditioning_v1")

    def test_release_json_cross_checks_manifests(self):
        resolved = contract.validate_release(contract.load_release())
        self.assertEqual(resolved["model_revision"], contract.SOURCE["release_model_revision"])
        self.assertEqual(resolved["base"], contract.BASE)
        for partition, pinned in contract.PINNED.items():
            self.assertEqual(resolved["adapters"][partition]["adapter_sha256"], pinned["adapter_sha256"])
            # release.json is what pins the adapter *path*; the manifest alone does not.
            self.assertEqual(resolved["adapters"][partition]["adapter_path"], pinned["adapter_path"])

    def test_manifest_sha256_is_the_adapter_weights_hash_not_manifest_self_hash(self):
        # Guards the misreading that the roadmap table's "manifest SHA-256" is a
        # self-hash of manifest.json. It is the adapter.safetensors hash.
        release = contract.load_release()
        for partition in (contract.FL2VA, contract.REF2VA):
            manifest_path = contract.MANIFEST_DIR / contract.PINNED[partition]["manifest_file"]
            self.assertNotEqual(contract.sha256_file(manifest_path), contract.PINNED[partition]["adapter_sha256"])
            self.assertEqual(
                release["adapters"][partition]["sha256"], contract.PINNED[partition]["adapter_sha256"]
            )

    def test_pinned_contract_is_complete(self):
        consolidated = contract.pinned_contract()
        self.assertEqual(consolidated["variant_family"], "pika-h3-flex")
        self.assertEqual(set(consolidated["partitions"]), {"fl2va", "ref2va"})
        self.assertEqual(consolidated["sampling"]["num_eval_steps"], 6)
        self.assertEqual(consolidated["lora"]["rank"], 128)
        self.assertEqual(consolidated["lora"]["alpha"], 128)


class TaskRoutingTests(unittest.TestCase):
    def test_fl2va_partition_serves_all_four_endpoint_tasks(self):
        for task in ("t2va", "i2va", "l2va", "fl2va"):
            self.assertEqual(contract.partition_for_task(task), contract.FL2VA, task)

    def test_ref2va_is_its_own_partition(self):
        self.assertEqual(contract.partition_for_task("ref2va"), contract.REF2VA)

    def test_unknown_task_rejected(self):
        with self.assertRaises(contract.ContractError):
            contract.partition_for_task("t2v")


class SamplingContractTests(unittest.TestCase):
    def test_six_evaluations_from_seven_knots(self):
        self.assertEqual(contract.NUM_EVALS, 6)
        self.assertEqual(len(contract.KNOTS), 7)
        self.assertEqual(contract.KNOTS[0], 1000)
        self.assertEqual(contract.KNOTS[-1], 0)
        validate = contract.validate_sampling
        validate({"knots": list(contract.KNOTS), "video_shift": 12.0, "audio_shift": 3.0, "method": "renoise"})

    def test_euler_method_is_rejected(self):
        with self.assertRaises(contract.ContractError) as raised:
            contract.validate_sampling(
                {"knots": list(contract.KNOTS), "video_shift": 12.0, "audio_shift": 3.0, "method": "euler"}
            )
        self.assertIn("renoise", str(raised.exception))

    def test_wrong_knot_ladder_rejected(self):
        for knots in (
            [1000, 500, 0],
            [1000, 750, 500, 250, 0],
            [1000, 750, 500, 250, 100, 40],
            [1000, 750, 750, 250, 100, 40, 0],
        ):
            with self.assertRaises(contract.ContractError, msg=str(knots)):
                contract.validate_sampling(
                    {"knots": knots, "video_shift": 12.0, "audio_shift": 3.0, "method": "renoise"}
                )

    def test_wrong_shifts_rejected(self):
        for video_shift, audio_shift in ((6.0, 3.0), (12.0, 6.0), (12.0, 3.5)):
            with self.assertRaises(contract.ContractError):
                contract.validate_sampling(
                    {
                        "knots": list(contract.KNOTS),
                        "video_shift": video_shift,
                        "audio_shift": audio_shift,
                        "method": "renoise",
                    }
                )


class NegativeManifestTests(unittest.TestCase):
    def _mutated(self, partition: str, **changes):
        manifest = json.loads(json.dumps(contract.load_manifest(partition)))
        for dotted, value in changes.items():
            node = manifest
            parts = dotted.split(".")
            for key in parts[:-1]:
                node = node[key]
            node[parts[-1]] = value
        return manifest

    def test_policy_swap_between_partitions_rejected(self):
        swapped = self._mutated(contract.FL2VA, numerics_policy="fp32_conditioning_v1")
        with self.assertRaises(contract.ContractError) as raised:
            contract.validate_manifest(swapped, contract.FL2VA)
        self.assertIn("numerics_policy", str(raised.exception))

    def test_wrong_trunk_rejected(self):
        wrong = self._mutated(contract.FL2VA, trunk="transformer_ref")
        with self.assertRaises(contract.ContractError):
            contract.validate_manifest(wrong, contract.FL2VA)

    def test_base_revision_substitution_rejected(self):
        wrong = self._mutated(contract.REF2VA, **{"base.revision": "12253298adb81e36757eabebb81d2ba1c0cc70cc"})
        with self.assertRaises(contract.ContractError) as raised:
            contract.validate_manifest(wrong, contract.REF2VA)
        self.assertIn("base identity", str(raised.exception))

    def test_wrong_rank_or_alpha_rejected(self):
        for field_name, value in (("rank", 64), ("alpha", 128.0 + 1)):
            wrong = self._mutated(contract.FL2VA, **{field_name: value})
            with self.assertRaises(contract.ContractError):
                contract.validate_manifest(wrong, contract.FL2VA)

    def test_wrong_adapter_sha_rejected(self):
        wrong = self._mutated(contract.FL2VA, sha256="0" * 64)
        with self.assertRaises(contract.ContractError):
            contract.validate_manifest(wrong, contract.FL2VA)

    def test_wrong_target_modules_rejected(self):
        wrong = self._mutated(contract.REF2VA, target_modules=["to_q", "to_k"])
        with self.assertRaises(contract.ContractError):
            contract.validate_manifest(wrong, contract.REF2VA)

    def test_release_revision_mismatch_rejected(self):
        release = contract.load_release()
        release["model_revision"] = "ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56"
        with self.assertRaises(contract.ContractError) as raised:
            contract.validate_release(release)
        self.assertIn("model_revision", str(raised.exception))


class FusedTurboGuardTests(unittest.TestCase):
    def test_six_steps_with_pinned_adapter_accepted(self):
        for partition in (contract.FL2VA, contract.REF2VA):
            contract.assert_not_fused_turbo(
                steps=6, adapter_sha256=contract.PINNED[partition]["adapter_sha256"]
            )

    def test_turbo_step_counts_rejected(self):
        # Pika's Turbo LoRA is a separate fused derivative that ships 4/8-step
        # sampling. It must never be reported as the original six-step variant.
        for steps in (1, 2, 4, 8, 29, 49):
            with self.assertRaises(contract.ContractError, msg=str(steps)):
                contract.assert_not_fused_turbo(
                    steps=steps, adapter_sha256=contract.PINNED[contract.FL2VA]["adapter_sha256"]
                )

    def test_unknown_adapter_rejected(self):
        with self.assertRaises(contract.ContractError):
            contract.assert_not_fused_turbo(steps=6, adapter_sha256="a" * 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)