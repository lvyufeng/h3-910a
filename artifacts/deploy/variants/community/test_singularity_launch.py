"""Singularity independent Ref2VA offline launch contract tests (no host/device)."""
from __future__ import annotations
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import singularity_launch as launch
from community_contract import SINGULARITY
from prepare_community import pinned_json


def sha(data): return hashlib.sha256(data).hexdigest()
def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return sha(path.read_bytes())


class PolicyTests(unittest.TestCase):
    def policy(self): return launch.Policy(port=9216, acknowledge_fp16_candidate=True)
    def test_exact_independent_role_no_offload_or_turbo(self):
        p = self.policy(); p.validate()
        for bad in (replace(p, task="combined"), replace(p, task="fl2va"), replace(p, task="t2va"),
                    replace(p, alias="minimax-h3"), replace(p, steps=49), replace(p, steps=8),
                    replace(p, cpu_offload=True), replace(p, layerwise_offload=True),
                    replace(p, hsdp=True), replace(p, lora="larry.safetensors"), replace(p, world_size=4),
                    replace(p, dit_tp=1), replace(p, encoder_tp=4), replace(p, host="0.0.0.0"),
                    replace(p, port=8000), replace(p, port=9198), replace(p, acknowledge_fp16_candidate=False)):
            with self.subTest(bad=bad), self.assertRaises(ValueError): bad.validate()

    def request(self, image):
        return {"model": SINGULARITY.alias, "task": "ref2va", "prompt": "One subject, faithful single-reference motion with natural sound.",
                "seed": 124, "num_inference_steps": 50, "flow_shift": 12., "audio_flow_shift": 3., "guidance_scale": 1.,
                "width": 832, "height": 480, "num_frames": 124,
                "references": [{"kind": "image", "path": str(image), "sha256": sha(image.read_bytes())}]}

    def test_concrete_reference_not_fl2va_or_api_compatibility_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "reference.png"; path.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic reference fixture")
            r = self.request(path); receipt = launch.guard_request(r, self.policy())
            self.assertTrue(receipt["reference_verified"])
            self.assertFalse(receipt["public_api_payload_schema_verified"])
            for changed in ({**r, "task": "fl2va"}, {**r, "num_inference_steps": 49}, {**r, "lora": "x"},
                            {**r, "references": []}, {**r, "num_frames": 125},
                            {**r, "references": [{**r["references"][0], "sha256": "0" * 64}]}):
                with self.assertRaises(ValueError): launch.guard_request(changed, self.policy())

    def test_source_pin_not_publisher_schedule_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); pipeline = root / "pipeline.py"; times = root / "time.py"
            pipeline.write_text("synthetic source pin fixture"); times.write_text("time fixture")
            with patch.object(launch, "PIPELINE_SHA", sha(pipeline.read_bytes())), patch.object(launch, "TIME_REQUEST_SHA", sha(times.read_bytes())):
                r = launch.native_default_schedule(pipeline, times)
                self.assertEqual((r["evaluations"], r["sigma_boundaries"]), (50, 51))
                self.assertFalse(r["publisher_mandates_steps"])
                self.assertFalse(r["original_49_step_reference_claimed"])
                times.write_text("changed")
                with self.assertRaises(ValueError): launch.native_default_schedule(pipeline, times)


class FilesystemTests(unittest.TestCase):
    def test_pinned_json_symlink_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); f = root / "one.json"
            f.write_text('{"x":1,"x":2}')
            with self.assertRaises(ValueError): launch.read_json(f)
            f.write_text('{"x":1}'); link = root / "link.json"; link.symlink_to(f)
            with self.assertRaises(ValueError): launch.read_json(link)
            with self.assertRaises(ValueError): launch.read_json(f, digest="0" * 64)
            launch.check_bytes(f, f.stat().st_size, sha(f.read_bytes()))
            f.write_text('{"x":2}')
            with self.assertRaises(ValueError): launch.check_bytes(f, f.stat().st_size, sha(b'{"x":1}'))

    def _official(self, root):
        base = root / "official"
        rows = {"r000": {"path": "Ref2VA/model_index.json", "bytes": 1, "sha256": "0" * 64},
                "r001": {"path": "Ref2VA/transformer/config.json", "bytes": 1, "sha256": "0" * 64}}
        for i, role in enumerate(sorted(launch.ROLES), 2):
            f = base / "Ref2VA" / role / "fixture.json"
            f.parent.mkdir(parents=True); f.write_bytes(role.encode())
            rows[f"r{i:03d}"] = {"path": str(f.relative_to(base)), "bytes": f.stat().st_size, "sha256": sha(f.read_bytes())}
        dump(base / "Ref2VA/model_index.json", pinned_json("Ref2VA_model_index.json"))
        manifest = root / "receiver.json"; dump(manifest, rows)
        receipt = base / "verified-tree.json"
        dump(receipt, {"scope": "direct_ref2va_stage_no_inference", "repo": launch.BASE_REPO, "revision": launch.BASE_REVISION,
            "partition": "Ref2VA", "host": "fixture-host", "source_receipt_sha256": launch.BASE_SOURCE_RECEIPT_SHA,
            "manifest_sha256": sha(manifest.read_bytes()), "objects": len(rows),
            "bytes": sum(x["bytes"] for x in rows.values()), "verified": True})
        return base, manifest, receipt, rows

    def test_actual_official_assets_rehashed_no_extra_role_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); base, manifest, receipt, rows = self._official(root)
            with ExitStack() as stack:
                stack.enter_context(patch.object(launch, "BASE_ROOTS", {"fixture-host": str(base)}))
                stack.enter_context(patch.object(launch, "BASE_OBJECTS", len(rows)))
                stack.enter_context(patch.object(launch, "BASE_BYTES", sum(x["bytes"] for x in rows.values())))
                stack.enter_context(patch.object(launch, "BASE_MANIFEST_SHA", sha(manifest.read_bytes())))
                result = launch.verify_official_assets(base, receipt, manifest, host="fixture-host")
                self.assertEqual(result["roles"], sorted(launch.ROLES))
                self.assertEqual(result["objects_verified_now"], 5)
                extra = base / "Ref2VA/text_encoder/adapter.safetensors"; extra.write_bytes(b"not allowed")
                with self.assertRaisesRegex(ValueError, "extra/missing"):
                    launch.verify_official_assets(base, receipt, manifest, host="fixture-host")

    def test_base_receipt_wrong_partition_or_host_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); base, manifest, receipt, rows = self._official(root)
            with patch.object(launch, "BASE_ROOTS", {"fixture-host": str(base)}):
                with self.assertRaises(ValueError): launch.verify_official_assets(base, receipt, manifest, host="ascend88")
                old = json.loads(receipt.read_text()); old["partition"] = "FL2VA"; dump(receipt, old)
                with self.assertRaises(ValueError): launch.verify_official_assets(base, receipt, manifest, host="fixture-host")

    def test_converted_requires_full_pinned_receipt_and_passed_audit_before_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); converted = root / "converted"; converted.mkdir()
            receipt = converted / "prepare_receipt.json"; audit = root / "audit.json"
            record = {"applied": True, "completed": True, "artifact_full_sha_verified": True,
                "release": {"alias": SINGULARITY.alias, "sha256": SINGULARITY.sha256, "revision": SINGULARITY.revision},
                "source_modified": False, "runtime_cpu_weight_offload": False}
            digest = dump(receipt, record); dump(audit, {"passed": False})
            with patch.object(launch, "PREPARE_RECEIPT_SHA", digest):
                with self.assertRaisesRegex(ValueError, "Full independent"):
                    launch.verify_converted(converted, receipt, audit)
            with self.assertRaisesRegex(ValueError, "Pinned JSON SHA"):
                launch.verify_converted(converted, receipt, audit)

    def test_all_thirteen_actual_shard_byte_and_header_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); converted = root / "converted"; trunk = converted / "Ref2VA/transformer"
            trunk.mkdir(parents=True)
            dump(converted / "Ref2VA/model_index.json", {"synthetic": "ref2va"})
            dump(trunk / "config.json", {"synthetic": "arch"})
            # Same complete count/dtype census as real release, tiny synthetic
            # scalar values. No production switch bypasses exact release pins.
            specs = {f"f32_{i}": ("F32", (1,)) for i in range(13)}
            specs.update({f"half_{i}": ("BF16", (1,)) for i in range(522)})
            shards = [f"model-{i:05d}-of-00013.safetensors" for i in range(1, 14)]
            mapping = {name: shards[i % 13] for i, name in enumerate(specs)}
            receipt_shards, total_files, total_payload = {}, 0, 0
            for shard in shards:
                header, raw = {}, bytearray()
                for name in (n for n in specs if mapping[n] == shard):
                    dtype = "F32" if specs[name][0] == "F32" else "F16"
                    value = struct.pack("<f", 1.) if dtype == "F32" else struct.pack("<e", 1.)
                    header[name] = {"dtype": dtype, "shape": [1], "data_offsets": [len(raw), len(raw) + len(value)]}
                    raw.extend(value)
                data = json.dumps(header).encode(); path = trunk / shard
                path.write_bytes(struct.pack("<Q", len(data)) + data + raw)
                receipt_shards[shard] = {"bytes": path.stat().st_size, "sha256": sha(path.read_bytes())}
                total_files += path.stat().st_size; total_payload += len(raw)
            index = {"weight_map": mapping, "metadata": {"total_size": total_payload}}
            dump(trunk / launch.INDEX, index)
            prepare = converted / "prepare_receipt.json"
            prepare_sha = dump(prepare, {"applied": True, "completed": True, "artifact_full_sha_verified": True,
                "source_modified": False, "runtime_cpu_weight_offload": False, "release": {"alias": SINGULARITY.alias,
                "sha256": SINGULARITY.sha256, "revision": SINGULARITY.revision}, "shards": receipt_shards})
            audit = root / "audit.json"
            dump(audit, {"scope": "full_cpu_singularity_native_conversion_audit_not_npu_deployment", "passed": True,
                "profile": SINGULARITY.alias, "source_sha256": SINGULARITY.sha256, "tensors": 535,
                "qkv_complete_scan": 52, "dtype_counts": {"F32": 13, "F16": 522},
                "fp32_byte_exact_sha256": {f"f32_{i}": "1" * 64 for i in range(13)},
                "shards_readback_sha256": {n: v["sha256"] for n, v in receipt_shards.items()}, "payload_bytes_verified": total_payload})
            def pinned(name):
                if name == "Ref2VA_model_index.json": return {"synthetic": "ref2va"}
                if name == "Ref2VA_transformer_config.json": return {"synthetic": "arch"}
                return index
            with ExitStack() as stack:
                stack.enter_context(patch.object(launch, "PREPARE_RECEIPT_SHA", prepare_sha))
                stack.enter_context(patch.object(launch, "CONVERTED_BYTES", total_files))
                stack.enter_context(patch.object(launch, "native_specs", return_value=specs))
                stack.enter_context(patch.object(launch, "pinned_json", side_effect=pinned))
                result = launch.verify_converted(converted, prepare, audit)
                self.assertTrue(result["full_readback_reverified_now"])
                self.assertEqual(len(result["shards"]), 13)
                self.assertEqual(result["payload_bytes"], total_payload)
                # Same size, different payload must fail actual SHA, not pass a
                # successful receipt as sufficient evidence.
                victim = trunk / shards[-1]
                data = victim.read_bytes(); victim.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                with self.assertRaisesRegex(ValueError, "Actual file differs"):
                    launch.verify_converted(converted, prepare, audit)

    def _plan(self, root):
        converted = root / "converted"; official = root / "official"
        (converted / "Ref2VA/transformer").mkdir(parents=True)
        for role in launch.ROLES: (official / "Ref2VA" / role).mkdir(parents=True)
        return launch.ValidatedPlan({"scope": "private_singularity_ref2va_preflight_not_service_or_inference", "service_enabled": False,
                "alias": SINGULARITY.alias, "converted": {"root": str(converted)}, "official_assets": {"root": str(official)},
                "runtime_config": {"model_class_name": "MiniMaxH3Pipeline", "task_type": "ref2va", "enable_cpu_offload": False},
                "request": {"request": {"model": SINGULARITY.alias, "task": "ref2va"}}}, [])

    def test_materialize_new_private_ref2va_only_no_runtime_side_effect(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); root.chmod(0o700)
            plan = self._plan(root); out = root / "singularity-private"
            result = launch.materialize(plan, out)
            self.assertFalse(result["launch_executed"])
            self.assertFalse(result["service_enabled"])
            self.assertFalse((out / "FL2VA").exists())
            self.assertEqual(set(p.name for p in (out / "Ref2VA").iterdir()), launch.ROLES | {"transformer", "model_index.json"})
            config = json.loads((out / "runtime_config.json").read_text())
            self.assertEqual(config["model"], str(out / "Ref2VA"))
            self.assertFalse(config["enable_cpu_offload"])
            with self.assertRaises(ValueError): launch.materialize(plan, out)
            self.assertTrue((root / "singularity-private.materialize.claim").is_file())

    def test_materialize_rejects_source_overlap_public_parent_or_premature_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); root.chmod(0o700); plan = self._plan(root)
            plan["service_enabled"] = True
            with self.assertRaises(ValueError): launch.materialize(plan, root / "bad")
            plan["service_enabled"] = False
            with self.assertRaises(ValueError): launch.materialize(plan, root / "converted/new")
            root.chmod(0o755)
            with self.assertRaises(ValueError): launch.materialize(plan, root / "bad")

    def test_materialize_rejects_plain_json_changed_plan_or_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); root.chmod(0o700)
            plan = self._plan(root)
            with self.assertRaises(ValueError): launch.materialize(dict(plan), root / "bad-json")
            plan["runtime_config"]["enable_cpu_offload"] = True
            with self.assertRaises(ValueError): launch.materialize(plan, root / "bad-mutated")
            source = root / "pinned.json"; source.write_text("before")
            changed = launch.ValidatedPlan({"a": 1}, [source]); source.write_text("after")
            with self.assertRaises(ValueError): changed.revalidate_for_materialize()

    def test_identity_ignores_read_atime_but_checks_content_metadata(self):
        first = type("Stat", (), {"st_dev": 1, "st_ino": 2, "st_size": 3,
                                   "st_mtime_ns": 4, "st_ctime_ns": 5, "st_atime_ns": 6})()
        second = type("Stat", (), {"st_dev": 1, "st_ino": 2, "st_size": 3,
                                    "st_mtime_ns": 4, "st_ctime_ns": 5, "st_atime_ns": 999})()
        with patch.object(Path, "stat", side_effect=[first, second]):
            self.assertEqual(launch.identity(Path("fixture")), launch.identity(Path("fixture")))

    def test_verified_role_census_cannot_gain_files_before_materialize(self):
        with tempfile.TemporaryDirectory() as tmp:
            role = Path(tmp).resolve(); original = role / "config.json"; original.write_text("original")
            plan = launch.ValidatedPlan({"scope": "fixture"}, [original], {role: ["config.json"]})
            plan.revalidate_for_materialize()
            (role / "adapter.safetensors").write_text("new unverified")
            with self.assertRaisesRegex(ValueError, "census changed"):
                plan.revalidate_for_materialize()

    def test_module_contains_no_launch_network_or_shared_runtime_reads(self):
        text = (HERE / "singularity_launch.py").read_text()
        for bad in ("subprocess", "urlopen", "requests.get", "/proc/", "ps aux", "os.environ"):
            self.assertNotIn(bad, text)
        self.assertIn('"service_enabled": False', text)
        self.assertIn('"nan_to_num_compatibility_overlay_verified": False', text)


if __name__ == "__main__":
    unittest.main()
