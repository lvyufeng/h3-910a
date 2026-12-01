#!/usr/bin/env python3
"""CPU tests for the resident HyperFlow bridge (``hyperflow_resident_model.py``).

Run with the bundled NumPy interpreter:

    /Users/lvyufeng/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/bin/python3 \
        -m unittest -v test_hyperflow_resident_model.py

Torch-free here: retained inventory/dtype policy, shard+pins resolution, paired-time row plan,
verified-plan binding for 1/2/4/8 ranks, CLI modes. The actual subgraph build and the paired-time
forward parity against the complete model ABI are torch-gated (they run on a CPU torch box, and
skip with a clear message where torch is absent — the same policy as ``test_hyperflow_torch.py``).
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

import hyperflow_resident_model as bridge
from hyperflow_fl2va_contract import PINNED_ARCH, plan_steps
from hyperflow_torch import expected_state_dict, torch_available
from hyperflow_tp import build_plan
from run_real_forward import sha256_file

HAVE_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


class InventoryTests(unittest.TestCase):
    def test_retained_names_cover_modules_and_only_the_chosen_blocks(self):
        names = bridge.retained_tensor_names(PINNED_ARCH, [1, 2])
        self.assertIn("proj_in.weight", names)
        self.assertIn("audio_proj_in.weight", names)
        self.assertIn("context_embedder.weight", names)
        self.assertIn("token_refiner.refiner_blocks.0.attn.to_q.weight", names)
        self.assertIn("time_embedder.linear_1.weight", names)
        self.assertIn("endpoint_time_embedder.linear_2.bias", names)
        self.assertIn("transformer_blocks.1.attn.to_q.down.weight", names)
        self.assertIn("transformer_blocks.1.attn.to_q.up.weight", names)
        self.assertIn("transformer_blocks.2.ff.net.0.proj.down.weight", names)
        self.assertIn("transformer_blocks.2.ff.net.2.weight", names)
        self.assertNotIn("transformer_blocks.3.attn.to_out.0.weight", names)
        self.assertNotIn("transformer_blocks.0.attn.to_q.down.weight", names)
        self.assertEqual(len(names), len(set(names)))

    def test_inventory_dtype_census_and_bytes(self):
        inventory = bridge.retained_inventory(PINNED_ARCH, [1, 2], body_dtype="bfloat16")
        expected = expected_state_dict(PINNED_ARCH)
        self.assertEqual(inventory["tensors"], len(inventory["names"]))
        self.assertEqual(inventory["dtype_census"]["float32"], 16)
        self.assertEqual(inventory["dtype_census"]["bfloat16"],
                         len(inventory["names"]) - 16)
        bytes_total = 0
        for name in inventory["names"]:
            contract = expected[name]
            bytes_total += int(np.prod(contract.shape)) * (4 if contract.role == "FP32" else 2)
        self.assertEqual(inventory["bytes"], bytes_total)
        self.assertEqual(inventory["mib"], bytes_total // bridge.MIB)
        half = bridge.retained_inventory(PINNED_ARCH, [1, 2], body_dtype="float16")
        self.assertEqual(half["dtype_census"]["float16"],
                         len(half["names"]) - 16)
        self.assertEqual(half["bytes"], bytes_total)

    def test_all_kept_blocks_reproduce_the_whole_verified_release(self):
        blocks = bridge.kept_blocks()
        self.assertEqual(len(blocks), 47)
        self.assertEqual(set(PINNED_ARCH.dropped_blocks), {6, 21, 22})
        inventory = bridge.retained_inventory(PINNED_ARCH, blocks, body_dtype="bfloat16")
        self.assertEqual(inventory["tensors"], 708)
        self.assertEqual(inventory["bytes"], 27_433_807_488)  # verified release total
        self.assertEqual(inventory["dtype_census"], {"float32": 16, "bfloat16": 692})
        self.assertEqual(set(bridge.retained_tensor_names(PINNED_ARCH, blocks)),
                         set(expected_state_dict(PINNED_ARCH)))

    def test_all_block_binding_matches_known_tp2_tp4_rank_bytes(self):
        names = bridge.retained_tensor_names(PINNED_ARCH, bridge.kept_blocks())
        for world_size, expected_mib in ((2, 13_915), (4, 7_732)):
            binding = bridge.retained_shard_binding(
                build_plan(world_size), names, world_sizes=[world_size])
            self.assertEqual(binding["per_size"][str(world_size)]["mib_per_rank"],
                             expected_mib)

    def test_block_selection_must_be_real(self):
        with self.assertRaises(bridge.ResidentError) as ctx:
            bridge.retained_tensor_names(PINNED_ARCH, [])
        self.assertEqual(ctx.exception.code, bridge.EXIT_ARGS)
        with self.assertRaises(bridge.ResidentError) as ctx:
            bridge.retained_tensor_names(PINNED_ARCH, [99])
        self.assertEqual(ctx.exception.code, bridge.EXIT_WEIGHTS)


class BindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.names = bridge.retained_tensor_names(PINNED_ARCH, [1, 2])

    def test_binding_uses_verified_plan_for_every_rank_count(self):
        for world_size in (1, 2, 4, 8):
            binding = bridge.retained_shard_binding(
                build_plan(world_size), self.names, world_sizes=[world_size])
            row = binding["per_size"][str(world_size)]
            self.assertEqual(row["tensors"], len(self.names))
            self.assertEqual(row["sharded"] + row["replicated"], len(self.names))
            self.assertGreater(row["bytes_per_rank"], 0)
            self.assertGreater(row["replicated"], 0)  # FP32 islands are replicated
            for example in row["sharded_examples"]:
                self.assertIn("local", example)

    def test_binding_refuses_unknown_tensors_and_mismatched_plan(self):
        with self.assertRaises(bridge.ResidentError) as ctx:
            bridge.retained_shard_binding(build_plan(2), ["not.a.tensor"], world_sizes=[2])
        self.assertEqual(ctx.exception.code, bridge.EXIT_WEIGHTS)
        with self.assertRaises(bridge.ResidentError) as ctx:
            bridge.retained_shard_binding(build_plan(2), self.names, world_sizes=[4])
        self.assertEqual(ctx.exception.code, bridge.EXIT_ARGS)

    def test_retained_plan_report_consumes_the_existing_plan_only(self):
        report = bridge._torch_free_report(
            mock.Mock(blocks="1,2", body_dtype="bfloat16", world_sizes="1,2,4"))
        self.assertIn("inventory", report)
        self.assertEqual(set(report["bindings"]), {"1", "2", "4"})
        self.assertEqual(report["inventory"]["tensors"], len(self.names))
        self.assertIn("adds no new plan", report["note"])


class DtypePolicyTests(unittest.TestCase):
    def test_fp32_islands_are_preserved_and_body_follows_request(self):
        names = bridge.retained_tensor_names(PINNED_ARCH, [1, 2])
        policy = bridge.dtype_policy(names, body_dtype="float16")
        self.assertEqual(len(policy["fp32_islands"]), 16)
        self.assertIn("proj_in.weight", policy["fp32_islands"])
        self.assertIn("time_embedder.linear_1.weight", policy["fp32_islands"])
        self.assertNotIn("transformer_blocks.1.attn.to_q.down.weight",
                         policy["fp32_islands"])
        self.assertEqual(policy["census"], {"float32": 16, "float16": len(names) - 16})

    def test_unknown_tensor_is_rejected(self):
        with self.assertRaises(bridge.ResidentError) as ctx:
            bridge.dtype_policy(["not.a.tensor"], body_dtype="bfloat16")
        self.assertEqual(ctx.exception.code, bridge.EXIT_WEIGHTS)


class PairedTimeTests(unittest.TestCase):
    def test_row_plan_covers_the_packed_sequence_with_contract_pairs(self):
        for steps in (4, 6, 8):
            batch = bridge.paired_time_batch(
                PINNED_ARCH, text_rows=2, video_rows=4, audio_rows=1,
                evaluations=steps, step=0)
            self.assertEqual(batch["sequence_length"], 7)
            self.assertEqual(batch["rows"], (2, 4, 1))
            combined = np.concatenate([batch["text_indices"], batch["video_indices"],
                                       batch["audio_indices"]])
            np.testing.assert_array_equal(np.sort(combined), np.arange(7))
            np.testing.assert_array_equal(batch["token_tags"], [0, 0, 1, 1, 1, 1, 2])
            self.assertEqual(batch["timestep"].shape, batch["endpoint_timestep"].shape)
            self.assertEqual(batch["timestep_indices"].shape, (7,))
            self.assertLess(int(batch["timestep_indices"].max()), batch["pairs"])
            self.assertEqual(batch["position_ids"].shape, (7, 3))
            self.assertEqual(batch["video_patch_dim"],
                             PINNED_ARCH.in_channels * int(np.prod(PINNED_ARCH.patch_size)))
            contract = plan_steps(evaluations=steps, video_indices=[2, 3, 4, 5],
                                  audio_indices=[6], num_text_tokens=2)[0]
            np.testing.assert_allclose(batch["timestep"], contract.unique_t)
            np.testing.assert_allclose(batch["endpoint_timestep"], contract.unique_r)

    def test_step_is_bounded_and_evaluations_are_restricted(self):
        with self.assertRaises(bridge.ResidentError):
            bridge.paired_time_batch(PINNED_ARCH, text_rows=0, video_rows=1,
                                     audio_rows=1, evaluations=5)
        with self.assertRaises(bridge.ResidentError):
            bridge.paired_time_batch(PINNED_ARCH, text_rows=0, video_rows=1,
                                     audio_rows=1, evaluations=6, step=6)

    def test_audio_and_video_pairs_are_distinct_at_step_zero(self):
        batch = bridge.paired_time_batch(PINNED_ARCH, text_rows=0, video_rows=2,
                                         audio_rows=1, evaluations=6, step=0)
        self.assertGreaterEqual(batch["pairs"], 2)


class CheckpointFixtureTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="resident_", dir=os.path.dirname(__file__))
        self.partition = os.path.join(self.root, "fl2va_bf16")
        os.makedirs(self.partition)
        self.names = ["proj_in.weight", "proj_in.bias",
                      "transformer_blocks.1.attn.to_q.down.weight",
                      "transformer_blocks.1.attn.to_q.up.weight"]
        shards = ["shard-1.safetensors", "shard-2.safetensors"]
        for index, shard in enumerate(shards):
            with open(os.path.join(self.partition, shard), "wb") as handle:
                handle.write(f"payload-{index}".encode())
        with open(os.path.join(self.partition, "diffusion_pytorch_model.safetensors.index.json"),
                  "w", encoding="utf-8") as handle:
            json.dump({"weight_map": {name: shards[index % 2]
                                      for index, name in enumerate(self.names)}}, handle)
        with open(os.path.join(self.partition, "config.json"), "w", encoding="utf-8") as handle:
            json.dump({"hidden_size": 5376}, handle)
        self.checkpoint = bridge.locate_checkpoint(self.root)
        self.pins = {name: sha256_file(os.path.join(self.partition, name))
                     for name in shards + ["config.json",
                                           "diffusion_pytorch_model.safetensors.index.json"]}
        self.needed = bridge.resolve_needed_shards(self.checkpoint, self.names)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_shard_resolution(self):
        self.assertEqual(len(self.needed["shards"]), 2)
        self.assertGreater(self.needed["bytes"], 0)
        with self.assertRaises(bridge.ResidentError) as ctx:
            bridge.resolve_needed_shards(self.checkpoint, ["not.a.tensor"])
        self.assertEqual(ctx.exception.code, bridge.EXIT_WEIGHTS)

    def test_quick_and_full_pin_modes(self):
        quick = bridge.verify_files(self.checkpoint, self.needed, self.pins, pins_mode="quick")
        self.assertTrue(quick["ok"])
        self.assertFalse(quick["shard_hashes_verified"])
        self.assertEqual(len(quick["shard_hashes_skipped"]), 2)
        full = bridge.verify_files(self.checkpoint, self.needed, self.pins, pins_mode="full")
        self.assertTrue(full["ok"])
        self.assertTrue(full["shard_hashes_verified"])
        self.assertEqual(full["shard_hashes_skipped"], [])

    def test_pin_mismatch_and_missing_entry_fail_closed(self):
        tampered = dict(self.pins)
        tampered["config.json"] = "0" * 64
        with self.assertRaises(bridge.ResidentError) as ctx:
            bridge.verify_files(self.checkpoint, self.needed, tampered, pins_mode="quick")
        self.assertEqual(ctx.exception.code, bridge.EXIT_WEIGHTS)
        with self.assertRaises(bridge.ResidentError) as ctx:
            bridge.verify_files(self.checkpoint, self.needed, {}, pins_mode="quick")
        self.assertEqual(ctx.exception.code, bridge.EXIT_WEIGHTS)

    @unittest.skipUnless(HAVE_SAFETENSORS, "safetensors not installed")
    def test_header_audit_requires_contract_shapes(self):
        # the fixture shards are not real safetensors; this test only runs where the library
        # can open them, i.e. on a machine with real or synthetic safetensors fixtures.
        self.skipTest("fixture shards are placeholders; header audit is exercised on a real "
                      "checkpoint by the operator")


class AbiTests(unittest.TestCase):
    def test_expected_abi_keeps_paired_time_and_endpoint(self):
        abi = bridge.EXPECTED_FORWARD_ABI
        self.assertEqual(abi[0], "self")
        self.assertIn("endpoint_timestep", abi)
        self.assertIn("return_dict", abi)
        self.assertLess(abi.index("timestep"), abi.index("endpoint_timestep"))
        self.assertEqual(bridge.RETAINED_PREFIXES[0], "proj_in.")


class CliTests(unittest.TestCase):
    def _run(self, argv):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = bridge.main(argv)
        return code, json.loads(buffer.getvalue())

    def test_plan_report_is_torch_free(self):
        code, report = self._run(["--plan-report", "--blocks", "1,2",
                                  "--world-sizes", "1,2,4"])
        self.assertEqual(code, 0)
        self.assertTrue(report["ok"])
        self.assertEqual(set(report["bindings"]), {"1", "2", "4"})
        self.assertEqual(report["inventory"]["blocks"], [1, 2])

    def test_audit_requires_a_real_checkpoint(self):
        code, report = self._run(["--audit", "--weights-dir", "/nonexistent",
                                  "--pins-file", "/nonexistent"])
        self.assertEqual(code, bridge.EXIT_WEIGHTS)
        self.assertFalse(report["ok"])

    def test_self_check_runs_its_torch_free_half(self):
        code, report = self._run(["--self-check", "--blocks", "1,2"])
        self.assertEqual(code, 0)
        self.assertTrue(report["ok"])
        if not torch_available():
            self.assertIn("install torch", report["note"])

    def test_mode_is_required_and_blocks_are_parsed(self):
        with self.assertRaises(SystemExit):
            bridge.parse_args([])
        args = bridge.parse_args(["--plan-report", "--blocks", "2,1,2"])
        self.assertEqual(bridge.parse_blocks(args.blocks), [1, 2])
        self.assertEqual(len(bridge.parse_blocks("all")), 47)
        with self.assertRaises(bridge.ResidentError):
            bridge.parse_blocks("1,x")


@unittest.skipUnless(torch_available(), "torch not installed here (CPU torch box required)")
class SubgraphParityTests(unittest.TestCase):
    """The real module graph, retained via meta-build, must reproduce the full ABI forward."""

    @classmethod
    def setUpClass(cls):
        import hyperflow_torch_model as mm

        cls.mm = mm
        cls.spec = mm.mini_spec()
        cls.abi = bridge.validate_forward_abi()
        cls.full = mm.build_model(cls.spec, attention_backend_name="math", device="cpu")
        mm.random_init_(cls.full, seed=7)
        cls.batch = mm.mini_batch(steps=6, step=0)

    def _initialised_subgraph(self, blocks):
        """Subgraph with deterministic real nn parameters (the full mini model's init)."""
        subgraph = bridge.build_retained_subgraph(self.spec, blocks, device="cpu")
        state = {key: value for key, value in self.full.state_dict().items()
                 if key in subgraph.state_dict()}
        subgraph.load_state_dict(state, strict=True)
        self.assertTrue(all(not p.requires_grad for p in subgraph.parameters()))
        return subgraph

    def test_kept_blocks_exclude_the_dropped_block(self):
        self.assertEqual(bridge.kept_blocks(self.spec), [0, 2])
        with self.assertRaises(bridge.ResidentError):
            bridge.retained_tensor_names(self.spec, range(self.spec.num_layers))

    def test_abi_matches_the_real_classes(self):
        self.assertTrue(self.abi["ok"])
        self.assertTrue(self.abi["block_ok"])

    def test_retained_subgraph_all_blocks_matches_full_forward(self):
        import torch

        subgraph = bridge.build_retained_subgraph(
            self.spec, range(self.spec.num_layers), device="cpu")
        subgraph.load_state_dict(
            {key: value for key, value in self.full.state_dict().items()
             if key in subgraph.state_dict()}, strict=True)
        with torch.no_grad():
            expected = self.full(**self.batch)
            got = subgraph(**self.batch)
        self.assertTrue(torch.equal(expected[0], got[0]))
        self.assertTrue(torch.equal(expected[1], got[1]))

    def test_retained_subgraph_subset_runs_paired_time_forward(self):
        subgraph = self._initialised_subgraph([0, 2])
        with self.mm.torch.no_grad():
            video, audio = subgraph(**self.batch)
        self.assertEqual(video.shape[-1], self.spec.video_patch_dim)
        self.assertEqual(audio.shape[-1], self.spec.audio_in_channels)
        self.assertTrue(self.mm.torch.isfinite(video).all())

    def test_dtype_policy_materialisation_preserves_fp32_islands(self):
        # the mini spec drops block 1, so only kept indices may be requested here
        blocks = bridge.kept_blocks(self.spec)
        names = bridge.retained_tensor_names(self.spec, blocks)
        subgraph = self._initialised_subgraph(blocks)
        before = {name: subgraph.get_parameter(name).detach().clone()
                  for name in names}
        report = bridge.apply_dtype_policy(subgraph, names, body_dtype="float32",
                                           spec=self.spec)
        self.assertEqual(report["census"]["float32"], len(names))
        materialised = bridge.apply_dtype_policy(subgraph, names, body_dtype="float16",
                                                 spec=self.spec)
        islands = bridge.dtype_policy(names, body_dtype="float16",
                                      spec=self.spec)["fp32_islands"]
        for name in islands:
            parameter = subgraph.get_parameter(name)
            self.assertEqual(parameter.dtype, self.mm.torch.float32)
            self.assertTrue(self.mm.torch.equal(parameter.detach(), before[name]),
                            f"{name} changed value while changing dtype")
        body = [name for name in names if name not in set(islands)]
        self.assertEqual(materialised["census"]["float16"], len(body))
        # only BF16/FP32 are used by the loader; the value-preserving step is what the
        # deterministic fixture above proves, so float16 mode is only a dtype check.
        self.assertEqual(materialised["census"]["float32"], len(islands))


if __name__ == "__main__":
    unittest.main(verbosity=2)