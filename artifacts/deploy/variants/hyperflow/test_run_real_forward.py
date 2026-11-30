#!/usr/bin/env python3
"""Torch-free tests for the real-checkpoint runner (estimates, pins, FA contract, guards).

Runs on the dependency interpreter (numpy only):

    /Users/lvyufeng/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/bin/python3 \
        -m unittest test_run_real_forward.py

The torch/NPU parts of the runner are covered by the torch-gated suite and by the lead's host
run; these tests pin the arithmetic and every fail-closed branch that can be checked offline.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import types
import unittest

import run_real_forward as rr
from hyperflow_fl2va_contract import PINNED_ARCH


class EstimateTests(unittest.TestCase):
    def test_checkpoint_is_708_tensors_and_16_fp32_islands(self):
        info = rr.weight_bytes()
        self.assertEqual(info["tensors"], 708)
        self.assertGreater(info["fp32_island_bytes"], 0)
        self.assertEqual(info["total_bytes"],
                         info["body_bytes_16bit"] + info["fp32_island_bytes"])

    def test_budget_fits_one_32gib_card_and_refuses_smaller(self):
        info = rr.weight_bytes()
        spec = types.SimpleNamespace(
            hidden_size=PINNED_ARCH.hidden_size,
            num_attention_heads=PINNED_ARCH.num_attention_heads,
            attention_head_dim=PINNED_ARCH.attention_head_dim,
            ffn_dim=PINNED_ARCH.ffn_dim,
            in_channels=PINNED_ARCH.in_channels,
            audio_in_channels=PINNED_ARCH.audio_in_channels,
            video_patch_dim=PINNED_ARCH.in_channels * math.prod(PINNED_ARCH.patch_size),
        )
        fits = rr.budget_check(info, budget_mib=32768, seq_len=128, spec=spec)
        self.assertTrue(fits["fits"], fits)
        self.assertGreater(fits["required_mib"], info["total_mib"])
        self.assertLessEqual(fits["required_mib"], 26800)
        tight = rr.budget_check(info, budget_mib=20000, seq_len=128, spec=spec)
        self.assertFalse(tight["fits"])
        self.assertLess(tight["headroom_mib"], 0)

    def test_dtype_policy_preserves_fp32_islands(self):
        self.assertEqual(rr.target_dtype_for("proj_out.weight", "float16"), "float32")
        self.assertEqual(rr.target_dtype_for("proj_in.weight", "float16"), "float32")
        self.assertEqual(rr.target_dtype_for("time_embedder.linear_1.weight", "float16"),
                         "float32")
        self.assertEqual(
            rr.target_dtype_for("transformer_blocks.0.attn.to_q.down.weight", "float16"),
            "float16")
        self.assertEqual(rr.target_dtype_for("transformer_blocks.0.adaln_proj.linear.weight",
                                             "bfloat16"), "bfloat16")
        plan = rr.residency_plan(PINNED_ARCH, body_dtype="float16")
        self.assertEqual(plan["tensors"], 708)
        self.assertEqual(sum(plan["dtype_census"].values()), 708)
        self.assertEqual(plan["fp32_islands"], 16)
        self.assertEqual(plan["dtype_census"], {"float16": 692, "float32": 16})


class FakeKernel:
    """Exact TIK FA signature, numpy implementation, records its calls."""

    def __init__(self):
        self.calls = []

    def __call__(self, q, k, v, scale=None, stream=None, n_pad=0):
        self.calls.append({"shape": q.shape, "scale": scale, "n_pad": n_pad})
        return q


class AttentionContractTests(unittest.TestCase):
    def test_exact_tik_signature_is_accepted(self):
        info = rr.check_tik_kernel(FakeKernel())
        self.assertIn("n_pad", info["signature"])

    def test_wrong_parameter_order_is_refused(self):
        def kernel(key, query, value):
            return value

        with self.assertRaises(rr.StageFailure) as ctx:
            rr.check_tik_kernel(kernel)
        self.assertEqual(ctx.exception.code, 4)

    def test_missing_n_pad_is_refused(self):
        def kernel(q, k, v):
            return v

        with self.assertRaises(rr.StageFailure) as ctx:
            rr.check_tik_kernel(kernel)
        self.assertEqual(ctx.exception.code, 4)
        self.assertIn("n_pad", str(ctx.exception))

    def test_module_loading_and_missing_name(self):
        module = types.ModuleType("fake_fa_module")
        module.flash_attention_910a = FakeKernel()
        sys.modules["fake_fa_module"] = module
        try:
            kernel, origin = rr.load_attention_kernel(
                "fake_fa_module", None, "flash_attention_910a")
            self.assertIs(kernel, module.flash_attention_910a)
            self.assertEqual(origin, "fake_fa_module")
            with self.assertRaises(rr.StageFailure):
                rr.load_attention_kernel("fake_fa_module", None, "nope")
            with self.assertRaises(rr.StageFailure):
                rr.load_attention_kernel("no_such_module_xyz", None, "flash_attention_910a")
        finally:
            sys.modules.pop("fake_fa_module", None)

    def test_private_source_file_must_match_pinned_sha(self):
        directory = tempfile.mkdtemp(prefix="rr_fa_", dir=os.path.dirname(__file__))
        try:
            path = os.path.join(directory, "fa910a_private.py")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("def flash_attention_910a(q, k, v, scale=None, stream=None, n_pad=0):\n    return q\n")
            with self.assertRaises(rr.StageFailure) as ctx:
                rr.load_attention_kernel(None, path, "flash_attention_910a")
            self.assertEqual(ctx.exception.code, 4)
            self.assertIn("pinned", str(ctx.exception))
        finally:
            shutil.rmtree(directory, ignore_errors=True)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="rr_ckpt_", dir=os.path.dirname(__file__))
        self.partition = os.path.join(self.root, "fl2va_bf16")
        os.makedirs(self.partition)
        config = {"_class_name": "HyperFlowH3FlashTransformer3DModel"}
        config.update(rr.CONFIG_COMPARE)
        with open(os.path.join(self.partition, "config.json"), "w", encoding="utf-8") as handle:
            json.dump(config, handle)
        shards = [f"diffusion_pytorch_model-{i:05d}-of-00006.safetensors" for i in range(1, 7)]
        for index, shard in enumerate(shards):
            with open(os.path.join(self.partition, shard), "wb") as handle:
                handle.write(f"shard-{index}".encode())
        weight_map = {f"tensor.{i}": shards[i % len(shards)] for i in range(12)}
        with open(os.path.join(self.partition, rr.INDEX_NAME), "w",
                  encoding="utf-8") as handle:
            json.dump({"weight_map": weight_map}, handle)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_locate_from_parent_and_partition(self):
        from_parent = rr.locate_checkpoint(self.root)
        from_partition = rr.locate_checkpoint(self.partition)
        self.assertEqual(len(from_parent.shard_paths), 6)
        self.assertEqual(from_parent.root, from_partition.root)
        self.assertIsNone(from_parent.pins_path)

    def test_config_drift_fails_closed(self):
        self.assertEqual(rr.check_config(os.path.join(self.partition, "config.json"))
                         ["mismatches"], [])
        config_path = os.path.join(self.partition, "config.json")
        drifted = dict(rr.CONFIG_COMPARE)
        drifted["hidden_size"] = 1
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump(drifted, handle)
        with self.assertRaises(rr.StageFailure) as ctx:
            rr.check_config(config_path)
        self.assertEqual(ctx.exception.code, 6)

    def test_pins_harvest_and_verify(self):
        checkpoint = rr.locate_checkpoint(self.root)
        pins = {
            "0": [1, "config.json", 1234, "0" * 64],
            "1": ["part-1", os.path.basename(checkpoint.index_path), 99, "1" * 64],
            "2": [2, "fl2va_bf16/diffusion_pytorch_model-00001-of-00006.safetensors",
                  777, "3" * 64],
            "unrelated": "2" * 64,
        }
        with open(os.path.join(self.root, "verified-pins.json"), "w",
                  encoding="utf-8") as handle:
            json.dump({"files": pins}, handle)
        checkpoint = rr.locate_checkpoint(self.root)
        self.assertIsNotNone(checkpoint.pins_path)
        harvested = rr.load_pins(checkpoint)
        self.assertIn("config.json", harvested)
        self.assertIn("diffusion_pytorch_model-00001-of-00006.safetensors", harvested)
        verification = rr.verify_pins(checkpoint, harvested)
        self.assertFalse(verification["ok"])  # deliberately wrong hashes
        self.assertGreaterEqual(verification["verified_files"], 2)

    def test_verify_only_and_dry_run_are_torch_free(self):
        code = rr.main(["--weights-dir", self.root, "--verify-only"])
        self.assertEqual(code, 0)
        code = rr.main(["--weights-dir", self.root, "--dry-run", "--budget-mib", "32768"])
        self.assertEqual(code, 0)

    def test_dry_run_fails_closed_when_budget_is_too_small(self):
        code = rr.main(["--weights-dir", self.root, "--dry-run", "--budget-mib", "26000"])
        self.assertEqual(code, 5)

    def test_real_run_without_torch_exits_3_after_estimates(self):
        code = rr.main(["--weights-dir", self.root])
        self.assertEqual(code, 3)


class PaddedRankTests(unittest.TestCase):
    def test_unpadded_down_is_copied_into_zero_padded_rank(self):
        plan = rr.padded_rank_plan("transformer_blocks.1.attn.to_q.down.weight",
                                   (743, 5376), (768, 5376))
        self.assertEqual(plan, {"kind": "down", "rank": 743, "padded": 768})

    def test_unpadded_up_is_copied_into_zero_padded_rank(self):
        plan = rr.padded_rank_plan("transformer_blocks.1.attn.to_q.up.weight",
                                   (7168, 743), (7168, 768))
        self.assertEqual(plan, {"kind": "up", "rank": 743, "padded": 768})

    def test_equal_shapes_are_a_plain_copy(self):
        self.assertIsNone(rr.padded_rank_plan("proj_out.weight", (96, 5376), (96, 5376)))
        self.assertIsNone(rr.padded_rank_plan("a.down.weight", (704, 5376), (704, 5376)))

    def test_inexact_padding_or_non_lowrank_is_refused(self):
        self.assertIsNone(rr.padded_rank_plan("x.down.weight", (743, 5376), (750, 5376)))
        self.assertIsNone(rr.padded_rank_plan("x.down.weight", (743, 5376), (800, 5120)))
        self.assertIsNone(rr.padded_rank_plan("x.weight", (743, 5376), (768, 5376)))


class ProbeGuardTests(unittest.TestCase):
    def test_alignment_guards_raise_before_torch(self):
        with self.assertRaises(rr.StageFailure) as ctx:
            rr.build_probe_batch(None, PINNED_ARCH, text_rows=4)
        self.assertEqual(ctx.exception.code, 4)
        with self.assertRaises(rr.StageFailure):
            rr.build_probe_batch(None, PINNED_ARCH, text_rows=16, video_rows=14,
                                 audio_rows=1)  # 31 rows, not a multiple of 16


if __name__ == "__main__":
    unittest.main(verbosity=2)
