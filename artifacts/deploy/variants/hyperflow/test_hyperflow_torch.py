#!/usr/bin/env python3
"""Tests for the HyperFlow Torch runtime, its bridge contract and the NumPy parity oracle.

Two layers, deliberately separated:

* **runs anywhere** (no torch): lazy-import behaviour, attention policy (no silent fallback),
  checkpoint inventory audit, base-model revision policy, split-clock bridge, and a vectorized
  NumPy oracle that is cross-checked against the already-tested pure-Python executor.
* **runs on a torch host** (auto-skipped here): the real ``nn.Module`` forward, heads,
  determinism, factored==dense, padding, chunking, residency/no-offload, attention-backend
  injection, and Torch-vs-NumPy tensor parity.

    deps python (numpy):  python3 -m unittest -v test_hyperflow_torch.py
    torch host:           python3 -m unittest -v test_hyperflow_torch.py   # runs both layers
"""

from __future__ import annotations

import json
import math
import types
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import hyperflow_exec as exec_module
import hyperflow_torch as ht
import numpy_oracle as oracle


def _tiny_expected_spec():
    """Attribute bag for ``expected_state_dict`` on the mini architecture."""
    cfg = exec_module.tiny_config()
    return types.SimpleNamespace(
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        num_refiner_layers=0,
        num_attention_heads=cfg.num_attention_heads,
        attention_head_dim=cfg.attention_head_dim,
        ffn_dim=cfg.ffn_dim,
        in_channels=cfg.in_channels,
        audio_in_channels=cfg.audio_in_channels,
        patch_size=cfg.patch_size,
        text_dim=cfg.text_dim,
        freq_dim=cfg.freq_dim,
        time_embed_hidden_dim=cfg.time_embed_hidden_dim,
        time_embed_dim=cfg.time_embed_dim,
        rope_freq_dim=cfg.rope_freq_dim,
        rope_theta=cfg.rope_theta,
        norm_eps=cfg.norm_eps,
        qk_norm_eps=cfg.qk_norm_eps,
        final_norm_eps=cfg.final_norm_eps,
        hyperflow_gate=cfg.hyperflow_gate,
        dropped_blocks=cfg.dropped_blocks,
        lowrank_ranks=cfg.lowrank_ranks,
    )


def _inventory_from_expected(expected, body_dtype="bfloat16", fp32_dtype="float32"):
    return {
        name: {"shape": list(contract.shape),
               "dtype": fp32_dtype if contract.role == "FP32" else body_dtype}
        for name, contract in expected.items()
    }


class LazyImportTests(unittest.TestCase):
    def test_module_imports_without_torch(self):
        self.assertIsInstance(ht.TORCH_REQUIREMENT, str)
        self.assertIn("torch", ht.TORCH_REQUIREMENT)

    def test_torch_availability_is_reported_honestly(self):
        available = ht.torch_available()
        self.assertIsInstance(available, bool)
        if not available:
            self.assertIn("torch", ht.TORCH_MISSING_REASON)
            self.assertIn(">=2.6", ht.TORCH_REQUIREMENT)
            with self.assertRaises(RuntimeError):
                ht.require_torch()
            with self.assertRaises(RuntimeError):
                ht.load_model_module()

    def test_plan_runs_with_or_without_torch(self):
        from io import StringIO
        import contextlib

        buffer = StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(ht.main(["--plan"]), 0)
        plan = json.loads(buffer.getvalue())
        self.assertEqual(plan["alias"], "hyperflow-h3-flash-fl2va-6")
        self.assertIn("6834923e", plan["weights"])
        self.assertIn("dc67ea77", plan["sampler"])
        self.assertEqual(plan["factored_modules"], 102)
        self.assertIsNone(plan["base_model"]["revision"])
        self.assertIn("no revision", plan["base_model"]["warning"])


class AttentionPolicyTests(unittest.TestCase):
    def test_no_default_backend(self):
        with self.assertRaises(ht.AttentionBackendError):
            ht.resolve_attention_backend()

    def test_unknown_backend_raises(self):
        with self.assertRaises(ht.AttentionBackendError) as ctx:
            ht.resolve_attention_backend("flash_attn_ascend")
        self.assertIn("unknown", str(ctx.exception))

    def test_sdpa_requires_explicit_proven(self):
        with self.assertRaises(ht.AttentionBackendError) as ctx:
            ht.resolve_attention_backend("sdpa")
        self.assertIn("not proven", str(ctx.exception))
        self.assertIs(ht.resolve_attention_backend("sdpa", proven=True), ht.sdpa_attention)

    def test_math_is_the_reference_path(self):
        self.assertIs(ht.resolve_attention_backend("math"), ht.math_attention)

    def test_injected_callable_wins_and_conflicts_are_refused(self):
        def kernel(q, k, v):
            return v

        self.assertIs(ht.resolve_attention_backend(backend=kernel), kernel)
        with self.assertRaises(ht.AttentionBackendError):
            ht.resolve_attention_backend("math", backend=kernel)
        with self.assertRaises(ht.AttentionBackendError):
            ht.resolve_attention_backend(backend=object())  # not callable


class BaseRevisionTests(unittest.TestCase):
    def test_upstream_pin_is_absent_and_must_be_supplied(self):
        self.assertIsNone(ht.BASE_MODEL_REVISION_PINNED_BY_UPSTREAM)
        self.assertEqual(ht.BASE_MODEL_ID, "MiniMaxAI/MiniMax-H3")
        with self.assertRaises(ht.UnpinnedBaseRevision) as ctx:
            ht.require_base_revision(None)
        self.assertIn("does not pin", str(ctx.exception))
        self.assertIn("pipeline.py:39", ht.BASE_MODEL_EVIDENCE)

    def test_explicit_revision_is_accepted(self):
        self.assertEqual(ht.require_base_revision("abc123"), "abc123")

    def test_snapshot_revision_is_recovered_from_cache_path(self):
        sha = "0123456789abcdef0123456789abcdef01234567"
        path = f"/cache/hub/models--MiniMaxAI--MiniMax-H3/snapshots/{sha}/FL2VA"
        self.assertEqual(ht.extract_snapshot_revision(path), sha)
        self.assertIsNone(ht.extract_snapshot_revision("/tmp/not-a-snapshot"))


class InventoryAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = _tiny_expected_spec()
        cls.expected = ht.expected_state_dict(cls.spec)
        cls.inventory = _inventory_from_expected(cls.expected)

    def test_correct_inventory_passes_and_has_both_heads(self):
        report = ht.audit_state_dict(self.inventory, self.spec)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["heads"], {"video": True, "audio": True})
        self.assertTrue(report["endpoint_time_embedder"])
        self.assertGreater(report["fp32_islands"], 0)
        self.assertIn("bfloat16", report["body_dtypes"])

    def test_factored_and_dense_forms_are_both_modelled(self):
        factored = ht.expected_state_dict(self.spec, factorised=True)
        dense = ht.expected_state_dict(self.spec, factorised=False)
        self.assertTrue(any(n.endswith(".down.weight") for n in factored))
        self.assertFalse(any(n.endswith(".down.weight") for n in dense))
        self.assertNotEqual(len(factored), len(dense))

    def test_missing_endpoint_embedder_is_reported(self):
        inventory = {k: v for k, v in self.inventory.items()
                     if "endpoint_time_embedder" not in k}
        report = ht.audit_state_dict(inventory, self.spec)
        self.assertFalse(report["ok"])
        self.assertFalse(report["endpoint_time_embedder"])
        self.assertGreater(report["missing_count"], 0)

    def test_dropped_block_weights_are_reported(self):
        inventory = dict(self.inventory)
        inventory["transformer_blocks.1.attn.to_q.weight"] = {
            "shape": [16, 8], "dtype": "bfloat16"
        }
        report = ht.audit_state_dict(inventory, self.spec)
        self.assertFalse(report["ok"])
        self.assertTrue(report["dropped_block_weights"])
        self.assertTrue(report["unexpected"])

    def test_dense_weight_where_factored_is_reported(self):
        inventory = dict(self.inventory)
        module = "transformer_blocks.0.attn.to_q"
        for suffix in (".down.weight", ".up.weight"):
            inventory.pop(module + suffix)
        inventory[module + ".weight"] = {"shape": [16, 8], "dtype": "bfloat16"}
        report = ht.audit_state_dict(inventory, self.spec)
        self.assertFalse(report["ok"])
        self.assertTrue(report["dense_weights_where_factored"])

    def test_fp32_island_must_be_float32(self):
        inventory = json.loads(json.dumps(self.inventory))
        island = next(name for name, contract in self.expected.items()
                      if contract.role == "FP32")
        inventory[island]["dtype"] = "bfloat16"
        report = ht.audit_state_dict(inventory, self.spec)
        self.assertFalse(report["ok"])
        self.assertTrue(report["dtype_errors"])

    def test_body_must_be_16_bit(self):
        inventory = json.loads(json.dumps(self.inventory))
        body = next(name for name, contract in self.expected.items()
                    if contract.role == "BODY" and name in inventory)
        inventory[body]["dtype"] = "float32"
        report = ht.audit_state_dict(inventory, self.spec)
        self.assertFalse(report["ok"])
        self.assertTrue(report["dtype_errors"])

    def test_wrong_shape_is_reported(self):
        inventory = json.loads(json.dumps(self.inventory))
        name = "proj_out.weight"
        inventory[name]["shape"] = [1, 1]
        report = ht.audit_state_dict(inventory, self.spec)
        self.assertFalse(report["ok"])
        self.assertTrue(report["shape_errors"])

    def test_full_size_contract_matches_the_pinned_arch(self):
        from hyperflow_fl2va_contract import PINNED_ARCH

        expected = ht.expected_state_dict()
        self.assertEqual(len(expected), len(ht.expected_state_dict(PINNED_ARCH)))
        adaln = expected["transformer_blocks.0.adaln_proj.linear.weight"]
        self.assertEqual(adaln.shape, (6 * 5376 * 3, 16))
        self.assertEqual(adaln.role, "BODY")  # AdaLN is bf16 upstream
        self.assertEqual(expected["time_embedder.linear_1.weight"].role, "FP32")
        self.assertEqual(expected["proj_out.weight"].role, "FP32")
        self.assertEqual(expected["endpoint_time_embedder.linear_2.weight"].role, "FP32")
        self.assertFalse(any(n.startswith("conditioning.") for n in expected))
        self.assertEqual(expected["audio_proj_out.weight"].role, "FP32")
        self.assertEqual(expected["transformer_blocks.1.attn.to_q.down.weight"].shape, (743, 5376))
        self.assertEqual(expected["transformer_blocks.1.attn.to_k.down.weight"].shape, (670, 5376))
        for index in PINNED_ARCH.dropped_blocks:
            self.assertFalse(any(n.startswith(f"transformer_blocks.{index}.") for n in expected))


class SplitClockTests(unittest.TestCase):
    def test_mini_batch_uses_one_step_of_the_row_plan(self):
        if not ht.torch_available():
            self.skipTest("torch needed to build the mini batch tensors")
        mm = ht.load_model_module()
        batch = mm.mini_batch(6, step=0)
        from hyperflow_fl2va_contract import plan_steps

        plan = plan_steps(evaluations=6, video_indices=[2, 3], audio_indices=[4],
                          num_text_tokens=2)[0]
        self.assertEqual(list(batch["timestep"].tolist()), list(plan.unique_t))
        self.assertEqual(list(batch["endpoint_timestep"].tolist()), list(plan.unique_r))
        self.assertEqual(len(batch["timestep"]), len(batch["endpoint_timestep"]))
        self.assertEqual(batch["timestep_indices"].shape, (5,))
        self.assertEqual(set(batch["token_tags"].tolist()), {0, 1, 2})

    def test_clock_matches_the_pinned_schedule(self):
        from hyperflow_fl2va_contract import dual_time_schedule

        clock = ht.SplitClock.pinned(6)
        schedule = dual_time_schedule(6)
        self.assertEqual(clock.evaluations, 6)
        self.assertEqual(clock.video_sigmas, schedule.video_sigmas)
        self.assertEqual(clock.audio_sigmas, schedule.audio_sigmas)
        self.assertEqual(len(clock.pairs), 6)
        self.assertNotEqual(clock.video_sigmas, clock.audio_sigmas)

    def test_row_plan_is_the_contract_builder(self):
        clock = ht.SplitClock.pinned(6)
        plans = clock.row_plan(video_indices=[2], audio_indices=[3], num_text_tokens=2)
        self.assertEqual(len(plans), 6)
        self.assertEqual(plans[0].unique_t.count(0.0), 2)  # video and audio share t, differ in r

    def test_torch_batch_refuses_without_torch(self):
        clock = ht.SplitClock.pinned(6)
        error = ImportError("mock missing torch")
        with patch.object(ht, "_TORCH_IMPORT_ERROR", error), self.assertRaises(RuntimeError) as ctx:
            ht.torch_batch(clock, video_latents=None, audio_latents=None,
                           encoder_hidden_states=None, token_tags=None, position_ids=None,
                           video_indices=None, audio_indices=None, text_indices=None)
        self.assertIs(ctx.exception.__cause__, error)


@unittest.skipUnless(ht.torch_available(), ht.TORCH_MISSING_REASON)
class TorchBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch = ht.require_torch()

    def layout(self, *, anchored, spec=ht.PINNED_ARCH):
        torch = self.torch
        # FL2VA: text [0,1], visual anchor [2], target audio [3,4], target video [5,6].
        # T2VA: remove the anchor and the text prefix's VIDEO modality override.
        media_d = spec.in_channels * math.prod(spec.patch_size)
        return dict(
            video_latents=torch.zeros((3 if anchored else 2, media_d), dtype=torch.float32),
            audio_latents=torch.zeros((2, spec.audio_in_channels), dtype=torch.float32),
            encoder_hidden_states=torch.zeros((1, 2, spec.text_dim), dtype=torch.float16),
            token_tags=torch.tensor([1, 0, 0, 2, 2, 0, 0] if anchored else [1, 1, 2, 2, 0, 0]),
            position_ids=torch.zeros((7 if anchored else 6, 3), dtype=torch.float64),
            video_indices=torch.tensor([2, 5, 6] if anchored else [4, 5]),
            audio_indices=torch.tensor([3, 4] if anchored else [2, 3]),
            text_indices=torch.tensor([0, 1]),
            num_condition_video_rows=int(anchored),
            keyframe_noise_aug=0.999 if anchored else None,
            spec=spec,
        )

    def test_all_six_evaluations_match_publisher_fp32_pair_construction(self):
        torch = self.torch
        # Independent oracle: release raw grid, scheduler's FP32 1-sigma,
        # and pair-wise torch.unique, rather than the local planner itself.
        grid = torch.tensor([1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0], dtype=torch.float32)
        v = 1 - (12 * grid / (1 + 11 * grid))
        a = 1 - (3 * grid / (1 + 2 * grid))
        clock = ht.SplitClock.pinned(6)
        for anchored in (False, True):
            inputs = self.layout(anchored=anchored)
            for step in range(6):
                with self.subTest(anchored=anchored, step=step):
                    batch = ht.torch_batch(clock, step=step, **inputs)
                    candidate = torch.stack((batch["timestep"], batch["endpoint_timestep"]), dim=1)
                    vpair, apair = torch.stack((v[step], v[step + 1])), torch.stack((a[step], a[step + 1]))
                    vrows, arows = inputs["video_indices"], inputs["audio_indices"]
                    pairs = vpair.repeat(inputs["token_tags"].numel(), 1)
                    pairs[arows] = apair
                    if anchored:
                        pairs[vrows[:1]] = max(float(v[step]), 0.999)
                    unique, inverse = torch.unique(pairs, dim=0, sorted=True, return_inverse=True)
                    torch.testing.assert_close(candidate, unique, rtol=0, atol=0)
                    torch.testing.assert_close(batch["timestep_indices"], inverse, rtol=0, atol=0)
                    self.assertTrue(torch.equal(candidate[batch["timestep_indices"]], pairs))
                    self.assertTrue(torch.equal(pairs[1], vpair))  # even a text-prefix vision tag
                    if step == 0:
                        self.assertEqual(float(vpair[0]), float(apair[0]))
                        self.assertNotEqual(float(vpair[1]), float(apair[1]))
                        self.assertNotEqual(int(inverse[vrows[-1]]), int(inverse[arows[0]]))
                    if step == 5:
                        self.assertEqual((float(vpair[1]), float(apair[1])), (1., 1.))

    def test_anchor_uses_max_of_current_video_time_and_component_floor(self):
        torch = self.torch
        clock = ht.SplitClock.pinned(6)
        inputs = self.layout(anchored=True) | {"keyframe_noise_aug": 0.5}
        for step in (0, 5):
            batch = ht.torch_batch(clock, step=step, **inputs)
            row = batch["timestep_indices"][2]
            expected = torch.tensor(max(clock.pairs[step][0], 0.5), dtype=torch.float32)
            self.assertTrue(torch.equal(batch["timestep"][row], expected))
            self.assertTrue(torch.equal(batch["endpoint_timestep"][row], expected))

    def test_returns_original_inputs_and_device_local_fp32_int64_plan(self):
        torch = self.torch
        inputs = self.layout(anchored=True)
        # The bridge must preserve non-integer FP64 coordinates and carry the
        # encoder's native dtype through (without a new Half/BF16 policy).
        inputs["position_ids"][6, 1] = 1.0 + 2 ** -45
        video_before = inputs["video_latents"].clone()
        inputs["video_latents"][0, 0] = 0.125
        video_before[0, 0] = 0.125
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            inputs["encoder_hidden_states"] = inputs["encoder_hidden_states"].to(dtype)
            batch = ht.torch_batch(ht.SplitClock.pinned(6), step=2, **inputs)
            names = {"hidden_states": "video_latents", "audio_hidden_states": "audio_latents"}
            for name in ("hidden_states", "audio_hidden_states", "encoder_hidden_states", "position_ids",
                         "token_tags", "text_indices", "audio_indices", "video_indices"):
                self.assertIs(batch[name], inputs[names.get(name, name)])
            self.assertEqual(batch["position_ids"][6, 1].item(), 1.0 + 2 ** -45)
            self.assertTrue(torch.equal(batch["hidden_states"], video_before))
            for name in ("timestep", "endpoint_timestep", "timestep_indices"):
                self.assertEqual(batch[name].device, inputs["video_latents"].device)
                self.assertEqual(batch[name].dtype, torch.long if name == "timestep_indices" else torch.float32)
                self.assertTrue(batch[name].is_contiguous())

    def test_rejects_illegal_step_clock_or_unproven_anchor_count(self):
        args = self.layout(anchored=True)
        clock = ht.SplitClock.pinned(6)
        for step in (-1, 6, True, 1.0):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "step must"):
                ht.torch_batch(clock, step=step, **args)
        forged = replace(clock, pairs=(clock.pairs[-1], *clock.pairs[1:]))
        with self.assertRaisesRegex(ValueError, "pinned HyperFlow"):
            ht.torch_batch(forged, **args)
        for count in (-1, 3, True):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "num_condition_video_rows"):
                ht.torch_batch(clock, **(args | {"num_condition_video_rows": count}))
        for level in (None, float("nan"), float("inf"), -0.01, 1.01, True):
            with self.subTest(level=level), self.assertRaisesRegex(ValueError, "keyframe_noise_aug"):
                ht.torch_batch(clock, **(args | {"keyframe_noise_aug": level}))
        with self.assertRaisesRegex(TypeError, "timestep_indices"):
            ht.torch_batch(clock, timestep_indices=None, **args)

    def test_rejects_invalid_native_rows_tags_dtype_or_device(self):
        torch = self.torch
        clock = ht.SplitClock.pinned(6)
        args = self.layout(anchored=True)
        wrong = (
            ("video_indices", torch.tensor([5, 2, 6])),  # anchor not leading
            ("video_indices", torch.tensor([2, 5, 5])),  # duplicated row and gap
            ("audio_indices", torch.tensor([2, 4])),  # overlap with a keyframe
            ("audio_indices", torch.tensor([3, 7])),  # out of range
            ("text_indices", torch.tensor([0, -1])),
            ("text_indices", args["text_indices"].int()),
            ("token_tags", torch.tensor([1, 0, 0, 1, 2, 0, 0])),
            ("token_tags", torch.tensor([1, 2, 0, 2, 2, 0, 0])),
            ("token_tags", args["token_tags"].float()),
            ("position_ids", args["position_ids"][:-1]),
            ("position_ids", torch.zeros((8, 3), dtype=torch.float64)),  # unsupported padding
            ("position_ids", args["position_ids"].float()),
            ("video_latents", args["video_latents"][:, :-1]),
            ("video_latents", args["video_latents"].half()),
            ("audio_latents", args["audio_latents"].bfloat16()),
            ("audio_latents", torch.empty((0, ht.PINNED_ARCH.audio_in_channels))),
            ("encoder_hidden_states", args["encoder_hidden_states"].expand(2, -1, -1)),
            ("encoder_hidden_states", args["encoder_hidden_states"].to(torch.int64)),
            ("position_ids", torch.empty((7, 3), dtype=torch.float64, device="meta")),
        )
        for name, value in wrong:
            with self.subTest(name=name, shape=value.shape, dtype=value.dtype), self.assertRaisesRegex(ValueError, name):
                ht.torch_batch(clock, **(args | {name: value}))

    def test_rejects_an_all_non_cpu_layout_before_tensor_readback(self):
        inputs = self.layout(anchored=True)
        inputs = {name: value.to("meta") if self.torch.is_tensor(value) else value
                  for name, value in inputs.items()}
        with self.assertRaisesRegex(ValueError, "CPU-only"):
            ht.torch_batch(ht.SplitClock.pinned(6), **inputs)

    def test_other_published_ladders_keep_the_clean_endpoint(self):
        torch = self.torch
        for evaluations in (4, 8):
            with self.subTest(evaluations=evaluations):
                clock = ht.SplitClock.pinned(evaluations)
                batch = ht.torch_batch(clock, step=evaluations - 1, **self.layout(anchored=False))
                self.assertTrue(torch.equal(batch["endpoint_timestep"], torch.ones(2)))
                self.assertEqual(batch["timestep"].tolist(), [clock.pairs[-1][0], clock.pairs[-1][2]])

    def test_mini_cpu_forward_consumes_the_exact_native_row_plan(self):
        torch = self.torch
        mm = ht.load_model_module()
        spec = mm.mini_spec()
        model = mm.build_model(spec, attention_backend_name="math", device="cpu")
        mm.random_init_(model)
        inputs = self.layout(anchored=True, spec=spec)
        batch = ht.torch_batch(ht.SplitClock.pinned(6), step=5, **inputs)
        with torch.inference_mode():
            video, audio = model(**batch)
        self.assertEqual(video.shape, inputs["video_latents"].shape)  # includes visual anchor output
        self.assertEqual(audio.shape, inputs["audio_latents"].shape)
        self.assertTrue(torch.isfinite(video).all() and torch.isfinite(audio).all())


class OracleParityTests(unittest.TestCase):
    """The NumPy oracle must reproduce the already-tested pure-Python executor."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = exec_module.tiny_config()
        cls.tensors = exec_module.random_init(cls.cfg)
        exact = exec_module.PrecisionLanes(
            gemm_operand="F32", gemm_accum="F32", reduce="F32", fp32_island="F32"
        )
        cls.executor = exec_module.HyperFlowDenseExecutor(cls.cfg, cls.tensors, lanes=exact)
        cls.batch = exec_module.tiny_batch(cls.cfg)
        weights = {k: np.asarray(v, dtype=np.float64) for k, v in cls.tensors.items()}
        cls.oracle = oracle.NumpyOracle(
            oracle.OracleSpec.from_exec_config(cls.cfg),
            oracle.rename_exec_weights(weights),
        )

    def test_timestep_embedding_matches_hand_values(self):
        emb = oracle.timestep_embedding(np.array([0.0]), 4)
        np.testing.assert_allclose(emb, [[1.0, 1.0, 0.0, 0.0]], atol=0)
        emb = oracle.timestep_embedding(np.array([0.25]), 2)
        np.testing.assert_allclose(emb, [[math.cos(0.25), math.sin(0.25)]], atol=1e-6)

    def test_dual_mix_matches_hand_values(self):
        spec = oracle.OracleSpec.from_exec_config(self.cfg)
        weights = {
            "time_embedder.linear_1.weight": np.zeros((8, 8)),
            "time_embedder.linear_1.bias": np.zeros(8),
            "time_embedder.linear_2.weight": np.zeros((4, 8)),
            "time_embedder.linear_2.bias": np.array([1.0, 0.0, 0.0, 0.0]),
            "endpoint_time_embedder.linear_1.weight": np.zeros((8, 8)),
            "endpoint_time_embedder.linear_1.bias": np.zeros(8),
            "endpoint_time_embedder.linear_2.weight": np.zeros((4, 8)),
            "endpoint_time_embedder.linear_2.bias": np.array([0.0, 1.0, 0.0, 0.0]),
        }
        oracle_model = oracle.NumpyOracle(spec, weights)
        temb = oracle_model.conditioning(np.array([0.5]), np.array([0.9]))
        np.testing.assert_allclose(temb[0], [0.75, 0.25, 0.0, 0.0], atol=1e-7)

    def test_adaln_row_layout_and_indexing(self):
        spec = oracle.OracleSpec.from_exec_config(self.cfg)
        hidden = spec.hidden_size
        weights = {
            "time_embedder.linear_1.weight": np.zeros((8, 8)),
            "time_embedder.linear_1.bias": np.zeros(8),
            "time_embedder.linear_2.weight": np.zeros((4, 8)),
            "time_embedder.linear_2.bias": np.zeros(4),
            "endpoint_time_embedder.linear_1.weight": np.zeros((8, 8)),
            "endpoint_time_embedder.linear_1.bias": np.zeros(8),
            "endpoint_time_embedder.linear_2.weight": np.zeros((4, 8)),
            "endpoint_time_embedder.linear_2.bias": np.zeros(4),
        }
        weight = np.zeros((6 * hidden * 3, 4))
        bias = np.zeros(6 * hidden * 3)
        # every slot gets a distinct constant so any layout error shows up
        for modality in range(3):
            for slot in range(6):
                for column in range(hidden):
                    bias[modality * 6 * hidden + slot * hidden + column] = modality * 100 + slot
        weights["transformer_blocks.0.adaln_proj.linear.weight"] = weight
        weights["transformer_blocks.0.adaln_proj.linear.bias"] = bias
        model = oracle.NumpyOracle(spec, weights)
        temb = np.zeros((2, 4))
        blocks = model.adaln("transformer_blocks.0.adaln_proj", temb)
        for modality in range(3):
            row = modality  # pair 0 -> modality rows 0..2
            for slot, name in enumerate(("shift_msa", "scale_msa", "gate_msa",
                                         "shift_mlp", "scale_mlp", "gate_mlp")):
                np.testing.assert_allclose(
                    blocks[name][row], np.full(hidden, float(modality * 100 + slot))
                )
        self.assertEqual(oracle.NumpyOracle.adaln_indices(
            np.array([0, 1]), np.array([2, 0])).tolist(), [2, 3])

    def test_oracle_refiner_is_rms_then_residual_identity_when_weights_are_zero(self):
        """Zero attention/FF weights: the refiner must reduce to its final RMSNorm."""
        cfg = exec_module.tiny_config()
        spec = oracle.OracleSpec.from_exec_config(cfg)
        spec.num_refiner_layers = 1
        hidden, ffn = spec.hidden_size, spec.ffn_dim
        weights = {
            "token_refiner.refiner_blocks.0.norm1.weight": np.ones(hidden),
            "token_refiner.refiner_blocks.0.norm2.weight": np.ones(hidden),
            "token_refiner.refiner_blocks.0.attn.to_q.weight": np.zeros((spec.inner_dim, hidden)),
            "token_refiner.refiner_blocks.0.attn.to_k.weight": np.zeros((spec.inner_dim, hidden)),
            "token_refiner.refiner_blocks.0.attn.to_v.weight": np.zeros((spec.inner_dim, hidden)),
            "token_refiner.refiner_blocks.0.attn.to_out.0.weight": np.zeros((hidden, spec.inner_dim)),
            "token_refiner.refiner_blocks.0.attn.norm_q.weight": np.ones(spec.attention_head_dim),
            "token_refiner.refiner_blocks.0.attn.norm_k.weight": np.ones(spec.attention_head_dim),
            "token_refiner.refiner_blocks.0.ff.net.0.proj.weight": np.zeros((2 * ffn, hidden)),
            "token_refiner.refiner_blocks.0.ff.net.2.weight": np.zeros((hidden, ffn)),
            "token_refiner.final_norm.weight": np.ones(hidden),
        }
        model = oracle.NumpyOracle(spec, weights)
        text = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                         [0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5]])
        out = model.refiner(text)
        rms = np.sqrt(np.mean(text.astype(np.float64) ** 2, axis=-1, keepdims=True) + spec.final_norm_eps)
        np.testing.assert_allclose(out, text / rms, atol=1e-7)

    def test_oracle_matches_executor_end_to_end(self):
        reference = self.executor.forward(**self.batch)
        got = self.oracle.forward(**oracle.kwargs_from_exec_batch(self.batch))
        np.testing.assert_allclose(np.asarray(got[0]), np.asarray(reference.video), atol=1e-6)
        np.testing.assert_allclose(np.asarray(got[1]), np.asarray(reference.audio), atol=1e-6)

    def test_oracle_is_deterministic(self):
        first = self.oracle.forward(**oracle.kwargs_from_exec_batch(self.batch))
        second = self.oracle.forward(**oracle.kwargs_from_exec_batch(self.batch))
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])


@unittest.skipUnless(ht.torch_available(), ht.TORCH_MISSING_REASON)
class TorchModelTests(unittest.TestCase):
    """Runs only where torch is installed (the staging host); skipped on this Mac."""

    @classmethod
    def setUpClass(cls):
        cls.torch = ht.require_torch()
        cls.mm = ht.load_model_module()
        cls.spec = cls.mm.mini_spec()
        cls.model = cls.mm.build_model(cls.spec, attention_backend_name="math", device="cpu")
        cls.mm.random_init_(cls.model)
        cls.batch = cls.mm.mini_batch(6)
        with cls.torch.no_grad():
            cls.video, cls.audio = cls.model(**cls.batch)

    def test_state_dict_keys_are_the_release_keys(self):
        own = set(self.model.state_dict())
        self.assertIn("time_embedder.linear_1.weight", own)
        self.assertIn("endpoint_time_embedder.linear_2.weight", own)
        self.assertIn("transformer_blocks.0.attn.to_out.0.weight", own)
        self.assertIn("transformer_blocks.0.adaln_proj.linear.weight", own)
        self.assertIn("audio_proj_out.weight", own)
        self.assertFalse(any(name.startswith("conditioning.") for name in own))

    def test_strict_loader_roundtrip_and_key_diff(self):
        state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        fresh = self.mm.build_model(self.spec, attention_backend_name="math", device="cpu")
        ht.load_state_dict_strict(fresh, state)
        with self.torch.no_grad():
            again = fresh(**self.batch)
        self.assertTrue(self.torch.allclose(again[0], self.video, atol=1e-6))
        broken = dict(state)
        broken.pop(next(iter(broken)))
        broken["not_a_release_key.weight"] = state[next(iter(state))]
        with self.assertRaises(RuntimeError) as ctx:
            ht.load_state_dict_strict(fresh, broken)
        self.assertIn("missing=", str(ctx.exception))
        self.assertIn("unexpected=", str(ctx.exception))

    def test_pair_index_guard(self):
        bad = dict(self.batch)
        bad["timestep_indices"] = self.torch.full_like(self.batch["timestep_indices"], 99)
        with self.assertRaises(ValueError):
            self.model(**bad)

    def test_rank2_and_rank3_inputs_agree(self):
        batched = {k: (v.unsqueeze(0) if k in ("hidden_states", "audio_hidden_states",
                                               "encoder_hidden_states") else v)
                   for k, v in self.batch.items()}
        with self.torch.no_grad():
            flat_video, flat_audio = self.model(**self.batch)
            batched_video, batched_audio = self.model(**batched)
        self.assertEqual(tuple(flat_video.shape), (2, self.spec.video_patch_dim))
        self.assertEqual(tuple(batched_video.shape), (1, 2, self.spec.video_patch_dim))
        self.assertTrue(self.torch.allclose(flat_video, batched_video[0], atol=1e-6))
        self.assertTrue(self.torch.allclose(flat_audio, batched_audio[0], atol=1e-6))

    def test_factoring_attn_to_out_in_a_modulelist(self):
        """``attn.to_out.0`` is an nn.ModuleList entry; the swap must index, not getattr."""
        import dataclasses

        spec = dataclasses.replace(
            self.spec, lowrank_ranks=self.spec.lowrank_ranks + (
                ("transformer_blocks.0.attn.to_out.0", 2),
            )
        )
        model = self.mm.build_model(spec, attention_backend_name="math", device="cpu")
        self.mm.random_init_(model, seed=5)
        self.assertIsInstance(model.transformer_blocks[0].attn.to_out[0],
                              self.mm.LowRankLinear)
        with self.torch.no_grad():
            video, audio = model(**self.batch)
        self.assertTrue(self.torch.isfinite(video).all())
        self.assertTrue(self.torch.isfinite(audio).all())

    def test_refiner_matches_numpy_oracle(self):
        """Direct scalar/refiner parity: same weights, same text, Torch vs NumPy."""
        state = {k: v.detach().cpu().numpy().astype(np.float64)
                 for k, v in self.model.state_dict().items()}
        spec = oracle.OracleSpec.from_object(self.spec)
        oracle_model = oracle.NumpyOracle(spec, state)
        text = self.batch["encoder_hidden_states"]
        with self.torch.no_grad():
            projected = self.model.context_embedder(text.to(self.model.context_embedder.weight.dtype))
            torch_refined = self.model.token_refiner(projected.unsqueeze(0)).squeeze(0)
        # Compare from an independently projected reference, not the Torch projection.
        projected_ref = text.numpy().astype(np.float64) @ state["context_embedder.weight"].T
        if "context_embedder.bias" in state:
            projected_ref += state["context_embedder.bias"]
        np.testing.assert_allclose(torch_refined.numpy(),
                                   oracle_model.refiner(projected_ref), atol=2e-5)

    def test_heads_shapes_and_finiteness(self):
        self.assertEqual(tuple(self.video.shape), (2, self.spec.video_patch_dim))
        self.assertEqual(tuple(self.audio.shape), (1, self.spec.audio_in_channels))
        self.assertTrue(self.torch.isfinite(self.video).all())
        self.assertTrue(self.torch.isfinite(self.audio).all())

    def test_endpoint_is_required(self):
        with self.assertRaises(ValueError):
            self.model(**{**self.batch, "endpoint_timestep": None})

    def test_deterministic_in_eval(self):
        with self.torch.no_grad():
            again_video, again_audio = self.model(**self.batch)
        self.assertTrue(self.torch.equal(self.video, again_video))
        self.assertTrue(self.torch.equal(self.audio, again_audio))

    def test_factored_equals_dense_and_padding_is_exact(self):
        for module in self.model.modules():
            if isinstance(module, self.mm.LowRankLinear):
                self.assertEqual(module.rank % 64, 0)
                probe = self.torch.randn(2, module.in_features)
                with self.torch.no_grad():
                    via_factor = module(probe)
                self.assertTrue(self.torch.allclose(
                    via_factor, probe @ module.dense_weight().T, atol=1e-6
                ))

    def test_dropped_blocks_have_no_parameters(self):
        for index in self.spec.dropped_blocks:
            block = self.model.transformer_blocks[index]
            self.assertIsInstance(block, self.mm.DroppedBlock)
            self.assertEqual(len(list(block.parameters())), 0)

    def test_no_cpu_weight_offload(self):
        report = self.model.assert_resident("cpu")
        self.assertFalse(report["cpu_weight_offload"])
        self.assertGreater(report["weight_bytes"], 0)
        self.assertNotIn("weight_gib", {})

    def test_attention_backend_is_injected_and_required(self):
        with self.assertRaises(ht.AttentionBackendError):
            self.mm.build_model(self.spec, device="cpu")
        with self.assertRaises(ht.AttentionBackendError):
            self.mm.build_model(self.spec, attention_backend_name="sdpa", device="cpu")

    def test_chunked_ff_is_exact(self):
        model = self.mm.build_model(self.spec, attention_backend_name="math", device="cpu",
                                    ff_chunk_tokens=2)
        self.mm.random_init_(model, seed=7)
        baseline = self.mm.build_model(self.spec, attention_backend_name="math", device="cpu",
                                       ff_chunk_tokens=0)
        baseline.load_state_dict(model.state_dict())
        with self.torch.no_grad():
            chunked = model(**self.batch)
            plain = baseline(**self.batch)
        self.assertTrue(self.torch.allclose(chunked[0], plain[0], atol=1e-6))
        self.assertTrue(self.torch.allclose(chunked[1], plain[1], atol=1e-6))

    def test_backward_runs(self):
        model = self.mm.build_model(self.spec, attention_backend_name="math", device="cpu",
                                    ff_chunk_tokens=0)
        self.mm.random_init_(model, seed=11)
        video, audio = model(**self.batch)
        loss = video.float().pow(2).mean() + audio.float().pow(2).mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(self.torch.isfinite(g).all() for g in grads))

    def test_torch_matches_numpy_oracle(self):
        clock = ht.SplitClock.pinned(6)
        self.assertEqual(clock.evaluations, 6)
        state = {k: v.detach().cpu().numpy().astype(np.float64)
                 for k, v in self.model.state_dict().items()}
        spec = oracle.OracleSpec.from_object(self.spec)
        oracle_model = oracle.NumpyOracle(spec, state)
        got_video, got_audio = oracle_model.forward(
            hidden_states=self.batch["hidden_states"].numpy(),
            audio_hidden_states=self.batch["audio_hidden_states"].numpy(),
            encoder_hidden_states=self.batch["encoder_hidden_states"].numpy(),
            timestep=self.batch["timestep"].numpy(),
            endpoint_timestep=self.batch["endpoint_timestep"].numpy(),
            timestep_indices=self.batch["timestep_indices"].numpy(),
            token_tags=self.batch["token_tags"].numpy(),
            position_ids=self.batch["position_ids"].numpy(),
            video_indices=self.batch["video_indices"].numpy(),
            audio_indices=self.batch["audio_indices"].numpy(),
            text_indices=self.batch["text_indices"].numpy(),
        )
        np.testing.assert_allclose(got_video, self.video.numpy(), atol=2e-5)
        np.testing.assert_allclose(got_audio, self.audio.numpy(), atol=2e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)