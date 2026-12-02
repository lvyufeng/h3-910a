#!/usr/bin/env python3
"""CPU tests for the two-rank 910A canary (NumPy and optional CPU Torch; no NPU/HCCL).

    /Users/lvyufeng/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/bin/python3 \
        -m unittest -v test_hyperflow_tp_npu_canary.py

Covered here (everything that can be proven without a device):
* projection selection against the real TP2 plan, including drift refusal;
* environment / shard / pin / header / budget guards (fail-closed exit codes);
* the exact shared algorithm on NumPy ops: replica control, split-input, and the Q low-rank
  with down=row / up=column and rank-64 zero padding;
* the metric decomposition that keeps dtype, padding and reduction/tiling differences separate
  (the report never collapses them into one tolerance);
* CLI ``--self-check`` on synthetic real-shaped weights, determinism, and JSON output.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

import hyperflow_tp_npu_canary as canary
from hyperflow_tp import COLWISE, REPLICATE, ROWWISE, ROWWISE_SPLIT_INPUT, build_plan
from run_real_forward import sha256_file

try:
    import torch
except ImportError:
    torch = None


def tiny_execution(ops=None):
    """Dyadic fixture: the dense/shard/padded FP16 outputs are exactly equal."""
    selection = {
        "projections": {
            "replica_control": [{"name": "r.w", "global_shape": [4, 4]},
                                {"name": "r.b", "global_shape": [4]}],
            "split_input": [{"name": "s.w", "global_shape": [4, 4]},
                            {"name": "s.b", "global_shape": [4]}],
            "lowrank_q": [{"name": "d.w", "global_shape": [2, 4]},
                          {"name": "u.w", "global_shape": [4, 2]}],
        }, "padded_rank": 64, "checkpoint_rank": 2, "padding_rows": 62,
    }
    weights = {
        "r.w": np.eye(4, dtype=np.float16), "r.b": np.zeros(4, dtype=np.float16),
        "s.w": np.eye(4, dtype=np.float16), "s.b": np.array([0, 1, 2, 3], dtype=np.float16),
        "d.w": np.array([[0, .5, 0, .5], [0, 1, 0, -1]], dtype=np.float16),
        "u.w": np.array([[0, 0], [1, 0], [0, 1], [.5, .5]], dtype=np.float16),
    }
    x = np.array([[0, 1, 2, 3], [0, 2, 3, 4]], dtype=np.float16)
    operands = {key: x.copy() for key in selection["projections"]}
    ops = canary.NumpyOps() if ops is None else ops
    execution = canary.execute_paths(ops, selection, operands, weights)
    references = canary.reference_arrays(selection, weights, operands)
    return ops, selection, execution, references


def tiny_evidence(ops, selection, execution, references):
    paths = canary.path_metrics(selection, execution, references, ops, tokens=2, compute_dtype="float16")
    cross = canary.cross_rank_checks(ops, execution, 2)
    reconstruction = canary.reconstruction_checks(ops, selection, execution)
    return {"paths": paths, "cross_rank": cross, "reconstruction": reconstruction}


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = build_plan(2)
        cls.selection = canary.select_projection(cls.plan)

    def test_three_paths_are_selected_with_expected_policies(self):
        projection = self.selection["projections"]
        self.assertEqual(set(projection), {"replica_control", "split_input", "lowrank_q"})
        self.assertEqual(projection["replica_control"][0]["policy"], REPLICATE)
        self.assertEqual(projection["split_input"][0]["policy"], ROWWISE_SPLIT_INPUT)
        self.assertEqual(projection["lowrank_q"][0]["policy"], ROWWISE)
        self.assertEqual(projection["lowrank_q"][1]["policy"], COLWISE)

    def test_lowrank_geometry_and_rank64_padding(self):
        self.assertEqual(self.selection["checkpoint_rank"], 743)
        self.assertEqual(self.selection["padded_rank"], 768)
        self.assertEqual(self.selection["padding_rows"], 25)
        down = self.selection["projections"]["lowrank_q"][0]
        up = self.selection["projections"]["lowrank_q"][1]
        self.assertEqual(down["global_shape"], [743, 5376])
        self.assertEqual(down["runtime_local_shape"], [768, 2688])
        self.assertEqual(up["global_shape"], [7168, 743])
        self.assertEqual(up["runtime_local_shape"], [3584, 768])
        self.assertEqual(down["runtime_global_shape"], [768, 5376])
        self.assertEqual(up["runtime_global_shape"], [7168, 768])

    def test_split_input_is_halved_on_time_embed_dim(self):
        weight = self.selection["projections"]["split_input"][0]
        self.assertEqual(weight["global_shape"], [96768, 16])
        self.assertEqual(weight["local_shape"], [96768, 8])
        self.assertIn("bias", self.selection["projections"]["split_input"][1]["name"])

    def test_plan_drift_is_refused(self):
        drifted = []
        for entry in self.plan.entries:
            if entry.name == "transformer_blocks.1.attn.to_q.down.weight":
                entry = dataclasses.replace(entry, policy=COLWISE)
            drifted.append(entry)
        fake_plan = mock.Mock(entries=tuple(drifted))
        with self.assertRaises(canary.CanaryError) as ctx:
            canary.select_projection(fake_plan)
        self.assertEqual(ctx.exception.code, canary.EXIT_WEIGHTS)
        self.assertIn("expectation", str(ctx.exception))

    def test_missing_tensor_is_refused(self):
        fake_plan = mock.Mock(entries=tuple(
            entry for entry in self.plan.entries
            if entry.name != "context_embedder.weight"))
        with self.assertRaises(canary.CanaryError) as ctx:
            canary.select_projection(fake_plan)
        self.assertEqual(ctx.exception.code, canary.EXIT_WEIGHTS)


class WiringRegressionTests(unittest.TestCase):
    """Regression for the first device CANN failure: one x for three different projections."""

    @classmethod
    def setUpClass(cls):
        cls.selection = canary.select_projection(build_plan(2))

    def test_operands_match_each_projection_in_features(self):
        operands = canary.build_operands(
            self.selection, 8, lambda shape: np.zeros(shape, dtype=np.float32))
        self.assertEqual(operands["replica_control"].shape, (8, 5120))
        self.assertEqual(operands["split_input"].shape, (8, 16))
        self.assertEqual(operands["lowrank_q"].shape, (8, 5376))
        guard = canary.operand_shape_guard(self.selection, operands)
        self.assertTrue(all(item["ok"] for item in guard.values()), guard)
        self.assertEqual(guard["split_input"]["in_features"], 16)
        self.assertEqual(guard["lowrank_q"]["in_features"], 5376)
        self.assertEqual(guard["replica_control"]["in_features"], 5120)

    def test_the_old_shared_operand_would_fail_the_guard(self):
        # exactly the device bug: a (tokens, 5120) replica tensor reused everywhere
        shared = np.zeros((8, 5120), dtype=np.float32)
        broken = {"replica_control": shared, "split_input": shared, "lowrank_q": shared}
        guard = canary.operand_shape_guard(self.selection, broken)
        self.assertTrue(guard["replica_control"]["ok"])
        self.assertFalse(guard["split_input"]["ok"])
        self.assertFalse(guard["lowrank_q"]["ok"])

    def test_reference_arrays_use_their_own_operand(self):
        selection = self.selection
        operands = canary.build_operands(
            selection, 3, lambda shape: np.ones(shape, dtype=np.float64))
        stored = {}
        for tensors in selection["projections"].values():
            for tensor in tensors:
                stored[tensor["name"]] = np.ones(tuple(tensor["global_shape"]),
                                                 dtype=np.float64)
        references = canary.reference_arrays(selection, stored, operands)
        self.assertEqual(set(references), {"replica_control", "split_input", "lowrank_q"})
        self.assertEqual(references["replica_control"].shape, (3, 5376))
        self.assertEqual(references["split_input"].shape, (3, 96768))
        self.assertEqual(references["lowrank_q"].shape, (3, 7168))

    def test_execute_paths_runs_all_three_and_counts_collectives(self):
        # small identically-shaped projections so the wiring (not the size) is under test
        selection = {
            "projections": {
                "replica_control": [
                    {"name": "r.weight", "global_shape": [10, 8]},
                    {"name": "r.bias", "global_shape": [10]}],
                "split_input": [
                    {"name": "s.weight", "global_shape": [10, 8]},
                    {"name": "s.bias", "global_shape": [10]}],
                "lowrank_q": [
                    {"name": "d.weight", "global_shape": [6, 8]},
                    {"name": "u.weight", "global_shape": [10, 6]}],
            },
            "padded_rank": 64, "checkpoint_rank": 6, "padding_rows": 58,
        }
        rng = np.random.default_rng(5)
        weights = {
            "r.weight": rng.normal(size=(10, 8)), "r.bias": rng.normal(size=(10,)),
            "s.weight": rng.normal(size=(10, 8)), "s.bias": rng.normal(size=(10,)),
            "d.weight": rng.normal(size=(6, 8)), "u.weight": rng.normal(size=(10, 6)),
        }
        operands = canary.build_operands(
            selection, 2, lambda shape: rng.normal(size=shape))
        ops = canary.NumpyOps()
        execution = canary.execute_paths(ops, selection, operands, weights)
        self.assertEqual(set(execution["outputs"]),
                         {"replica_control", "split_input", "lowrank_q"})
        self.assertEqual(execution["collectives"]["replica_control"]["actual"],
                         {"all_gather": 1})
        nonzero_split = {key: value for key, value in
                         execution["collectives"]["split_input"]["actual"].items() if value}
        nonzero_lowrank = {key: value for key, value in
                           execution["collectives"]["lowrank_q"]["actual"].items() if value}
        self.assertEqual(nonzero_split, {"all_reduce": 1})
        self.assertEqual(nonzero_lowrank, {"all_reduce": 1, "all_gather": 1})
        for path in execution["outputs"]:
            self.assertTrue(execution["collectives"][path]["ok"])

    def test_gating_runs_after_all_paths_and_reports_failure(self):
        ops, selection, execution, references = tiny_execution()
        execution["replica_gathered"][2, 1] += 1
        evidence = tiny_evidence(ops, selection, execution, references)
        gates = canary.evaluate_gates(**evidence, strict_device=True)
        self.assertFalse(gates["passed"])
        self.assertFalse(gates["tolerance_authorized"])
        self.assertEqual(gates["paths_evaluated"], ["lowrank_q", "replica_control", "split_input"])
        failure, = gates["failures"]
        self.assertEqual(failure["guard"], "replica_cross_rank_identical")
        self.assertEqual(failure["detail"]["comparison"]["max_abs"], 1.0)

    def test_reconstruction_failure_is_a_gate_not_an_early_abort(self):
        evidence = tiny_evidence(*tiny_execution())
        evidence["reconstruction"]["down_reconstructed_exact"] = False
        gates = canary.evaluate_gates(**evidence, strict_device=True)
        self.assertFalse(gates["passed"])
        self.assertEqual([f["guard"] for f in gates["failures"]], ["reconstruction.down_reconstructed_exact"])

    def test_self_check_uses_the_shared_wiring(self):
        real_operands = canary.build_operands
        real_execute = canary.execute_paths
        real_reference = canary.reference_arrays
        real_gates = canary.evaluate_gates
        calls = {"operands": 0, "execute": 0, "reference": 0, "gates": 0}

        def spy(name, function):
            def wrapped(*args, **kwargs):
                calls[name] += 1
                return function(*args, **kwargs)
            return wrapped

        with mock.patch.object(canary, "build_operands", spy("operands", real_operands)), \
                mock.patch.object(canary, "execute_paths", spy("execute", real_execute)), \
                mock.patch.object(canary, "reference_arrays", spy("reference", real_reference)), \
                mock.patch.object(canary, "evaluate_gates", spy("gates", real_gates)):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = canary.main(["--self-check", "--tokens", "2"])
        self.assertEqual(code, 0)
        self.assertEqual(calls, {"operands": 1, "execute": 1, "reference": 1, "gates": 1})


class EnvironmentTests(unittest.TestCase):
    def test_valid_environment(self):
        with mock.patch.dict(os.environ, {"MASTER_ADDR": "127.0.0.1",
                                          "MASTER_PORT": "29501"}):
            report = canary.validate_environment(world_size=2, rank=1, backend="hccl",
                                                 self_check=False)
        self.assertEqual(report["world_size"], 2)
        self.assertEqual(report["master"], "127.0.0.1:29501")

    def test_wrong_world_size_rank_or_backend_is_refused(self):
        with mock.patch.dict(os.environ, {"MASTER_ADDR": "127.0.0.1",
                                          "MASTER_PORT": "29501"}):
            for kwargs in ({"world_size": 1}, {"world_size": 2, "rank": 3},
                           {"world_size": 2, "backend": "gloo"}):
                arguments = {"world_size": 2, "rank": 0, "backend": "hccl",
                             "self_check": False}
                arguments.update(kwargs)
                with self.assertRaises(canary.CanaryError) as ctx:
                    canary.validate_environment(**arguments)
                self.assertEqual(ctx.exception.code, canary.EXIT_ARGS)

    def test_missing_rendezvous_env_is_refused(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MASTER_ADDR", None)
            with self.assertRaises(canary.CanaryError) as ctx:
                canary.validate_environment(world_size=2, rank=0, backend="hccl",
                                            self_check=False)
            self.assertEqual(ctx.exception.code, canary.EXIT_ARGS)


class GuardTests(unittest.TestCase):
    SELECTED = [
        "transformer_blocks.1.attn.to_q.down.weight",
        "transformer_blocks.1.attn.to_q.up.weight",
        "context_embedder.weight",
        "context_embedder.bias",
        "transformer_blocks.0.adaln_proj.linear.weight",
        "transformer_blocks.0.adaln_proj.linear.bias",
    ]

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="canary_", dir=os.path.dirname(__file__))
        self.partition = os.path.join(self.root, "fl2va_bf16")
        os.makedirs(self.partition)
        shards = ["shard-0001.safetensors", "shard-0002.safetensors"]
        for index, shard in enumerate(shards):
            with open(os.path.join(self.partition, shard), "wb") as handle:
                handle.write(f"payload-{index}".encode())
        weight_map = {name: shards[index % 2]
                      for index, name in enumerate(self.SELECTED)}
        with open(os.path.join(self.partition, canary.INDEX_NAME), "w",
                  encoding="utf-8") as handle:
            json.dump({"weight_map": weight_map}, handle)
        with open(os.path.join(self.partition, "config.json"), "w",
                  encoding="utf-8") as handle:
            json.dump({"hidden_size": 5376}, handle)
        self.checkpoint = canary.locate_checkpoint(self.root)
        self.pins = {name: sha256_file(os.path.join(self.partition, name))
                     for name in shards + ["config.json", canary.INDEX_NAME]}
        self.needed = canary.resolve_needed_shards(self.checkpoint, self.SELECTED)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_shard_resolution_and_pin_verification(self):
        self.assertEqual(len(self.needed["shards"]), 2)
        report = canary.verify_touched_files(self.checkpoint, self.needed, self.pins)
        self.assertTrue(report["ok"])
        self.assertEqual(report["verified_files"], 4)  # 2 shards + config + index
        self.assertGreater(report["verified_bytes"], 0)

    def test_wrong_pin_hash_is_fatal(self):
        pins = dict(self.pins)
        first = os.path.basename(self.needed["paths"][0])
        pins[first] = "0" * 64
        with self.assertRaises(canary.CanaryError) as ctx:
            canary.verify_touched_files(self.checkpoint, self.needed, pins)
        self.assertEqual(ctx.exception.code, canary.EXIT_WEIGHTS)

    def test_quick_pin_mode_skips_shard_hashes_explicitly(self):
        quick_pins = {name: value for name, value in self.pins.items()
                      if name in ("config.json", canary.INDEX_NAME)}
        report = canary.verify_touched_files(self.checkpoint, self.needed, quick_pins,
                                             verify_shards=False)
        self.assertTrue(report["ok"])
        self.assertFalse(report["shard_hashes_verified"])
        self.assertEqual(len(report["shard_hashes_skipped"]), 2)

    def test_missing_pin_entry_requires_pins(self):
        pins = {name: value for name, value in self.pins.items()
                if name != os.path.basename(self.needed["paths"][0])}
        with self.assertRaises(canary.CanaryError) as ctx:
            canary.verify_touched_files(self.checkpoint, self.needed, pins,
                                        require_pins=True)
        self.assertEqual(ctx.exception.code, canary.EXIT_WEIGHTS)

    def test_unknown_tensor_cannot_be_resolved(self):
        with self.assertRaises(canary.CanaryError) as ctx:
            canary.resolve_needed_shards(self.checkpoint, ["not.a.real.tensor"])
        self.assertEqual(ctx.exception.code, canary.EXIT_WEIGHTS)

    def test_header_guard(self):
        plan = build_plan(2)
        selection = canary.select_projection(plan)
        observed = {}
        for tensors in selection["projections"].values():
            for tensor in tensors:
                observed[tensor["name"]] = {"shape": list(tensor["global_shape"]),
                                            "dtype": "BF16"}
        report = canary.check_headers(selection, observed)
        self.assertTrue(report["ok"])
        self.assertEqual(report["stored_dtype_histogram"], {"BF16": len(observed)})
        del observed["transformer_blocks.1.attn.to_q.down.weight"]
        with self.assertRaises(canary.CanaryError) as ctx:
            canary.check_headers(selection, observed)
        self.assertEqual(ctx.exception.code, canary.EXIT_WEIGHTS)

    def test_budget_guard(self):
        estimate = {"total_mib": 200, "total_bytes": 200 * 1024 * 1024,
                    "per_path_bytes": {}}
        self.assertTrue(canary.check_budget(estimate, 4096, budget_mib=1024)["fits_device"])
        with self.assertRaises(canary.CanaryError) as ctx:
            canary.check_budget(estimate, 100, budget_mib=1024)
        self.assertEqual(ctx.exception.code, canary.EXIT_BUDGET)
        with self.assertRaises(canary.CanaryError):
            canary.check_budget(estimate, 4096, budget_mib=100)


class AlgorithmTests(unittest.TestCase):
    """The exact shared algorithms, on small tensors, via NumpyOps."""

    def setUp(self):
        self.ops = canary.NumpyOps()
        rng = np.random.default_rng(11)
        self.x = rng.normal(0.0, 0.1, size=(3, 8))
        self.w = rng.normal(0.0, 0.2, size=(12, 8))
        self.down = rng.normal(0.0, 0.2, size=(6, 8))
        self.up = rng.normal(0.0, 0.2, size=(10, 6))

    def test_replica_control_is_dense(self):
        y, calls = canary.run_replica(self.ops, self.x, self.w, None)
        np.testing.assert_allclose(y, self.x @ self.w.T, atol=1e-12)
        self.assertEqual(calls["expected_calls"], {"all_reduce": 0, "all_gather": 0})
        twin = self.ops.replicate_parallel(y)
        np.testing.assert_array_equal(twin[: len(y)], twin[len(y):])

    def test_split_input_algebra_and_one_all_reduce(self):
        y, calls = canary.run_split_input(self.ops, self.x, self.w, None)
        np.testing.assert_allclose(y, self.x @ self.w.T, atol=1e-12)
        self.assertEqual(calls["expected_calls"], {"all_reduce": 1, "all_gather": 0})
        self.assertEqual(self.ops.calls.get("all_reduce"), 1)

    def test_lowrank_algebra_with_exact_rank64_weight_padding(self):
        y, down_padded, up_padded, calls = canary.run_lowrank(
            self.ops, self.x, self.down, self.up, padded_rank=64)
        dense = (self.x @ self.down.T) @ self.up.T
        np.testing.assert_allclose(y, dense, atol=1e-11)
        self.assertEqual(down_padded.shape, (64, 8))
        self.assertEqual(up_padded.shape, (10, 64))
        np.testing.assert_array_equal(down_padded[6:], np.zeros((58, 8)))
        np.testing.assert_array_equal(up_padded[:, 6:], np.zeros((10, 58)))
        np.testing.assert_array_equal(down_padded[:6], self.down)
        np.testing.assert_array_equal(up_padded[:, :6], self.up)
        self.assertEqual(calls["expected_calls"], {"all_reduce": 1, "all_gather": 1})

    def test_lowrank_collectives_are_rank_aware(self):
        # rank 0 contributes its own partial; the summed result equals the dense algebra
        ops = canary.NumpyOps()
        result, _, _, _ = canary.run_lowrank(ops, self.x, self.down, self.up, 64)
        self.assertEqual(ops.calls["all_reduce"], 1)
        self.assertEqual(ops.calls["all_gather"], 1)
        self.assertGreater(ops.bytes["all_reduce"], 0)


class MetricTests(unittest.TestCase):
    def test_compare_reports_first_divergence(self):
        reference = np.array([1.0, 2.0, 3.0, 4.0])
        candidate = np.array([1.0, 2.0, 3.5, 4.25])
        report = canary.compare(reference, candidate)
        self.assertEqual(report["differing_elements"], 2)
        self.assertEqual(report["first_index"], 2)
        self.assertAlmostEqual(report["max_abs"], 0.5)
        self.assertFalse(report["identical"])
        self.assertTrue(canary.compare(reference, reference)["identical"])
        self.assertIn("shape_mismatch", canary.compare(reference, reference[:2]))

    def test_metrics_keep_dtype_padding_and_reduction_distinct(self):
        reference = np.zeros((2, 3))
        tp1 = np.full((2, 3), 1e-4)
        dense_padded = tp1.copy()
        tp2 = tp1 + 1e-5
        metrics = canary.metrics_for_path(
            ops=canary.NumpyOps(), reference_fp64=reference, tp1_dense=tp1, tp1_repeat=tp1.copy(),
            tp2_sharded=tp2, dense_padded=dense_padded)
        self.assertIn("tp0_fp64_cpu_reference", metrics)
        self.assertEqual(metrics["dtype_error"]["max_abs"], 1e-4)
        self.assertEqual(metrics["padding_error"]["max_abs"], 0.0)
        self.assertAlmostEqual(metrics["reduction_or_tiling_error"]["max_abs"], 1e-5)
        self.assertAlmostEqual(metrics["total_error"]["max_abs"], 1.1e-4)

    def test_expected_call_report_flags_mismatch(self):
        report = canary.expected_call_report({"all_reduce": 1}, {"all_reduce": 2})
        self.assertFalse(report["ok"])
        self.assertIn("all_reduce", report["mismatch"])
        self.assertTrue(canary.expected_call_report(
            {"all_reduce": 2}, {"all_reduce": 2})["ok"])


class StrictReceiptTests(unittest.TestCase):
    def assert_verdict(self, evidence, guards):
        gates = canary.evaluate_gates(**evidence, strict_device=True)
        self.assertEqual(gates["passed"], not guards)
        self.assertEqual(set(gates["paths_evaluated"]), set(canary.PROJECTION_POLICIES))
        self.assertEqual({f["guard"] for f in gates["failures"]}, set(guards))
        json.dumps(gates, allow_nan=False)

    def test_clean_all_paths_even_if_stored_fp64_is_different(self):
        ops, selection, execution, refs = tiny_execution()
        refs = {key: ref + np.float64(.000001) for key, ref in refs.items()}
        evidence = tiny_evidence(ops, selection, execution, refs)
        for path in evidence["paths"].values():
            self.assertFalse(path["dtype_error"]["identical"])
            self.assertTrue(path["tp1_repeat"]["identical"])
            self.assertTrue(path["reduction_or_tiling_error"]["identical"])
            self.assertTrue(path["collectives"]["ok"])
        self.assert_verdict(evidence, [])

    def test_tp1_repeat_signed_zero_fails_every_path_then_restores(self):
        ops, selection, execution, refs = tiny_execution()
        execution["tp1_repeat"] = {key: t.copy() for key, t in execution["tp1_repeat"].items()}
        for array in execution["tp1_repeat"].values():
            self.assertEqual(array[0, 0].view(np.uint16), 0)
            array[0, 0] = np.float16(-0.)
        evidence = tiny_evidence(ops, selection, execution, refs)
        self.assert_verdict(evidence, [f"{key}.tp1_repeat.words" for key in selection["projections"]])
        for path in evidence["paths"].values():
            delta = path["tp1_repeat"]
            self.assertEqual((delta["differing_elements"], delta["differing_words"], delta["first_word_index"]), (0, 1, 0))
            self.assertEqual(delta["max_abs"], 0.)
        for array in execution["tp1_repeat"].values():
            array[0, 0] = np.float16(0.)
        self.assert_verdict(tiny_evidence(ops, selection, execution, refs), [])

    def test_finite_ulp_changes_in_split_and_reduction_no_longer_pass(self):
        ops, selection, execution, refs = tiny_execution()
        for key in ("split_input", "lowrank_q"):
            arr = execution["outputs"][key]
            arr[0, 1] = np.nextafter(arr[0, 1], np.float16(np.inf))
        evidence = tiny_evidence(ops, selection, execution, refs)
        self.assert_verdict(evidence, ["split_input.reduction_or_tiling_error.words", "lowrank_q.reduction_or_tiling_error.words"])
        self.assertTrue(evidence["paths"]["lowrank_q"]["padding_error"]["identical"])
        for key in ("split_input", "lowrank_q"):
            self.assertEqual(evidence["paths"][key]["reduction_or_tiling_error"]["differing_words"], 1)

    def test_pad_only_error_cannot_hide_in_tp2_vs_padded_match(self):
        ops, selection, execution, refs = tiny_execution()
        for array in (execution["dense_padded"], execution["outputs"]["lowrank_q"]):
            array[0, 0] = np.float16(-0.)
        evidence = tiny_evidence(ops, selection, execution, refs)
        self.assert_verdict(evidence, ["lowrank_q.padding_error.words"])
        self.assertTrue(evidence["paths"]["lowrank_q"]["reduction_or_tiling_error"]["identical"])

    def test_nonfinite_outputs_fail_even_when_raw_words_match(self):
        ops, selection, execution, refs = tiny_execution()
        for lane in (execution["tp1"], execution["tp1_repeat"], execution["outputs"]):
            for key, array in lane.items():
                array[:] = np.inf if key == "split_input" else np.nan
        execution["dense_padded"][:] = np.nan
        execution["replica_gathered"][:] = np.nan
        evidence = tiny_evidence(ops, selection, execution, refs)
        guards = [f"{key}.{lane}.finite" for key in selection["projections"]
                  for lane in (("tp1_repeat",) if key == "replica_control" else
                               ("tp1_repeat", "reduction_or_tiling_error"))]
        self.assert_verdict(evidence, [*guards, "lowrank_q.padding_error.finite", "replica_cross_rank_identical"])
        for path in evidence["paths"].values():
            metric = path["tp1_repeat"]
            self.assertTrue(metric["words_identical"])
            self.assertFalse(metric["identical"])
            self.assertIsNone(metric["max_abs"])
        json.dumps(evidence, allow_nan=False)

    def test_finite_stored_reference_does_not_hide_wrong_shape_or_dtype(self):
        ops, selection, execution, refs = tiny_execution()
        execution["outputs"]["split_input"] = execution["outputs"]["split_input"][:, :-1]
        execution["tp1_repeat"]["lowrank_q"] = execution["tp1_repeat"]["lowrank_q"].astype(np.float32)
        evidence = tiny_evidence(ops, selection, execution, refs)
        self.assert_verdict(evidence, ["split_input.output_contract", "split_input.reduction_or_tiling_error.finite",
            "split_input.reduction_or_tiling_error.comparable", "split_input.reduction_or_tiling_error.words",
            "lowrank_q.output_contract", "lowrank_q.tp1_repeat.comparable", "lowrank_q.tp1_repeat.words"])

    def test_replica_and_rank_padding_raw_words_checked_before_widening(self):
        ops, selection, execution, refs = tiny_execution()
        execution["replica_gathered"][2, 0] = np.float16(-0.)
        execution["padded"]["down"][2, 0] = np.float16(-0.)
        execution["padded"]["up"][0, 0] = np.float16(-0.)
        evidence = tiny_evidence(ops, selection, execution, refs)
        self.assert_verdict(evidence, ["replica_cross_rank_identical", "reconstruction.down_zero_padding_exact",
                                       "reconstruction.up_original_prefix_exact"])
        self.assertEqual(evidence["cross_rank"]["comparison"]["differing_words"], 1)
        self.assertTrue(evidence["reconstruction"]["down_reconstructed_exact"])
        self.assertTrue(evidence["reconstruction"]["up_reconstructed_exact"])

    def test_missing_unexpected_and_wrong_payload_fail_path_gates(self):
        class FaultyOps(canary.NumpyOps):
            def __init__(self):
                super().__init__()
                self.events = []

            def _count(self, name, moved=0):
                self.events.append(name)
                if len(self.events) == 1:  # replica gather with short byte evidence
                    super()._count(name, moved-2)
                elif len(self.events) == 2:  # split-input all_reduce not recorded
                    super()._count("broadcast", moved)
                elif len(self.events) != 4:  # low-rank all_gather not recorded
                    super()._count(name, moved)

        evidence = tiny_evidence(*tiny_execution(FaultyOps()))
        self.assert_verdict(evidence, [f"{key}.collectives" for key in canary.PROJECTION_POLICIES])
        p = evidence["paths"]
        self.assertIn("all_gather", p["replica_control"]["collectives"]["byte_mismatch"])
        self.assertEqual(set(p["split_input"]["collectives"]["mismatch"]), {"broadcast", "all_reduce"})
        self.assertIn("all_gather", p["lowrank_q"]["collectives"]["mismatch"])
        self.assert_verdict(tiny_evidence(*tiny_execution()), [])

    def test_empty_evidence_never_passes(self):
        gates = canary.evaluate_gates(paths={}, cross_rank={}, reconstruction={}, strict_device=True)
        self.assertFalse(gates["passed"])
        self.assertIn("path_census", {f["guard"] for f in gates["failures"]})

    @unittest.skipIf(torch is None, "CPU Torch required for original dtype raw bytes")
    def test_torch_host_words_fp16_bf16_signed_zero_and_nan(self):
        ops = canary.TorchOps(torch, None, "cpu")
        for dtype in (torch.float16, torch.bfloat16):
            a = torch.tensor([[0., float("nan")]], dtype=dtype).t()
            b = torch.tensor([[-0., float("nan")]], dtype=dtype).t()
            delta = canary.compare_words(ops, a, b)
            self.assertEqual((delta["differing_words"], delta["first_word_index"], delta["nonfinite_elements"]), (1, 0, 1))
            self.assertFalse(ops.equal(a, b))
            self.assertTrue(ops.equal(a, a.clone()))
            self.assertFalse(canary.compare_words(ops, a, a.clone())["identical"])


@unittest.skipIf(torch is None, "CPU Torch required for mocked status payload")
class RankReceiptTests(unittest.TestCase):
    @staticmethod
    def census(codes):
        dist = mock.Mock()

        def gather(output, local):
            assert local.dtype == torch.int32 and local.shape == (1,) and local.device.type == "cpu"
            for slot, code in zip(output, codes, strict=True):
                slot.fill_(code)

        dist.all_gather.side_effect = gather
        return dist

    def test_rank_verdict_is_common_for_either_peer_failure(self):
        for codes in ([0, 0], [0, 9], [9, 0], [9, 9]):
            for rank in (0, 1):
                with self.subTest(codes=codes, rank=rank):
                    dist = self.census(codes)
                    report = {"rank": rank, "gating": {"passed": not codes[rank]}}
                    exit_code = canary._record_rank_verdict(report, torch, dist, "cpu")
                    dist.all_gather.assert_called_once()
                    self.assertEqual(exit_code, max(codes))
                    self.assertEqual(report["local_exit_code"], codes[rank])
                    self.assertEqual(report["rank_exit_census"]["local_gate_codes"], codes)

    def test_inconsistent_or_failed_census_never_supplies_peer_receipt(self):
        for codes in ([9, 0], [0, 999]):
            report = {"rank": 0, "gating": {"passed": True}}
            with self.assertRaises(canary.CanaryError) as caught:
                canary._record_rank_verdict(report, torch, self.census(codes), "cpu")
            self.assertEqual(caught.exception.code, canary.EXIT_COLLECTIVES)
            self.assertNotIn("rank_exit_census", report)
        dist = self.census([0, 0])
        dist.all_gather.side_effect = RuntimeError("collective failed")
        with self.assertRaisesRegex(RuntimeError, "collective failed"):
            canary._record_rank_verdict(report, torch, dist, "cpu")
        dist.all_gather.assert_called_once()
        self.assertNotIn("rank_exit_census", report)

    def test_noop_census_detects_missing_writes(self):
        dist = mock.Mock()
        with self.assertRaises(canary.CanaryError) as caught:
            canary._rank_exit_census(torch, dist, "cpu", rank=0, local_code=0)
        self.assertEqual(caught.exception.details["rank_exit_codes"], [-1, -1])
        dist.all_gather.assert_called_once()

    def test_aggregate_uses_live_rank_status_not_stale_peer_file(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "tp2.json"
            peer = Path(f"{out}.rank1.json")
            peer.write_text('{"ok": true, "exit_code": 0}')
            report = {"rank": 0, "gating": {"passed": True}}
            code = canary._record_rank_verdict(report, torch, self.census([0, 9]), "cpu")
            report.update(ok=not code, exit_code=code)
            with contextlib.redirect_stdout(io.StringIO()):
                canary._emit_receipts(report, str(out))
            agg = json.loads(out.read_text())
            self.assertEqual((agg["ok"], agg["exit_code"], agg["rank0_gate_ok"], agg["rank1_gate_ok"]), (False, 9, True, False))
            self.assertTrue(agg["rank1_participated"])
            self.assertFalse(agg["peer_receipt_read"])
            self.assertFalse(agg["peer_process_exit_verified"])
            self.assertEqual(json.loads(Path(f"{out}.rank0.json").read_text()), report)
            self.assertEqual(json.loads(peer.read_text()), {"ok": True, "exit_code": 0})

    def test_early_rank_failures_do_not_green_or_clobber_aggregate(self):
        with tempfile.TemporaryDirectory() as directory:
            out = str(Path(directory) / "receipt.json")
            for rank in (0, 1):
                with mock.patch.dict(os.environ, {"RANK": str(rank), "WORLD_SIZE": "bad"}), \
                        contextlib.redirect_stdout(io.StringIO()):
                    code = canary.main(["--out", out])
                local = json.loads(Path(f"{out}.rank{rank}.json").read_text())
                self.assertEqual((local["ok"], local["exit_code"], code), (False, 2, 2))
                self.assertEqual(local["stage"], "environment")
                self.assertIsNone(local["rank_exit_census"])
            agg = json.loads(Path(out).read_text())
            self.assertEqual((agg["ok"], agg["exit_code"], agg["rank1_participated"]), (False, 2, False))


    def test_failed_aggregate_write_updates_the_confirmed_rank_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "receipt.json"
            out.mkdir()  # Rank-local sibling is writable, aggregate destination is not.
            report = {"rank": 0, "gating": {"passed": True}, "paths": {"split_input": {"audit": "retained"}}}
            code = canary._record_rank_verdict(report, torch, self.census([0, 0]), "cpu")
            report.update(ok=not code, exit_code=code)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                canary._emit_receipts(report, str(out))
            local = json.loads(Path(f"{out}.rank0.json").read_text())
            self.assertEqual(local, json.loads(stdout.getvalue()))
            self.assertEqual((local["ok"], local["exit_code"], local["stage"]), (False, 8, "write_receipt"))
            self.assertEqual(local["rank_exit_census"]["gate_exit_code"], 0)
            self.assertEqual(local["paths"], {"split_input": {"audit": "retained"}})


class SelfCheckTests(unittest.TestCase):
    def _run(self, argv):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = canary.main(argv)
        return code, json.loads(buffer.getvalue())

    def test_self_check_report_is_complete(self):
        code, report = self._run(["--self-check", "--tokens", "2"])
        self.assertEqual(code, 0)
        self.assertTrue(report["ok"])
        self.assertEqual(set(report["paths"]),
                         {"replica_control", "split_input", "lowrank_q"})
        self.assertEqual(report["selection"]["padded_rank"], 768)
        self.assertEqual(report["selection"]["padding_rows"], 25)
        for path in report["paths"].values():
            self.assertTrue(path["collectives"]["ok"])
        self.assertIn("no tolerance", report["statement"].lower())
        self.assertTrue(report["gating"]["passed"])
        self.assertEqual(report["exit_code"], code)
        self.assertEqual(report["gating"]["scope"], "numpy_fp64_algebra_wiring_only")
        self.assertFalse(report["device_parity"])
        self.assertFalse(report["gating"]["tolerance_authorized"])
        self.assertEqual(report["operands"]["replica_control"], [2, 5120])
        self.assertEqual(report["operands"]["split_input"], [2, 16])
        self.assertEqual(report["operands"]["lowrank_q"], [2, 5376])
        self.assertTrue(report["guards"]["replica_cross_rank"]["identical"])

    def test_self_check_failure_exits_nonzero_with_valid_json(self):
        actual = canary.execute_paths

        def nonfinite(*args):
            execution = actual(*args)
            execution["outputs"]["split_input"][:] = np.nan
            return execution

        with mock.patch.object(canary, "execute_paths", side_effect=nonfinite):
            code, report = self._run(["--self-check", "--tokens", "2"])
        self.assertEqual((code, report["exit_code"], report["ok"], report["gating"]["passed"]), (9, 9, False, False))
        self.assertIn("split_input.reduction_or_tiling_error.finite", {f["guard"] for f in report["gating"]["failures"]})
        self.assertIn("paths", report)
        self.assertTrue(all(p["collectives"]["ok"] for p in report["paths"].values()))
        json.dumps(report, allow_nan=False)

    def test_invalid_tokens_leave_structured_self_check_failure(self):
        code, report = self._run(["--self-check", "--tokens", "0"])
        self.assertEqual((code, report["exit_code"], report["ok"]), (2, 2, False))
        self.assertFalse(report["device_parity"])

    def test_self_check_is_deterministic(self):
        _, first = self._run(["--self-check", "--tokens", "2"])
        _, second = self._run(["--self-check", "--tokens", "2"])
        # wall-clock timings legitimately differ; the arithmetic must not
        first.pop("timing")
        second.pop("timing")
        self.assertEqual(first, second)

    def test_self_check_writes_out_file(self):
        directory = tempfile.mkdtemp(prefix="canary_out_", dir=os.path.dirname(__file__))
        try:
            path = os.path.join(directory, "report.json")
            code, _ = self._run(["--self-check", "--tokens", "2", "--out", path])
            self.assertEqual(code, 0)
            with open(path, "r", encoding="utf-8") as handle:
                decoded = json.load(handle)
            self.assertTrue(decoded["ok"])
        finally:
            shutil.rmtree(directory, ignore_errors=True)


class CliTests(unittest.TestCase):
    def test_defaults(self):
        args = canary.parse_args([])
        self.assertEqual(args.tokens, 8)
        self.assertEqual(args.seed, 20261201)
        self.assertEqual(args.budget_mib, 4096)
        self.assertEqual(args.backend, "hccl")
        self.assertEqual(args.compute_dtype, "float16")

    def test_self_check_requires_no_device_arguments(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(canary.main(["--self-check", "--tokens", "1"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)