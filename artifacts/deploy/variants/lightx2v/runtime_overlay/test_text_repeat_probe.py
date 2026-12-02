"""Portable CPU-only ABI/guard tests for text_repeat_probe; no torch/runtime import."""
from __future__ import annotations

import argparse
import ast
from contextlib import redirect_stdout
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
SOURCE = Path(__file__).with_name("text_repeat_probe.py")
spec = importlib.util.spec_from_file_location("standalone_text_repeat_probe", SOURCE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def args():
    return argparse.Namespace(execute_on_owned_lease=True, expected_host="owned-test-host", repeats=3,
                              min_host_free_gib=80, expected_ids_sha256=None, expected_tags_sha256=None,
                              expected_weight_index_sha256=None, expected_tokens=49, prompt=probe.PROMPT)


def event(stage, data, *, call=0):
    return {"stage": stage, "call": call,
            "leaves": [{"path": "$", **probe.raw_fingerprint(data, shape=[len(data) // 2], dtype="torch.float16", element_size=2)}]}


class ComparisonContracts(unittest.TestCase):
    def test_toy_cpu_half_words_exact_and_signed_zero_visible(self):
        a = struct.pack("<4H", 0x0000, 0x8000, 0x3c00, 0x3555)
        b = struct.pack("<4H", 0x0000, 0x0000, 0x3c00, 0x3555)
        same = probe.raw_fingerprint(a, shape=[2, 2], dtype="torch.float16", element_size=2)
        self.assertEqual(same["sha256"], hashlib.sha256(a).hexdigest())
        self.assertNotEqual(same, probe.raw_fingerprint(b, shape=[2, 2], dtype="torch.float16", element_size=2))
        self.assertNotEqual(same, probe.raw_fingerprint(a, shape=[4], dtype="torch.float16", element_size=2))
        self.assertNotEqual(same, probe.raw_fingerprint(a, shape=[2, 2], dtype="torch.bfloat16", element_size=2))
        self.assertNotIn("values", same)

    def test_shape_bytes_and_copy_budget_checked_before_hash(self):
        for data, shape, width in [(b"00", [2], 2), (b"00", [-1], 2), (b"00", [1], 0)]:
            with self.assertRaises(ValueError):
                probe.raw_fingerprint(data, shape=shape, dtype="half", element_size=width)
        with patch.object(probe, "MAX_LEAF_BYTES", 1):
            with self.assertRaises(ValueError):
                probe.raw_fingerprint(b"00", shape=[1], dtype="half", element_size=2)

    def test_true_first_executed_boundary_not_last_layer(self):
        old = [event("embedding.output", b"0000"), event("text.layer.00.input", b"0000"),
               event("text.layer.00.self_attn.q_norm.input", b"0000"), event("text.layer.49.output", b"0000")]
        new = copy.deepcopy(old)
        new[2] = event("text.layer.00.self_attn.q_norm.input", b"0010")
        new[3] = event("text.layer.49.output", b"9999")
        result = probe.compare_traces(old, new)
        self.assertEqual(result["index"], 2)
        self.assertEqual(result["layer"], 0)
        self.assertEqual(result["stage"], "text.layer.00.self_attn.q_norm.input")
        self.assertTrue(probe.compare_traces(old, copy.deepcopy(old))["equal"])

    def test_execution_missing_extra_and_reordered_fail_closed(self):
        old = [event("embedding.output", b"0000"), event("text.layer.00.output", b"0000")]
        self.assertEqual(probe.compare_traces(old, old[:-1])["kind"], "execution_count_changed")
        self.assertEqual(probe.compare_traces(old, old + [old[-1]])["kind"], "execution_count_changed")
        self.assertEqual(probe.compare_traces(old, old[::-1])["kind"], "execution_order_changed")
        new = copy.deepcopy(old)
        new[0]["call"] = 1
        self.assertEqual(probe.compare_traces(old, new)["kind"], "execution_order_changed")

    def test_nested_tensor_paths_not_raw_payload(self):
        a, b = object(), object()
        predicate = lambda x: x is a or x is b
        self.assertEqual(probe.flatten_leaves({"x": (a, None), "a": [3, b]}, predicate),
                         [("$.a[1]", b), ("$.x[0]", a)])
        with self.assertRaises(TypeError):
            probe.flatten_leaves({1: a}, predicate)
        with self.assertRaises(TypeError):
            probe.flatten_leaves(object(), predicate)


class GuardAndLoaderContracts(unittest.TestCase):
    def test_turbo_launcher_text_flags_are_accepted_without_mutation(self):
        root = SOURCE.resolve().parents[5]
        flags = {}
        for line in (root / "runtime/serve_h3_variant.sh").read_text().splitlines():
            if line.startswith("export "):
                for token in shlex.split(line)[1:]:
                    key, sep, value = token.partition("=")
                    if sep and key in probe.TEXT_LAUNCH_ENV:
                        self.assertNotIn(key, flags)
                        flags[key] = value
        self.assertEqual(flags, probe.TEXT_LAUNCH_ENV)
        seen = {**flags, "VLLM_OMNI_910A_ATTN_CHUNK": "128", "UNRELATED": "private"}
        before = seen.copy()
        receipt = probe.validate_text_environment(seen)
        self.assertEqual(seen, before)
        self.assertEqual(receipt["VLLM_OMNI_910A_TEXT_HF_MATH"], "1")
        self.assertEqual(receipt["VLLM_OMNI_910A_ATTN_CHUNK"], "128")
        self.assertNotIn("UNRELATED", receipt)

    def test_missing_disabled_and_experimental_text_modes_refuse_before_work(self):
        for name, value in (("VLLM_OMNI_910A_TEXT_HF_MATH", "0"), ("VLLM_OMNI_910A_TE_DTYPE", "bf16"),
                            ("VLLM_OMNI_910A_NO_FUSED_NORM", "0"), ("ASCEND_RT_VISIBLE_DEVICES", "1,0,2,3,4,5,6,7"),
                            ("VLLM_OMNI_910A_TEXT_FP32_LINEAR", "1"), ("VLLM_OMNI_910A_TEXT_PAD_KV", "on")):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                probe.validate_text_environment({**probe.TEXT_LAUNCH_ENV, name: value})
        missing = {k: v for k, v in probe.TEXT_LAUNCH_ENV.items() if k != "VLLM_OMNI_910A_TEXT_HF_MATH"}
        with self.assertRaisesRegex(ValueError, "VLLM_OMNI_910A_TEXT_HF_MATH"):
            probe.validate_text_environment(missing)

    def test_main_reports_mode_mismatch_before_loading_private_sources(self):
        env = {**probe.TEXT_LAUNCH_ENV, "VLLM_OMNI_910A_TEXT_HF_MATH": "0",
               "WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8", "RANK": "0", "LOCAL_RANK": "0"}
        output = io.StringIO()
        with (patch.dict(os.environ, env, clear=True), patch.object(probe.socket, "gethostname", return_value="owned-test-host"),
              patch.object(probe, "verify_sources") as load, redirect_stdout(output)):
            with self.assertRaisesRegex(ValueError, "VLLM_OMNI_910A_TEXT_HF_MATH=1"):
                probe.main(["--execute-on-owned-lease", "--expected-host", "owned-test-host", "--runtime", "/runtime",
                            "--checkpoint", "/checkpoint"])
        load.assert_not_called()
        report = json.loads(output.getvalue().split(" ", 1)[1])
        self.assertFalse(report["completed"])
        self.assertFalse(report["served_process_equivalence_verified"])
        self.assertEqual(report["failure"]["type"], "ValueError")

    def test_effective_binding_observation_refuses_stale_or_replaced_function(self):
        def rope(): pass
        def installed_causal(): pass
        def alternate_causal(): pass
        def effective_sdpa(): pass
        def mode_enabled(): return os.environ.get("VLLM_OMNI_910A_TEXT_HF_MATH") == "1"
        module = SimpleNamespace(_apply_rotary_pos_emb=rope, _scaled_dot_product_attention=installed_causal,
                                 _text_hf_math_enabled=mode_enabled)
        functional = SimpleNamespace(scaled_dot_product_attention=effective_sdpa)
        torch = SimpleNamespace(nn=SimpleNamespace(functional=functional))
        with patch.dict(os.environ, probe.TEXT_LAUNCH_ENV):
            before = probe.effective_text_bindings(module, torch)
            packet = probe.binding_fingerprints(before)
            self.assertEqual(packet["torch.nn.functional.scaled_dot_product_attention"]["qualname"], effective_sdpa.__qualname__)
            self.assertEqual(len(packet["_scaled_dot_product_attention"]["python_source_sha256_if_available"]), 64)
            with probe.FunctionTrace(module, SimpleNamespace()):
                with self.assertRaisesRegex(RuntimeError, "binding changed"):
                    probe.verify_bindings_restored(before, probe.effective_text_bindings(module, torch))
            probe.verify_bindings_restored(before, probe.effective_text_bindings(module, torch))
            functional.scaled_dot_product_attention = alternate_causal
            with self.assertRaisesRegex(RuntimeError, "binding changed"):
                probe.verify_bindings_restored(before, probe.effective_text_bindings(module, torch))
        with patch.dict(os.environ, {"VLLM_OMNI_910A_TEXT_HF_MATH": "0"}):
            with self.assertRaisesRegex(RuntimeError, "does not observe"):
                probe.effective_text_bindings(module, torch)

    def test_real_eight_rank_host_and_explicit_permission_guards(self):
        environment = {"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8", "RANK": "3", "LOCAL_RANK": "3"}
        probe.validate_args(args(), environment, "owned-test-host")
        for changes, env, host in [({"execute_on_owned_lease": False}, environment, "owned-test-host"),
                                    ({}, environment, "other-host"),
                                    ({}, {**environment, "WORLD_SIZE": "1"}, "owned-test-host"),
                                    ({}, {**environment, "LOCAL_RANK": "2"}, "owned-test-host"),
                                    ({"min_host_free_gib": 79}, environment, "owned-test-host"),
                                    ({"expected_tokens": 50}, environment, "owned-test-host"),
                                    ({"expected_ids_sha256": "guessed"}, environment, "owned-test-host"),
                                    ({"prompt": "changed prompt"}, environment, "owned-test-host")]:
            argument = args()
            for key, value in changes.items():
                setattr(argument, key, value)
            with self.assertRaises(ValueError):
                probe.validate_args(argument, env, host)

    def test_original_loader_selects_only_real_text_not_vision_or_layer50(self):
        class Owner:
            def named_parameters(self):
                return [("text_model.embed_tokens.weight", object()), ("text_model.layers.0.weight", object())]
            def _map_weight_name(self, name):
                return {"model.language_model.embed_tokens.weight": ("text_model.embed_tokens.weight", None),
                        "model.language_model.layers.0.weight": ("text_model.layers.0.weight", None),
                        "model.language_model.layers.50.weight": None,
                        "model.visual.weight": ("vision.weight", None)}.get(name)
        index = {key: "onhost.safetensors" for key in ("model.language_model.embed_tokens.weight",
                 "model.language_model.layers.0.weight", "model.language_model.layers.50.weight", "model.visual.weight")}
        selected = probe.weight_plan(Owner(), index)
        self.assertEqual(selected, ["model.language_model.embed_tokens.weight", "model.language_model.layers.0.weight"])
        with self.assertRaises(ValueError):
            probe.weight_plan(Owner(), {"model.visual.weight": "x"})

    def test_pins_are_exact_reviewed_current_installed_hashes(self):
        self.assertEqual(list(probe.SOURCE_PINS.values()), [
            "689d58abd69c12306639dff730a30f40772194b22dbfa40470875f1a69313012",
            "65e9af43b96ae4b3f28c669fc76d845a88fe6184759296d08e689857003a1d13"])
        for value in probe.SOURCE_PINS.values():
            self.assertEqual(len(value), 64)

    def test_missing_real_forward_never_becomes_completed_trace(self):
        trace = probe.HashTrace([], SimpleNamespace())
        with self.assertRaises(RuntimeError):
            trace.receipt()

    def test_partial_hook_registration_is_removed_on_failure(self):
        removed = []
        class Handle:
            def remove(self):
                removed.append(True)
        class Module:
            def register_forward_pre_hook(self, function, with_kwargs):
                self.pre = function
                return Handle()
            def register_forward_hook(self, function, with_kwargs):
                raise RuntimeError("hook registration failed")
        with self.assertRaises(RuntimeError):
            with probe.HashTrace([("embedding", Module())], SimpleNamespace()):
                pass
        self.assertEqual(removed, [True])

    def test_hooks_are_observational_return_none(self):
        handles, callbacks = [], {}
        class Handle:
            def remove(self):
                handles.append("removed")
        class Module:
            def register_forward_pre_hook(self, function, with_kwargs):
                callbacks["pre"] = function
                return Handle()
            def register_forward_hook(self, function, with_kwargs):
                callbacks["post"] = function
                return Handle()
        trace = probe.HashTrace([("embedding", Module())], SimpleNamespace(is_tensor=lambda x: False))
        with trace:
            self.assertIsNone(callbacks["pre"](None, (None,), {"foo": 1}))
            self.assertIsNone(callbacks["post"](None, (), {}, None))
        self.assertEqual(len(handles), 2)
        self.assertEqual(len(trace.events), 2)

    def test_functional_wrapper_calls_original_once_returns_same_and_restores(self):
        token, calls, events = object(), [], []
        def original(*a, **kw):
            calls.append((a, kw))
            return token
        module = SimpleNamespace(_apply_rotary_pos_emb=original, _scaled_dot_product_attention=original)
        trace = SimpleNamespace(_record=lambda name, value: events.append(name))
        with probe.FunctionTrace(module, trace):
            self.assertIs(module._scaled_dot_product_attention(1, x=2), token)
        self.assertIs(module._apply_rotary_pos_emb, original)
        self.assertIs(module._scaled_dot_product_attention, original)
        self.assertEqual(calls, [((1,), {"x": 2})])
        self.assertEqual(events, ["native_function._scaled_dot_product_attention.input", "native_function._scaled_dot_product_attention.output"])
        broken = SimpleNamespace(_apply_rotary_pos_emb=original)
        with self.assertRaises(AttributeError):
            with probe.FunctionTrace(broken, trace):
                pass
        self.assertIs(broken._apply_rotary_pos_emb, original)

    def test_no_output_tensor_saving_network_or_metadata_only_success_code(self):
        text = SOURCE.read_text()
        tree = ast.parse(text)
        forbidden = {"save", "save_file", "write_text", "write_bytes", "makedirs", "mkdir", "urlopen", "download", "requests"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotIn(node.func.attr, forbidden)
        self.assertIn("hidden = encoder.encode_ids(ids)", text)
        self.assertIn("loaded != names", text)
        self.assertIn("trace.receipt(traced_reference)", text)
        self.assertIn('r["completed"] = True', text)
        self.assertIn("destroy_distributed_env()", text)

    def test_exact_native_bf16_return_is_not_silently_fp16_patched(self):
        f16, bf16 = object(), object()
        class Tensor:
            shape = (49, 5120)
            device = SimpleNamespace(type="cpu")
            def __init__(self, dtype):
                self.dtype = dtype
            def to(self, dtype):
                return Tensor(dtype)
        fake = SimpleNamespace(float16=f16, bfloat16=bf16,
                               isfinite=lambda x: SimpleNamespace(all=lambda: True))
        def fingerprint(value, unused):
            return {"dtype": "bf16" if value.dtype is bf16 else "fp16"}
        with patch.object(probe, "tensor_fingerprint", side_effect=fingerprint):
            result = probe.final_output_proofs(Tensor(bf16), fake)
            self.assertEqual(result["native_encode_ids"]["dtype"], "bf16")
            self.assertEqual(result["pipeline_equivalent_cpu_fp16_cast"]["dtype"], "fp16")
            with self.assertRaises(ValueError):
                probe.final_output_proofs(Tensor(f16), fake)

    def test_exact_installed_return_contract_reconstructs_from_local_patch(self):
        # Source-only in-memory patch, not an installed/runtime modification.
        root = Path(__file__).resolve().parents[5]
        original = (root / "artifacts/diagnostics/round59/source/encoder.py").read_bytes()
        self.assertEqual(hashlib.sha256(original).hexdigest(), "7c22d98c28f4e93550fd3848bfc174121250259fdf50bcd2f7920f826acf311d")
        patch_text = (root / "artifacts/deploy/fasth3/pdd_port.patch").read_text()
        section = patch_text.split("--- a/vllm_omni/diffusion/models/minimax_h3/encoder.py\n", 1)[1].split("--- a/", 1)[0]
        source, previous = original.decode(), 0
        for hunk in section.split("@@ ")[1:]:
            header, body = hunk.split(" @@", 1)
            body = body.split("\n", 1)[1]
            old, new = [], []
            for line in body.splitlines(keepends=True):
                if line.startswith(" "):
                    old.append(line[1:]); new.append(line[1:])
                elif line.startswith("-"):
                    old.append(line[1:])
                elif line.startswith("+"):
                    new.append(line[1:])
                elif line.strip():
                    self.fail("unexpected patch line")
            old, new = "".join(old), "".join(new)
            self.assertEqual(source.count(old), 1, header)
            offset = source.index(old)
            self.assertGreaterEqual(offset, previous)
            source = source[:offset] + new + source[offset + len(old):]
            previous = offset + len(new)
        self.assertEqual(hashlib.sha256(source.encode()).hexdigest(), list(probe.SOURCE_PINS.values())[0])
        tree = ast.parse(source)
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3Qwen3VLEncoder")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_encode")
        returns = [ast.unparse(node.value) for node in ast.walk(method) if isinstance(node, ast.Return)]
        self.assertEqual(returns, ["hidden.to(torch.bfloat16)"])
        gate = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_text_hf_math_enabled")
        scope = {}
        exec(compile(ast.Module(body=[gate], type_ignores=[]), "<pinned encoder gate>", "exec"), scope)
        for flag, expected in (("0", False), ("1", True)):
            with self.subTest(flag=flag), patch.dict(os.environ, {"VLLM_OMNI_910A_TEXT_HF_MATH": flag}):
                self.assertIs(scope["_text_hf_math_enabled"](), expected)
        prep = root / "artifacts/diagnostics/round124/NPU_preprocessing124.py"
        self.assertEqual(hashlib.sha256(prep.read_bytes()).hexdigest(), list(probe.SOURCE_PINS.values())[1])

    def test_emit_contains_only_json_compatible_metadata(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            probe.emit({"rank": 0, "stage": "text.layer.00", "sha256": "a" * 64})
        text = buffer.getvalue()
        self.assertTrue(text.startswith("H3_TEXT_REPEAT_PROBE "))
        self.assertEqual(json.loads(text.split(" ", 1)[1])["rank"], 0)


if __name__ == "__main__":
    unittest.main()
