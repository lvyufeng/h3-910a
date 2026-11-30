"""Torch-free tests for the Pika dynamic PEFT-manager binding helper.

Everything here runs without torch: key mapping, rank/alpha/shape enforcement,
SwiGLU half reordering, and real safetensors header parsing from synthetic files.
The guarded torch reader is tested only for its clear failure mode.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import pika_peft_dynamic as P  # noqa: E402

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

try:
    import torch as _torch
except ImportError:  # pragma: no cover
    _torch = None


def spec(**overrides) -> P.PikaAdapterSpec:
    base = dict(
        partition="fl2va",
        filename="fl2va/adapter.safetensors",
        sha256=P.FL2VA_ADAPTER_SHA256,
        swiglu_order="gate_up",
    )
    base.update(overrides)
    return P.PikaAdapterSpec(**base)


def adapter_keys(blocks=(0, 7), refiner=(0,)):
    keys = []
    for block in blocks:
        for short, leaf in P.MANIFEST_TO_DIFFUSERS_LEAF.items():
            for side in ("A", "B"):
                keys.append(f"transformer_blocks.{block}.{leaf}.lora_{side}.weight")
    for block in refiner:
        for leaf in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2"):
            for side in ("A", "B"):
                keys.append(f"token_refiner.refiner_blocks.{block}.{leaf}.lora_{side}.weight")
    return keys


def write_safetensors(path: Path, header: dict, payload: bytes = b"") -> str:
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def good_header(rank=128):
    tensors = {}
    for short, leaf in P.MANIFEST_TO_DIFFUSERS_LEAF.items():
        input_dim, output_dim = P.TARGET_DIMS[leaf]
        for block in range(2):
            tensors[f"transformer_blocks.{block}.{leaf}.lora_A.weight"] = {
                "dtype": "F16", "shape": [rank, input_dim], "data_offsets": [0, 0]
            }
            tensors[f"transformer_blocks.{block}.{leaf}.lora_B.weight"] = {
                "dtype": "F16", "shape": [output_dim, rank], "data_offsets": [0, 0]
            }
    return {"__metadata__": {"key_format": "diffusers-peft", "rank": str(rank), "alpha": "128"}, **tensors}


class StackedParamsTests(unittest.TestCase):
    def test_mapping_is_the_pinned_one(self):
        self.assertEqual(
            P.STACKED_PARAMS_MAPPING,
            (
                (".attn.qkv_proj", ".attn.to_q", "q"),
                (".attn.qkv_proj", ".attn.to_k", "k"),
                (".attn.qkv_proj", ".attn.to_v", "v"),
            ),
        )

    def test_derived_packed_mapping_has_three_slices(self):
        self.assertEqual(P.DERIVED_PACKED_MODULES_MAPPING, {"qkv_proj": ["to_q", "to_k", "to_v"]})


class KeyMappingTests(unittest.TestCase):
    def test_split_adapter_key(self):
        self.assertEqual(P.split_adapter_key("transformer_blocks.7.attn.to_q.lora_A.weight"),
                         ("transformer_blocks.7", "attn.to_q", "a"))
        self.assertEqual(P.split_adapter_key("transformer_blocks.7.ff.net.0.proj.lora_B.weight"),
                         ("transformer_blocks.7", "ff.net.0.proj", "b"))

    def test_default_adapter_suffix_is_equivalent(self):
        plain = P.split_adapter_key("transformer_blocks.7.attn.to_q.lora_A.weight")
        defaulted = P.split_adapter_key("transformer_blocks.7.attn.to_q.lora_A.default.weight")
        self.assertEqual(plain, defaulted)
        plan = P.plan_binding(spec(), [
            "transformer_blocks.0.attn.to_q.lora_A.default.weight",
            "transformer_blocks.0.attn.to_q.lora_B.default.weight",
        ])
        self.assertEqual(plan["entries"][0]["bound_module"], "blocks.0.attn.to_q")

    def test_split_rejects_unknown_and_malformed(self):
        for bad in ("transformer_blocks.0.norm.weight",
                    "transformer_blocks.0.attn.to_q.weight",
                    "transformer_blocks.0.attn.to_q.lora_A.bias"):
            with self.assertRaises(P.PikaBindingError):
                P.split_adapter_key(bad)

    def test_prefix_mapping(self):
        self.assertEqual(P.map_prefix("transformer_blocks.0"), "blocks.0")
        self.assertEqual(P.map_prefix("transformer_blocks.49"), "blocks.49")
        self.assertEqual(P.map_prefix("token_refiner.refiner_blocks.1"), "token_refiner.blocks.1")
        with self.assertRaises(P.PikaBindingError):
            P.map_prefix("unexpected_prefix.0")


class BindingPlanTests(unittest.TestCase):
    def test_qkv_keeps_three_independent_a_matrices(self):
        plan = P.plan_binding(spec(), adapter_keys(blocks=(0,), refiner=()))
        qkv_a = [e for e in plan["entries"] if e["leaf"].startswith("attn.to_") and e["side"] == "a"]
        self.assertEqual(len(qkv_a), 3)
        self.assertEqual({e["slice_index"] for e in qkv_a}, {0, 1, 2})
        # Three distinct adapter source keys, each bound as its own sub-suffix name.
        self.assertEqual(len({e["adapter_key"] for e in qkv_a}), 3)
        self.assertEqual(len({e["bound_module"] for e in qkv_a}), 3)
        self.assertTrue(all(e["native_module"].endswith("attn.qkv_proj") for e in qkv_a))

    def test_direct_targets_bind_to_native_names(self):
        plan = P.plan_binding(spec(), adapter_keys(blocks=(3,), refiner=()))
        by_leaf = {e["leaf"]: e for e in plan["entries"] if e["side"] == "a"}
        self.assertEqual(by_leaf["attn.out_proj"]["bound_module"], "blocks.3.attn.out_proj")
        self.assertEqual(by_leaf["mlp.fc1"]["repack"], "fc1_swiglu")
        self.assertEqual(by_leaf["mlp.fc2"]["bound_module"], "blocks.3.mlp.fc2")

    def test_refiner_blocks_map_under_token_refiner(self):
        plan = P.plan_binding(spec(), adapter_keys(blocks=(), refiner=(1,)))
        self.assertTrue(all(e["bound_module"].startswith("token_refiner.blocks.1.")
                            for e in plan["entries"]))

    def test_strategy_states_no_merging(self):
        plan = P.plan_binding(spec(), adapter_keys())
        self.assertIn("independent A", plan["qkv_strategy"])
        self.assertIn("nothing is merged", " ".join(plan["notes"]))
        self.assertEqual(plan["adapter_sha256"], P.FL2VA_ADAPTER_SHA256)

    def test_unmatched_a_or_b_is_rejected(self):
        keys = [k for k in adapter_keys(blocks=(0,), refiner=()) if "lora_A" in k]
        with self.assertRaises(P.PikaBindingError):
            P.plan_binding(spec(), keys)

    def test_no_qkv_regroup_exists(self):
        with self.assertRaises(P.PikaBindingError) as raised:
            P.apply_qkv_regroup(None, None, None)
        self.assertIn("3-slice", str(raised.exception))

    def test_swiglu_order_is_required(self):
        with self.assertRaises(P.PikaBindingError) as raised:
            P.plan_binding(spec(swiglu_order=None), adapter_keys())
        self.assertIn("fasth3._resolve_native_target", str(raised.exception))


class SpecEnforcementTests(unittest.TestCase):
    def test_rank_and_alpha_are_enforced(self):
        for bad in (dict(rank=64), dict(alpha=32)):
            with self.assertRaises(P.PikaBindingError):
                spec(**bad).validate()

    def test_turbo_and_flashgen_names_are_refused(self):
        for name in ("minimax_h3_t2va_flashgen_4step_v1.0_768p_bf16.safetensors",
                     "lightx2v_turbo_4step.safetensors",
                     "fl2va/adapter_TURBO.safetensors"):
            with self.assertRaises(P.PikaBindingError) as raised:
                spec(filename=name).validate()
            self.assertIn("must not be presented", str(raised.exception))

    def test_foreign_key_format_is_refused(self):
        for key_format in ("minimax-h3-native", "minimax-h3-turbo"):
            with self.assertRaises(P.PikaBindingError):
                spec(key_format=key_format).validate()

    def test_pinned_release_sha_is_enforced_by_default(self):
        with self.assertRaises(P.PikaBindingError) as raised:
            spec(sha256="1" * 64).validate()
        self.assertIn("pinned release digest", str(raised.exception))
        # The pinned value itself passes with enforcement on.
        spec().validate()

    def test_sha_must_be_hex64(self):
        for bad in ("abc", "z" * 64, P.FL2VA_ADAPTER_SHA256.upper()):
            with self.assertRaises(P.PikaBindingError):
                spec(sha256=bad).validate()

    def test_ref2va_denied_with_reason(self):
        with self.assertRaises(P.PikaBindingError) as raised:
            P.PikaAdapterSpec(partition="ref2va", filename="ref2va/adapter.safetensors",
                              sha256=P.REF2VA_ADAPTER_SHA256, swiglu_order="gate_up").validate()
        message = str(raised.exception)
        self.assertIn("transformer_ref", message)
        self.assertIn("fp32_conditioning_v1", message)
        with self.assertRaises(P.PikaBindingError):
            P.deny_ref2va()

    def test_invalid_swiglu_order_rejected(self):
        with self.assertRaises(P.PikaBindingError):
            spec(swiglu_order="gate-then-up").validate()

    def test_peft_helper_dict(self):
        helper = P.peft_helper_dict(spec())
        self.assertEqual(helper["r"], 128)
        self.assertEqual(helper["lora_alpha"], 128)
        self.assertEqual(helper["target_modules"],
                         ["to_q", "to_k", "to_v", "out_proj", "fc1", "fc2"])


@unittest.skipIf(_np is None, "numpy unavailable")
class SwiGLUOrderTests(unittest.TestCase):
    def _rows(self):
        return _np.arange(2 * P.FFN_HIDDEN_SIZE * 2, dtype=_np.float32).reshape(2 * P.FFN_HIDDEN_SIZE, 2)

    def test_gate_up_is_identity(self):
        rows = self._rows()
        self.assertTrue(_np.array_equal(P.reorder_swiglu_half(rows, "gate_up"), rows))

    def test_up_gate_swaps_halves(self):
        rows = self._rows()
        swapped = P.reorder_swiglu_half(rows, "up_gate")
        half = P.FFN_HIDDEN_SIZE
        self.assertTrue(_np.array_equal(swapped[:half], rows[half:]))
        self.assertTrue(_np.array_equal(swapped[half:], rows[:half]))

    def test_swap_is_an_involution(self):
        rows = self._rows()
        self.assertTrue(_np.array_equal(P.reorder_swiglu_half(P.reorder_swiglu_half(rows, "up_gate"), "up_gate"), rows))

    def test_wrong_row_count_rejected(self):
        with self.assertRaises(P.PikaBindingError):
            P.reorder_swiglu_half(_np.zeros((P.FFN_HIDDEN_SIZE, 2), dtype=_np.float32), "up_gate")


class SafetensorsHeaderTests(unittest.TestCase):
    def test_parses_a_synthetic_header(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "adapter.safetensors"
            digest = write_safetensors(path, good_header())
            header = P.read_safetensors_header(path)
            self.assertEqual(len(header["tensors"]), 24)
            self.assertEqual(header["metadata"]["rank"], "128")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

    def test_truncated_and_short_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            short = Path(temp) / "short.safetensors"
            short.write_bytes(b"\x00\x00")
            with self.assertRaises(P.PikaBindingError):
                P.read_safetensors_header(short)

            bogus = Path(temp) / "bogus.safetensors"
            bogus.write_bytes(struct.pack("<Q", 9999) + b"{}")
            with self.assertRaises(P.PikaBindingError):
                P.read_safetensors_header(bogus)

            notjson = Path(temp) / "notjson.safetensors"
            payload = b"not-json!"
            notjson.write_bytes(struct.pack("<Q", len(payload)) + payload)
            with self.assertRaises(P.PikaBindingError):
                P.read_safetensors_header(notjson)

    def test_header_conforms_to_spec(self):
        report = P.verify_header_against_spec({"tensors": good_header(), "metadata": good_header()["__metadata__"]}
                                              if False else
                                              (lambda h: {"tensors": {k: v for k, v in h.items() if k != "__metadata__"},
                                                          "metadata": h["__metadata__"]})(good_header()),
                                              spec())
        self.assertTrue(report["ok"], report["problems"])
        self.assertEqual(report["tensor_count"], 24)
        self.assertEqual(report["leaves_present"], sorted(P.DIFFUSERS_TO_NATIVE))

    def test_wrong_rank_shape_detected(self):
        header = good_header()
        tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        tensors["transformer_blocks.0.attn.to_q.lora_A.weight"]["shape"] = [64, P.HIDDEN_SIZE]
        report = P.verify_header_against_spec({"tensors": tensors, "metadata": header["__metadata__"]}, spec())
        self.assertFalse(report["ok"])
        self.assertTrue(any("shape:" in problem["item"] for problem in report["problems"]))

    def test_missing_targets_detected(self):
        header = good_header()
        tensors = {k: v for k, v in header.items() if k != "__metadata__" and "ff.net.2" not in k}
        report = P.verify_header_against_spec({"tensors": tensors, "metadata": header["__metadata__"]}, spec())
        self.assertFalse(report["ok"])
        self.assertTrue(any(problem["item"] == "target_modules" for problem in report["problems"]))

    def test_foreign_key_format_and_rank_metadata_detected(self):
        header = good_header()
        metadata = dict(header["__metadata__"])
        metadata["key_format"] = "minimax-h3-turbo"
        metadata["rank"] = "64"
        tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        report = P.verify_header_against_spec({"tensors": tensors, "metadata": metadata}, spec())
        self.assertFalse(report["ok"])
        items = {problem["item"] for problem in report["problems"]}
        self.assertIn("key_format", items)
        self.assertIn("metadata.rank", items)

    def test_full_file_check_enforces_sha256(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "adapter.safetensors"
            digest = write_safetensors(path, good_header())
            matching = P.PikaAdapterSpec(partition="fl2va", filename=str(path), sha256=digest,
                                         swiglu_order="gate_up", enforce_release_sha=False)
            report = P.verify_adapter_file(path, matching)
            self.assertTrue(report["sha256_ok"])
            self.assertTrue(report["ok"], report["problems"])

            wrong = P.PikaAdapterSpec(partition="fl2va", filename=str(path),
                                      sha256="0" * 64, swiglu_order="gate_up", enforce_release_sha=False)
            report = P.verify_adapter_file(path, wrong)
            self.assertFalse(report["sha256_ok"])
            self.assertFalse(report["ok"])


class TorchReaderGuardTests(unittest.TestCase):
    @unittest.skipIf(_torch is not None, "torch is present on this host")
    def test_torch_reader_reports_clearly_without_torch(self):
        with self.assertRaises(P.PikaBindingError) as raised:
            P.read_adapter_tensors_cpu("does-not-matter.safetensors")
        message = str(raised.exception)
        self.assertIn("torch", message)
        self.assertIn("Header-only", message)


class SummaryTests(unittest.TestCase):
    def test_summary_is_complete_and_json_serialisable(self):
        summary = P.binding_summary(P.fl2va_spec(swiglu_order="up_gate"))
        text = json.dumps(summary)
        self.assertIn("independent A", text)
        self.assertEqual(summary["spec"]["swiglu_order"], "up_gate")
        self.assertEqual(summary["peft_helper"]["r"], 128)
        self.assertTrue(summary["plan"]["entries"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

# =========================================================== real v322 header
REAL_HEADER_PATH = Path(
    "/private/tmp/h3-overlay-321-source.8CR79RRC/pika_fl2va_realheader_322.json"
)


class RealHeaderContractTests(unittest.TestCase):
    """Facts asserted from the real metadata, not from assumptions."""

    def test_pinned_constants_match_the_real_artifact(self):
        self.assertEqual(P.REAL_HEADER_TENSOR_COUNT, 624)
        self.assertEqual(P.REAL_HEADER_MODULE_COUNT, 312)
        self.assertEqual(P.REAL_HEADER_DTYPE, "F32")
        self.assertEqual(P.REAL_ALPHA, 128)
        self.assertEqual(P.REAL_BASE_REVISION, "42ed227ee7df40d41602854ae760620d6eb651fe")
        # fasth3_old_322.py: diffusers export is value-first, native fc1 gate-first.
        self.assertEqual(P.REAL_SWIGLU_ORDER, "up_gate")

    def test_swiglu_order_is_pinned_to_up_gate_for_the_real_artifact(self):
        spec = P.spec_from_real_header(_synthetic_header(blocks=2), full_census=False)
        self.assertEqual(spec.swiglu_order, "up_gate")
        plan = P.plan_binding(spec, adapter_keys(blocks=(0,), refiner=()))
        fc1 = [e for e in plan["entries"] if e["repack"] == "fc1_swiglu"]
        self.assertEqual(len(fc1), 2)  # A and B

    def test_weights_mapper_is_the_deployed_one(self):
        mapper = P.WEIGHTS_MAPPER_SUBSTR
        self.assertEqual(mapper["transformer_blocks."], "blocks.")
        self.assertEqual(mapper[".ff.net.0.proj."], ".mlp.fc1.")
        self.assertEqual(mapper[".lora_A.default."], ".lora_A.")
        self.assertEqual(P.native_key("transformer_blocks.7.ff.net.2.lora_B.default.weight"),
                         "blocks.7.mlp.fc2.lora_B.weight")
        self.assertEqual(P.native_key("token_refiner.refiner_blocks.1.attn.to_out.0.lora_A.default.weight"),
                         "token_refiner.blocks.1.attn.out_proj.lora_A.weight")

    def test_rank_is_derived_from_shapes(self):
        self.assertEqual(P.derive_rank(_synthetic_header(blocks=3)), 128)

    def test_rank_derivation_rejects_disagreement(self):
        header = _synthetic_header(blocks=1)
        for key, info in header.items():
            if key != "__metadata__" and ".lora_A." in key:
                info["shape"] = [64, info["shape"][1]]
                break
        with self.assertRaises(P.PikaBindingError):
            P.derive_rank(header)

    def test_validate_rejects_bf16_claim(self):
        header = _synthetic_header(blocks=2)
        for info in header.values():
            if isinstance(info, dict) and "dtype" in info:
                info["dtype"] = "BF16"
        report = P.validate_real_header(header)
        self.assertFalse(report["ok"])
        self.assertTrue(any(p["item"] == "dtype" for p in report["problems"]))

    def test_validate_rejects_foreign_base_revision(self):
        header = _synthetic_header(blocks=2)
        header["__metadata__"] = dict(header["__metadata__"], base_revision="0" * 40)
        report = P.validate_real_header(header)
        self.assertFalse(report["ok"])
        self.assertTrue(any(p["item"] == "base_revision" for p in report["problems"]))

    def test_validate_rejects_declared_rank_metadata(self):
        # The real artifact declares no rank/alpha/key_format; a header that does
        # is a different artifact and must not be silently accepted.
        header = _synthetic_header(blocks=2)
        header["__metadata__"] = dict(header["__metadata__"], rank="64")
        report = P.validate_real_header(header)
        self.assertFalse(report["ok"])
        self.assertTrue(any(p["item"] == "metadata.rank" for p in report["problems"]))


@unittest.skipIf(_np is None, "numpy unavailable: tensor construction needs it")
class ConversionTests(unittest.TestCase):
    def test_receipt_over_a_full_census_header(self):
        header = _synthetic_header(blocks=P.REAL_BLOCKS + P.REAL_REFINER_BLOCKS)
        receipt = P.conversion_receipt(header)
        self.assertTrue(receipt["header_ok"], receipt["problems"])
        self.assertEqual(receipt["tensor_count"], 624)
        self.assertEqual(receipt["module_count"], 312)
        self.assertEqual(set(receipt["per_target_module_counts"].values()), {52})
        self.assertEqual(len(receipt["fc1_modules"]), 52)
        self.assertEqual(receipt["dtype_candidate"], "float16")
        self.assertEqual(receipt["fc1_pack"]["slices"], ["gate", "value"])
        # Every ff.net.0.proj B is the only repacked tensor.
        repacked = [e for e in receipt["entries"] if e["repack"] == "swap_halves"]
        self.assertEqual(len(repacked), 52)
        self.assertTrue(all(e["leaf"] == "ff.net.0.proj" and e["side"] == "b" for e in repacked))

    def test_fc1_b_halves_are_swapped_value_first_to_gate_first(self):
        half = P.FFN_HIDDEN_SIZE
        if _np is not None:
            value = _np.full((half, 128), 1.0, dtype=_np.float32)
            gate = _np.full((half, 128), 2.0, dtype=_np.float32)
            diffusers_b = _np.concatenate([value, gate], axis=0)   # value-first
        else:  # pragma: no cover
            self.skipTest("numpy unavailable")
        native_b = P.convert_tensor("ff.net.0.proj", "b", diffusers_b)
        self.assertTrue(_np.array_equal(native_b[:half], gate))
        self.assertTrue(_np.array_equal(native_b[half:], value))
        # A is untouched.
        a = _np.ones((128, P.HIDDEN_SIZE), dtype=_np.float32)
        self.assertTrue(_np.array_equal(P.convert_tensor("ff.net.0.proj", "a", a), a))

    def test_build_manager_ready_produces_real_objects(self):
        header = _synthetic_header(blocks=2, refiner=1)
        library = _StubLibrary()
        bundle = P.build_manager_ready(
            library, header, _synthetic_loader(header), dtype="float16", verify=False
        )
        # 3 blocks x 6 targets = 18 modules; fc1 packed; qkv independent.
        self.assertEqual(len(bundle.loras), 18)
        self.assertEqual(len(bundle.fc1_packed), 3)
        self.assertEqual(len(bundle.qkv_independent), 9)
        self.assertEqual(bundle.dtype, "float16")
        self.assertEqual(bundle.spec.rank, 128)
        self.assertEqual(bundle.spec.swiglu_order, "up_gate")
        # fc1 receives gate-first halves and a replicated A.
        fc1 = next(iter(bundle.fc1_packed.values()))
        self.assertEqual(len(fc1.lora_a), 2)
        self.assertEqual(len(fc1.lora_b), 2)
        self.assertEqual(fc1.lora_alphas, [128, 128])
        self.assertEqual(fc1.scaling, [1.0, 1.0])
        self.assertTrue(_np.array_equal(fc1.lora_b[0], _np.full((P.FFN_HIDDEN_SIZE, 128), 2.0)))
        self.assertTrue(_np.array_equal(fc1.lora_b[1], _np.full((P.FFN_HIDDEN_SIZE, 128), 1.0)))
        # q/k/v are THREE SEPARATE objects with their own A.
        names = sorted(bundle.qkv_independent)
        self.assertTrue(any(n.endswith("attn.to_q") for n in names))
        self.assertTrue(any(n.endswith("attn.to_k") for n in names))
        self.assertTrue(any(n.endswith("attn.to_v") for n in names))
        self.assertEqual(len({id(w) for w in bundle.qkv_independent.values()}), 9)
        # out_proj / fc2 are plain single objects.
        self.assertTrue(any(n.endswith("mlp.fc2") for n in bundle.loras))
        self.assertTrue(any(n.endswith("attn.out_proj") for n in bundle.loras))

    def test_build_manager_ready_refuses_unknown_dtype(self):
        header = _synthetic_header(blocks=1)
        with self.assertRaises(P.PikaBindingError):
            P.build_manager_ready(_StubLibrary(), header, _synthetic_loader(header),
                                  dtype="bfloat16", verify=False)

    def test_build_manager_ready_refuses_invalid_header_by_default(self):
        header = _synthetic_header(blocks=1)
        header["__metadata__"] = dict(header["__metadata__"], base_revision="0" * 40)
        with self.assertRaises(P.PikaBindingError):
            P.build_manager_ready(_StubLibrary(), header, _synthetic_loader(header))

    def test_missing_side_is_rejected(self):
        header = _synthetic_header(blocks=1)
        for key in list(header):
            if key.endswith(".lora_B.default.weight"):
                del header[key]
                break
        with self.assertRaises(P.PikaBindingError):
            P.build_manager_ready(_StubLibrary(), header, _synthetic_loader(header), verify=False)


@unittest.skipUnless(REAL_HEADER_PATH.exists(), "real v322 header not present on this host")
class RealArtifactTests(unittest.TestCase):
    """Runs the converter against the actual artifact metadata."""

    @classmethod
    def setUpClass(cls):
        cls.header = json.loads(REAL_HEADER_PATH.read_text(encoding="utf-8"))

    def test_real_header_validates(self):
        report = P.validate_real_header(self.header)
        self.assertTrue(report["ok"], report["problems"])
        self.assertEqual(report["rank"], 128)
        self.assertEqual(report["module_count"], 312)
        self.assertEqual(report["tensor_count"], 624)
        self.assertEqual(report["base_revision"], P.REAL_BASE_REVISION)

    def test_real_conversion_receipt(self):
        receipt = P.conversion_receipt(self.header)
        self.assertTrue(receipt["header_ok"], receipt["problems"])
        self.assertEqual(receipt["module_count"], 312)
        self.assertEqual(receipt["dtype_source"], "F32")
        self.assertEqual(receipt["dtype_candidate"], "float16")
        self.assertEqual(receipt["swiglu_order"], "up_gate")
        self.assertEqual(len(receipt["fc1_modules"]), 52)
        self.assertEqual(receipt["fc1_modules"][0], "blocks.0.mlp.fc1")
        self.assertIn("token_refiner.blocks.1.mlp.fc2", {e["native_module"] for e in receipt["entries"]})
        self.assertEqual(len(receipt["entries"]), 624)

    def test_real_spec_is_derived_not_declared(self):
        spec = P.spec_from_real_header(self.header)
        self.assertEqual(spec.rank, 128)         # derived from shapes
        self.assertEqual(spec.alpha, 128)        # publisher manifest
        self.assertEqual(spec.swiglu_order, "up_gate")
        self.assertEqual(spec.key_format, "diffusers-peft")

    @unittest.skipIf(_np is None, "numpy unavailable")
    def test_real_manager_ready_conversion_runs(self):
        # Same executable path, but with header-shaped stand-ins instead of the
        # F32 payload (which is not on this host).
        bundle = P.build_manager_ready(
            _StubLibrary(), self.header, _header_shaped_loader(self.header), dtype="float16"
        )
        self.assertEqual(len(bundle.loras), 312)
        self.assertEqual(len(bundle.fc1_packed), 52)
        self.assertEqual(len(bundle.qkv_independent), 156)
        self.assertEqual(bundle.dtype, "float16")
        self.assertEqual(len(bundle.converted_tensor_names), 624)


# ------------------------------------------------------------------- helpers
_SHORT_TO_LEAF = {
    "to_q": "attn.to_q", "to_k": "attn.to_k", "to_v": "attn.to_v",
    "to_out.0": "attn.to_out.0", "ff.net.0.proj": "ff.net.0.proj", "ff.net.2": "ff.net.2",
}


def _synthetic_header(blocks: int = 1, refiner: int = 0) -> dict:
    """A header with the real artifact's metadata and shape rules."""
    header: dict = {
        "__metadata__": {
            "format": "pt",
            "base_model": P.REAL_BASE_MODEL,
            "base_revision": P.REAL_BASE_REVISION,
        }
    }
    prefixes = [f"transformer_blocks.{i}" for i in range(blocks)]
    prefixes += [f"token_refiner.refiner_blocks.{i}" for i in range(refiner)]
    for prefix in prefixes:
        for leaf in _SHORT_TO_LEAF.values():
            input_dim, output_dim = P.TARGET_DIMS[leaf]
            header[f"{prefix}.{leaf}.lora_A.default.weight"] = {
                "dtype": P.REAL_HEADER_DTYPE, "shape": [128, input_dim], "data_offsets": [0, 0]
            }
            header[f"{prefix}.{leaf}.lora_B.default.weight"] = {
                "dtype": P.REAL_HEADER_DTYPE, "shape": [output_dim, 128], "data_offsets": [0, 0]
            }
    return header


def _synthetic_loader(header: dict):
    """Values encode the layout so the gate/up swap is observable."""

    def load(key: str):
        assert _np is not None, "numpy required"
        info = header[key]
        shape = tuple(info["shape"])
        if ".lora_A." in key:
            return _np.ones(shape, dtype=_np.float32)
        if ".ff.net.0.proj.lora_B." in key:
            half = P.FFN_HIDDEN_SIZE
            return _np.concatenate(
                [_np.full((half, 128), 1.0, dtype=_np.float32),      # value-first
                 _np.full((half, 128), 2.0, dtype=_np.float32)],
                axis=0,
            )
        return _np.zeros(shape, dtype=_np.float32)

    return load


def _header_shaped_loader(header: dict):
    """Allocate header-shaped stand-ins; never touches the F32 payload."""

    def load(key: str):
        assert _np is not None, "numpy required"
        return _np.zeros(tuple(header[key]["shape"]), dtype=_np.float16)

    return load


class _StubLibrary:
    """Captures the constructor calls so the manager-ready path is testable torch-free."""

    class LoRALayerWeights:
        def __init__(self, *, module_name, rank, lora_alpha, lora_a, lora_b, scaling=None):
            self.module_name = module_name
            self.rank = rank
            self.lora_alpha = lora_alpha
            self.lora_a = lora_a
            self.lora_b = lora_b
            self.scaling = lora_alpha / rank if scaling is None else scaling

    class PackedLoRALayerWeights:
        def __init__(self, *, module_name, rank, lora_alphas, lora_a, lora_b, scaling=None):
            self.module_name = module_name
            self.rank = rank
            self.lora_alphas = list(lora_alphas)
            self.lora_a = list(lora_a)
            self.lora_b = list(lora_b)
            self.scaling = list(scaling) if scaling is not None else [1.0] * len(lora_alphas)
