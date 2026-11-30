"""Torch-free tests for the real-manager canary.

The NPU path itself is not executed here (no torch, no 910A). What is tested is
everything that must be right *before* it may touch a device: in-place SHA
enforcement, the real census audit, the oracle algebra, the declared F32->FP16
measurement, and the fail-closed behaviour of the CLI itself.
"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import pika_peft_dynamic as P  # noqa: E402
import pika_real_manager_canary as C  # noqa: E402

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

REAL_HEADER_PATH = Path(
    "/private/tmp/h3-overlay-321-source.8CR79RRC/pika_fl2va_realheader_322.json"
)


def write_safetensors(path: Path, header: dict, payload: bytes = b"") -> None:
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def tiny_header(blocks: int = 1) -> dict:
    """A well-formed small header (metadata + shape rules), not the full census."""
    header = {
        "__metadata__": {"base_model": P.REAL_BASE_MODEL, "base_revision": P.REAL_BASE_REVISION}
    }
    for index in range(blocks):
        prefix = f"transformer_blocks.{index}"
        for leaf in P.MANIFEST_TO_DIFFUSERS_LEAF.values():
            input_dim, output_dim = P.TARGET_DIMS[leaf]
            header[f"{prefix}.{leaf}.lora_A.default.weight"] = {
                "dtype": "F32", "shape": [128, input_dim]
            }
            header[f"{prefix}.{leaf}.lora_B.default.weight"] = {
                "dtype": "F32", "shape": [output_dim, 128]
            }
    return header


class ArtifactIntegrityTests(unittest.TestCase):
    def test_sha_matches_and_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "adapter.safetensors"
            write_safetensors(path, tiny_header())
            digest = C.sha256_file(path)
            self.assertEqual(C.require_exact_artifact(path, digest), digest)
            with self.assertRaises(ValueError) as raised:
                C.require_exact_artifact(path, "0" * 64)
            self.assertIn("will not bind a different artifact", str(raised.exception))

    def test_missing_artifact_is_refused(self):
        with self.assertRaises(FileNotFoundError):
            C.require_exact_artifact(Path("/nonexistent/adapter.safetensors"), "0" * 64)

    def test_pinned_constants(self):
        self.assertEqual(C.PIKA_ADAPTER_SHA256, "8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327")
        self.assertEqual(C.EXPECTED_MODULE_COUNT, 312)
        self.assertEqual(C.EXPECTED_FC1_COUNT, 52)
        self.assertEqual(C.EXPECTED_BLOCKS, 52)
        self.assertEqual(C.SOURCE_DTYPE, "float32")
        self.assertEqual(C.COMPUTE_DTYPE, "float16")
        self.assertEqual(C.CANARY_SCOPE, "actual_omni_dynamic_manager_first_grouped_qkv_only_not_e2e")


class CensusAuditTests(unittest.TestCase):
    def test_rejects_a_header_that_is_not_the_full_census(self):
        with self.assertRaises(ValueError) as raised:
            C.audit_conversion(tiny_header(blocks=1))
        self.assertIn("contract", str(raised.exception))

    def test_rejects_a_foreign_base_revision(self):
        header = tiny_header()
        header["__metadata__"] = dict(header["__metadata__"], base_revision="0" * 40)
        with self.assertRaises(ValueError):
            C.audit_conversion(header)


@unittest.skipUnless(REAL_HEADER_PATH.exists(), "real v322 header not present on this host")
class RealCensusTests(unittest.TestCase):
    """Runs against the actual artifact metadata."""

    @classmethod
    def setUpClass(cls):
        cls.audit = C.audit_conversion(json.loads(REAL_HEADER_PATH.read_text(encoding="utf-8")))

    def test_exact_census(self):
        audit = self.audit
        self.assertEqual(audit["module_count"], 312)
        self.assertEqual(audit["fc1_count"], 52)
        self.assertEqual(audit["block_count"], 52)
        self.assertEqual(audit["rank"], 128)
        self.assertEqual(audit["alpha"], 128)

    def test_swiglu_order_is_the_pinned_up_gate(self):
        self.assertEqual(self.audit["swiglu_order"], "up_gate")

    def test_no_merged_qkv_module_survives_conversion(self):
        receipt = self.audit["receipt"]
        modules = {entry["native_module"] for entry in receipt["entries"]}
        self.assertFalse(any(name.endswith(".attn.qkv_proj") for name in modules))
        # Three separate qkv module names per block.
        for leaf in ("attn.to_q", "attn.to_k", "attn.to_v"):
            self.assertEqual(sum(1 for name in modules if name.endswith(leaf)), 52)


@unittest.skipIf(_np is None, "numpy unavailable")
class OracleTests(unittest.TestCase):
    def _factors(self, rows=4, rank=8, out=16, seed=0):
        rng = _np.random.default_rng(seed)
        x = rng.standard_normal((rows, rank)).astype(_np.float16)
        a = rng.standard_normal((128, rank)).astype(_np.float16)
        b = rng.standard_normal((out, 128)).astype(_np.float16)
        base = _np.zeros((rows, out), dtype=_np.float16)
        return x, a, b, base

    def test_delta_is_b_times_a_times_x(self):
        x, a, b, _ = self._factors()
        got = C.lora_delta(x.astype(_np.float32), a.astype(_np.float32), b.astype(_np.float32))
        expected = (x.astype(_np.float32) @ a.astype(_np.float32).T) @ b.astype(_np.float32).T
        self.assertTrue(_np.array_equal(got, expected))

    def test_oracle_shapes_and_dtype(self):
        x, a, b, base = self._factors()
        fp16, f32 = C.fp16_oracle(base, x, a, b)
        self.assertEqual(fp16.shape, (4, 16))
        self.assertEqual(fp16.dtype, _np.float16)
        self.assertEqual(f32.dtype, _np.float16)

    def test_identical_inputs_show_no_declared_delta(self):
        x, a, b, base = self._factors()
        fp16, _ = C.fp16_oracle(base, x, a, b)
        delta = C.declared_dtype_delta(fp16, fp16)
        self.assertEqual(delta["max_abs"], 0.0)
        self.assertEqual(delta["words_differing"], 0)

    def test_fp16_intermediates_cost_is_never_silently_zero(self):
        # The FP16 oracle rounds intermediates while the F32 reference rounds once
        # at the end, so the measured cost must be strictly positive -- reporting
        # zero here would mean the declaration is fake.
        x, a, b, _ = self._factors(seed=5)
        fp16, f32 = C.fp16_oracle(_np.zeros((4, 16), dtype=_np.float16), x, a, b)
        delta = C.declared_dtype_delta(fp16, f32)
        self.assertGreater(delta["words_differing"], 0)

    def test_f32_to_f16_cost_is_measured_and_declared(self):
        x, a, b, _ = self._factors(seed=3)
        fp16, _ = C.fp16_oracle(_np.zeros((4, 16), dtype=_np.float16), x, a, b)
        # An honest F32 reference: same algebra without FP16 rounding.
        reference = (x.astype(_np.float32) @ a.astype(_np.float32).T) @ b.astype(_np.float32).T
        delta = C.declared_dtype_delta(fp16, reference.astype(_np.float16))
        for key in ("declared", "elements", "max_abs", "mean_abs", "words_differing"):
            self.assertIn(key, delta)
        self.assertIn("F32", delta["declared"])
        self.assertIn("FP16", delta["declared"])
        self.assertEqual(delta["elements"], 64)
        self.assertGreater(delta["max_abs"], 0.0)      # the cost is real and reported
        self.assertLess(delta["max_abs"], 1.0)         # and bounded, not catastrophic


class FailClosedTests(unittest.TestCase):
    def test_guarded_imports_explain_that_this_is_not_a_mock_path(self):
        with patch.dict(sys.modules, {'torch_npu':None}), self.assertRaises(RuntimeError) as raised:
            C._guarded_imports()
        message = str(raised.exception)
        self.assertIn("real 910A runtime", message)
        self.assertIn("not a CPU/mock path", message)

    def test_cli_writes_a_failed_receipt_and_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            adapter = root / "adapter.safetensors"
            write_safetensors(adapter, tiny_header())
            base = root / "base.safetensors"
            write_safetensors(base, {"blocks.0.attn.qkv_proj.weight": {"dtype": "BF16", "shape": [21504, 5376]}})
            out = root / "receipt.json"
            code = C.main([
                "--expect-host", "ascend58",
                "--adapter", str(adapter),
                "--base-shard", str(base),
                "--base-shard-sha256", C.sha256_file(base),
                "--out", str(out),
            ])
            self.assertEqual(code, 1)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(report["passed"])
            self.assertFalse(report["full_dit_executed"])
            self.assertTrue(report["scope_not_deployment"])
            self.assertEqual(report["scope"], C.CANARY_SCOPE)
            self.assertIn("named approved 910A host", report["error"])

    def test_cli_refuses_an_existing_receipt_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            existing = root / "receipt.json"
            existing.write_text("{}", encoding="utf-8")
            with self.assertRaises(SystemExit):
                C.main([
                    "--expect-host", "ascend58",
                    "--adapter", str(root / "a.safetensors"),
                    "--base-shard", str(root / "b.safetensors"),
                    "--base-shard-sha256", "0" * 64,
                    "--out", str(existing),
                ])

    def test_report_never_claims_more_than_it_ran(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            adapter = root / "adapter.safetensors"
            write_safetensors(adapter, tiny_header())
            base = root / "base.safetensors"
            write_safetensors(base, {})
            out = root / "receipt.json"
            C.main([
                "--expect-host", "ascend58",
                "--adapter", str(adapter),
                "--base-shard", str(base),
                "--base-shard-sha256", C.sha256_file(base),
                "--out", str(out),
            ])
            report = json.loads(out.read_text(encoding="utf-8"))
            for flag in ("full_dit_executed", "runtime_weight_offload", "scope_not_deployment"):
                if flag in report:
                    self.assertFalse(report[flag] and flag != "scope_not_deployment")
            self.assertFalse(report.get("passed", False))


class ContractWiringTests(unittest.TestCase):
    def test_canary_uses_the_audited_mapping_module(self):
        source = (PACKAGE_DIR / "pika_real_manager_canary.py").read_text(encoding="utf-8")
        for required in (
            "import pika_peft_dynamic as P",
            "P.validate_real_header",
            "P.spec_from_real_header",
            "P.conversion_receipt",
            "P.convert_tensor",
            "P.WEIGHTS_MAPPER_SUBSTR",
            "stacked_params_mapping",
            "DiffusionLoRAManager",
            "set_active_adapter",
        ):
            self.assertIn(required, source)

    def test_canary_does_not_contain_a_mock_or_predictor(self):
        source = (PACKAGE_DIR / "pika_real_manager_canary.py").read_text(encoding="utf-8")
        for banned in ("fake", "stub", "placeholder", "Dummy", "TODO", "FIXME"):
            self.assertNotIn(banned, source)

    def test_canary_targets_only_the_first_grouped_qkv(self):
        self.assertEqual(C.QKV_PREFIX, "transformer.blocks.0.attn.qkv_proj")
        source = (PACKAGE_DIR / "pika_real_manager_canary.py").read_text(encoding="utf-8")
        self.assertIn("first_grouped_qkv_only", C.CANARY_SCOPE)
        self.assertIn("no fc1 numeric claim is made", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)