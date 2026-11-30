"""Tests for binding the Pika adapter onto the native grouped-kernel model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import pika_native_lora_binding as B  # noqa: E402

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


class ArchitectureTests(unittest.TestCase):
    def test_quantities_are_self_consistent(self):
        B.ARCH.validate()
        self.assertEqual(B.ARCH.qkv_out, 3 * 7168)
        self.assertEqual(B.ARCH.num_query_groups * B.ARCH.heads_per_group * B.ARCH.head_dim, 7168)
        self.assertEqual(B.ARCH.qkv_out, 56 * 3 * 128)

    def test_mismatched_architecture_is_rejected(self):
        with self.assertRaises(B.AdapterBindingError):
            B.NativeH3Arch(num_query_groups=32).validate()


@unittest.skipIf(_np is None, "numpy unavailable")
class QKVRegroupTests(unittest.TestCase):
    def _matrices(self, cols=4):
        base = _np.arange(B.ARCH.attention_inner_size * cols, dtype=_np.float32).reshape(
            B.ARCH.attention_inner_size, cols
        )
        return base, base + 1e6, base + 2e6

    def test_grouped_width(self):
        q, k, v = self._matrices()
        grouped = B.regroup_qkv_lora_b(q, k, v)
        self.assertEqual(grouped.shape, (B.ARCH.qkv_out, 4))

    def test_per_group_interleave_not_concatenation(self):
        q, k, v = self._matrices()
        grouped = B.regroup_qkv_lora_b(q, k, v)
        rows = B.ARCH.qkv_group_rows
        self.assertTrue(_np.array_equal(grouped[0:rows], q[0:rows]))
        self.assertTrue(_np.array_equal(grouped[rows:2 * rows], k[0:rows]))
        self.assertTrue(_np.array_equal(grouped[2 * rows:3 * rows], v[0:rows]))
        # A plain concatenation would put all q rows first; it must not.
        self.assertFalse(_np.array_equal(grouped[: B.ARCH.attention_inner_size], q))

    def test_round_trip(self):
        q, k, v = self._matrices()
        q2, k2, v2 = B.ungroup_qkv_lora_b(B.regroup_qkv_lora_b(q, k, v))
        self.assertTrue(_np.array_equal(q, q2))
        self.assertTrue(_np.array_equal(k, k2))
        self.assertTrue(_np.array_equal(v, v2))

    def test_wrong_row_count_rejected(self):
        q, _, v = self._matrices()
        with self.assertRaises(B.AdapterBindingError):
            B.regroup_qkv_lora_b(q[:-1], q, v)


@unittest.skipIf(_np is None, "numpy unavailable")
class ASharingGateTests(unittest.TestCase):
    def test_identical_a_passes(self):
        a = _np.ones((128, 5376), dtype=_np.float32)
        self.assertTrue(B.verify_qkv_a_shared(a, a.copy(), a.copy()))

    def test_differing_a_is_refused_not_averaged(self):
        a = _np.ones((128, 5376), dtype=_np.float32)
        with self.assertRaises(B.AdapterBindingError) as raised:
            B.verify_qkv_a_shared(a, a + 1e-6, a)
        message = str(raised.exception)
        self.assertIn("single A", message)
        self.assertIn("explicit decision", message)

    def test_shape_mismatch_rejected(self):
        a = _np.ones((128, 5376), dtype=_np.float32)
        with self.assertRaises(B.AdapterBindingError):
            B.verify_qkv_a_shared(a, a, _np.ones((64, 5376), dtype=_np.float32))


class KeyTranslationTests(unittest.TestCase):
    def _keys(self, blocks=(0, 49)):
        keys = []
        for blk in blocks:
            for mod in ("to_q", "to_k", "to_v"):
                keys += [f"transformer.blocks.{blk}.{mod}.lora_A.weight",
                         f"transformer.blocks.{blk}.{mod}.lora_B.weight"]
            keys += [
                f"transformer.blocks.{blk}.to_out.0.lora_A.weight",
                f"transformer.blocks.{blk}.to_out.0.lora_B.weight",
                f"transformer.blocks.{blk}.ff.net.0.proj.lora_A.weight",
                f"transformer.blocks.{blk}.ff.net.0.proj.lora_B.weight",
                f"transformer.blocks.{blk}.ff.net.2.lora_A.weight",
                f"transformer.blocks.{blk}.ff.net.2.lora_B.weight",
            ]
        return keys

    def test_all_adapter_keys_map(self):
        result = B.translate_adapter_keys(self._keys())
        self.assertEqual(result["unmapped"], [])
        self.assertEqual(len(result["mapped"]), len(self._keys()))

    def test_direct_suffixes(self):
        result = B.translate_adapter_keys(self._keys(blocks=(3,)))
        mapped = result["mapped"]
        self.assertEqual(mapped["transformer.blocks.3.to_out.0.lora_B.weight"],
                         "transformer.blocks.3.attn.out_proj.lora_B.weight")
        self.assertEqual(mapped["transformer.blocks.3.ff.net.0.proj.lora_B.weight"],
                         "transformer.blocks.3.mlp.fc1.lora_B.weight")
        self.assertEqual(mapped["transformer.blocks.3.ff.net.2.lora_A.weight"],
                         "transformer.blocks.3.mlp.fc2.lora_A.weight")

    def test_qkv_maps_to_one_grouped_projection_and_needs_repack(self):
        result = B.translate_adapter_keys(self._keys(blocks=(5,)))
        # Only B rows are interleaved. A is not repacked: it must instead be
        # verified identical across q/k/v (tracked separately, see ASharingGateTests).
        self.assertEqual(set(result["needs_repack"]),
                         {"transformer.blocks.5.attn.qkv_proj.lora_B.weight"})
        self.assertEqual(set(result["qkv_a_sharing_required"]),
                         {"transformer.blocks.5.attn.qkv_proj.lora_A.weight"})
        a_targets = {
            result["mapped"][k] for k in result["mapped"]
            if "to_q.lora_A" in k or "to_k.lora_A" in k or "to_v.lora_A" in k
        }
        self.assertEqual(a_targets, {"transformer.blocks.5.attn.qkv_proj.lora_A.weight"})
        self.assertEqual(len(result["qkv_a_sharing_required"]), 1)

    def test_partial_qkv_group_is_not_mapped(self):
        keys = ["transformer.blocks.0.to_q.lora_A.weight", "transformer.blocks.0.to_q.lora_B.weight"]
        result = B.translate_adapter_keys(keys)
        self.assertEqual(result["mapped"], {})
        self.assertEqual(len(result["unmapped"]), 2)

    def test_unknown_keys_are_reported_not_dropped(self):
        result = B.translate_adapter_keys(["transformer.blocks.0.norm.weight"])
        self.assertEqual(result["unmapped"], ["transformer.blocks.0.norm.weight"])


class FitAssessmentTests(unittest.TestCase):
    def test_pika_fl2va_is_not_bindable_through_the_native_loader(self):
        fit = B.fit_pika_fl2va()
        self.assertFalse(fit.bindable)
        gates = {blocker["gate"] for blocker in fit.blockers}
        self.assertEqual(gates, {"filename", "lora_rank", "lora_alpha", "base_schedule_steps"})

    def test_each_blocker_states_the_native_requirement(self):
        for blocker in B.fit_pika_fl2va().blockers:
            self.assertIn("native_requirement", blocker)
            self.assertIn("adapter", blocker)
            self.assertTrue(blocker["why"])

    def test_flashgen_shaped_adapter_would_pass_the_loader(self):
        fit = B.assess_adapter_fit(
            filename=B.ARCH.native_filename, rank=64, alpha=64, inference_steps=4, partition="t2va",
            target_suffixes=("to_out.0", "ff.net.0.proj", "ff.net.2"),
        )
        self.assertTrue(fit.bindable, fit.blockers)

    def test_ref2va_is_rejected_by_the_native_loader(self):
        fit = B.assess_adapter_fit(
            filename=B.ARCH.native_filename, rank=64, alpha=64, inference_steps=4, partition="ref2va",
            target_suffixes=("to_out.0",),
        )
        self.assertIn("partition", {blocker["gate"] for blocker in fit.blockers})

    def test_binding_path_names_the_decisions(self):
        path = " ".join(B.binding_path_ahead()).lower()
        for expected in ("loader", "base_schedule", "q/k/v", "rank 128", "ref2va"):
            self.assertIn(expected, path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
