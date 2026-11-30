"""Tests for the private runtime overlay (pure CPU; no torch, no vLLM, no weights)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
os.environ.setdefault("H3_OVERLAY_AUDIT_DIR", "/private/tmp/h3-overlay-321-source.8CR79RRC")

from runtime_overlay import (  # noqa: E402
    convert, delta_report, manifest, mapping as m, overlay, proof, smoke_cpu,
)


AUDIT = Path(os.environ["H3_OVERLAY_AUDIT_DIR"])


class ManifestTests(unittest.TestCase):
    def test_literal_digests_are_full_sha256(self):
        for name, digest in manifest.AUDIT_DIGESTS.items():
            self.assertRegex(digest, r"^[0-9a-f]{64}$", name)
        self.assertTrue(manifest.readiness()["verified_deployment"])

    @unittest.skipUnless(AUDIT.is_dir(), "owner audit copy not present")
    def test_audit_tree_matches_literal_pins(self):
        report = manifest.verify_audit_dir(AUDIT)
        self.assertTrue(report["all_exact"], report["mismatched"] or report["missing"])
        conflicts = report["quoted_prefix_conflicts"]
        self.assertEqual([item["role"] for item in conflicts], ["deployed_pipeline"])
        self.assertFalse(AUDIT.joinpath("pipeline_old.py").read_bytes().hex().startswith("b4e071b"))


class DeltaTests(unittest.TestCase):
    @unittest.skipUnless(AUDIT.is_dir(), "owner audit copy not present")
    def test_delta_established_from_code(self):
        report = delta_report.analyse(AUDIT)
        self.assertTrue(report["verification"]["all_exact"])
        self.assertTrue(all(item["match"] for item in report["reference_constants"].values()))
        missing = report["old_has_missing"]["missing_in_old"]
        for needle in ("_TURBO_ADALN_TARGET_DIMS", "_ALPHA_SUFFIX",
                       "_TURBO_V1_2_8STEP_FILENAME", "_TURBO_TIME_EMBED_DIM"):
            self.assertIn(needle, missing)
        # The deployed loader already has what the overlay reuses.
        reusable = report["old_has_missing"]["reusable_by_overlay"]
        for needle in ("_pack_h3_turbo_fc1", "_select_turbo_file", "TurboSpec"):
            self.assertIn(needle, reusable)
        self.assertIn("per-layer override required", report["mixed_rank"]["verdict"])
        self.assertGreaterEqual(len(report["mixed_rank"]["host_checks"]), 3)

    @unittest.skipUnless(AUDIT.is_dir(), "owner audit copy not present")
    def test_public_reference_sha_is_the_announced_one(self):
        digest = manifest.digest(AUDIT / "new" / "lora.py")
        self.assertEqual(
            digest, "77cadbd7790a486b381753da69716750084553646fc4606d48b14396672be170"
        )


class OverlayActivationTests(unittest.TestCase):
    def _module(self):
        return proof.make_stub_module(lambda name: proof.build_checkpoint(m.V1_2_8STEP_FILENAME))

    def test_install_is_idempotent_and_uninstall_restores(self):
        module = self._module()
        before = set(vars(module))
        overlay.install(module, ops=proof.MetaOps())
        self.assertTrue(overlay.installed())
        self.assertTrue(overlay.install(module, ops=proof.MetaOps())["already"])
        overlay.uninstall()
        self.assertFalse(overlay.installed())
        self.assertTrue(set(vars(module)) >= before)

    def test_v1_2_shift_is_corrected_on_the_deployed_parser(self):
        module = self._module()
        overlay.install(module, ops=proof.MetaOps())
        try:
            self.assertEqual(module.parse_turbo_filename(m.V1_0_4STEP_FILENAME).video_shift, 6.0)
            self.assertEqual(module.parse_turbo_filename(m.V1_2_8STEP_FILENAME).video_shift, 12.0)
            self.assertIsNone(module.parse_turbo_filename("minimax_h3_fl2v_turbo_8step_v1.1_768p_bf16.safetensors"))
        finally:
            overlay.uninstall()

    def test_loader_returns_mixed_ranks_and_reuses_deployed_packer(self):
        module = self._module()
        overlay.install(module, ops=proof.MetaOps())
        try:
            model, peft, spec = module.load_minimax_h3_turbo_lora(
                partition="fl2va",
                lora_request=SimpleNamespace(path=m.V1_2_8STEP_FILENAME, lora_int_id=3),
                lora_path=m.V1_2_8STEP_FILENAME,
                dtype=None,
            )
            adaln = [w for name, w in model.loras.items() if "adaln_proj.linear" in name]
            self.assertEqual(len(adaln), 51)
            self.assertTrue(all(w.rank == 16 and abs(w.lora_alpha - 16) < 1e-9 for w in adaln))
            self.assertEqual(sum(1 for w in model.loras.values() if isinstance(w, proof.StubPacked)), 52)
            self.assertTrue(module._packer_called)
        finally:
            overlay.uninstall()

    def test_capability_error_lists_missing_symbols(self):
        broken = SimpleNamespace()
        with self.assertRaises(overlay.CapabilityError) as caught:
            overlay.install(broken)
        self.assertIn("TurboSpec", str(caught.exception))
        self.assertTrue(overlay.probe_module(broken)["missing"])

    def test_unsupported_offload_is_refused(self):
        module = self._module()
        overlay.install(module, ops=proof.MetaOps())
        try:
            with self.assertRaises(ValueError):
                module.load_minimax_h3_turbo_lora(
                    partition="fl2va",
                    lora_request=SimpleNamespace(path=m.V1_2_8STEP_FILENAME, lora_int_id=4),
                    lora_path=m.V1_2_8STEP_FILENAME,
                    dtype=None,
                    unsupported_offload_mode="cpu",
                )
        finally:
            overlay.uninstall()


class _ShapeTensor:
    def __init__(self, shape):
        self.shape = tuple(shape)

    def chunk(self, parts, dim=0):
        step = self.shape[0] // parts
        return tuple(_ShapeTensor((step, *self.shape[1:])) for _ in range(parts))

    def contiguous(self):
        return self


class _Plain:
    def __init__(self, rank=128, in_dim=8, out_dim=8):
        self.rank = rank
        self.lora_alpha = float(rank)
        self.scaling = 1.0
        self.lora_a = _ShapeTensor((rank, in_dim))
        self.lora_b = _ShapeTensor((out_dim, rank))


class _Packed:
    """Mirrors vLLM PackedLoRALayerWeights: per-half lists, not tensors."""

    def __init__(self, rank=128, in_dim=8, out_dim=8):
        self.rank = rank
        self.lora_alphas = [float(rank), float(rank)]
        self.scaling = [1.0, 1.0]
        self.lora_a = [_ShapeTensor((rank, in_dim)), _ShapeTensor((rank, in_dim))]
        half = out_dim // 2
        self.lora_b = [_ShapeTensor((half, rank)), _ShapeTensor((half, rank))]


def _fake_loras(modules=312, adaln=0):
    loras = {}
    for index in range(modules - adaln):
        tail = "mlp.fc1" if index % 6 == 0 else "attn.to_q"
        loras[f"blocks.{index}.{tail}"] = _Packed() if tail == "mlp.fc1" else _Plain()
    for index in range(adaln - 1):   # 50 block AdaLN modules
        loras[f"blocks.{50 + index}.adaln_proj.linear"] = _Plain(rank=16)
    if adaln:                        # + the output-norm AdaLN module
        loras["final_layer.adaln_proj.linear"] = _Plain(rank=16)
    return loras


class SmokeEvaluatorTests(unittest.TestCase):
    """The exact failure the lead predicted: packed fc1 lists vs .shape."""

    def _spec(self, steps, video, audio):
        from types import SimpleNamespace
        return SimpleNamespace(denoise_steps=steps, video_shift=video,
                               audio_shift=audio, rank=128, alpha=128.0)

    def test_v1_2_packed_lists_are_accepted(self):
        loras = _fake_loras(modules=363, adaln=51)
        checks = smoke_cpu.evaluate(loras, self._spec(8, 12.0, 3.0),
                                   smoke_cpu.EXPECTATIONS[m.V1_2_8STEP_FILENAME])
        self.assertTrue(all(checks.values()), checks)

    def test_v1_0_has_no_adaln_branch(self):
        loras = _fake_loras(modules=312, adaln=0)
        checks = smoke_cpu.evaluate(loras, self._spec(4, 6.0, 3.0),
                                   smoke_cpu.EXPECTATIONS[m.V1_0_4STEP_FILENAME])
        self.assertTrue(all(checks.values()), checks)
        self.assertNotIn("adaln_rank_16", checks)

    def test_packed_container_with_tensors_is_rejected(self):
        loras = _fake_loras(modules=363, adaln=51)
        packed_key = next(k for k in loras if k.endswith(".mlp.fc1"))
        bad = _Plain()          # a packed module exposing tensors instead of lists
        del bad.scaling
        loras[packed_key] = bad
        checks = smoke_cpu.evaluate(loras, self._spec(8, 12.0, 3.0),
                                   smoke_cpu.EXPECTATIONS[m.V1_2_8STEP_FILENAME])
        self.assertFalse(checks["fc1_packed_shape"])

    def test_wrong_flavor_is_caught(self):
        checks = smoke_cpu.evaluate(_fake_loras(modules=312, adaln=0),
                                   self._spec(4, 6.0, 3.0),
                                   smoke_cpu.EXPECTATIONS[m.V1_2_8STEP_FILENAME])
        self.assertFalse(checks["module_count"])


class ProofTests(unittest.TestCase):
    def test_cpu_proof_passes(self):
        self.assertEqual(proof.Proof().run(), 0)


if __name__ == "__main__":
    unittest.main()