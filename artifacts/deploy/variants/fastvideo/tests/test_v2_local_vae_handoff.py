"""CPU-only proof of the exact public V2 resolver with synthetic local assets."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import v2_local_vae_handoff as handoff
import v2_stage_contract as stage


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, data):
    path.write_bytes(json.dumps(data).encode("utf-8"))
    return sha256(path.read_bytes())


def source_specs(source, downloader):
    # Execute the actual method/class ASTs (including their decorators), but not
    # the runtime imports. Only the unused schedule constructor and variant
    # markers have stubs; deepcopy/substituting resolver logic would hide drift.
    module = ModuleType("_public_fasth3_checkpoint_resolver_fixture")
    module.__dict__.update(
        dataclass=dataclass, Path=Path, ClassVar=ClassVar, json=json,
        DMD2SigmaSchedule=SimpleNamespace(from_positions=lambda positions: positions),
        FASTH3_BASE_MODEL=stage.BASE_REPO, FASTH3_OMNI=object(), FASTH3_V2=object(),
        download_weights_from_hf_specific=downloader,
    )
    assigned = {"FASTH3_V2_MODEL_ID", "FASTH3_V2_BASE_SCHEDULE", "FASTH3_V2_NATIVE_VAE_REVISION"}
    classes = {"FastH3CheckpointSpec", "FastH3OmniCheckpointSpec"}
    tree = ast.parse(source, filename=handoff.NATIVE_PATH)
    tree.body = [node for node in tree.body if (
        isinstance(node, ast.ImportFrom) and node.module == "__future__"
        or isinstance(node, ast.Assign) and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name) and node.targets[0].id in assigned
        or isinstance(node, ast.ClassDef) and node.name in classes
    )]
    with patch.dict(sys.modules, {module.__name__: module}):
        exec(compile(tree, handoff.NATIVE_PATH, "exec", dont_inherit=True), module.__dict__)
    return module.FastH3CheckpointSpec, module.FastH3OmniCheckpointSpec


class PublishedPins(unittest.TestCase):
    def test_unmodified_public_resolver_and_role_metadata(self):
        source = handoff.VENDORED_RESOLVER.read_bytes()
        self.assertEqual(sha256(source), "3c879821f8dc0c4d3f3df8c607fd0ba13cc042c9409b4007eb0b9e68af2707e9")
        self.assertEqual(stage.RESOLVER_SHA, sha256(source))
        self.assertEqual(handoff.ASSEMBLY_RECEIPT_SHA,
                         "f6fa36c5f80eb9283b30b9fbbb795c03c1ee17ace923141bc7ddbb31f3673069")
        for name, digest in stage.META.items():
            self.assertEqual(sha256((HERE / "release_metadata" / name).read_bytes()), digest)
        roles = stage.verified_role_identities(handoff.ROLE_IDENTITIES)
        self.assertEqual({role: sum(name.startswith(role + "/") for name in roles) for role in handoff.VAE_ROLES},
                         {"video_vae": 18, "audio_vae": 13})
        self.assertEqual(roles["audio_vae/model.safetensors"], [605429308, "sha256",
                         "37dddc2f3e6d5d5139d823d5ea283bbf304dadcb885b1ccda818aa13dade5ea2"])
        spec, _ = source_specs(source, Mock(side_effect=AssertionError("unexpected downloader")))
        self.assertEqual(stage.VAE_COMPAT_REVISION,
                         spec.resolve_native_vaes.__globals__["FASTH3_V2_NATIVE_VAE_REVISION"])


class LocalVAEHandoff(unittest.TestCase):
    def setUp(self):
        # Keep the exact production filenames and digest algorithms, but use
        # tiny non-model bytes. Only external *receipt pins* and transformer
        # inspection in setup are replaced. Neither local checking nor the
        # V2/PDD path selection is mocked in the resolver under test.
        role_specs = stage.verified_role_identities(handoff.ROLE_IDENTITIES)
        objects = json.loads(handoff.ROLE_IDENTITIES.read_bytes())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.base = self.tmp / "base"
        trunk = self.tmp / "student" / "transformer"
        trunk.mkdir(parents=True)
        base_rows = {}
        for name, (_, algorithm, _) in role_specs.items():
            payload = ("fixture:" + name).encode("utf-8")
            path = self.base / "FL2VA" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            git_blob = b"blob " + str(len(payload)).encode("ascii") + b"\0" + payload
            objects["objects"][name] = {"bytes": len(payload), "algorithm": algorithm,
                                       "digest": hashlib.sha1(git_blob).hexdigest() if algorithm == "git_blob_sha1"
                                       else sha256(payload)}
            base_rows[str(len(base_rows))] = {"path": "FL2VA/" + name, "bytes": len(payload), "sha256": sha256(payload)}
        for i in range(16):
            base_rows[str(len(base_rows))] = {"path": f"FL2VA/unused-{i}", "bytes": 0, "sha256": sha256(b"")}
        base_pin = dump(self.tmp / "base-receipt.json", base_rows)
        role_path = self.tmp / "component-identities.json"
        role_pin = dump(role_path, objects)
        source_receipt = trunk.parent / "staged-tree.json"
        dump(source_receipt, {"fixture_only": True})
        for target, attr, value in ((stage, "APPROVED_BASE_RECEIPT_SHA", base_pin),
                                    (stage, "ROLE_IDENTITY_SHA", role_pin),
                                    (stage, "ROLE_IDENTITY_BYTES", role_path.stat().st_size),
                                    (handoff, "ROLE_IDENTITIES", role_path)):
            self.enterContext(patch.object(target, attr, value))
        with patch.object(stage, "verify_transformer", return_value=({}, {}, {
                "source_receipt_sha256": stage.SOURCE_RECEIPT_SHA, "fixture_only": True})):
            plan = stage.preflight(transformer_root=trunk.parent, source_receipt=source_receipt,
                                   metadata_root=HERE / "release_metadata", base_root=self.base,
                                   base_receipt=self.tmp / "base-receipt.json", base_receipt_sha=base_pin,
                                   role_identities=role_path)
        self.root = self.tmp / "v2's-assets"
        stage.materialize(plan, self.root)
        self.receipt = self.root / handoff.ASSEMBLY_RECEIPT
        self.pin = sha256(self.receipt.read_bytes())
        self.enterContext(patch.object(handoff, "ASSEMBLY_RECEIPT_SHA", self.pin))
        self.source = handoff.VENDORED_RESOLVER.read_bytes()
        self.downloader = Mock(side_effect=AssertionError("scoped resolver entered downloader"))
        self.candidate = handoff.render_local_vae_resolver_source(self.source, model_root=self.root)
        self.v2, self.omni = source_specs(self.candidate, self.downloader)
        self.model = self.v2.from_metadata(json.loads((self.root / "fastvideo_inference.json").read_bytes()))
        self.video = "video_vae/config.json"
        self.audio = "audio_vae/model.safetensors"

    def verify(self):
        return handoff.verify_local_vae_handoff(self.root, self.receipt, proof_sha=self.pin)

    def assert_refused_locally(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            self.model.resolve_native_vaes(self.root)
        self.downloader.assert_not_called()

    def test_actual_v2_method_returns_parent_of_both_local_components(self):
        report = self.verify()
        self.assertEqual(report["model_root"], str(self.root))
        self.assertEqual(report["vae_revision"], stage.VAE_COMPAT_REVISION)
        self.assertEqual(report["resolver_source_sha"], stage.RESOLVER_SHA)
        self.assertFalse(report["service_enabled"])
        self.assertEqual({role: len(names) for role, names in report["objects"].items()},
                         {"video_vae": 18, "audio_vae": 13})
        parent = self.model.resolve_native_vaes(self.root)
        self.assertIsInstance(parent, Path)
        self.assertEqual(parent, self.root)
        self.assertTrue((parent / self.video).is_file())
        self.assertTrue((parent / self.audio).is_file())
        self.assertFalse((parent / "provenance.json").exists())
        self.downloader.assert_not_called()

    def test_source_change_refuses_and_one_local_branch_preserves_other_methods(self):
        for drift in (self.source + b"\n", self.candidate):
            with self.assertRaisesRegex(ValueError, "RESOLVER_SHA"):
                handoff.render_local_vae_resolver_source(drift, model_root=self.root)
        original_v2, _ = source_specs(self.source, self.downloader)
        self.assertEqual(inspect.signature(original_v2.resolve_native_vaes),
                         inspect.signature(self.v2.resolve_native_vaes))
        old_tree, new_tree = ast.parse(self.source), ast.parse(self.candidate)
        cls = next(n for n in new_tree.body if isinstance(n, ast.ClassDef) and n.name == "FastH3CheckpointSpec")
        func = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "resolve_native_vaes")
        self.assertIsInstance(func.body.pop(1), ast.If)
        self.assertEqual(ast.dump(old_tree), ast.dump(new_tree))
        self.assertEqual(handoff.VENDORED_RESOLVER.read_bytes(), self.source)

    def test_unenrolled_v2_and_omni_keep_upstream_revisions_and_paths(self):
        self.downloader.side_effect = None
        cache = self.tmp / "fake-cache"
        self.downloader.return_value = str(cache)
        other = self.tmp / "unenrolled"
        other.mkdir()
        self.assertEqual(self.model.resolve_native_vaes(other), cache / "FL2VA")
        v2_kwargs = dict(model_name_or_path=stage.BASE_REPO, cache_dir=None, require_all=True,
                         allow_patterns=["FL2VA/video_vae/**", "FL2VA/audio_vae/**"],
                         revision=stage.VAE_COMPAT_REVISION)
        self.downloader.assert_called_once_with(**v2_kwargs)
        self.downloader.reset_mock()
        dump(other / "provenance.json", {"base_model": f"hf://{stage.BASE_REPO}@{stage.BASE_REVISION}"})
        self.assertEqual(self.model.resolve_native_vaes(other), cache / "FL2VA")
        self.downloader.assert_called_once_with(**dict(v2_kwargs, revision=stage.BASE_REVISION))
        self.downloader.reset_mock()
        self.assertEqual(self.omni(base_revision=stage.BASE_REVISION).resolve_native_vaes(self.root), cache / "Ref2VA")
        self.downloader.assert_called_once_with(**dict(v2_kwargs, revision=stage.BASE_REVISION,
                                    allow_patterns=["Ref2VA/video_vae/**", "Ref2VA/audio_vae/**"]))

    def test_a_caller_selected_receipt_sha_cannot_enroll_the_root(self):
        receipt = json.loads(self.receipt.read_bytes())
        forged_pin = dump(self.receipt, dict(receipt, scope="arbitrary local assets"))
        with self.assertRaisesRegex(ValueError, "independently pinned"):
            handoff.verify_local_vae_handoff(self.root, self.receipt, proof_sha=forged_pin)
        self.assert_refused_locally("Pinned metadata SHA")

    def test_even_fixture_pinned_receipt_must_match_compatibility_revision(self):
        receipt = json.loads(self.receipt.read_bytes())
        bad_pin = dump(self.receipt, dict(receipt, native_vae_compatibility_revision=stage.BASE_REVISION))
        with patch.object(handoff, "ASSEMBLY_RECEIPT_SHA", bad_pin):
            self.assert_refused_locally("native_vae_compatibility_revision")

    def test_provenance_cannot_override_the_enrolled_root(self):
        # Even a dangling path cannot be interpreted as an absent file.
        (self.root / "provenance.json").symlink_to(self.tmp / "missing")
        self.assert_refused_locally("provenance.json")

    def test_metadata_drift_refuses_without_downloading(self):
        file = self.root / "modular_model_index.json"
        file.write_bytes(file.read_bytes() + b" ")
        self.assert_refused_locally("Pinned metadata SHA")

    def test_noncanonical_alias_of_enrolled_root_does_not_download(self):
        alias = self.tmp / "root-alias"
        alias.symlink_to(self.root, target_is_directory=True)
        for path in (alias, self.root / ".." / self.root.name):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Canonical physical local directory"):
                self.model.resolve_native_vaes(path)
        self.downloader.assert_not_called()

    def test_role_receipt_bytes_cannot_drift(self):
        path = handoff.ROLE_IDENTITIES
        data = path.read_bytes()
        path.write_bytes(data[:-1] + b" ")
        self.assert_refused_locally("Pinned metadata SHA")

    def test_equal_size_changed_leaf_is_rehashed(self):
        for name in (self.video, self.audio):
            with self.subTest(name=name):
                file = self.base / "FL2VA" / name
                data = file.read_bytes()
                file.write_bytes(b"X" + data[1:])
                self.assert_refused_locally("object digest")
                file.write_bytes(data)

    def test_tree_missing_or_extra_entry_refuses(self):
        extra = self.root / "audio_vae" / "unlisted.json"
        extra.write_bytes(b"fixture extra")
        self.assert_refused_locally("Extra entry")
        extra.unlink()
        (self.root / self.audio).unlink()
        self.assert_refused_locally("Missing entries")

    def test_identical_bytes_at_wrong_path_are_not_a_valid_role_link(self):
        target = self.base / "FL2VA" / self.audio
        copy = self.tmp / "unrelated-audio.safetensors"
        copy.write_bytes(target.read_bytes())
        link = self.root / self.audio
        link.unlink()
        link.symlink_to(copy)
        self.assert_refused_locally("exact FL2VA component path")

    def test_component_dir_cannot_be_aliased(self):
        # The materializer never symlinks a whole VAE directory. A separate
        # canonical root is not enough to legitimize that shortcut.
        role = self.root / "video_vae"
        backup = self.tmp / "video_vae-fixture-unused"
        self.assertEqual((role.resolve(), backup.resolve()), (self.root / "video_vae", backup))
        self.assertFalse(backup.exists())
        role.rename(backup)
        role.symlink_to(self.base / "FL2VA" / "video_vae", target_is_directory=True)
        self.assert_refused_locally("Canonical physical local directory")


if __name__ == "__main__":
    unittest.main()
