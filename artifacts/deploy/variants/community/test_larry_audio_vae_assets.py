"""Offline tests: public receipts plus temporary synthetic files only."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

if __package__:
    from . import larry_audio_vae_assets as assets
else:
    import larry_audio_vae_assets as assets


HERE = Path(__file__).resolve().parent
WEIGHT = "dec_in_proj.weight"
BIAS = "dec_in_proj.bias"
W_BYTES = 2048 * 32 * 4
B_BYTES = 2048 * 4


def _wire(doc):
    return json.dumps(doc, separators=(",", ":")).encode("utf-8")


def _config():
    return {
        "sample_rate": 32000, "latent_channels": 32, "output_channel": 2,
        "source_config_path": "config.yaml", "source_metadata_path": "metadata.json",
        "source_safetensors_path": "model.safetensors",
        "auto_map": {"AutoModel": "minimax_h3_audio_vae.MiniMaxH3AudioVAE"},
        "latents_mean": [0] * 32, "latents_std": [1] * 32,
    }


def _metadata(**changes):
    return {"metadata": {"kwargs": {
        # Synthetic values for structure checks, not claims about the release.
        "sample_rate": 32000, "decoder_type": "bigvgan", "attn_proj": False,
        "encoder_rates": [3, 7], "decoder_rates": [7, 3, 2],
    } | changes, "private_note": "never report this"}}


def _header():
    return {
        "__metadata__": {"fixture_note": "never report this either"},
        WEIGHT: {"dtype": "F32", "shape": [2048, 32, 1], "data_offsets": [0, W_BYTES]},
        BIAS: {"dtype": "F32", "shape": [2048], "data_offsets": [W_BYTES, W_BYTES + B_BYTES]},
        "decoder.ups.0.0.example": {"dtype": "F16", "shape": [4],
                                    "data_offsets": [W_BYTES + B_BYTES, W_BYTES + B_BYTES + 8]},
        "decoder.unreported_key": {"dtype": "U8", "shape": [1],
                                   "data_offsets": [W_BYTES + B_BYTES + 8, W_BYTES + B_BYTES + 9]},
    }


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


class PinTests(unittest.TestCase):
    def test_all_13_pins_match_both_public_receipts(self):
        r122 = json.loads((HERE.parents[2] / "diagnostics/round122/checkpoint_verified122.json").read_bytes())
        self.assertIs(r122["completed"], True)
        self.assertEqual((r122["repo_id"], r122["revision"]), (assets.REPO_ID, assets.REVISION))
        legacy = {}
        for path, entry in r122["files"].items():
            if path.startswith("FL2VA/audio_vae/"):
                self.assertEqual(entry["path"], path)
                self.assertEqual(entry["actual_digest"], entry["expected_digest"])
                self.assertEqual(entry["hash_algorithm"], "sha1" if entry["git_blob"] else "sha256")
                legacy[path.removeprefix("FL2VA/audio_vae/")] = (
                    "git_blob_sha1" if entry["git_blob"] else "sha256", entry["bytes"], entry["actual_digest"],
                )
        role_raw = (HERE.parent / "fastvideo/release_metadata/component-identities-323.json").read_bytes()
        self.assertEqual(_sha(role_raw), "12056b003d5c8960faa869ba6f7cacecaa3ff02e3f68b3bc12b51c43b6f5a221")
        role = json.loads(role_raw)
        self.assertEqual(role["kinds"]["audio_vae"], 13)
        role_audio = {
            path.removeprefix("audio_vae/"): (entry["algorithm"], entry["bytes"], entry["digest"])
            for path, entry in role["objects"].items() if path.startswith("audio_vae/")
        }
        self.assertEqual(len(assets._SMALL_BLOBS), 12)
        pins = {name: ("git_blob_sha1", *spec) for name, spec in assets._SMALL_BLOBS.items()}
        pins["model.safetensors"] = "sha256", assets.MODEL_BYTES, assets.MODEL_SHA
        self.assertEqual(pins, legacy)
        self.assertEqual(pins, role_audio)

    def test_checkpoint_and_header_pins_match_ab03_without_importing_runner(self):
        text = (HERE / "larry_audio_projection_probe.py").read_text(encoding="utf-8")
        pins = dict(re.findall(r'^(MODEL_BYTES|MODEL_SHA|HEADER_BYTES|HEADER_SHA) = ([0-9_]+|"[a-f0-9]{64}")$',
                               text, flags=re.MULTILINE))
        self.assertEqual(assets.MODEL_BYTES, int(pins["MODEL_BYTES"]))
        self.assertEqual(assets.HEADER_BYTES, int(pins["HEADER_BYTES"]))
        self.assertEqual(assets.MODEL_SHA, pins["MODEL_SHA"].strip('"'))
        self.assertEqual(assets.HEADER_SHA, pins["HEADER_SHA"].strip('"'))

    def test_import_has_no_asset_io_or_probe_runtime_import(self):
        spec = importlib.util.spec_from_file_location("_offline_audio_assets_check", assets.__file__)
        module = importlib.util.module_from_spec(spec)
        import builtins
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if any(word in name.lower() for word in ("larry", "torch", "safetensors", "yaml", "dac_")):
                raise AssertionError(f"unexpected module import: {name}")
            return original_import(name, *args, **kwargs)

        denied = AssertionError("unexpected file I/O on import")
        with (mock.patch.object(os, "open", side_effect=denied),
              mock.patch.object(os, "scandir", side_effect=denied),
              mock.patch.object(Path, "open", side_effect=denied),
              mock.patch.object(builtins, "open", side_effect=denied),
              mock.patch.object(builtins, "__import__", side_effect=guarded_import)):
            spec.loader.exec_module(module)
        self.assertEqual(module.__all__, ["verify_audio_assets"])


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors")
class AssetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name).resolve(strict=True)
        self.audio = self.parent / "audio_vae"
        self.audio.mkdir(mode=0o700)

    @contextmanager
    def fixture(self, *, config=None, metadata=None, header=None):
        config = _wire(_config()) if config is None else config
        metadata = _wire(_metadata()) if metadata is None else metadata
        header = _wire(_header()) + b" " if header is None else header
        raw = {name: b"raise AssertionError('synthetic asset must never execute')\n"
               for name in assets._SMALL_BLOBS}
        raw.update({"config.json": config, "metadata.json": metadata, "config.yaml": b"not-a-JSON-document\n"})
        # Hash and stream an opaque payload. Its bytes are never interpreted as floats.
        raw["model.safetensors"] = struct.pack("<Q", len(header)) + header + b"\xff" * (W_BYTES + B_BYTES + 9)
        for name, data in raw.items():
            p = self.audio / name
            p.write_bytes(data)
            p.chmod(0o600)
        small = {name: (len(data), hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest())
                 for name, data in raw.items() if name != "model.safetensors"}
        with mock.patch.multiple(assets, _SMALL_BLOBS=small, MODEL_BYTES=len(raw["model.safetensors"]),
                                 MODEL_SHA=_sha(raw["model.safetensors"]), HEADER_BYTES=len(header),
                                 HEADER_SHA=_sha(header), _CHUNK_BYTES=1 << 16):
            yield raw

    def test_verified_output_is_reproducible_json_without_source_or_payload_bytes(self):
        with self.fixture() as raw:
            self.assertEqual(len(raw), 13)
            report = assets.verify_audio_assets(self.audio)
            self.assertEqual(report, assets.verify_audio_assets(self.audio))
            self.assertEqual((report["repo_id"], report["revision"]), (assets.REPO_ID, assets.REVISION))
            self.assertEqual(set(report), {"repo_id", "revision", "files", "config", "metadata", "header"})
            self.assertEqual(set(report["files"]), set(raw))
            for name, data in raw.items():
                algorithm, digest = ("git_blob_sha1", assets._SMALL_BLOBS[name][1]) if name != "model.safetensors" else (
                    "sha256", assets.MODEL_SHA)
                self.assertEqual(report["files"][name], {"bytes": len(data), "algorithm": algorithm,
                                                         "digest": digest, "sha256": _sha(data)})
            self.assertEqual(report["config"], {k: v for k, v in _config().items() if not k.startswith("latents_")}
                             | {"normalization_channels": 32})
            self.assertEqual(report["metadata"], {"sample_rate": 32000, "decoder_type": "bigvgan", "attn_proj": False,
                                                   "encoder_rates_count": 2, "decoder_rates_count": 3})
            self.assertEqual(report["header"], {
                "bytes": assets.HEADER_BYTES, "sha256": assets.HEADER_SHA, "tensor_count": 4,
                "projection": {WEIGHT: {"dtype": "F32", "shape": [2048, 32, 1]},
                               BIAS: {"dtype": "F32", "shape": [2048]}},
                "family_counts": {"decoder.conv_pre": 0, "decoder.ups": 1, "decoder.resblocks": 0,
                                  "decoder.activation_post": 0, "decoder.conv_post": 0,
                                  "other_decoder": 1, "other": 0},
            })
            report_json = json.dumps(report, allow_nan=False)
            for text in (str(self.audio), "private_note", "fixture_note", "unreported_key", "data_offsets",
                         "latents_mean", "latents_std", "AssertionError"):
                self.assertNotIn(text, report_json)

    def test_only_exact_tree_and_production_pins_are_accepted(self):
        with self.fixture():
            extra = self.audio / ".extra"
            extra.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "exactly the pinned 13"):
                assets.verify_audio_assets(self.audio)
            extra.unlink()
            (self.audio / "config.yaml").unlink()
            with self.assertRaisesRegex(ValueError, "exactly the pinned 13"):
                assets.verify_audio_assets(self.audio)
        with self.fixture():
            pass  # Leave the synthetic tree in place and restore all real pins.
        with self.assertRaisesRegex(ValueError, "byte length mismatch"):
            assets.verify_audio_assets(self.audio)

    def test_lengths_git_blob_hashes_and_header_full_hashes_are_separate_gates(self):
        for offset, label in ((None, "byte length mismatch"), (0, "header length mismatch"),
                              (8, "header SHA256 mismatch"), (-1, "full SHA256 mismatch")):
            with self.subTest(offset=offset), self.fixture() as raw:
                path = self.audio / "model.safetensors"
                data = bytearray(raw[path.name])
                if offset is None:
                    data.pop()
                else:
                    data[offset] ^= 1
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, label):
                    assets.verify_audio_assets(self.audio)
        with self.fixture() as raw:
            path = self.audio / "dac_utils.py"
            path.write_bytes(b"!" + raw[path.name][1:])
            with self.assertRaisesRegex(ValueError, "Git blob SHA1 mismatch"):
                assets.verify_audio_assets(self.audio)

    def test_checkpoint_consumes_short_chunks_without_collecting_payload(self):
        with self.fixture():
            model_inode = (self.audio / "model.safetensors").stat().st_ino
            original_read = os.read
            sizes = []

            def short_read(fd, size):
                if os.fstat(fd).st_ino == model_inode:
                    sizes.append(size)
                    size = min(size, 12001)
                return original_read(fd, size)

            with mock.patch.object(os, "read", side_effect=short_read):
                assets.verify_audio_assets(self.audio)
            self.assertGreater(len(sizes), 20)
            self.assertLessEqual(max(sizes), 1 << 16)

    def test_config_rejects_wrong_identity_paths_auto_map_and_latent_stats(self):
        for key, value in (
            ("sample_rate", 16000), ("latent_channels", 16), ("output_channel", 2.0),
            ("source_config_path", "./config.yaml"), ("source_metadata_path", "../metadata.json"),
            ("source_safetensors_path", "/model.safetensors"),
            ("auto_map", {"AutoModel": "other--minimax_h3_audio_vae.MiniMaxH3AudioVAE"}),
            ("auto_map", _config()["auto_map"] | {"AutoConfig": "other.mod"}),
            ("latents_mean", [float("inf")] * 32), ("latents_mean", [0] * 31),
            ("latents_std", [0] * 32), ("latents_std", [True] * 32),
        ):
            with self.subTest(key=key, value=value), self.fixture(config=_wire(_config() | {key: value})):
                with self.assertRaises(ValueError):
                    assets.verify_audio_assets(self.audio)

    def test_metadata_rejects_missing_fields_and_wrong_structure_not_guessed_values(self):
        for body in ([], {"metadata": []}, {"metadata": {"kwargs": []}}, {"metadata": {"kwargs": {}}},
                     _metadata(sample_rate=32000.0), _metadata(decoder_type="BigVGAN"), _metadata(attn_proj=1),
                     _metadata(encoder_rates=[]), _metadata(decoder_rates=[1, 0]), _metadata(encoder_rates=[True])):
            with self.subTest(body=body), self.fixture(metadata=_wire(body)):
                with self.assertRaises(ValueError):
                    assets.verify_audio_assets(self.audio)
        with self.fixture(metadata=_wire(_metadata(attn_proj=True, encoder_rates=[5], decoder_rates=[8, 1]))):
            report = assets.verify_audio_assets(self.audio)
            self.assertIs(report["metadata"]["attn_proj"], True)
            self.assertEqual(report["metadata"]["encoder_rates_count"], 1)

    def test_rejects_duplicate_json_even_with_matching_hashes(self):
        cases = {
            "config": _wire(_config())[:-1] + b',"sample_rate":32000}',
            "metadata": b'{"metadata":{"kwargs":{}},"metadata":{"kwargs":{}}}',
            "header": _wire(_header())[:-1] + b',"__metadata__":{}}',
        }
        for name, raw in cases.items():
            with self.subTest(name=name), self.fixture(**{name: raw}):
                with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                    assets.verify_audio_assets(self.audio)

    def test_header_rejects_invalid_projections_even_with_matching_hashes(self):
        for name, changes in ((WEIGHT, {"dtype": "F16"}), (WEIGHT, {"shape": [2048, 32]}),
                              (BIAS, {"data_offsets": [0, B_BYTES]}),
                              (BIAS, {"data_offsets": [W_BYTES + 100, W_BYTES + B_BYTES + 100]})):
            header = _header()
            header[name].update(changes)
            with self.subTest(changes=changes), self.fixture(header=_wire(header)):
                with self.assertRaisesRegex(ValueError, "projection"):
                    assets.verify_audio_assets(self.audio)

    def test_rejects_noncanonical_or_uncontrolled_directory_and_symlink_ancestors(self):
        with self.fixture():
            alias = self.parent / "alias"
            alias.symlink_to(self.audio, target_is_directory=True)
            ancestor = self.parent / "ancestor"
            ancestor.symlink_to(self.parent, target_is_directory=True)
            for path in (alias, ancestor / "audio_vae", self.audio / ".." / "audio_vae", Path("audio_vae"), str(self.audio)):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    assets.verify_audio_assets(path)
            with mock.patch.object(os, "geteuid", return_value=os.geteuid() + 1):
                with self.assertRaisesRegex(ValueError, "effective user"):
                    assets.verify_audio_assets(self.audio)
            self.audio.chmod(0o777)
            with self.assertRaisesRegex(ValueError, "effective user"):
                assets.verify_audio_assets(self.audio)

    def test_accepts_stable_external_hard_links_for_sources_and_checkpoint(self):
        with self.fixture():
            baseline = assets.verify_audio_assets(self.audio)
            for name in ("dac_utils.py", "model.safetensors"):
                source = self.audio / name
                (self.parent / name).hardlink_to(source)
                self.assertEqual(source.stat().st_nlink, 2)
            self.assertEqual(assets.verify_audio_assets(self.audio), baseline)

    def test_rejects_distinct_basenames_pointing_to_one_inode(self):
        with self.fixture():
            source = self.audio / "dac_activations.py"
            alias = self.audio / "dac_utils.py"
            # The synthetic source bytes (and their pins) are identical, so
            # duplicate identity is the only mismatch introduced here.
            self.assertEqual(assets._SMALL_BLOBS[source.name], assets._SMALL_BLOBS[alias.name])
            alias.unlink()
            alias.hardlink_to(source)
            with self.assertRaisesRegex(ValueError, "duplicate file identity"):
                assets.verify_audio_assets(self.audio)

    def test_rejects_external_link_count_changes_during_verification(self):
        with self.fixture():
            source = self.audio / "dac_utils.py"
            link = self.parent / source.name
            original = assets._read_checkpoint

            def add_link_after_read(fd):
                result = original(fd)
                link.hardlink_to(source)
                return result

            with (mock.patch.object(assets, "_read_checkpoint", side_effect=add_link_after_read),
                  self.assertRaisesRegex(ValueError, "assets changed during verification")):
                assets.verify_audio_assets(self.audio)

    def test_rejects_symlinks_fifos_and_group_writable_files(self):
        name = "config.yaml"
        path = self.audio / name
        target = self.parent / "copy"
        for kind in ("symlink", "fifo", "group-write"):
            with self.subTest(kind=kind), self.fixture() as raw:
                if kind == "group-write":
                    path.chmod(0o660)
                else:
                    path.unlink()
                    if kind == "symlink":
                        target.write_bytes(raw[name])
                        path.symlink_to(target)
                    else:
                        os.mkfifo(path)
                try:
                    with self.assertRaisesRegex(ValueError, "owner-controlled regular file"):
                        assets.verify_audio_assets(self.audio)
                finally:
                    path.unlink()

    def test_rejects_another_uid_at_file_snapshot(self):
        with self.fixture():
            original_stat = os.stat

            def other_uid(path, *args, **kwargs):
                st = original_stat(path, *args, **kwargs)
                if path == "config.yaml" and kwargs.get("dir_fd") is not None:
                    return SimpleNamespace(st_mode=st.st_mode, st_uid=os.geteuid() + 1)
                return st

            with (mock.patch.object(os, "stat", side_effect=other_uid),
                  self.assertRaisesRegex(ValueError, "owner-controlled regular file")):
                assets.verify_audio_assets(self.audio)

    def test_rejects_file_replacement_during_read_even_when_bytes_match(self):
        with self.fixture() as raw:
            config = self.audio / "config.json"
            identical = self.parent / "identical"
            identical.write_bytes(raw["config.json"])
            original = assets._read_exact

            def replace_after_read(fd, size):
                data = original(fd, size)
                if identical.exists():
                    identical.replace(config)
                return data

            with (mock.patch.object(assets, "_read_exact", side_effect=replace_after_read),
                  self.assertRaisesRegex(ValueError, "identity changed while reading")):
                assets.verify_audio_assets(self.audio)

    def test_rejects_changes_to_an_already_verified_file_at_end_of_scan(self):
        with self.fixture():
            config = self.audio / "config.json"
            original = assets._read_checkpoint

            def chmod_after_read(fd):
                result = original(fd)
                config.chmod(0o400)
                return result

            with (mock.patch.object(assets, "_read_checkpoint", side_effect=chmod_after_read),
                  self.assertRaisesRegex(ValueError, "assets changed during verification")):
                assets.verify_audio_assets(self.audio)

    def test_rejects_swapped_ancestor_even_if_open_audio_dir_did_not_change(self):
        outer = self.parent / "outer"
        outer.mkdir()
        self.audio = outer / "audio_vae"
        self.audio.mkdir()
        with self.fixture():
            original = assets._read_checkpoint

            def rename_after_read(fd):
                result = original(fd)
                moved = self.parent / "moved"
                outer.rename(moved)
                outer.symlink_to(moved, target_is_directory=True)
                return result

            with (mock.patch.object(assets, "_read_checkpoint", side_effect=rename_after_read),
                  self.assertRaisesRegex(ValueError, "stable canonical local path")):
                assets.verify_audio_assets(self.audio)
