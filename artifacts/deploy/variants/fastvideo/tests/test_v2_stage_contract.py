"""FastH3 V2 assets-only identity/routing tests; no weights, torch or remote."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import v2_stage_contract as stage


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value)); return sha(path)


class V2Stage(unittest.TestCase):
    def manifests(self):
        v2, vae = {"repository": stage.MODEL_ID, "revision": stage.REVISION, "files": {}}, {"repository": stage.BASE_REPO, "revision": stage.VAE_COMPAT_REVISION, "files": {}}
        for role, count in stage.ROLE_COUNTS.items():
            data = v2 if role in ("text_encoder", "tokenizer", "processor") else vae
            for i in range(count): data["files"][role + f"/fixture-{i}.json"] = [3, "sha256", "1" * 64]
        return v2, vae

    def test_exact_65_roles_no_different_release(self):
        v2, vae = self.manifests()
        roles = stage.role_paths(v2, vae)
        self.assertEqual(len(roles), 65)
        self.assertEqual(sum(n.startswith("text_encoder/") for n in roles), 23)
        changed = dict(v2, revision="other")
        with self.assertRaises(ValueError): stage.role_paths(changed, vae)
        changed = dict(vae, revision=stage.BASE_REVISION)
        with self.assertRaises(ValueError): stage.role_paths(v2, changed)
        del v2["files"][next(iter(v2["files"]))]
        with self.assertRaises(ValueError): stage.role_paths(v2, vae)

    def test_digests_git_blob_and_symlink_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); file = root / "asset.json"; file.write_bytes(b"abc")
            stage.verify_file(file, [3, "sha256", sha(file)])
            git = hashlib.sha1(b"blob 3\0abc").hexdigest()
            stage.verify_file(file, [3, "git_blob_sha1", git])
            link = root / "link"; link.symlink_to(file)
            with self.assertRaises(ValueError): stage.verify_file(link, [3, "sha256", sha(file)])
            with self.assertRaises(ValueError): stage.verify_file(file, [3, "sha256", "0" * 64])
            with self.assertRaises(ValueError): stage.relative("../escape")

    def test_actual_safetensors_header_gate_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "small.safetensors"
            h = {"gate": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]}}
            raw = json.dumps(h).encode(); path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 12)
            self.assertEqual(stage.read_header(path), {"gate": (2, 3)})
            h["gate"]["dtype"] = "F16"; raw = json.dumps(h).encode(); path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 12)
            with self.assertRaises(ValueError): stage.read_header(path)

    def test_exact_native_vae_interface_not_absolute_local_provenance(self):
        path = HERE / "upstream_vllm_omni/vllm_omni/diffusion/models/minimax_h3/fasth3_checkpoint.py"
        self.assertEqual(sha(path), stage.RESOLVER_SHA)
        text = path.read_text()
        self.assertIn('prefix = f"hf://{FASTH3_BASE_MODEL}@"', text)
        self.assertIn('cache_dir=None', text)
        self.assertIn('allow_patterns=["FL2VA/video_vae/**", "FL2VA/audio_vae/**"]', text)
        self.assertIn('revision=revision', text)
        with self.assertRaisesRegex(RuntimeError, "no dense/no-TP fallback"):
            stage.refuse_serve({"asset_complete": True})

    def test_arbitrary_caller_digest_or_aggregate_census_cannot_authorize(self):
        args = dict(transformer_root=Path('/nonexistent'), source_receipt=Path('/nonexistent/staged-tree.json'),
                    metadata_root=Path('/nonexistent'), base_root=Path('/nonexistent'), base_receipt=Path('/nonexistent/base.json'),
                    base_receipt_sha='0'*64, role_identities=Path('/nonexistent/identities.json'))
        with self.assertRaisesRegex(ValueError, 'manifest authority'):
            stage.preflight(**args)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()/'invented.json'
            dump(path, {'schema':1,'objects':{},'kinds':stage.ROLE_COUNTS})
            with self.assertRaisesRegex(ValueError, 'receipt length'):
                stage.verified_role_identities(path)

    def test_actual_pinned_323_identity_metadata(self):
        path = Path('/private/tmp/h3-v2-323-role-identities.json')
        if not path.is_file(): self.skipTest('lead-provided small metadata fixture absent')
        roles = stage.verified_role_identities(path)
        self.assertEqual(len(roles),65)
        self.assertEqual(roles['audio_vae/model.safetensors'],[605429308,'sha256','37dddc2f3e6d5d5139d823d5ea283bbf304dadcb885b1ccda818aa13dade5ea2'])
        self.assertEqual(sum(n.startswith('video_vae/') for n in roles),18)

    def test_source_receipt_is_locked_before_large_payload_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); path = root / "staged-tree.json"
            dump(path, {"repository": stage.MODEL_ID, "revision": stage.REVISION, "total_bytes":0, "objects": {}})
            with self.assertRaisesRegex(ValueError, "Pinned metadata"):
                stage.verify_transformer(root, path)
            with patch.object(stage, "SOURCE_RECEIPT_SHA", sha(path)):
                with self.assertRaisesRegex(ValueError, "16-object"):
                    stage.verify_transformer(root, path)

    def test_complete_pinned_transformer_census_and_exact_index_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve(); trunk=root/'transformer'; trunk.mkdir()
            tensors={f'transformer_blocks.{i}.attn.to_gate_compress.weight':(7168,5376) for i in range(50)}
            tensors.update({f'other.{i}':(1,) for i in range(638)})
            shards=[f'model-{i:05d}-of-00014.safetensors' for i in range(1,15)]
            maps={name:shards[i%14] for i,name in enumerate(tensors)}
            objects={}
            for name in shards:
                path=trunk/name; path.write_bytes(b'tiny sha-checked stand-in; header reader is mocked')
                objects['transformer/'+name]={'bytes':path.stat().st_size,'algorithm':'sha256','digest':sha(path)}
            dump(trunk/'config.json',{'synthetic':True})
            dump(trunk/'model.safetensors.index.json',{'weight_map':maps})
            for name in ('config.json','model.safetensors.index.json'):
                path=trunk/name;objects['transformer/'+name]={'bytes':path.stat().st_size,'algorithm':'sha256','digest':sha(path)}
            total=sum(row['bytes'] for row in objects.values());receipt=root/'staged-tree.json'
            pin=dump(receipt,{'repository':stage.MODEL_ID,'revision':stage.REVISION,'total_bytes':total,'objects':objects})
            def header(path): return {name:shape for name,shape in tensors.items() if maps[name]==path.name}
            with patch.object(stage,'SOURCE_RECEIPT_SHA',pin),patch.object(stage,'SOURCE_BYTES',total),patch.object(stage,'read_header',side_effect=header):
                _,_,report=stage.verify_transformer(root,receipt)
                self.assertEqual((report['objects'],report['tensors'],report['learned_vsa_gates']),(16,688,50))
                extra=trunk/'not-from-release.py';extra.write_text('must not leak through transformer link')
                with self.assertRaisesRegex(ValueError,'extra or missing'):
                    stage.verify_transformer(root,receipt)

    def test_private_materialization_preserves_metadata_no_provenance_or_serve(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); root.chmod(0o700)
            source, meta, base = root / "transformer-source", root / "metadata", root / "official"
            (source / "transformer").mkdir(parents=True); meta.mkdir(); (base / "FL2VA").mkdir(parents=True)
            for name in stage.META: (meta / name).write_bytes((HERE / "release_metadata" / name).read_bytes())
            v2, vae = self.manifests(); roles = stage.role_paths(v2, vae)
            identities = {meta / name: stage.identity(meta / name) for name in stage.META}
            for name in roles:
                path = base / "FL2VA" / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"abc")
                identities[path] = stage.identity(path)
            plan = stage.StagePlan(source, meta, base, roles, identities,
                {"tp_ready": False, "trained_vsa_backend_available": False, "service_enabled": False})
            dest = root / "new-v2-assets"
            report = stage.materialize(plan, dest)
            self.assertFalse(report["service_enabled"])
            self.assertFalse((dest / "provenance.json").exists())
            self.assertTrue((dest / "transformer").is_symlink())
            for name in stage.META: self.assertEqual((dest / name).read_bytes(), (meta / name).read_bytes())
            self.assertEqual(len(list(dest.rglob("fixture-*.json"))), 65)
            with self.assertRaises(ValueError): stage.materialize(plan, dest)

    def test_plan_cannot_change_role_paths_after_byte_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();root.chmod(0o700)
            plan=stage.StagePlan(root,root,root,{}, {}, {'service_enabled':False})
            plan.files['text_encoder/unverified.py']=[1,'sha256','a'*64]
            with self.assertRaisesRegex(ValueError,'unchanged verified'):
                stage.materialize(plan,root/'output')

    def test_changed_inputs_refuse_before_materialize(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); root.chmod(0o700); src = root / "src"; src.mkdir()
            file = src / "x"; file.write_text("original")
            plan = stage.StagePlan(src, src, src, {}, {file: stage.identity(file)}, {})
            file.write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed since preflight"):
                stage.materialize(plan, root / "dest")


if __name__ == "__main__":
    unittest.main()
