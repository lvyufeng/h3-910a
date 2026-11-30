"""Transport-free tests for the bounded Ref2VA source and reuse contract."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import stage_ref2va_peer as stage


class StageRef2VA(unittest.TestCase):
    def test_scope_and_nested_source_allowlist(self):
        good = ('Ref2VA/model_index.json', 'Ref2VA/text_encoder/model-00001-of-00014.safetensors',
                'Ref2VA/video_vae/source/config.json', 'Ref2VA/video_vae/source/model.safetensors')
        for name in good:
            self.assertEqual(str(stage.relpath(name)), name)
        bad = ('Ref2VA/model_index.json/', 'Ref2VA/transformer/../x', 'Ref2VA/audio_vae/root/x',
               'Ref2VA/video_vae/source/code.py', 'FL2VA/model_index.json', '/Ref2VA/model_index.json',
               'Ref2VA/video_vae/model.safetensors.partial', 'Ref2VA/others/file.safetensors')
        for name in bad:
            with self.subTest(name=name), self.assertRaises(ValueError):
                stage.relpath(name)

    def test_manifest_requires_exact_id_census_and_no_duplicates(self):
        paths = ['Ref2VA/model_index.json'] + [f'Ref2VA/{p}/config.json' for p in sorted(stage.PARTS)]
        rows = {f'r{i:03d}': {'path': p, 'bytes': 1, 'sha256': 'a'*64} for i,p in enumerate(paths)}
        with patch.object(stage, 'TOTAL', len(paths)), patch.object(stage,'NUM',len(paths)):
            self.assertIs(stage.validate_rows(rows), rows)
            rows['r002']['path'] = rows['r001']['path']
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                stage.validate_rows(rows)
            rows.pop('r002')
            with self.assertRaisesRegex(ValueError, 'object set'):
                stage.validate_rows(rows)

    def test_pinned_git_object_plus_local_link_are_checked_first(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            original = root/'file.json'; original.write_bytes(b'pinned')
            spec = {'algorithm': 'git_blob_sha1', 'bytes': 6, 'digest': hashlib.sha1(b'blob 6\0pinned').hexdigest()}
            self.assertEqual(stage.sha_checked_source(original, spec), hashlib.sha256(b'pinned').hexdigest())
            dest = root/'fresh.json'
            self.assertFalse(stage.checked_reuse(original, dest, 6, 'f'*64))
            self.assertFalse(dest.exists())
            self.assertTrue(stage.checked_reuse(original, dest, 6, hashlib.sha256(b'pinned').hexdigest()))
            self.assertEqual(dest.stat().st_ino, original.stat().st_ino)
            self.assertEqual(original.read_bytes(), b'pinned')
            original.write_bytes(b'change')
            with self.assertRaisesRegex(ValueError, 'changed Git blob'):
                stage.sha_checked_source(original, spec)

    def test_duplicate_fields_and_wrong_manifest_sha_rejected(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp).resolve()/'manifest.json'; p.write_text('{"a":1,"a":2}')
            with self.assertRaisesRegex(ValueError,'wrong pinned'):
                stage.load(p,sha='f'*64)
            with self.assertRaisesRegex(ValueError,'duplicate'):
                stage.load(p)


if __name__=='__main__': unittest.main()
