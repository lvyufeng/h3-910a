"""Regression tests exercise the staging boundary without network or weights."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import stage_releases as stage


class Stream(BytesIO):
    status = 200

    def __init__(self, data, *, headers=None, status=200):
        super().__init__(data)
        self.headers = headers or {}
        self.status = status


class Opener:
    def __init__(self, response):
        self.response = response
        self.request = None

    def open(self, req, timeout):
        self.request = req
        return self.response


class StageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = stage.Source("owner/model", "a" * 40, "files")
        self.body = b"synthetic fixture, no real parameter"
        self.spec = (len(self.body), "sha256", hashlib.sha256(self.body).hexdigest())
        self.name = "files/a.safetensors"

    def tree(self, row, source=None):
        with patch.object(stage, "opener", return_value=Opener(Stream(json.dumps([row]).encode()))):
            return stage.objects(source or self.source, "hf-mirror.com")

    def test_tree_checks_name_scope_and_known_hashes(self):
        size, _, digest = self.spec
        row = {"type": "file", "path": self.name, "size": size, "lfs": {"oid": digest, "size": size}}
        self.assertEqual(self.tree(row), {self.name: self.spec})
        with self.assertRaisesRegex(ValueError, "pinned release"):
            self.tree(row, stage.Source(self.source.repo, self.source.revision, "files", ((self.name, "0" * 64),)))
        with self.assertRaisesRegex(ValueError, "Out-of-scope"):
            self.tree({**row, "path": "other/a.safetensors"})
        for name in ("../foo", "files/../foo", "/files/foo", "files//foo", "files/.bad"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                stage.relative(name)

    def test_explicit_release_metadata_git_blob_pin_is_not_lfs(self):
        src=stage.SOURCES['fasth3-v2-release-meta']
        expected=dict(src.picked); rows=[{'type':'file','path':name,'size':977,'oid':pin.split(':')[1]}
                                        for name,pin in expected.items()]
        with patch.object(stage,'opener',return_value=Opener(Stream(json.dumps(rows).encode('utf-8')))):
            report=stage.objects(src,'hf-mirror.com')
        self.assertEqual(set(report),set(expected))
        self.assertTrue(all(row[1]=='git_blob_sha1' for row in report.values()))
        rows[0]['oid']='a'*40
        with patch.object(stage,'opener',return_value=Opener(Stream(json.dumps(rows).encode('utf-8')))):
            with self.assertRaisesRegex(ValueError,'pinned release'):
                stage.objects(src,'hf-mirror.com')

    def test_git_blob_verification_uses_header(self):
        path = self.root / "config.json"
        path.write_bytes(b"{}")
        expected = hashlib.sha1(b"blob 2\x00{}").hexdigest()
        self.assertTrue(stage.checked(path, (2, "git_blob_sha1", expected)))
        self.assertFalse(stage.checked(path, (2, "sha256", expected)))

    def test_verified_fetch_publishes_and_removes_partial(self):
        with patch.object(stage, "opener", return_value=Opener(Stream(self.body))):
            stage.fetch(self.source, "hf-mirror.com", self.root, self.name, self.spec)
        target = self.root / self.name
        self.assertEqual(target.read_bytes(), self.body)
        self.assertFalse(target.with_name("a.safetensors.partial").exists())

    def test_resume_requires_exact_content_range(self):
        partial = self.root / (self.name + ".partial")
        partial.parent.mkdir()
        partial.write_bytes(self.body[:3])
        with patch.object(stage, "opener", return_value=Opener(Stream(self.body))):
            with self.assertRaisesRegex(ValueError, "resume range"):
                stage.fetch(self.source, "hf-mirror.com", self.root, self.name, self.spec)
        self.assertEqual(partial.read_bytes(), self.body[:3])
        headers = {"Content-Range": f"bytes 3-{len(self.body) - 1}/{len(self.body)}"}
        resumed = Opener(Stream(self.body[3:], headers=headers, status=206))
        with patch.object(stage, "opener", return_value=resumed):
            stage.fetch(self.source, "hf-mirror.com", self.root, self.name, self.spec)
        self.assertEqual(resumed.request.get_header("Range"), f"bytes=3-{len(self.body) - 1}")
        self.assertEqual((self.root / self.name).read_bytes(), self.body)

    def test_hash_failure_never_publishes(self):
        with patch.object(stage, "opener", return_value=Opener(Stream(b"x" * len(self.body)))):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                stage.fetch(self.source, "hf-mirror.com", self.root, self.name, self.spec)
        self.assertFalse((self.root / self.name).exists())

    def test_existing_unverified_files_are_not_overwritten(self):
        path = self.root / self.name
        path.parent.mkdir()
        path.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
            stage.fetch(self.source, "hf-mirror.com", self.root, self.name, self.spec)
        self.assertEqual(path.read_bytes(), b"keep")

    def test_redirect_must_stay_https(self):
        from urllib.request import Request
        for target in ("http://example/somewhere", "https://name:pass@example/somewhere"):
            with self.assertRaises(ValueError):
                stage.HTTPSRedirects().redirect_request(Request("https://example/"), None, 302, "", {}, target)


if __name__ == "__main__":
    unittest.main()
