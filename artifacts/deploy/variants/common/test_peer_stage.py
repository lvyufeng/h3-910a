"""Unit tests for exact allowlists, pinning and the staging range contract."""
import argparse
from io import BytesIO
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import peer_stage_pull as client
import peer_stage_server as server


class Response(BytesIO):
    def __init__(self, body, status, headers):
        super().__init__(body)
        self.status = status
        self.values = headers

    def getheader(self, key):
        return self.values.get(key)


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.data = b"safe staging fixture"
        self.digest = hashlib.sha256(self.data).hexdigest()

    def test_allowlist_rejects_prefix_trick_and_partial(self):
        sub = self.root / "sub"
        sub.mkdir()
        other = self.root / "sub-more"
        other.mkdir()
        release = other / "release.safetensors"
        release.write_bytes(self.data)
        manifest = self.root / "allow.json"

        def check(file):
            manifest.write_text(json.dumps({"first": {"path": str(file), "bytes": len(self.data), "sha256": self.digest}}))
            return server.read_manifest(manifest, [sub])

        with self.assertRaises(ValueError):
            check(release)
        candidate = sub / "x.partial"
        candidate.write_bytes(self.data)
        with self.assertRaises(ValueError):
            check(candidate)
        final = sub / "x.safetensors"
        final.write_bytes(self.data)
        self.assertEqual(check(final)["first"]["target"], final)
        manifest.write_text('{"canary": 1, "canary": 2}')
        with self.assertRaises(ValueError):
            server.read_manifest(manifest, [sub])

    def test_range_parser_is_exclusive_and_strict(self):
        self.assertEqual(server.byte_range(None, 10), (0, 10, False))
        self.assertEqual(server.byte_range("bytes=2-4", 10), (2, 5, True))
        self.assertEqual(server.byte_range("bytes=2-", 10), (2, 10, True))
        for value in ("bytes=-2", "bytes=10-", "bytes=2-14", "bytes=4-3", "bytes=2-4,6-8"):
            with self.assertRaises(ValueError):
                server.byte_range(value, 10)

    def test_approved_ip_must_be_tailnet(self):
        self.assertEqual(server.peer_address("100.100.100.100"), "100.100.100.100")
        for bad in ("127.0.0.1", "1.1.1.1", "::1", "100.128.0.1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                server.peer_address(bad)

    def invoke(self, response, path):
        with patch.object(client.ssl, "create_default_context"), patch.object(client.http.client, "HTTPSConnection") as conn:
            conn.return_value.getresponse.return_value = response
            try:
                n = client.pull("100.100.100.100", 28421, self.root / "cert.pem", "tag", "object", path,
                                len(self.data), self.digest)
            finally:
                self.last = conn.return_value.request.call_args
        return n

    def test_resume_checks_exact_header_and_digest(self):
        path = self.root / "final"
        part = self.root / "final.peer-partial"
        part.write_bytes(self.data[:5])
        headers = {"Content-Length": str(len(self.data) - 5),
                   "Content-Range": f"bytes 5-{len(self.data) - 1}/{len(self.data)}", "ETag": f'"{self.digest}"'}
        with self.assertRaisesRegex(ValueError, "Content-Range"):
            self.invoke(Response(self.data[5:], 206, {**headers, "Content-Range": "bytes 0-2/3"}), path)
        self.assertEqual(part.stat().st_size, 5)
        self.assertEqual(self.invoke(Response(self.data[5:], 206, headers), path), len(self.data) - 5)
        self.assertEqual(path.read_bytes(), self.data)
        self.assertEqual(self.last.kwargs["headers"]["Range"], f"bytes=5-{len(self.data) - 1}")
        self.assertFalse(part.exists())

    def test_wrong_digest_never_publishes(self):
        p = self.root / "result"
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            self.invoke(Response(b"0" * len(self.data), 200,
                                 {"Content-Length": str(len(self.data)), "ETag": f'"{self.digest}"'}), p)
        self.assertFalse(p.exists())

    def test_existing_symlink_refused_before_network(self):
        p = self.root / "result"
        p.symlink_to(self.root / "x")
        with self.assertRaises(ValueError):
            self.invoke(None, p)
        self.assertIsNone(self.last)


if __name__ == "__main__":
    unittest.main()
