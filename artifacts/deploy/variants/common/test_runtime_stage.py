"""Roundtrip tests of allowed runtime source tree and no-overwrite checks."""
import gzip
import hashlib
from io import BytesIO
from pathlib import Path
import tarfile
import tempfile
import unittest

from runtime_receive import canonical, link_target, receive
from runtime_send import add_runtime


class TestRuntimeStage(unittest.TestCase):
    def test_runtime_tar_roundtrip_and_optional_code_models_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src = root / 'python_package'
            src.mkdir()
            (src / 'modeling.py').write_text('class MyModel: pass\n')
            (src / 'checkpoint.safetensors').write_bytes(b'not runtime data')
            (src / 'alias.py').symlink_to('modeling.py')
            stream = BytesIO()
            with gzip.GzipFile(fileobj=stream, mode='wb', mtime=0) as gz, tarfile.open(fileobj=gz, mode='w|') as tar:
                n, members = add_runtime(tar, [(src, 'site/test_package/models')])
            data = stream.getvalue()
            out = root/'out'
            out.mkdir()
            report = receive(BytesIO(data), out)
            self.assertEqual(report['entries'], members)
            self.assertEqual(report['uncompressed_bytes'], n)
            self.assertEqual((out/'site/test_package/models/alias.py').read_text(), 'class MyModel: pass\n')
            self.assertFalse((out/'site/test_package/models/checkpoint.safetensors').exists())
            self.assertEqual(report['manifest_sha256'], hashlib.sha256((out/'runtime-source-manifest.json').read_bytes()).hexdigest())
            for bad in (data[:-8], data[:-3] + b'bad'):
                rejected = root/('reject-' + str(len(bad)))
                rejected.mkdir()
                with self.assertRaises((ValueError, EOFError, OSError)):
                    receive(BytesIO(bad), rejected)
                self.assertFalse((rejected/'runtime-receipt.json').exists())

    def test_bind_only_to_explicit_archive_paths(self):
        for p in ('.ssh/id', 'site/../x', 'site//pkg', '/site/pkg', 'outside/pkg', 'site/p/hf_cache/f'):
            with self.subTest(p=p), self.assertRaises(ValueError):
                canonical(p)
        parent = canonical('site/package/module.py')
        for p in ('../../outside', '/etc/passwd', '../../../site/x'):
            with self.subTest(p=p), self.assertRaises(ValueError):
                link_target(parent,p)


if __name__ == '__main__':
    unittest.main()
