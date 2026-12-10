"""Offline tests: C84 readback is idempotent and never reruns the model."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from . import reconcile_round_receipt as m


class ReceiptRecovery(unittest.TestCase):
    def test_exact_success_and_failure_preserved(self):
        here=Path(__file__).parent
        for key in ('c79','c82','c84'):
            run,cmd=m.request(key);raw=(here/f'ts58_{key}_20261210.json').read_bytes();digest=hashlib.sha256(raw).hexdigest()
            self.assertEqual(m.checked(digest.encode()+b'\n'+raw,run)[::2],(raw,digest))
            self.assertIn('test ! -L receipt.json',cmd);self.assertIn('/bin/cat receipt.json',cmd);self.assertNotIn('python',cmd)
            for invalid in (b'foo',digest.encode()+b'\n'+raw+b' ',b'0'*64+b'\n'+raw):
                with self.assertRaises(ValueError):m.checked(invalid,run)
            with self.assertRaises(ValueError):m.checked(digest.encode()+b'\n'+raw,run+'x')
        for bad in ('c1; echo bad','../c84','c0','c001','c99999'):
            with self.assertRaises(ValueError):m.request(bad)

    def test_local_destination_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)/'receipt.json';self.assertEqual(m.persist(dest,b'one'),'recovered');self.assertEqual(m.persist(dest,b'one'),'already_identical')
            with self.assertRaises(ValueError):m.persist(dest,b'two')
            symlink=Path(d)/'link';symlink.symlink_to(dest)
            with self.assertRaises(ValueError):m.persist(symlink,b'one')
            self.assertEqual(dest.read_bytes(),b'one')

if __name__=='__main__': unittest.main()
