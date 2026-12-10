"""C48 offline byte identity, copy isolation, and store integration checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from . import immutable_pack_cache as hw
from . import test_host_pack_cache as helpers


class ImmutableCache(unittest.TestCase):
    def test_mutating_transfer_never_alters_immutable_payload(self):
        n,k=128,96; data=bytes((i*17+i//k)%256 for i in range(n*k)); golden=helpers.packed_reference(data,n,k)
        read=Mock(return_value=data); c=hw._BytesCache(n*k,lambda: True)
        def consume(buf):
            self.assertIs(type(buf),bytearray); self.assertEqual(bytes(buf),golden);buf[:]=bytes(len(buf))
        for i in range(3): c.transfer(17,(n,k),read,consume)
        e=c.entries[17];self.assertIs(type(e.payload),bytes);self.assertEqual(e.payload,golden)
        self.assertEqual((e.source_sha256,e.packed_sha256),(helpers.sha(data),helpers.sha(golden)))
        read.assert_called_once();self.assertEqual((c.misses,c.hits,c.temporary_copy_bytes),(1,2,3*n*k));c.close()
        self.assertTrue(c.closed);self.assertFalse(c.entries);self.assertEqual(c.bytes,0)

    def test_cannot_publish_after_fault_or_exceed_cap(self):
        for phase in ('cap','short','throw','stamp'):
            with self.subTest(phase=phase):
                ident=Mock(); c=hw._BytesCache(2048,ident); ok=bytes(2048)
                if phase=='cap': c.transfer(1,(64,32),lambda:ok,lambda b:None)
                if phase=='stamp':ident.side_effect=[None,None,None,ValueError('stale')]
                consume=Mock(side_effect=RuntimeError('fault') if phase=='throw' else None)
                with self.assertRaises((ValueError,RuntimeError)):
                    c.transfer(2,(64,32),lambda:ok[:-1] if phase=='short' else ok,consume)
                self.assertTrue(c.closed);self.assertEqual((c.bytes,c.entries),(0,{}))

    def test_adapter_never_invokes_sealed_cache_backend(self):
        fixture=helpers.CacheTests()
        with TemporaryDirectory() as d,fixture.fake_store(Path(d)/'w') as (st,weights,observed):
            kw=dict(worker_cache_bytes=6144,cohort_budget_bytes=1<<32,worker_count=1,host_reserve_bytes=1<<30,authorize=lambda:True)
            with patch.object(hw.base._Cache,'transfer',side_effect=AssertionError('wrong backend')),patch.object(hw.base.mmap,'mmap',side_effect=AssertionError('mmap called')),patch.object(hw.base.os,'memfd_create',side_effect=AssertionError('memfd called')):
                with hw.cached_transients(st,**kw) as candidate:
                    for i in (10,11,10):
                        with candidate.layer(i):pass
                    r=candidate.receipt();self.assertEqual((r['hits'],r['misses'],r['payload_bytes'],r['temporary_copy_bytes']),(1,1,6144,12288))
                    self.assertNotIn('mapped_copy_and_sync_s',r);self.assertEqual(r['entries'][0]['source_sha256'],helpers.sha(weights[10]));self.assertNotIn('payload',r['entries'][0])
            self.assertEqual(st._plan.contents,list(range(10))+[None]);self.assertTrue(candidate.cache.closed)
            self.assertEqual(observed[0],observed[2]);self.assertEqual(observed[1],observed[3])

if __name__=='__main__':unittest.main()
