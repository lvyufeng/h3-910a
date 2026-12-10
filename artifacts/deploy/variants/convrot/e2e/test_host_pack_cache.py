"""Offline tests for opt-in host storage; only tiny local synthetic weights are packed."""
from contextlib import contextmanager
import errno
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from . import host_pack_cache as mod


def sha(x): return hashlib.sha256(x).hexdigest()


def packed_reference(raw,n,k):
    out=bytearray()
    for n0 in range(0,n,64):
        for k0 in range(0,k,32):
            for row in range(n0,n0+64):
                out.extend(raw[row*k+k0:row*k+k0+32])
    return bytes(out)


class CacheTests(unittest.TestCase):
    def test_sealed_bytes_cow_no_source_repack_on_hit(self):
        n,k=128,96; buf=bytes((j*17+j//k)%256 for j in range(n*k)); golden=packed_reference(buf,n,k)
        read=Mock(return_value=buf); ident=Mock(); c=mod._Cache(len(buf),ident)
        def put(m):
            self.assertEqual(m[:],golden); m[:2]=b'xx'  # deliberate MAP_PRIVATE mutation
        try:
            c.transfer('k',(n,k),read,put); ent=c.entries['k']; self.assertEqual((ent.source_sha256,ent.packed_sha256),(sha(buf),sha(golden)))
            c.transfer('k',(n,k),read,put)
            self.assertEqual((c.bytes,c.misses,c.hits,c.hit_bytes),(len(buf),1,1,len(buf)));read.assert_called_once()
            # A rejected pwrite can still change timestamps on some kernels.
            # Test normal reuse first, then denial; don't require the identity
            # guard to accept a post-tamper stamp even if data remained sealed.
            with self.assertRaises(OSError) as error: os.pwrite(ent.fd,b'X',0)
            self.assertEqual(error.exception.errno,errno.EPERM)
            self.assertEqual(os.pread(ent.fd,len(golden),0),golden)
            if mod.ls.bp.rq._file_stamp(os.fstat(ent.fd))!=ent.stamp:
                with self.assertRaisesRegex(ValueError,'identity lost'): c.transfer('k',(n,k),read,put)
        finally: c.close()
        self.assertFalse(c.entries);self.assertEqual(c.bytes,0)
        with self.assertRaises(OSError): os.fstat(ent.fd)
        with self.assertRaisesRegex(ValueError,'closed'): c.transfer('k',(n,k),read,put)

    def test_budget_and_partial_publish(self):
        size=64*32; key=(10,'fc2'); good=bytes(size)
        for fail in ('size','short_read','put','stamp','quota','hit'):
            with self.subTest(fail=fail):
                identity=Mock(); c=mod._Cache(size-1 if fail=='size' else size,identity)
                def put(m):
                    if fail=='put': raise RuntimeError('target rejected')
                if fail in ('quota','hit'): c.transfer(key,(64,32),lambda:good,put)
                if fail=='stamp': identity.side_effect=[None,None,None,ValueError('identity changed')]
                if fail=='hit': identity.side_effect=ValueError('stale descriptor')
                newkey=key+(1,) if fail=='quota' else key
                with self.assertRaises((RuntimeError,ValueError)):
                    c.transfer(newkey,(64,32),lambda:good[:-1] if fail=='short_read' else good,put)
                self.assertTrue(c.closed);self.assertFalse(c.entries);self.assertEqual(c.bytes,0)

    def test_cohort_admission_no_thrash_and_strict_types(self):
        full=mod.MAX_PAYLOAD; block=mod.BLOCK_PAYLOAD; scratch=mod.WORKER_SCRATCH; reserve=6<<30
        self.assertEqual((full,full*8),(15414067200,123312537600))
        def plan(payload,workers,limit): return mod.cache_plan(worker_cache_bytes=payload,worker_count=workers,cohort_budget_bytes=limit,host_reserve_bytes=reserve)
        with self.assertRaises(ValueError): plan(full,8,8*full)
        with self.assertRaises(ValueError): plan(full+1,1,1<<40)
        with self.assertRaises(ValueError): plan(block-1,1,1<<40)
        with self.assertRaises(ValueError): plan(block,True,1<<40)
        with self.assertRaises(ValueError): plan(block,9,1<<40)
        p=plan(3*block+5000,2,2*(3*block+scratch));self.assertEqual((p['first_cached_layer'],p['stop_cached_layer']),(10,13))
        self.assertEqual(p['worker_payload_cap'],3*block)
        for rem in (0,block,3*block):
            req=reserve+2*(rem+scratch);mod._admit(p,rem,req)
            with self.assertRaises(ValueError): mod._admit(p,rem,req-1)

    def test_cgroup_v1_v2_nested_limits_and_host_availability(self):
        f=mod._memory_mounts
        m='5 2 12:2 / /sys/fs/cgroup rw - cgroup2 cgroup rw'; g='0::/workers/c37\n'
        kind,chain=f(g,m);self.assertEqual(kind,'v2');self.assertEqual(tuple(str(p) for p in chain),('/sys/fs/cgroup/workers/c37','/sys/fs/cgroup/workers','/sys/fs/cgroup'))
        v1='9 2 12:1 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory'
        kind,chain=f('2:memory:/job\n'+g,m+'\n'+v1);self.assertEqual((kind,len(chain)),('v1',2))
        with self.assertRaises(ValueError): f(g,m.replace('12:2 / ','12:2 /delegated '))
        with self.assertRaises(ValueError): f('0::/../bad',m)
        with TemporaryDirectory() as temp:
            base=Path(temp); leaf=base/'leaf';leaf.mkdir(); cpuinfo=base/'meminfo'; cpuinfo.write_text('MemAvailable:   20 kB\n')
            for target,lim,usage in [(leaf,'max','10'),(base,'2000','880')]:
                (target/'memory.max').write_text(lim);(target/'memory.current').write_text(usage)
            original=Path.read_text
            def fake_read(self,*args,**kwargs):
                if str(self)=='/proc/meminfo': return original(cpuinfo)
                if str(self) in ('/proc/self/cgroup','/proc/self/mountinfo'): return 'fixture'
                return original(self,*args,**kwargs)
            with patch.object(Path,'read_text',fake_read),patch.object(mod,'_memory_mounts',return_value=('v2',(leaf,base))):
                self.assertEqual(mod._host_headroom(),1120)
                (leaf/'memory.max').write_text('900');self.assertEqual(mod._host_headroom(),890)
                (base/'memory.max').write_text('max');(leaf/'memory.max').write_text('max');self.assertEqual(mod._host_headroom(),20480)

    @contextmanager
    def fake_store(self,path):
        # Two transient fixture layers; actual bridge/store never created.
        n,k=64,96; templ=SimpleNamespace(layer='mlp.fc1',n=n,k=k); l=mod.ls
        raw={i:bytes((i+j*7+j//n)%256 for j in range(n*k)) for i in (10,11)}
        with path.open('wb') as f:
            for i in (10,11): f.write(raw[i]+bytes([i])*4)
        with path.open('rb') as f:
            fd=f.fileno(); stamp=l.bp.rq._file_stamp(os.fstat(fd)); plan=l._TenPlusOne();plan.contents=list(range(10))+[11]
            slots=[{} for _ in range(11)]; slots[10]={'mlp.fc1.weight':'w','scale':'s'}
            layers={i:{'mlp.fc1.weight':l.Span('I8',(n,k),(i-10)*(n*k+4),(i-10)*(n*k+4)+n*k),
                       'scale':l.Span('F32',(1,),(i-10)*(n*k+4)+n*k,(i-9)*(n*k+4))} for i in raw}
            st=Mock(); st._fd=fd; st._stamp=stamp;st._plan=plan;st._slots=slots;st._layers=layers;st._authorize=lambda:True
            st.stats={'full_sha256':l.bp.FULL_SHA,'header_sha256':l.bp.pins.HEADER_SHA,'marker_count':200,'registrations':4,'fills':[0]*50,'layout_read_pack_s':0.}
            observed=[];st._put.side_effect=lambda name,buf:observed.append((name,sha(buf)))
            with patch.object(l.bp.pins,'WEIGHTS_PATH',str(path)),patch.object(l.bp,'SPECS',{'fc1':templ}),patch.object(mod,'BLOCK_PAYLOAD',n*k),patch.object(mod,'MAX_PAYLOAD',40*n*k),patch.object(mod,'_host_headroom',return_value=1<<40):
                yield st,raw,observed

    def test_baseline_is_unmodified_while_candidate_reuses_and_restore_refills(self):
        with TemporaryDirectory() as d,self.fake_store(Path(d)/'weights') as (st,w,actual):
            kw=dict(worker_cache_bytes=6144,cohort_budget_bytes=1<<32,worker_count=1,host_reserve_bytes=1<<30,authorize=lambda:True)
            before=st._fill
            with mod.cached_transients(st,**kw) as c:
                self.assertIsNone(st._plan.contents[-1])
                with self.assertRaisesRegex(ValueError,'another process-local'):
                    with mod.cached_transients(st,**kw):pass
                for i in [10,11,10]:
                    with c.layer(i):pass
                r=c.receipt();self.assertEqual((r['hits'],r['misses'],r['bypass_fills'],r['payload_bytes']),(1,1,1,6144))
                ent=r['entries'][0];self.assertEqual(ent['source_sha256'],sha(w[10]));self.assertEqual(ent['packed_sha256'],sha(packed_reference(w[10],64,96)));self.assertLess(len(json.dumps(r)),1800)
                self.assertEqual(actual,[('w',ent['packed_sha256']),('s',sha(bytes([10])*4))]*2)
                st._fill.assert_called_once_with(10,11)
            self.assertIs(st._fill,before);self.assertIsNone(st._plan.contents[-1]);self.assertFalse(c.cache.entries)
            with self.assertRaises(ValueError):
                with c.layer(10):pass

    def test_replaced_named_source_refuses_before_hit(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'weights'
            with self.fake_store(path) as (st,w,actual):
                kw=dict(worker_cache_bytes=6144,cohort_budget_bytes=1<<32,worker_count=1,host_reserve_bytes=1<<30,authorize=lambda:True)
                with mod.cached_transients(st,**kw) as c:
                    with c.layer(10):pass
                    with c.layer(11):pass
                    # Replace by a distinct inode, even on the same filesystem with same bytes.
                    altered=Path(d)/'other';altered.write_bytes(path.read_bytes());os.replace(altered,path)
                    with self.assertRaisesRegex(ValueError,'pinned file'):
                        with c.layer(10):pass
                self.assertEqual(len(actual),2);self.assertFalse(c.cache.entries)

    def test_missing_explicit_approval_precedes_store_access(self):
        for guard in (None,False,lambda:None,lambda:1):
            with self.assertRaises(ValueError):
                with mod.cached_transients(None,worker_cache_bytes=1,cohort_budget_bytes=1,worker_count=1,host_reserve_bytes=1,authorize=guard):pass


if __name__=='__main__':unittest.main()
