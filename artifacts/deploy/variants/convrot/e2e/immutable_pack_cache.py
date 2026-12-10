"""C48 process-private immutable bytes cache; never writes or maps a cache file.

Admission and source validation are shared with C46; this is a separate explicit
candidate, not a retry/fallback. Each transfer passes an ephemeral writable
bytearray to synchronous store._put. A hit saves read/pack, not host-copy or H2D.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import time

if __package__:
    from . import host_pack_cache as base
else:
    import host_pack_cache as base

ls=base.ls
cache_plan=base.cache_plan
BLOCK_PAYLOAD,MAX_PAYLOAD,WORKER_SCRATCH=base.BLOCK_PAYLOAD,base.MAX_PAYLOAD,base.WORKER_SCRATCH


@dataclass(frozen=True,repr=False)
class _Entry:
    size:int
    source_sha256:str
    packed_sha256:str
    payload:bytes=field(repr=False,compare=False)


class _BytesCache:
    def __init__(self,budget,identity):
        self.budget=budget; self.identity=identity; self.entries={}; self.bytes=0; self.closed=False
        self.hits=self.misses=self.hit_bytes=self.temporary_copy_bytes=0
        self.build_s=self.slot_copy_s=0.

    def _build(self,shape,reader):
        n,k=shape; size=n*k
        base._need(type(n) is int and type(k) is int and 0<size<=self.budget-self.bytes,'cache hard cap')
        raw=reader(); base._need(len(raw)==size,'source span size'); hs=sha256(raw).hexdigest()
        packed=ls.bp.pack_static_weight(raw,n,k); del raw
        # At most raw+packed, packed+frozen, or frozen+transfer coexist; never
        # raw+packed+frozen. Use one matrix at a time; no per-layer raw cache.
        base._need(len(packed)==size,'packed extent'); hp=sha256(packed).hexdigest()
        frozen=bytes(packed); del packed
        base._need(type(frozen) is bytes and sha256(frozen).hexdigest()==hp,'immutable publication digest')
        self.identity(); return _Entry(size,hs,hp,frozen)

    def transfer(self,key,shape,reader,put):
        base._need(not self.closed,'closed host cache'); fresh=key not in self.entries
        try:
            self.identity()
            if fresh:
                start=time.perf_counter(); ent=self._build(shape,reader); self.build_s+=time.perf_counter()-start
            else:
                ent=self.entries[key]; base._need(type(ent.payload) is bytes and ent.size==len(ent.payload)==shape[0]*shape[1],'cache geometry')
            self.identity(); start=time.perf_counter()
            temp=bytearray(ent.payload); put(temp); del temp
            self.slot_copy_s+=time.perf_counter()-start; self.temporary_copy_bytes+=ent.size; self.identity()
            if fresh:
                self.entries[key]=ent; self.bytes+=ent.size; self.misses+=1
            else: self.hits+=1; self.hit_bytes+=ent.size
        except BaseException: self.close(); raise

    def close(self):
        self.closed=True; self.entries.clear(); self.bytes=0


class _Candidate(base._Candidate):
    def __init__(self,st,plan,authorize):
        super().__init__(st,plan,authorize)
        # Parent constructor only allocated an empty bookkeeping object, never a
        # memfd. Replace it *before* any operation; no global or class patching.
        self.cache.close(); self.cache=_BytesCache(plan['worker_payload_cap'],self._source_identity)

    def receipt(self):
        r=super().receipt();r.update(backend='private Python bytes; temporary writable bytearray per H2D',
                                     temporary_copy_bytes=self.cache.temporary_copy_bytes,
                                     cold_pack_freeze_verify_s=r.pop('cold_pack_and_seal_s'),
                                     temp_copy_and_h2d_sync_s=r.pop('mapped_copy_and_sync_s'))
        return r


@contextmanager
def cached_transients(store,*,worker_cache_bytes,cohort_budget_bytes,worker_count,host_reserve_bytes,authorize):
    ls._authorize(authorize); ls._authorize(store._authorize); store._thread_guard(); store._identity()
    p=store._plan; base._need(not p.closed and not p.failed and p.active is None and
                              p.contents[:ls.PERMANENT]==list(range(ls.PERMANENT)),'baseline store not ready')
    base._need(store.stats.get('marker_count')==200 and store.stats.get('registrations')==4,'unverified store')
    plan=cache_plan(worker_cache_bytes=worker_cache_bytes,cohort_budget_bytes=cohort_budget_bytes,
                    worker_count=worker_count,host_reserve_bytes=host_reserve_bytes)
    base._need(base._WORKER_CONTEXT.acquire(blocking=False),'cache RAM budget already held')
    try:
        c=_Candidate(store,plan,authorize)
        try:
            c._source_identity(); c._budget(); store._torch.npu.synchronize(); p.contents[ls.TRANSIENT]=None
            yield c
        finally:
            try: store._torch.npu.synchronize()
            finally:
                if p.active is not None: p.failed=True
                p.contents[ls.TRANSIENT]=None; c.cache.close()
    finally: base._WORKER_CONTEXT.release()
