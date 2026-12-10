"""Optional host-only prepack reuse for already admitted single-worker layer_staging.

This library does not launch a model or change the baseline store. A complete
prefix of transient blocks (10..49) can be cached in **process-private**, sealed
Linux memfds. The same transient NPU slot, H2D copies, and baseline projection
objects remain in use. No object crosses process, host or controller boundaries;
workers have independent caches. Do not fork or share the store while active.

Two distinct budgets: maximum cache payload per worker, and an explicitly
approved cohort peak (cache + worst-case read/repack scratch times the declared
number of workers). Host and visible memory-cgroup headroom are live refusal
gates, not reservations. The external caller owns cohort coordination; unknown
or inaccessible cgroup limits refuse admission. No overcommit, implicit cache,
eviction loop, fallback on an integrity failure, or disk artifact. No default
use by C43. The only intended public interfaces are cache_plan and cached_transients.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import mmap
import os
from pathlib import Path, PurePosixPath
import re
import threading
import time
from types import MappingProxyType

if __package__:
    from . import layer_staging as ls
else:
    import layer_staging as ls

LAYOUT = 'convrot:C03:I8:[N/64,K/32,64,32]:v1'
BLOCK_PAYLOAD = sum(s.n*s.k for s in ls.bp.SPECS.values())
MAX_PAYLOAD = (ls.BLOCKS-ls.PERMANENT)*BLOCK_PAYLOAD
# Baseline passthrough for non-selected blocks may coexist with an original and
# packed largest matrix; allow additional interpreter/metadata/transfer scratch.
WORKER_SCRATCH = 2*max(s.n*s.k for s in ls.bp.SPECS.values()) + (64<<20)
# No weights or file descriptors in global state. One context per worker, so
# nested adapters cannot independently spend the same admitted RAM budget.
_WORKER_CONTEXT = threading.Lock()


def _need(ok,code):
    if not ok: raise ValueError(code)


def cache_plan(*,worker_cache_bytes,cohort_budget_bytes,worker_count,host_reserve_bytes):
    vals=(worker_cache_bytes,cohort_budget_bytes,worker_count,host_reserve_bytes)
    _need(all(type(v) is int and v>0 for v in vals) and 1<=worker_count<=8,'invalid positive integer cache budgets or worker count')
    _need(BLOCK_PAYLOAD<=worker_cache_bytes<=MAX_PAYLOAD,'cache cap must cover at least one block and at most forty')
    blocks=worker_cache_bytes//BLOCK_PAYLOAD; payload=blocks*BLOCK_PAYLOAD
    cohort_peak=worker_count*(payload+WORKER_SCRATCH)
    _need(cohort_peak<=cohort_budget_bytes,'declared cohort exceeds authorized cache and scratch budget')
    return dict(worker_count=worker_count,requested_worker_cache_bytes=worker_cache_bytes,
                worker_payload_cap=payload,worker_scratch_allowance=WORKER_SCRATCH,cohort_peak=cohort_peak,
                cohort_budget_bytes=cohort_budget_bytes,host_reserve_bytes=host_reserve_bytes,
                first_cached_layer=ls.PERMANENT,stop_cached_layer=ls.PERMANENT+blocks)


def _unescape(s):
    return re.sub(r'\\([0-7]{3})',lambda m:chr(int(m.group(1),8)),s)


def _cg_path(s):
    path=PurePosixPath(s); _need(path.is_absolute() and '..' not in path.parts,'unsafe cgroup path'); return path


def _memory_mounts(cgroup,mountinfo):
    # Resolve using both mount root and mountpoint; never silently treat a hidden
    # ancestor limit on a delegated subtree as unlimited. In this initial path
    # require a root-visible mount. Prefer v1 memory in a hybrid hierarchy.
    groups={}
    for line in cgroup.splitlines():
        ident,ctrl,path=line.split(':',2)
        if 'memory' in ctrl.split(','): groups['v1']=_cg_path(path)
        if ident=='0' and ctrl=='': groups['v2']=_cg_path(path)
    kind='v1' if 'v1' in groups else 'v2'
    _need(kind in groups,'unsupported or hidden memory cgroup')
    for line in mountinfo.splitlines():
        left,right=line.split(' - ',1); fields=left.split(); end=right.split(); fs=end[0]
        ok=fs=='cgroup2' if kind=='v2' else fs=='cgroup' and 'memory' in end[2].split(',')
        if not ok or _unescape(fields[3])!='/': continue
        mount=Path(_cg_path(_unescape(fields[4]))); group=groups[kind]; leaf=mount.joinpath(*group.parts[1:]); out=[]
        while True:
            out.append(leaf)
            if leaf==mount: break
            leaf=leaf.parent
        return kind,tuple(out)
    raise ValueError('no root-visible memory cgroup hierarchy; refuse cache')


def _host_headroom():
    info=Path('/proc/meminfo').read_text(); m=re.search(r'^MemAvailable:\s+(\d+)\s+kB$',info,re.M)
    _need(m is not None,'MemAvailable missing'); host=int(m.group(1))*1024
    kind,dirs=_memory_mounts(Path('/proc/self/cgroup').read_text(),Path('/proc/self/mountinfo').read_text())
    maxname,usename=('memory.max','memory.current') if kind=='v2' else ('memory.limit_in_bytes','memory.usage_in_bytes')
    headroom=host
    for idx,p in enumerate(dirs):
        limit=p/maxname
        # v2 root is exceptional and does not expose memory.max. Confirm real
        # root cgroup metadata and enabled memory controller before treating it as such.
        if idx==len(dirs)-1 and kind=='v2' and not limit.exists():
            _need('memory' in (p/'cgroup.controllers').read_text().split(),'unknown root memory constraints'); continue
        raw=limit.read_text().strip(); used=int((p/usename).read_text().strip()); _need(used>=0,'invalid cgroup usage')
        if kind=='v2' and raw=='max': continue
        lim=int(raw); _need(lim>=0,'invalid cgroup limit'); headroom=min(headroom,max(0,lim-used))
    return headroom


def _admit(plan,remaining,headroom):
    _need(type(headroom) is int and headroom>=0 and 0<=remaining<=plan['worker_payload_cap'],'invalid memory observation')
    _need(headroom>=plan['host_reserve_bytes']+plan['worker_count']*(remaining+plan['worker_scratch_allowance']),
          'insufficient host/cgroup available RAM for declared cohort')


_SEALS=fcntl.F_SEAL_WRITE|fcntl.F_SEAL_SHRINK|fcntl.F_SEAL_GROW|fcntl.F_SEAL_SEAL


@dataclass(frozen=True,repr=False)
class _Entry:
    fd:int
    size:int
    stamp:tuple
    source_sha256:str
    packed_sha256:str


class _Cache:
    """No public buffer handle. An entry publishes only after packed-content and seals verify."""
    def __init__(self,budget,identity):
        self.budget=budget; self.identity=identity; self.entries={}; self.bytes=0; self.closed=False
        self.hits=self.misses=0; self.hit_bytes=0; self.build_s=self.slot_copy_s=0.

    def _build(self,shape,read):
        n,k=shape; size=n*k; _need(size>0 and size<=self.budget-self.bytes,'cache hard cap')
        fd=os.memfd_create('h3-private-host-pack',os.MFD_ALLOW_SEALING|os.MFD_CLOEXEC)
        try:
            # Allocate before filling; failures leave no live published entry.
            os.ftruncate(fd,size); os.posix_fallocate(fd,0,size)
            raw=read(); _need(len(raw)==size,'wrong source span'); source_sha=hashlib.sha256(raw).hexdigest()
            with mmap.mmap(fd,size,access=mmap.ACCESS_WRITE) as dest:
                ls.bp.pack_static_weight(raw,n,k,dest); packed_sha=hashlib.sha256(dest).hexdigest()
            del raw
            fcntl.fcntl(fd,fcntl.F_ADD_SEALS,_SEALS)
            with mmap.mmap(fd,size,access=mmap.ACCESS_READ) as verify:
                _need(hashlib.sha256(verify).hexdigest()==packed_sha,'sealed cache contents differ')
            self.identity(); ent=_Entry(fd,size,ls.bp.rq._file_stamp(os.fstat(fd)),source_sha,packed_sha)
            self._entry_identity(ent); return ent
        except BaseException:
            os.close(fd); raise

    @staticmethod
    def _entry_identity(entry):
        _need(ls.bp.rq._file_stamp(os.fstat(entry.fd))==entry.stamp and
              fcntl.fcntl(entry.fd,fcntl.F_GET_SEALS)&_SEALS==_SEALS,'sealed cache identity lost')

    def transfer(self,key,shape,reader,put):
        _need(not self.closed,'closed host cache')
        fresh=key not in self.entries; ent=None
        try:
            self.identity()
            if fresh:
                begin=time.perf_counter(); ent=self._build(shape,reader); self.build_s+=time.perf_counter()-begin
            else:
                ent=self.entries[key]; self._entry_identity(ent); _need(ent.size==shape[0]*shape[1],'conflicting cache geometry')
            # Torch.frombuffer needs a writable buffer. MAP_PRIVATE does not
            # mutate the sealed backing object. The trusted store._put only reads
            # this view, and synchronizes the H2D before we unmap it.
            self.identity(); begin=time.perf_counter()
            with mmap.mmap(ent.fd,ent.size,access=mmap.ACCESS_COPY) as transient_view: put(transient_view)
            self.slot_copy_s+=time.perf_counter()-begin; self.identity()
            if fresh:
                self.entries[key]=ent; self.bytes+=ent.size; self.misses+=1; ent=None
            else:
                self.hits+=1; self.hit_bytes+=ent.size
        except BaseException:
            if fresh and ent is not None: os.close(ent.fd)
            self.close(); raise

    def close(self):
        self.closed=True
        for entry in self.entries.values(): os.close(entry.fd)
        self.entries.clear(); self.bytes=0


class _Candidate:
    def __init__(self,store,plan,authorize):
        self.st,self.plan,self.authorize=store,MappingProxyType(plan.copy()),authorize
        self.source=(ls.bp.FULL_SHA,ls.bp.pins.HEADER_SHA,tuple(store._stamp),LAYOUT)
        self.cache=_Cache(plan['worker_payload_cap'],self._source_identity); self.minimum_headroom=None
        self._manifest={}; self.bypasses=0
        for i in range(plan['first_cached_layer'],plan['stop_cached_layer']):
            for key,spec in ls.bp.SPECS.items():
                name=spec.layer+'.weight'; span=store._layers[i][name]
                _need(span.dtype=='I8' and span.shape==(spec.n,spec.k) and span.size==spec.n*spec.k,'untrusted cache span')
                self._manifest[i,name]=span

    def _source_identity(self):
        st=self.st; st._thread_guard(); st._identity(); _need(not self.cache.closed,'host cache invalidated')
        # fstat protects the open file. Rechecking the named path catches an
        # unlink/rename/replacement even before the store's final checked_file exit.
        p=Path(ls.bp.pins.WEIGHTS_PATH)
        _need(p.resolve(strict=True)==p and ls.bp.rq._file_stamp(os.stat(p,follow_symlinks=False))==self.source[2],
              'checkpoint path no longer names pinned file')
        _need((st.stats['full_sha256'],st.stats['header_sha256'])==self.source[:2],'source scope changed')

    def _budget(self):
        h=_host_headroom(); self.minimum_headroom=h if self.minimum_headroom is None else min(h,self.minimum_headroom)
        _admit(self.plan,self.cache.budget-self.cache.bytes,h)

    def _fill(self,slot,index):
        st=self.st; ls._authorize(self.authorize); self._source_identity(); self._budget()
        if (slot!=ls.TRANSIENT or not self.plan['first_cached_layer']<=index<self.plan['stop_cached_layer']):
            self.bypasses+=1; return st._fill(slot,index)
        ls._authorize(st._authorize); st._budget(); st._torch.npu.synchronize()
        for name,span in st._layers[index].items():
            if span.dtype=='U8': continue
            dest=st._slots[slot][name]
            if span.dtype=='I8':
                self._budget(); _need(span==self._manifest[index,name],'source offset/shape changed')
                key=(self.source,index,name,span); self.cache.transfer(key,span.shape,
                    lambda:ls.read_span(st._fd,span),lambda view:st._put(dest,view))
            else:
                begin=time.perf_counter(); raw=ls.read_span(st._fd,span); st.stats['layout_read_pack_s']+=time.perf_counter()-begin
                st._put(dest,raw); del raw
        self._source_identity(); st._budget(); st.stats['fills'][index]+=1

    @contextmanager
    def layer(self,index):
        st=self.st; ls._authorize(self.authorize); ls._authorize(st._authorize)
        self._source_identity(); self._budget(); st._budget()
        token=st._plan.take(index,self._fill)
        try: yield ls._Borrow(st,token)
        except BaseException:
            st._plan.failed=True; raise
        finally:
            try: st._torch.npu.synchronize()
            except BaseException: st._plan.failed=True; raise
            finally: st._plan.active=None

    def global_aux(self,name): return self.st.global_aux(name)

    def receipt(self):
        c=self.cache
        return dict(layout=LAYOUT,policy='whole-layer fixed prefix of 10..49; process local, no cross-worker sharing',
              plan=self.plan.copy(),payload_bytes=c.bytes,source_sha256=self.source[0],hits=c.hits,misses=c.misses,
              bypass_fills=self.bypasses,hit_bytes=c.hit_bytes,cold_pack_and_seal_s=c.build_s,
              mapped_copy_and_sync_s=c.slot_copy_s,minimum_available_bytes=self.minimum_headroom,
              entries=[{'layer':i,'tensor':n,'size':e.size,'source_sha256':e.source_sha256,'packed_sha256':e.packed_sha256}
                       for (_,i,n,_),e in c.entries.items()])


@contextmanager
def cached_transients(store,*,worker_cache_bytes,cohort_budget_bytes,worker_count,host_reserve_bytes,authorize):
    """Wrap an already admitted open_store, with no class/global/instance patching.

    ``authorize()`` must independently approve THIS process/cohort cache budget;
    ``store`` retains its original device/lease guard. Use candidate.layer only
    while this context is open, no concurrent borrows from the baseline store.
    Budget under-admission means only the fixed prefix is cached, NOT that memory
    is automatically shared by 8x1 workers. The original 10 permanent slots are
    unaffected. Call receipt() before closing; never export any raw buffer.
    """
    ls._authorize(authorize); ls._authorize(store._authorize); store._thread_guard(); store._identity()
    p=store._plan; _need(not p.closed and not p.failed and p.active is None and
                          p.contents[:ls.PERMANENT]==list(range(ls.PERMANENT)),'baseline store not ready')
    _need(store.stats.get('marker_count')==200 and store.stats.get('registrations')==4,'not initialized on verified layout')
    plan=cache_plan(worker_cache_bytes=worker_cache_bytes,cohort_budget_bytes=cohort_budget_bytes,
                    worker_count=worker_count,host_reserve_bytes=host_reserve_bytes)
    _need(_WORKER_CONTEXT.acquire(blocking=False),'another process-local cache already owns the worker RAM budget')
    try:
        candidate=_Candidate(store,plan,authorize)
        try:
            candidate._source_identity(); candidate._budget(); store._torch.npu.synchronize(); p.contents[ls.TRANSIENT]=None
            yield candidate
        finally:
            try: store._torch.npu.synchronize()
            finally:
                if p.active is not None: p.failed=True
                p.contents[ls.TRANSIENT]=None; candidate.cache.close()
    finally: _WORKER_CONTEXT.release()
