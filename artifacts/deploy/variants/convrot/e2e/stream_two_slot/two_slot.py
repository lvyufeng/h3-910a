"""C170 runtime substitution: a two-transient-slot store for the lean walk.

New files only.  The pinned ``layer_staging`` and ``immutable_pack_cache``
modules are never edited; C170 mounts these classes at run time by assigning
``p.ls.open_store`` and ``runtime.cache._Candidate`` in ``c170_worker``.

The device arithmetic, weights, kernels and projection/attention paths are
identical to C168.  Only the store's transient slot count (1 -> 2) and the
timing of the next layer's H2D transfer change:

* blocks 0..9 stay in 10 permanent slots, as before;
* blocks 10..49 alternate between two transient slots 10 and 11;
* on entering layer i, the next layer i+1 (if transient) is transferred into
  the other transient slot on a side NPU stream before layer i's borrow is
  yielded, so the H2D copy can overlap layer i's device compute;
* every layer exit still performs the same whole-device synchronise as the
  baseline, so layer i+1 is ready before its borrow is yielded.  The host
  buffer handed to the asynchronous copy is the immutable payload already kept
  by the process-private bytes cache (plus an explicit keep-alive list for the
  small non-I8 spans), so it cannot be freed while the copy is in flight.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import hashlib
import time

try:  # imported as a subpackage of the reviewed e2e directory
    from .. import layer_staging as ls
    from .. import immutable_pack_cache as cache
except ImportError:  # imported as a top-level module from the e2e directory
    import layer_staging as ls
    import immutable_pack_cache as cache

need = ls.need

TRANSIENT_SLOTS = 2
SLOT_COUNT = ls.PERMANENT + TRANSIENT_SLOTS
DEVICE_SLOT_BYTES = ls.DEVICE_SLOT_BYTES
BASELINE_PAYLOAD_BYTES = (ls.PERMANENT + 1) * ls.DEVICE_SLOT_BYTES + ls.FIXED_BYTES
STORE_PAYLOAD_BYTES = SLOT_COUNT * ls.DEVICE_SLOT_BYTES + ls.FIXED_BYTES
EXTRA_SLOT_BYTES = STORE_PAYLOAD_BYTES - BASELINE_PAYLOAD_BYTES


def slot_for(index):
    """Map a layer index to its device slot (permanent 0..9, transient 10/11)."""
    need(type(index) is int and 0 <= index < ls.BLOCKS, 'invalid layer index')
    if index < ls.PERMANENT:
        return index
    return ls.PERMANENT + (index - ls.PERMANENT) % TRANSIENT_SLOTS


class TwoSlotPlan:
    """Borrow state machine for 10 permanent and 2 transient slots.

    ``take``/``valid``/``give`` keep the same contract as the pinned
    ``_TenPlusOne`` state machine.  The extra transient slot exists only so a
    caller can publish a prefetched layer into the other slot before entering
    the current borrow.
    """

    def __init__(self):
        self.contents = [None] * SLOT_COUNT
        self.active = None
        self.serial = 0
        self.failed = False
        self.closed = False

    def take(self, index, fill):
        need(type(index) is int and 0 <= index < ls.BLOCKS and self.active is None
             and not self.failed and not self.closed,
             'invalid, nested or unavailable layer borrow')
        slot = slot_for(index)
        if self.contents[slot] != index:
            self.contents[slot] = None
            try:
                fill(slot, index)
            except BaseException:
                self.failed = True
                raise
            self.contents[slot] = index
        self.serial += 1
        self.active = (slot, index, self.serial)
        return self.active

    def valid(self, token):
        need(not self.closed and not self.failed and self.active is not None
             and self.active == token, 'stale layer borrow')

    def give(self, token):
        self.valid(token)
        self.active = None


class TwoSlotStore(ls._Store):
    """The pinned store with one additional preallocated transient device slot."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._plan = TwoSlotPlan()
        self.stats.update(
            planned_hbm_payload_bytes=STORE_PAYLOAD_BYTES,
            transient_slots=TRANSIENT_SLOTS,
            slot_layout='10 permanent + 2 transient; blocks 10..49 alternate slots 10/11',
            h2d_async_submit_s=0.0,
            async_prefetches=0,
            sync_transient_fills=0,
        )

    def initialize(self):
        # Same admission, marker, global-aux and permanent-slot sequence as the
        # pinned initialize(), with one extra transient slot allocated and left
        # empty (the cache candidate owns its prefetch state).
        self.stats['memory_before_slots'] = self._budget(STORE_PAYLOAD_BYTES)
        for layer in self._layers:
            for span in layer.values():
                if span.dtype == 'U8':
                    marker = ls.parse_marker(ls.read_span(self._fd, span))
                    self.stats['marker_count'] += 1
                    if 'serialized_marker' not in self.stats:
                        self.stats['serialized_marker'] = marker
                    need(marker == self.stats['serialized_marker'],
                         'projection marker mismatch')
        self._identity()
        self._aux = tuple(self._torch.full((32,), v, dtype=self._torch.int8,
                                           device='npu:0') for v in (17, -19))
        for name, span in self._global_spans.items():
            buf = ls.read_span(self._fd, span)
            need(ls.bp.digest(buf) == ls.GLOBALS[name][2], 'global auxiliary identity')
            dst = self._allocate(name, span)
            self._put(dst, buf)
            self._globals[name] = dst
        for slot in range(SLOT_COUNT):
            ls._authorize(self._authorize)
            self._budget(DEVICE_SLOT_BYTES)
            self._slots.append({name: self._allocate(name, span)
                                for name, span in self._layers[0].items()
                                if span.dtype != 'U8'})
            if slot < ls.PERMANENT:
                token = self._plan.take(slot, self._fill)
                self._plan.give(token)
        need(self._plan.contents == list(range(ls.PERMANENT)) + [None] * TRANSIENT_SLOTS,
             'unexpected initialization coverage')
        self.stats['memory_after_slots'] = self._budget()
        return self


@contextmanager
def open_store(torch, npu, lib, *, authorize, workspace_reserve_bytes,
               process_limit_bytes, verify_upload=False):
    """Drop-in replacement for ``layer_staging.open_store`` with two transient slots."""
    ls._authorize(authorize)
    ls.bp._runtime_guard(torch)
    need(type(verify_upload) is bool, 'verify_upload must be boolean')
    ls._memory(torch, STORE_PAYLOAD_BYTES, workspace_reserve_bytes, process_limit_bytes)
    with torch.inference_mode(), ExitStack() as stack:
        ck = stack.enter_context(ls.bp.trusted_checkpoint())
        layers, g = ls.layout(ck[1])
        ls._authorize(authorize)
        regs = ls._register_once(stack, lib)
        store = TwoSlotStore(torch, npu, lib, ck, layers, g, regs, authorize,
                             workspace_reserve_bytes, process_limit_bytes, verify_upload)
        stack.callback(store.close)
        yield store.initialize()


class NoCopyCache(cache._BytesCache):
    """C168 no-per-transfer-copy bytes cache; payloads stay alive for async H2D."""

    def _build(self, shape, reader):
        base = cache.base
        n, k = shape
        size = n * k
        base._need(type(n) is int and type(k) is int and 0 < size <= self.budget - self.bytes,
                   'cache hard cap')
        raw = reader()
        base._need(len(raw) == size, 'source span size')
        hs = hashlib.sha256(raw).hexdigest()
        packed = cache.ls.bp.pack_static_weight(raw, n, k)
        del raw
        base._need(len(packed) == size, 'packed extent')
        hp = hashlib.sha256(packed).hexdigest()
        buffer = bytearray(packed)
        del packed
        base._need(type(buffer) is bytearray
                   and hashlib.sha256(buffer).hexdigest() == hp,
                   'buffered publication digest')
        self.identity()
        return cache._Entry(size, hs, hp, buffer)

    def transfer(self, key, shape, reader, put):
        base = cache.base
        base._need(not self.closed, 'closed host cache')
        fresh = key not in self.entries
        try:
            self.identity()
            if fresh:
                start = time.perf_counter()
                ent = self._build(shape, reader)
                self.build_s += time.perf_counter() - start
            else:
                ent = self.entries[key]
                base._need(type(ent.payload) is bytearray
                           and ent.size == len(ent.payload) == shape[0] * shape[1],
                           'cache geometry')
            self.identity()
            start = time.perf_counter()
            put(ent.payload)
            self.slot_copy_s += time.perf_counter() - start
            self.temporary_copy_bytes += ent.size
            self.identity()
            if fresh:
                self.entries[key] = ent
                self.bytes += ent.size
                self.misses += 1
            else:
                self.hits += 1
                self.hit_bytes += ent.size
        except BaseException:
            self.close()
            raise


class TwoSlotCandidate(cache._Candidate):
    """Cache candidate that prefetches layer i+1 into the other transient slot.

    ``_phase_begin`` / ``_phase`` are optional hooks used by the worker to keep
    the C165 per-layer timers (and add a separate ``prefetch_s`` bucket).
    """

    def __init__(self, st, plan, authorize):
        super().__init__(st, plan, authorize)
        need(isinstance(st._plan, TwoSlotPlan)
             and st.stats.get('transient_slots') == TRANSIENT_SLOTS
             and len(st._slots) == SLOT_COUNT,
             'two-slot candidate requires the two-transient-slot store')
        self.cache.close()
        self.cache = NoCopyCache(plan['worker_payload_cap'], self._source_identity)
        self._stream = None
        self._keepalive = []

    def _phase_begin(self, index):
        pass

    def _phase(self, key, dt):
        pass

    def _side_stream(self):
        if self._stream is None:
            self._stream = self.st._torch.npu.Stream()
        return self._stream

    def _copy_async(self, dest, src):
        """Enqueue one H2D copy on the side stream without a device synchronise."""
        st = self.st
        t = st._torch
        host = t.frombuffer(src, dtype=dest.dtype).view(dest.shape)
        need(host.device.type == 'cpu'
             and host.numel() * host.element_size() == len(src), 'bad host byte view')
        self._keepalive.append(src)
        begin = time.perf_counter()
        with t.npu.stream(self._side_stream()):
            dest.copy_(host, non_blocking=True)
        st.stats['h2d_async_submit_s'] = (st.stats.get('h2d_async_submit_s', 0.0)
                                          + time.perf_counter() - begin)
        st.stats['h2d_bytes'] += len(src)

    def _fill_transient(self, slot, index, *, asynchronous):
        st = self.st
        ls._authorize(self.authorize)
        self._source_identity()
        self._budget()
        ls._authorize(st._authorize)
        st._budget()
        if not asynchronous:
            st._torch.npu.synchronize()
        for name, span in st._layers[index].items():
            if span.dtype == 'U8':
                continue
            dest = st._slots[slot][name]
            if span.dtype == 'I8':
                self._budget()
                need(span == self._manifest[index, name], 'source offset/shape changed')
                key = (self.source, index, name, span)
                if asynchronous:
                    self.cache.transfer(
                        key, span.shape,
                        lambda: ls.read_span(st._fd, span),
                        lambda view, d=dest: self._copy_async(d, view))
                else:
                    self.cache.transfer(
                        key, span.shape,
                        lambda: ls.read_span(st._fd, span),
                        lambda view, d=dest: st._put(d, view))
            else:
                begin = time.perf_counter()
                raw = ls.read_span(st._fd, span)
                st.stats['layout_read_pack_s'] += time.perf_counter() - begin
                if asynchronous:
                    self._copy_async(dest, raw)
                else:
                    st._put(dest, raw)
                del raw
        self._source_identity()
        self._budget()
        if not asynchronous:
            st._budget()
        st.stats['fills'][index] += 1
        if asynchronous:
            st.stats['async_prefetches'] += 1
        else:
            st.stats['sync_transient_fills'] += 1

    def _fill(self, slot, index):
        cached = self.plan['first_cached_layer'] <= index < self.plan['stop_cached_layer']
        if not cached:
            self.bypasses += 1
            return self.st._fill(slot, index)
        self._fill_transient(slot, index, asynchronous=False)

    def _prefetch(self, slot, index):
        self._fill_transient(slot, index, asynchronous=True)

    def _prefetch_next(self, index):
        st = self.st
        plan = st._plan
        nxt = index + 1
        if nxt >= ls.BLOCKS or nxt < ls.PERMANENT:
            return
        if plan.closed or plan.failed:
            return
        slot = slot_for(nxt)
        if plan.contents[slot] == nxt:
            return
        need(plan.active is not None and plan.active[0] != slot,
             'prefetch would overwrite the active layer slot')
        self._prefetch(slot, nxt)
        plan.contents[slot] = nxt

    @contextmanager
    def layer(self, index):
        st = self.st
        self._phase_begin(index)
        t0 = time.perf_counter()
        ls._authorize(self.authorize)
        ls._authorize(st._authorize)
        self._source_identity()
        self._budget()
        st._budget()
        token = None
        try:
            token = st._plan.take(index, self._fill)
            self._phase('fill_s', time.perf_counter() - t0)
            t1 = time.perf_counter()
            try:
                self._prefetch_next(index)
            except BaseException:
                st._plan.failed = True
                raise
            self._phase('prefetch_s', time.perf_counter() - t1)
            try:
                yield ls._Borrow(st, token)
            except BaseException:
                st._plan.failed = True
                raise
        finally:
            if token is not None:
                t2 = time.perf_counter()
                try:
                    try:
                        st._torch.npu.synchronize()
                    except BaseException:
                        st._plan.failed = True
                        raise
                    finally:
                        st._plan.active = None
                finally:
                    self._keepalive.clear()
                    self._phase('release_s', time.perf_counter() - t2)
            else:
                self._keepalive.clear()

    def receipt(self):
        r = super().receipt()
        st = self.st
        r['backend'] = ('private Python bytearray built once; two-transient-slot store; '
                        'next-layer H2D issued asynchronously on a side stream from the '
                        'immutable payload without a per-transfer host copy')
        r['two_slot'] = dict(
            transient_slots=TRANSIENT_SLOTS,
            slot_count=SLOT_COUNT,
            planned_hbm_payload_bytes=STORE_PAYLOAD_BYTES,
            baseline_payload_bytes=BASELINE_PAYLOAD_BYTES,
            extra_slot_bytes=EXTRA_SLOT_BYTES,
            async_prefetches=st.stats.get('async_prefetches', 0),
            sync_transient_fills=st.stats.get('sync_transient_fills', 0),
            h2d_async_submit_s=st.stats.get('h2d_async_submit_s', 0.0),
            h2d_submit_sync_s=st.stats.get('h2d_submit_sync_s', 0.0),
            pattern='blocks 10..49 alternate slots 10/11; layer i prefetches i+1 on a side stream',
        )
        return r


# Expose the module objects actually used so the worker can assert that they
# are the same guarded modules it imports (no second copy of the store/cache).
ls_module = ls
cache_module = cache
