"""C126 candidate, NOT an entry point, launcher or C118 qualification.

Only for an existing C118 _INT8Dispatch + open_store on ts-58 physical 0.
The caller still owns independent installation/source approval, the live gate,
C113.lean, all output/domain/dispatch checks and the surrounding A/B/A. Supply
C118.KW unchanged. Call policy.checked_receipt(j) after each complete walk
(j = 0 prime, 1 and 2 hot). Use a separate verify_upload=True store for the
untimed complete readback diagnostic. No ACL initialization or model setup.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes as C
from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys
import time

if __package__:
    from . import c118_fused_pack_cache as old, p194c_direct as direct
else:
    import c118_fused_pack_cache as old, p194c_direct as direct

imm, ls, common, need = old.cache, old.ls, old.c, old.need
BACKEND = 'C126 private bytes; C118 prime; synchronous aclrtMemcpy on immutable hits'


@dataclass(frozen=True)
class ACLPin:
    """From an independently approved ts-58 manifest, NEVER from live discovery."""
    host: str
    path: str                   # canonical path of the DSO providing the symbols
    sha256: str


def _check_mapping(lines, path, stamp, addresses):
    """Require every bound symbol inside executable pages of the pinned inode."""
    missing = set(addresses)
    need(len(missing) == len(addresses) and all(missing), 'missing or aliased ACL symbols')
    for line in lines:
        fields = line.split(None, 5)
        if len(fields) != 6 or fields[5].rstrip('\n') != str(path) or fields[1] != 'r-xp':
            continue
        dev = os.makedev(*(int(x, 16) for x in fields[3].split(':')))
        need((dev, int(fields[4])) == stamp[:2], 'changed loaded ACL inode')
        lo, hi = (int(x, 16) for x in fields[0].split('-'))
        missing = {p for p in missing if not lo <= p < hi}
    need(not missing, 'ACL symbol outside reviewed executable mapping')


class _ACL:
    """Private prototypes on the *existing* bridge dependency, not a new CDLL."""
    def __init__(self, st, pin):
        need(type(pin) is ACLPin and pin.host == 'ts-58' and type(pin.path) is str
             and type(pin.sha256) is str and common.HEX.fullmatch(pin.sha256), 'ts-58 ACL pin required')
        path = Path(pin.path)
        need(path.is_absolute() and path == path.resolve(strict=True)
             and path.is_relative_to(common.SDK.resolve(strict=True))
             and re.fullmatch(r'lib(?:ascendcl|acl_rt)\.so(?:\.\d+)*', path.name), 'unexpected ACL provider')
        stamp = common.stamp(path.stat())
        need(common.digest(common.read_small(path, 64 << 20)) == pin.sha256, 'ACL installation digest')
        dispatch = st._fenced.lib
        need(type(dispatch) is old.core._INT8Dispatch and type(dispatch.lib) is C.CDLL
             and dispatch.lib._name == str(common.BRIDGE)
             and common.digest(common.read_small(common.BRIDGE, 4 << 20)) == common.BRIDGE_SHA,
             'requires checked C118 bridge')
        # CFUNCTYPE((name, lib)) does not mutate a shared lib.name prototype.
        ptr, size, status = C.c_void_p, C.c_size_t, C.c_int
        def bind(name, *args):
            return C.CFUNCTYPE(status, *args)((name, dispatch.lib))
        self.memcpy = bind('aclrtMemcpy', ptr, size, ptr, size, status)
        self._device = bind('aclrtGetDevice', C.POINTER(C.c_int32))
        self._context = bind('aclrtGetCurrentContext', C.POINTER(ptr))
        addresses = tuple(C.cast(fn, ptr).value for fn in (self.memcpy, self._device, self._context))
        with Path('/proc/self/maps').open() as maps:
            _check_mapping(maps, path, stamp, addresses)
        self.path, self.stamp, self.pin = path, stamp, pin
        self.identity = self._current(st)

    def _current(self, st):
        st._thread_guard()
        ls.bp._runtime_guard(st._torch)  # host, visible device, physical SoC, math modes
        need(st._torch.is_inference_mode_enabled() and common.stamp(self.path.lstat()) == self.stamp,
             'changed inference mode or ACL file')
        stream = int(st._torch.npu.current_stream().npu_stream)
        dev, ctx = C.c_int32(-1), C.c_void_p()
        need(stream and self._device(C.byref(dev)) == 0 and dev.value == 0
             and self._context(C.byref(ctx)) == 0 and ctx.value, 'wrong ACL device/context')
        return stream, ctx.value

    def check(self, st):
        need(self._current(st) == self.identity, 'changed stream or ACL context')


def _gm(st, name, span, expected):
    t = st._torch
    dst = st._slots[ls.TRANSIENT][name]
    need(type(dst) is t.Tensor and dst.layout == t.strided and not dst.requires_grad and dst.is_inference(),
         'requires resident inference tensor')
    ls._pointer_ok(dst, st._npu, ls._gm_shape(name, span), t.int8)
    ptr, mem = dst.data_ptr(), dst.untyped_storage()
    need((id(dst), ptr) == expected and mem.data_ptr() == ptr and mem.device == dst.device
         and dst.element_size() == 1 and dst.numel() == span.size <= mem.nbytes(),
         'changed slot or wrong physical extent')
    return dst, ptr


class _DirectBytes(imm._BytesCache):
    """Use inherited build/publication and writable transfer on every cold miss."""
    def __init__(self, local, acl):
        super().__init__(local.cache.budget, local._source_identity)
        self.local, self.acl, self.verify = local, acl, local.st._verify
        self.targets = {k: (id(x), x.data_ptr()) for k, x in local.st._slots[ls.TRANSIENT].items()}
        self.sealed = None
        self.direct_s = self.direct_audit_s = 0.
        self.direct_calls = self.direct_bytes = self.direct_audit_bytes = 0

    def close(self):
        self.sealed = None
        super().close()

    def guard(self):
        self.identity()
        st = self.local.st
        ls._authorize(self.local.authorize)
        ls._authorize(st._authorize)
        need(not st._plan.failed and not st._plan.closed and st._verify is self.verify, 'invalid store')
        self.acl.check(st)

    def transfer(self, key, shape, reader, put):
        try:
            need(not self.closed, 'closed host cache')
            if self.sealed is None:
                need(key not in self.entries, 'hit before verified prime')
                return super().transfer(key, shape, reader, put)
            # The inherited _fill supplies exactly this manifest key and fences
            # the slot before reuse. Never pass bytes to its Torch put callback.
            self.guard()
            st = self.local.st
            source, index, name, span = key
            ent = self.entries[key]
            need(source == self.local.source and span == self.local._manifest[index, name]
                 and span.dtype == 'I8' and span.shape == shape and ent is self.sealed[key]
                 and type(ent.payload) is bytes and len(ent.payload) == ent.size == span.size == shape[0]*shape[1]
                 and st._plan.active is None and st._plan.contents[ls.TRANSIENT] is None,
                 'changed immutable entry or active destination')
            dst, ptr = _gm(st, name, span, self.targets[name])
            start = time.perf_counter()
            st._torch.npu.synchronize()
            try:
                direct.copy_immutable(self.acl.memcpy, ptr, ent.size, ent.payload)
            finally:
                st._torch.npu.synchronize()
            elapsed = time.perf_counter() - start
            self.direct_calls += 1
            self.direct_bytes += ent.size
            self.direct_s += elapsed
            st.stats['h2d_submit_sync_s'] += elapsed
            st.stats['h2d_bytes'] += ent.size
            self.guard()
            if self.verify:
                start = time.perf_counter()
                need(ls.bp.digest(ent.payload) == ent.packed_sha256, 'changed packed digest')
                ls._verify_transfer(dst, ent.packed_sha256)
                elapsed = time.perf_counter() - start
                self.direct_audit_s += elapsed
                self.direct_audit_bytes += ent.size
                st.stats['audit_s'] += elapsed
                st.stats['d2h_audit_bytes'] += ent.size
            self.identity()
            self.hits += 1
            self.hit_bytes += ent.size
        except BaseException:
            self.close()
            raise


def _coverage(row, j):
    need(type(j) is int and 0 <= j <= 2 and row['backend'] == BACKEND, 'wrong walk or backend')
    need(row['layout'] == imm.base.LAYOUT and row['source_sha256'] == ls.bp.FULL_SHA
         and row['plan'] == imm.cache_plan(**old.KW) and row['entries_sha256'] == old.ENTRY_ROLLUP
         and row['minimum_available_bytes'] >= old.KW['host_reserve_bytes'] + imm.WORKER_SCRATCH,
         'wrong C118 cache identity, layout or budget')
    need(row['temporary_copy_bytes'] == imm.MAX_PAYLOAD and row['hits'] == row['direct_calls'] == 160*j
         and row['hit_bytes'] == row['direct_bytes'] == imm.MAX_PAYLOAD*j and row['direct_audit_bytes'] ==
         (row['hit_bytes'] if row['verify_upload'] else 0), 'wrong direct or writable traffic')


class _Policy:
    def __init__(self, local):
        self._local, self.st, self.cache = local, local.st, local.cache
        self._before = old.pack.snap(self.st)
        self._walk = self._next = 0

    @contextmanager
    def _operation(self):
        need(not self.cache.closed, 'closed C126 policy')
        try:
            self.cache.guard()
            yield
        except BaseException:
            self.st._plan.failed = True
            self.cache.close()
            raise

    @contextmanager
    def layer(self, index):
        with self._operation():
            need(self._walk < 3 and index == self._next, 'expected ordered C118 walk')
            with self._local.layer(index) as borrow:
                yield borrow
            self._next += 1

    def global_aux(self, name):
        with self._operation():
            return self._local.global_aux(name)

    def receipt(self):
        with self._operation():
            r = self._local.receipt()
            c = self.cache
            r.update(backend=BACKEND, acl_path=c.acl.pin.path, acl_sha256=c.acl.pin.sha256,
                     prime_temp_copy_and_h2d_sync_s=r.pop('temp_copy_and_h2d_sync_s'),
                     direct_calls=c.direct_calls, direct_bytes=c.direct_bytes,
                     direct_h2d_sync_s=c.direct_s, direct_audit_s=c.direct_audit_s,
                     direct_audit_bytes=c.direct_audit_bytes, verify_upload=c.verify)
            return r

    def checked_receipt(self, j):
        """Compact, checked cache and transfer totals. NOT a model validation."""
        with self._operation():
            need(j == self._walk and self._next == ls.BLOCKS and self.st._plan.active is None,
                 'incomplete or repeated walk')
            row = old.pack.cache_gate(self.receipt(), j)
            _coverage(row, j)
            after = old.pack.snap(self.st)
            if self.cache.verify:
                need(after['h2d_bytes'] - self._before['h2d_bytes'] == old.p.H2D ==
                     after['d2h_audit_bytes'] - self._before['d2h_audit_bytes'] and
                     after['fills'] == [x + int(i >= ls.PERMANENT) for i, x in enumerate(self._before['fills'])],
                     'incomplete untimed C118 readback')
            else:
                old.pack.delta(self._before, after)
            if j == 0:
                self.cache.sealed = self.cache.entries.copy()  # references only; no payload copies
            self._before = after
            self._next = 0
            self._walk += 1
            return row


@contextmanager
def cached_transients(store, *, authorize, acl_pin, **budgets):
    """Opt in only on a freshly approved store, not on historical receipts."""
    ls._authorize(authorize)
    need(type(store) is ls._Store and budgets == old.KW, 'requires C118 store and exact cache budgets')
    store._thread_guard()
    ls._authorize(store._authorize)
    need(store._torch is sys.modules.get('torch') and store._npu is sys.modules.get('torch_npu')
         and not any(k in os.environ for k in ('LD_PRELOAD', 'ASCEND_VISIBLE_DEVICES', 'ASCEND_CUSTOM_OPP_PATH'))
         and type(store._verify) is bool and (store._limit, store._workspace) == (old.ref.LIMIT, old.ref.RESERVE)
         and len(store._slots) == 11 and len(store._layers) == 50 and store.stats['fills'][:10] == [1]*10,
         'unverified runtime, slots or device budget')
    ls.bp._runtime_guard(store._torch)
    with imm.cached_transients(store, authorize=authorize, **budgets) as local:
        # Only this newly created, private candidate. The C48 context still
        # owns the worker lock, final fence, cache close and slot invalidation.
        cache = _DirectBytes(local, _ACL(store, acl_pin))
        local.cache.close()
        local.cache = cache
        policy = _Policy(local)
        yield policy
        with policy._operation():
            need(policy._walk == 3 and policy._next == 0, 'incomplete C126 cache diagnostic')
    old.cleared(store, policy)
