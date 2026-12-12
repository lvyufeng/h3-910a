"""CPU-only C126 checks: no Torch, NumPy, SDK, files written or model launch."""
from __future__ import annotations

import ctypes as C
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

from . import c126_direct_cache as m


class Tensor:
    """Tiny tensor-shaped fixture, never passed to a real runtime."""
    device = NS(type='npu', index=0)
    shape = (1, 1, 64, 32)
    dtype = 'int8'
    layout = 'strided'
    requires_grad = False
    ptr, capacity = 4096, 2048
    def is_inference(self): return True
    def is_contiguous(self): return True
    def storage_offset(self): return 0
    def data_ptr(self): return self.ptr
    def numel(self): return 2048
    def element_size(self): return 1
    def untyped_storage(self): return self
    def nbytes(self): return self.capacity
    def view(self, _): return self
    def __len__(self): return self.numel()
    def __getitem__(self, sl): return self
    def detach(self): return self
    def cpu(self): return self
    def contiguous(self): return self
    def numpy(self): return self.buffer


class Tiny(m._DirectBytes):
    # Replace *only* the synthetic cold build, which normally requires NumPy.
    def _build(self, shape, reader):
        payload = bytes(range(256)) * 8
        h = m.ls.bp.digest(payload)
        return m.imm._Entry(len(payload), h, h, payload)


class Local(m.imm._Candidate):
    """Use the real C48 fill, borrow/fences, transfer, receipt and plan."""
    def __init__(self, verify=False):
        self.events, self.dst, self.allow = [], Tensor(), True
        self.authorize = lambda: self.allow
        self.source = ('synthetic',)
        span = m.ls.Span('I8', (64, 32), 0, 2048)
        self._manifest = {(i, 'w'): span for i in range(10, 50)}
        self.plan = dict(first_cached_layer=10, stop_cached_layer=50)
        self.minimum_headroom, self.bypasses = 1 << 40, 0
        self.stats = dict(fills=[1]*10 + [0]*40, layout_read_pack_s=0., audit_s=0.,
                          h2d_submit_sync_s=0., h2d_bytes=0, d2h_audit_bytes=0)
        plan = m.ls._TenPlusOne()
        plan.contents[:10] = range(10)
        torch = NS(npu=NS(synchronize=self.sync), Tensor=Tensor, strided='strided', int8='int8')
        self.st = NS(_torch=torch, _npu=NS(get_npu_format=lambda x: 2), _authorize=lambda: True,
                     _plan=plan, _layers=[{'w':span} for _ in range(50)], _verify=verify,
                     _slots=[{} for _ in range(10)]+[{'w': self.dst}], stats=self.stats,
                     _budget=self._budget, _put=self.put)
        self.cache = NS(budget=40*2048)
        acl = NS(memcpy=self.copy, check=self.check, pin=m.ACLPin('mock', 'mock', 'mock'))
        self.cache = Tiny(self, acl)
        self.policy = m._Policy(self)
        self.fault = None

    def _source_identity(self):
        m.need(not self.cache.closed and self.fault != 'identity', 'source identity')
    def _budget(self):
        m.need(self.fault != 'budget', 'budget')
    def check(self, st):
        m.need(self.fault != 'device', 'device')
    def sync(self):
        self.events.append('sync')
        if self.fault == 'post-fence' and 'direct' in self.events:
            raise RuntimeError('sync')
    def put(self, dst, view):
        m.need(type(view) is bytearray, 'C118 cold must use writable staging')
        self.events.append('cold')
        self.stats['h2d_bytes'] += len(view)
        view[0] = 255  # may not affect the immutable entry
    def copy(self, dst, capacity, ptr, size, kind):
        ent = self.cache.entries[self.key]
        m.need((dst, capacity, size, kind) == (4096, 2048, 2048, 1), 'wrong ACL call')
        m.need(ptr == m.direct._address(ent.payload), 'unexpected host copy')
        self.events.append('direct')
        self.dst.buffer = C.string_at(ptr, size) if self.fault != 'readback' else bytes(size)
        if self.fault == 'expiry': self.allow = False
        return 77 if self.fault == 'ACL' else 0

    def visit(self, index):
        with self.policy.layer(index): pass

    def prime_tiny(self):
        for i in range(50): self.visit(i)
        self.key = next(iter(self.cache.entries))
        # Synthetic cache cannot pass the real 160-entry gate. Isolate the
        # hot primitive here; separately prove the public gate rejects it.
        self.cache.sealed = self.cache.entries.copy()
        self.policy._next = 0
        for i in range(10): self.visit(i)
        self.events.clear()


class DirectTests(unittest.TestCase):
    def test_hot_uses_original_bytes_fences_and_store_counters(self):
        for verify in (False, True):
            z = Local(verify)
            z.prime_tiny()
            cold = z.cache.entries[z.key]
            self.assertEqual(cold.payload[0], 0)
            z.visit(10)
            self.assertEqual(z.events, ['sync', 'sync', 'direct', 'sync', 'sync'])
            self.assertEqual(z.dst.buffer, cold.payload)
            r = z.policy.receipt()
            self.assertEqual((r['hits'], r['misses'], r['hit_bytes'], r['temporary_copy_bytes']),
                             (1, 40, 2048, 40*2048))
            self.assertEqual((z.stats['h2d_bytes'], z.stats['d2h_audit_bytes']), (41*2048, 2048*verify))
            self.assertEqual((r['direct_calls'], r['direct_bytes']), (1, 2048))
            self.assertEqual(r['direct_audit_bytes'], 2048*verify)
            self.assertEqual(r['direct_h2d_sync_s'], z.stats['h2d_submit_sync_s'])
            self.assertNotIn('payload', r['entries'][0])
            self.assertNotIn('temp_copy_and_h2d_sync_s', r)
            z.cache.close()
            self.assertIsNone(z.cache.sealed)
            self.assertRaises(ValueError, z.visit, 11)

    def test_two_hot_walks_keep_every_cold_entry_and_no_more_temporaries(self):
        z = Local()
        # Four independent 2 KiB slots instead of the 15.4 GB real payload.
        names = ('qkv', 'out', 'fc1', 'fc2')
        slots = {name: Tensor() for name in names}
        for i, dst in enumerate(slots.values()): dst.ptr += 2048*i
        z.st._slots[10] = slots
        z.st._layers = [dict.fromkeys(names, layer['w']) for layer in z.st._layers]
        z._manifest = {(i, name): z.st._layers[i][name] for i in range(10, 50) for name in names}
        z.cache.targets = {name:(id(x), x.ptr) for name, x in slots.items()}
        z.cache.budget *= 4
        calls = []
        def copy(dst, capacity, ptr, size, kind):
            calls.append((dst, capacity, ptr, size, kind))
            return 0
        z.cache.acl.memcpy = copy
        z.prime_tiny()
        expected = [(slots[name].ptr, 2048, m.direct._address(e.payload), 2048, 1)
                    for (_, _, name, _), e in z.cache.entries.items()]
        for j in (1, 2):
            if j == 2:
                z.policy._next = 0
                for i in range(10): z.visit(i)
            for i in range(10, 50): z.visit(i)
            self.assertEqual(calls, expected*j)
            self.assertEqual((z.cache.direct_calls, z.cache.direct_bytes), (160*j, 160*j*2048))
            self.assertEqual((z.cache.misses, z.cache.temporary_copy_bytes), (160, 160*2048))
            self.assertEqual(z.stats['fills'], [1]*10 + [1+j]*40)
        z.cache.close()

    def test_faults_clear_even_when_caller_catches_inside_context(self):
        for fault in ('ACL', 'post-fence', 'expiry', 'readback', 'identity', 'device', 'budget',
                      'tampered', 'short', 'ptr', 'dtype', 'unprimed'):
            with self.subTest(fault=fault):
                z = Local(True)
                z.prime_tiny()
                z.fault = fault
                if fault == 'tampered': z.cache.entries[z.key] = z.cache._build(None, None)
                if fault == 'short': z.dst.capacity -= 1
                if fault == 'ptr': z.dst.ptr += 32
                if fault == 'dtype': z.dst.dtype = 'float16'
                if fault == 'unprimed': z.cache.sealed = None
                with self.assertRaises((ValueError, RuntimeError)): z.visit(10)
                self.assertTrue(z.cache.closed and z.st._plan.failed)
                self.assertEqual((z.cache.entries, z.cache.sealed, z.cache.bytes, z.cache.hits), ({}, None, 0, 0))
                if fault in ('ACL', 'post-fence', 'expiry', 'readback'):
                    self.assertEqual(z.events[-2:], ['direct', 'sync'])
                    self.assertIsNone(z.st._plan.contents[10])
                else: self.assertNotIn('direct', z.events)

    def test_unverified_prime_order_and_failed_borrow(self):
        z = Local()
        for i in range(50): z.visit(i)
        with self.assertRaises(ValueError): z.policy.checked_receipt(0)
        self.assertTrue(z.cache.closed)
        z = Local()
        self.assertRaises(ValueError, z.visit, 10)
        self.assertTrue(z.cache.closed)
        z = Local()
        with self.assertRaises(KeyboardInterrupt):
            with z.policy.layer(0): raise KeyboardInterrupt
        self.assertTrue(z.cache.closed and z.st._plan.failed)
        self.assertIsNone(z.st._plan.active)

    def test_historical_cache_is_not_direct_evidence(self):
        data = json.loads(Path(__file__).with_name('ts58_c118_20261210.json').read_bytes())
        for j, leg in enumerate(('prime', 'hot_1', 'hot_2')):
            row = data['legs'][leg]['cache_total']
            self.assertEqual(m.old.cache_state(row, j), row)
            self.assertRaises(ValueError, m._coverage, row, j)
        self.assertRaises(ValueError, m._ACL, None, m.ACLPin('ts-194', '/fake', '0'*64))
        self.assertRaises(ValueError, m._ACL, None, m.ACLPin('ts-58', '/fake', ''))
        with self.assertRaises(ValueError):
            with m.cached_transients(None, authorize=lambda: 1, acl_pin=None, **m.old.KW): pass

    def test_all_symbols_must_belong_to_reviewed_inode(self):
        p = Path('/sdk/libascendcl.so')
        stamp = (os.makedev(8, 1), 45)
        line = f'1000-2000 r-xp 00000000 08:01 45 {p}\n'
        addr = (0x1111, 0x1234, 0x1fff)
        m._check_mapping([line], p, stamp, addr)
        for bad in (line.replace('45', '46'), line.replace('r-xp', 'rw-p'),
                    line.replace('2000', '1fff'), line.rstrip()+' (deleted)'):
            self.assertRaises(ValueError, m._check_mapping, [bad], p, stamp, addr)
