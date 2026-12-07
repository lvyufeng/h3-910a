"""Offline tests only: these are synthesized bytes and a graph recorder, never an SDK build."""
from array import array
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import random
import struct
import unittest

if __package__:
    from . import qkv_i8_slab as q
else:
    import qkv_i8_slab as q


class Ptr:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape

    def __getitem__(self, coords):
        assert len(coords) == len(self.shape)
        offset = 0
        for i, length in zip(coords, self.shape):
            assert type(i) is int and 0 <= i < length
            offset = offset * length + i
        return self.name, offset  # TIK indexes elements, not bytes


class Trace:
    scope_gm, scope_cbuf, scope_cbuf_out, scope_ubuf = 'global', 'local.L1', 'local.L0C', 'local.UB'

    def __init__(self, core, step):
        self.indices = iter((core, step)); self.ops = []; self.decls = []

    def Tik(self, *, disable_debug):
        assert disable_debug is True
        return self

    def Tensor(self, dtype, shape, *, name, scope):
        self.decls.append((name, dtype, shape, scope))
        return Ptr(name, shape)

    @contextmanager
    def for_range(self, start, end, *, block_num=None):
        value = next(self.indices); assert start <= value < end
        self.ops.append(('range', start, end, block_num))
        yield value

    @contextmanager
    def new_stmt_scope(self, *, disable_sync):
        self.ops.append(('scope', disable_sync)); yield

    def _op(self, name, *args):
        self.ops.append((name, *(a.name if isinstance(a, Ptr) else a for a in args)))

    def data_move(self, *args): self._op('dma', *args)
    def tensor_mov(self, *args): self._op('writeback', *args)
    def matmul(self, *args, init_l1out): self._op('matmul', *args, init_l1out)


class QkvSlabTests(unittest.TestCase):
    def test_layout_and_scope_match_4090_artifact_not_token_geometry(self):
        base = json.loads(Path(__file__).with_name('ts133_baseline_20261207.json').read_bytes())['dit']
        d = q.describe()
        self.assertEqual(d['dit_sha256_not_loaded'], base['original_host_full_sha256'])
        self.assertEqual(d['weight_shape_nk'], base['projection_weight_shapes_nk']['attn.qkv_proj'])
        self.assertEqual(d['gm_shapes'], {'x': [168, 16, 32], 'w': [336, 168, 64, 32],
                                         'aux0': [32], 'aux1': [32], 'y': [1344, 16, 16]})
        self.assertEqual(d['explicit_bytes_per_block'], dict(l1_x=86016, l1_w=344064, l0c_i32=4096, ub_i32=4096))
        self.assertEqual(d['intended_gm_to_l1_bytes'], dict(x=2064384, w=115605504))
        self.assertEqual(d['output_i32_words'], 344064)
        self.assertEqual(d['worst_abs_accumulator_bound'], 88080384)
        self.assertLess(d['worst_abs_accumulator_bound'], 2**31)
        self.assertFalse(any(d[n] for n in ('compiled_or_launched','weights_loaded','full_projection_validated','performance_measured')))

    def test_all_emitted_assignments_cover_output_once_no_partial_or_aux_reads(self):
        w_offsets = set(); y_offsets = set()
        for core in range(24):
            for step in range(14):
                tr = Trace(core, step)
                instance, name, inputs, outputs = q.emit_kernel(tr)
                self.assertIs(instance, tr); self.assertEqual(name, q.KERNEL)
                self.assertEqual([x.name for x in (*inputs, *outputs)],
                                 ['x_gm', 'w_gm', 'abi_aux0_gm', 'abi_aux1_gm', 'y_gm'])
                self.assertEqual(tr.decls, [('x_gm', 'int8', (168,16,32), 'global'),
                    ('w_gm', 'int8', (336,168,64,32), 'global'), ('abi_aux0_gm','int8',(32,),'global'),
                    ('abi_aux1_gm','int8',(32,),'global'), ('y_gm','int32',(1344,16,16),'global'),
                    ('x_l1','int8',(168,16,32),'local.L1'), ('w_l1','int8',(168,64,32),'local.L1'),
                    ('y_l0c','int32',(4,16,16),'local.L0C'), ('y_ub','int32',(4,16,16),'local.UB')])
                panel = step * 24 + core
                w, y = panel * 344064, panel * 1024
                self.assertEqual(tr.ops, [('range',0,24,24),('dma','x_l1','x_gm',0,1,2688,0,0),
                    ('range',0,14,None),('scope',False),('dma','w_l1',('w_gm',w),0,1,10752,0,0),
                    ('matmul','y_l0c','x_l1','w_l1',16,5376,64,True),
                    ('writeback','y_ub','y_l0c','m',1,4,0,0),('dma',('y_gm',y),'y_ub',0,1,128,0,0)])
                self.assertEqual(q.panel_offsets(panel), (w, 4*y)); w_offsets.add(w); y_offsets.add(4*y)
        self.assertEqual(sorted(w_offsets), list(range(0,115605504,344064)))
        self.assertEqual(sorted(y_offsets), list(range(0,1376256,4096)))

    def test_dense_full_k_integer_panel_against_independent_row_major_reference(self):
        # All 5376 coefficients participate; distinguish float32 sums, signedness,
        # ignoring a K tail, and reading K-major output or retaining a partial.
        rng = random.Random(17619)
        x = bytearray(rng.randbytes(16 * 5376)); w = bytearray(rng.randbytes(64 * 5376))
        x[:5376] = bytes([127]) * 5376; x[5376:10752] = bytes([129]) * 5376
        w[:5376] = bytes([127]) * 5375 + bytes([126])
        a = memoryview(q.pack_activation_i8(x)).cast('b')
        b = memoryview(q.pack_weight_panel_i8(w)).cast('b')
        xs = [row for row in struct.iter_unpack('<5376b', x)]
        ws = [row for row in struct.iter_unpack('<5376b', w)]
        ref = tuple(sum(v*z for v,z in zip(row, col)) for row in xs for col in ws)
        # TIK's physical matrix view. Independent from reference built on originals.
        gather = lambda src, r, rows: tuple(value for plane in range(168)
            for value in src[(plane*rows+r)*32:(plane*rows+r+1)*32])
        ap = [gather(a,r,16) for r in range(16)]; bp = [gather(b,n,64) for n in range(64)]
        out = bytearray()
        for n1 in range(4):
            for m in range(16):
                for n0 in range(16):
                    out.extend(struct.pack('<i',sum(v*z for v,z in zip(ap[m],bp[n1*16+n0]))))
        self.assertEqual(q.read_i32_panel(out), ref)
        witness = 5375*127*127 + 127*126
        self.assertEqual((ref[0],ref[64]), (witness,-witness))
        self.assertNotEqual(int(struct.unpack('<f',struct.pack('<f',witness))[0]), witness)
        self.assertNotEqual(sum(v*z for v,z in zip(xs[0][:-1],ws[0][:-1])), witness)

    def test_all_panel_bytes_stream_in_original_channel_order(self):
        # Entire N,K geometry: a compact motif is repeated, but panel boundaries
        # are labeled differently. No model or filesystem input.
        rng = random.Random(467); motif = rng.randbytes(344064)
        dense = bytearray(motif * 336)
        for p in range(336):
            struct.pack_into('<H', dense, 344064*p, p)
            struct.pack_into('<H', dense, 344064*(p+1)-2, 65535-p)
        restored = sha256(); original = sha256(dense).digest(); count = 0
        for p, (start, packed) in enumerate(q.iter_weight_panels(memoryview(dense).toreadonly())):
            self.assertEqual(start, p * 344064)
            # Inverse is row-first, not the implementation's forward loop. Hash
            # all 115,605,504 reconstructed bytes without a second full W copy.
            for r in range(64):
                restored.update(b''.join(packed[(f*64+r)*32:(f*64+r+1)*32] for f in range(168)))
            count += 1
        self.assertEqual(count, 336); self.assertEqual(restored.digest(), original)
        self.assertEqual(sha256(dense).digest(), original)
        with self.assertRaisesRegex(ValueError,'read-only'):
            next(q.iter_weight_panels(dense))

    def test_refusal_and_nonambiguous_views(self):
        for bad in (b'', bytes(q.X_BYTES+1), memoryview(bytes(2*q.X_BYTES))[::2],
                    memoryview(array('h',[0])*(q.X_BYTES//2)), memoryview(bytes(q.X_BYTES)).cast('B',(16,5376))):
            with self.subTest(type=type(bad)), self.assertRaises(ValueError): q.pack_activation_i8(bad)
        with self.assertRaises(ValueError): q.read_i32_panel(bytes(4095))
        with self.assertRaises(ValueError): next(q.iter_weight_panels(bytes(4)))
        for p in (-1,336,False,3.0):
            with self.assertRaises(ValueError): q.panel_offsets(p)
        tr = Trace(0,0); tr.scope_cbuf_out='local.UB'
        with self.assertRaisesRegex(ValueError,'L0C'): q.emit_kernel(tr)


if __name__ == '__main__':
    unittest.main()
