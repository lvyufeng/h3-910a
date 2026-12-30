"""CPU-only structural and arithmetic checks for tik_fusion/activation_tik.py.

Runs with the standard library only (the target venv also has numpy/torch; the
worktree host does not).  Nothing here compiles a TIK kernel or touches a
device.  Two independent checks:

1. ``PlanOps`` interprets the exact ``_transpose`` / ``_h4`` instruction plan
   emitted by ``activation_tik.py`` over uint16 bit lanes, mirroring the
   interpreter in ../test_tik_activation_fused.py.  We apply it chunk by chunk
   (the new UB layout) and compare FP32 words against an independent scalar
   implementation of the CK H4 rotation and the full quantisation chain for
   all three admitted K values, plus the frozen C02 digests.
2. ``RecordingTik`` traces ``emit_kernel`` for every (M, K) the probe builds and
   checks the declared tensors' explicit UB total, the five-GM ABI order, the
   chunk loop bounds and the packed/scale DMA parameters.  This catches Python
   wiring/argument errors; it does not emulate the compiler or the hardware.
"""
from __future__ import annotations

from contextlib import contextmanager
import array
import hashlib
import math
import os
import struct
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import activation_tik as act  # noqa: E402

F32_ONE_OVER_127 = struct.unpack('<f', struct.pack('<f', 1.0 / 127.0))[0]


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def f32_bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def bits_f32(u):
    return struct.unpack('<f', struct.pack('<I', u & 0xFFFFFFFF))[0]


def rne_bf16_word(u):
    """Finite FP32 word -> BF16 RN-even word (the bit formula in _round_bf16)."""
    odd = (u >> 16) & 1
    return (u + 0x7FFF + odd) & 0xFFFF0000


# ---------------------------------------------------------------------------
# Interpreter for the subset of TIK calls used by _transpose/_h4.
# ---------------------------------------------------------------------------
class Buf:
    """uint16 memory; a float32 buffer is stored as interleaved little-endian u16."""

    __slots__ = ('u16',)

    def __init__(self, n_u16):
        self.u16 = [0] * n_u16


class Ref:
    __slots__ = ('buf', 'start', 'kind')

    def __init__(self, buf, start=0, kind='f32'):
        self.buf, self.start, self.kind = buf, start, kind

    def reinterpret_cast_to(self, s):
        if s == 'uint16':
            if self.kind == 'u16':
                return self
            return Ref(self.buf, 2 * self.start, 'u16')
        raise AssertionError('unsupported reinterpret %r -> %s' % (self.kind, s))

    def __getitem__(self, i):
        return Ref(self.buf, self.start + i, self.kind)


def _get_f32(ref, i):
    j = 2 * (ref.start + i)
    u = ref.buf.u16[j] | (ref.buf.u16[j + 1] << 16)
    return struct.unpack('<f', struct.pack('<I', u))[0]


def _set_f32(ref, i, val):
    j = 2 * (ref.start + i)
    u = struct.unpack('<I', struct.pack('<f', val))[0]
    ref.buf.u16[j] = u & 0xFFFF
    ref.buf.u16[j + 1] = (u >> 16) & 0xFFFF


class PlanOps:
    """Implements vnchwconv / vadd / vsub / vmuls on Ref buffers."""

    def vnchwconv(self, dh, sh, out, src, r, out_steps, src_steps):
        assert not dh and not sh
        for i in range(r):
            lines = [[s.buf.u16[s.start + i * src_steps * 16 + k] for k in range(16)]
                     for s in src]
            for j, p in enumerate(out):
                base = p.start + i * out_steps * 16
                for k in range(16):
                    p.buf.u16[base + k] = lines[k][j]

    def _binary(self, op, n, d, a, b, r, ds, sa, sb, dr, ra, rb):
        assert ds == sa == sb == 1
        for i in range(r):
            for k in range(n):
                av = _get_f32(a, 8 * i * ra + k)
                bv = _get_f32(b, 8 * i * rb + k)
                _set_f32(d, 8 * i * dr + k, f32(op(av, bv)))

    def vadd(self, *args):
        self._binary(lambda x, y: x + y, *args)

    def vsub(self, *args):
        self._binary(lambda x, y: x - y, *args)

    def vmuls(self, n, d, a, v, r, ds, sa, dr, ra):
        assert ds == sa == 1
        v = f32(v)
        for i in range(r):
            for k in range(n):
                _set_f32(d, 8 * i * dr + k, f32(_get_f32(a, 8 * i * ra + k) * v))


def plan_rotate(row, k):
    """Run the emitter's chunked transpose/H4 plan on one row of f32 values."""
    cg = act.chunk_groups_for(k)
    chunk = cg * act.GROUP
    a, b, c = Buf(2 * chunk), Buf(2 * chunk), Buf(2 * chunk)
    lo, hi = Buf(chunk), Buf(chunk)
    ops = PlanOps()
    ra, rb, rc = Ref(a), Ref(b), Ref(c)
    rlo, rhi = Ref(lo, 0, 'u16'), Ref(hi, 0, 'u16')
    out = [0.0] * k
    for off in range(0, k, chunk):
        for i in range(chunk):
            _set_f32(ra, i, row[off + i])
        act._transpose(ops, rb, ra, rlo, rhi, cg)
        act._h4(ops, ra, rb, rc, 1, cg, chunk)
        act._h4(ops, rb, ra, rc, 4, cg, chunk)
        act._transpose(ops, ra, rb, rlo, rhi, cg)
        act._h4(ops, rb, ra, rc, 1, cg, chunk)
        act._h4(ops, ra, rb, rc, 4, cg, chunk)
        for i in range(chunk):
            out[off + i] = _get_f32(ra, i)
    return out


def scalar_rotate(row, k):
    """Independent scalar CK H4, one FP32 rounding after every operation."""
    x = list(row)
    for stride in (1, 4, 16, 64):
        nxt = [0.0] * k
        for base in range(0, k, 4 * stride):
            for j in range(stride):
                a, b, c, d = (x[base + j + t * stride] for t in range(4))
                ab = f32(a + b)
                leaves = (f32(f32(ab + c) - d), f32(f32(ab - c) + d),
                          f32(f32(f32(a - b) + c) + d), f32(f32(f32(b - a) + c) + d))
                for t in range(4):
                    nxt[base + j + t * stride] = f32(0.5 * leaves[t])
        x = nxt
    return x


def quantise_from_rotated(rot):
    """absmax/scale/RNE/div/round for one rotated row; returns (q, scale)."""
    absmax_word = 0
    for v in rot:
        w = f32_bits(v) & 0x7FFFFFFF  # vabs clears the sign bit
        if w > absmax_word:
            absmax_word = w
    if absmax_word > 0x7F7F0000:
        absmax_word = 0x7F7F0000
    scale = f32(bits_f32(absmax_word) * F32_ONE_OVER_127)
    if f32_bits(scale) < 0x0DA24260:
        scale = bits_f32(0x0DA24260)
    den = bits_f32(rne_bf16_word(f32_bits(scale)))
    q = bytearray(len(rot))
    for i, v in enumerate(rot):
        num = bits_f32(rne_bf16_word(f32_bits(v)))
        ratio = f32(num / den)
        ratio = bits_f32(rne_bf16_word(f32_bits(ratio)))
        if ratio > 127.0:
            ratio = 127.0
        elif ratio < -128.0:
            ratio = -128.0
        iv = round(ratio)  # Python round: ties to even
        q[i] = iv & 0xFF
    return bytes(q), scale


def cpu_words(row, k):
    return quantise_from_rotated(plan_rotate(row, k))


def c02_rows():
    """Frozen C02 fixture generated without torch, byte-identical to C02."""
    data = array.array('f', (math.sin(0.001 * ((m + 1) * (i + 3)) + 0.37 * 20261208 % 1.0)
                             for m in range(16) for i in range(5376)))
    if sys.byteorder != 'little' or data.itemsize != 4:
        raise AssertionError('little-endian f32 host expected')
    raw = data.tobytes()
    expected = '655688032779d631e394daa73ccba8c0c11ffe4b650bf8cf54bd0c1271789052'
    if hashlib.sha256(raw).hexdigest() != expected:
        raise AssertionError('C02 fixture hash mismatch')
    return [list(data[m * 5376:(m + 1) * 5376]) for m in range(16)]


# ---------------------------------------------------------------------------
# Structural fake TIK.
# ---------------------------------------------------------------------------
class FakeVar:
    def __init__(self, name):
        self.name = name

    def __mul__(self, other):
        return FakeVar('(%s*%r)' % (self.name, other))

    __rmul__ = __mul__

    def __add__(self, other):
        return FakeVar('(%s+%r)' % (self.name, other))

    __radd__ = __add__

    def __lt__(self, other):
        return FakeCond('lt')

    def __gt__(self, other):
        return FakeCond('gt')


class FakeCond:
    def __init__(self, op):
        self.op = op


class FakeIndex:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name

    def __getitem__(self, i):
        return FakeIndex('%s[%r]' % (self.name, i))

    def reinterpret_cast_to(self, s):
        return FakeIndex('%s:%s' % (self.name, s))

    def set_as(self, v):
        pass


class FakeScalar(FakeIndex):
    def __init__(self, name):
        super().__init__('Scalar:' + name)
        self.name = name

    def set_as(self, v):
        pass

    def __gt__(self, other):
        return FakeCond('gt')

    def __lt__(self, other):
        return FakeCond('lt')


class FakeTensor(FakeIndex):
    def __init__(self, name, dtype, shape, scope):
        super().__init__(name)
        self.dtype, self.shape, self.scope = dtype, shape, scope


class RecordingTik:
    scope_gm = 'global'
    scope_ubuf = 'local.UB'

    def __init__(self):
        self.calls = []
        self.tensors = []
        self._depth = 0

    def Tik(self, *, disable_debug):
        self.calls.append(('Tik', disable_debug))
        return self

    def Tensor(self, dtype, shape, *, name, scope):
        t = FakeTensor(name, dtype, shape, scope)
        self.tensors.append((name, dtype, tuple(shape), scope))
        self.calls.append(('Tensor', name, dtype, tuple(shape), scope))
        return t

    @contextmanager
    def for_range(self, begin, end, *, block_num=None):
        self.calls.append(('for_range', begin, end, block_num))
        yield FakeVar('i%d' % self._depth)
        self._depth += 1

    @contextmanager
    def if_scope(self, cond):
        self.calls.append(('if_scope',))
        yield

    def Scalar(self, dtype):
        return FakeScalar(dtype)

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, tuple(sorted(kwargs.items()))))
        return record


class FakePlat:
    def __init__(self, ub=196608, cores=32):
        self.ub, self.cores = ub, cores

    def get_soc_spec(self, k):
        return {'FULL_SOC_VERSION': 'Ascend910A', 'Compiler_arch': 'dav-c100',
                'UB_SIZE': self.ub, 'CORE_NUM': self.cores}[k]

    def intrinsic_check_support(self, *args):
        return True


class ChunkAndUbTests(unittest.TestCase):
    def test_chunk_choices_fit_and_divide(self):
        expect = {5376: 5376, 7168: 3584, 14336: 3584}
        for k in act.K_VALUES:
            cg = act.chunk_groups_for(k)
            chunk = cg * act.GROUP
            self.assertEqual(chunk, expect[k])
            self.assertEqual(k % chunk, 0)
            self.assertLessEqual(act.explicit_ub_bytes(k), act.MAX_UB_BYTES)
            self.assertLessEqual(act.explicit_ub_bytes(k), 192 * 1024)

    def test_rejects_shape_and_target(self):
        for k in (256, 4096, 14337):
            with self.assertRaises(ValueError):
                act.chunk_groups_for(k)
        with self.assertRaises(ValueError):
            act.emit_kernel(RecordingTik(), FakePlat(), 12, 5376)  # not multiple of 8
        with self.assertRaises(ValueError):
            act.emit_kernel(RecordingTik(), FakePlat(ub=128 * 1024), 16, 5376)
        with self.assertRaises(ValueError):
            act.emit_kernel(RecordingTik(), FakePlat(cores=4), 64, 5376)


class ArithmeticTests(unittest.TestCase):
    def _row(self, k, seed):
        # Deterministic finite FP32 spread across exponents, including ties and
        # subnormal-adjacent values; enough to exercise every H4 stage.
        vals = []
        s = seed & 0xFFFFFFFF
        for i in range(k):
            s = (1103515245 * s + 12345) & 0x7FFFFFFF
            e = (s % 41) - 20
            m = ((s >> 8) & 0xFFFFFF) / float(1 << 23)
            vals.append(f32((1.0 + m) * (2.0 ** e)))
        vals[0], vals[1], vals[2], vals[3] = 2.0 ** 24, 1.0, -(2.0 ** 24), -1.0
        vals[k - 1] = -3.0
        vals[k - 2] = 0.0
        vals[k - 3] = -0.0
        return vals

    def test_chunk_plan_matches_scalar_rotation_all_k(self):
        for k in act.K_VALUES:
            row = self._row(k, 1234 + k)
            got = plan_rotate(row, k)
            ref = scalar_rotate(row, k)
            self.assertEqual([f32_bits(x) for x in got], [f32_bits(x) for x in ref],
                             'rotation words differ at K=%d' % k)

    def test_full_chain_matches_scalar_reference_all_k(self):
        for k in act.K_VALUES:
            row = self._row(k, 99 + k)
            rot = plan_rotate(row, k)
            q, scale = quantise_from_rotated(rot)
            ref_rot = scalar_rotate(row, k)
            ref_q, ref_scale = quantise_from_rotated(ref_rot)
            self.assertEqual(q, ref_q, 'q differs at K=%d' % k)
            self.assertEqual(f32_bits(scale), f32_bits(ref_scale))
            # Split the two halves of the pipeline as well.
            self.assertEqual([f32_bits(x) for x in rot],
                             [f32_bits(x) for x in ref_rot])

    def test_c02_stations_and_zero_row(self):
        rows = c02_rows()
        qs, scales = [], []
        for row in rows:
            q, s = cpu_words(row, 5376)
            qs.append(q)
            scales.append(s)
        qall = b''.join(qs)
        sraw = b''.join(struct.pack('<f', s) for s in scales)
        self.assertEqual(hashlib.sha256(qall).hexdigest(),
                         '471c4237aed3123a09a72196a7d0b0dc1bc43baac44029c8d019ec54f87f0f38')
        self.assertEqual(hashlib.sha256(sraw).hexdigest(),
                         '1078e15f196f2a69666c30512ced455094dd526b73e0474f91111bb96edda5bb')
        # packed [K/32, M, 32] digest
        packed = bytearray()
        for kk in range(5376 // 32):
            for m in range(16):
                packed += qall[m * 5376 + kk * 32: m * 5376 + kk * 32 + 32]
        self.assertEqual(hashlib.sha256(bytes(packed)).hexdigest(),
                         '90d455fa9e595a546cdb48463f789073485eb9721d57ad214b32e77f87359e17')
        qz, sz = cpu_words([0.0] * 5376, 5376)
        self.assertEqual(qz, bytes(5376))
        self.assertEqual(f32_bits(sz), 0x0DA24260)

    def test_rne_formula_matches_integer_rounding(self):
        # Finite RNE witnesses around BF16 boundaries, both signs.
        cases = {
            0x3F807FFF: 0x3F800000,  # just below midpoint -> down
            0x3F808000: 0x3F800000,  # exact tie, retained bit 0 even -> down
            0x3F808001: 0x3F810000,  # just above midpoint -> up
            0x3F818000: 0x3F820000,  # exact tie, retained bit 1 odd -> up
            0xBF807FFF: 0xBF800000,
            0xBF808000: 0xBF800000,
            0xBF808001: 0xBF810000,
            0xBF818000: 0xBF820000,
            0x00000000: 0x00000000,
            0x80000000: 0x80000000,
            0x00008000: 0x00000000,  # tie between +0 and min subnormal -> even
            0x00018000: 0x00020000,  # tie, odd retained subnormal -> up
        }
        for u, expected in cases.items():
            self.assertEqual(rne_bf16_word(u), expected, hex(u))

    def test_vector_pack_chain_exactness(self):
        # v3's vector pack is f32->s32('round') then s32->f32->f16->s8.  Once
        # the first conversion has produced an integer in [-128,127], the
        # remaining three conversions must be exact for every int8 value, so
        # the final f16->s8 rounding mode (f162s8r is unsupported on 910A) and
        # saturation cannot change the byte.
        for v in range(-128, 128):
            f = float(v)
            # IEEE binary16 round-trip through Python's struct '<e' format.
            h = struct.unpack('<e', struct.pack('<e', f))[0]
            self.assertEqual(h, f, v)
            self.assertEqual(int(h), v, v)
            # All Python int() roundings of an exact integer agree.
            for mode in ('round', 'floor', 'ceil', 'trunc'):
                self.assertEqual(int(h), v, (v, mode))


class EmitterStructureTests(unittest.TestCase):
    # 704 is no longer a probe tile (production pads the 704-row tail to 1024),
    # but the emitter still admits any M % 8 == 0, so keep one extra height.
    SHAPES = [(64, 5376), (64, 7168), (64, 14336),
              (704, 5376),
              (1024, 5376), (1024, 7168), (1024, 14336)]

    def test_every_kernel_declares_exact_abi_and_ub(self):
        for m, k in self.SHAPES:
            with self.subTest(m=m, k=k):
                tik = RecordingTik()
                inst, name, ins, outs = act.emit_kernel(tik, FakePlat(), m, k)
                self.assertIs(inst, tik)
                blocks = min(24, m // 8)
                self.assertEqual(name, 'h3_ck_actpack_v3_m%d_k%d_r8_b%d' % (m, k, blocks))
                self.assertEqual(name, act.kernel_name(m, k))
                self.assertEqual(tuple(t.name for t in ins),
                                 ('act_input_gm', 'act_aux0_gm', 'act_aux1_gm'))
                self.assertEqual(tuple(t.name for t in outs),
                                 ('act_packed_gm', 'act_scales_gm'))
                # GM declarations in contract order.
                gm = [(n, dt, sh) for n, dt, sh, sc in tik.tensors if sc == 'global']
                self.assertEqual(gm, [
                    ('act_input_gm', 'float32', (m, k)),
                    ('act_aux0_gm', 'int8', (32,)),
                    ('act_aux1_gm', 'int8', (32,)),
                    ('act_packed_gm', 'int8', (k // 32, m, 32)),
                    ('act_scales_gm', 'float32', (m,)),
                ])
                # Explicit UB total is exactly what the emitter claims.
                size = {'float32': 4, 'int32': 4, 'uint16': 2, 'int8': 1}
                ub = sum(size[dt] * math.prod(sh) for n, dt, sh, sc in tik.tensors
                         if sc == 'local.UB')
                self.assertLessEqual(ub, act.explicit_ub_bytes(k))
                self.assertEqual(ub, act.explicit_ub_bytes(k))
                self.assertLessEqual(ub, act.MAX_UB_BYTES)
                # Chunk loop bounds and the key arithmetic sequence.
                cg = act.chunk_groups_for(k)
                chunk = cg * act.GROUP
                n_chunks = k // chunk
                names = [c[0] for c in tik.calls]
                self.assertEqual(names.count('vdiv'), 1)
                self.assertEqual(names.count('vnchwconv'), 12)  # 2 transposes x 6 calls
                self.assertEqual(names.count('vconv'), 10)      # 3 RNE x 2 + round + 3 pack
                self.assertEqual(names.count('vand'), 6)        # 3 RNE x 2
                self.assertEqual(names.count('vor'), 0)
                self.assertEqual(names.count('vsub'), 4 * 4 * 4)  # _h4 only
                vconvs = [c for c in tik.calls if c[0] == 'vconv']
                # s32->f32 and f32->f16 process 64 elements per repeat.
                s322f32 = [c for c in vconvs
                           if repr(c[1][3]) == 'act_a:int32'
                           and repr(c[1][2]) == 'act_b']
                self.assertEqual(len(s322f32), 1)
                self.assertEqual(s322f32[0][1][4:], (chunk // 64, 1, 1, 8, 8))
                f322f16 = [c for c in vconvs
                           if 'float16' in repr(c[1][2])
                           and repr(c[1][3]) == 'act_b']
                self.assertEqual(len(f322f16), 1)
                self.assertEqual(f322f16[0][1][4:], (chunk // 64, 1, 1, 4, 8))
                # f16->s8 processes 128 elements per repeat (8 src blocks ->
                # 4 dst blocks) and is the only 128-mask vconv.
                f162s8 = [c for c in vconvs if c[1][0] == 128]
                self.assertEqual(len(f162s8), 1)
                self.assertEqual(f162s8[0][1][4:], (chunk // 128, 1, 1, 4, 8))
                self.assertIn('act_bytes', repr(f162s8[0][1][2]))
                self.assertIn('float16', repr(f162s8[0][1][3]))
                # The q DMA must be one burst per 32-byte group, stride M-1.
                dma = [c for c in tik.calls if c[0] == 'data_move']
                self.assertEqual(len(dma), 3)
                q_dma = [c for c in dma if 'act_packed_gm' in repr(c[1])]
                self.assertEqual(len(q_dma), 1)
                self.assertEqual(q_dma[0][1][2:], (0, chunk // 32, 1, 0, m - 1))
                s_dma = [c for c in dma if 'act_scales_gm' in repr(c[1])]
                self.assertEqual(len(s_dma), 1)
                self.assertEqual(s_dma[0][1][2:], (0, 1, 1, 0, 0))
                x_dma = [c for c in dma if 'act_input_gm' in repr(c[1])]
                self.assertEqual(len(x_dma), 1)
                self.assertEqual(x_dma[0][1][2:], (0, 1, chunk // 8, 0, 0))
                # Both chunk loops run 0..n_chunks-1.
                fr = [c for c in tik.calls if c[0] == 'for_range']
                bounds = [(c[1], c[2]) for c in fr]
                steps = (m // 8 + blocks - 1) // blocks
                self.assertEqual(bounds, [(0, blocks), (0, steps), (0, 8),
                                          (0, n_chunks), (0, n_chunks)])
                # Pass 2 vdiv repeat count matches the chunk.
                vdiv = [c for c in tik.calls if c[0] == 'vdiv'][0]
                self.assertEqual(vdiv[1][4], chunk // 64)

    def test_scalar_pack_fallback_structure(self):
        for k in act.K_VALUES:
            m = 1024
            tik = RecordingTik()
            act.emit_kernel(tik, FakePlat(), m, k, pack_mode=act.PACK_SCALAR)
            sizes = {'float32': 4, 'int32': 4, 'uint16': 2, 'int8': 1}
            ub = sum(sizes[dt] * math.prod(sh) for n, dt, sh, sc in tik.tensors
                     if sc == 'local.UB')
            self.assertEqual(ub, act.explicit_ub_bytes(k))
            names = [c[0] for c in tik.calls]
            self.assertEqual(names.count('vand'), 6)
            self.assertEqual(names.count('vconv'), 7)
            self.assertEqual(names.count('vor'), 0)
            fr = [c for c in tik.calls if c[0] == 'for_range']
            cg = act.chunk_groups_for(k)
            chunk = cg * act.GROUP
            blocks = min(24, m // 8)
            steps = (m // 8 + blocks - 1) // blocks
            self.assertEqual([(c[1], c[2]) for c in fr],
                             [(0, blocks), (0, steps), (0, 8),
                              (0, k // chunk), (0, k // chunk), (0, chunk)])

    def test_pack_mode_falls_back_when_intrinsic_missing(self):
        class NoVec(FakePlat):
            def intrinsic_check_support(self, name, dtype=''):
                return not (name == 'Intrinsic_vconv' and dtype == 'f162s8')

        self.assertEqual(act.pack_mode_for(NoVec()), act.PACK_SCALAR)
        self.assertEqual(act.pack_mode_for(FakePlat()), act.PACK_VEC)
        # Default emit honours the query; the build driver still attempts vec
        # first because the compiler is the final authority.
        tik = RecordingTik()
        act.emit_kernel(tik, NoVec(), 64, 5376)
        self.assertEqual(sum(1 for c in tik.calls if c[0] == 'vconv'), 7)
        tik = RecordingTik()
        act.emit_kernel(tik, NoVec(), 64, 5376, pack_mode=act.PACK_VEC)
        self.assertEqual(sum(1 for c in tik.calls if c[0] == 'vconv'), 10)


class BuildAndProbeHelperTests(unittest.TestCase):
    def test_required_shapes_tiles_and_c160_map(self):
        import build_activation_tik as build
        import probe_activation_tik as probe
        self.assertEqual(build.required_shapes(),
                         [(m, k) for k in act.K_VALUES for m in (64, 1024)])
        self.assertEqual(
            probe.tiles_for(12992),
            [(1024 * i, 1024, 1024, 0) for i in range(12)]
            + [(12288, 704, 1024, 320)])
        self.assertEqual(probe.tiles_for(64), [(0, 64, 64, 0)])
        self.assertEqual(probe.tiles_for(1024), [(0, 1024, 1024, 0)])
        for k in probe.K_VALUES:
            for m in probe.M_VALUES:
                self.assertIn('%dx%d' % (m, k), probe.C160_BASELINE)

    def test_metadata_gate_and_cache_miss(self):
        import build_activation_tik as build
        import tempfile
        name = 'h3_ck_actpack_v3_m64_k5376_r8_b8'
        obj = b'not-a-real-object'
        meta = {
            'binFileName': name, 'binFileSuffix': '.o',
            'kernelName': name + '__kernel0', 'coreType': 'AiCore',
            'blockDim': 8, 'magic': 'RT_DEV_BINARY_MAGIC_ELF',
            'opParaSize': 0, 'sha256': build.sha_bytes(obj),
            'parameters': [None] * 5, 'workspace': None,
        }
        self.assertEqual(build.check_metadata(obj, meta, name, 8), name + '__kernel0')
        for key, value in (('blockDim', 24), ('parameters', [None] * 4),
                           ('kernelName', name), ('sha256', '0' * 64)):
            bad = dict(meta)
            bad[key] = value
            with self.assertRaises(ValueError):
                build.check_metadata(obj, bad, name, 8)
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(build.verify_cached(td, 64, 5376))
            with self.assertRaises(RuntimeError):
                build.ensure_built(td, 64, 5376, allow_build=False)

    def test_build_fallback_records_compiler_rejection(self):
        import json
        import tempfile
        import types
        import build_activation_tik as build

        class BuildTik(RecordingTik):
            def __init__(self, fail_vec):
                super().__init__()
                self.fail_vec = fail_vec

            def BuildCCE(self, *, kernel_name, inputs, outputs, config):
                is_vec = any(c[0] == 'vconv' and c[1][0] == 128
                             for c in self.calls)
                if self.fail_vec and is_vec:
                    # Mimic TIK: print the real error text, then raise
                    # SystemExit (not Exception) with only a traceback.
                    print("Error: current chip: Ascend910 AiCore doesn't support "
                          "src int32 dst uint8 round_mode 'none' for Instruction vconv")
                    raise SystemExit('Traceback: simulated emission rejection')
                d = os.path.join(os.getcwd(), 'kernel_meta')
                os.makedirs(d, exist_ok=True)
                obj = ('FAKE_OBJECT_' + kernel_name).encode()
                with open(os.path.join(d, kernel_name + '.o'), 'wb') as f:
                    f.write(obj)
                meta = {
                    'binFileName': kernel_name, 'binFileSuffix': '.o',
                    'kernelName': kernel_name + '__kernel0', 'coreType': 'AiCore',
                    'blockDim': min(24, 64 // 8), 'magic': 'RT_DEV_BINARY_MAGIC_ELF',
                    'opParaSize': 0, 'sha256': build.sha_bytes(obj),
                    'parameters': [None] * 5, 'workspace': None,
                }
                with open(os.path.join(d, kernel_name + '.json'), 'w') as f:
                    json.dump(meta, f)

        class FakeTikModule:
            scope_gm = 'global'
            scope_ubuf = 'local.UB'

            def __init__(self, fail_vec):
                self.fail_vec = fail_vec

            def Tik(self, *, disable_debug):
                t = BuildTik(self.fail_vec)
                t.disable_debug = disable_debug
                return t

        class P:
            @staticmethod
            def set_current_compile_soc_info(*a):
                pass

            @staticmethod
            def get_soc_spec(k):
                return {'FULL_SOC_VERSION': 'Ascend910A', 'Compiler_arch': 'dav-c100',
                        'UB_SIZE': 196608, 'CORE_NUM': 32}[k]

            @staticmethod
            def intrinsic_check_support(*a):
                return True

        plat = types.ModuleType('tbe.common.platform')
        for name, value in (('set_current_compile_soc_info', P.set_current_compile_soc_info),
                            ('get_soc_spec', P.get_soc_spec),
                            ('intrinsic_check_support', P.intrinsic_check_support)):
            setattr(plat, name, value)
        common = types.ModuleType('tbe.common')
        common.platform = plat
        tbe = types.ModuleType('tbe')
        tbe.common = common
        tbe.tik = FakeTikModule(fail_vec=True)
        old = {k: sys.modules.get(k) for k in ('tbe', 'tbe.common', 'tbe.common.platform')}
        sys.modules.update({'tbe': tbe, 'tbe.common': common,
                            'tbe.common.platform': plat})
        try:
            with tempfile.TemporaryDirectory() as td:
                rec = build.ensure_built(td, 64, 5376, disasm=False, quiet=True)
                self.assertEqual(rec['pack_mode'], 'scalar')
                self.assertEqual(len(rec['pack_failed_attempts']), 1)
                self.assertIn('SystemExit', rec['pack_failed_attempts'][0]['error'])
                self.assertIn('simulated emission rejection',
                              rec['pack_failed_attempts'][0]['error'])
                self.assertIn("doesn't support",
                              rec['pack_failed_attempts'][0]['output_tail'])
                cached = build.verify_cached(td, 64, 5376)
                self.assertEqual(cached['pack_mode'], 'scalar')
                self.assertEqual(cached['pack_failed_attempts'],
                                 rec['pack_failed_attempts'])

            with tempfile.TemporaryDirectory() as td:
                tbe.tik = FakeTikModule(fail_vec=False)
                rec = build.ensure_built(td, 64, 5376, disasm=False, quiet=True)
                self.assertEqual(rec['pack_mode'], 'vec')
                self.assertEqual(rec['pack_failed_attempts'], [])
        finally:
            for k, v in old.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


if __name__ == '__main__':
    unittest.main()
