"""CPU-only structural/word tests of the source emitter, NOT a TIK simulator.

The small NumPy interpreter below implements only the explicit aligned block
strides and 16x16 word transpose used in the emitted FHT. Its answer is checked
against an independent scalar CK source model. Nothing imports tbe or builds.
"""
import hashlib
import importlib.util
from pathlib import Path
import struct
import unittest

import numpy as np

if __package__:
    from . import tik_activation_fused as f, activation910a as c02
else:
    import tik_activation_fused as f
    import activation910a as c02

oracle_path = Path(__file__).resolve().parent.parent / 'ck_activation_contract.py'
assert hashlib.sha256(oracle_path.read_bytes()).hexdigest() == '4641d966f0c3fa4d03449058fe90d4b251095cf885b186d02daa4d3aed326a43'
spec = importlib.util.spec_from_file_location('pinned_ck', oracle_path)
ck = importlib.util.module_from_spec(spec); spec.loader.exec_module(ck)


class Ref:
    def __init__(self, data, start=0): self.data, self.start = data, start
    def reinterpret_cast_to(self, s):
        assert self.start == 0
        return Ref(self.data.view(np.dtype(s)))
    def __getitem__(self, i): return Ref(self.data,self.start+i)
    def span(self, start, n):
        a = self.data[self.start+start:self.start+start+n]
        assert len(a)==n, 'out of bounds'
        return a


class FHTOps:
    def vnchwconv(self, dh, sh, out, src, r, out_steps, src_steps):
        assert not dh and not sh and all(p.data.dtype == np.uint16 and p.start%16 == 0 for p in out+src)
        for i in range(r):
            lines = np.stack([p.span(i*src_steps*16,16) for p in src])
            for j,p in enumerate(out): p.span(i*out_steps*16,16)[:] = lines[:,j]
    def binary(self, op, n, d, a, b, r, ds, sa, sb, dr, ra, rb):
        assert ds == sa == sb == 1 and all(p.start % 8 == 0 for p in (d,a,b))
        for i in range(r): op(a.span(8*i*ra,n),b.span(8*i*rb,n),out=d.span(8*i*dr,n))
    def vadd(self,*a): self.binary(np.add,*a)
    def vsub(self,*a): self.binary(np.subtract,*a)
    def vmuls(self,n,d,a,v,r,ds,sa,dr,ra):
        assert ds==sa==1
        for i in range(r): np.multiply(a.span(8*i*ra,n),np.float32(v),out=d.span(8*i*dr,n))


def rotated(row):
    t = FHTOps(); a = Ref(row.copy()); b,c = [Ref(np.empty_like(row)) for _ in (0,1)]
    lo,hi = [Ref(np.empty(len(row),np.uint16)) for _ in (0,1)]
    f._transpose(t,b,a,lo,hi); f._h4(t,a,b,c,1); f._h4(t,b,a,c,4)
    f._transpose(t,a,b,lo,hi); f._h4(t,b,a,c,1); f._h4(t,a,b,c,4)
    return a.data


def rne(x):
    bits = x.view(np.uint32); high = bits >> 16; low = bits & 65535
    return ((high + ((low>32768) | ((low==32768) & ((high&1)!=0)))) << 16).view(np.float32)


def cpu_words(x):
    r = rotated(x)
    s = np.float32(max(np.float32(min(abs(r).max(), np.float32(float.fromhex('0x1.fep+127'))) *
                                 np.float32(1./127)), np.float32(1.e-30)))
    q = np.rint(rne(rne(r)/rne(np.array([s],dtype=np.float32)))).clip(-128,127).astype(np.int8)
    return q,s


class Candidate(unittest.TestCase):
    def test_transpose_plan_all_words(self):
        src = np.random.default_rng(342).integers(0,2**32,f.K,dtype=np.uint32)
        before = src.copy(); out = np.zeros_like(src)
        lo,hi = [Ref(np.zeros(f.K,np.uint16)) for _ in (0,1)]
        f._transpose(FHTOps(),Ref(out),Ref(src),lo,hi)
        np.testing.assert_array_equal(out, before.reshape(-1,16,16).transpose(0,2,1).flatten())

    def test_ordered_rotated_fp32_words_vs_oracle(self):
        rng=np.random.default_rng(20261210)
        x=np.ldexp(rng.standard_normal(f.K).astype('<f4'),rng.integers(-20,20,f.K)).astype('<f4')
        x[:4]=[2**24,1,-2**24,-1]
        expect=np.asarray(ck.rotate_row(x.tolist()),dtype='<f4')
        np.testing.assert_array_equal(rotated(x).view(np.uint32),expect.view(np.uint32))

    def test_all_c02_stations_and_zero_tail(self):
        x=c02.frozen_c02_input().numpy(); rows=[cpu_words(r) for r in x]
        q,s=np.stack([v[0] for v in rows]),np.array([v[1] for v in rows],dtype='<f4')
        for k,a in (('activation_i8',q), ('activation_row_scale',s)):
            self.assertEqual(hashlib.sha256(a).hexdigest(),c02.C02[k])
        actual=q.reshape(16,f.K//32,32).transpose(1,0,2).tobytes()
        self.assertEqual(hashlib.sha256(actual).hexdigest(),'90d455fa9e595a546cdb48463f789073485eb9721d57ad214b32e77f87359e17')
        zero, floor=cpu_words(np.zeros(f.K,dtype='<f4'))
        self.assertFalse(zero.any()); self.assertEqual(struct.pack('<f',floor),struct.pack('<I',0x0da24260))

    def test_disjoint_dma_packets_and_padded_tails(self):
        for m,live in [(16,13),(1024,1),(1024,1001),(1024,1024)]:
            blocks=min(24,m//8); marks=np.zeros((f.K//32,m),dtype=np.uint8); scales=np.zeros(m,np.uint8)
            for core in range(blocks):
                for step in range((m//8+blocks-1)//blocks):
                    pkt=step*blocks+core
                    if pkt>=m//8:continue
                    row=pkt*8;scales[row:row+8]+=1
                    for j in range(8):
                        # In units of 32B: nburst=168, burst=1, dst_stride=M-1.
                        offsets=np.arange(168)*m+row+j
                        marks.reshape(-1)[offsets]+=1
                        self.assertTrue((offsets % m == row+j).all())
            self.assertTrue((marks==1).all() and (scales==1).all());self.assertTrue((scales[live:]==1).all())

    def test_division_and_tie_witnesses(self):
        # Keep two adjacent FP32 inputs around the even/odd BF16 rounding
        # boundary as witnesses. Scaling and quotient have separate rounding.
        for denom in map(ck.bf16,[1,0.07,0.01,1e-30]):
            vals=[ck.bf16(denom*i) for i in (0.5,1.5,2.5,3.5,-0.5,-1.5,-2.5,127.5,-127.5)]
            work=rne(np.array(vals,'<f4')) / rne(np.array([denom],'<f4'))
            out=np.rint(rne(work)).clip(-128,127).astype('int8').tolist()
            self.assertEqual(out,ck.quantize(vals,denom))


if __name__=='__main__':unittest.main()
