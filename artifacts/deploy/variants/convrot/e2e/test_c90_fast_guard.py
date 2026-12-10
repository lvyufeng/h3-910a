"""C90 offline mathematical and dispatch contracts; no local CANN build."""
from pathlib import Path
import json,math,struct
import unittest
import numpy as np
from . import c90_fast_guard as m

class ExactGuard(unittest.TestCase):
    def test_all_half_encodings_nan_inf_and_magnitude_order(self):
        w=np.arange(65536,dtype=np.uint32);rev=65535-w;pair=w|(rev<<16);even=(pair&np.uint32(0x7fff)).astype(np.int32).astype(np.float32);odd=(pair&np.uint32(0x7fff0000)).astype(np.int32).astype(np.float32)*np.float32(1/65536)
        np.testing.assert_array_equal(even,w&32767);np.testing.assert_array_equal(odd,rev&32767)
        bits=w.astype(np.uint16);halves=bits.view(np.float16);np.testing.assert_array_equal(np.isfinite(halves),even<31744)
        # Positive Half payload code only, no FP16 compare on exceptional values.
        for i in range(65536):
            mag=i&32767;passed,bound=m.verdict([mag,0,0,0,0]);self.assertEqual(bool(np.isfinite(halves[i])),passed);self.assertEqual(bound,0. if passed else None)

    def test_every_last_tile_key_word_handled_exactly_once(self):
        class Vec:
            def __init__(self,data):self.data=data
            def __getitem__(self,i):return self.data[i:]
        class Tik:
            def vmax(self,mask,out,left,right,rep,*strides):
                self.count+=1;self.asserts(mask,strides)
                np.maximum(left[:mask*rep],right[:mask*rep],out=out[:mask*rep])
            def __init__(self,asserts):self.asserts=asserts;self.count=0
        def check(mask,strides):self.assertEqual(mask,64);self.assertEqual(strides,(1,1,1,8,8,8))
        def run(size,start=0):
            rng=np.random.default_rng(93);x=rng.integers(0,32768,size=4096,dtype=np.uint16).astype(np.float32);x[start+size-1]=32767.;v=Vec(x.copy());acc=np.zeros(64,np.float32);t=Tik(check);m.emit.fold(t,v,start,size,acc);np.testing.assert_array_equal(acc,x[start:start+size].reshape(-1,64).max(0))
        run(4096);run(3968);run(128,start=3968);self.assertEqual((m.N//64,(m.L-(m.N//64-1)*64),m.H//m.emit.CORES),(203,62,2))

    def test_bound_hard_edge_tail_and_sentinel_guards(self):
        h=lambda x: struct.unpack('<H',struct.pack('<e',x))[0];self.assertEqual(m.verdict([h(11.3125),h(1.),h(128.),h(65504.),0]),(True,16384.));self.assertEqual(m.verdict([h(11.3125),h(1.),h(128.125),0,0]),(False,16400.))
        for i in range(5):
            z=[0]*5;z[i]=0x7c01;self.assertEqual(m.verdict(z),(False,None))
        for bad in ((-1,0,0,0,0),(0,0,0,0,32768),(0,0,1.25,0,0),(0,0,float('nan'),0,0)):
            with self.assertRaises(ValueError):m.verdict(bad)
    def test_pinned_real_block_original_evidence(self):
        p=Path(__file__).parent/'ts58_c86_20261210.json';r,proof=m.c86_reference(p.read_bytes());self.assertEqual(proof,('12ebb8751fd846b09ea2d28d1703172d8f3db9c7431f177d30abfbc89fb1f579','1ee561ba6b8b669fd59c9dc6ade15352689cc39685744b35a694028bfa97636b'));self.assertEqual(r['qualified_block']['samples'][1]['dot_bound'],1825.4765625)
        with self.assertRaises(ValueError):m.c86_reference(p.read_bytes()+b' ')

if __name__=='__main__':unittest.main()
