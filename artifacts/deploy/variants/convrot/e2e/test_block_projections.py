"""Controller-only CPU checks for C37. No checkpoint, NPU, compilation or downloads."""
import hashlib
import json
from pathlib import Path
import unittest

from . import block_projections as bp

CV=Path(__file__).resolve().parent.parent


class TestBlockProjections(unittest.TestCase):
    def test_real_c03_objects_and_tile_geometry_from_saved_receipts(self):
        self.assertEqual(set(bp.SPECS),{'qkv','out','fc1','fc2'})
        for key,s in bp.SPECS.items():
            r=json.loads((CV/f'ts58_i8prod20261208c03{s.suffix}.json').read_bytes()); t=r['trials'][0]
            with self.subTest(key=key):
                self.assertTrue(r['completed']); self.assertEqual(r['shape_mkn'],[1024,s.k,s.n])
                self.assertEqual((r['blocks'],r['k_chunk'],r['kernel']),(s.blocks,s.chunk,s.stem))
                self.assertEqual((t['object_sha256'],t['metadata_sha256']),(s.obj_sha,s.meta_sha))
                self.assertEqual(s.k%256,0);self.assertEqual(s.n%64,0)

    def test_read_only_exact_fields_no_fallback(self):
        for s in bp.SPECS.values():
            table={s.prefix+'.weight':dict(dtype='I8',shape=[s.n,s.k]),
                   s.prefix+'.weight_scale':dict(dtype='F32',shape=[s.n,1]),
                   s.prefix+'.comfy_quant':dict(dtype='U8',shape=[72])}
            self.assertEqual(len(bp._resolve(table,s)),3)
            with self.assertRaises(ValueError): bp._resolve({**table,s.prefix+'.bias':{}},s)
            table[s.prefix+'.weight_scale']['shape']=[s.n]
            with self.assertRaises(ValueError): bp._resolve(table,s)
        for val in (False,None,'production',1):
            with self.assertRaisesRegex(ValueError,'diagnostics only'): bp._diagnostic_only(val)

    def test_inverse_fixture_against_archived_ck_scalar(self):
        import numpy as np
        from .. import ck_activation_contract as ck
        for k in (5376,7168,14336):
            x,ids,coeff,sc=bp.sparse_fixture(k,3)
            for r in range(len(x)):
                rotated=[]
                for p in range(0,k,256): rotated.extend(ck.fht_group(x[r,p:p+256]))
                scale=ck.scale_for(rotated); q=ck.quantize(rotated,scale)
                eq=np.zeros(k,np.int8); eq[ids[r]]=coeff[r]
                self.assertEqual(scale,sc[r]); self.assertTrue(np.array_equal(q,eq))

    def test_explicit_reference_matches_integer_dot_and_scalar_epilogue(self):
        import numpy as np
        from .. import ck_epilogue_contract as ep
        x,ids,coeff,sc=bp.sparse_fixture(512,20)
        rng=np.random.default_rng(991);w=rng.integers(-128,128,(81,512),dtype=np.int16).astype(np.int8)
        ws=rng.uniform(-.2,.2,len(w)).astype('<f4'); ws[:4]=[-0.,0.,1.,.125]
        acc,words=bp.expected_batch(w,ws,ids,coeff,sc)
        q=np.zeros(x.shape,np.int8);q[np.arange(len(x))[:,None],ids]=coeff
        ref=q.astype(np.int32)@w.T.astype(np.int32)  # tiny offline test only
        self.assertTrue(np.array_equal(acc,ref))
        expected=ep.as_bytes(ep.finalize_matrix(ref.tolist(),sc.tolist(),ws.tolist()),'bf16')
        self.assertEqual(words.tobytes(),expected)

    def test_generic_widths_match_c35_cpu_math(self):
        import torch,numpy as np
        for k in (5376,7168,14336):
            x,ids,coeff,sc=bp.sparse_fixture(k,16); q,scale=bp.lane._activation_math(torch,torch.from_numpy(x))
            eq=np.zeros(x.shape,np.int8);eq[np.arange(len(x))[:,None],ids]=coeff
            self.assertEqual(q.numpy().tobytes(),eq.tobytes());self.assertEqual(scale.numpy().tobytes(),sc.tobytes())

if __name__=='__main__': unittest.main()
