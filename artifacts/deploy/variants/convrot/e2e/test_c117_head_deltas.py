"""C117 offline pointwise-coverage tests, not model-quality or device measurements."""
from pathlib import Path
import math
import unittest
from . import c117_head_deltas as m

HERE=Path(__file__).resolve().parent

class Pointwise(unittest.TestCase):
    def test_genuine_parent_pair_and_frozen_boundary(self):
        blobs=[(HERE/f'ts58_c{i}_20261210.json').read_bytes() for i in (100,109,113)];h,z=m.expected(*blobs)
        self.assertEqual(z['observed_pair']['dense_s'],320.61771015);self.assertEqual(z['observed_pair']['fused_s'],132.611832);self.assertLess(sum(m.price(z).values()),m.LIMIT)
        self.assertEqual(m.SNAPSHOT_BYTES,1401246208);a=h['walks']['first']['layers'];b=z['walks']['fused_first']['layers'];self.assertEqual([i for i in range(50) if a[i]['all_rows_sha256']!=b[i]['all_rows_sha256']],list(range(45,50)))
        self.assertNotEqual(h['walks']['first']['video'],z['walks']['fused_first']['video']);self.assertNotEqual(h['walks']['first']['audio'],z['walks']['fused_first']['audio']);self.assertEqual(m.review(m.prev.encode(m.PINS),m.core.h(m.prev.encode(m.PINS))),m.PINS)
        with self.assertRaises(ValueError):m.expected(*blobs[:2],blobs[2]+b' ')
        raw=m.prev.encode(m.p.PINS);self.assertRaises(ValueError,m.review,raw,m.core.h(raw))

    def test_exact_address_sign_zero_norm_and_last_chunk(self):
        import torch as t
        x=t.zeros(516,3);y=x.clone();x[0,0]=-0.;y[0,1]=-0.;x[7,1]=2.;y[7,1]=-3.;x[515,2]=-2.;y[515,2]=4.
        p=m._parts(t,x,y,0,516,'fp32',lambda:True);self.assertEqual(len(p),2);z=m.summary(p)
        self.assertEqual(z['components'],1548);self.assertEqual(z['different_fp32_words'],4);self.assertEqual(z['numerically_different'],2);self.assertEqual(z['opposite_zero_signs'],2);self.assertEqual(z['nonzero_sign_flips'],2);self.assertEqual(z['dense_negzero'],1);self.assertEqual(z['fused_negzero'],1)
        self.assertEqual(z['max_abs'],6.);self.assertEqual(z['max_abs_index'],[515,2]);self.assertEqual(z['dense_value_at_max'],-2.);self.assertEqual(z['fused_value_at_max'],4.);self.assertAlmostEqual(z['mae'],11/1548);self.assertAlmostEqual(z['rmse'],math.sqrt(61/1548));self.assertAlmostEqual(z['relative_l2_to_dense'],math.sqrt(61/8))
        self.assertAlmostEqual(z['signed_mean_fused_minus_dense'],1/1548);self.assertEqual(z['finite_pairs'],1548);self.assertEqual(z['dense_abs_at_format_max'],0)
        self.assertRaises(ValueError,m.summary,[p[0],p[0]])

    def test_reference_zero_and_nonfinite_rejection(self):
        import torch as t
        x=t.zeros(3,4);y=x.clone();y[2,1]=.25
        z=m.summary(m._parts(t,x,y,0,3,'expanded_bf16',lambda:True));self.assertIsNone(z['relative_l2_to_dense']);self.assertFalse(z['relative_l2_defined']);self.assertEqual(z['max_abs_index'],[2,1]);self.assertEqual(z['dense_rms'],0)
        y[1,1]=float('nan');self.assertRaisesRegex(ValueError,'nonfinite',m._parts,t,x,y,0,3,'fp32',lambda:True)
        self.assertRaisesRegex(ValueError,'deadline',m._parts,t,x,x,0,3,'fp32',lambda:False)

    def test_real_head_geometries_exhaustive_and_proven_row_groups(self):
        import torch as t
        for role,rows,width,gwidth,ng in [('audio',356,32,178,2),('video',11200,96,350,32)]:
            x=t.ones(rows,width);y=x.clone();y[-1,-1]=3.;w=m.compare(t,x,y,lambda:True,role);self.assertEqual(len(w['groups']),ng);self.assertEqual(sum(q['components'] for q in w['groups']),rows*width);self.assertEqual(w['whole']['max_abs_index'],[rows-1,width-1]);self.assertEqual(w['whole']['different_fp32_words'],1);self.assertEqual([q['rows'] for q in w['groups']],[[i*gwidth,(i+1)*gwidth] for i in range(ng)]);self.assertEqual(w['groups'][-1]['numerically_different'],1);self.assertFalse(any(q['numerically_different'] for q in w['groups'][:-1]))

if __name__=='__main__':unittest.main()
