"""C76 offline tests. Synthetic scores only; no device, builds or weight reads."""
import hashlib,json,math
from pathlib import Path
import unittest
import numpy as np
import torch as t
from . import c76_attention_roundoff as f

class TestAttribution(unittest.TestCase):
    def test_history_binds_rejected_artifact(self):
        p=Path(__file__).parent;a=(p/'ts58_c75_20261210.json').read_bytes();b=(p/'ts58_c74_20261210.json').read_bytes();g,pin=f.history(a,b)
        self.assertEqual(g['candidate']['clean']['sample']['violations_per_anchor'],[7,3]+[0]*16);self.assertEqual(pin,'0e40983ccadffe51596cb35a61628e3f78b7d66dadd64a2b538660806f2848e3');self.assertNotEqual(f.PRIVATE_PINS['o'],f.prev.FA_PINS['o'])
        for a1,b1 in ((a+b' ',b),(a,b+b' ')):
            with self.assertRaises(ValueError):f.history(a1,b1)

    def test_full_key_online_not_local_or_padded_mean(self):
        g=t.Generator().manual_seed(75);s=t.randn(43,generator=g)*1.5;v=t.randn((43,8),generator=g);s[-1]=11.;v[-1]=50.;g0,l=f.global_variant(t,s,v)
        for tile in (7,16,42,43,48):
            y,z=f.online_variant(t,s,v,tile);self.assertTrue(t.allclose(y,g0,atol=3e-5,rtol=2e-6));self.assertTrue(t.allclose(z,l,atol=1e-6));self.assertTrue((y>48.).all())
        y,_=f.online_variant(t,s[:-1],v[:-1],7);self.assertFalse(t.allclose(y,g0));
        with self.assertRaises(ValueError):f.online_variant(t,s,v,0)

    def test_ladder_fixed_scale_and_cancellation(self):
        g=t.Generator().manual_seed(766);q=t.randn(128,generator=g).half();k=(t.randn(451,128,generator=g)*2).half();v=t.randn(451,128,generator=g).half();a,stats=f.ladder(t,q,k,v,1/math.sqrt(128),224)
        self.assertEqual(tuple(a),f.STAGES);self.assertTrue(t.isfinite(stats).all());self.assertEqual(stats.shape,(10,));self.assertGreater(stats[4],0.)
        plain=f.fp.fixed(t,q[None,None,None,:],k[None,None,:,:],v[None,None,:,:],[(0,0)],451,1/math.sqrt(128));self.assertTrue(t.equal(plain[0].half().float(),a['output_half'][0]));self.assertFalse(t.equal(a['output_half'][0],a['scores_half'][0]));self.assertFalse(t.equal(a['scores_center_exp_half'][0],a['online_half_normalized_counterfactual'][0]))

    def test_bounded_coordinate_summary_and_unchanged_threshold(self):
        strict=np.zeros((18,128),dtype='<f4');raw=strict.astype('<f2');raw[0,99]=.003;raw[1,3]=-.007;ls=np.ones(18,'<f4');variants={n:strict.copy() for n in f.STAGES};variants['scores_half']=raw.astype('<f4');lvars={n:ls.copy() for n in f.STAGES};r=f.attribute(np,strict,raw,ls,variants,lvars,ls)
        self.assertEqual(r['strict_violations_per_anchor'],[1,1]+[0]*16);self.assertEqual([(w['head'],w['query'],w['channel']) for w in r['failed_coordinates']],[(0,0,99),(1,111,3)]);self.assertEqual(r['hypotheses']['scores_half']['mae_to_observed_on_failed'],0.);self.assertEqual(r['failed_coordinates'][0]['allowed'],.002);self.assertFalse('artifact' in r)
        raw[:2,:]=2.
        with self.assertRaises(ValueError):f.attribute(np,strict,raw,ls,variants,lvars,ls)

if __name__=='__main__':unittest.main()
