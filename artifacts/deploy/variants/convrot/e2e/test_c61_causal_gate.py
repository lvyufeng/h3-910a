"""Synthetic CPU-only diagnostic self-checks; actual C61 can run only on ts-58."""
import hashlib,json
from pathlib import Path
import unittest
from unittest.mock import patch
from . import c61_causal_gate as c

def cm(t,a,b):return t.mm(a.float(),b.float())

class StationTests(unittest.TestCase):
    def test_pins_verify_immutable_failure(self):
        root=Path(__file__).parent
        for name,pin in [('ts58_c59_20261210.json',c.P59),('encoder_wide_attention.py',c.WIDE_SHA)]:self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),pin)

    def test_closed_form_station_report_and_comparison(self):
        import torch as t
        r={};c.diagnose(t,t.device('cpu'),r,cm);self.assertTrue(r['candidate_passed']);self.assertEqual(r['original_slice_vs_oracle']['mismatches'],0);self.assertTrue(all(x['row31_pass'] and x['row15_pass'] for x in r['unmodified_c59_device_assertions']));self.assertEqual(r['earliest_observed_failed_station'],'no mismatch on synchronized instrumented path');self.assertEqual(len(r['station_samples']['by_head']),4);self.assertLess(len(json.dumps(r,indent=2,allow_nan=False)),128<<10)
        self.assertTrue(r['poison_prefix_exact'] and r['poison_suffix_changed']); self.assertEqual(r['nonuniform']['True']['output']['mismatches'],0)

    def test_explicit_max_ignores_large_masked_logits_and_offsets(self):
        import torch as t
        s=t.tensor([[-900.,30000.,30000.],[-900.,-901.,30000.],[-900.,-901.,-899.]])
        n=t.arange(3);valid=n[:,None]>=n[None,:];p=c.stable(t,s,valid);self.assertEqual(p[0,0].item(),1);self.assertTrue(t.equal(p[~valid],t.zeros(3)));self.assertTrue(t.isfinite(p).all());self.assertTrue(t.allclose(p,c.stable(t,s+4096,valid),atol=0,rtol=0));self.assertAlmostEqual(p[1,0].item(),1/(1+__import__('math').exp(-1)),places=7)

    def test_slice_corruption_attributed_before_attention_failure(self):
        import torch as t
        orig=c._fixture
        def damaged(t,dev):q,k,v=orig(t,dev);v[:,0,:16]=8;return q,k,v
        with patch.object(c,'_fixture',side_effect=damaged):
            r={};c.diagnose(t,t.device('cpu'),r,cm);self.assertTrue(r['candidate_passed']);self.assertGreater(r['original_slice_vs_oracle']['mismatches'],0);self.assertEqual(r['earliest_observed_failed_station'],'fixture_v');self.assertFalse(r['unmodified_c59_device_assertions'][0]['row15_pass'])

    def test_rejects_noncausal_attention_for_causal_candidate(self):
        import torch as t
        old=c._candidate
        with patch.object(c,'_candidate',side_effect=lambda t,q,k,v,causal,mm:old(t,q,k,v,False,mm)):
            r={}
            with self.assertRaisesRegex(ValueError,'analytic gates'):c.diagnose(t,t.device('cpu'),r,cm)
            self.assertFalse(r['candidate_passed']);self.assertFalse(r['poison_prefix_exact'])

if __name__=='__main__':unittest.main()
