"""C93 offline witness classification, never substitutes for a device observation."""
import hashlib,json,math,struct
from pathlib import Path
import unittest
from . import c93_guard_witness as w

class Witness(unittest.TestCase):
    def test_independent_ieee_decode_all_encodings(self):
        for u in range(65536):
            cls,mag=w.ieee(u);x=struct.unpack('<e',struct.pack('<H',u))[0]
            if math.isfinite(x):self.assertEqual(mag,abs(x))
            else:self.assertIsNone(mag);self.assertEqual(cls=='infinity',math.isinf(x))
        self.assertEqual(w.ieee(0x7c01)[0],'signaling_nan');self.assertEqual(w.ieee(0xfe77)[0],'quiet_nan');self.assertEqual(w.ieee(0x8001)[0],'subnormal')

    def test_stored_not_requested_bits_and_flush_are_distinguished(self):
        pts=[dict(row=w.N-1,actual_words=[0xfc01,0,0,0])];codes,expected=w.physical_oracle(pts);self.assertEqual(codes,[0x7c01,0,0,0,0]);self.assertEqual(expected,(False,None));d=w.review_case(pts,True,codes,codes,expected,(True,0.));self.assertTrue(d['legacy_accepts_forbidden']);self.assertTrue(d['scan_codes_exact']);self.assertFalse(d['applied_admission']);wrong=[0,0,0,0,0];self.assertFalse(w.review_case(pts,True,wrong,wrong,(True,0.),(True,0.))['scan_codes_exact'])
        pts[0]['actual_words']=[0,0,0,0];self.assertFalse(w.review_case(pts,False,wrong,wrong,(True,0.),(True,0.))['applied_admission'])

    def test_tail_keys_not_used_in_bound_but_all_nonfinite_detected(self):
        pt=lambda i,x:dict(row=i,actual_words=x);q=pt(0,[0x49a8,0x3c00,0,0]);hi=pt(w.L,[0,0,0x7bff,0]);live=pt(w.L-1,[0,0,0x5801,0]);codes,x=w.physical_oracle([q,hi,live]);self.assertEqual(x,(False,16400.));self.assertEqual(codes,[0x49a8,0x3c00,0x5801,0x7bff,0]);live['actual_words'][2]=0x5800;self.assertEqual(w.physical_oracle([q,hi,live])[1],(True,16384.));hi['actual_words'][2]=0xfc00;self.assertEqual(w.physical_oracle([q,hi,live])[1],(False,None))

    def test_only_complete_distinct_valid_and_invalid_witnesses_enable_measurement(self):
        rows={k:dict(method='acl',scan_codes_exact=True,injection_exact=True,ieee_admitted=True,ieee_bound=0.,applied_admission=True,legacy_accepts_forbidden=False,legacy_agrees_ieee=True) for k in w.CASES};rows['raw_q_snan'].update(ieee_admitted=False,applied_admission=False,legacy_accepts_forbidden=True,legacy_agrees_ieee=False);rows['edge_equal'].update(ieee_bound=16384.);rows['edge_over'].update(ieee_bound=16400.,ieee_admitted=False,applied_admission=False);rows['torch_raw_q_snan']=dict(rows['raw_q_snan'],method='torch_int16_view');self.assertTrue(w.decision(rows)['candidate_witnesses_qualified']);rows['live_k_neg_snan']['injection_exact']=False;self.assertFalse(w.decision(rows)['candidate_witnesses_qualified']);del rows['zero'];self.assertRaises(ValueError,w.decision,rows)

    def test_prior_rejected_not_used_as_a_fast_verdict(self):
        raw=(Path(__file__).parent/'ts58_c90_20261210.json').read_bytes();r=json.loads(raw);self.assertEqual(hashlib.sha256(raw).hexdigest(),w.C90);self.assertEqual(r['build']['object_sha256'],w.OBJ);self.assertEqual(r['build']['metadata_sha256'],w.META);self.assertFalse(r['completed']);self.assertNotIn('raw_q_snan',r['probes'])

if __name__=='__main__':unittest.main()
