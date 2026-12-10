"""Original R53 hardware receipt: keep the valid first update AND the refusal."""
import hashlib
import json
import struct
import unittest
from pathlib import Path
from . import c119_native_update as runner

HERE=Path(__file__).parent
C119='9e06eccea41ee48af582d5998c497046673650bc7e3e9e7a6b6ef786bb0b8925'
G119='cdf10edf4268a70a2270a3318d161d9ece420d11f64260a353c3c564a7a27129'

def original(k,h):
    raw=(HERE/f'ts58_{k}_20261210.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==h
    return json.loads(raw)

class GenuineUpdate(unittest.TestCase):
    def setUp(self):
        self.r=original('c119',C119);self.old=original('c112',runner.HIST['receipt'])
    def test_only_one_actual_model_return_and_step(self):
        r=self.r;o=self.old;self.assertFalse(r['completed'] or r['production_admitted'] or r['full_clip'] or r['cuda_compared']);self.assertEqual((r['actual_positive_model_returns'],r['sampler_updates'],r['completed_clips'],r['effective_generation_nfe']),(1,1,0,None));self.assertTrue(r['runtime']['process_math_modes_restored']);self.assertEqual(r['request_sha256'],o['request_sha256']);self.assertEqual(r['native_tables'],o['native_tables']);self.assertEqual(r['c112_original'],runner.HIST);self.assertEqual(r['c119_admission_sha256'],runner.PLAN_SHA)
        a,b=r['steps'];w=a['walk'];prior=o['walk'];self.assertEqual((a['index'],b['index'],a['next_step_index']),(0,1,1));self.assertEqual((w['raw_c79_launches'],w['tail_dense_calls'],w['tail_wide_mm'],w['int8_launches']),(45,5,141960,2600));self.assertEqual(len(w['layers']),50)
        for row,old in zip(w['layers'],prior['layers']):
            for key in ('index','input_sha256','output_sha256','all_rows_sha256','sample_sha256','reference_sha256','domain','tree','tiles','successful_int8_launches'):self.assertEqual(row[key],old[key]);
            self.assertTrue(row['vector']['passed'] and not row['vector']['violations'])
        self.assertEqual((w['video'],w['audio']),(prior['video'],prior['audio'])); clocks=struct.unpack('<3f',bytes.fromhex(a['next_native_clocks_f32le']));self.assertEqual(clocks[:2],(.001697838306427002,.006756722927093506));self.assertEqual(clocks[2],struct.unpack('<f',struct.pack('<f',.999))[0]);
        for ix,role in enumerate(('video','audio')):
            u=a['native_update'][role];expected=r['native_tables'][role];sig=struct.unpack('<51f',bytes.fromhex(expected['f32le']));self.assertEqual(u['delta'],sig[0]-sig[1]);self.assertEqual(u['words'],(1075200,11392)[ix]);self.assertEqual(u['changed'],(1075197,11392)[ix]);self.assertLessEqual(u['max_normalized'],1);self.assertEqual(u['max_abs'],(2**-21,2**-22)[ix]);self.assertTrue(a['next_targets'][ix]['finite']);self.assertNotEqual(a['next_targets'][ix]['sha256'],w[role]['sha256']);
        self.assertNotEqual(w['first_input_live_sha256'],b['walk']['first_input_live_sha256'])
    def test_second_call_stopped_before_any_rejected_output_was_consumed(self):
        r=self.r;z=r['steps'][1];w=z['walk'];self.assertEqual((r['phase'],r['error_type'],r['error']),('prefix','ValueError','layer-specific tree oracle failed'));self.assertEqual((w['raw_c79_launches'],w['tail_dense_calls'],len(w['layers'])),(38,0,38));self.assertNotIn('native_update',z);self.assertNotIn('next_targets',z);self.assertNotIn('video',w);self.assertNotIn('audio',w)
        prev=w['first_input_live_sha256'];self.assertEqual(prev,'480fb558b7c635b5844143d062c3fd3e539149331ea016076b246ff032f972b8');
        for i,q in enumerate(w['layers'][:37]):
            self.assertEqual((q['index'],q['input_sha256'],q['successful_int8_launches']),(i,prev,52));prev=q['output_sha256'];self.assertTrue(q['tree']['passed'] and q['vector']['passed'])
        q=w['layers'][-1];self.assertEqual((q['index'],q['input_sha256'],q['backend']),(37,prev,'sealed-C79'));self.assertEqual((q['tree']['passed'],q['tree']['violations'],q['tree']['words']),(False,1,3328));self.assertNotIn('output_sha256',q);self.assertNotIn('vector',q);self.assertTrue(q['domain']['certified']);self.assertEqual(q['domain']['cube_upper'],1595.7548672346936);self.assertLess(q['domain']['cube_upper'],q['domain']['limit'])

if __name__=='__main__':unittest.main()
