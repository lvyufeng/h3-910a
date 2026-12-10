"""Verify the original card receipts; never synthesize a request result."""
import hashlib
import json
from pathlib import Path
import struct
import unittest
from . import c112_local_first_forward as c112

HERE=Path(__file__).parent

def original(key, digest):
    b=(HERE/f'ts58_{key}_20261210.json').read_bytes()
    if hashlib.sha256(b).hexdigest()!=digest:raise ValueError('original receipt changed')
    return json.loads(b)

class Round52(unittest.TestCase):
    def test_real_conditioned_forward_not_an_update_or_clip(self):
        z=original('c112','b12fe3087b62164b2399699a2903c5bf2a67b31a7acef157910fff104d6ebdc0');setup=original('c110',c112.PINS['c110'])['setup'];w=z['walk']
        self.assertEqual(c112.validate_request(z['request']),z['request_sha256']);self.assertEqual(z['request_sha256'],'868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1');self.assertEqual(z['phase'],'returned_one_local_positive_no_update');self.assertTrue(z['completed'] and z['runtime']['process_math_modes_restored']);self.assertEqual((z['actual_positive_model_returns'],z['sampler_updates'],z['completed_clips']),(1,0,0));self.assertFalse(z['stock_tp_pipeline'] or z['full_clip'] or z['cuda_compared'] or z['production_admitted']);self.assertNotEqual(z['host_setup_origin_request'],z['request_sha256'])
        self.assertEqual(z['live_noise'],setup['noise']);self.assertEqual(z['native_tables'],setup['tables']);self.assertEqual(z['historical_receipts'],c112.PINS);self.assertEqual(z['anchor_rows'],700);self.assertEqual(z['prompt_word_boundary'],c112.RAW);self.assertEqual(z['augmented_anchor_sha256'],'e52e1b5fbd5cf73f942917b2c728a130f17a8402a1a7b5ecafb88aac6c19d0a1')
        self.assertEqual(tuple(z['role_names']),c112.native.CLOCK_ARGS);self.assertEqual(struct.unpack('<4d',bytes.fromhex(z['model_role_f64le'])),(0.,0.,.999,1.));self.assertEqual(struct.unpack('<2f',bytes.fromhex(z['unique_f32le'])),(0.,struct.unpack('<f',struct.pack('<f',.999))[0]));self.assertEqual((len(w['layers']),w['raw_c79_launches'],w['tail_dense_calls'],w['tail_wide_mm'],w['int8_launches']),(50,45,5,141960,2600));self.assertEqual(w['peak_reserved'],9349103616)
        last=w['first_input_live_sha256']
        for i,r in enumerate(w['layers']):
            self.assertEqual((r['index'],r['input_sha256'],r['successful_int8_launches']),(i,last,52));self.assertTrue(r['domain']['certified'] and r['domain']['cube_upper']<=16384);self.assertEqual(set(r['tiles'].values()),{13});last=r['output_sha256']
            for k in ('tree','vector'):self.assertTrue(r[k]['passed']);self.assertEqual((r[k]['words'],r[k]['violations']),(3328,0))
        self.assertEqual(last,w['last_live_sha256']);self.assertEqual((w['video']['shape'],w['audio']['shape']),([11200,96],[356,32]));self.assertEqual((w['video']['sha256'],w['audio']['sha256']),('11ccee8f71bafdbf48acbb56c166e21f40f3dd95b6259156588efb898a15e404','c7aec4cceb07e8878b84db577b2a1971d2c4ea4e8405c16a172b5566b21579bd'));self.assertTrue(all(w[k]['finite'] and w[k]['dtype']=='FP32' for k in ('video','audio')))

if __name__=='__main__':unittest.main()
