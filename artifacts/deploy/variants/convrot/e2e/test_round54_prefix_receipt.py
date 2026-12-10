"""Independent reads of the physical C121 restricted two-update run. No model invocation."""
import hashlib
import json
from pathlib import Path
import struct
import unittest
from . import c121_request_fused_steps as m

HERE = Path(__file__).parent
SHA = 'dab4b857c3ab4b51d42bf10ad5a92441b1c9c2ceb62fcbe7086127bed19ea44b'
GATE = '49dd0a0c13023056621d04796140c4b7f7faf0e66d713b8c7272bccf0cc93cd1'
HEADS = ('6965356006825b3b12225f9cc6bdbe08ef42b36005d968c264f2f33116cb3059',
         '4bc04017f07e700bf472dba1186f3a27563970737169b5fd1fe5aa002949180a')
TARGETS = ('c0d5f3ce88f5b406197fd85bb02d4462c7bb90dc1a1acb1c2cc3eb367ec982e0',
           'e6f40453a3dfab1c8f4f14ccbbab39e6c5899b630b266acc959848f570f39b6c')

class MeasuredPrefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw=(HERE/'ts58_c121_20261210.json').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=SHA: raise AssertionError('not the original C121 bytes')
        cls.r=json.loads(raw);cls.neg=m.check_failure((HERE/'ts58_c119_20261210.json').read_bytes())

    def test_real_request_replay_and_chain(self):
        r,old=self.r,self.neg
        self.assertTrue(r['completed'] and r['runtime']['process_math_modes_restored']);self.assertFalse(r['production_admitted'] or r['full_clip'] or r['cuda_compared']);self.assertIsNone(r['generation_nfe']);self.assertEqual((r['actual_positive_model_returns'],r['sampler_updates'],r['completed_clips']),(2,2,0));self.assertEqual(r['prior_c119'],m.FAIL);self.assertEqual(r['request_sha256'],m.old.REQUEST)
        for k in ('augmented_anchor_sha256','native_tables','live_noise','position_fp32_sha256'):self.assertEqual(r[k],old[k])
        a,b=r['steps']; oa,ob=old['steps']; self.assertEqual(a['next_targets'],oa['next_targets']);self.assertEqual(a['native_update'],oa['native_update'])
        for cur,orig in ((a['walk']['layers'],oa['walk']['layers']), (b['walk']['layers'][:37],ob['walk']['layers'][:37])):
            for x,y in zip(cur,orig,strict=True):
                for k in ('index','input_sha256','output_sha256','all_rows_sha256','sample_sha256','reference_sha256','tree','domain'):self.assertEqual(x[k],y[k]);
                self.assertTrue(x['vector']['passed'] and y['vector']['passed'])
        for step in (a,b):
            w=step['walk'];prev=w['first_input_live_sha256'];self.assertEqual(len(w['layers']),50)
            for i,x in enumerate(w['layers']):
                self.assertEqual((x['index'],x['input_sha256'],x['successful_int8_launches']),(i,prev,52));self.assertEqual(x['tiles'],{'fc1':13,'fc2':13,'out':13,'qkv':13});self.assertNotEqual(prev,x['output_sha256']);prev=x['output_sha256']
                self.assertTrue(x['domain']['certified'] and x['domain']['cube_upper']<=16384 and all(x[k]['passed'] and x[k]['words']==3328 and x[k]['violations']==0 for k in ('tree','vector')))
            self.assertEqual(w['int8_launches'],2600)
        self.assertEqual((a['walk']['video'],a['walk']['audio']),(oa['walk']['video'],oa['walk']['audio']));self.assertEqual(b['walk']['first_input_live_sha256'],ob['walk']['first_input_live_sha256']);self.assertEqual(b['walk']['h2d_streamed'],15494369280)

    def test_exact_rejected_coordinate_is_not_the_maximum_error(self):
        w=self.r['steps'][1]['walk'];rows=w['layers'];at=rows[37];self.assertEqual(at['input_sha256'],m.INGRESS);neg=at['never_propagated_c79'];self.assertEqual(neg['input_sha256'],m.INGRESS);self.assertEqual((w['raw_c79_consumed'],w['raw_c79_quarantined'],w['raw_c109_consumed'],w['raw_c109_poison']),(37,1,13,13))
        for name in ('tree','vector'):
            [v]=neg['components'][name];metrics=neg['scores'][name];self.assertEqual((v['head'],v['query'],v['channel'],v['anchor']),(47,1790,77,7));self.assertEqual((metrics['words'],metrics['violations'],metrics['passed']),(3328,1,False));self.assertNotEqual((metrics['worst_anchor_index'],metrics['worst_channel']),(v['anchor'],v['channel']));self.assertEqual(v['signed_error'],v['actual']-v['reference']);self.assertEqual(v['candidate_signed_error'],v['candidate']-v['reference']);self.assertEqual(v['limit'],.002+.005*abs(v['reference']));self.assertLess(v['limit'],abs(v['signed_error']));self.assertLess(abs(v['candidate_signed_error']),v['limit'])
        for x in rows[37:]:
            self.assertEqual(x['backend'],'sealed-C109-dual-limb');self.assertEqual((x['all_o_sha256'],x['all_lse_sha256']),(x['poison_o_sha256'],x['poison_lse_sha256']));self.assertTrue(x['lse']['all_finite'] and x['lse']['violations']==0)

    def test_second_update_and_clocks_not_full_nfe(self):
        r=self.r;step=r['steps'][1];w=step['walk'];self.assertEqual(step['next_step_index'],2);self.assertEqual(tuple(w[k]['sha256'] for k in ('video','audio')),HEADS);self.assertEqual(tuple(x['sha256'] for x in step['next_targets']),TARGETS)
        times=struct.unpack('<3f',bytes.fromhex(step['next_native_clocks_f32le']))
        for i,k in enumerate(('video','audio')):
            z=step['native_update'][k];sig=struct.unpack('<51f',bytes.fromhex(r['native_tables'][k]['f32le']));self.assertEqual(z['delta'],sig[1]-sig[2]);self.assertEqual((z['words'],z['changed']),((1075200,1075193),(11392,11392))[i]);self.assertEqual(times[i],1-sig[2]);self.assertEqual(z['max_abs'],2**-21);self.assertLess(z['max_normalized'],1.)
        self.assertEqual(times[2],struct.unpack('<f',struct.pack('<f',.999))[0]);self.assertGreater(r['wall_s'],r['producer_s']+sum(x['audited_evaluation_s']+x['audited_update_repack_s'] for x in r['steps']))

if __name__=='__main__':unittest.main()
