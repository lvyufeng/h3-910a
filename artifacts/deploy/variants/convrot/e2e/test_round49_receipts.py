"""Original round 49 receipts, plus tamper and partial-return regression."""
import copy
import json
from pathlib import Path
import unittest
from . import round49_evidence as ev

HERE=Path(__file__).parent
C100='cd5aff5c661ca312a422f7373b36773b128af9aaa910d8c632aad3efbb1dea7d'
C92='33c679193b02b633ccedf760997a666e29dcacf45f6d1000fd89af98d4cd4140'

def load(case, digest):
    return ev.original((HERE/f'ts58_{case}_20261210.json').read_bytes(), digest)

class Round49(unittest.TestCase):
    def test_original_tail_repeats_and_no_generation(self):
        r=load('c100',C100);summary=ev.summarize_tail(r,load('c92',C92))
        for role,obs in summary.items():
            with self.subTest(role=role):
                self.assertEqual((obs['complete_blocks'],obs['verified_integer_launches'],obs['both_heads']), (50,2600,True))
                self.assertEqual([(v['anchor_index'],v['channel']) for v in obs['repaired_coordinates']],[(6,117),(23,107)])
                self.assertEqual(r['walks'][role]['video']['shape'],[11200,96]);self.assertEqual(r['walks'][role]['audio']['shape'],[356,32])
                self.assertEqual(r['walks'][role]['dense_tail_wide_mm_calls'],141960)
        self.assertEqual(r['generation_nfe'],0)

    def test_missing_independent_reference_and_changed_word_hash_rejected(self):
        orig=load('c100',C100);neg=load('c92',C92)
        for field in ('ref','tail','prefix','h2d','scope'):
            with self.subTest(field=field):
                r=copy.deepcopy(orig);repeat=r['walks']['repeat'];z=repeat['layers'][-1]
                if field=='ref':z['second_oracle']['passed']=False
                elif field=='tail':z['full_attention_all_words_sha256']='different'
                elif field=='prefix':repeat['layers'][17]['sample_sha256']='different'
                elif field=='h2d':repeat['h2d_bytes']-=1
                else:r['generation_nfe']=1
                with self.assertRaises(ValueError):ev.summarize_tail(r,neg)

    def test_real_pair_requires_four_encodes_and_all_trace_boundaries(self):
        r=load('c102','ff512403e20b00502f657f1993d8aeaa5202cb31709fa7c0c7026adf80ef38b9')
        self.assertTrue(r['completed']);out=ev.summarize_pair(r)
        self.assertEqual(out['repeat_different_fp32_words'],{'first':0,'last':0})
        self.assertEqual(set(out['trace_counts'].values()),{279})
        self.assertEqual(r['published_pair_sha256'],'8e23bca8258e78a3c1788f0e6bf1514f699b6d0f3e18594691caf326f7ecff9f')
        r['trace_drift']['first']['different_outputs']=1
        with self.assertRaises(ValueError):ev.summarize_pair(r)

    def test_compiler_rejection_is_not_a_kernel_and_audio_failure_is_not_a_decode(self):
        d=json.loads((HERE/'ts58_c105_build_rejection_20261210.json').read_bytes());self.assertTrue(d['attempt_marker_present']);self.assertFalse(d['worker_receipt_present'] or d['object_in_private_build_cache'] or d['candidate_speed_measured']);self.assertEqual(d['compiler_error'],'src0 and dst tensor should be the same step')
        r=load('c106','9870130fdd4fb8dcb879e9d497f752b22279b7232f20f69656efdef3a1fd88ce');self.assertEqual(r['verified_audio_objects'],13);self.assertFalse(r['completed'] or r['weight_loaded']);self.assertTrue(r['runtime']['process_math_modes_restored']);self.assertIn('Conv2D',r['native_controls']['conv1d']['groups1_activation']['error']);self.assertNotIn('original_pcm',r)

    def test_partial_pass_is_not_two_full_passes(self):
        r=load('c100',C100);del r['walks']['repeat'];neg=load('c92',C92)
        with self.assertRaises(ValueError):ev.summarize_tail(r,neg)
        r.update(completed=False,actual_full_returns=1);self.assertEqual(set(ev.summarize_tail(r,neg)),{'first'})

if __name__=='__main__':unittest.main()
