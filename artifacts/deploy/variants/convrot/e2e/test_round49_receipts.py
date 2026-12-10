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

    def test_partial_pass_is_not_two_full_passes(self):
        r=load('c100',C100);del r['walks']['repeat'];neg=load('c92',C92)
        with self.assertRaises(ValueError):ev.summarize_tail(r,neg)
        r.update(completed=False,actual_full_returns=1);self.assertEqual(set(ev.summarize_tail(r,neg)),{'first'})

if __name__=='__main__':unittest.main()
