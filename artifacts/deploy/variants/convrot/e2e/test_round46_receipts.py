"""Original C76..C82 receipts: keep component gates separate from rollouts."""
import hashlib,json,unittest
from pathlib import Path
HERE=Path(__file__).parent

def load(key):return json.loads((HERE/f'ts58_{key}_20261210.json').read_bytes())

class Round46(unittest.TestCase):
    def test_attribution_is_not_input_output_qualification(self):
        r=load('c76');s=r['summary'];self.assertEqual(r['disposition'],'ATTRIBUTION_ONLY_NO_PROMOTION');self.assertEqual(s['strict_violations_per_anchor'],[7,3]+[0]*16);a=s['hypotheses'];self.assertEqual((a['output_half']['vs_strict_violations'],a['scores_half']['overlap_with_observed_failure_coordinates']),(0,10));self.assertEqual(a['online_half_center_exp']['fp16_agree_observed'],2280);self.assertEqual(a['online_half_center_exp']['mae_to_observed_on_failed'],0)
    def test_actual_decode_stops_at_original_absolute_gate(self):
        r=load('c77');self.assertTrue(r['model_weights_loaded'] and r['fenced_synthetic_replay_passed'] and r['private_pin_correction']['restored']);a=r['actual_first_attention'];m=a['raw_calls']['clean']['oracle_error'];self.assertEqual((a['source_qkv_shape'],a['valid_keys'],m['sampled_components']),([1,1797,32,64],1797,768));self.assertGreater(m['max_abs'],m['absolute_limit']);self.assertLess(m['max_row_relative_rmse'],m['relative_rmse_limit']);self.assertFalse(r['completed'] or r['full_clip'] or r['decoder_enrolled'])
    def test_refiner_attention_pass_does_not_overrule_projection(self):
        r=load('c78');self.assertFalse(r['completed']);self.assertEqual(r['error'],'upstream station drift before attention');self.assertEqual(set(r['passes']),{'first'});rr=r['passes']['first']['refiner'];base=load('c67');self.assertEqual(r['actual_hidden'],base['actual_hidden']);self.assertNotEqual(rr['stations']['condition_projection'],base['refiner']['stations']['condition_projection']);self.assertEqual(rr['stations']['qwen_rows_as_bf16'],base['refiner']['stations']['qwen_rows_as_bf16']);
        for leg in rr['candidate_attention'].values():
            self.assertTrue(leg['passed']);self.assertEqual(leg['oracles']['repeat_wrong_fp32_words'],0)
            for k,z in leg['legs'].items():
                self.assertEqual((z['vs_tree']['violations'],z['vs_vector']['violations'],z['live_words']),(0,0,5261312));self.assertEqual(z.get('live_word_diffs_vs_normal',0),0)
    def test_qualified_fused_attention_is_only_block_zero(self):
        r=load('c79');self.assertTrue(r['independent_oracle_passed'] and r['control_reproduced']);self.assertEqual(r['disposition'],'KEEP_PRIVATE_PRIMARY_FA_DIAGNOSTIC');self.assertEqual(r['artifact']['kernel_geometry'],[1,56,12992,128,64,112]);self.assertEqual(r['artifact']['object_sha256'],'75c505d4154c96153771fa581d6b93461fd2ee8d08fb9fece2b5939929cd06a1');self.assertEqual(r['artifact']['key_seq_limit'],12990)
        for name,case in r['cases'].items():
            z=case['candidate'];self.assertTrue(z['passed']);a=z['clean'];self.assertEqual((a['sample']['words'],a['sample']['violations'],a['all_live_words'],a['lse']['violations']),(3328,0,93112320,0));self.assertEqual(a['raw_live_o_sha256'],z['poison']['raw_live_o_sha256']);self.assertEqual(a['raw_live_o_sha256'],z['repeat']['raw_live_o_sha256'])
            if name.startswith('block0'):
                self.assertEqual(case['control']['clean']['sample']['violations'],10);timing=z['timing'];self.assertEqual(len(timing['samples_s']),3);self.assertEqual(timing['median_s'],sorted(timing['samples_s'])[1]);self.assertIn('excluding packing',timing['scope'])
            else:self.assertEqual(a['full_live_analytic_violations'],0)
    def test_immutable_banks_drift_even_without_poison(self):
        r=load('c81');self.assertTrue(r['unchanged_QKV']);self.assertFalse(r['completed'] or r['clean_repeat_pass'] or r['clean_to_poison_pass']);a=r['full_passes']['clean_repeat'];self.assertEqual((a['oracle']['violations'],a['output_words']['regions']['live']['different'],a['output_words']['regions']['live']['max_ulp']),(0,6010,1));self.assertTrue(all(z['denominator_words']['all_words_match'] for z in r['full_passes'].values()))
    def test_actual_decoder_reaches_half_floor_but_full_poison_fails(self):
        r=load('c83');a=r['actual_first_attention'];self.assertTrue(a['candidate_checks_complete']);self.assertFalse(a['sampled_attention_passed'] or r['completed'] or r['decoder_enrolled']);rows=a['candidate_runs'];self.assertEqual([rows[m]['full_live_half_word_differences_vs_clean'] for m in ('clean','poison_tail','restored')],[0,1,0]);
        for row in rows.values():
            for k in ('strict_c77_metrics','independent_tree_metrics'):
                z=row[k];self.assertTrue(z['passed']);self.assertEqual((z['sampled_components'],z['abs_violations'],z['nearest_half_floor_above_cap']),(768,0,0));self.assertLessEqual(z['max_abs'],0.001953125)
    def test_projection_does_not_require_the_historical_output_as_truth(self):
        r=load('c84');self.assertEqual(r['disposition'],'PASS_SAMPLED_PROJECTION_ONLY');self.assertEqual((r['compared_bf16_words'],r['candidate_repeat_different_bf16_words'],r['old_new_different_bf16_words']),(3945984,0,820));self.assertEqual(r['legs']['candidate']['output'],r['legs']['repeat']['output']);self.assertEqual(r['actual_hidden']['words_sha256'],load('c78')['actual_hidden']['words_sha256']);self.assertTrue(all(len(r['legs'][s]['anchors'])==37 and all(a['passed'] and a['nearest_unambiguous'] and a['word_match'] for a in r['legs'][s]['anchors']) for s in ('candidate','repeat')))
    def test_partial_short_stack_not_a_qualification(self):
        r=load('c82');self.assertEqual(r['phase'],'clean_and_poison/block32');self.assertEqual(r['error'],'tree and independent stock FP32 row reference differ');self.assertEqual(set(r['walks']),{'clean_and_poison'});layers=r['walks']['clean_and_poison']['layers'];self.assertEqual([z['i'] for z in layers],list(range(32)));self.assertTrue(all(z['poison_difference_words']==0 and z['vs_tree']['violations']==z['vs_stock']['violations']==0 for z in layers));self.assertFalse(r['completed'])

if __name__=='__main__':unittest.main()
