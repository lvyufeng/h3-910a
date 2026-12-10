"""Check hardware ledgers against independent arithmetic, without target access."""
import hashlib
import json
import unittest
from pathlib import Path
from statistics import median

E = Path(__file__).resolve().parent

def load(case):
    return json.loads((E / f'ts58_{case}_20261210.json').read_bytes())

def digest(case):
    return hashlib.sha256((E / f'ts58_{case}_20261210.json').read_bytes()).hexdigest()


class Round44(unittest.TestCase):
    def test_full_length_wall_attribution(self):
        run = load('c57')
        self.assertTrue(run['completed']); self.assertEqual(run['phase'], 'complete_warm_block0_only')
        gold = load('c55')['admission']['dense']['output_words']
        calls = run['legs']['instrumented']['calls']; self.assertEqual(len(calls), 3)
        for leg in run['legs'].values():
            self.assertTrue(all(row['output_words'] == gold for row in leg['calls']))
        for row in calls:
            last = 0; by_op = {}; n_calls = {}
            for op,rows,start,span,pre_sync in row['intervals']:
                self.assertGreaterEqual(start-pre_sync, last); self.assertGreater(span, 0)
                last = start+span; by_op[op] = by_op.get(op, 0)+span; n_calls[op]=n_calls.get(op,0)+1
            self.assertEqual(by_op,row['named_ns']); self.assertLessEqual(last,row['block_wall_ns'])
            self.assertEqual(n_calls,dict(qkv=13, out=13, fc1=13, fc2=13, global_fa=1))
            self.assertEqual(sum(by_op.values())+row['unattributed_remainder_ns'],row['block_wall_ns'])
            self.assertEqual(max(by_op,key=by_op.get),'global_fa')
        representative = calls[run['summary']['representative_instrumented_call']]
        self.assertEqual(representative['block_wall_ns'], median(x['block_wall_ns'] for x in calls))

    def test_rejected_physical_plan_never_qualified_for_timing(self):
        r=load('c60'); self.assertFalse(r['completed']); self.assertNotIn('legs',r)
        b=r['candidate_build']; self.assertEqual(tuple(b[k] for k in ('effective_Br','effective_Bc','effective_Tr','effective_Tc')),(128,224,105,60))
        self.assertEqual(r['mismatched_proofs'],['candidate/clean','candidate/poison'])
        d=r['admission'];self.assertEqual(d['baseline']['clean']['raw_fa']['all_words'],56*12992*128)
        for phase in ('baseline','restored'):
            for tag in ('clean','poison'):
                self.assertTrue(d[phase][tag]['passed']); self.assertEqual(d[phase][tag]['raw_fa'],d['baseline']['clean']['raw_fa'])
        cand=d['candidate']['clean'];self.assertEqual(cand['raw_fa'],d['candidate']['poison']['raw_fa']);self.assertFalse(cand['passed']);self.assertEqual(cand['raw_fa']['live_differences'],13289071);self.assertEqual(cand['raw_fa']['original_pad_differences'],2*56*128)
        self.assertNotEqual(cand['block_output']['live_sha256'],d['baseline']['clean']['block_output']['live_sha256'])

    def test_decoder_uniform_returns_zero_words_not_merely_repeatable(self):
        r=load('c58');self.assertFalse(r['completed'] or r['decoder_checked'] or r['artifact_ready_for_decoder_diagnostic']);self.assertIsNone(r['fa_kernel_pins']);self.assertEqual(set(r['cases']),{'uniform'});u=r['cases']['uniform'];n=32*1797*64;self.assertEqual(n,u['checked_live_words']);self.assertEqual(u['live_sha256'],hashlib.sha256(bytes(2*n)).hexdigest());self.assertGreater(u['max_abs_error'],u['tolerance_abs']);self.assertEqual((u['observed_min'],u['observed_max']),(0,0))

    def test_causal_fault_is_at_masked_scores_not_input_or_raw_gemm(self):
        r=load('c61');self.assertEqual(digest('c59'),r['c59_receipt_sha256']);self.assertTrue(r['completed'] and r['candidate_passed']);self.assertFalse(r['weights_read']);self.assertEqual(r['earliest_observed_failed_station'],'masked_score')
        for k in ('mask_bits','original_slice_vs_oracle'):self.assertEqual(r[k]['mismatches'],0)
        for group in r['station_samples']['by_head']:
            self.assertEqual(group['scores_nonzero'],0);self.assertEqual(group['wrong_neg_inf_or_zero'],sum(range(1,33)));self.assertEqual(group['probability_nonfinite'],32*32);self.assertEqual(group['masked_scores'][0][0],'nan');self.assertEqual(group['masked_scores'][0][-1],'-inf')
        for mode in ('True','False'):
            self.assertEqual(r['candidate_uniform'][mode]['all_half_words']['mismatches'],0);self.assertEqual(r['nonuniform'][mode]['output']['mismatches'],0);self.assertEqual(r['nonuniform'][mode]['illegal_masked_nonzero'],0);self.assertLessEqual(r['nonuniform'][mode]['fp32_probability_max_abs_error'],4e-7)
        self.assertTrue(r['poison_prefix_exact'] and r['poison_suffix_changed'])

    def test_real_vision_tower_pass_is_not_a_text_encoder_pass(self):
        r=load('c62'); a=r['wide_attention']; self.assertEqual(a['c61_receipt_sha256'],digest('c61')); self.assertTrue(a['restored'] and r['payloads_verified']); self.assertEqual((a['vision_done'],a['text_done'],r['loader_sources']),(54,0,902)); self.assertEqual(r['blocks_completed'],{'vision':list(range(27)),'text':[]});self.assertIn('forward:513',r['callback_location'][-1]);self.assertFalse(r['completed'] or r['hidden_states_available'] or r['full_clip'])

    def test_actual_hidden_passed_to_both_real_refiner_blocks(self):
        r=load('c67'); self.assertTrue(r['completed'] and r['hidden_states_available']); self.assertEqual(r['prior_receipts_sha256'][-1],digest('c62')); self.assertEqual(r['blocks_entered'],r['blocks_completed']); self.assertEqual(r['blocks_completed'],{'vision':list(range(27)),'text':list(range(50))});self.assertEqual((r['wide_attention']['vision_done'],r['wide_attention']['text_done'],r['rope']['elementwise_calls']),(54,50,1));h=r['actual_hidden'];q=r['refiner'];self.assertEqual(h['shape'],[734,5120]);self.assertEqual(h['words_sha256'],q['input_rows_sha256']);self.assertEqual(q['stations']['refined']['shape'],[734,5376]);self.assertEqual((len(q['tensors']),len(q['linear_gates'])),(19,9));self.assertTrue(q['completed'] and all(z['poisoned_tail_exact'] for z in q['attention_gates'].values()));self.assertFalse(h['dtype_matches_stock_return'] or r['cuda_compared'] or r['full_clip'])

    def test_full_length_attention_self_hash_is_not_an_oracle(self):
        r=load('c65');self.assertTrue(r['completed'] and r['C55_self_hash_match']);self.assertFalse(r['oracle_passed']);self.assertEqual(r['disposition'],'REJECT_FOR_PROMOTION');self.assertEqual(r['valid_keys'],12990);self.assertEqual(len(r['anchors']),12)
        for name,q in r['cases'].items():
            self.assertEqual(q['poison_differences'],{'fenced':0,'published':0});self.assertEqual(q['ordering_differences_clean'],0);self.assertFalse(q['passed']);self.assertEqual(q['published_clean']['sample_fp16_sha256'],q['fenced_clean']['sample_fp16_sha256']);self.assertEqual(q['published_clean']['words'],12*128)
            if name=='block0_real_projection_fixture':self.assertEqual(q['published_clean']['violations'],647);self.assertGreater(q['published_clean']['max_abs'],6673)
            else:self.assertTrue(q['strict_matches_analytic']);self.assertLess(q['independent_formula_max_abs'],7e-6);self.assertEqual(q['published_clean']['violations'],640)

if __name__=='__main__': unittest.main()
