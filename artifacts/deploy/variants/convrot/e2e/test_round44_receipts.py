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

if __name__=='__main__': unittest.main()
