"""Check original R47 measurements; never fabricate a timing or grant rollout."""
import json
from hashlib import sha256
from pathlib import Path
import unittest
from . import c85_compensated_short as short, c86_qualified_block as block, c89_primary_join as primary

HERE=Path(__file__).parent

def original(case,pin):
    blob=(HERE/('ts58_'+case+'_20261210.json')).read_bytes()
    if sha256(blob).hexdigest()!=pin:raise ValueError('archived device receipt digest')
    return json.loads(blob)

class Round47(unittest.TestCase):
    def test_short_is_a_real_complete_walk_not_an_upgraded_c82_prefix(self):
        manifest=(HERE/'c89-admission.json').read_bytes();pins=primary.review_admission(manifest,'c5746747fb99dec4418fbb621e3bf191c4098639e217339dbb5215f807ad7753')
        blob=(HERE/'ts58_c85_20261210.json').read_bytes();r=json.loads(blob);summary=short.for_successor(blob,pins['c85_receipt']);self.assertEqual((len(summary['layer_live_sha256']),summary['legacy_split_components_total'],r['actual_int8_launches'],r['final_bf16_different_words']),(50,11,400,0));self.assertEqual(r['total_validation_d2h_bytes'],645379200)
        for w in r['walks'].values():
            self.assertEqual(w['layers'][32]['certificate']['legacy_violations'],2);self.assertEqual(w['h2d_bytes'],15494369280);self.assertEqual(w['transient_fills'],[0]*10+[1]*40)
        self.assertFalse(r['full_clip'] or r['production_admitted'])
    def test_resident_block_same_call_budget_and_complete_dispatches(self):
        r=original('c86','ba0c883a12a4528ef632d15bbcad6e0fe8c6758dee1997a0e3652c2310b752e4');self.assertTrue(r['completed'] and r['bindings_restored']);self.assertEqual((r['total_fa_calls'],r['rejected_outputs_consumed'],r['raw_int8_calls_including_initial_capture']),(16,0,221));self.assertEqual(r['actual_generation_nfe'],0)
        z=r['qualified_block'];self.assertEqual(z['summary'],block.summary(z['samples'],block=True));gold=z['warmup'];
        for s in z['samples']:
            t=s['timing'];self.assertEqual(s['successful_int8_launches'],52);self.assertEqual(s['fa_launches'],1);self.assertEqual((s['block_live_sha256'],s['block_all_sha256']),(gold['block_live_sha256'],gold['block_all_sha256']));self.assertEqual(t['block_ns'],t['wrapper_ns']+t['rest_of_block_ns']);self.assertEqual(t['wrapper_ns'],sum(t[k] for k in ('domain_and_scale_ns','nd_to_nz_and_init_ns','raw_launch_and_fences_ns','nz_to_nd_and_fence_ns')))
        a,b,c=(r['wrapper_aba'][l] for l in block.LABEL);self.assertLess(b['summary']['median_s'],min(a['summary']['median_s'],c['summary']['median_s']));self.assertFalse(r['full_clip'] or r['cuda_compared'])
    def test_primary_stop_is_a_bound_refusal_not_a_46th_success(self):
        r=original('c89','d94e88993a0bb6e7e55b6328424c4b56b4052843171248d11000d38d2ae3b6bf');w=r['walks']['first'];z=w['layers'];self.assertEqual(r['error'],'outside C79 verified pre-centering domain');self.assertFalse(r['completed']);self.assertEqual((w['fa_launches'],r['actual_full_returns'],r['generation_nfe']),(45,0,0));self.assertEqual([a['index'] for a in z],list(range(46)));self.assertTrue(all(a['oracle']['passed'] and a['oracle']['words']==3328 and a['successful_int8_launches']==52 for a in z[:45]));self.assertEqual(set(z[-1]),{'index','input_sha256'})
    def test_guard_build_is_not_a_performance_measurement(self):
        r=original('c90','0d007258507e70d5a39477e1238d80f8fd413fca25cbea77362713a09e88cb26');self.assertFalse(r['completed']);self.assertEqual((r['phase'],r['error']),('exceptional_hardware_probes','exceptional admission mismatch raw_q_snan'));self.assertEqual(set(r['probes']),{'all_zero','negative_zero','pad_max_finite','valid_subnormal'});self.assertEqual(r['build']['text_bytes'],1628);self.assertNotIn('block_result',r)
    def test_failed_entry_reports_original_trace_not_an_invented_model_receipt(self):
        b=(HERE/'ts58_c91_native_20261210.log').read_bytes();self.assertEqual(sha256(b).hexdigest(),'4d673678ccb10342bfcb9bedb3093514d3acc7defaa2cf65b17417bb551fc92c');self.assertIn(b"NameError: name 'gate' is not defined",b);self.assertFalse((HERE/'ts58_c91_20261210.json').exists())
    def test_fast_guard_qualifies_on_raw_bits_and_full_block(self):
        r=original('c93','307c5b1bf6b759ea5d44aa1bc269d8866c34f53e2f604f9e90dce2b323cb801d');self.assertEqual(r['disposition'],'KEEP_PRIVATE_GUARD');self.assertTrue(r['completed'] and r['process_math_modes_restored'] and r['restored_original_on_finite_fixture']);self.assertEqual((r['fa_launches'],r['int8_launches'],r['guard_launches']),(24,637,25));self.assertFalse(r['built_new_object'] or r['full_clip'] or r['production_admitted']);v=r['witness_verdict'];self.assertTrue(v['candidate_witnesses_qualified']);self.assertEqual((v['cases'],v['direct_injections'],v['scan_mismatches'],v['injection_mismatches']),(16,15,[],[]));self.assertEqual(set(v['legacy_accepted_invalid']),{'torch_raw_q_snan','raw_q_snan','raw_q_negative_qnan','raw_q_inf'});self.assertTrue(all(not r['witnesses'][k]['fast_guard_admitted'] for k in v['legacy_accepted_invalid']));self.assertEqual(r['witnesses']['raw_q_snan']['points'][0]['actual_words'][:2],[31745,28073]);self.assertEqual(r['real_guard_proof']['dot_bound'],1825.4765625)
        first=original('c86','ba0c883a12a4528ef632d15bbcad6e0fe8c6758dee1997a0e3652c2310b752e4')['qualified_block']['warmup'];gold=[first['block_live_sha256'],first['block_all_sha256']]
        for fam in ('block','wrapper'):
            med=[r[fam+'_aba'][k]['summary']['median_s'] for k in ('original','fast','restored')];self.assertEqual(med,r[fam+'_result']['medians_s']);self.assertLess(med[1],min(med[0],med[2]));
        for leg in r['block_aba'].values():
            self.assertEqual(leg['summary'],block.summary(leg['samples'],block=True));self.assertTrue(all(z['output_words']==gold and z['confirmed_int8_calls']==52 for z in [leg['warmup'],*leg['samples']]))
    def test_eight_fixed_projections_and_real_final_rows_repeat(self):
        r=original('c94','eb545846d93186afb9280038ed3f900df8789dc2700d3b04b064b16104c4aab3');self.assertTrue(r['completed'] and r['c91_verified'] and r['joined_checks_passed'] and r['runtime']['process_math_modes_restored']);self.assertFalse(r['production_admitted'] or r['cuda_compared'] or r['full_clip']);self.assertEqual(r['disposition'],'PASS_TWO_PASSES_SAMPLED_CONDITIONING_ONLY');first,again=r['passes']['first'],r['passes']['repeat'];self.assertEqual(first['stations'],again['stations']);self.assertEqual((again['final_words_compared'],again['all_final_bf16_word_differences']),(3945984,0));sites=r['c91_sites'];self.assertEqual(len(sites),8);self.assertTrue(all(len(a)==2 and all(x['passed'] and x['checked']==24 for x in a) and a[1]['repeat_different_words']==0 and a[0]['all_output_words_sha256']==a[1]['all_output_words_sha256'] for a in sites.values()));self.assertEqual(sum(v[1]['repeat_compared_words'] for v in sites.values()),89442304)
    def test_true_conditioning_repeat_rejects_same_input_layer_projection(self):
        r=original('c87','b35e1208b0a7e210b3e4449c731148c873f9c86d238ccdad9748d575e373ee46');self.assertEqual(r['phase'],'joined_repeat');z=r['passes']['repeat']['linear_io'];self.assertTrue(z['condition_proj']['same_input_as_first'] and z['condition_proj']['same_output_as_first']);self.assertTrue(z['token_refiner.blocks.0.attn.qkv_proj']['changed_output_with_identical_input']);self.assertEqual(set(z),{'condition_proj','token_refiner.blocks.0.attn.qkv_proj'}); self.assertFalse(r['completed'] or r['full_clip'] or r['production_admitted']);self.assertEqual(len(r['passes']['first']['linear_gates']),9)

if __name__=='__main__':unittest.main()
