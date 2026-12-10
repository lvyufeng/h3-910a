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
    def test_true_conditioning_repeat_rejects_same_input_layer_projection(self):
        r=original('c87','b35e1208b0a7e210b3e4449c731148c873f9c86d238ccdad9748d575e373ee46');self.assertEqual(r['phase'],'joined_repeat');z=r['passes']['repeat']['linear_io'];self.assertTrue(z['condition_proj']['same_input_as_first'] and z['condition_proj']['same_output_as_first']);self.assertTrue(z['token_refiner.blocks.0.attn.qkv_proj']['changed_output_with_identical_input']);self.assertEqual(set(z),{'condition_proj','token_refiner.blocks.0.attn.qkv_proj'}); self.assertFalse(r['completed'] or r['full_clip'] or r['production_admitted']);self.assertEqual(len(r['passes']['first']['linear_gates']),9)

if __name__=='__main__':unittest.main()
