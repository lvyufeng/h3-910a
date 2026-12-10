"""Keep measured R48 outcomes bound to their original scopes and bytes."""
import hashlib,json,unittest
from pathlib import Path
HERE=Path(__file__).parent

def doc(case,pin):
    raw=(HERE/f'ts58_{case}_20261210.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=pin:raise ValueError('wrong original receipt')
    return json.loads(raw)

class Round48(unittest.TestCase):
    def test_bound_pass_does_not_qualify_bad_output(self):
        from . import c97_warm_dit
        r=doc('c92','33c679193b02b633ccedf760997a666e29dcacf45f6d1000fd89af98d4cd4140');w=r['walks']['first'];rows=w['layers'];self.assertEqual((len(rows),w['fa_launches'],r['actual_full_returns'],r['generation_nfe']),(46,45,0,0));self.assertTrue(all(a['oracle']['passed'] for a in rows[:-1]));a=rows[-1];self.assertEqual(a['index'],45);self.assertTrue(a['domain']['certified']);self.assertEqual((a['domain']['examined_heads'],a['domain']['extra_extrema_d2h_bytes'],a['domain']['legacy_global'],a['domain']['limit']),(56,57344,75777.,16384));self.assertLess(a['domain']['cube_upper'],1373);self.assertEqual((a['fa_launches'],a['oracle']['violations'],a['oracle']['words'],a['oracle']['nonfinite']),(1,2,3328,0));self.assertFalse(a['oracle']['passed'] or r['completed']);self.assertNotIn('output_sha256',a)
        with self.assertRaises(ValueError):c97_warm_dit.check_c92(r)
    def test_decoder_split_is_a_component_not_an_av_return(self):
        r=doc('c95','e5f7a7c89f0136095061e91674f742c6341c1b1b89be69248c91656340d38ab5');s=r['actual_first_attention'];self.assertTrue(r['completed'] and r['decode_stopped_before_attention_return'] and r['original_hook_restored'] and r['prefix_restored_to_cpu']);self.assertFalse(r['decoder_enrolled'] or r['full_clip'] or r['denoiser_forwards']);self.assertEqual((s['checked_live_half_words'],s['checked_live_lse_words']),(3680256,57504));self.assertEqual(set(s['legs']),{'clean','clean_duplicate','poison_tail','restored'});self.assertGreater(s['same_worker_original_fenced_clean']['original_strict_metrics']['max_abs'],2**-9)
        for row in s['legs'].values():
            self.assertTrue(row['passed']);self.assertEqual((row['full_live_half_word_differences_vs_clean'],row['full_live_lse_word_differences_vs_clean'],row['qk_cube_calls'],row['pv_cube_calls']),(0,0,256,2048))
            for k in ('strict_c77_metrics','independent_tree_metrics'):
                self.assertEqual(row[k]['sampled_components'],768);self.assertLessEqual(row[k]['max_abs'],2**-9)
        witness=r['candidate_synthetic']['c88_reachable_d64'];self.assertGreater(witness['single_half_p_abs'],2**-9);self.assertTrue(witness['split_reaches_first_component_grid_floor'])
    def test_decoder_speed_is_a_paired_guarded_site_timing(self):
        import statistics
        r=doc('c101','f504bc9cd3d3b1fc31fdc8f9ab98a0b01092b439116ffc8378b7f072a07b2595');a=r['actual_first_attention'];self.assertTrue(r['completed'] and r['original_hook_restored'] and r['decode_stopped_before_attention_return']);self.assertFalse(r['decoder_enrolled'] or r['full_clip']);c=a['c101'];self.assertEqual((c['checked_live_half_words'],c['checked_live_lse_words']),(3680256,57504));self.assertTrue(c['sampled_attention_passed']);
        for z in c['legs'].values():
            self.assertTrue(z['passed']);self.assertLessEqual(z['independent_tree_metrics']['max_abs'],2**-9);self.assertEqual((z['full_live_half_word_differences_vs_clean'],z['full_live_lse_word_differences_vs_clean'],z['qk_cube_calls'],z['pv_cube_calls']),(0,0,64,512))
        t=a['timing'];xs=t['trials'];self.assertEqual(len(xs),3);self.assertIsNone(t['raw_kernel_timing']);self.assertTrue(all(0<x['c101_s']<min(x['c95_before_s'],x['c95_restored_s']) for x in xs));self.assertEqual(t['c101_median_s'],statistics.median(x['c101_s'] for x in xs));self.assertAlmostEqual(t['median_observed_ratio'],statistics.median((x['c95_before_s']+x['c95_restored_s'])/(2*x['c101_s']) for x in xs),places=13)
    def test_keyframe_witness_pass_not_a_pair(self):
        r=doc('c96','3c8eaf3aebecc710cf097dafbf902804dea31579c972cce70525dd05650df429');self.assertFalse(r['completed'] or r['denoiser_forwards'] or r['full_clip']);self.assertTrue(r['runtime']['process_math_modes_restored']);self.assertEqual(r['corrected_witness'],dict(activation=2**-12,weight=2**-12,range=131072.,small_negative=-2**-32));self.assertTrue(r['native_witness']['matches_narrowed']);self.assertEqual((r['corrected_conv_sites'],r['sampled_per_site_per_encode']),(34,3));self.assertEqual(r['repeat_different_fp32_words'],{'first':58,'last':51});self.assertNotIn('published_pair_sha256',r);self.assertEqual(set(r['actual']),{'first:0','first:1','last:0','last:1'})

if __name__=='__main__':unittest.main()
