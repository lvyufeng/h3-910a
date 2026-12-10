"""Original R50 receipts. No device, model or timing code is executed here."""
import hashlib
import json
import statistics
import unittest
from pathlib import Path

ROOT=Path(__file__).parent

def original(case, digest):
    raw=(ROOT/f'ts58_{case}_20261210.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('original receipt changed')
    return json.loads(raw)

class Round50(unittest.TestCase):
    def test_real_fused_tail_site_and_exact_timing_scope(self):
        r=original('c109','402911023934b3930a0451177ee53571c7d72f3dfc4e8b55f9b51906e6213a80')
        self.assertEqual((r['completed'],r['disposition'],r['prefix_returns'],r['int8_launches'],r['layer45_model_outputs_consumed']), (True,'PASS_C109_LAYER45_DIAGNOSTIC_ONLY',45,2353,0))
        self.assertTrue(r['runtime']['process_math_modes_restored'] and r['candidate_build']['private_hooks_restored'])
        self.assertEqual(r['artifact']['object_sha256'],'a8c3af6faa401b6b241be3a77595c8df8cd11f6a1e00a802c2d67ae305799b69')
        self.assertEqual(r['artifact']['metadata_sha256'],'9989086c0b6f6ec25137b2bb034229a526aba6bbf89da3f67d2500474afceaff')
        self.assertFalse(r['full_clip'] or r['production_admitted'] or r['cuda_compared'] or r['generation_nfe'])
        for case,c in r['cases'].items():
            self.assertTrue(c['passed']);self.assertEqual(set(c['legs']),{'clean','poison','repeat'})
            gold=c['legs']['clean']
            for leg in c['legs'].values():
                self.assertEqual(leg['all_words'],93126656)
                self.assertTrue(leg['oracle']['passed'] and leg['secondary_oracle']['passed'] and not leg['lse_oracle']['violations'])
                for key in ('all_o_sha256','all_lse_sha256'):self.assertEqual(leg[key],gold[key])
                if case!='real45':self.assertEqual(leg['all_valid_analytic_violations'],0)
        z=r['cases']['real45'];d=z['c100_comparator'];self.assertEqual(d['different_half_words'],49589)
        self.assertEqual(d['math']['wide_mm_calls'],28392);self.assertEqual(d['all_o_sha256'],'90134494459afb5d590102214efcdb7518e643c6aef8ebe23df22cb67f13076e');self.assertEqual(z['negative_control']['violations'],2)
        for sample in z['legs']['clean']['fixed_components']:
            self.assertLessEqual(sample['candidate_abs'],sample['unchanged_limit']);self.assertLess(sample['unchanged_limit'],sample['control_abs'])
        t=z['warm_raw_time']['c105_candidate_B'];self.assertAlmostEqual(t['median_s'],statistics.median(t['samples_s']),places=12);self.assertIn('prepacked',t['scope'])

    def test_original_whole_video_tile_but_not_complete_video(self):
        r=original('c103','a6e1834ce1b69a999c4393d3e036138abe0b14aad60aa7d64c3901499498882f');w=r['native_tile_walk']
        self.assertTrue(r['completed'] and r['one_raw_native_tile_completed'] and r['residency']['restored'] and r['original_hook_restored']);self.assertFalse(r['full_clip'] or r['audio_decoded'] or r['denoiser_forwards'])
        for k in ('qualified_attention_returns','blocks_completed','blocks_past_original_attention_projection'):
            self.assertEqual(w[k],list(range(36)))
        self.assertEqual(r['residency']['mode'],'all_36');s=r['raw_tile_output'];self.assertTrue(s['nonzero'] and s['finite']);self.assertEqual((s['shape'],s['elements'],s['dtype']),([1,3,28,256,256],5505024,'torch.float32'))
        self.assertEqual(len(w['sites']),36);self.assertEqual(r['residency']['stage_original_bytes'],9694132608)
        for z in w['sites'].values():
            self.assertEqual((z['checked_live_half_words'],z['checked_live_lse_words']),(3680256,57504));self.assertEqual(len(z['legs']),4)
            for v in z['legs'].values():
                self.assertEqual(v['used_full_live_key_count'],1797);self.assertTrue(v['passed']);self.assertEqual((v['full_live_half_word_differences_vs_clean'],v['full_live_lse_word_differences_vs_clean']),(0,0))
                for key in ('strict_c77_metrics','independent_tree_metrics'):
                    self.assertTrue(v[key]['passed']);self.assertEqual(v[key]['sampled_components'],768);self.assertLessEqual(v[key]['max_abs'],2**-9)

    def test_observed_native_setup_is_not_effective_nfe(self):
        import struct
        r=original('c110','d636a66016faeff0e1b8cb5d5b11052fb1f317382861ed37734f6c40f1efe53e');z=r['setup']
        self.assertTrue(r['completed']);self.assertEqual(r['scope'],'convrot_ts58_host_only_c110')
        self.assertIsNone(r['effective_nfe']);self.assertIsNone(z['first_role_clocks']);self.assertFalse(z['original_request_dispatched'] or z['model_loaded_here'] or z['model_forward_calls'] or z['sampler_updates'])
        for row in z['tables'].values():
            b=bytes.fromhex(row['f32le']);vs=struct.unpack('<51f',b);self.assertEqual((vs[0],vs[-1],row['intervals']),(1.,0.,50));self.assertTrue(all(x>y for x,y in zip(vs,vs[1:])));self.assertEqual(hashlib.sha256(b).hexdigest(),row['sha256'])
        self.assertEqual(z['noise']['audio_noise']['shape'],[356,32]);self.assertEqual(z['noise']['video_after_patch']['shape'],[11200,96])

    def test_real_audio_returns_do_not_override_repeat_failure(self):
        r=original('c111','0d14898f80e40e6de391d2459e6d1737cfa108f77637d87aba39848d02cdb039');self.assertFalse(r['completed']);self.assertEqual((r['actual_full_returns'],r['phase'],r['error']),(2,'warm_1','nonrepeat full FP32 PCM'));self.assertTrue(r['offloaded'] and r['runtime']['process_math_modes_restored'])
        ws=[v for d in r['candidate_controls'].values() for v in d.values()];self.assertEqual(len(ws),16);self.assertTrue(all(v['passed'] and not v['wrong_values'] for v in ws))
        a,b=(r['real_passes'][k] for k in ('cold_audited','warm_1'));self.assertEqual(a['ledger']['oracle_words'],2340);self.assertEqual(a['conv_trace_sha256'],b['conv_trace_sha256'])
        for leg in (a,b):
            self.assertEqual((leg['trained_sites'],leg['operations'],leg['pcm']['shape']),(136,390,[1,2,142400]));self.assertEqual(leg['pcm']['sample_rate'],32000);self.assertTrue(all(x['exactly_clipped_samples']==0 and x['rms']>.001 for x in leg['pcm']['channels']))
        self.assertNotEqual(a['pcm']['sha256'],b['pcm']['sha256']);self.assertTrue(all(x['sha256']!=y['sha256'] for x,y in zip(a['pcm']['channels'],b['pcm']['channels'])))
        self.assertNotIn('warm_median_s',r)

if __name__=='__main__':unittest.main()
