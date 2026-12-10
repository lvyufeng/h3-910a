"""Independent reads of the physical C122 same-request image-pair comparison. No model invocation."""
import hashlib
import json
from pathlib import Path
import unittest
from . import c122_lean_conditioning as m

HERE = Path(__file__).parent
SHA = '3b446162bf1f0255bebe1bf4527c44e67d3fb81bab1af7f27a2e63653aae2dfd'
GATE = '4685e61e4d59e81d16d16862fc83303f1c889d303cc52e65d0abb6d6a27531a2'
C102 = 'ff512403e20b00502f657f1993d8aeaa5202cb31709fa7c0c7026adf80ef38b9'

class MeasuredPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = (HERE / 'ts58_c122_20261210.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise AssertionError('not the original C122 bytes')
        cls.r = json.loads(raw)

    def test_one_real_encode_per_role_matches_both_full_control_legs(self):
        r = self.r
        self.assertTrue(r['completed'] and r['runtime']['process_math_modes_restored'])
        self.assertEqual(r['runtime']['device_scope'], 'Ascend910A/physical0')
        self.assertEqual((r['phase'], r['run_id'], r['request_sha256'], r['historical_c102_receipt_sha256']),
                         ('verified_same_request_image_pair_only', m.RUN, m.REQUEST, C102))
        self.assertEqual((r['generation_nfe'], r['denoiser_forwards'], r['sampler_updates']), (None, 0, 0))
        self.assertNotIn('completed_clips', r)
        self.assertTrue(all(r[k] is False for k in ('full_clip', 'cuda_compared', 'production_admitted')))
        self.assertEqual(r['order'], ['model-cold-lean', 'independently-reloaded-full-c102'])
        self.assertIs(r['warm_filesystem_possible'], True)
        self.assertEqual(r['pair_sha256'], m.PAIR)
        c = r['candidate']
        self.assertEqual(c['real_encode_calls'], 2)
        self.assertTrue(c['instance_overrides_restored'])
        self.assertEqual(c['max_k'], 256)
        self.assertEqual(c['pre_noise_pair_sha256'], m.PAIR)
        self.assertLessEqual(c['peak_reserved'], 12 << 30)
        for role in m.IMAGES:
            a = c['actual'][role]
            self.assertEqual(a['png_sha256'], m.IMAGES[role])
            self.assertEqual(a['fp32_words_sha256'], m.ROWS[role])
            self.assertEqual(a['site_summary'], {'sites': 34, 'calls': 272, 'samples': 102, 'limb_pairs': 26808,
                                                 'max_abs_error': 1.9073486328125e-06})
            self.assertEqual(r['comparison'][role], {'words': 33600, 'different_words': 0, 'sha256': m.ROWS[role],
                                                     'sites_matched_both_legs': 34})
        post = r['post_control']
        self.assertEqual(post['trace_counts'], {'first:0': 279, 'first:1': 279, 'last:0': 279, 'last:1': 279})
        self.assertEqual(post['contractions']['max_k'], 256)
        # exactly one corrected encode per role plus the fixed witness work
        self.assertEqual(c['image_contractions']['limb_pairs'], 2 * 26808)
        self.assertEqual(post['contractions']['full_limb_pairs'], 2 * c['image_contractions']['limb_pairs'] + c['witness_contractions']['limb_pairs'])

    def test_saving_is_the_removed_repeated_leg_not_a_faster_encode(self):
        r = self.r
        c = r['candidate']
        lean = [c['actual'][k]['audited_encode_s'] for k in ('first', 'last')]
        legs = [r['post_control']['actual'][k]['wall_s'] for k in ('first:0', 'first:1', 'last:0', 'last:1')]
        self.assertEqual(len(legs), 4)
        for x in lean:
            self.assertGreater(x, 90)
            self.assertLess(x, 110)
        self.assertGreater(min(legs), 95)
        self.assertLess(max(legs), 110)
        # Two removed legs, same per-encode cost: saving stays inside two measured legs.
        self.assertGreater(r['full_control_audited_pair_s'] - c['model_cold_audited_pair_s'], min(legs))
        self.assertLess(r['full_control_audited_pair_s'] - c['model_cold_audited_pair_s'], 2 * max(legs))
        self.assertGreater(c['model_cold_audited_pair_s'], sum(lean))
        self.assertGreater(r['wall_s'], c['model_cold_audited_pair_s'] + r['full_control_audited_pair_s'])

    def test_scope_is_image_conditioning_only(self):
        r = self.r
        text = json.dumps(r)
        # These fields must be exactly the scope counters, never a positive run.
        self.assertEqual(r['denoiser_forwards'], 0)
        self.assertEqual(r['sampler_updates'], 0)
        self.assertIsNone(r['generation_nfe'])
        for absent in ('qwen', 'refiner', 'p95', 'clips_per_hour'):
            self.assertNotIn(absent, text.lower())
        for key in ('int8_launches', 'video_target_sha256', 'audio_target_sha256', 'muxed_sha256'):
            self.assertNotIn(key, r)
        self.assertEqual(set(r['comparison']), set(m.IMAGES))
        self.assertEqual(r['historical_c102_s'], 536.8049935707822)

if __name__ == '__main__':
    unittest.main()
