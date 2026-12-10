"""Independent reads of the physical C118 matched A/B/A pack-cache run. No model invocation."""
import hashlib
import json
from pathlib import Path
import unittest
from . import c118_fused_pack_cache as m

HERE = Path(__file__).parent
SHA = 'e9d7ed9a5980eb105043d051788fcf7cd406ab7009b3d916b14c02682795a354'
PACK = 15414067200
H2D = 15494369280
SAME = ('video', 'audio', 'final_live_sha256', 'final_all_sha256', 'domain_trace_sha256')

class MeasuredCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = (HERE / 'ts58_c118_20261210.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise AssertionError('not the original C118 bytes')
        cls.r = json.loads(raw)

    def test_eight_complete_walks_are_identical_except_host_pack_policy(self):
        r = self.r
        self.assertTrue(r['completed'] and r['runtime']['process_math_modes_restored'])
        self.assertEqual(r['runtime']['device_scope'], 'Ascend910A/physical0')
        self.assertEqual((r['phase'], r['run_id'], r['parent'], r['comment']), ('complete_cache_aba', m.RUN, m.RUN, '7590473291'))
        self.assertEqual((r['actual_full_returns'], r['actual_int8_launches']), (8, 8 * 2600))
        self.assertTrue(all(r[k] is False for k in ('full_clip', 'production_admitted', 'cuda_compared', 'compiled', 'cache_shared')))
        self.assertEqual(r['generation_nfe'], 0)
        self.assertEqual(r['reviewed'], m.PINS)
        self.assertEqual(set(r['legs']), set(m.PHASES))
        self.assertEqual(r['staging']['fills'], [1] * 10 + [8] * 40)
        self.assertEqual(r['staging']['h2d_bytes'], r['initial_h2d'] + 8 * H2D)
        for name, leg in r['legs'].items():
            with self.subTest(leg=name):
                self.assertEqual((leg['int8'], leg['raw_c79'], leg['raw_c109'], leg['dense_mm']), (2600, 45, 5, 0))
                self.assertEqual((leg['h2d_bytes'], leg['fills']), (H2D, [0] * 10 + [1] * 40))
                self.assertEqual((leg['peak_allocated'], leg['peak_reserved']), (7438104576, 8935964672))
                self.assertEqual(leg['wall_ns'], sum(leg[k] for k in ('embed_and_metadata_ns', 'backbone_ns', 'output_heads_ns')))
                self.assertLessEqual(leg['peak_reserved'], m.ref.LIMIT)
        first = r['legs'][m.PHASES[0]]
        for key in SAME:
            self.assertEqual({json.dumps(leg[key], sort_keys=True) for leg in r['legs'].values()}, {json.dumps(first[key], sort_keys=True)})

    def test_hot_walks_beat_every_control_and_cache_is_closed_before_restore(self):
        r = self.r
        legs = r['legs']
        o = r['observed']
        hot = [legs[k]['wall_ns'] / 1e9 for k in ('hot_1', 'hot_2')]
        controls = [legs[k]['wall_ns'] / 1e9 for k in ('baseline_1', 'baseline_2', 'restored_1', 'restored_2', 'warmup_uncached')]
        self.assertTrue(o['all_hot_samples_below_all_controls'] and o['warmup_excluded'] and o['prime_excluded'])
        self.assertFalse(o['per_request_P95_available'])
        self.assertLess(max(hot), min(controls))
        self.assertEqual(o['samples_s']['hot'], hot)
        self.assertEqual(o['median_s']['hot'], (hot[0] + hot[1]) / 2)
        self.assertGreater(o['baseline_over_hot'], 1.15)
        self.assertGreater(o['restored_over_hot'], 1.15)
        self.assertGreater(o['observed_cold_overhead_s'], 40)
        self.assertEqual(o['estimated_additional_hits_to_amortize_prime'], 3)
        self.assertTrue(r['cache_closed_before_restoration'])
        self.assertGreaterEqual(r['host_cgroup_headroom_before_cache'], m.KW['host_reserve_bytes'])
        self.assertGreaterEqual(r['host_cgroup_headroom_after_close'], m.KW['host_reserve_bytes'])
        self.assertEqual(r['cache_plan'], m.cache.cache_plan(**m.KW))
        for k in ('baseline_1', 'baseline_2', 'restored_1', 'restored_2', 'warmup_uncached'):
            self.assertGreater(legs[k]['layout_read_pack_s'], 29)
        for k in ('hot_1', 'hot_2'):
            self.assertLess(legs[k]['layout_read_pack_s'], 0.1)
            self.assertEqual({a: legs[k]['cache_delta'][a] for a in ('hits', 'misses', 'hit_bytes', 'temporary_copy_bytes')},
                             {'hits': 160, 'misses': 0, 'hit_bytes': PACK, 'temporary_copy_bytes': PACK})
        self.assertEqual({a: legs['prime']['cache_delta'][a] for a in ('hits', 'misses', 'hit_bytes', 'temporary_copy_bytes')},
                         {'hits': 0, 'misses': 160, 'hit_bytes': 0, 'temporary_copy_bytes': PACK})
        self.assertGreater(legs['prime']['cache_delta']['cold_pack_freeze_verify_s'], 60)

    def test_this_is_host_pack_time_not_a_model_or_throughput_claim(self):
        r = self.r
        self.assertEqual(r['diagnostic_scope'], 'original C113 full shape, positive synthetic fixed input; only host-side raw-I8 read/pack policy changes')
        self.assertEqual(r['source_checkpoint'], 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a')
        self.assertEqual(r['fixture_seed'], m.ref.SEED)
        self.assertGreater(r['legs']['hot_1']['host_process_ru_maxrss_bytes'], 16 << 30)
        self.assertLess(r['legs']['baseline_1']['host_process_ru_maxrss_bytes'], 4 << 30)
        self.assertGreater(r['attempt_wall_s'], sum(v['complete_checked_s'] for v in r['legs'].values()))
        # The only P95-shaped field is the explicit false; no measured P95 exists.
        self.assertIs(r['observed']['per_request_P95_available'], False)
        self.assertNotIn('p95_submit_to_complete_s', json.dumps(r))

if __name__ == '__main__':
    unittest.main()
