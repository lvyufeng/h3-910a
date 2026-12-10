"""C99 offline negative evidence and comparison requirements. No full pass or timing generated."""
import copy
import json
from pathlib import Path
import unittest
from . import c99_cached_dit as d


class HeldFullLengthCache(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parent; self.raw=[(root/('ts58_'+key+'_20261210.json')).read_bytes() for key in ('c48','c92','c93')]

    def test_actual_original_holds_no_matter_the_short_result(self):
        r=d.preflight(*self.raw);self.assertFalse(r['eligible']);self.assertFalse(r['full_length_timing_available']);self.assertEqual((r['blocked_at_zero_based_layer'],r['oracle_violations'],r['oracle_words'],r['actual_c92_full_returns']),(45,2,3328,0))
        self.assertNotIn('latency',r);self.assertNotIn('median_s',r)
        for i in range(3):
            vals=self.raw[:];vals[i]+=b'\n'
            with self.assertRaisesRegex(ValueError,'unreviewed'):d.preflight(*vals)
        bogus=json.loads(self.raw[1]);bogus['completed']=True;bogus['actual_full_returns']=2
        with self.assertRaisesRegex(ValueError,'unreviewed'):d.preflight(self.raw[0],json.dumps(bogus).encode(),self.raw[2])

    def test_cache_identity_is_from_observed_old_packed_bytes_not_geometry_timing(self):
        r=json.loads(self.raw[0]);self.assertTrue(r['closed_and_released_before_restore'])
        for j,k in enumerate(('prime','hot_1','hot_2')):
            obj=r['legs'][k]['cache'];d.check_cache(obj,j)
            for key,bad in (('entries_sha256','0'*64),('hits',obj['hits']+1),('temporary_copy_bytes',0),('payload_bytes',1)):
                with self.assertRaises(ValueError):d.check_cache(obj|{key:bad},j)
            with self.assertRaises(ValueError):d.check_cache(obj|{'plan':obj['plan']|{'worker_count':8}},j)
        with self.assertRaises((ValueError,KeyError)):d.validate_leg('hot_1',r['legs']['hot_1'],{}, {},cache=r['legs']['hot_1']['cache'])

    def test_schedule_has_no_target_and_refuses_unbudgeted_or_partial_trials(self):
        plan=d.schedule();self.assertEqual(len(plan['order']),8);self.assertEqual(plan['valid_keys'],12990)
        self.assertEqual(plan['total_h2d_for_eight_returns'],123954954240);self.assertFalse(plan['returns_are_generation_nfe'])
        self.assertEqual(d.digest(Path(d.__file__).with_name('c97_warm_dit.py').read_bytes()),plan['retained_c97_source_sha256'])
        args=dict(remaining_s=10,prior_complete_walls_s=[110,112,111],prior_qualification_wall_s=350,prime_extra_budget_s=100,setup_and_cleanup_budget_s=90)
        self.assertFalse(d.time_admission(**args)['fits']);self.assertFalse(d.time_admission(**args)['constitutes_permission'])
        for k,v in [('prior_complete_walls_s',[0]),('prior_complete_walls_s',[float('inf')]*3),('remaining_s',float('nan')),('prime_extra_budget_s',0)]:
            with self.assertRaises(ValueError):d.time_admission(**(args|{k:v}))

if __name__=='__main__':unittest.main()
