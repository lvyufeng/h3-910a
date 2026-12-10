"""No-device contract for fixed C46 comparisons, rejection of incomplete evidence."""
import copy
from pathlib import Path
import unittest
import json

from . import cached_c46 as m


class CacheWalk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=(Path(__file__).parent/'ts58_c43_20261210.json').read_bytes();cls.ref=json.loads(cls.raw)
        cls.gold=m.reference(cls.raw)

    def test_all_layers_from_original_receipt(self):
        m.check_words(self.ref,self.gold);self.assertEqual(len(self.gold),50);self.assertEqual(self.gold[-1],self.ref['final_live_words_sha256'])
        with self.assertRaisesRegex(ValueError,'pin mismatch'):m.reference(self.raw+b' ')
        for mutate in (lambda r:r['layers'][27].update(output_live_words_sha256='1'*64),lambda r:r['layers'][41].update(initial_live_words_sha256='2'*64),lambda r:r['layers'][7].update(finite_all_rows=False),lambda r:r['layers'][17].update(projection_calls=['qkv','out','fc1']),lambda r:r['layers'].pop(32),lambda r:r['first_stations'].update(msa_residual='3'*64)):
            r=copy.deepcopy(self.ref);mutate(r)
            with self.assertRaises(ValueError):m.check_words(r,self.gold)

    def test_same_fill_and_transfer_counts_and_no_hidden_upload_audit(self):
        st={'fills':[1]*10+[2]*40,'h2d_bytes':101,'d2h_audit_bytes':0,'layout_read_pack_s':3.,'h2d_submit_sync_s':2.,'audit_s':0.}
        end=dict(st,fills=[1]*10+[3]*40,h2d_bytes=101+m.H2D);self.assertEqual(m.delta(st,end)['h2d_bytes'],m.H2D)
        for changed in (dict(fills=[1]*11+[3]*39),dict(h2d_bytes=100+m.H2D),dict(d2h_audit_bytes=1)):
            with self.assertRaises(ValueError):m.delta(st,end|changed)

    def test_no_reuse_claim_unless_all_forty_layers_hit(self):
        entries=[dict(layer=i,tensor=s.layer+'.weight',size=s.k*s.n,source_sha256='a'*64,packed_sha256='b'*64) for i in range(10,50) for s in m.c43.ls.bp.SPECS.values()];bytes_=sum(e['size'] for e in entries)
        self.assertEqual((bytes_,m.cache.MAX_PAYLOAD),(m.PACK_BYTES,m.PACK_BYTES));self.assertEqual(m.H2D,m.c43.ls.DEVICE_SLOT_BYTES*40)
        sample=dict(entries=entries,payload_bytes=bytes_,misses=160,hits=320,hit_bytes=bytes_*2,bypass_fills=0)
        self.assertEqual(m.cache_gate(sample,2)['entry_count'],160)
        for bad in (dict(misses=159),dict(hits=319),dict(bypass_fills=1),dict(entries=entries[:-1]+[entries[-5]]),dict(hit_bytes=0)):
            with self.assertRaises(ValueError):m.cache_gate(sample|bad,2)

    def test_predeclared_phase_order_and_budgets(self):
        self.assertEqual(m.PHASES,('warmup_uncached','baseline_1','baseline_2','prime','hot_1','hot_2','restored_1','restored_2'))
        plan=m.cache.cache_plan(worker_cache_bytes=m.PACK_BYTES,cohort_budget_bytes=m.COHORT,worker_count=m.WORKERS,host_reserve_bytes=m.HOST_RESERVE)
        self.assertEqual((plan['worker_count'],plan['first_cached_layer'],plan['stop_cached_layer']),(1,10,50));self.assertLessEqual(plan['cohort_peak'],16<<30)

if __name__=='__main__':unittest.main()
