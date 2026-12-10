"""Checked cost ledger from frozen receipts only; no runtime/weights needed."""
import copy
import json
import unittest
from . import analyze_c51_staging as a

class StagingAnalysis(unittest.TestCase):
    def setUp(self):self.raw=a.load();self.result=a.analyze(self.raw)
    def test_checked_report_reproduces_and_has_exact_source_pins(self):
        self.assertEqual(self.result,json.loads((a.HERE/'c51_cost_analysis.json').read_bytes()));self.assertEqual(len(self.result['receipt_sha256']),3);self.assertEqual(len(self.result['operation_source_sha256']),5)
        with self.assertRaisesRegex(ValueError,'pin mismatch'):a.pinned(a.HERE/'long_block.py',a.SOURCES['layer_staging'])
    def test_byte_reconciliation_separates_global_and_device_only_aux(self):
        d=self.result['c51_store_ledger'];self.assertEqual((d['global_table_and_inv_freq_h2d_bytes'],d['two_on_device_int8_aux_vectors_bytes']),(32864,64));self.assertEqual(d['total_staging_h2d'],34862363744);self.assertEqual(d['allocated_slot_payload_11_plus_fixed'],4260984480);self.assertEqual(d['per_40_streamed_blocks_each_walk_h2d'],15494369280)
        r=copy.deepcopy(self.raw);r[51]['staging']['h2d_bytes']+=64
        with self.assertRaisesRegex(ValueError,'unreconciled'):a.analyze(r)
    def test_unequal_geometries_keep_block0_apart_and_compare_by_index(self):
        groups=self.result['c51_layer_wall_s'];self.assertEqual(groups['full']['stream_10_49']['n'],40);self.assertEqual(groups['small']['resident_1_9']['n'],9);self.assertAlmostEqual(groups['full']['resident_1_9']['median_s'],1.9670418500900269);self.assertAlmostEqual(groups['full']['stream_10_49']['median_s'],2.7985290102660656)
        s=a.elapsed(self.raw[51]['small_stack_gate']);f=a.elapsed(self.raw[51]['full_forward']['backbone']);self.assertEqual(groups['paired_deltas_s_by_block'],[y-x for x,y in zip(s,f)])
        bad=copy.deepcopy(self.raw[51]['small_stack_gate']);bad['layers'][30]['index']=1
        with self.assertRaisesRegex(ValueError,'reordered'):a.elapsed(bad)
    def test_scope_bounds_and_binding_dynamic_admission(self):
        d=self.result['c51_timer_bounds'];lo,hi=d['full_walk_read_pack_and_h2d_timer_bounds_s'];self.assertAlmostEqual(lo,4.440017705783248);self.assertAlmostEqual(hi,70.48103324882686);self.assertEqual(d['full_stack_wall_minus_those_timers_bounds_s'],[d['full_stack_entry_exit_s']-hi,d['full_stack_entry_exit_s']-lo])
        m=self.result['hypothetical_residency_headroom'];gate=m['gates']['full_stack_dynamic_admission'];self.assertEqual(gate['already_charged_extra_bytes'],5321689088);self.assertEqual(m['extra_slot_payload_ceiling_at_recorded_boundaries'],9);self.assertEqual(m['binding_observed_gate_names'],['full_stack_dynamic_admission']);self.assertEqual(m['hypothetical_resident_blocks_keep_one_transient'],19)
        s=self.raw[51]['full_forward']['backbone']['memory_admission']; extra=gate['already_charged_extra_bytes']; reserve=m['reserve_at_runtime_gates'];cap=m['budget'];self.assertEqual(a.headroom(s,extra+9*a.SLOT,reserve,cap)['max_additional_slots'],0)
        with self.assertRaisesRegex(ValueError,'would refuse'):a.headroom(s,extra+10*a.SLOT,reserve,cap)
    def test_changed_precursor_or_wrong_scope_refused(self):
        for n,key in [(48,'completed'),(55,'completed'),(51,'completed')]:
            r=copy.deepcopy(self.raw);r[n][key]=False
            with self.assertRaisesRegex(ValueError,'scope'):a.analyze(r)
        r=copy.deepcopy(self.raw);r[51]['full_forward']['backbone']['extra_workspace_est_bytes']-=1
        with self.assertRaisesRegex(ValueError,'workspace formula'):a.analyze(r)

if __name__=='__main__':unittest.main()
