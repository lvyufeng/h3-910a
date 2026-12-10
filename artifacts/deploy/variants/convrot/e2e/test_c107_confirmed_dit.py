"""C107 offline contract only. No positive C105/C107 receipt, output, or timing generated."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock
from . import c107_confirmed_dit as d

HERE=Path(__file__).resolve().parent

class ConfirmedDiT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=(HERE/'ts58_c100_20261210.json').read_bytes();cls.parent=d.accepted100(cls.raw)

    def test_actual_two_C100_returns_and_work_breakdown(self):
        z=d.historical_breakdown(self.raw);self.assertEqual(z['receipt_sha256'],d.C100);self.assertFalse(z['warm_service_latency_known'])
        for v in z['audited_walks'].values():
            self.assertTrue(348<v['audited_call_s']<353 and 208<v['five_audited_tail_layers_s']<211 and .59<v['tail_fraction']<.61)
            self.assertEqual(v['transfer_bytes'],d.H2D)
        for role in ('audio','video'):self.assertEqual(self.parent['walks']['first'][role],self.parent['walks']['repeat'][role])
        self.assertEqual(d.DENSE_MM,28392);self.assertEqual(d.SCHEDULE,('fused_first','fused_repeat','dense_lean','fused_lean'))

    def test_c105_and_manifest_are_not_inferred_from_C100_or_C105_admission(self):
        for key in ('c100','c92'):
            raw=(HERE/('ts58_'+key+'_20261210.json')).read_bytes()
            with self.assertRaisesRegex(ValueError,'C105 did not qualify'):d.accepted105(raw,{'c105_receipt':d.core.h(raw)},self.parent)
        for key in ('c105','c100'):
            raw=(HERE/(key+'-admission.json')).read_bytes()
            with self.assertRaisesRegex(ValueError,'16 distinct'):d.review(raw,d.core.h(raw))
        with self.assertRaisesRegex(ValueError,'unbound'):d.review(b'{}',None)
        duplicate=b'{"c105_object":null,"c105_object":null}'
        with self.assertRaisesRegex(ValueError,'duplicate'):d.review(duplicate,d.core.h(duplicate))
        with self.assertRaises(ValueError):d.accepted100(self.raw+b'\n')

    def test_frozen_sources_match_and_no_partial_time_comparison(self):
        for name,pin in d.FROZEN.items():self.assertEqual(d.core.h((HERE/name).read_bytes()),pin)
        for passes in ({},{'dense_lean':self.parent['walks']['first']},{'dense_lean':self.parent['walks']['first'],'fused_lean':self.parent['walks']['repeat']}):
            with self.assertRaises((ValueError,KeyError)):d.check_pair(passes)
        for impossible in (None,0,float('nan'),float('inf')):
            with self.assertRaises(ValueError):d.plan(self.parent,{'pack_init_raw_unpack_finite_s':impossible})

    def test_fused_operator_prefix_gate_rejects_changed_layer_before_tail(self):
        # Actual archived C100 prefix only. This is a pure hash gate with no device.
        rows=self.parent['walks']['first']['layers'];op=object.__new__(d.Operator);op.guard=lambda:True;op.checked=0;op.compare=rows;op.walk={'layers':[dict(z) for z in rows[:45]]};self.assertTrue(op.prefix_guard());self.assertEqual(op.checked,45)
        op.walk['layers'][31]['output_sha256']='0'*64;op.checked=0
        with self.assertRaisesRegex(ValueError,'prefix mismatch'):op.prefix_guard()
        self.assertEqual(op.checked,31)

if __name__=='__main__':unittest.main()
