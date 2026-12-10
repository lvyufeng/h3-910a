"""Offline tests only: use genuine C100/C109 originals, never invent a C113 result."""
import inspect
import json
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from . import c113_full_fused_dit as m

HERE=Path(__file__).resolve().parent

class FullFused(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=(HERE/'ts58_c109_20261210.json').read_bytes();cls.c100=(HERE/'ts58_c100_20261210.json').read_bytes();cls.hist=m.plan107.accepted100(cls.c100)

    def test_actual_C109_site_and_dense_difference_are_both_retained(self):
        w=m.accepted109(self.raw,self.hist);old=self.hist['walks']['first']['layers'][45]
        self.assertEqual(w['all_o_sha256'],'fd2b9e006d086ee985eb194aed9e9492fdd0e67cdf6424afb1acce09b99ca6b0');self.assertNotEqual(w['all_o_sha256'],old['full_attention_all_words_sha256'])
        real=json.loads(self.raw)['cases']['real45'];self.assertEqual(real['c100_comparator']['different_half_words'],49589);self.assertEqual(real['c100_comparator']['all_o_sha256'],old['full_attention_all_words_sha256']);self.assertTrue(w['oracle']['passed'] and w['secondary_oracle']['passed']);self.assertEqual(real['legs']['poison']['all_lse_sha256'],w['all_lse_sha256']);self.assertEqual(len(w['fixed_components']),2)
        forecast=m.plan(self.hist,w);self.assertEqual(tuple(forecast),m.SCHEDULE);self.assertTrue(0<sum(forecast.values())+100<m.LIMIT)
        for bad in (self.raw+b' ',self.c100,(HERE/'ts58_c105_build_rejection_20261210.json').read_bytes()):
            with self.assertRaises(ValueError):m.accepted109(bad,self.hist)

    def test_exact_18_external_pins_no_c105_positive_or_placeholder(self):
        raw=m.prev.encode(m.PINS);sha=m.core.h(raw);self.assertEqual(sha,'33bffd7ee4953ccd36961ac681bf70ca9b025c1994e11433e9f4cb2e5f653cec');self.assertEqual(m.review(raw,sha),m.PINS);self.assertNotIn('c105_object',m.PINS);self.assertNotIn('c105_receipt',m.PINS);self.assertNotEqual(m.site.SYM,m.site.old.SYM)
        for wrong in (m.site.PINS,m.PINS|{'c109_receipt':m.PINS['c100_receipt']},m.PINS|{'c109_object':m.PINS['c79_object']},m.PINS|{'c109_metadata':'0'*64}):
            b=m.prev.encode(wrong)
            with self.assertRaisesRegex(ValueError,'18 exact'):m.review(b,m.core.h(b))
        for f,pin in m.FROZEN.items():self.assertEqual(m.core.h((HERE/f).read_bytes()),pin,f)
        with self.assertRaisesRegex(ValueError,'fresh private'):m.registration(SimpleNamespace(CASES={}))

    def test_pair_never_substitutes_audited_walk_or_single_site(self):
        with self.assertRaises(KeyError):m.check_pair(self.hist['walks'])
        with self.assertRaises((ValueError,KeyError)):m.check_pair(dict(dense_lean=self.hist['walks']['first'],fused_lean=json.loads(self.raw)['cases']['real45']))
        self.assertEqual(m.DENSE_MM,28392);self.assertEqual(m.H2D,15494369280);self.assertEqual((m.LIMIT,m.MARGIN),(1500,1640))
        # Negative ABI testing without transmitting or synthesizing an executable.
        with self.assertRaises(ValueError):m.check_object(b'',b'{}')

    def test_no_substitution_of_held_C107_or_C105_sites(self):
        x=object.__new__(m.Operator);row={};seen=object()
        with patch.object(m.base._Primary,'call',return_value=seen) as cb,patch.object(m.plan107.Operator,'call',side_effect=AssertionError('C107 must remain held')):
            self.assertIs(x.call(44,row,None,None,None,n_pad=2),seen);cb.assert_called_once_with(x,44,row,None,None,None,n_pad=2)
        self.assertNotEqual(m.site.ROOT,m.site.old.ROOT);self.assertTrue(m.site.KEY.endswith('_dual109'));self.assertEqual(m.site.SYM,m.site.KEY+'__kernel0')
        for fn in (m.lean,m.Operator.call,m.measure):
            src=inspect.getsource(fn);self.assertIn('site.SYM',src);self.assertNotIn('site.old.SYM',src);self.assertNotIn('plan107.measure',src)

if __name__=='__main__':unittest.main()
