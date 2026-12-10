"""C118 offline checks using real receipt bytes; no timing or C118 pass fabricated."""
from pathlib import Path
from types import SimpleNamespace
import json
import unittest

from . import c118_fused_pack_cache as m

HERE = Path(__file__).resolve().parent


def receipt(n):
    return (HERE / f'ts58_c{n}_20261210.json').read_bytes()


class FusedPackCache(unittest.TestCase):
    def test_real_manifest_and_originals(self):
        small=m.prior48(receipt(48));f=m.prior113(*(receipt(n) for n in (100,109,113)))
        base=json.loads((HERE/'c113-admission.json').read_bytes())
        self.assertEqual(base, m.p.PINS)
        actual={**base,'c48_receipt':m.core.h(receipt(48)),'c113_receipt':m.core.h(receipt(113)),
                'c48_gate':'285aea7ceb12b7107c9ac33bec40ca31686ac6cce1154e59f0c2cce091c721ae',
                'c113_gate':'55ae8f1bc3de275324bad272b9b75a7facce820a60c37957a3a43b3f188abdce'}
        self.assertEqual(actual,m.PINS);serialized=m.prev.encode(actual);self.assertEqual(m.core.h(serialized),'850a00908e97a03324ca3af84dfa5c23fee1bf9dc880c795cecf00bb61b5d83f');self.assertEqual(m.review(serialized,m.core.h(serialized)),actual)
        # If the lead has separately preregistered a local manifest, validate
        # those actual bytes too; never create or alter the approval in tests.
        adm=HERE/m.ADMISSION
        if adm.is_file():self.assertEqual(m.review(adm.read_bytes(),m.core.h(serialized)),actual)
        b=m.prev.encode(actual|{'c48_gate':actual['c113_gate']});self.assertRaises(ValueError,m.review,b,m.core.h(b));self.assertRaises(ValueError,m.review,serialized,None)
        self.assertRaises(ValueError,m.prior113,receipt(100),receipt(109),receipt(113)+b' ')
        self.assertRaises(ValueError,m.prior48,receipt(113));self.assertEqual(f['walks']['fused_lean']['int8'],2600)
        self.assertEqual(small['legs']['hot_2']['cache']['entries_sha256'],m.ENTRY_ROLLUP)
        costs=m.forecast(small,f);self.assertEqual(tuple(costs),m.PHASES);self.assertGreater(costs['prime'],costs['baseline_1']);self.assertGreater(sum(costs.values())+100,1450.);self.assertLess(sum(costs.values())+100,m.LIMIT)
        self.assertAlmostEqual(f['walks']['fused_lean']['layout_read_pack_s'],29.35786941275)

    def test_original_hit_and_fingerprint_invariants(self):
        small=m.prior48(receipt(48))['legs'];self.assertEqual(m.cache.cache_plan(**m.KW)['cohort_peak'],15789457408)
        for idx,label in enumerate(('prime','hot_1','hot_2')):
            row=small[label]['cache'];self.assertEqual(m.cache_state(row,idx),row)
            for field in ('payload_bytes','hit_bytes','temporary_copy_bytes','bypass_fills','misses','hits'):
                with self.subTest(field=field,phase=label):self.assertRaises(ValueError,m.cache_state,row|{field:row[field]+1},idx)
            self.assertRaises(ValueError,m.cache_state,row|{'entries_sha256':'0'*64},idx)
            self.assertRaises(ValueError,m.cache_state,row|{'minimum_available_bytes':1},idx)
            self.assertRaises(ValueError,m.cache_state,row|{'plan':row['plan']|{'worker_count':2}},idx)

    def test_mandatory_restore_and_incomplete_runs_do_not_produce_a_measurement(self):
        plan=SimpleNamespace(contents=list(range(10))+[None],active=None,failed=False);st=SimpleNamespace(_plan=plan)
        pol=SimpleNamespace(st=st,cache=SimpleNamespace(closed=True,entries={},bytes=0));m.cleared(st,pol)
        pol.cache.bytes=1536;self.assertRaises(ValueError,m.cleared,st,pol);pol.cache.bytes=0
        plan.contents[-1]=49;self.assertRaises(ValueError,m.cleared,st,pol)
        for legs,release in (({},True),({'prime':{}},True),({k:{} for k in m.PHASES},False)):
            self.assertRaises(ValueError,m.aggregate,legs,release)

    def test_c113_lean_is_direct_complete_fused_path_and_old_guards_unchanged(self):
        import ast,inspect
        fn=ast.parse(inspect.getsource(m.measure));calls=[c for c in ast.walk(fn) if isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and c.func.attr=='lean'];self.assertEqual(len(calls),1);call=calls[0];self.assertEqual(call.func.value.id,'p');self.assertEqual(call.args[1].id,'policy');self.assertEqual([(k.arg,k.value.value) for k in call.keywords],[('dense',False)])
        self.assertEqual(m.p.domain,m.p.plan107.domain)
        for name,pin in m.FROZEN.items():self.assertEqual(m.core.h((HERE/name).read_bytes()),pin,name)
        self.assertEqual(m.KW['worker_cache_bytes'],15414067200);self.assertEqual(m.KW['cohort_budget_bytes'],16<<30);self.assertEqual(m.KW['host_reserve_bytes'],32<<30);self.assertEqual(m.p.H2D*len(m.PHASES),123954954240)

if __name__=='__main__':unittest.main()
