"""Source-only C92 tests. No device, raw launch, service or C92 pass is simulated."""
import copy
from fractions import Fraction
import math
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from . import c92_certified_domain as s

HERE=Path(__file__).parent


def bank(rows=5,heads=2):
    return torch.zeros((1,heads,rows,128),dtype=torch.float16,device='cpu')


def run(q,k,live,r=None):
    r={} if r is None else r;s.certify(torch,q,k,lambda:True,r,live=live);return r


class Certificates(unittest.TestCase):
    def test_global_encloses_relative_error_and_ftz(self):
        q=bank();k=bank();q[:,:,0,:]=4.;k[:,:,:3,:]=9.;k[:,:,3:,:]=60000.
        r=run(q,k,3);self.assertEqual(r['method'],'global');self.assertEqual(r['legacy_global'],4608.)
        self.assertLess(4608.,r['cube_upper']);self.assertLessEqual(r['cube_upper'],16384.)
        self.assertGreaterEqual(s.upfloat(s.cube_bound(1)),s.cube_bound(1));self.assertGreater(s.cube_bound(16384*s.UNIT**2),16384)
        for x in (float('nan'),float('inf'),-3.,65505.,.3):
            with self.subTest(x=x),self.assertRaises(ValueError):s.units(x)
        self.assertEqual(s.units(0),s.units(2.**-24));self.assertEqual(s.units(0),1024)

    def test_head_channel_maxima_not_different_heads_or_channels(self):
        q,k=bank(),bank();q[0,0,1,0]=-300.;k[0,0,0,1]=500.;k[0,1,0,0]=1000.;q[0,1,2,1]=100.
        r=run(q,k,3);self.assertGreater(r['legacy_global'],16384.);self.assertEqual(r['method'],'per_head_channel');self.assertTrue(r['certified']);self.assertLess(r['cube_upper'],1.)
        # Exact magnitudes for actual dot values, no product-of-global-max assumption.
        q[0,0,0,1]=12.;self.assertLessEqual(6000.,run(q,k,3)['cube_upper'])

    def test_tile_envelope_is_exhaustive_and_includes_padded_queries(self):
        # One channel is nonzero per tile, alternating. Summing a single
        # head's two channel maxima is too loose: no row has both maxima.
        q,k=bank(heads=1,rows=6),bank(heads=1,rows=6)
        q[0,0,:2,0]=100.;q[0,0,2:4,1]=100.;k[0,0,:2,0]=100.;k[0,0,2:4,1]=100.;k[0,0,4:,:]=65000.
        with patch.object(s,'TILE',2):
            r=run(q,k,4);self.assertEqual(r['method'],'per_head_channel_and_tiles');self.assertTrue(r['certified']);self.assertEqual(r['refined_heads'],1);self.assertGreaterEqual(r['cube_upper'],1e4);self.assertLess(r['cube_upper'],10001.)
            self.assertGreater(r['head_channel_upper_seen'],s.LIMIT_QK)
            # Even if only the final padded query escapes, reject before launch.
            q[0,0,5,1]=200.;rejected={}
            with self.assertRaisesRegex(ValueError,'uncertified C79'):run(q,k,4,rejected)
            self.assertFalse(rejected['certified']);self.assertEqual((rejected['worst_head'],rejected['query_tile'],rejected['key_tile']),(0,2,1));self.assertGreater(rejected['cube_upper'],20000.)

    def test_integer_bounds_cover_exact_signed_products(self):
        import random
        gen=random.Random(5145)
        for _ in range(9):
            a=bank(rows=7,heads=3);b=bank(rows=7,heads=3)
            for head in range(3):
                for i in range(7):
                    for j in gen.sample(range(128),24):
                        a[0,head,i,j]=gen.randrange(-90,90)*.125;b[0,head,i,j]=gen.randrange(-80,80)*.25
            ab=run(a,b,4);maximum=0
            for head in range(3):
                aq=a[0,head].tolist();bk=b[0,head,:4].tolist()
                for row in aq:
                    for key in bk:
                        exact=sum(int(x*s.UNIT)*int(y*s.UNIT) for x,y in zip(row,key));maximum=max(maximum,abs(exact))
            self.assertGreaterEqual(Fraction.from_float(ab['cube_upper']),Fraction(maximum,s.UNIT**2))


class OriginalEvidence(unittest.TestCase):
    def test_original_stop_not_a_completed_full_walk(self):
        b=(HERE/'ts58_c89_20261210.json').read_bytes();r=s.prior(b);self.assertFalse(r['completed']);self.assertEqual(r['walks']['first']['layers'][45],{'index':45,'input_sha256':s.STOP})
        with self.assertRaisesRegex(ValueError,'changed original'):s.prior(b+b'\n')
        for old in ('ts58_c79_20261210.json','ts58_c85_20261210.json'):
            with self.assertRaisesRegex(ValueError,'changed original'):s.prior((HERE/old).read_bytes())

    def test_checked_prefix_compares_real_oracles_launches_and_hidden_words(self):
        r=s.prior((HERE/'ts58_c89_20261210.json').read_bytes());old=r['walks']['first']['layers'];live=copy.deepcopy(old[:45]);
        for z in live:z['domain']={'legacy_global':z['score_abs_bound']}
        st=SimpleNamespace(guard=lambda:True,hist=old,checked=0,walk={'layers':live});self.assertTrue(s._Primary.prefix_guard(st));self.assertEqual(st.checked,45)
        for field in ('all_rows_sha256','successful_int8_launches','input_sha256','output_sha256','sample_sha256','reference_sha256','oracle'):
            st.checked=0;bad=copy.deepcopy(live);bad[32][field]=None;st.walk={'layers':bad}
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'prefix mismatch at index 32'):s._Primary.prefix_guard(st)

    def test_bound_all_eight_pins_and_future_registration(self):
        b=s.prev.encode(s.PINS);self.assertEqual(s.review(b,s.core.h(b)),s.PINS);self.assertEqual(len(s.PINS),8)
        for name in s.PINS:
            d=dict(s.PINS);d.pop(name);z=s.prev.encode(d)
            with self.assertRaisesRegex(ValueError,'externally reviewed'):s.review(z,s.core.h(z))
            with self.assertRaisesRegex(ValueError,'unbound'):s.review(z,s.core.h(b))
        with self.assertRaisesRegex(ValueError,'unregistered'):s.registration(SimpleNamespace(CASES={}))
        self.assertEqual(s.core.h((HERE/'c89-admission.json').read_bytes()),s.C89_FILE)
        self.assertEqual(s.core.h((HERE/'c89_primary_join.py').read_bytes()),s.C89_RUNNER)

if __name__=='__main__':unittest.main()
