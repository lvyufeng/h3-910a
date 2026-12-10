"""Offline math and failure-provenance tests. No target run, fabricated pass, or transfer."""
from decimal import Decimal,localcontext
from pathlib import Path
import json
import unittest

from . import c85_compensated_short as s


class EnclosedReference(unittest.TestCase):
    def test_range_reduced_interval_against_95_digit_decimal(self):
        import numpy as np
        x=np.array([0.,-1e-14,-1.,-22.,-127.999,-128.,np.nextafter(-128.,-np.inf),-1536.,-1.e7],dtype='<f8')
        lo,hi=s.negexp(x)
        with localcontext() as c:
            c.prec=95
            for p,a,b in zip(x,lo,hi):
                expected=Decimal.from_float(float(p)).exp();self.assertLessEqual(Decimal.from_float(float(a)),expected);self.assertLessEqual(expected,Decimal.from_float(float(b)))
        with self.assertRaises(ValueError):s.negexp(np.array([.125]))

    def test_signed_softmax_and_cancellation_bounds_cover_decimal(self):
        import numpy as np
        rng=np.random.default_rng(825);k=rng.normal(0,2,(19,128)).astype('<f2');q=rng.normal(size=128).astype('<f2');v=rng.normal(0,500,(19,128)).astype('<f2');v[:,0]=np.linspace(-65000,65000,len(k)).astype('<f2')
        lower,upper,_,_=s.certify(q,k,v)
        with localcontext() as ctx:
            ctx.prec=95;dec=lambda x:Decimal.from_float(float(x));scores=[sum(dec(cc)*dec(qq) for cc,qq in zip(kk,q)) for kk in k];weights=[(z-max(scores)).exp() for z in scores]
            for i in (0,1,63,127):
                answer=sum(w*dec(val) for w,val in zip(weights,v[:,i]))/sum(weights);self.assertLessEqual(dec(lower[i]),answer);self.assertLessEqual(answer,dec(upper[i]));self.assertLess(upper[i]-lower[i],1e-6)

    def test_legacy_accounting_and_all_three_candidate_thresholds(self):
        import numpy as np
        import torch as t
        rng=np.random.default_rng(85);k=rng.normal(0,1,(1001,128)).astype('<f2');q=(rng.normal(0,.1,128)).astype('<f2');v=rng.normal(size=(1001,128)).astype('<f2');lo,hi,cs,vals=s.certify(q,k,v)
        for fixed in (False,True):
            ref=s.stages(t,*map(t.from_numpy,(q,k,v)),fixed);audit=s.row_audit(ref,cs,vals,lo,hi);self.assertEqual(audit['budget_violations'],0);self.assertLess(audit['share'],s.LEGACY_SHARE)
            bad=ref[:-1]+(ref[-1].copy(),);bad[-1][31]+=1.;a=s.row_audit(bad,cs,vals,lo,hi);self.assertGreater(a['budget_violations'],0);self.assertGreater(a['share'],s.LEGACY_SHARE)
        z=((lo+hi)*.5).astype('<f2')[None,:];self.assertTrue(s.interval_errors(z,lo[None,:],hi[None,:])['passed']);z[0,3]+=.125;self.assertFalse(s.interval_errors(z,lo[None,:],hi[None,:])['passed'])

    def test_exact_c82_failure_and_candidate_immutability(self):
        p=Path(__file__).with_name('ts58_c82_20261210.json');r=json.loads(p.read_bytes());rows=s.prior(p.read_bytes());self.assertEqual(len(rows),32);self.assertEqual(s.prefix_digest(rows),s.PREFIX);self.assertEqual(s.IN_ALL,r['fixture_all_sha256']);self.assertEqual(s.encode(rows[0]),s.encode(r['walks']['clean_and_poison']['layers'][0]));self.assertEqual(s.REF_D2H,6453792)
        self.assertEqual(s.sha(Path(s.old.__file__).read_bytes()),s.SOURCE82);self.assertEqual(s.old.TOL,(.002,.005,.02));self.assertEqual(s.old.ANCHORS[-1],(55,1023))
        for raw,sha in [(p.read_bytes(),s.PRIOR),(s.encode({'run_id':s.RUN}),s.sha(s.encode({'run_id':s.RUN}))), (p.read_bytes(),None)]:
            with self.assertRaises((KeyError,ValueError)):s.for_successor(raw,sha)


if __name__=='__main__':unittest.main()
