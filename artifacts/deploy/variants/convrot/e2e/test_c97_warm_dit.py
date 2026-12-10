"""Offline C97 hold/measurement contracts. Never runs C92/C97 on the target."""
import copy,hashlib,json
from pathlib import Path
from unittest.mock import patch,Mock
import unittest
from . import c97_warm_dit as m

class WarmDiT(unittest.TestCase):
    def test_original_failed_c92_holds_before_model(self):
        d=json.loads((Path(__file__).parent/'ts58_c92_20261210.json').read_bytes());self.assertFalse(d['completed']);self.assertEqual(d['actual_full_returns'],0)
        with self.assertRaisesRegex(ValueError,'HOLD'):m.check_c92(d)
        bogus=d|dict(completed=True,phase='two_audited_primary_returns',actual_full_returns=2,successful_int8_launches=5200,total_raw_fa_launches=100)
        with self.assertRaises((ValueError,KeyError)):m.check_c92(bogus)
        self.assertTrue(d['walks']['first']['layers'][45]['domain']['certified']);self.assertFalse(d['walks']['first']['layers'][45]['oracle']['passed'])

    def test_c93_witness_pass_not_equivalent_to_stack_acceptance(self):
        r=json.loads((Path(__file__).parent/'ts58_c93_20261210.json').read_bytes());m.check_c93(r)
        r['witness_verdict']['candidate_witnesses_qualified']=False
        with self.assertRaisesRegex(ValueError,'C93 witnesses'):m.check_c93(r)
        self.assertRaises(ValueError,m.check_c93,dict( run_id='c92'))

    def test_pin_manifest_externally_bound_and_duplicate_refused(self):
        good={**m.SCAN_PINS,'c92_gate':'0123456789abcdef'*4,'c92_receipt':'9876543210abcdef'*4};raw=json.dumps(good).encode();pin=lambda b:hashlib.sha256(b).hexdigest()
        self.assertEqual(m.admission(raw,pin(raw)),good)
        wrong=json.dumps(good|dict(c93_gate=good['c92_gate'])).encode()
        for buf,key in [(raw,good['c93_receipt']),(wrong,pin(wrong)),(raw+b'\n',pin(raw))]:
            with self.assertRaises(ValueError):m.admission(buf,key)
        dup=raw[:-1]+b',"c92_gate":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}'
        with self.assertRaisesRegex(ValueError,'duplicate'):m.admission(dup,pin(dup))

    def test_conservative_global_and_equality_edge_require_refinement(self):
        # Half 1, 128: raw mathematical maximum exactly 16384. Must refine,
        # NOT accept because the nominal product meets the limit equality.
        z,qs,k=m.primary_bound([0,0x3c00,0x5800,0x7bff,0]);self.assertEqual(qs*k*128,16384.);self.assertGreater(z,16384)
        y,_,_=m.primary_bound([0,0,0,0,0]);self.assertGreater(y,0);self.assertLess(y,1)
        for bad in ([31745,0,0,0,0],[0,0,0,0x7c00,0],[0,0,0,0,0x7fff],[0,0,-1,0,0],[0.,0,0,0,0]):
            with self.assertRaises(ValueError):m.primary_bound(bad)

    def test_slow_certificate_uses_actual_matrices_each_call(self):
        import torch as t
        q=t.ones((1,1,2,128),dtype=t.float16);k=q+1;v=q+2;scan=Mock();scan.read.return_value=[0,0x3c00,0x5800,0,0]
        def inspect(torch,scaled,ks,auth,report,*,live):
            self.assertIs(ks,k);self.assertTrue(torch.equal(scaled,(q*m.core.raw.q65.SCALE)));self.assertEqual(live,12990);report.update(certified=True,method='per_head_channel',cube_upper=15000)
        with patch.object(m.cert,'certify',side_effect=inspect) as exact:
            for _ in range(2): y,d=m.checked_domain(t,q,k,v,scan,lambda:True);self.assertTrue(d['certified']);self.assertEqual(d['method'],'per_head_channel')
            self.assertEqual(scan.read.call_count,2);self.assertEqual(exact.call_count,2)
            scan.read.return_value=[0,0,0,0x7c00,0]
            with self.assertRaises(ValueError):m.checked_domain(t,q,k,v,scan,lambda:True)
            self.assertEqual(exact.call_count,2)

    def test_three_real_samples_and_no_substitution_by_warmup(self):
        w={'per_layer_word_audit':True,'wall_ns':1000};s={'per_layer_word_audit':False,'wall_ns':100,'int8_launches':2600,'fa_launches':50,'guard_launches':50,'h2d_bytes':m.H2D};d={m.PASS[0]:w,**{p:dict(s,wall_ns=100+i*2) for i,p in enumerate(m.PASS[1:])}}
        result=m.summary(d);self.assertEqual(result['median_s'],102/1e9);self.assertFalse(result['warmup_in_median']);self.assertFalse(result['per_request_P95_available'])
        for change in [dict(guard_launches=49),dict(h2d_bytes=m.H2D-1),dict(per_layer_word_audit=True)]:
            with self.assertRaises(ValueError):m.summary(d|{'warm_3':s|change})
        d.pop('warm_2');self.assertRaises(ValueError,m.summary,d)

if __name__=='__main__':unittest.main()
