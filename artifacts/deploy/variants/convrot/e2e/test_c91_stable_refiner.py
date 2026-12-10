"""CPU/mock tests only. Do not claim any C91 hardware execution or parity."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import hashlib,json,unittest
from . import c91_stable_refiner as s

HERE=Path(__file__).resolve().parent

class StableRefiner(unittest.TestCase):
    def test_identity_and_public_failure_binding(self):
        raw=(HERE/'ts58_c87_20261210.json').read_bytes();env={'H3_C87_RECEIPT_SHA256':s.P87};r=s.prior(raw,env);self.assertFalse(r['passes']['repeat']['linear_io'][s.FAULT]['same_output_as_first']);self.assertEqual(hashlib.sha256((HERE/'c87_conditioning_join.py').read_bytes()).hexdigest(),s.J87)
        with self.assertRaises(ValueError):s.prior(raw+b' ',env)
        with self.assertRaises(ValueError):s.prior(raw,{})

    def test_all_eight_shapes_and_fixed_coverage(self):
        self.assertEqual(set(s.SITES),set(s.joined.LINEARS)-{'condition_proj'});self.assertEqual(len(s.SITES),8)
        for name,(n,k) in s.SITES.items():
            a=s.anchors(n);self.assertEqual(len(set(a)),24);self.assertTrue(all(0<=r<734 and 0<=c<n for r,c in a));self.assertEqual({r for r,c in a},set(s.QROWS));self.assertEqual(k%256,0);self.assertEqual(n%256,0)
            cols={c for _,c in a}
            if name.endswith('qkv_proj'):self.assertTrue({0,7167,7168,14335,14336,21503}<=cols)
            if name.endswith('fc1'):self.assertTrue({0,14335,14336,28671}<=cols)

    def test_auxiliary_retains_real_bf16_words_then_refuses_changed_site(self):
        import torch as t
        root=Path.cwd();name=s.FAULT
        class Base:
            def __init__(self):self.report={'linear_gates':{}}
        lane=NS(word_store=lambda t,x:x.to(t.bfloat16).view(t.int16))
        ref=NS(_Weights=Base,lane=lane,__file__=str(root/'text_refiner.py'));proof={};memory={};saved=[]
        val=t.ones((2,8),dtype=t.float32)
        def candidate(t,ref,w,name,x,auth,p):
            p.update(all_anchors_passed=True,checked=[{'passed':True}],wide_calls=2);return x
        with patch.object(s.joined,'__file__',str(root/'c87_conditioning_join.py')),patch.object(s,'M',2),patch.dict(s.SITES,{name:(8,4)}),patch.object(s,'stable_linear',side_effect=candidate),s.fixed_sites(t,ref,root,lambda:True,lambda n,z:saved.append(n),proof,memory):
            one=ref._Weights();self.assertIs(one.linear(name,val),val);self.assertEqual(memory[name].numel(),16);self.assertTrue(t.equal(memory[name],torch_words:=val.bfloat16().view(t.int16)));two=ref._Weights();self.assertIs(two.linear(name,val),val);self.assertFalse(memory);self.assertEqual(proof[name][-1]['repeat_different_words'],0);self.assertEqual(len(saved),2)
            with self.assertRaisesRegex(ValueError,'too many'):two.linear(name,val)
        self.assertIs(ref._Weights,Base);proof={};memory={}
        with patch.object(s.joined,'__file__',str(root/'c87_conditioning_join.py')),patch.object(s,'M',2),patch.dict(s.SITES,{name:(8,4)}),patch.object(s,'stable_linear',side_effect=candidate):
            with self.assertRaisesRegex(ValueError,'full-word repeat mismatch'):
                with s.fixed_sites(t,ref,root,lambda:True,lambda *args:None,proof,memory):
                    ref._Weights().linear(name,val);ref._Weights().linear(name,val+1.)
        self.assertIs(ref._Weights,Base);self.assertEqual(proof[name][1]['repeat_different_words'],16);self.assertFalse(proof[name][1].get('passed',False))

    def test_no_pass_on_missing_site_or_ambiguous_dot(self):
        complete={}
        for name,(n,k) in s.SITES.items():
            a=dict(passed=True,all_anchors_passed=True,all_output_words_sha256='f'*64);complete[name]=[a,dict(a,repeat_different_words=0,repeat_compared_words=734*n)]
        s.checked_all(complete,{})
        with self.assertRaises(ValueError):s.checked_all(complete,{s.FAULT:object()})
        complete[s.FAULT][1]['all_anchors_passed']=False
        with self.assertRaises(ValueError):s.checked_all(complete,{})

    def test_no_bias_in_stable_refiner_body_and_no_skipping_fixed_output(self):
        import torch as t
        x=t.zeros((1,1));weights=NS(expected={s.FAULT+'.weight':s.SITES[s.FAULT],s.FAULT+'.bias':(1,)},dev=t.device('cpu'))
        class Fake:
            @staticmethod
            def device(name):return t.device('cpu')
        with self.assertRaisesRegex(ValueError,'unadmitted non-condition linear'):s.stable_linear(Fake,None,weights,s.FAULT,x,lambda:True,{})

if __name__=='__main__':unittest.main()
