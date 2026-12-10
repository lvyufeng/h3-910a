"""CPU-only C87 admission, joined projection routing, and drift attribution tests."""
import copy
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch
from . import c87_conditioning_join as j

HERE=Path(__file__).resolve().parent

def receipt(n):return (HERE/f'ts58_c{n}_20261210.json').read_bytes()

class JoinedTests(unittest.TestCase):
    def test_real_c84_is_limited_projection_gate(self):
        raw=receipt(84);base=json.loads(receipt(67));r=j.admitted(raw,{'H3_C84_RECEIPT_SHA256':j.C84},base)
        self.assertEqual(r['compared_bf16_words'],734*5376);self.assertTrue(j._output_station(r['legs']['candidate']['output']));self.assertFalse(j._output_station(base['refiner']['stations']['condition_projection']))
        with self.assertRaisesRegex(ValueError,'receipt changed'):j.admitted(raw+b' ',{'H3_C84_RECEIPT_SHA256':j.C84},base)
        self.assertEqual(hashlib.sha256((HERE/'c84_condition_projection.py').read_bytes()).hexdigest(),j.PINS['c84_condition_projection.py'])

    def test_anchors_require_nearest_bf16_bounds_and_unique_coverage(self):
        p=json.loads(receipt(84))['legs']['candidate'];j._check_dots(p)
        for change in ('repeated','ambiguous','upper','observed'):
            q=copy.deepcopy(p);a=q['anchors'][0]
            if change=='repeated':q['anchors'][1]=dict(a)
            elif change=='ambiguous':a['nearest_unambiguous']=False
            elif change=='upper':a['abs_error_upper']=a['abs_rel_bound']+1.
            else:a['observed_bf16']^=1
            with self.subTest(change=change),self.assertRaises(ValueError):j._check_dots(q)

    def test_report_distinguishes_site_drift_from_changed_inputs(self):
        old={'mlp':{'input_fp32_bytes_sha256':'a','output_fp32_bytes_sha256':'b'}}
        same_input={'input_fp32_bytes_sha256':'a','output_fp32_bytes_sha256':'c'}
        with self.assertRaisesRegex(ValueError,'same-input projection result'):j._compare_site('mlp',old,same_input)
        self.assertIs(same_input['changed_output_with_identical_input'],True)
        new_input={'input_fp32_bytes_sha256':'z','output_fp32_bytes_sha256':'c'}
        with self.assertRaisesRegex(ValueError,'upstream input'):j._compare_site('mlp',old,new_input)
        self.assertIs(new_input['changed_output_with_identical_input'],False)

    def test_join_routes_same_checked_object_not_cached_or_native_result(self):
        r=json.loads(receipt(84));leg=r['legs']['candidate'];calls=[];clean=object();x=object();qualified=dict(projection_input=r['projection_input'],legs={'candidate':leg})
        class Native:
            def __init__(self):self.report={'tensors':{},'linear_gates':{}}
            def linear(self,name,x):calls.append(('native',name,x));return x
        def fixed(t,weights,xx,auth,proof):
            self.assertIs(xx,x);calls.append(('fixed',xx));proof.update(copy.deepcopy(leg));weights.report['tensors']=leg['tensors'];return clean
        @contextmanager
        def sub(*args):yield
        root=Path.cwd();ref=NS(__file__=str(root/'text_refiner.py'),_Weights=Native,_stage=lambda t,y:r['projection_input'] if y is x else leg['output'])
        with patch.object(j.attention,'__file__',str(root/'c78_short_refiner.py')),patch.object(j.attention,'substitute',side_effect=sub),patch.object(j.projection,'fixed',side_effect=fixed),patch.object(j,'_digest',return_value='input-or-output-digest'):
            with j.joined_sites(None,ref,root,lambda:True,qualified,{}, {},None,Mock(),'first',{},{}):
                w=ref._Weights();out=w.linear('condition_proj',x);self.assertIs(out,clean);self.assertIs(w.linear(j.LINEARS[1],out),clean)
            self.assertIs(ref._Weights,Native);self.assertEqual(calls,[('fixed',x),('native',j.LINEARS[1],clean)])
            with patch.object(ref,'_stage',lambda t,y:r['projection_input'] if y is x else {'shape':[734,5376],'bf16_words_sha256':'wrong'}),self.assertRaisesRegex(ValueError,'not admitted'):
                with j.joined_sites(None,ref,root,lambda:True,qualified,{}, {},None,Mock(),'first',{},{}):ref._Weights().linear('condition_proj',x)
            self.assertIs(ref._Weights,Native)

    def test_refiner_sites_exact_order_and_attn_replay_gates(self):
        rr=json.loads(receipt(78))['passes']['first']['refiner'];j._gate_attention(rr,'first')
        with self.assertRaisesRegex(ValueError,'across complete passes'):j._gate_attention(rr,'repeat')
        rr=copy.deepcopy(rr)
        for site in rr['candidate_attention'].values():site['legs']['normal']['priorpass_live_word_diffs']=0
        j._gate_attention(rr,'repeat');rr['candidate_attention']['0']['legs']['poison']['live_word_diffs_vs_normal']=1
        with self.assertRaisesRegex(ValueError,'repeat/poison'):j._gate_attention(rr,'repeat')
        self.assertEqual(len(set(j.LINEARS)),9);self.assertEqual(set(rr['stations']),j.STATIONS)

if __name__=='__main__':unittest.main()
