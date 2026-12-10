"""C115 offline regression tests; no checkpoint, no native CANN workload."""
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
import unittest
import numpy as np
import torch as t
from . import c115_audio_repeat as m

class DeterministicAudio(unittest.TestCase):
    def test_original_nonrepeat_is_not_a_pointwise_bound(self):
        b=(Path(__file__).parent/'ts58_c111_20261210.json').read_bytes();r=m.prior(b);self.assertTrue(r['c111_pointwise_error_unknown']);self.assertNotEqual(*r['pcm_hashes']);self.assertRaises(ValueError,m.prior,b+b' ');self.assertNotIn('e2e20261210c109',m.PARENTS);self.assertEqual((m.LIMIT,m.MARGIN),(900,1040))

    def test_bound_all_matrix_axes_and_all_c106_controls(self):
        calls=[]
        def cube(tt,a,b):
            self.assertLessEqual(a.shape[0],m.MT);self.assertLessEqual(b.shape[1],m.NT);self.assertLessEqual(a.shape[1],m.KT);self.assertTrue(a.is_contiguous());self.assertTrue(b.T.is_contiguous());calls.append((tuple(a.shape),tuple(b.shape)));return a.float()@b.float()
        aa=(t.arange(2064*16).reshape(2064,16)%9).half();bb=(t.arange(16*272).reshape(16,272)%7).half();self.assertTrue(t.equal(m.panels(t,aa,bb,cube),aa.float()@bb.float()));self.assertEqual(len(calls),4);r={};m.old.check_controls(t,t.device('cpu'),lambda tt,a,b:m.panels(tt,a,b,cube),lambda:True,r);self.assertEqual(sum(z['passed'] for ca in r['candidate_controls'].values() for z in ca.values()),16)

    def test_original_weight_norm_domain_and_interface(self):
        v=(t.arange(21*7*3).reshape(21,7,3)%37-18).float()/31;g=t.linspace(.1,3.,21).reshape(21,1,1);w,n=m.norm0(t,v,g,0,True);nx=t.linalg.vector_norm(v,dim=(1,2),keepdim=True);t.testing.assert_close(w,v*(g/nx));t.testing.assert_close(n,nx);self.assertTrue(t.equal(w,m.norm0(t,v,g,0,False)));self.assertRaises(ValueError,m.norm0,t,v,g,1,False);self.assertRaises(ValueError,m.norm0,t,v*0,g,0,False)

    def test_pcm_counts_raw_bits_and_true_source_samples(self):
        a=np.zeros(m.base.PCM,'<f4');a[0,0,11]=1;a[0,1,99]=-2;b=a.copy();b[0,0,11]=np.nextafter(np.float32(1),np.float32(2));b[0,1,99]=np.float32(4);b[0,1,100]=np.float32(-0.);r=m.pcm_delta(a,b);self.assertEqual([v['different_words'] for v in r['channels']],[1,2]);self.assertEqual(r['overall']['different_words'],3);self.assertEqual(r['overall']['max_abs'],6.);self.assertEqual(r['overall']['first_difference']['index'],[0,0,11]);self.assertEqual(r['overall']['max_difference']['index'],[0,1,99]);self.assertEqual(m.pcm_delta(a[:,::-1],a[:,::-1].copy())['overall']['different_words'],0)

    def test_first_producer_before_propagation_and_live_duplicate(self):
        x=t.tensor([1.,2.,3.]);a=m.Trace(t);b=m.Trace(t,a);records={};f=t.ops.aten.sin.default;g=t.ops.aten.add.Tensor
        for trace,drift in ((a,False),(b,True)):
            y=x.sin();y[1]+=float(drift)*.125
            alert=trace.event('decoder.activation',str(f),trace.signature(f,(x,),{}),trace.outputs(f,y));z=y+y;trace.event('decoder.residual',str(g),trace.signature(g,(y,y),{}),trace.outputs(g,z))
            if alert:
                records.update(alert);d=trace.retained_diff(y,alert)[0];self.assertEqual(d['different_words'],1);self.assertAlmostEqual(d['max_abs'],.125,delta=1e-7);rr=m.duplicate(t,f,(x,),{},None,y,None,lambda:True,lambda fun,args,kw:fun(*args,**kw));self.assertEqual(rr['outputs'][0]['different_words'],1)
        r=b.finish();self.assertEqual(r['mismatches'],2);self.assertEqual(r['first_same_input_producer']['module'],'decoder.activation');self.assertEqual(r['first_divergence']['index'],0);self.assertTrue(records['same_inputs']);self.assertEqual(a.outputs(t.ops.aten.empty.memory_format,x),[('uninitialized_allocation','torch.float32',(3,))]);self.assertEqual(a.signature(t.ops.aten.copy_.default,(x,x),{}),a.signature(t.ops.aten.copy_.default,(x*0,x),{}))

    def test_complete_fp32_receptive_field_on_duplicate_at_faulty_index(self):
        x=t.arange(2*4*20).reshape(2,4,20).float()/32;w=t.arange(4*2*5).reshape(4,2,5).float()/128;b=t.arange(4).float();args=(x,w,b,3,2,2,True,1,2);y=t.nn.functional.conv_transpose1d(x,w,b,stride=3,padding=2,dilation=2,output_padding=1,groups=2);j=(1,2,7);proof=m.anchor_ref(t,args,y,j);self.assertTrue(proof['passed']);self.assertGreater(proof['full_terms'],0);y[j]+=1;self.assertFalse(m.anchor_ref(t,args,y,j)['passed'])

    def test_symmetric_real_dispatch_framework_trace_without_model_weights(self):
        class Tiny(t.nn.Module):
            def forward(self,x):return x.sin()+x
        model=NS(model=Tiny());x=t.tensor([.1,.2]);first=None
        for _ in range(2):
            tr=m.Trace(t,first);row={}
            with m.observed(t,model,tr,None,lambda:True,row,lambda *a:None):y=model.model(x)
            self.assertTrue(t.equal(y,x.sin()+x));self.assertEqual(tr.finish()['mismatches'],0);self.assertEqual([v[1] for v in tr.events],['module.enter','aten.sin.default','aten.add.Tensor','module.return']);first=tr

if __name__=='__main__':unittest.main()
