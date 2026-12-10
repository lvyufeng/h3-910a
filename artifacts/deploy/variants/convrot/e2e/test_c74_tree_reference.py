"""Reference arithmetic and frozen original device evidence for round 45."""
from pathlib import Path
import json,hashlib,unittest
from . import c72_stable_reference as s,c74_tree_reference as t74
try:
 import torch
 import numpy as np
except ImportError:torch=np=None
P=Path(__file__).parent

def load(k):return json.loads((P/('ts58_'+k+'_20261210.json')).read_bytes())

class History(unittest.TestCase):
 def test_shape_of_reciprocal_tail_matches_five_of_twelve(self):
    r=load('c71');self.assertEqual(r['disposition'],'REJECT_PRIMARY_FA');ids=[i for h,i in r['anchors'] if i%112>=96];self.assertEqual(ids,[111,1790,12989,12990,12991]);self.assertEqual(len(ids)*128,640)
    for key,z in r['cases'].items():
     for how in ('clean','poison'):
      q=z[how];self.assertEqual(q['physical_input_spots']['v']['differences'],0);self.assertEqual(q['raw_to_nd_sample_diffs'],0);self.assertEqual(q['lse']['violations'],0);self.assertEqual(q['oracle']['violations'],647 if key.startswith('block0') else 640)
 def test_cold_fail_controlled_raw_pass_but_restoration_differs(self):
    r=load('c64');cmp=r['comparison'];self.assertTrue(r['completed'] and r['cold_stock_uniform']['matches_c58_all_zero']);self.assertTrue(cmp['fully_fenced_raw_nz_gate'] and cmp['physical_prelaunch_audit_complete'] and cmp['fully_fenced_wrapper_vs_raw_exact']);self.assertFalse(cmp['exact_baseline_restoration']);self.assertIsNone(r['fa_kernel_pins']);self.assertEqual(r['actual_fa_calls'],37)
 def test_tail_fix_head_to_head_with_real_residual_errors(self):
    r=load('c75');self.assertTrue(r['completed'] and r['control_rejected']);self.assertFalse(r['oracle_passed']);self.assertIsNone(r['artifact']);self.assertEqual(r['build']['actual_rec_calls'],[['float32',112]]*3)
    for name,z in r['cases'].items():
     real=name.startswith('block0');self.assertEqual(z['baseline']['clean']['sample']['violations'],1031 if real else 1024);self.assertEqual(z['candidate']['clean']['sample']['violations'],10 if real else 0)
     for mode in ('clean','poison','repeat'):
      a=z['candidate'][mode];self.assertTrue(a['repeat_or_poison_exact']);self.assertEqual(a['lse']['violations'],0);self.assertEqual(a['all_live_half_words'],93112320)
      if real:self.assertEqual(a['sample']['violations_per_anchor'],[7,3]+[0]*16)
      else:self.assertEqual(a['full_live_analytic_violations'],0)
 def test_c70_synthetic_does_not_claim_native_decoder(self):
    r=load('c70');self.assertTrue(r['fenced_synthetic_replay_passed'] and r['distinct_reinitialized_scratch']);self.assertFalse(r['model_weights_loaded'] or r['completed'] or r['decoder_enrolled']);self.assertEqual(r['error'],'unexpected source SHA: set_env.sh')
 def test_actual_hidden_repeated_but_refiner_rejected(self):
    r=load('c73');self.assertEqual(r['actual_hidden']['words_sha256'],load('c67')['actual_hidden']['words_sha256']);self.assertEqual(r['disposition'],'REJECT_FOR_PROMOTION');self.assertTrue(r['analytic_fixture']['passed']);self.assertEqual([z['checks']['normal']['violations'] for z in r['attention_oracles'].values()],[0,11]);self.assertTrue(all(z['checks']['normal']['components']==1664 and z['echo_live_word_differences']==z['poison_live_word_differences']==0 for z in r['attention_oracles'].values()))
 def test_reference_drift_not_performance_evidence(self):
    r=load('c72');s.verify_old((P/'ts58_c68_20261210.json').read_bytes());x=r['synthetic']['uniform'];self.assertTrue(x['strict_matches_analytic']);self.assertEqual(x['repeat_wrong_f32_words'],1088);self.assertLess(x['repeat_max_abs'],2e-7);self.assertNotIn('real_passes',r)
 def test_wide_candidate_sample_accuracy_is_not_full_repeat(self):
    r=load('c74');self.assertFalse(r['completed']);a,b=(r['real_passes'][k] for k in ('first','warm'));self.assertEqual(a['oracle']['raw_sha256'],b['oracle']['raw_sha256']);self.assertEqual(a['oracle']['violations'],0);self.assertNotEqual(a['all_fp16_attention_sha256'],b['all_fp16_attention_sha256']);self.assertEqual(r['real']['repeat_wrong_f32_words'],0);self.assertEqual(r['real']['tree_vs_reduction_violations'],0)

@unittest.skipUnless(torch is not None,'CPU torch unavailable')
class Oracle(unittest.TestCase):
 def test_tree_odd_and_even(self):
    for h,w in ((1,1),(3,17),(6,8),(12,11)):
     x=torch.arange(h*w,dtype=torch.float32).view(h,w)-3
     for axis in (0,1):self.assertTrue(torch.equal(t74.tree(torch,x,axis),x.sum(axis)))
 def test_arbitrary_q_and_all_valid_keys(self):
    rng=torch.Generator().manual_seed(815);q,k,v=[torch.randn(1,2,19,16,generator=rng).half() for _ in range(3)];anchors=((0,0),(1,18));z=t74.fixed(torch,q,k,v,anchors,17,.25);want=[]
    for h,i in anchors:
     qq=(q[0,h,i]*.25).double();wt=((qq*k[0,h,:17].double()).sum(-1)).softmax(0);want.append((wt[:,None]*v[0,h,:17].double()).sum(0))
    torch.testing.assert_close(z.double(),torch.stack(want),rtol=2e-6,atol=5e-7);v[:,:,17:,:].fill_(60000);self.assertTrue(torch.equal(z,t74.fixed(torch,q,k,v,anchors,17,.25)))
 def test_c72_allows_neither_bad_analytic_nor_changed_real(self):
    a=np.ones((12,128),dtype='<f4');same=hashlib.sha256(a).hexdigest()
    self.assertIs(s.adjudicate(np,'uniform',a,a,'0'*64,{},a),a)
    with self.assertRaisesRegex(ValueError,'not analytic'):s.adjudicate(np,'uniform',a,a,same,{},a+2)
    with self.assertRaisesRegex(ValueError,'real C65'):s.adjudicate(np,s.p.KEY,a,a,'0'*64,{})
    b=a.copy();b.flat[3]+=1
    with self.assertRaisesRegex(ValueError,'not repeatable'):s.adjudicate(np,s.p.KEY,a,b,same,{})

if __name__=='__main__':unittest.main()
