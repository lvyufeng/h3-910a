"""C121 offline mathematical/dispatch regression. No device or model weights."""
import copy,json,runpy,sys,unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
from . import c121_request_fused_steps as m
E=Path(__file__).resolve().parent

def receipt(k):return (E/f'ts58_{k}_20261210.json').read_bytes()

class Recovery(unittest.TestCase):
    def test_actual_c119_negative_and_step0_update_not_two_model_returns(self):
        r=m.check_failure(receipt('c119'));self.assertFalse(r['completed']);self.assertEqual((r['actual_positive_model_returns'],r['sampler_updates']),(1,1));s0,s1=r['steps'];self.assertEqual(tuple(v['sha256'] for v in s0['next_targets']),m.UPDATED);self.assertEqual(m.digest_json(s1['walk']['layers'][:37]),m.PREFIX);b=s1['walk']['layers'][37];self.assertEqual(b['input_sha256'],m.INGRESS);self.assertEqual(b['tree']['violations'],1);self.assertNotIn('vector',b);self.assertNotIn('output_sha256',b)
        with self.assertRaisesRegex(ValueError,'different C119 negative'):m.check_failure(receipt('c112'))
        self.assertEqual(m.reviewed((E/'c121-admission.json').read_bytes()),m.PLAN)
        with self.assertRaisesRegex(ValueError,'wrong C121 recovery plan'):m.reviewed((E/'c121-admission.json').read_bytes().replace(b'"first_fused_index":37',b'"first_fused_index":45'))

    def test_physically_observed_nondeterministic_vector_still_must_pass(self):
        a=json.loads(receipt('c112'))['walk']['layers'];b=m.check_failure(receipt('c119'))['steps'][0]['walk']['layers'];z=[m.replay(u,v) for u,v in zip(a,b,strict=True)];self.assertEqual(len(z),50);self.assertTrue(all(q['original_vector_reference_sha256']!=q['fresh_vector_reference_sha256'] and q['original_vector']!=q['fresh_vector'] for q in z));self.assertTrue(all(x['sample_sha256']==y['sample_sha256'] and x['tree']==y['tree'] for x,y in zip(a,b)))
        for k in ('sample_sha256','reference_sha256','input_sha256','output_sha256','all_rows_sha256'):
            x=copy.deepcopy(a[0]);x[k]='9'*64
            with self.subTest(k=k),self.assertRaisesRegex(ValueError,'deterministic C119 replay drift'):m.replay(x,b[0])
        for oracle in ('vector','tree'):
            x=copy.deepcopy(a[3]);x[oracle]['passed']=False
            with self.assertRaisesRegex(ValueError,'unqualified replay oracle'):m.replay(x,b[3])

    def test_actual_c109_qualification_and_exact_sources(self):
        a=m.fused.accepted109(receipt('c109'),json.loads(receipt('c100')));self.assertTrue(a['oracle']['passed']);self.assertTrue(a['secondary_oracle']['passed']);self.assertEqual(a['lse_oracle']['violations'],0);self.assertEqual(m.w.sh(receipt('c113')),m.QUAL['receipt']);self.assertEqual(m.w.sh(receipt('c119')),m.FAIL['receipt'])
        for name,h in m.SOURCE.items():self.assertEqual(m.w.sh((E/name).read_bytes()),h)
        for f in (m.w.condition,m.w.originals,m.old.load):self.assertIs(m.local(f).__code__,f.__code__);self.assertEqual(m.local(f).__globals__['ROOT'],m.ROOT);self.assertNotEqual(f.__globals__['ROOT'],m.ROOT)

    def test_coordinates_not_largest_absolute_residual_match_two_refs(self):
        import numpy as np
        g=np.zeros((26,128),np.float32);g[0,0]=1000.;a=g.astype(np.float16);a[0,0]=1001.;a[19,73]=-.003;alt=g.copy();alt[19,73]=.001
        d=m.details(a,(g,alt));self.assertEqual(len(d['tree']),1);self.assertEqual(len(d['vector']),1);row=d['tree'][0];self.assertEqual((row['head'],row['query'],row['channel']),(*m.core.ANCHORS[19],73));self.assertAlmostEqual(row['limit'],.002);self.assertLess(row['signed_error'],0);self.assertNotEqual(d['tree'][0]['reference'],d['vector'][0]['reference'])

    def tiny(self,i,*,break_clean=False,break_poison=False):
        # Exercise actual step1_layer orchestration while replacing only native
        # raw-object/domain and costly full-key refs with CPU fixtures. Keep the
        # actual 26x128 sample metrics, finite/threshold gates, mask+hash logic.
        import torch as t,numpy as np
        q=t.zeros((1,1,28,128),dtype=t.float16);k=t.zeros_like(q);v=t.zeros_like(q);truth=t.ones_like(q);wrong=truth.clone();wrong[0,0,13,11]=1.02;op=NS(handle=2,fused=3,guard=lambda:True,buf={'l':t.ones((1,1,28))});calls=[];buf=t.empty_like(q);row={'index':i,'input_sha256':m.INGRESS};anchors=tuple((0,j) for j in range(26));ref=np.ones((26,128),dtype=np.float32);refs=(ref,ref.copy())
        def domain(op,q,k,v,pad,row):row['domain']={'certified':True};return q
        def raw(op,handle,sym,s,k,v):
            poisoned=bool((k[:,:,26:]==64).all());calls.append((handle,poisoned));buf.copy_(wrong if (handle==2 and i==37) or (handle==3 and break_clean) or (poisoned and break_poison) else truth);op.buf['l'].fill_(1.);return buf
        def hashes(t,y,l):return (m.core.h(y.numpy()),m.core.h(l.numpy()))
        target=dict(domain={'certified':True},tree=m.pack_scores(m.scores(wrong[0,0,:26].numpy(),refs))['tree']);status=None
        with ExitStack() as stack:
            for obj,key,val in ((m.core,'ANCHORS',anchors),(m.core,'L',26),(m.fused,'domain',domain),(m.fused,'raw_call',raw),(m,'full_refs',lambda *a:refs),(m,'reference_lse',lambda *a:np.ones(26,dtype=np.float32)),(m.fused.site.old,'whole_stats',hashes)):
                stack.enter_context(patch.object(obj,key,val))
            try:y=m.step1_layer(t,op,i,q,k,v,2,row,target)
            except ValueError as exc:status=str(exc);y=None
        return calls,row,y,status,truth,buf

    def test_branch_boundary_and_no_failed_raw_output_is_consumed(self):
        for idx,native in ((36,[(2,False)]),(37,[(2,False),(3,False),(3,True)]),(38,[(3,False),(3,True)]),(49,[(3,False),(3,True)])):
            calls,row,y,status,gold,storage=self.tiny(idx);self.assertIsNone(status);self.assertEqual(calls,native);self.assertTrue(y.equal(gold));self.assertEqual('never_propagated_c79' in row,idx==37)
            if idx>=37:self.assertNotEqual(y.data_ptr(),storage.data_ptr());self.assertEqual(row['all_o_sha256'],row['poison_o_sha256']);self.assertTrue(row['lse']['all_finite'])
            if idx==37:
                z=row['never_propagated_c79'];self.assertEqual(z['scores']['tree']['violations'],1);self.assertEqual(z['scores']['vector']['violations'],1);self.assertNotEqual(row['sample_sha256'],z['sample_sha256']);self.assertEqual(z['components']['tree'][0]['candidate_signed_error'],0.)

    def test_candidate_or_pad_poison_failure_never_propagates(self):
        for k,reason,count in [('break_clean','fresh C109 output',2),('break_poison','padded key influenced',3)]:
            calls,row,y,status,_,_=self.tiny(37,**{k:True});self.assertIsNone(y);self.assertIn(reason,status);self.assertEqual(len(calls),count);self.assertIn('never_propagated_c79',row)

    def test_cli_rejects_before_runtime_on_missing_gate(self):
        path=E/'c121_request_fused_steps.py';writes={};runtime=Mock();dummy=NS(check_private_runtime_root=lambda *a:None,read_small=lambda *a,**kw:(m.RUN+'\n').encode(),write_new=lambda p,b:writes.update({p.name:b}),stop_on_term=Mock(),with_checked_runtime=runtime)
        with patch.object(m.fused,'c',dummy),patch.dict(sys.modules,{'c119_native_update':m.old,'c113_full_fused_dit':m.fused,'round43_guard':NS(verified=Mock(side_effect=ValueError('unregistered C121')))}),patch.object(sys,'argv',[str(path),'--diagnostic']),patch('signal.signal'):
            with self.assertRaises(SystemExit) as z:runpy.run_path(str(path),run_name='__main__')
        self.assertEqual(z.exception.code,1);runtime.assert_not_called();r=json.loads(writes['receipt.json']);self.assertFalse(r['completed']);self.assertEqual((r['actual_positive_model_returns'],r['sampler_updates']),(0,0))

if __name__=='__main__':unittest.main()
