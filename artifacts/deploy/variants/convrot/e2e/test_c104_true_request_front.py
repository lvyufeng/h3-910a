"""Offline C104 tests. Simulated evidence below is NEVER a hardware receipt."""
import copy,hashlib,json,runpy,sys,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
from . import c104_true_request_front as c
from . import test_c98_sampler_trace as fixture

HERE=Path(__file__).resolve().parent


def inputs():
    request=dict(c.capture._BUCKET,seed=20507,prompt_sha256=c.sha(c.con.PRIMARY_PROMPT.encode()),first_frame_sha256=c.con.INPUT['first'],last_frame_sha256=c.con.INPUT['last']);key=c.capture.request_sha256(request)
    # Build only in RAM and never serialize any supposed hardware evidence.
    with patch.object(fixture,'REQ',key):trace=fixture.Offline().make_trace()
    admission=dict(scope='isolated-sglang-convrot-front-only',request_sha256=key,install_sha256=fixture.INSTALL,execution_sha256=fixture.EXEC)
    inp=dict(schema='h3.c104.isolated_sgl_consumed_inputs/v1',stage='actual_first_positive_model_input',runtime=trace['runtime'],dit_sha256=c.capture.sgl.DIT,request_sha256=key,seed=request['seed'],generator_device='cpu',independent_generator_seeds=[request['seed']]*4,rng_sources=c.sampler.PINS,packing_sources=c.pack.SOURCES,reference_kind='observed_native_tensor_words',words={k:c.sha(('fixture:'+k).encode()) for k in c.INPUT_KEYS+c.PACK_KEYS});return admission,request,trace,inp


class Front(unittest.TestCase):
    def test_original_c94_frozen_and_negative_priors_rejected(self):
        raw=(HERE/'ts58_c94_20261210.json').read_bytes();self.assertEqual(hashlib.sha256(raw).hexdigest(),c.R94);r=json.loads(raw);c.original('c94',r);r['passes']['repeat']['all_final_bf16_word_differences']=1
        with self.assertRaises(ValueError):c.original('c94',r)
        for k,n in (('c100','92'),('c102','96')):
            r=json.loads((HERE/f'ts58_c{n}_20261210.json').read_bytes());r['run_id']='e2e20261210'+k
            with self.assertRaisesRegex(ValueError,'HOLD'):c.original(k,r)
        for f,pin in c.LOCAL.items():self.assertEqual(hashlib.sha256((HERE/f).read_bytes()).hexdigest(),pin)

    def test_incidentally_equal_seed_or_fifty_steps_are_not_provenance(self):
        a,r,t,i=inputs();proof=c.references(a,r,t,i);self.assertEqual(proof['reference_effective_nfe'],3);self.assertEqual(proof['first_branch_clocks'],(0.,0.,.999,1.))
        for fault in ('vllm','prediction','seed','reseed','image','missing','guessed_rows'):
            aa,rr,tt,ii=copy.deepcopy((a,r,t,i))
            if fault=='vllm':tt['runtime']['sglang']='vLLM-Omni'
            elif fault=='prediction':tt['legacy_schedule']['kind']='source_prediction'
            elif fault=='seed':rr['seed']+=1
            elif fault=='reseed':ii['independent_generator_seeds'][-1]+=1
            elif fault=='image':rr['first_frame_sha256']=rr['last_frame_sha256']
            elif fault=='missing':ii['words'].pop('anchor_sha256')
            else:ii['reference_kind']='source_prediction'
            with self.subTest(fault=fault),self.assertRaises(ValueError):c.references(aa,rr,tt,ii)

    def test_final_hash_mismatch_cannot_pass(self):
        proof={};k='live_front_bf16_words_sha256';want={k:c.sha(b'correct')};withheld={k:c.sha(b'wrong')}
        with self.assertRaisesRegex(ValueError,'differs from independent'):c.require_words(withheld,want,(k,),proof)
        self.assertEqual(proof['mismatches'],[k]);c.require_words(want,want,(k,),proof);self.assertEqual(proof['mismatches'],[])

    def test_callbacks_run_in_real_order_and_need_producer_completion(self):
        import torch as t
        root=HERE;seq=[];first=t.ones(350,96);last=first*2;tags=t.randint(0,2,(734,));text=t.zeros(734,5376);digest=c.sampler._sha(t.cat((first,last)));sta=dict(shape=[734,5376],bf16_words_sha256=c.REFINED);controls={'c102':{'published_pair_sha256':digest},'c94':{'passes':{'repeat':{'stations':{'refined':sta}}}}}
        def vae(tt,root,auth,r,save,sink):seq.append('pair');sink(first,last);r.update(c102_qualified=True,published_pair_sha256=digest)
        def enc(tt,root,auth,r,save,refined_sink):seq.append('text');refined_sink(text,tags);r.update(c91_verified=True,joined_checks_passed=True,passes=controls['c94']['passes'])
        fake=NS(device=lambda name:t.device('cpu'),float32=t.float32,int64=t.int64,cat=t.cat,npu=NS(set_option=lambda x:seq.append('strict')))
        mods={'c91_stable_refiner':NS(__file__=str(root/'c91_stable_refiner.py'),execute_joined=enc),'c102_deterministic_pair':NS(__file__=str(root/'c102_deterministic_pair.py'),execute_pair=vae)}
        with patch.object(c,'ROOT',root),patch.dict(sys.modules,mods):
            result=c.checked_producers(fake,lambda:True,Mock(),controls);self.assertEqual(seq,['pair','strict','text']);self.assertIs(result['text'],text);self.assertIs(result['tags'],tags);self.assertTrue(t.equal(result['pair'],t.cat((first,last))))
            seq.clear();controls['c102']['published_pair_sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'C102 actual output'):c.checked_producers(fake,lambda:True,Mock(),controls)
            self.assertEqual(seq,['pair'])

    def test_cli_missing_documents_never_initializes_runtime(self):
        writes={};launch=Mock(side_effect=AssertionError('unexpected hardware init'));guard=Mock(side_effect=AssertionError('should not reach lease on missing case manifest'))
        common=NS(check_private_runtime_root=lambda *a:None,with_checked_runtime=launch,read_small=lambda *a,**kw:(c.RUN+'\n').encode(),write_new=lambda path,data:writes.update({path.name:data}),stop_on_term=Mock());case=NS(files=lambda _:())
        mods={'c98_sampler_trace':c.capture,'conditioning':c.con,'lane_sampler':c.sampler,'packed_fl2va':c.pack,'run_i8_micro':common,'round43_cases':case,'round43_guard':NS(verified=guard)};path=HERE/'c104_true_request_front.py'
        with patch.dict(sys.modules,mods),patch('signal.signal'),patch.object(sys,'argv',[str(path),'--diagnostic']):
            with self.assertRaises(SystemExit) as ex:runpy.run_path(str(path),run_name='__main__')
        self.assertEqual(ex.exception.code,1);body=json.loads(writes['receipt.json']);self.assertEqual(body['disposition'],'HELD_OR_INCOMPLETE');self.assertEqual(body['model_calls'],0);guard.assert_not_called();launch.assert_not_called()

if __name__=='__main__':unittest.main()
