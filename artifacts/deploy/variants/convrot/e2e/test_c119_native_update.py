"""C119 original-update CPU regression. No model weights, accelerator or target action."""
import ast,importlib.util,json,struct,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from . import c119_native_update as w
HERE=Path(__file__).resolve().parent
ART=HERE.parents[3]

class OriginalSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch as t
        from artifacts.deploy.variants.community import test_larry_packed_cpu_handoff as branch_archive
        cls.t=t;b=branch_archive.PackedCPUTrajectory;b.setUpClass();cls.brclass=b.native.MiniMaxH3DenoiseBranch;cls.packer=b.packer
        assert w.c112.sh(branch_archive._reconstruct(branch_archive.OLD_BRANCH))==w.c112.NATIVE['denoise_loop.py']
        p=ART/'diagnostics/round53/source'/w.FILE;spec=importlib.util.spec_from_file_location('c119_offline_native_scheduler',p);mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm);raw=p.read_bytes();assert w.c112.sh(raw)==w.SCHED_SHA
        pp=ART/'diagnostics/round126/native_sources/pipeline.py';pb=pp.read_bytes();assert w.c112.sh(pb)!=w.c112.NATIVE['pipeline_minimax_h3.py'];cls.ops=w._ops(t,pp,pb,mm,p,raw)
        cls.raw=pb;cls.pp=pp;cls.mm=mm;cls.p=p;cls.sb=raw;cls.tables=json.loads((HERE/'ts58_c110_20261210.json').read_bytes())['setup']['tables']

    def packet(self):
        t=self.t;pk=self.packer.minimax_h3_packed_sequence(text_len=734,latent_t=32,latent_h=28,latent_w=50,audio_t=178,include_keyframe_cond=True,keyframe_frame_indices=[0,-1],frame_count=107);br=self.brclass(packed=pk,token_tags=pk['token_tags'],text_embeddings=t.ones(734,1),device=t.device('cpu'));g=t.Generator().manual_seed(19);v=t.randn(len(br.img_pos),96,generator=g);a=t.randn(len(br.audio_pos),32,generator=g)
        def sig(role):return tuple(struct.unpack('<51f',bytes.fromhex(self.tables[role]['f32le'])))
        cap=NS(video=v,audio=a,anchor=v[:700].clone(),sv=sig('video'),sa=sig('audio'),branch=br);s=w._state(self.ops,cap);md=dict(live=12990,position_ids=br.img_position_ids_dev.reshape(12992,3).float(),segments=((0,734,0,1),(734,1434,1,0),(1434,1790,0,2),(1790,12990,0,0),(12990,12992,0,0)));_,md,clocks=w._repack(t,self.ops,s,md);return cap,s,md,clocks

    def test_native_math_and_pipeline_method_exact_and_no_source_fallback(self):
        # Whole updater file AND method extracted from the older pipeline have
        # independently measured R437 digests. The older pipeline file AS A
        # WHOLE is not admitted as R437. No invented stand-in for the transition.
        n=w.n._one_type_method(self.raw,'MiniMaxH3Pipeline','step_scheduler');self.assertEqual(w._fn_hash(self.raw,n),w.METHOD)
        for k,v in w.MATH.items():self.assertEqual(w._fn_hash(self.sb,w.c112.one_def(ast.parse(self.sb),k)),v)
        with self.assertRaisesRegex(ValueError,'state transition'):w._ops(self.t,self.pp,self.raw.replace(b'state.step_index += 1',b'state.step_index += 2'),self.mm,self.p,self.sb)

    def test_two_actual_original_steps_distinct_velocities_masks_and_clocks(self):
        t=self.t;cap,s,md,c=self.packet();g=t.Generator().manual_seed(617);previous=cap.video.clone();self.assertEqual(c[:2],(0.,0.));last=None
        for idx in range(2):
            v=t.randn(s.latents.shape,generator=g);a=t.randn(cap.audio.shape,generator=g);rets=(v[cap.branch.update_mask],a.clone());sv=s.latents.clone();sa=s.extra[self.ops.keys['_STEP_AUDIO_ROWS']].clone();proof=w._advance(t,self.ops,s,v,a,rets,c,lambda:True);self.assertEqual(s.step_index,idx+1);self.assertNotIn(self.ops.keys['_STEP_AUDIO_NOISE_PRED'],s.extra)
            media,md,c=w._repack(t,self.ops,s,md);self.assertTrue(t.equal(media[0],cap.anchor));self.assertTrue(t.equal(cap.video,previous));self.assertEqual(proof['video']['words'],11200*96);self.assertEqual(proof['audio']['words'],356*32);self.assertGreater(proof['video']['changed'],0);self.assertGreater(proof['audio']['changed'],0);self.assertNotEqual(proof['video']['delta'],proof['audio']['delta']);self.assertLessEqual(proof['video']['max_normalized'],1);self.assertLessEqual(proof['audio']['max_normalized'],1)
            for role,i,before,velocity,seq in [('video',2,sv[700:],rets[0],cap.sv),('audio',1,sa,rets[1],cap.sa)]:
                self.assertEqual(proof[role]['delta'],seq[idx]-seq[idx+1]);t.testing.assert_close(media[i],before+(seq[idx]-seq[idx+1])*velocity,atol=1.5e-6,rtol=1.5e-6)
            self.assertGreater(c[0],0.);self.assertGreater(c[1],c[0]);self.assertEqual(md['segments'][-1][:2],(12990,12992));self.assertTrue(last is None or last!=c);last=c

    def test_wrong_source_planes_mask_clock_or_consumed_audio_token_refused(self):
        t=self.t;cap,s,_,c=self.packet();v=t.ones_like(cap.video);a=t.ones_like(cap.audio);ret=(v[700:],a)
        for what in ('only_targets','different_return','stale_audio','wrong_clock'):
            st=w._state(self.ops,cap)
            if what=='stale_audio':st.extra[self.ops.keys['_STEP_AUDIO_NOISE_PRED']]=a
            with self.subTest(what=what),self.assertRaises(ValueError):w._advance(t,self.ops,st,v[700:] if what=='only_targets' else v,a,(ret[0]+1,a) if what=='different_return' else ret,(.5,.6,.999) if what=='wrong_clock' else c,lambda:True)
            self.assertEqual(st.step_index,0)

    def test_real_final_linear_tap_preserves_return_and_unhooks(self):
        t=self.t
        class Head:
            def _lin(self,name,x):return x
        head=Head();ref=NS(_head=lambda:head);og=ref._head;br=NS(seq_len=11,img_pos_dev=t.tensor([1,3,4]),audio_pos_dev=t.tensor([5,6]));box={}
        with w._head_tap(t,ref,br,box,lambda:True):
            h=ref._head();v=t.randn(11,96);a=t.randn(11,32);self.assertIs(h._lin('final_layer.video_out',v),v);self.assertIs(h._lin('final_layer.audio_out',a),a);self.assertTrue(t.equal(box['video'],v[br.img_pos_dev]));self.assertTrue(t.equal(box['audio'],a[br.audio_pos_dev]))
            with self.assertRaises(ValueError):h._lin('final_layer.video_out',v)
        self.assertIs(ref._head,og);self.assertNotIn('_lin',vars(head))

    def test_independent_all_component_gate_catches_wrong_sign(self):
        t=self.t;old=t.ones((8,32));v=t.full_like(old,0.75)
        with self.assertRaisesRegex(ValueError,'signed FP32 delta'):w._certify(t,old,old-0.01*v,v,1.,.99)

    def test_cli_held_before_runtime_without_original_qualification(self):
        import runpy,sys
        from unittest.mock import Mock,patch
        path=HERE/'c119_native_update.py';writes={};runtime=Mock();c=NS(check_private_runtime_root=lambda *a:None,read_small=lambda *a,**kw:(w.RUN+'\n').encode(),write_new=lambda p,data:writes.update({p.name:data}),stop_on_term=Mock(),with_checked_runtime=runtime)
        with patch.dict(sys.modules,{'c112_local_first_forward':w.c112,'run_i8_micro':c,'round43_cases':NS(),'round43_guard':NS(verified=Mock(side_effect=ValueError('unregistered C119')))}),patch('signal.signal'),patch.object(sys,'argv',[str(path),'--diagnostic']):
            with self.assertRaises(SystemExit) as exc:runpy.run_path(str(path),run_name='__main__')
        self.assertEqual(exc.exception.code,1);runtime.assert_not_called();r=json.loads(writes['receipt.json']);self.assertFalse(r['completed']);self.assertEqual(r['actual_positive_model_returns'],0);self.assertEqual(r['sampler_updates'],0);self.assertIsNone(r['effective_generation_nfe'])

    def test_actual_positive_control_and_signed_two_step_plan(self):
        raw=(HERE/'ts58_c112_20261210.json').read_bytes();r=w.check_receipt(raw);self.assertEqual(r['phase'],'returned_one_local_positive_no_update');self.assertTrue(r['runtime']['process_math_modes_restored']);self.assertEqual(r['actual_positive_model_returns'],1);self.assertEqual(r['sampler_updates'],0);self.assertEqual(w.c112.sh((HERE/'c112_local_first_forward.py').read_bytes()),w.C112);self.assertEqual(r['walk']['video']['sha256'],w.HEADS['video'][1]);self.assertEqual(r['walk']['audio']['sha256'],w.HEADS['audio'][1]);self.assertEqual(r['actual_positive_model_returns'],1);self.assertAlmostEqual(r['wall_s'],1135.859859,places=5)
        with self.assertRaisesRegex(ValueError,'independent readback'):w.check_receipt(raw+b' ')
        raw=(HERE/'c119-admission.json').read_bytes();self.assertEqual(w.reviewed_plan(raw),dict(scope='c119-original-euler-local-prefix',request_sha256=w.REQUEST,steps=2,c112_original=w.HIST));self.assertNotEqual(w.PLAN_SHA,w.c112.sh((HERE/'c112-admission.json').read_bytes()));self.assertEqual((w.STEPS,w.LIMIT,w.MARGIN),(2,2100,2240))
        with self.assertRaisesRegex(ValueError,'admission digest'):w.reviewed_plan(raw.replace(b'"steps":2',b'"steps":1'))

    def test_historical_root_is_immutable_for_both_rebound_helpers(self):
        self.assertEqual(w.HIST_ROOT,w.c112.ROOT);self.assertNotEqual(w.HIST_ROOT,w.ROOT);self.assertEqual(w.HIST_ROOT.name,'h3-convrot-i8-e2e20261210c112');self.assertEqual(w.ROOT.name,'h3-convrot-i8-e2e20261210c119')
        for fn in (w.c112.originals,w.c112.condition):
            bound=w._local_body(fn);self.assertIs(bound.__code__,fn.__code__);self.assertIsNot(bound.__globals__,fn.__globals__);self.assertEqual(bound.__globals__['ROOT'],w.ROOT);self.assertEqual(bound.__globals__['RUN'],w.RUN);self.assertEqual(fn.__globals__['ROOT'],w.HIST_ROOT);self.assertEqual(fn.__globals__['RUN'],'e2e20261210c112');self.assertEqual(bound.__globals__['__file__'],fn.__globals__['__file__']);self.assertIs(bound.__globals__['PINS'],fn.__globals__['PINS'])
        with self.assertRaisesRegex(ValueError,'invalid C112 source identity'):w._local_body(w.c112.main)

    def test_failed_original_never_admits_even_when_self_pinned(self):
        raw=(HERE/'ts58_c112_20261210.json').read_bytes();r=json.loads(raw);r['phase']='all_traces_and_real_pair_repeated'
        with self.assertRaisesRegex(ValueError,'positive C112 required'):w.positive(r)
        r=json.loads(raw);r['walk']['layers'][24]['tree']['violations']=1
        with self.assertRaisesRegex(ValueError,'original layer 24'):w.positive(r)
        r=json.loads(raw);r['walk']['video']['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'head bytes'):w.positive(r)
        gp=json.dumps(dict(run_id=w.c112.RUN,scope='convrot_ts58_card0_c112',sources={'c112_local_first_forward.py':w.C112})).encode()
        with self.assertRaisesRegex(ValueError,'receipt/gate'):w.admission(raw,gp,dict(gate=w.c112.sh(gp),receipt=w.c112.sh(raw)))

if __name__=='__main__':unittest.main()
