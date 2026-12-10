"""CPU fixtures: no NPU, serving process, model weights, scheduler update or relay."""
import ast,json,runpy,struct,sys,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
from . import c112_local_first_forward as s
HERE=Path(__file__).resolve().parent
ART=HERE.parents[3]

class ActualLocal(unittest.TestCase):
    def test_pinned_observations_and_named_request_not_redfox(self):
        for case,pin in s.PINS.items():
            raw=(HERE/('ts58_'+case+'_20261210.json')).read_bytes();self.assertEqual(s.sh(raw),pin);r=json.loads(raw)
            if case=='c110':
                setup=s.setup_control(r);self.assertEqual(setup['tables']['video']['boundaries'],51);self.assertIsNone(setup['effective_nfe']);r['setup']['first_role_clocks']=[0.,0.,.999,1.]
                with self.assertRaisesRegex(ValueError,'wrong C110 scope'):s.setup_control(r)
            else:s.front.original(case,r)
        self.assertEqual(s.validate_request(s.REQUEST),'868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1')
        with self.assertRaises(ValueError):s.validate_request(dict(s.REQUEST,prompt=s.native.C31_PROMPT))
        with self.assertRaises(ValueError):s.validate_request(dict(s.REQUEST,seed=1200))
        for k,expected in s.SRC.items():self.assertEqual(s.sh((HERE/k).read_bytes()),expected,k)

    def test_raw_tap_forwards_same_real_object_once_and_restores(self):
        import torch as t
        x=t.zeros((734,5120),dtype=t.float16);tags=t.arange(734);rows=[];box={}
        def native(t,root,lease,report,publish,hidden_sink):hidden_sink(x,tags)
        owner=NS(execute_joined=native);encoder=NS(joined=NS(encoder=owner))
        with patch.object(s,'RAW',s.front.con._tensor_sha(x)),s.raw_handoff(encoder,box):
            owner.execute_joined(t,None,lambda:True,{},Mock(),lambda a,b:rows.append((a,b)))
            with self.assertRaisesRegex(ValueError,'different genuine raw hidden'):owner.execute_joined(t,None,lambda:True,{},Mock(),Mock())
        self.assertIs(owner.execute_joined,native);self.assertEqual(len(rows),1);self.assertIs(rows[0][0],box['raw']);self.assertIs(rows[0][1],tags)

    def test_archive_branch_really_scattered_and_timed_not_c110_guesses(self):
        # Exact R437 branch reconstructed in memory from pinned historical
        # patch. Pipeline here is an older archive, explicitly not R437: live
        # execution requires the independently pinned final target source.
        import torch as t
        from artifacts.deploy.variants.community import test_larry_packed_cpu_handoff as lib
        native=lib.PackedCPUTrajectory;native.setUpClass();bc=native.native.MiniMaxH3DenoiseBranch
        self.assertEqual(s.sh(lib._reconstruct(lib.OLD_BRANCH)),s.NATIVE['denoise_loop.py']);orig=ART/'diagnostics/round126/native_sources/pipeline.py';raw=orig.read_bytes();self.assertNotEqual(s.sh(raw),s.NATIVE['pipeline_minimax_h3.py']);doc=ast.parse(raw);cs=s.constants(doc,('_STEP_SIGMAS_VIDEO','_STEP_SIGMAS_AUDIO','MINIMAX_H3_IMGVID_COND_TIMESTEP','MINIMAX_H3_AUDIO_REF_COND_TIMESTEP'));fn=s.exact_fn(s.one_def(doc,'_minimax_h3_step_schedule'),orig,cs)
        clock=fn(NS(step_index=0,extra={cs['_STEP_SIGMAS_VIDEO']:[.75,.5],cs['_STEP_SIGMAS_AUDIO']:[.5,.25]}));self.assertEqual([clock[k] for k in s.native.CLOCK_ARGS],[.25,.5,.999,1.]);pk=native.packer.minimax_h3_packed_sequence(text_len=3,latent_t=2,latent_h=4,latent_w=4,audio_t=2,include_keyframe_cond=True,keyframe_frame_indices=[0,-1],frame_count=5);tags=pk['token_tags'].clone();br=bc(packed=pk,token_tags=tags,text_embeddings=t.zeros(3,5120),device=t.device('cpu'));v=t.arange(len(br.img_pos)*96,dtype=t.float32).view(-1,96);a=t.arange(len(br.audio_pos)*32,dtype=t.float32).view(-1,32);fk=br.forward_kwargs(video_rows=v,audio_rows=a,**{k:clock[k] for k in s.native.CLOCK_ARGS});self.assertTrue(t.equal(fk['x'][0,br.img_pos],v));self.assertTrue(t.equal(fk['audio_x'][0,br.audio_pos],a));times=fk['unique_timesteps'][fk['inverse_indices']];self.assertTrue(t.all(times[br.img_pos[~br.update_mask]]==.999));self.assertTrue(t.all(times[br.img_pos[br.update_mask]]==.25));self.assertTrue(t.all(times[br.audio_pos]==.5))

    def test_entire_archived_native_prepare_to_geometry_equivalent_local_adapter(self):
        # Exercise the full adapter at the real packed geometry on CPU-only,
        # with test rows and the *older, explicitly non-runtime* pipeline+packer.
        # The normalized/native branch class itself reconstructs to the R437 pin.
        import logging,torch as t
        from artifacts.deploy.variants.community import test_larry_packed_cpu_handoff as lib
        archive=lib.PackedCPUTrajectory;archive.setUpClass();pb=lib._reconstruct(lib.PIPELINE);pp=Path('archive_pipeline_not_r437');tree=ast.parse(pb);cs=s.constants(tree,('_STEP_SIGMAS_VIDEO','_STEP_SIGMAS_AUDIO','MINIMAX_H3_IMGVID_COND_TIMESTEP','MINIMAX_H3_AUDIO_REF_COND_TIMESTEP'))
        tok=lib._definitions(lib.PACKED_TOKENS,'_int_tuple _rank minimax_h3_patchify_video_latent',dict(torch=t));patchify=tok.minimax_h3_patchify_video_latent
        cn=ART/'diagnostics/round122/source_support122/condition_noise.py';self.assertEqual(s.sh(cn.read_bytes()),s.NATIVE['condition_noise.py']);cond=s.exact_fn(s.one_def(ast.parse(cn.read_bytes()),'minimax_h3_imgvid_cond_noise_aug_rows'),cn,dict(torch=t,minimax_h3_patchify_video_latent=patchify))
        branch=archive.native.MiniMaxH3DenoiseBranch;bb=lib._reconstruct(lib.OLD_BRANCH);init=s.exact_fn(s.one_def(ast.parse(bb),'minimax_h3_prepare_denoise_rows'),Path('archived_native_branch'),dict(torch=t));control=s.setup_control(json.loads((HERE/'ts58_c110_20261210.json').read_bytes()));ts=control['tables'];unpack=lambda name:list(struct.unpack('<'+'f'*ts[name]['boundaries'],bytes.fromhex(ts[name]['f32le'])))
        def tab(*,num_steps,shift_scale,base_schedule):return unpack({12.:'video',3.:'audio'}[shift_scale])
        gl=dict(torch=t,logger=logging.getLogger('test'),MiniMaxH3DenoiseBranch=branch,minimax_h3_packed_sequence=archive.packer.minimax_h3_packed_sequence,minimax_h3_time_shift_sigmas=tab,minimax_h3_imgvid_cond_noise_aug_rows=cond,**cs);build=s.exact_fn(s.native._one_type_method(pb,'MiniMaxH3Pipeline','_build_denoise_inputs'),pp,gl);step=s.exact_fn(s.one_def(tree,'_minimax_h3_step_schedule'),pp,gl)
        geo=NS(MINIMAX_H3_SHAPE_PLANNER=NS(video_latent_t=lambda n:32,audio_latent_t=lambda n:178));src=NS(time=geo,pr=pb,pp=pp,patch=patchify,build=build,step=step,init=init,cs=cs,branch=branch);raw=t.zeros(734,5120,dtype=t.float16);tags=t.ones(734,dtype=t.int64);tags[6:358]=0;tags[364:716]=0;rows=dict(pair=t.ones((700,96)),raw=raw,tags=tags);diag={}
        class Facade:
            def __getattr__(self,name):return getattr(t,name)
            def device(self,name):return t.device('cpu') if name=='npu:0' else t.device(name)
        # Torch CPU generator version is not by assumption identical to ts-58;
        # prepare independent input bytes for this strictly offline test.
        seen={};g=control['noise']['positional_seed_and_dims'];fn=s.native._noise_body(pp,pb,t,s.native._patch_observer(t,patchify,seen,lambda:True));_,record=s.native._capture_noise(t,lambda:fn(None,**g),seen,g);local=dict(control,noise=record)
        (a,b,v),md,clocks=s.pack_first(Facade(),src,local,rows,lambda:True,diag);self.assertEqual((tuple(a.shape),tuple(b.shape),tuple(v.shape)),((700,96),(356,32),(11200,96)));self.assertFalse(t.equal(a,rows['pair']));self.assertEqual(md['live'],12990);self.assertEqual(md['segments'][-1],(12990,12992,0,0));self.assertEqual(tuple(md['position_ids'].shape),(12992,3));self.assertEqual(len(clocks),3);self.assertEqual(diag['live_noise'],record);self.assertEqual(diag['native_tables'],ts)

    def test_full_walk_refreshes_math_not_historical_outputs(self):
        import inspect
        body=inspect.getsource(s.evaluate);self.assertIn('m._dense(',body);self.assertIn('m.base.certify(',body);self.assertIn('core.fixed.fixed(',body);self.assertIn('core.raw.q65.reference_rows(',body);self.assertIn('core.KERNEL_ORDER',body);self.assertIn('io.finish(',body);self.assertNotIn('fixture.fixture(',body);self.assertNotIn('core.PRE',body);self.assertNotIn('quarantine(',body);self.assertNotIn('5120).float()',body)

    def test_actual_entry_no_lease_or_model_on_unregistered_case(self):
        writes={};mod=NS(check_private_runtime_root=lambda *a:None,read_small=lambda *a,**kw:(s.RUN+'\n').encode(),write_new=lambda p,b:writes.update({p.name:b}),stop_on_term=Mock(),with_checked_runtime=Mock());verify=Mock();path=HERE/'c112_local_first_forward.py'
        with patch.dict(sys.modules,{'c104_true_request_front':s.front,'c108_native_request':s.native,'run_i8_micro':mod,'round43_cases':NS(CASES={}), 'round43_guard':NS(verified=verify)}),patch('signal.signal'),patch.object(sys,'argv',[str(path),'--diagnostic']):
            with self.assertRaises(SystemExit) as ex:runpy.run_path(str(path),run_name='__main__')
        self.assertEqual(ex.exception.code,1);verify.assert_not_called();mod.with_checked_runtime.assert_not_called();r=json.loads(writes['receipt.json']);self.assertEqual(r['actual_positive_model_returns'],0);self.assertEqual(r['sampler_updates'],0)
if __name__=='__main__':unittest.main()
