"""Source-only contract tests: use pinned archived methods and stub tile pixels.

No device model load, no attention execution, no codec/mux or saved RGB here.
"""
import ast
import copy
import json
import math
import os
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import torch

from . import c120_video_temporal as a, c70_fenced_decoder_fa as original
from .. import run_i8_micro as runtime

HERE=Path(__file__).resolve().parent
DIAG=HERE.parents[3]/'diagnostics'
ARCH=DIAG/'round126/native_sources'
WRAP=DIAG/'round124/NPU_vae_before124.py'
NATIVE=ARCH/'remote_klvae.py'
SUPPORT=ARCH/'vae_temporal.py'


def source_ast(p,pin):
    b=p.read_bytes()
    assert a.sha(b)==pin
    return ast.parse(b)


def _class(module,name):
    return next(n for n in module.body if isinstance(n,ast.ClassDef) and n.name==name)


def _stub_class(name,body):
    return ast.ClassDef(name=name,bases=[],keywords=[],body=body,decorator_list=[],type_params=[])


def _execute(nodes,path,name):
    g=dict(torch=torch,os=os,math=math,nullcontext=nullcontext,AbstractContextManager=object)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),g)
    return g[name]


def archive_fixture():
    kl=source_ast(NATIVE,'d05a22b4918ad303f147d6b0d0ae9038bd1af1f810a5553b04f3542ab9bcff96')
    wc=source_ast(WRAP,original.d.WRAPPER_SHA)
    st=source_ast(SUPPORT,original.d.WRAPPER_SUPPORT[original.d.OMNI_PACKAGE+'.vae_temporal'])
    helpers=[f for f in kl.body if isinstance(f,ast.FunctionDef) and f.name in ('_resolve_temporal_stream_cat','_resolve_temporal_cat_dtype')]
    functions=set(a.STREAM_CALLS)|{'_decode_temporal_pad_frames'}
    native=[f for f in _class(kl,'AutoencoderKL').body if isinstance(f,ast.FunctionDef) and f.name in functions-{'decode','tiled_decode'}]
    # Only the expensive spatial materialization is a stub. All temporal
    # selection, blend calls/weights, trims, RGB writer and wrapper are exact.
    native+=ast.parse('''
def decode(self,z):
    raise RuntimeError('native temporal fixture must enter original tiling dispatch')
def tiled_decode(self,z):
    h=z[:,:3]
    return h.repeat_interleave(4,dim=2).float().contiguous()
''').body
    assert {f.name for f in native}==functions
    cls=_execute(helpers+[_stub_class('TemporalOnly',native)],NATIVE,'TemporalOnly')
    wnames=set('decode_latent _decoder_tile_count _decode_tiling_context _denormalize_latent _normalize_decoded_frames'.split())
    wfunc=[f for f in _class(wc,'MiniMaxH3VideoVAE').body if isinstance(f,ast.FunctionDef) and f.name in wnames]
    assert {f.name for f in wfunc}==wnames
    wrapper=_execute([_stub_class('WrapperOnly',wfunc)],WRAP,'WrapperOnly')
    f=next(f for f in st.body if isinstance(f,ast.FunctionDef) and f.name=='_decode_temporal_streaming_uint8')
    support=NS(_decode_temporal_streaming_uint8=_execute([f],SUPPORT,f.name))
    model=wrapper(); core=model.model=cls()
    core._decode_temporal_streaming=MethodType(support._decode_temporal_streaming_uint8,core)
    core.clip_length,core.token_drop,core.token_overlap,core.tokens_chunk_size,core.frame_pre_padding,core.frame_overlap=(17,3,2,5,3,5)
    core.vae_ratio,core.vae_ratio_t,core.decoder_tile_size,core.decoder_tile_overlap_min=16,4,256,64
    core.use_3d_conv=core.decoder_tiling=core.parallel_tiling=True
    core.training=core.stack_tiling=core.isolated_first_frame=core.isolated_last_frame=False
    core.processor=NS(transform_rev=NS(mean=(-.21,-.18,-.17),std=(1.7,1.8,1.9)))
    model.parallel_size=1
    model.config_dict=dict(latent_channels=24,latents_mean=[.02]*24,latents_std=[.88]*24)
    return model,core,support


def cpu_api():
    return NS(npu=NS(current_stream=lambda:NS(npu_stream=1),max_memory_reserved=lambda _:0),
              is_autocast_enabled=lambda mode:True,get_autocast_dtype=lambda mode:torch.float16,
              float16=torch.float16,float32=torch.float32,int32=torch.int32,uint8=torch.uint8,
              autocast=lambda *_,**__:nullcontext(),as_tensor=torch.as_tensor,isfinite=torch.isfinite,tensor=torch.tensor)


class SpatialFixture:
    """Bounded stub for temporal routing tests; actual C114 has separate tests."""
    def __init__(self,*_,index):
        self.index=index
        self.strict_count=288 if index in a.STRICT_WINDOWS else 16
        self.clean_count=288-self.strict_count
        self.report={'first_failed_site':None}

    def _finished(self,out):
        assert out.shape==a.spatial.OUTPUT

    finish=_finished

    def compact(self):
        return dict(strict_sites=self.strict_count,clean_only_sites=self.clean_count,actual_qualified_sites=288)


class TemporalContracts(unittest.TestCase):
    def test_fixture_grid_and_whole_replay_census(self):
        self.assertEqual(a.fixture(np).shape,a.LATENT)
        self.assertEqual(a.temporal_plan(),(((0,17),(17,34),(34,51),(51,68),(68,85),(85,102),(102,107)),912,816))
        self.assertEqual(math.prod(a.RGB),115046400)
        for i in range(6):
            want=set(range(36)) if i in (0,3,5) else {0,35}
            self.assertEqual({b for b in range(36) if a._strict(i,b)},want)

    def test_pinned_original_streaming_route_shapes_blends_trim_and_restoration(self):
        model,inner,support=archive_fixture()
        rgb_shape=(1,3,107,2,3)
        latent_shape=(1,24,32,2,3)
        raw_shape=(1,3,28,2,3)
        window_shape=(1,24,7,2,3)
        zz=torch.from_numpy(a.fixture(np)[...,:2,:3].copy())
        d=NS(OMNI_PACKAGE=original.d.OMNI_PACKAGE,WRAPPER_SUPPORT=original.d.WRAPPER_SUPPORT,
             _module_bytes=lambda m:(SUPPORT,a.sha(SUPPORT.read_bytes()),None,None))
        api=cpu_api()
        native=NS(__file__=str(NATIVE))
        old_stream=inner._decode_temporal_streaming
        with patch.multiple(a,LATENT=latent_shape,RGB=rgb_shape,SpatialAudit=SpatialFixture), \
             patch.multiple(a.spatial,LATENT=window_shape,OUTPUT=raw_shape), \
             patch.object(a.importlib,'import_module',return_value=support), \
             patch.dict(os.environ,{'MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT':'1','MINIMAX_H3_VAE_DECODER_TEMPORAL_CAT_DTYPE':''}):
            for sabotage in (None,'wrong_window_view','bad_final_pixel'):
                with self.subTest(sabotage=sabotage):
                    r={}
                    obs=a.Temporal(api,NS(d=d),model,inner,None,(),torch.device('cpu'),zz,lambda:True,r)
                    # Wrapper grid count needs original geometry constants;
                    # the rest of this fixture deliberately has tiny H/W.
                    def census(fn,n,is_decoder=True):
                        i=obs.preflight_splits
                        rows=fn((448,800)[i],is_decoder)
                        obs.preflight_splits+=1
                        return rows
                    with patch.object(obs,'split',census):
                        if sabotage=='wrong_window_view':
                            adapt=obs.adaptive
                            obs.adaptive=lambda fn,z:adapt(fn,z.clone() if obs.next_index==4 else z)
                        if sabotage=='wrong_window_view':
                            with self.assertRaisesRegex(ValueError,'declared latent slice'):
                                with a.observe(model,inner,{'klvae':native},obs,r,wrapper_path=WRAP):
                                    model.decode_latent(zz)
                            self.assertEqual(len(r['native_temporal']['windows']),4)
                        else:
                            with a.observe(model,inner,{'klvae':native},obs,r,wrapper_path=WRAP):
                                out=model.decode_latent(zz)
                            self.assertEqual(out.shape,rgb_shape)
                            self.assertEqual(out.dtype,torch.uint8)
                            if sabotage is None:
                                obs.verify(out)
                                p=r['native_temporal']
                                self.assertEqual(p['native_frame_plan'],dict(total_after_native_piece_trims=107,tail_padding_frames_removed=0,output_frames=107))
                                self.assertEqual([x['token_start'] for x in p['windows']],list(a.STARTS))
                                self.assertEqual([x['raw_frames'] for x in p['windows']],[28]*6)
                                self.assertEqual([x['dest_first_frame'] for x in p['temporal_blends']],[17,34,51,68,85])
                                self.assertEqual(p['whole_checked_uint8_words'],math.prod(rgb_shape))
                                self.assertEqual(p['whole_different_uint8_words'],0)
                                self.assertEqual((p['strict_four_leg_sites'],p['clean_only_dual_reference_sites']),(912,816))
                            else:
                                with torch.inference_mode():
                                    out[0,2,-1,-1,-1]^=1
                                with self.assertRaisesRegex(ValueError,'pixel order/write/trim'):
                                    obs.verify(out)
                                self.assertEqual(r['native_temporal']['whole_different_uint8_words'],1)
                    self.assertTrue(r['native_temporal_and_spatial_methods_restored'])
                    self.assertIs(inner._decode_temporal_streaming,old_stream)
                    self.assertTrue(all(n not in vars(inner) for n in a.STREAM_CALLS))

    def test_private_readback_order_and_deadline_preserve_only_metadata(self):
        x=(torch.arange(3*107*2*3,dtype=torch.int32)%251).to(torch.uint8).reshape(1,3,107,2,3)
        with patch.object(a,'RGB',x.shape):
            r={}
            api=NS(uint8=torch.uint8,device=lambda _:torch.device('cpu'))
            a.private_rgb_readback(api,x,lambda:True,r)
            self.assertEqual(r,dict(sha256=a.sha(x.numpy()),bytes=x.numel(),transient_host_blocks=42,stored_or_exported=False))
            with self.assertRaisesRegex(ValueError,'expired before private'):
                a.private_rgb_readback(api,x,lambda:False,{})

    def test_reusable_ingress_refuses_prefix_before_unpack(self):
        d=original.d
        req_sha='1a'*32
        with patch.object(d,'_unpack_terminal_rows',side_effect=AssertionError('prefix consumed')):
            with self.assertRaisesRegex(ValueError,'need request-bound terminal sampler receipt'):
                a.bind_terminal_video_input(torch,d,None,None,request_sha256=req_sha,dit_sha256=d.DIT_SHA,
                    sampler_receipt=dict(request_sha256=req_sha,phase='bounded_prefix',completed=True),authorize=lambda:True)


class Qualification(unittest.TestCase):
    def test_original_executed_C114_and_exact_new_manifest(self):
        raw=(HERE/'ts58_c114_20261210.json').read_bytes()
        self.assertEqual(a.sha(raw),a.C114_RECEIPT)
        self.assertEqual(a.sha((HERE/'c114_video_window.py').read_bytes()),a.PINS['c114_video_window.py'])
        gate=dict(scope='convrot_ts58_card0_c114',run_id=a.spatial.RUN,project_in_progress_verified=True,
                  start_comment='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+a.C114_COMMENT,
                  sources={**dict.fromkeys(a.spatial.MANIFEST,'ab'*32),**a.PINS},
                  lease=dict(host='ts-58',pool='dormant',note='#30:'+a.spatial.PARENT),clock={},
                  cann_env_sha256=a.pin.FULL_CANN,bridge_sha256=runtime.BRIDGE_SHA)
        b=json.dumps(gate).encode()
        with self.assertRaisesRegex(ValueError,'changed original C114'):
            a.history(original,raw,b,runtime.BRIDGE_SHA)
        with patch.object(a,'C114_GATE',a.sha(b)):
            origins,row=a.history(original,raw,b,runtime.BRIDGE_SHA)
            self.assertEqual(set(origins),a.spatial.MANIFEST)
            self.assertAlmostEqual(row['guarded_c114_window_s'],347.53609829)
            self.assertTrue(row['old_gate_is_historical_only'])
            actual=json.loads(raw)
            actual['spatial_walk']['tiles'][7]['sites']['35']['half_word_differences'][2]=1
            corrupt=json.dumps(actual).encode()
            with patch.object(a,'C114_RECEIPT',a.sha(corrupt)),self.assertRaisesRegex(ValueError,'strict four-leg'):
                a.history(original,corrupt,b,runtime.BRIDGE_SHA)
        cases=NS(CASES={'c120':('c120_video_temporal',2100,2240,[])},parent=lambda _:a.RUN,
                 COMMENT='3456',comment=lambda _:'9870',files=lambda _:tuple(a.MANIFEST))
        self.assertEqual(a.registration(cases),'9870')
        self.assertEqual(len(a.MANIFEST),33)
        with patch.object(cases,'parent',lambda _:a.spatial.PARENT),self.assertRaisesRegex(ValueError,'fresh manifest'):
            a.registration(cases)

    def test_clean_mode_requires_both_exact_refs_and_live_keys(self):
        # Stub the math so assertion regressions don't pretend to run C101.
        api=NS(device=lambda _:torch.device('cpu'))
        physical=torch.zeros(1,1,1800,1)
        head=torch.ones(1,1,1797,1)
        replay=NS(_padded=lambda *_:(physical,physical,physical))
        m=dict(passed=True,sampled_components=768,absolute_limit=a.fa.ABS,relative_rmse_limit=a.fa.RRMSE,
               max_abs=.001,max_row_relative_rmse=.015,abs_violations=0,nearest_half_floor_above_cap=0)
        def ref(replay,t,packed,row):
            row.update(compared_components=768,fixed_repeat_exact=True,violations=0,absolute_limit=a.fa.ABS,
                       relative_rmse_limit=a.fa.RRMSE,nearest_half_floor_exemption=False)
            return object()
        def run(t,q,k,v,auth,row):
            row.update(finite=True,used_full_live_key_count=1797,query_rows=32*1797,qk_cube_calls=64,pv_cube_calls=512)
            return head,None
        for reject in (None,'ref','coverage','poison'):
            with self.subTest(reject=reject):
                if reject=='poison':
                    physical[:,:,1798].fill_(1.)
                def score(replay,t,got,lse,refs,row):
                    row.update(lse_violations=0,strict_c77_metrics=m.copy(),independent_tree_metrics=m.copy())
                    if reject=='ref':
                        row['independent_tree_metrics']['max_abs']=a.fa.ABS*2
                    if reject=='coverage':
                        row['used_full_live_key_count']-=1
                    return True
                with patch.object(a.fa,'_references',ref),patch.object(a.fa,'attention',run),patch.object(a.fa,'_score',score):
                    if reject is None:
                        out=a._clean_site(replay,api,None,None,None,lambda:True,{})
                        self.assertEqual(out.shape,(1,1797,1,1))
                    else:
                        with self.assertRaisesRegex(ValueError,'C120 clean|new clean'):
                            a._clean_site(replay,api,None,None,None,lambda:True,{})


if __name__=='__main__':
    unittest.main()
