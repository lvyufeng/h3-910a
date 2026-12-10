"""Offline C114 scope and spatial-assembly contracts; no native forward here."""
import ast
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import c114_video_window as a, c70_fenced_decoder_fa as original
from .. import run_i8_micro as runtime

HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parents[3]/'diagnostics/round126/native_sources/remote_klvae.py'
ARCHIVE_SHA='d05a22b4918ad303f147d6b0d0ae9038bd1af1f810a5553b04f3542ab9bcff96'


def archive_spatial():
    # Execute only the five pinned native spatial helpers in isolation on
    # small CPU stubs, not remote model import, weights or native runtime.
    data=ARCHIVE.read_bytes()
    assert a.sha(data)==ARCHIVE_SHA
    module=ast.parse(data)
    cls=next(x for x in module.body if isinstance(x,ast.ClassDef) and x.name=='AutoencoderKL')
    names=set(a.METHODS)-{'decode'} | {'_local_tile_indices'}
    methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {x.name for x in methods}==names
    mock_decode=ast.parse('def decode(self,z):\n    return z[:,:1,:1].repeat_interleave(16,-2).repeat_interleave(16,-1)\n').body[0]
    sample=ast.ClassDef(name='SpatialOnly',bases=[],keywords=[],body=methods+[mock_decode],decorator_list=[],type_params=[])
    source=ast.fix_missing_locations(ast.Module(body=[sample],type_ignores=[]))
    namespace=dict(torch=torch,math=__import__('math'))
    exec(compile(source,str(ARCHIVE),'exec'),namespace)
    obj=namespace['SpatialOnly']()
    obj.parallel_tiling=False
    obj.stack_tiling=False
    obj.vae_ratio=16
    obj.decoder_tile_size=256
    obj.decoder_tile_overlap_min=64
    return obj


class Evidence(unittest.TestCase):
    def test_authenticate_full_36_site_C103_receipt(self):
        true=(HERE/'ts58_c103_20261210.json').read_bytes()
        self.assertEqual(a.sha(true),a.C103_RECEIPT)
        # Only the original receipt is local; this gate is a schema fixture,
        # must fail the real digest, and is never saved or used in a launch.
        g=dict(scope='convrot_ts58_card0_c103',run_id=a.tile.RUN,project_in_progress_verified=True,
               start_comment='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+a.C103_COMMENT,
               sources={**dict.fromkeys(a.tile.MANIFEST,'a'*64),**a.PINS},
               lease=dict(host='ts-58',pool='dormant',note='#30:e2e20261210c109'),clock={},
               cann_env_sha256=a.pin.FULL_CANN,bridge_sha256=runtime.BRIDGE_SHA)
        b=json.dumps(g).encode()
        with self.assertRaisesRegex(ValueError,'changed original C103'):
            a.history(original,true,b,runtime.BRIDGE_SHA)
        with patch.object(a,'C103_GATE',a.sha(b)):
            pins,row=a.history(original,true,b,runtime.BRIDGE_SHA)
            self.assertEqual(set(pins),a.tile.MANIFEST)
            self.assertTrue(row['old_gate_is_historical_only'])
            self.assertAlmostEqual(row['c103_tile_wall_s'],43.74715391)
            self.assertLess(row['c103_peak_reserved_bytes'],a.tile.CAP)
        result=json.loads(true)
        site=result['native_tile_walk']['sites']['35']['legs']['poison_tail']
        site['full_live_half_word_differences_vs_clean']=1
        changed=json.dumps(result).encode()
        with patch.object(a,'C103_GATE',a.sha(b)),patch.object(a,'C103_RECEIPT',a.sha(changed)):
            with self.assertRaisesRegex(ValueError,'live coverage/stability'):
                a.history(original,changed,b,runtime.BRIDGE_SHA)

    def test_distinct_fresh_C113_scope_and_exact_manifest(self):
        cases=NS(CASES={'c114':('c114_video_window',600,730,[])}, COMMENT='123',files=lambda k:tuple(a.MANIFEST),
                 parent=lambda k:a.PARENT,comment=lambda k:'9981')
        self.assertEqual(a.registration(cases),'9981')
        self.assertEqual(len(a.MANIFEST),32)
        for k,v in (('parent',lambda k:a.tile.PARENT),('comment',lambda k:a.C103_COMMENT),('files',lambda k:tuple(a.tile.MANIFEST))):
            with patch.object(cases,k,v),self.assertRaisesRegex(ValueError,'wrong C114 fresh'):
                a.registration(cases)


class Spatial(unittest.TestCase):
    def test_exact_native_grid_covers_every_input_and_output_boundary(self):
        obj=archive_spatial()
        self.assertEqual(obj.split_tiles(448,True),([0,192],[256,256],[64]))
        self.assertEqual(obj.split_tiles(800,True),([0,176,352,544],[256,256,256,256],[80,80,64]))
        z=torch.from_numpy(a.frozen_latent(np))
        count=np.zeros((448,800),np.uint8)
        for index,(y,x,h,w) in enumerate(a.spatial_plan()):
            count[y:y+h,x:x+w]+=1
            i,j=y//16,x//16
            tx=z[...,i:i+16,j:j+16]
            row=a._check_input_view(torch,tx,z,index)
            self.assertTrue(row['exact_native_slice_view'])
            self.assertEqual((row['latent_y'],row['latent_x']),(i,j))
            if index in (0,7):
                self.assertEqual(a.sha(np.ascontiguousarray(tx.numpy())),a.BOUNDARY_SHA[0 if index==0 else 1])
                with self.assertRaisesRegex(ValueError,'slice storage'):
                    a._check_input_view(torch,tx.clone(),z,index)
        np.testing.assert_array_equal(count,np.ones_like(count))
        self.assertEqual(math_words(a.OUTPUT),30105600)
        self.assertEqual(a.blend_plan()[-2:],((7,3,-2,64),(7,6,-1,64)))

    def test_archived_grid_calls_native_blend_and_crop_and_restores_on_stop(self):
        api=NS(npu=NS(current_stream=lambda:NS(npu_stream=1),max_memory_reserved=lambda _:0),float32=torch.float32,
               float16=torch.float16,int32=torch.int32,is_autocast_enabled=lambda _:True,get_autocast_dtype=lambda _:torch.float16)
        obj=archive_spatial()
        z=torch.from_numpy(a.frozen_latent(np))
        class SpatialStub(a.Window):
            def decode(self,fn,t):
                self.guard()
                i=len(self.tiles)
                self.report['tiles'].append(a._check_input_view(torch,t,self.window,i))
                self.calls_seen+=1
                if i==self.failure:
                    raise ValueError('mock ordered refusal')
                out=fn(t)
                self.tiles.append(out)
                return out
        for failure in (None,6):
            with self.subTest(failure=failure):
                r={}
                tracker=SpatialStub(api,None,obj,None,(),torch.device('cpu'),lambda:True,r)
                tracker.failure=failure
                tracker.calls_seen=0
                tracker.window=z
                with patch.object(a,'OUTPUT',(1,1,1,448,800)):
                    if failure is None:
                        with a.observers(obj,ARCHIVE,tracker,r) as decode:
                            out=decode(z)
                        self.assertEqual(tracker.calls_seen,8)
                        self.assertEqual(r['spatial_walk']['actual_tile_indices'],list(range(8)))
                        self.assertEqual([(x['tile'],x['previous_raw_tile'],x['axis'],x['overlap']) for x in tracker.blends],list(a.blend_plan()))
                        crops={}
                        a.check_crops(torch,out,tracker.tiles,tracker.post_blend,crops)
                        self.assertEqual((crops['checked_words'],crops['different_words']),(448*800,0))
                        out[...,447,799]+=1.
                        with self.assertRaisesRegex(ValueError,'crop assembly'):
                            a.check_crops(torch,out,tracker.tiles,tracker.post_blend,{})
                    else:
                        with self.assertRaisesRegex(ValueError,'mock ordered refusal'):
                            with a.observers(obj,ARCHIVE,tracker,r) as decode:
                                decode(z)
                        self.assertEqual((tracker.calls_seen,len(tracker.tiles),len(tracker.blends)),(7,6,0))
                self.assertFalse(tracker.running_tiles)
                self.assertTrue(r['native_methods_restored'])
                self.assertTrue(all(name not in vars(obj) for name in a.METHODS))

    def test_nonfinite_first_failed_site_preserves_extent_without_writeback(self):
        api=NS(npu=NS(current_stream=lambda:NS(npu_stream=1),max_memory_reserved=lambda _:0),
               float16=torch.float16,is_autocast_enabled=lambda _:True,get_autocast_dtype=lambda _:torch.float16,
               autocast=lambda *args,**kwargs:nullcontext())
        row={}
        w=a.Window(api,None,None,None,(),torch.device('cpu'),lambda:True,row)
        w.running_tiles=True
        w.tiles=[None]*6  # logical extent only; no model tensors
        w.walk=a.tile.Walk(a.tile.BLOCKS,{})
        w.walk.state='block:in'
        w.walk.start_block(0)
        w.walk.step('attention:in','flash:in')
        def fail(*args,report,**kw):
            report['reference']=dict(violations=1,agreement_max_abs=float('nan'))
            raise ValueError('injected nonfinite reference')
        x=torch.zeros(a.tile.ATTN_SHAPE,dtype=torch.float16)
        with patch.object(a.fa,'qualify_site',fail),self.assertRaisesRegex(ValueError,'injected nonfinite'):
            w.flash(x,x,x)
        self.assertEqual((w.walk.returns,w.report['actual_qualified_sites']),([],0))
        f=w.report['first_failed_site']
        self.assertEqual((f['tile'],f['block']),(6,0))
        self.assertIsNone(f['partial_scalar_gate']['reference']['agreement_max_abs'])
        json.dumps(row,allow_nan=False)

    def test_native_midpoint_and_body_poison_discriminators(self):
        obj=archive_spatial()
        low=torch.ones((1,1,1,256,256),dtype=torch.float32)
        high=-2*low
        for axis,n in ((-2,64),(-1,80)):
            out=obj.blend(low,high,n,axis)
            r=a.check_blend(torch,low,high,out,axis,n)
            self.assertEqual((r['first_line_word_differences'],r['midpoint_word_differences'],r['unchanged_body_word_differences']),(0,0,0))
            out.select(axis,n//2).view(1,1,1,-1)[...,0]+=1.
            r=a.check_blend(torch,low,high,out,axis,n)
            self.assertEqual(r['midpoint_word_differences'],1)


def math_words(shape):
    return int(np.prod(shape))


if __name__=='__main__':
    unittest.main()
