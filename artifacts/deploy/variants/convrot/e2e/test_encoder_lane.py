"""Offline contracts for the private encoder harness. No model or device run."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch
from . import encoder_lane as e


class EncoderContracts(unittest.TestCase):
    def test_immutable_source_and_shards(self):
        here=Path(__file__).resolve().parent; src=here.parents[3]/'diagnostics/round126/native_sources'; m=json.loads((here.parents[1]/'fastvideo/release_metadata/component-identities-323.json').read_bytes())['objects']
        for name,h in e.OFFLOADER.items():self.assertEqual(hashlib.sha256((src/(name+'.py')).read_bytes()).hexdigest(),h)
        self.assertEqual(e.SHARD_BYTES,sum(m['text_encoder/'+n]['bytes'] for n in e.NAMES)); self.assertEqual(len(e.NAMES),14)
        self.assertEqual(hashlib.sha256((src.parent.parent/'round124/NPU_encoder_FP16_executed124.py').read_bytes()).hexdigest(),e.c.NATIVE_ENCODER)

    def test_measured_not_estimated_presentation(self):
        x=json.loads(Path(__file__).with_name('ts58_c47_20261210.json').read_bytes())['tokenizer']
        self.assertEqual([x[k] for k in ('input_ids_sha256','token_tags_sha256','pixels_sha256')],[e.IDS,e.TAGS,e.PIX]); self.assertEqual(x['text_len'],734);self.assertEqual(x['pixel_shape'],[2800,1536]);self.assertEqual(x['grid_thw'],[[1,28,50]]*2)

    def test_select_only_released_extractor(self):
        for name,group in [('model.language_model.layers.49.mlp.up_proj.weight',('text',49)),('model.visual.blocks.26.attn.proj.weight',('vision',26)),('model.visual.deepstack_merger_list.2.norm.weight',('shared',0)),('model.language_model.embed_tokens.weight',('shared',0)),('model.language_model.layers.50.mlp.up_proj.weight',None),('model.language_model.norm.weight',None),('lm_head.weight',None)]:self.assertEqual(e._group(name),group)
        with self.assertRaises(ValueError):e._group('model.language_model.lm_head.weight')

    def test_metadata_geometry_refuses_gaps_or_duplicate_keys(self):
        def check(d,extent=12):
            s=json.dumps(d).encode();return e._header(BytesIO(struct.pack('<Q',len(s))+s),len(s)+8+extent)
        t=dict(dtype='BF16',shape=[2,3],data_offsets=[0,12]);self.assertEqual(check({'a':t}),{'a':('BF16',(2,3),12)})
        for d in [dict(t,dtype='F8'),dict(t,shape=[2,4]),dict(t,data_offsets=[2,14]),dict(t,data_offsets=[0,10])]:
            with self.assertRaises(ValueError):check({'a':d})
        with self.assertRaises(ValueError):check({'a':t,'b':t})
        with self.assertRaises(ValueError):check({'a':t},14)
        with self.assertRaises(ValueError):e._json('{"weight":1,"weight":3}')

    def test_host_and_hbm_budget_refusal_before_load(self):
        g=e.G;i=dict(selected_parameter_bytes_fp16=48*g,max_text_block_bytes=g,npu_staging_bytes=5*g)
        kw=dict(host_limit=140*g,device_limit=12*g,workspace=4*g)
        self.assertEqual(e._budget(i,(120*g,2*g),(30*g,32*g,g),**kw)['npu_increment_budget_bytes'],9*g)
        for host,card,bad in [((80*g,2*g),(30*g,32*g,g),kw),((120*g,40*g),(30*g,32*g,g),kw),((120*g,g),(8*g,32*g,g),kw),((120*g,g),(26*g,32*g,5*g),kw),((120*g,g),(30*g,32*g,g),dict(kw,workspace=g)),((120*g,g),(30*g,32*g,g),dict(kw,device_limit=64*g))]:
            with self.subTest(host=host,card=card,bad=bad),self.assertRaises(ValueError):e._budget(i,host,card,**bad)

    def test_nested_v1_and_v2_memory_caps_are_not_ignored(self):
        import tempfile
        for v in (1,2):
            with tempfile.TemporaryDirectory() as d:
                root=Path(d);p=root/'user-0.slice';leaf=p/'session-98537.scope';leaf.mkdir(parents=True)
                lim,use=('memory.limit_in_bytes','memory.usage_in_bytes') if v==1 else ('memory.max','memory.current')
                for item,cap,used in [(root,4096,0),(p,2048,2000),(leaf,900,60)]:
                    (item/lim).write_text(str(cap));(item/use).write_text(str(used))
                entries=('8:memory:' if v==1 else '0::')+'/user.slice/user-0.slice/session-98537.scope'; mounts=f'12 11 0:9 /user.slice {root} rw - '+('cgroup cgroup rw,memory' if v==1 else 'cgroup2 cgroup rw')
                self.assertEqual(e._cgroup_limit(entries,mounts),48)
                with self.assertRaises(ValueError):e._cgroup_limit(entries,mounts.replace('/user.slice ', '/other.slice '))

    def test_denied_run_never_imports_or_touches_shards(self):
        for api in (e.preflight,e.run_c31_hidden):
            with patch.object(e.c,'_small',side_effect=AssertionError),patch.object(e,'_metadata',side_effect=AssertionError),self.assertRaisesRegex(ValueError,'authorization'):
                api(authorize=lambda:False,host_limit_bytes=1,device_limit_bytes=1,workspace_bytes=1)

    def test_chunked_gqa_math_and_causal_boundary_on_small_fixture(self):
        import torch
        rng=torch.Generator().manual_seed(883); q=torch.randn(1,4,79,8,generator=rng).half();k=torch.randn(1,2,79,8,generator=rng).half();v=torch.randn(1,2,79,8,generator=rng).half()
        def ref(k,v):
            # Per-query/per-head independent fixture oracle, including at row 64.
            return torch.stack([torch.stack([torch.softmax((q[0,h,i].float()*k[0,h//2,:i+1].float()).sum(-1)*(8**(-.5)),0)@v[0,h//2,:i+1].float() for i in range(79)]) for h in range(4)])[None].half()
        out=e._causal_math(torch,q,k,v); torch.testing.assert_close(out,ref(k,v),atol=2e-4,rtol=1e-3)
        kk=k.clone();vv=v.clone();kk[:,:,65:]*=-77;vv[:,:,65:]+=42
        changed=e._causal_math(torch,q,kk,vv);self.assertTrue(torch.equal(out[:,:,:65],changed[:,:,:65]));self.assertFalse(torch.equal(out[:,:,65:],changed[:,:,65:]))
        with self.assertRaisesRegex(ValueError,'unexpected Qwen attention ABI'):e._causal(torch,q,k,v)

    def test_no_hidden_promotion_from_synthetic_inputs(self):
        import torch
        kw=dict(input_ids=torch.ones(734,dtype=torch.long),image_grid_thw=torch.tensor([[1,28,50]]*2),pixel_values=torch.zeros(2800,1536));tags=torch.ones(734,dtype=torch.long)
        with self.assertRaisesRegex(ValueError,'presentation bytes'):e._bind_presentation(torch,kw,tags)
        with self.assertRaisesRegex(ValueError,'geometry'):e._bind_presentation(torch,dict(kw,image_grid_thw=torch.tensor([[1,14,25]]*2)),tags)

if __name__=='__main__':unittest.main()
