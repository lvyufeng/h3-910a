"""CPU-only data/guard tests. No weights, accelerator, inference, or downloaded code."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import conditioning as c


class TinyTokenizer:
    table={'<Picture 1>: ':[11,12],'<Picture 2>: ':[13],c.PRIMARY_PROMPT:[21,22,23]}
    unk_token_id=0
    def __call__(self,s,*,add_special_tokens):
        assert add_special_tokens is False
        return {'input_ids':self.table[s]}
    def convert_tokens_to_ids(self,s):
        return {'<|vision_start|>':101,'<|image_pad|>':102,'<|vision_end|>':103}[s]


class ConditioningTests(unittest.TestCase):
    def test_no_unauthorized_reads_or_device_imports(self):
        for api in (c.encode_c31_pair,c.prepare_c31_text):
            for invalid in (None,lambda:False,lambda:1):
                with patch.object(c.socket,'gethostname',side_effect=AssertionError('host access before approval')):
                    with self.assertRaisesRegex(ValueError,'authorization'): api(authorize=invalid)
            with patch.object(c.socket,'gethostname',return_value='other'):
                with self.assertRaisesRegex(ValueError,'ts-58'): api(authorize=lambda:True)

    def test_image_and_latent_pins_exactly_c38(self):
        here=Path(c.__file__).parent; r=json.loads((here/'ts58_c38_encode_pair_20261210.json').read_text())
        self.assertFalse(r['completed']); self.assertFalse(r['casts']); self.assertEqual(r['parameter_bytes'],721351552)
        for item in r['cases']:
            self.assertEqual((item['input_sha256'],item['latent_sha256'],item['shape'],item['dtype']),
                             (c.INPUT[item['image']],c.ROWS[item['image']],[350,96],'torch.float32'))
        primary=json.loads((here.parent/'ts133_benchmark_20261209.json').read_text())
        self.assertEqual(c.PRIMARY_PROMPT,primary['request']['prompt'])
        self.assertNotIn('first_frame_sha256',primary['request'])

    def test_native_source_and_release_pins(self):
        here=Path(c.__file__).parent
        r=here.parents[3]/'diagnostics/round124'
        for name,h in [('NPU_vae_before124.py',c.VAE_SOURCE),('NPU_preprocessing124.py',c.NATIVE_PREP),('NPU_encoder_FP16_executed124.py',c.NATIVE_ENCODER)]:
            self.assertEqual(c._sha((r/name).read_bytes()),h)
        b=(here.parents[1]/'fastvideo/release_metadata/component-identities-323.json').read_bytes()
        self.assertEqual(c._sha(b),c.RELEASE_MANIFEST_SHA); ob=json.loads(b)['objects']
        w=ob['video_vae/source/model.safetensors']; self.assertEqual((w['bytes'],w['digest']),c.VAE_WEIGHT)
        for d,p in [('processor',c.PROC_FILES),('tokenizer',c.TOKEN_FILES)]:
            self.assertEqual(p,{k.split('/')[1]:(v['bytes'],v['digest']) for k,v in ob.items() if k.startswith(d+'/')})

    def test_frozen_multimodal_segments_tags_and_counts(self):
        self.assertEqual(c._counts([[1,2,4],[1,2,2]],2),[2,1]); ids,tags=c._presentation(TinyTokenizer(),c.PRIMARY_PROMPT,[2,1]);
        self.assertEqual(ids,[11,12,101,102,102,103,13,101,102,103,21,22,23]);self.assertEqual(tags,[1,1,0,0,0,0,1,0,0,0,1,1,1]);
        self.assertNotEqual(ids,TinyTokenizer.table[c.PRIMARY_PROMPT]); self.assertNotEqual(tags,[1]*len(ids))

    def test_bad_vision_and_reserved_ids_rejected(self):
        for grids,merge in [([[1,2,2]],2),([[2,2,2],[1,2,2]],2),([[1,1,3],[1,2,2]],2),([[1,2,2],[1,2,2]],True),([[1,4096,2048],[1,2,2]],2)]:
            with self.subTest(grids=grids,merge=merge),self.assertRaises(ValueError): c._counts(grids,merge)
        for counts in ([1,True],[1,0],[1],[1,9000]):
            with self.assertRaises(ValueError): c._presentation(TinyTokenizer(),c.PRIMARY_PROMPT,counts)
        tok=TinyTokenizer()
        with patch.object(tok,'convert_tokens_to_ids',return_value=0),self.assertRaises(ValueError): c._presentation(tok,c.PRIMARY_PROMPT,[1,1])
        with patch.dict(tok.table,{c.PRIMARY_PROMPT:[101]}),self.assertRaises(ValueError): c._presentation(tok,c.PRIMARY_PROMPT,[1,1])

    def test_target_weight_read_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.fixture'; p.write_bytes(b'fixed'); s=c._weight_stamp(p,(5,c._sha(b'fixed')),lambda:True); self.assertEqual(s,c._stamp(p.stat()))
            for want,permit in [((6,'x'),True),((5,c._sha(b'other')),True),((5,c._sha(b'fixed')),False)]:
                with self.assertRaises(ValueError): c._weight_stamp(p,want,lambda:permit)
            with self.assertRaises(ValueError): c._small(p,4)

    def test_validate_boundary_rows_without_model(self):
        import torch
        # Synthetic checksum override is private to this offline test.
        a=torch.zeros(350,96,dtype=torch.float32); b=torch.ones_like(a); baseline={'first':c._tensor_sha(a),'last':c._tensor_sha(b)}
        with patch.object(c,'ROWS',baseline):
            self.assertEqual(c._check_rows(torch,'first',a),baseline['first']); self.assertEqual(c._check_rows(torch,'last',b),baseline['last'])
            for invalid in (b,a.half(),a[:349],a+float('nan')):
                with self.assertRaises(ValueError): c._check_rows(torch,'first',invalid)

    def test_hidden_report_never_upgrades_precision_or_passes_parity(self):
        import torch
        tags=torch.tensor([1,0]); a=torch.ones(2,5120,dtype=torch.float16)
        with patch.object(c,'_target'):
            for x in (a,a.bfloat16()):
                result=c.inspect_native_hidden(authorize=lambda:True,hidden=x,tags=tags); self.assertEqual(result['observed_dtype'],str(x.dtype)); self.assertEqual(result['dtype_matches_stock_return'],x.dtype==torch.bfloat16);self.assertFalse(result['parity_4090']);self.assertFalse(result['production_admitted'])
            for x in (a[0],a+float('nan'),a.long()):
                with self.assertRaises(ValueError): c.inspect_native_hidden(authorize=lambda:True,hidden=x,tags=tags)

    def test_prepare_c31_text_target_adapter_offline_only_mock(self):
        import sys,types,torch
        from unittest.mock import MagicMock
        tok=TinyTokenizer(); fake=types.ModuleType('transformers'); fake.Qwen2TokenizerFast=MagicMock();fake.Qwen2TokenizerFast.from_pretrained.return_value=tok
        proc=MagicMock(); proc.image_processor.merge_size=2; proc.image_processor.return_value={'pixel_values':torch.zeros(12,3),'image_grid_thw':torch.tensor([[1,2,4],[1,2,2]])}; fake.Qwen3VLProcessor=MagicMock();fake.Qwen3VLProcessor.from_pretrained.return_value=proc
        prep=types.ModuleType('preprocessing'); i,t=c._presentation(tok,c.PRIMARY_PROMPT,[2,1]); prep.build_minimax_h3_presentation=MagicMock(return_value=(torch.tensor(i),torch.tensor(t)))
        key='vllm_omni.model_executor.models.minimax_h3.preprocessing'
        with patch.dict(sys.modules,{'transformers':fake,key:prep}),patch.object(c,'_target'),patch.object(c,'_check_source'),patch.object(c,'_verify_components',return_value={}),patch.object(c,'_rgb',return_value=MagicMock()):
            kw,tags,r=c.prepare_c31_text(authorize=lambda:True); self.assertEqual(set(kw),{'input_ids','pixel_values','image_grid_thw'}); self.assertEqual(kw['input_ids'].tolist(),i); self.assertEqual(tags.tolist(),t)
            for flag in ('parity_4090','hidden_states_available','production_admitted'): self.assertIs(r[flag],False)
            self.assertIs(fake.Qwen3VLProcessor.from_pretrained.call_args.kwargs['local_files_only'],True); self.assertIs(fake.Qwen2TokenizerFast.from_pretrained.call_args.kwargs['local_files_only'],True)
            prep.build_minimax_h3_presentation.return_value=(torch.tensor(i),torch.zeros(len(t),dtype=torch.long))
            with self.assertRaisesRegex(ValueError,'presentation drift'): c.prepare_c31_text(authorize=lambda:True)


if __name__=='__main__': unittest.main()
