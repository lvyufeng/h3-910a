"""Offline tests only; no target contact or model weights."""
import hashlib,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from . import c67_encoder as c
from .test_plain_tp1_encoder import original

class C67(unittest.TestCase):
    def test_pinned_c62_and_ancestry(self):
        d=Path(__file__).parent; keys=(52,53,56,59,61,62);raw=[(d/f'ts58_c{k}_20261210.json').read_bytes() for k in keys];env={f'H3_C{k}_RECEIPT_SHA256':hashlib.sha256(a).hexdigest() for a,k in zip(raw,keys)}
        c.controls(raw,env);self.assertEqual(env['H3_C62_RECEIPT_SHA256'],c.P62)
        with self.assertRaises(ValueError):c.controls(raw,{**env,'H3_C62_RECEIPT_SHA256':'0'*64})
        self.assertEqual(c.PINS['c62_encoder.py'],hashlib.sha256((d/'c62_encoder.py').read_bytes()).hexdigest())
    def test_true_archive_fn_against_analytic_and_batch_matmul(self):
        import torch as t
        n=original(t);self.assertEqual(c._probe(t,n,t.device('cpu'))['pairs_exact'],384);cls=n.MiniMaxH3Qwen3VLTextRotaryEmbedding;m=cls(SimpleNamespace(head_dim=128,rope_parameters={'rope_theta':1000000.,'mrope_section':[24,20,20]}));pos=t.arange(3*734,dtype=t.int64).view(3,1,734);x=t.empty(1,dtype=t.float16);r={'elementwise_calls':0,'unchanged_bf16_calls':0};a,b=c._replace(t,n,m,x,pos,cls.forward,r);o,p=m(x,pos);self.assertTrue(t.equal(a,o));self.assertTrue(t.equal(p,b));self.assertEqual(r['elementwise_calls'],1)
    def test_hf_bf16_path_left_to_original(self):
        import torch as t
        n=SimpleNamespace(_text_hf_math_enabled=lambda:True);x=SimpleNamespace(dtype=t.bfloat16,device=SimpleNamespace(type='npu'));orig=Mock(return_value=object());r={'unchanged_bf16_calls':0,'elementwise_calls':0};self.assertIs(c._replace(t,n,None,x,None,orig,r),orig.return_value);orig.assert_called_once_with(None,x,None);self.assertEqual(r['unchanged_bf16_calls'],1)

if __name__=='__main__':unittest.main()
