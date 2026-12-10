"""CPU fixtures using the original archive's classes with import-only dependency stubs."""
import hashlib,importlib.util,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from types import ModuleType
from . import c56_encoder as runner,plain_tp1_encoder as plain


def original(t):
    here=Path(plain.__file__).parent;file=here.parents[3]/'diagnostics/round124/NPU_encoder_FP16_executed124.py';assert hashlib.sha256(file.read_bytes()).hexdigest()==plain.c.NATIVE_ENCODER
    deps={}
    for name,symbols in {'vllm.logger':{'init_logger':lambda n:None},'vllm.model_executor.layers.linear':{'LinearBase':t.nn.Module,'UnquantizedLinearMethod':type('Method',(),{})},'vllm.model_executor.layers.quantization.base_config':{'QuantizationConfig':object},'vllm_omni.diffusion.layers.norm':{'RMSNorm':t.nn.Module},'vllm_omni.diffusion.offloader.module_residency':{'BoundedAllocatorCache':object,'PinnedModuleStager':object}}.items():
        mod=ModuleType(name);mod.__dict__.update(symbols);deps[name]=mod
    with patch.dict(sys.modules,deps):
        spec=importlib.util.spec_from_file_location('original_c56_test',file);n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);return n

class PlainTests(unittest.TestCase):
    def test_tp1_all_original_loaders_and_three_forwards(self):
        import torch as t
        n=original(t);before=(n._tp_range,getattr(n,plain.QN),getattr(n,plain.GN),getattr(n,plain.RN));counts=plain.counters()
        with plain.installed(n,t,counts):
            val=plain.toy(t,n,t.device('cpu'));self.assertEqual(set(val),{'row','gate_up','qkv'});self.assertTrue(all(x['exact'] for x in val.values()));self.assertEqual(counts['module_apply'],{'qkv':1,'gate_up':1,'row':1});self.assertEqual(counts['load_parts'],{'qkv:q':1,'qkv:k':1,'qkv:v':1,'gate_up:0':1,'gate_up:1':1,'row:None':1})
            with self.assertRaises(ValueError):n._tp_range(object())
            with self.assertRaises(ValueError):getattr(n,plain.RN)(None,16,16,t.bfloat16)
            with self.assertRaises(ValueError):getattr(n,plain.QN)(None,16,2,1,8,t.float16,quant_config=object())
        self.assertEqual((n._tp_range,getattr(n,plain.QN),getattr(n,plain.GN),getattr(n,plain.RN)),before)

    def test_unmodified_parent_attention_and_mlp_keep_split_paths(self):
        import torch as t
        n=original(t);cnt=plain.counters()
        class Parent(t.nn.Module):pass
        with plain.installed(n,t,cnt):
            g=getattr(n,plain.GN)(None,16,16,t.float16);r=getattr(n,plain.RN)(None,16,16,t.float16);eye=t.eye(16,dtype=t.float16)
            for i,k in enumerate((2,5)):g.weight.weight_loader(g.weight,k*eye,i)
            r.weight.weight_loader(r.weight,eye);p=Parent();p.gate_up_proj=g;p.down_proj=r
            actual=n.MiniMaxH3Qwen3VLTextMLP.forward(p,eye);self.assertTrue(t.equal(actual,t.nn.functional.silu(2*eye)*(5*eye)));self.assertEqual(cnt['module_apply'],{'row':1});self.assertFalse(n._is_quantized_linear(g))

    def test_sealed_c52_and_c53_only(self):
        d=Path(__file__).parent;a=(d/'ts58_c52_20261210.json').read_bytes();b=(d/'ts58_c53_20261210.json').read_bytes();runner.control(a,b,runner.P52,runner.P53)
        for a0,b0,p52,p53 in [(a,b,None,runner.P53),(a,b,runner.P52,None),(a,b+b'\n',runner.P52,runner.P53),(a+b'\n',b,runner.P52,runner.P53)]:
            with self.assertRaises(ValueError):runner.control(a0,b0,p52,p53)

if __name__=='__main__':unittest.main()
