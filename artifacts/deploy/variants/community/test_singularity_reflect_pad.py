"""Scope tests for the exact Ref2VA image-encode compatibility (no accelerator)."""
from pathlib import Path
import ast
import json
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import singularity_reflect_pad as m


class Tensor:
    def __init__(self,fmt,device='npu',ndim=5):
        self.fmt=fmt; self.ndim=ndim; self.device=types.SimpleNamespace(type=device)
        self.shape=(1,2,1,7,9); self.dtype='half'


class ReflectPadTest(unittest.TestCase):
    def test_guard_is_on_actual_encode_images_and_pins_source(self):
        fake=('def local(self, image, logger):\n    if 1:\n        if 1:\n            if 1:\n                if 1:\n'+m.TARGET).encode()
        with self.assertRaisesRegex(ValueError,'native VAE wrapper'):
            m.patch(fake)
        with patch.object(m,'SOURCE_PIN',__import__('hashlib').sha256(fake).hexdigest()):
            out=m.patch(fake).decode(); self.assertEqual(out.count('self.model.encode_images('),1)
            self.assertIn('use_fp16_latent=True',out); self.assertIn('with image_reflection_scope() as _sing_pad:',out)
            ast.parse(out)

    def test_original_pad_called_and_restored_on_error(self):
        def original(x,pads,mode='constant',value=None):return x.fmt,mode,value
        F=types.ModuleType('torch.nn.functional'); F.pad=original
        nn=types.ModuleType('torch.nn'); nn.functional=F
        t=types.ModuleType('torch'); t.nn=nn
        n=types.ModuleType('torch_npu')
        n.get_npu_format=lambda x:x.fmt
        def cast(x,fmt):
            y=Tensor(fmt); y.device=x.device; return y
        n.npu_format_cast=cast
        pads=(0,1,0,1,0,0)
        with patch.dict(sys.modules,{'torch':t,'torch.nn':nn,'torch.nn.functional':F,'torch_npu':n}):
            with self.assertRaisesRegex(RuntimeError,'deliberately fail'):
                with m.image_reflection_scope() as count:
                    self.assertEqual(F.pad(Tensor(32),pads,'reflect'),(30,'reflect',None))
                    self.assertEqual(F.pad(Tensor(2),pads,'reflect'),(2,'reflect',None))
                    self.assertEqual(F.pad(Tensor(32,device='cpu'),pads,'reflect'),(32,'reflect',None))
                    self.assertEqual(F.pad(Tensor(32),pads,'replicate'),(32,'replicate',None))
                    self.assertEqual(count,{'casts':1,'scoped':2})
                    raise RuntimeError('deliberately fail')
            self.assertIs(F.pad,original)

    def test_accept_passing_canary_only(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d).resolve()/'canary.json'
            r={'scope':'ncdhw_same_native_reflection_exact_scope','host':'ascend88','passed':True,'cases':6,'word_differences':0,'scope_restored':True,'expected_packed_failure':True}
            f.write_text(json.dumps(r)); self.assertEqual(len(m.check_canary(f)),64)
            f.write_text(json.dumps({**r,'word_differences':1}));
            with self.assertRaisesRegex(ValueError,'bit-exact'):m.check_canary(f)


if __name__=='__main__':unittest.main()
