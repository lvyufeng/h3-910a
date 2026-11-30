"""Independent target-layout readback tests (no model data or device)."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import prepare_community as prep
from test_community import bf16, fixture, np
import verify_singularity_native as verify


@unittest.skipIf(np is None,'NumPy not available')
class ByteAuditTest(unittest.TestCase):
    def test_qkv_stream_to_grouped_is_full_uint16_equality(self):
        heads, dim, channels = 3, 2, 5
        tensor=np.arange(3*heads*dim*channels,dtype='<f4').reshape(3*heads*dim,channels)
        expected=tensor.reshape(3,heads,dim,channels).transpose(1,0,2,3).astype('<f2').reshape(tensor.shape)
        with TemporaryDirectory() as td:
            root=Path(td).resolve()
            _,src=fixture(root/'src', {'t':('BF16',tensor.shape,bf16(tensor))})
            _,dst=fixture(root/'dst', {'t':('F16',tensor.shape,expected.tobytes())})
            name='blocks.2.attn.qkv_proj.weight'
            pairs=list(verify.chunk_pairs(name,src['t'],dst['t'],heads=heads,head_dim=dim))
            self.assertEqual(len(pairs),2)
            self.assertTrue(all(got==want for want,got in pairs))
            self.assertNotEqual(prep.slice_bytes(dst['t']),tensor.astype('<f2').tobytes())

    def test_f32_preserves_exact_signed_zero_bits(self):
        with TemporaryDirectory() as td:
            root=Path(td).resolve(); raw=bytes.fromhex('000000800100803f')
            _,src=fixture(root/'src', {'t':('F32',(2,),raw)})
            _,dst=fixture(root/'dst', {'t':('F32',(2,),raw)})
            self.assertEqual(list(verify.chunk_pairs('island',src['t'],dst['t'])),[(raw, raw)])
            changed=raw[:3]+b'\0'+raw[4:]
            _,wrong=fixture(root/'wrong', {'t':('F32',(2,),changed)})
            self.assertEqual(list(verify.chunk_pairs('island',src['t'],wrong['t'])),[(raw, changed)])

    def test_bf16_to_f16_rejects_overflow_and_nonfinite(self):
        for raw in ('8047','807f','c07f'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                verify.convert_words(bytes.fromhex(raw))


if __name__=='__main__': unittest.main()
