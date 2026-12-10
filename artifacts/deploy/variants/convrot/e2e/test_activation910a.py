"""CPU-only word-level tests. Run: OMP_NUM_THREADS=1 python -B test_activation910a.py"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import unittest

import torch

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


oracle_path = HERE.parent / 'ck_activation_contract.py'
if hashlib.sha256(oracle_path.read_bytes()).hexdigest() != '4641d966f0c3fa4d03449058fe90d4b251095cf885b186d02daa4d3aed326a43':
    raise RuntimeError('local CK oracle source no longer matches pinned version')
ck = _load('ck_activation_contract', oracle_path)
a = _load('activation910a', HERE / 'activation910a.py')


class TestCKActivation(unittest.TestCase):
    def test_c02_full_rows_and_unrounded_scale_words(self):
        pins = json.loads((HERE.parent / 'ckquant_c02_validation_20261208.json').read_text())['stations']
        x = a.frozen_c02_input()
        q, s = a._activation_math(x)
        self.assertEqual((x.dtype, q.dtype, s.dtype), (torch.float32, torch.int8, torch.float32))
        self.assertEqual((q.shape, s.shape), ((16, 5376), (16,)))
        for name, tensor in [('float_input', x), ('activation_i8', q), ('activation_row_scale', s)]:
            self.assertTrue(tensor.is_contiguous())
            self.assertEqual(a._cpu_digest(tensor), pins[name], name)
        expected = [ck.row_to_i8(row, 'bf16') for row in x.tolist()]
        q_ref = b''.join(ck.as_bytes(row) for row, _ in expected)
        s_ref = b''.join(struct.pack('<f', scale) for _, scale in expected)
        self.assertTrue(q.numpy().tobytes() == q_ref, 'signed I8 byte mismatch')
        self.assertTrue(s.numpy().tobytes() == s_ref, 'FP32 scale word mismatch')

    def test_fht_order_across_groups(self):
        g = torch.Generator().manual_seed(481)
        x = torch.randn((2, 768), generator=g) * torch.pow(2., torch.randint(-16, 16, (2, 768), generator=g))
        x[0, :4] = torch.tensor([2.0**24, 1, -(2.0**24), -1])  # non-associative FP32 witness
        rows = x.tolist()
        expected = [v for row in rows for start in range(0, 768, 256) for v in ck.fht_group(row[start:start + 256])]
        raw = struct.pack(f'<{len(expected)}f', *expected)
        self.assertTrue(a._rotate(x).numpy().tobytes() == raw)

    def test_rne_midpoint_neighbours_on_both_signs(self):
        # Even/odd retained bit, exponent carry, subnormal->normal, signed zero.
        words = [(sign | high << 16 | low) for sign in (0, 0x80000000)
                 for high in (0, 1, 127, 128, 0x3f80, 0x3f81, 0x3fff, 0x7f7f)
                 for low in (0, 0x7fff, 0x8000, 0x8001, 0xffff)] + [0x7f800000, 0xff800000, 0x7fc12345]
        x = torch.frombuffer(bytearray(struct.pack(f'<{len(words)}I', *words)), dtype=torch.float32)
        expected = b''.join(struct.pack('<f', ck.bf16(f)) for f in x.tolist())
        self.assertTrue(a._bf16_rne(x).numpy().tobytes() == expected)

    def test_zero_row_and_mixed_magnitudes(self):
        x = torch.zeros(3, 5376)
        x[1, 0] = 2.0**-110  # sub-floor row absmax/127
        x[2, 255] = -15.
        q, s = a._activation_math(x)
        for m, row in enumerate(x.tolist()):
            ref, scale = ck.row_to_i8(row)
            self.assertTrue(q[m].numpy().tobytes() == ck.as_bytes(ref))
            self.assertEqual(s[m].numpy().tobytes(), struct.pack('<f', scale))

    def test_aicore_store_and_rebuilt_fp32_words(self):
        import numpy as np
        if __package__:
            from . import activation_aicore as c34
        else:
            import activation_aicore as c34
        hi = np.arange(65536, dtype=np.uint32)
        hi = hi[(hi & 0x7f80) != 0x7f80][:, None]
        lo = np.array([0, 0x7fff, 0x8000, 0x8001, 0xffff], dtype=np.uint32)
        bits = (hi << 16) | lo
        x = torch.from_numpy(bits.copy().view('<f4'))
        expected = hi + ((lo > 0x8000) | ((lo == 0x8000) & (hi % 2 == 1)))
        got = c34.word_store(torch, x, check_finite=True)
        self.assertEqual(got.dtype, torch.int16)
        self.assertTrue(got.numpy().tobytes() == expected.astype('<u2').tobytes())
        back = c34._bf16_rne(torch, x, True)
        self.assertTrue(back.numpy().tobytes() == (expected << 16).tobytes())
        self.assertTrue(x.numpy().tobytes() == bits.tobytes(), 'source mutated')
        for bad in (float('inf'), -float('inf'), float('nan')):
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                c34.word_store(torch, torch.tensor([bad]), check_finite=True)
        x = a.frozen_c02_input()
        q, s = c34._activation_math(torch, x, True)
        self.assertEqual(a._cpu_digest(q), a.C02['activation_i8'])
        self.assertEqual(a._cpu_digest(s), a.C02['activation_row_scale'])
        with self.assertRaisesRegex(ValueError, 'NPU'):
            c34.ck_activation_i8(x)

    def test_public_entry_refuses_cpu(self):
        with self.assertRaisesRegex(ValueError, 'NPU tensor'):
            a.ck_activation_i8(torch.ones(1, 5376, dtype=torch.float32))


if __name__ == '__main__':
    unittest.main()
