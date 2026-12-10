"""Small CPU-only tests against the scalar source contract, not timings."""
from __future__ import annotations

import struct
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    torch = None

if __package__:
    from . import ck_epilogue_contract as oracle
    if torch is not None:
        from . import packed_epilogue as pe
else:
    import ck_epilogue_contract as oracle
    if torch is not None:
        import packed_epilogue as pe


def words(t):
    """Read actual raw storage words, without converting their floating values."""
    width = t.element_size()
    integer = {2: torch.int16, 4: torch.int32}[width]
    fmt = {2: '<h', 4: '<i'}[width]
    return b''.join(struct.pack(fmt, i) for i in t.view(integer).view(-1).tolist())


@unittest.skipIf(torch is None, 'CPU torch required; no install is attempted')
class PackedEpilogue(unittest.TestCase):
    def inputs(self, tiles=3, m=4, n=48, live=10):
        # Build the physical tiles from the ABI index formula, independent of
        # the candidate's reshape/permute. Padded rows hold nonzero sentinels.
        dense = [[(-1)**(r+c) * (43471 * r + 17 * c + 1009 * (c//16) + 1)
                  if r < live else 0x7654321 for c in range(n)] for r in range(tiles*m)]
        p = torch.tensor([[[dense[t*m+r][16*g:16*g+16] for r in range(m)]
                           for g in range(n//16)] for t in range(tiles)], dtype=torch.int32)
        xs = torch.tensor([(r + 3) / 127 for r in range(live)], dtype=torch.float32)
        ws = torch.tensor([(c + 1) / 997 for c in range(n)], dtype=torch.float32)
        return dense[:live], p, xs, ws

    def test_abi_order_bias_padding_dtype_and_input_immutability(self):
        for tiles, live, drop_t in [(3, 10, False), (3, 12, False), (1, 3, True), (1, 4, True)]:
            dense, p, xs, ws = self.inputs(tiles=tiles, live=live)
            p = p[0] if drop_t else p
            for name, dtype in [('bf16', torch.bfloat16), ('f16', torch.float16), ('float', torch.float32)]:
                for with_bias in (False, True):
                    with self.subTest(tiles=tiles, live=live, name=name, with_bias=with_bias):
                        b = (torch.tensor([(c - 21)/13 for c in range(48)], dtype=dtype)
                             if with_bias else None)
                        want = oracle.as_bytes(oracle.finalize_matrix(dense, xs.tolist(), ws.tolist(),
                                               None if b is None else b.tolist(), name), name)
                        operands = [p, xs, ws] + ([] if b is None else [b])
                        before = [words(t) for t in operands]
                        for f in (pe.packed_epilogue, pe.dense_first_epilogue):
                            got = f(p, xs, ws.view(-1, 1), bias=b, out_dtype=name)
                            self.assertEqual((got.dtype, tuple(got.shape)), (dtype, (live, 48)))
                            self.assertTrue(got.is_contiguous())
                            self.assertEqual(words(got), want)
                        self.assertEqual([words(t) for t in operands], before)

    def test_scale_reassociation_would_change_output_word(self):
        for name, acc, xs, ws in [('bf16', 153298, 0.00044052404700778425, 0.0018473740201443434),
                                  ('f16', 2958582, 0.004671677481383085, 0.0010069765849038959)]:
            ordered = oracle.finalize(acc, xs, ws, out_dtype=name)
            self.assertNotEqual(ordered, oracle.finalize(acc, ws, xs, out_dtype=name))
            self.assertNotEqual(ordered, oracle.ROUND[name](oracle.f32_mul(acc, oracle.f32_mul(xs, ws))))
            out = pe.packed_epilogue(torch.full((1, 1, 16), acc, dtype=torch.int32),
                                     torch.tensor([xs]), torch.full((16,), ws), out_dtype=name)
            self.assertEqual(words(out), oracle.as_bytes([[ordered]*16], name))

    def test_fusing_last_multiply_with_bias_would_change_bf16_word(self):
        acc, x, w, bias = 3286570, 0.000709918444044888, 0.0006663337117061019, 1.171875
        expected = oracle.finalize(acc, x, w, bias=bias)
        fused = oracle.bf16(oracle.f32(oracle.f32_mul(acc, x) * w + bias))
        self.assertNotEqual(expected, fused)
        got = pe.packed_epilogue(torch.full((1, 1, 16), acc, dtype=torch.int32),
                                 torch.tensor([x]), torch.full((16,), w),
                                 bias=torch.full((16,), bias, dtype=torch.bfloat16))
        self.assertEqual(words(got), oracle.as_bytes([[expected]*16]))

    def test_input_int32_boundaries_single_final_rne_and_signed_zero(self):
        # midpoint, odd midpoint, just-below and just-above for each format.
        for name, shift in [('bf16', 8), ('f16', 11), ('float', 24)]:
            acc = [0, 1, -1, 1, 1, 1, 1, 2**24+1, 2**24+3, -2**24-1,
                   (2**31)-1, -2**31, 1, -1, 0, 0]
            channels = [-1., -0., 0., 1.+2.**-shift, 1.+3*2.**-shift,
                        1.+2.**-shift-2.**-23, 1.+2.**-shift+2.**-23,
                        *([2.**-17]*5), 1., 1., 0., -0.]
            ch = torch.tensor(channels, dtype=torch.float32)
            got = pe.packed_epilogue(torch.tensor(acc, dtype=torch.int32).view(1, 1, 16),
                                     torch.ones(1), ch, out_dtype=name)
            want = oracle.finalize_matrix([acc], [1.], ch.tolist(), out_dtype=name)
            self.assertEqual(words(got), oracle.as_bytes(want, name))

    def test_admission_uses_every_word_and_finite_reference(self):
        a = torch.tensor([[0., -0., 1.]], dtype=torch.bfloat16)
        pe.require_exact_output(a, a.clone())
        for b in (torch.tensor([[0., 0., 1.]]).bfloat16(),
                  a.clone().view(torch.int16).bitwise_xor_(1).view(torch.bfloat16)):
            with self.assertRaisesRegex(ValueError, 'word mismatch'):
                pe.require_exact_output(a, b)
        b = torch.full_like(a, float('inf'))
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            pe.require_exact_output(b, b)
        for b in (a.float(), a[:, :2], a.to(device='meta')):
            with self.assertRaises(ValueError):
                pe.require_exact_output(a, b)

    def test_fail_closed_on_wrong_contract(self):
        _, p, xs, ws = self.inputs()
        for a, x, w, kwargs in [
            (p.float(), xs, ws, {}), (p, xs.half(), ws, {}), (p, xs, ws.half(), {}),
            (p.transpose(1, 2), xs, ws, {}), (p[..., :8].contiguous(), xs, ws, {}),
            (p, xs.to(device='meta'), ws, {}), (p, xs[:8], ws, {}),
            (p, torch.ones(13), ws, {}), (p, xs[:, None], ws, {}),
            (p, xs, ws.view(1, -1), {}), (p, xs, ws, {'out_dtype':'fp8'}),
            (p, xs, ws, {'bias':ws}), (p, xs, ws, {'bias':ws.bfloat16()[:47]}),
            (p, xs, ws.clone().requires_grad_(), {})]:
            with self.subTest(shape=tuple(a.shape), kwargs=tuple(kwargs)):
                with self.assertRaises(ValueError):
                    pe.packed_epilogue(a, x, w, **kwargs)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            with self.assertRaisesRegex(ValueError, 'autocast'):
                pe.packed_epilogue(p, xs, ws)


if __name__ == '__main__':
    unittest.main()
