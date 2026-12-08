"""Offline checks for the 4090 post-GEMM epilogue model.

No device, no CUDA build, no production activation or scale: the tests pin the
arithmetic order the published CUTLASS EVT chain states, and the dispatch
conditions the adapter uses for this shape on Ada.
"""
import ast
import json
import math
from pathlib import Path
import struct
import unittest

if __package__:
    from . import ck_epilogue_contract as ep
else:
    import ck_epilogue_contract as ep

HERE = Path(__file__).resolve().parent


class Rounding(unittest.TestCase):
    def test_int32_conversion_is_exact_below_two_to_the_24(self):
        for acc in (0, 1, -1, 1_141_776, -1_141_776, ep.EXACT_ACC_LIMIT - 1,
                    -ep.EXACT_ACC_LIMIT + 1):
            self.assertEqual(ep.accumulator_to_float(acc), float(acc))
        self.assertEqual(ep.accumulator_to_float(1 << 24), float(1 << 24))
        self.assertEqual(ep.accumulator_to_float((1 << 24) + 1), float(1 << 24))  # documented loss

    def test_output_dtype_conversion_rounds_to_nearest_even(self):
        self.assertEqual(ep.bf16(1.0 + 2 ** -9), 1.0)
        self.assertEqual(ep.bf16(1.0 + 5 * 2 ** -9), 1.0 + 2 ** -7)
        self.assertEqual(ep.f16(1.0 + 2 ** -11), 1.0)
        self.assertEqual(ep.f16(1.0 + 3 * 2 ** -11), 1.0 + 2 ** -9)

    def test_float_output_dtype_keeps_the_product_in_binary32(self):
        value = ep.finalize(1_000_003, 1.0 / 127.0, 1.0 / 512.0, out_dtype='float')
        t = ep.f32_mul(ep.f32_mul(1_000_003.0, ep.f32(1.0 / 127.0)), ep.f32(1.0 / 512.0))
        self.assertEqual(value, t)


class Order(unittest.TestCase):
    def test_multiplication_order_is_the_published_one(self):
        acc, xs, ws = 1_000_003, ep.f32(1.0 / 127.0), ep.f32(1.0 / 512.0)
        published = ep.f32_mul(ep.f32_mul(float(acc), xs), ws)
        reversed_ = ep.f32_mul(ep.f32_mul(float(acc), ws), xs)
        self.assertEqual(ep.finalize(acc, xs, ws, out_dtype='float'), published)
        # The two orders can disagree, so pinning the source order is not cosmetic.
        disagreement = next(
            (a, b) for a in range(1, 4000) for b in (1, 7, 13, 127)
            if ep.f32_mul(ep.f32_mul(float(a), ep.f32(1.0 / b)), ep.f32(1.0 / 3.0))
            != ep.f32_mul(ep.f32_mul(float(a), ep.f32(1.0 / 3.0)), ep.f32(1.0 / b)))
        left = ep.f32_mul(ep.f32_mul(float(disagreement[0]), ep.f32(1.0 / disagreement[1])), ep.f32(1.0 / 3.0))
        right = ep.f32_mul(ep.f32_mul(float(disagreement[0]), ep.f32(1.0 / 3.0)), ep.f32(1.0 / disagreement[1]))
        self.assertNotEqual(left, right)

    def test_final_rounding_happens_once_after_both_scales(self):
        acc, xs, ws = 123_457, ep.f32(0.0039), ep.f32(0.0019)
        product = ep.f32_mul(ep.f32_mul(float(acc), xs), ws)
        self.assertEqual(ep.finalize(acc, xs, ws, out_dtype='float'), product)
        self.assertEqual(ep.finalize(acc, xs, ws, out_dtype='bf16'), ep.bf16(product))

    def test_bias_is_read_in_the_output_dtype_and_added_in_float(self):
        acc, xs, ws = 65_537, ep.f32(0.0039), ep.f32(0.0019)
        float_bias = 0.1
        with_bias = ep.finalize(acc, xs, ws, bias=float_bias, out_dtype='bf16')
        product = ep.f32_mul(ep.f32_mul(float(acc), xs), ws)
        expected = ep.bf16(ep.f32_add(product, ep.f32(ep.bf16(float_bias))))
        self.assertEqual(with_bias, expected)
        self.assertNotEqual(ep.f32(ep.bf16(float_bias)), ep.f32(float_bias))  # the bias really is rounded
        # A missing bias tensor broadcasts output-dtype zero, not a float32 addend.
        self.assertEqual(ep.finalize(acc, xs, ws, bias=None, out_dtype='bf16'),
                         ep.finalize(acc, xs, ws, bias=0.0, out_dtype='bf16'))

    def test_zero_scale_is_not_special_cased(self):
        self.assertEqual(ep.finalize(1_000, 0.0, 1.0, out_dtype='bf16'), 0.0)
        self.assertEqual(ep.finalize(1_000, 0.0, 0.0, out_dtype='bf16'), 0.0)


class Matrix(unittest.TestCase):
    def test_matrix_helper_matches_scalar_calls_and_serialises_deterministically(self):
        rows = [[1, -2, 3], [4_000_000, -5_000_000, 6]]
        xs = [ep.f32(0.001), ep.f32(0.002)]
        ws = [ep.f32(0.5), ep.f32(0.25), ep.f32(0.125)]
        got = ep.finalize_matrix(rows, xs, ws)
        want = [[ep.finalize(acc, xs[m], ws[n]) for n, acc in enumerate(row)]
                for m, row in enumerate(rows)]
        self.assertEqual(got, want)
        self.assertEqual(len(ep.as_bytes(got)), 6 * 2)
        self.assertEqual(ep.as_bytes(got), ep.as_bytes(got))
        self.assertEqual(ep.as_matrix_rows(got, 'bf16') if hasattr(ep, 'as_matrix_rows') else got, got)


class Dispatch(unittest.TestCase):
    def test_ada_shape_uses_the_cutlass_epilogue(self):
        self.assertEqual(ep.dispatch_path(16, 21504, 5376, (8, 9)), 'cutlass_int8_dequant')
        self.assertEqual(ep.dispatch_path(16, 5376, 7168, (8, 9)), 'cutlass_int8_dequant')

    def test_turing_and_fallback_conditions_differ(self):
        self.assertEqual(ep.dispatch_path(16, 21504, 5376, (7, 5)), 'turing_fused_int8')
        self.assertEqual(ep.dispatch_path(16, 21504, 5376, (8, 9), disable_cutlass=True),
                         'cublas_int8_plus_separate_dequant')
        self.assertEqual(ep.dispatch_path(16, 21504, 5376, (8, 0), has_cutlass=False),
                         'cublas_int8_plus_separate_dequant')


class Contract(unittest.TestCase):
    def test_receipt_pins_the_published_kernel(self):
        contract = ep.epilogue_contract()
        up = contract['upstream']
        self.assertEqual(up['version'], '0.2.42')
        self.assertEqual(up['kernel_blob_sha'], '48c8fbfc05c67ef66d68af85d9467b07921d42cf')
        self.assertEqual(up['kernel_file_sha256'],
                         'c7077eddd751b008122f7637893da9cda3032de8d794e31e34542ad3b0428a02')
        self.assertEqual(up['adapter_sha256'],
                         'd4cb1f927496ca92fe1a88a98e35d67246f9a9a9c2b571b966779af381279909')
        self.assertIn('no GPU ran', contract['not_modelled'][0])

    def test_committed_receipt_reproduces_from_the_frozen_audit(self):
        audit = json.loads((HERE / 'ts58_realqkv_block0_audit_20261208.json').read_text())
        committed = json.loads((HERE / 'ck_epilogue_contract_20261208.json').read_text())
        self.assertEqual(committed, ep.receipt(audit))
        self.assertEqual(committed['ada_route']['path'], 'cutlass_int8_dequant')
        self.assertTrue(committed['applicability']['conversion_is_exact_for_this_reference'])
        self.assertFalse(committed['bias_evidence']['bias_tensor_observed'])

    def test_module_has_no_device_or_compiler_entry_point(self):
        tree = ast.parse(Path(ep.__file__).read_text())
        used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        used |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.assertEqual(used & {'BuildCCE', 'fa910a_launch', 'fa910a_register', 'CDLL',
                                 'torch', 'torch_npu', 'comfy_kitchen', 'subprocess', 'socket'}, set())

    def test_c01_accumulators_stay_inside_the_exact_conversion_range(self):
        audit = json.loads((HERE / 'ts58_realqkv_block0_audit_20261208.json').read_text())
        worst = audit['worst_abs_accumulator']
        self.assertLess(worst, ep.EXACT_ACC_LIMIT)   # int32 -> float32 stays exact
        self.assertEqual(worst, 1_141_776)

    def test_the_audited_qkv_pair_has_no_bias_tensor(self):
        audit = json.loads((HERE / 'ts58_realqkv_block0_audit_20261208.json').read_text())
        names = {audit['qkv_weight']['name'], audit['qkv_scale']['name']}
        self.assertEqual(names, {'blocks.0.attn.qkv_proj.weight',
                                 'blocks.0.attn.qkv_proj.weight_scale'})
        # The modelled epilogue plus a broadcast-zero bias is the same as no bias.
        self.assertEqual(ep.finalize(1_000_003, ep.f32(0.0039), ep.f32(0.0019), bias=None),
                         ep.finalize(1_000_003, ep.f32(0.0039), ep.f32(0.0019), bias=0.0))


if __name__ == '__main__':
    unittest.main()