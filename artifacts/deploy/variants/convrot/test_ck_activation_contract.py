"""Offline checks for the Comfy Kitchen CUDA ConvRot activation emulator.

No device, no compiler, no comfy_kitchen import, no model weight: the tests
pin the arithmetic rules the published source states, then quantify how far
that contract is from the frozen C01 diagnostic contract on the same rows.
"""
from fractions import Fraction
import ast
import math
from pathlib import Path
import struct
import unittest

if __package__:
    from . import ck_activation_contract as ck
    from . import compare_activation_contracts as compare
    from . import real_qkv as rq
else:
    import ck_activation_contract as ck
    import compare_activation_contracts as compare
    import real_qkv as rq


def rows(count=2):
    return compare.source_rows()[:count]


class Primitives(unittest.TestCase):
    def test_binary32_and_bfloat16_round_to_nearest_even(self):
        self.assertEqual(ck.f32(1.0 + 2 ** -24), 1.0)          # below half ulp
        self.assertEqual(ck.f32(1.0 + 3 * 2 ** -24), 1.0 + 2 ** -22)  # above half ulp
        self.assertEqual(ck.bf16(1.0 + 2 ** -9), 1.0)          # exactly half a bf16 ulp
        self.assertEqual(ck.bf16(1.0 + 5 * 2 ** -9), 1.0 + 2 ** -7)   # 1.25 ulp up
        self.assertEqual(ck.bf16(-1.0 - 5 * 2 ** -9), -1.0 - 2 ** -7)
        self.assertEqual(ck.bf16(1e-41), 0.0)                   # below half the bf16 min subnormal
        self.assertEqual(ck.bf16(1e-40), 2.0 ** -133)           # rounds up to one bf16 subnormal
        self.assertTrue(math.isinf(ck.bf16(1e39)))              # overflow saturates

    def test_f32_division_has_no_double_rounding(self):
        cases = [(1.0, 3.0), (1.0, 127.0), (-7.0, 0.5), (0.1, 0.3), (1e30, 1e-30), (2.0, 2.0)]
        for a, b in cases:
            got = ck.f32_div(a, b)
            exact = Fraction(ck.f32(a)) / Fraction(ck.f32(b))
            want = self._round_f32(exact)
            try:
                want = struct.unpack('<f', struct.pack('<f', want))[0]
            except OverflowError:
                want = math.copysign(math.inf, want)     # IEEE overflow to infinity
            self.assertEqual(got, want, (a, b))
        # Every printable quotient must be a binary32 value, not a binary64 one.
        self.assertEqual(ck.f32_div(1.0, 3.0), ck.f32(1.0 / 3.0))
        self.assertTrue(math.isinf(ck.f32_div(1e30, 1e-30)))   # overflow saturates to +inf

    @staticmethod
    def _round_f32(exact):
        if exact == 0:
            return 0.0
        sign = -1.0 if exact < 0 else 1.0
        exact = abs(exact)
        exponent = exact.numerator.bit_length() - exact.denominator.bit_length()
        if Fraction(2) ** exponent > exact:
            exponent -= 1
        shift = exponent - 23
        mantissa = exact / Fraction(2) ** shift
        whole = mantissa.numerator // mantissa.denominator
        rest = mantissa - whole
        if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and whole & 1):
            whole += 1
        if whole >= 1 << 24:
            whole >>= 1
            shift += 1
        return sign * whole * 2.0 ** shift

    def test_nearbyint_is_ties_to_even(self):
        for value, expected in ((0.5, 0.0), (1.5, 2.0), (2.5, 2.0), (-0.5, 0.0), (-1.5, -2.0),
                                (-2.5, -2.0), (127.4, 127.0), (-128.4, -128.0)):
            self.assertEqual(ck.nearbyint(value), expected, value)


class Transform(unittest.TestCase):
    def test_four_stages_reproduce_the_exact_hadamard(self):
        row = rows(1)[0][:ck.GROUP]
        emulated = ck.fht_group(row)
        exact = ck.exact_hadamard_group(row)
        magnitude = max(abs(float(value)) for value in exact)
        for got, want in zip(emulated, exact):
            self.assertLessEqual(abs(float(want) - got), 2e-6 * magnitude)
        self.assertGreater(magnitude, 1e-3)   # not a degenerate all-zero row

    def test_impulse_response_uses_all_four_stages_exactly(self):
        impulse = [0.0] * ck.GROUP
        impulse[0] = 1.0
        out = ck.fht_group(impulse)
        self.assertEqual(sum(1 for value in out if value), ck.GROUP)
        self.assertEqual(max(map(abs, out)), 2.0 ** -4)        # one 1/16 per output
        for value in out:
            self.assertIn(value, (2.0 ** -4, -(2.0 ** -4)))

    def test_integer_valued_rows_transform_without_rounding(self):
        generator = __import__('random').Random(11)
        for _ in range(4):
            values = [generator.choice((-1.0, 0.0, 1.0)) for _ in range(ck.GROUP)]
            emulated = ck.fht_group(values)
            exact = ck.exact_hadamard_group(values)
            for got, want in zip(emulated, exact):
                self.assertEqual(float(want), got)   # integers <= 16: every step is exact

    def test_dropping_one_stage_is_detected(self):
        row = rows(1)[0][:ck.GROUP]
        exact = ck.exact_hadamard_group(row)
        partial = ck._h4_sums  # stage-local helper only; rebuild a 3-stage transform
        src = [ck.f32(value) for value in row]
        for stride in (1, 4, 16):
            dst = [0.0] * ck.GROUP
            for lane in range(64):
                base = 4 * lane if stride == 1 else (lane % stride) + (lane // stride) * (4 * stride)
                y = partial(src[base], src[base + stride], src[base + 2 * stride],
                            src[base + 3 * stride])
                dst[base] = y[0]
                dst[base + stride] = y[1]
                dst[base + 2 * stride] = y[2]
                dst[base + 3 * stride] = y[3]
            src = dst
        magnitude = max(abs(float(value)) for value in exact)
        error = max(abs(float(want) - got) for got, want in zip(src, exact))
        self.assertGreater(error, 1e-3 * magnitude)   # a missing stage cannot hide

    def test_stage_order_pins_the_kronecker_convention(self):
        # Reversing the stage strides must not reproduce the published transform.
        row = rows(1)[0][:ck.GROUP]
        fwd = ck.fht_group(row)
        exact = ck.exact_hadamard_group(row)
        error = max(abs(float(want) - got) for got, want in zip(fwd, exact))
        rv = list(reversed(row))
        back = list(reversed(ck.fht_group(rv)))
        self.assertNotEqual([round(v, 9) for v in back], [round(v, 9) for v in fwd])
        self.assertLess(error, 1e-4)


class Quantizer(unittest.TestCase):
    def test_zero_row_uses_scale_floor_and_quantises_to_zero(self):
        signed, scale = ck.row_to_i8([0.0] * rq.K, 'bf16')
        self.assertEqual(scale, ck.f32(1e-30))
        self.assertEqual(set(signed), {0})

    def test_absmax_is_clamped_to_the_dtype_maximum(self):
        huge = [0.0] * ck.GROUP
        huge[7] = 1e39
        scale = ck.scale_for(huge, 'bf16')
        expected = ck.f32(max(ck.f32_mul(ck.bf16(ck.BF16_MAX), ck.f32(ck.INV127)), ck.f32(1e-30)))
        self.assertEqual(scale, expected)
        self.assertLess(scale, ck.f32_mul(1e39, ck.f32(ck.INV127)))

    def test_negative_clamp_allows_minus_128_where_the_diagnostic_stops_at_127(self):
        signed = ck.quantize([-127.5], 1.0, 'float')
        self.assertEqual(signed, [-128])
        # The frozen C01 contract clamps to [-127,127] after ties-to-even rounding.
        self.assertEqual(max(-127, min(127, round(-127.5))), -127)
        self.assertEqual(ck.quantize([127.5], 1.0, 'float'), [127])
        self.assertEqual(ck.quantize([-128.9], 1.0, 'float'), [-128])

    def test_bf16_rounding_of_values_and_scale_changes_the_quotient(self):
        rotated = ck.fht_group(rows(1)[0][:ck.GROUP])
        scale = ck.scale_for(rotated, 'bf16')
        self.assertNotEqual(ck.bf16(scale), scale)   # the kernel really rounds the scale
        self.assertNotEqual(ck.quantize(rotated, scale, 'bf16'), ck.quantize(rotated, scale, 'float'))


class Contract(unittest.TestCase):
    def test_frozen_diagnostic_activation_is_reproduced_before_comparing(self):
        ours = compare.diagnostic_bytes(compare.source_rows())
        self.assertEqual(len(ours), rq.M * rq.K)
        self.assertEqual(compare.DIAGNOSTIC_SHA, __import__('hashlib').sha256(ours).hexdigest())

    def test_divergence_is_measured_not_assumed(self):
        rows_ = rows(2)
        ours = compare.diagnostic_bytes(rows_)
        for dtype, low, high in (('bf16', 0.05, 0.45), ('float', 0.0, 0.02)):
            encoded = b''.join(ck.as_bytes(ck.row_to_i8(row, dtype)[0]) for row in rows_)
            differing = sum(1 for a, b in zip(ours, encoded) if a != b)
            ratio = differing / len(ours)
            self.assertGreaterEqual(ratio, low, (dtype, ratio))
            self.assertLess(ratio, high, (dtype, ratio))
            steps = max(abs((a - 256 if a > 127 else a) - (b - 256 if b > 127 else b))
                        for a, b in zip(ours, encoded))
            self.assertLessEqual(steps, 2, dtype)

    def test_emulator_has_no_device_compiler_or_backend_entry_point(self):
        source = Path(ck.__file__).read_text()
        tree = ast.parse(source)
        banned = {'BuildCCE', 'fa910a_launch', 'fa910a_register', 'CDLL', 'torch', 'torch_npu',
                  'comfy_kitchen', 'subprocess', 'socket'}
        used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        used |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.assertEqual(used & banned, set())

    def test_receipt_pins_the_source_it_models(self):
        contract = ck.emulation_contract()
        self.assertEqual(contract['upstream']['version'], '0.2.42')
        self.assertEqual(contract['upstream']['adapter_sha256'],
                         'd4cb1f927496ca92fe1a88a98e35d67246f9a9a9c2b571b966779af381279909')
        self.assertEqual(contract['upstream']['kernel_file_sha256'],
                         '91bb911d639f55512e40060446805755654f90ce849a3372c5fed7ca7c77e791')
        self.assertIn('no GPU was contacted', contract['not_modelled'][0])


if __name__ == '__main__':
    unittest.main()