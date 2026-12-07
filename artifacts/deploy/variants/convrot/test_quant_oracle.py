"""CPU-only stdlib tests; all expected results are synthetic, not native parity."""

from __future__ import annotations

import math
import struct
import unittest
from fractions import Fraction

if __package__:
    from . import quant_oracle as oracle
else:
    import quant_oracle as oracle


def _half_at_word(word: int) -> Fraction:
    return Fraction(struct.unpack("<e", struct.pack("<H", word))[0])


def _r4_kron_sign(row: int, col: int) -> int:
    # A factor R4 is negative iff the base-4 digits are complements (sum 3).
    sign = 1
    while row or col:
        if (row % 4) + (col % 4) == 3:
            sign = -sign
        row //= 4
        col //= 4
    return sign


class FixedGemmTests(unittest.TestCase):
    def setUp(self):
        self.f = oracle.make_gemm_fixture()
        self.x = self.f["x_i8"]
        self.nk = self.f["weight_nk_i8"]
        self.kn = self.f["weight_kn_i8"]
        self.token = self.f["token_scale_f32"]
        self.weight = self.f["weight_scale_f32"]

    def test_fixture_layout_and_exact_accumulators(self):
        self.assertEqual(self.f, oracle.make_gemm_fixture())
        self.assertEqual(self.f["scope"], "synthetic not native parity")
        m, k, n = self.f["shape"]
        self.assertEqual((m, k, n), (8, 256, 32))
        for matrix, rows, cols in ((self.x, m, k), (self.nk, n, k), (self.kn, k, n)):
            self.assertEqual(len(matrix), rows)
            self.assertTrue(all(len(row) == cols for row in matrix))
            self.assertEqual(min(map(min, matrix)), -128)
            self.assertEqual(max(map(max, matrix)), 127)
        for scales, length in ((self.token, m), (self.weight, n)):
            self.assertEqual(len(scales), length)
            self.assertGreater(len(set(scales)), 1)
            for s in scales:
                self.assertEqual(math.frexp(s)[0], 0.5)
                self.assertEqual(s, struct.unpack("<f", struct.pack("<f", s))[0])
        expected_acc = [[0] * n for _ in range(m)]
        # Accumulate through the actual [K,N] operator operand, not [N,K].
        for p, operand_row in enumerate(self.kn):
            for j, w in enumerate(operand_row):
                self.assertEqual(w, self.nk[j][p])
                for i in range(m):
                    expected_acc[i][j] += self.x[i][p] * w
        self.assertEqual(self.f["acc_i32"], tuple(map(tuple, expected_acc)))
        self.assertEqual(self.x[0], (0,) * k)
        self.assertEqual(self.f["acc_i32"][0], (0,) * n)
        self.assertEqual(self.f["acc_i32"][1][:2], (4_129_152, -4_129_024))
        self.assertGreater(self.f["acc_i32"][1][0], 32767)
        self.assertLess(self.f["acc_i32"][1][1], -32768)

    def test_fp16_word_order_and_rounding(self):
        m, _, n = self.f["shape"]
        packed = self.f["expected_f16_bytes"]
        words = self.f["expected_f16_words"]
        self.assertEqual(len(packed), 2 * m * n)
        self.assertEqual(words[0], (0,) * n)
        self.assertEqual(words[1][:2], (0x4BE0, 0xC3E0))
        self.assertEqual(packed[2 * n : 2 * n + 4], b"\xe0\x4b\xe0\xc3")
        tied_neighbors = set()
        for i, row in enumerate(words):
            for j, word in enumerate(row):
                self.assertEqual(word, struct.unpack_from("<H", packed, 2 * (i * n + j))[0])
                exact = Fraction(self.f["acc_i32"][i][j]) * Fraction(self.token[i]) * Fraction(self.weight[j])
                if not exact:
                    self.assertEqual(word, 0)
                    continue
                self.assertEqual(bool(word & 0x8000), exact < 0)
                magnitude = word & 0x7FFF
                self.assertTrue(0x0400 <= magnitude < 0x7BFF)  # normal, finite, with finite neighbors
                # Independently certify nearest-even using the exact dyadic
                # result between adjacent half words (no '<e' encoding here).
                error = abs(abs(exact) - _half_at_word(magnitude))
                for offset in (-1, 1):
                    other_error = abs(abs(exact) - _half_at_word(magnitude + offset))
                    self.assertLessEqual(error, other_error)
                    if error == other_error:
                        self.assertEqual(magnitude % 2, 0)
                        tied_neighbors.add(offset)
        self.assertEqual(tied_neighbors, {-1, 1})

    def test_wrong_transpose_scale_axes_and_omissions_are_observable(self):
        m, k, n = self.f["shape"]
        expected = self.f["expected_f16_bytes"]
        with self.assertRaisesRegex(ValueError, "weight_nk_i8 must have shape"):
            oracle.reference_gemm_i8(self.x, self.kn, self.token, self.weight)
        # A reshape instead of transpose preserves operand dimensions but
        # reads a different matrix. Re-express that operand in [N,K].
        flat_nk = tuple(w for row in self.nk for w in row)
        wrong_nk = tuple(tuple(flat_nk[p * n + j] for p in range(k)) for j in range(n))
        # Move just one scale to the wrong axis while preserving the other
        # factor at its correct index. Modulo represents a repeated extent
        # rather than a length error; direct axis swaps are rejected below.
        token_on_channels = tuple(self.token[j % m] * self.weight[j] for j in range(n))
        weight_on_tokens = tuple(self.token[i] * self.weight[i % n] for i in range(m))
        cases = {
            "reinterpret stored buffer as K,N": (wrong_nk, self.token, self.weight),
            "omit per-token scale": (self.nk, (1.0,) * m, self.weight),
            "omit per-channel scale": (self.nk, self.token, (1.0,) * n),
            "index token scale by channel": (self.nk, (1.0,) * m, token_on_channels),
            "index weight scale by token": (self.nk, weight_on_tokens, (1.0,) * n),
        }
        for case, (nk, token, weight) in cases.items():
            with self.subTest(case=case):
                _, _, wrong = oracle.reference_gemm_i8(self.x, nk, token, weight)
                self.assertNotEqual(wrong, expected)
        with self.assertRaisesRegex(ValueError, "token_scale_f32 must have length"):
            oracle.reference_gemm_i8(self.x, self.nk, self.weight, self.token)
        with self.assertRaisesRegex(ValueError, "weight_scale_f32 must have length"):
            oracle.reference_gemm_i8(self.x, self.nk, self.token, self.token)

    def test_reference_rejects_invalid_i8_non_power_scale_and_f16_overflow(self):
        non_i8 = ((128,) + self.x[0][1:],) + self.x[1:]
        with self.assertRaisesRegex(ValueError, "signed I8"):
            oracle.reference_gemm_i8(non_i8, self.nk, self.token, self.weight)
        with self.assertRaisesRegex(ValueError, "FP32 powers of two"):
            oracle.reference_gemm_i8(self.x, self.nk, (3.0,) + self.token[1:], self.weight)
        with self.assertRaisesRegex(ValueError, "finite FP16"):
            oracle.reference_gemm_i8(self.x, self.nk, (1.0,) * 8, (1.0,) * 32)


class RotationAndQuantizationTests(unittest.TestCase):
    def test_fixed_group_hadamard_convention_and_orthogonality(self):
        for group in (16, 256):
            with self.subTest(group=group):
                h = oracle.regular_hadamard(group)
                self.assertEqual(len(h), group)
                for i, row in enumerate(h):
                    self.assertEqual(row, tuple(_r4_kron_sign(i, j) / math.isqrt(group) for j in range(group)))
                    self.assertEqual(sum(row), 1.0)  # regular, unlike the common Sylvester sign convention
                samples = (0, 1, 3, 4, group // 2, group - 1)
                for i in samples:
                    for j in range(group):
                        self.assertEqual(sum(a * b for a, b in zip(h[i], h[j])), float(i == j))

    def test_rotate_then_quantize_whole_row_for_two_contiguous_groups(self):
        for group in (16, 256):
            with self.subTest(group=group):
                small = tuple((5 * p + p // 9) % 3 - 1 for p in range(group))
                impulse = tuple(-509 if p == 3 else 0 for p in range(group))
                other = tuple(17 if p == group - 1 else 0 for p in range(group))
                zero = (0,) * group
                rows = (small + impulse, zero + other, zero + zero)
                root = math.isqrt(group)
                # Integer dot-products via the base-4 sign formula give exact
                # rotated values numerator / root, independent of fsum/Kron.
                raw = tuple(
                    tuple(
                        sum(row[start + p] * _r4_kron_sign(p, j) for p in range(group))
                        for start in (0, group)
                        for j in range(group)
                    )
                    for row in rows
                )
                rotated = oracle.rotate_rows(rows, group)
                self.assertEqual(rotated, tuple(tuple(v / root for v in row) for row in raw))
                self.assertEqual(oracle.rotate_rows(rotated, group), rows)
                q, scales = oracle.dynamic_quantize_rows(rotated)
                self.assertEqual(scales, ((509 / root) / 127, (17 / root) / 127, oracle.DYNAMIC_SCALE_FLOOR))
                for i, amax in enumerate((509, 17)):  # odd denominators, no half ties in this fixture
                    self.assertEqual(q[i], tuple(round(Fraction(127 * v, amax)) for v in raw[i]))
                    self.assertEqual(min(q[i]), -127)
                    self.assertEqual(max(q[i]), 127)
                # The small group shares its row's scale with the big group;
                # independent group quantization would run it out to +/-127.
                self.assertLess(max(map(abs, q[0][:group])), 127)
                self.assertEqual(rotated[1][:group], zero)
                self.assertEqual(q[2], zero + zero)
                self.assertNotEqual(q, oracle.dynamic_quantize_rows(rows)[0])

    def test_floor_zero_and_effective_nearest_even_rounding(self):
        floor = oracle.DYNAMIC_SCALE_FLOOR
        self.assertEqual(floor, 2.0 ** -20)
        below = math.nextafter(floor / 2, 0.0)
        above = math.nextafter(floor / 2, math.inf)
        # In this row max(abs(row))/127 is below the floor: check both exact
        # ties and one-step binary64 neighbors of a tie at the effective scale.
        small = (0.5 * floor, -0.5 * floor, 1.5 * floor, -1.5 * floor, 2.5 * floor, -2.5 * floor, below, above)
        q, scales = oracle.dynamic_quantize_rows((small, (-0.0,) * len(small)))
        self.assertEqual(scales, (floor, floor))
        self.assertEqual(q, ((0, 0, 2, -2, 2, -2, 0, 1), (0,) * len(small)))
        # Dividing these stored binary64 values makes a tie where neither the
        # exact rational nor a rounded reciprocal multiplication would tie.
        witness = float.fromhex("0x1.3264c993264c9p-4")
        s = 1.0 / 127.0
        self.assertEqual(witness / s, 9.5)
        self.assertEqual(round(Fraction(witness) / Fraction(s)), 9)
        self.assertEqual(round(witness * (1.0 / s)), 9)
        self.assertEqual(oracle.dynamic_quantize_rows(((1.0, witness, -witness),)), (((127, 10, -10),), (s,)))

    def test_bounded_shapes_and_finite_values(self):
        for group in (0, 4, 64, 1024):
            with self.subTest(group=group), self.assertRaisesRegex(ValueError, "16 or 256"):
                oracle.regular_hadamard(group)
        with self.assertRaisesRegex(ValueError, "divisible"):
            oracle.rotate_rows(((0,) * 17,), 16)
        for rows in ((), ((0,),) * 33, ((0,) * 513,), ((1,), (1, 2)), ((float("nan"),),), ((float("inf"),),)):
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                oracle.dynamic_quantize_rows(rows)


if __name__ == "__main__":
    unittest.main()
