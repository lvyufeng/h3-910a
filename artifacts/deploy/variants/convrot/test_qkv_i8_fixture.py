"""A second exact full-slab oracle driven by the *bytes* of each synthetic W row."""
from hashlib import sha256
from itertools import accumulate
import re
import struct
import unittest

if __package__:
    from . import qkv_i8_fixture as fixture
else:
    import qkv_i8_fixture as fixture

M, N, K = 16, 21504, 5376
INPUT_PIN = '2e45f46a506381a14cad783235fb4ab4d71e6401d82227f5960317a9dae91eff'
OUTPUT_PIN = '46a965776516bda5917b6d8a7eb938e2d1e5fb7f189f1d555e45a241d61c876b'


def independent_result():
    # Dot products computed from materialized bytes, not _recipe or its formula:
    # parse the constant runs of W and sum the corresponding ranges of X.
    # This is exact integer algebra; random dense W is separately exercised.
    x = fixture.activation_mk()
    prefix = [list(accumulate(row, initial=0)) for row in struct.iter_unpack('<5376b', x)]
    mn = bytearray(M * N * 4)
    blocked = bytearray(len(mn))
    runs = re.compile(rb'(.)\1*', re.DOTALL)
    for p in range(336):
        w = fixture.dense_weight_panel(p)
        assert len(w) == 64 * K
        for j in range(64):
            n = p * 64 + j
            row = memoryview(w)[j*K:(j+1)*K]
            pieces = [(hit.start(), hit.end(), int.from_bytes(hit[1], 'little', signed=True))
                      for hit in runs.finditer(row)]
            for m, ps in enumerate(prefix):
                dot = sum((ps[end] - ps[begin]) * value for begin, end, value in pieces)
                struct.pack_into('<i', mn, (m*N+n)*4, dot)
                word = ((n//16)*M+m)*16+n%16
                struct.pack_into('<i', blocked, word*4, dot)
    return bytes(mn), bytes(blocked)


class FullSlabReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mn, cls.blocked = independent_result()

    def test_all_344064_exact_words_from_independent_weight_bytes(self):
        self.assertEqual(sha256(fixture.activation_mk()).hexdigest(), INPUT_PIN)
        self.assertEqual(sha256(self.mn).hexdigest(), OUTPUT_PIN)
        self.assertEqual(fixture.expected_mn(), self.mn)
        got = fixture.compare_blocked(self.blocked)
        self.assertEqual((got['words'], got['mismatching_i32_words'], got['max_abs_i32_difference']),
                         (344064, 0, 0))
        self.assertIsNone(got['first_mismatch_mn'])
        self.assertEqual((got['got_i32_mn_sha256'], got['expected_i32_mn_sha256']), (OUTPUT_PIN, OUTPUT_PIN))
        self.assertEqual(got['signed_witnesses'], [86709377, -86709377])
        self.assertTrue(got['signed_witness_match']); self.assertTrue(got['exact_accumulator_match'])

    def test_single_error_at_final_channel_and_witness_rounding(self):
        raw = bytearray(self.blocked)
        raw[-4:] = struct.pack('<i', struct.unpack('<i',raw[-4:])[0] - 9)
        got = fixture.compare_blocked(bytes(raw))
        self.assertEqual((got['first_mismatch_mn'], got['mismatching_i32_words'], got['max_abs_i32_difference']),
                         ((15, 21503), 1, 9))
        self.assertTrue(got['signed_witness_match']); self.assertFalse(got['exact_accumulator_match'])
        # Merely checking the two witnesses would miss the bad final channel.
        for offset in (0,64):
            val = struct.unpack_from('<i',raw,offset)[0]
            struct.pack_into('<i',raw,offset,int(struct.unpack('<f',struct.pack('<f',val))[0]))
        got = fixture.compare_blocked(bytes(raw))
        self.assertFalse(got['signed_witness_match']); self.assertEqual(got['mismatching_i32_words'],3)
        self.assertEqual(got['first_mismatch_mn'],(0,0))

    def test_layout_or_truncated_output_is_not_a_match(self):
        self.assertNotEqual(self.mn,self.blocked)
        got = fixture.compare_blocked(self.mn)
        self.assertFalse(got['exact_accumulator_match']); self.assertGreater(got['mismatching_i32_words'],0)
        with self.assertRaises(ValueError): fixture.compare_blocked(self.blocked[:-4])
        for ix in (True, -1, 336, 1.0):
            with self.assertRaises(ValueError): fixture.dense_weight_panel(ix)


if __name__ == '__main__':
    unittest.main()
