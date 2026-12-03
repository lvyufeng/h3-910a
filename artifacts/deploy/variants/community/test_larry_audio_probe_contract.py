"""Standard-library-only regression for the Larry audio probe's input contract."""
from __future__ import annotations

import hashlib
import json
import math
import struct
import unittest

if __package__:
    from . import larry_audio_probe_contract as contract
else:
    import larry_audio_probe_contract as contract


_WEIGHT = "dec_in_proj.weight"
_BIAS = "dec_in_proj.bias"
_WEIGHT_BYTES = 2048 * 32 * 4
_BIAS_BYTES = 2048 * 4
_PAYLOAD_BYTES = 600000
_LOCAL_CLASS = "minimax_h3_audio_vae.MiniMaxH3AudioVAE"


def _wire(doc):
    return json.dumps(doc, separators=(",", ":")).encode("utf-8")


def _header():
    return {
        "__metadata__": {"format": "pt"},
        _WEIGHT: {"dtype": "F32", "shape": [2048, 32, 1],
                  "data_offsets": [0, _WEIGHT_BYTES]},
        _BIAS: {"dtype": "F32", "shape": [2048],
                "data_offsets": [_WEIGHT_BYTES, _WEIGHT_BYTES + _BIAS_BYTES]},
        "decoder.other.weight": {"dtype": "F16", "shape": [2],
                                 "data_offsets": [_WEIGHT_BYTES + _BIAS_BYTES,
                                                  _WEIGHT_BYTES + _BIAS_BYTES + 4]},
    }


def _config():
    return {"latent_channels": 32, "sample_rate": 32000,
            "auto_map": {"AutoModel": _LOCAL_CLASS},
            "latents_mean": [0] * 32, "latents_std": [1] * 32}


class FixtureTests(unittest.TestCase):
    def test_fixture_digest_shape_little_endian_and_signed_zeros(self):
        raw = contract.fixture_half_bytes()
        self.assertEqual(contract.LATENT_SHAPE, (2, 32, 207))
        self.assertEqual(contract.PROJECTION_SHAPE, (2048, 32, 1))
        self.assertIs(type(raw), bytes)
        self.assertEqual(len(raw), 26496)
        self.assertEqual(raw[:4], bytes.fromhex("00000080"))
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "1fdadf032c9c6d09e814bd667fedab86a369c57f2936d8db0f1d4d0e8a9dbcdf")
        self.assertEqual(raw, contract.fixture_half_bytes())

    def test_all_synthetic_words_are_exact_bounded_dyadics(self):
        values = struct.unpack("<13248e", contract.fixture_half_bytes())
        self.assertTrue(all(math.isfinite(x) and abs(x) < 0.5 for x in values))
        self.assertTrue(all(int(x * 512) == x * 512 for x in values))
        self.assertEqual(len(set(values)), 509)
        self.assertLess(min(values), 0)
        self.assertGreater(max(values), 0)


class WordComparisonTests(unittest.TestCase):
    def test_counts_words_reports_max_and_digests_in_both_dtypes(self):
        for dtype, code in (("float16", "e"), ("float32", "f")):
            left = struct.pack(f"<4{code}", 0.0, -2.0, 1.25, 5.5)
            right = struct.pack(f"<4{code}", -0.0, 1.0, 1.5, 5.5)
            expected = {"words": 4, "word_mismatches": 3, "max_abs": 3.0,
                        "left_sha256": hashlib.sha256(left).hexdigest(),
                        "right_sha256": hashlib.sha256(right).hexdigest()}
            with self.subTest(dtype=dtype):
                self.assertEqual(contract.compare_words(left, right, dtype=dtype), expected)
                self.assertEqual(contract.compare_words(left, left, dtype=dtype),
                                 expected | {"word_mismatches": 0, "max_abs": 0.0,
                                             "right_sha256": expected["left_sha256"]})

    def test_zero_sign_mismatch_has_zero_numeric_difference(self):
        for dtype, scalar in (("float16", "<e"), ("float32", "<f")):
            with self.subTest(dtype=dtype):
                result = contract.compare_words(struct.pack(scalar, 0.0), struct.pack(scalar, -0.0), dtype=dtype)
                self.assertEqual((result["words"], result["word_mismatches"], result["max_abs"]), (1, 1, 0.0))
                self.assertNotEqual(result["left_sha256"], result["right_sha256"])

    def test_subnormal_and_maximum_finite_words_are_valid(self):
        for dtype, word, tiny, max_word in (("float16", "<H", 2.0**-24, 0x7BFF),
                                             ("float32", "<I", 2.0**-149, 0x7F7FFFFF)):
            with self.subTest(dtype=dtype):
                zero, subnormal, finite = (struct.pack(word, n) for n in (0, 1, max_word))
                self.assertEqual(contract.compare_words(subnormal, zero, dtype=dtype)["max_abs"], tiny)
                self.assertEqual(contract.compare_words(finite, finite, dtype=dtype)["word_mismatches"], 0)

    def test_rejects_infinities_nan_and_identical_invalid_buffers(self):
        for dtype, word, invalid in (("float16", "<H", (0x7C00, 0xFC00, 0x7E00, 0x7C01)),
                                      ("float32", "<I", (0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001))):
            zero = struct.pack(word, 0)
            for pattern in invalid:
                bad = struct.pack(word, pattern)
                for left, right in ((bad, zero), (zero, bad), (bad, bad)):
                    with self.subTest(dtype=dtype, pattern=hex(pattern)), self.assertRaisesRegex(ValueError, "finite"):
                        contract.compare_words(left, right, dtype=dtype)

    def test_rejects_other_dtypes_unaligned_unequal_or_nonbytes(self):
        half = b"\0\0"
        for dtype in ("float", "bf16", "float64", "<f2", b"float16", [], True):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "dtype"):
                contract.compare_words(half, half, dtype=dtype)
        for left, right in ((b"", b""), (half, half * 2), (b"\0", b"\0"),
                            (bytearray(half), half), (half, memoryview(half)), ("00", half), (None, half)):
            with self.subTest(input_types=(type(left), type(right))), self.assertRaises(ValueError):
                contract.compare_words(left, right, dtype="float16")
        with self.assertRaisesRegex(ValueError, "aligned"):
            contract.compare_words(half, half, dtype="float32")


class ProjectionHeaderTests(unittest.TestCase):
    def test_selects_only_exact_entries_accepts_padding_and_boundary_end(self):
        doc = _header()
        end = _WEIGHT_BYTES + _BIAS_BYTES + 4
        self.assertEqual(contract.projection_offsets(_wire(doc) + b" " * 30, end), {
            _WEIGHT: (0, _WEIGHT_BYTES),
            _BIAS: (_WEIGHT_BYTES, _WEIGHT_BYTES + _BIAS_BYTES),
        })
        del doc["decoder.other.weight"]
        self.assertEqual(contract.projection_offsets(_wire(doc), end - 4)[_BIAS], (_WEIGHT_BYTES, end - 4))

    def test_nonzero_reversed_ranges_can_be_adjacent(self):
        doc = _header()
        del doc["decoder.other.weight"]
        start = 24
        intermediate = start + _BIAS_BYTES
        end = intermediate + _WEIGHT_BYTES
        doc[_BIAS]["data_offsets"] = [start, intermediate]
        doc[_WEIGHT]["data_offsets"] = [intermediate, end]
        self.assertEqual(contract.projection_offsets(_wire(doc), end),
                         {_WEIGHT: (intermediate, end), _BIAS: (start, intermediate)})

    def test_missing_or_prefix_matching_tensor_keys_are_not_accepted(self):
        for key in (_WEIGHT, _BIAS):
            doc = _header()
            doc[f"model.{key}"] = doc.pop(key)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "exact F32 projection entry"):
                contract.projection_offsets(_wire(doc), _PAYLOAD_BYTES)

    def test_requires_f32_and_exact_typed_shapes_for_both_projection_roles(self):
        for key in (_WEIGHT, _BIAS):
            for bad_dtype in ("F16", "BF16", "f32", ["F32"], True, None):
                doc = _header()
                doc[key]["dtype"] = bad_dtype
                with self.subTest(key=key, dtype=bad_dtype), self.assertRaisesRegex(ValueError, "F32"):
                    contract.projection_offsets(_wire(doc), _PAYLOAD_BYTES)
            for bad_shape in ([], [65536], [1, 32, 2048], ["2048"], True, None):
                doc = _header()
                doc[key]["shape"] = bad_shape
                with self.subTest(key=key, shape=bad_shape), self.assertRaisesRegex(ValueError, "shape"):
                    contract.projection_offsets(_wire(doc), _PAYLOAD_BYTES)
        for shape in ([2048, 32, True], [2048.0, 32, 1], [2048, 32, 1.0]):
            doc = _header()
            doc[_WEIGHT]["shape"] = shape
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "shape"):
                contract.projection_offsets(_wire(doc), _PAYLOAD_BYTES)

    def test_rejects_out_of_range_overlapping_or_wrong_byte_spans(self):
        for offsets in ([-1, _WEIGHT_BYTES - 1], [0, 0], [8, 4], [0, _WEIGHT_BYTES - 1],
                        [0, _WEIGHT_BYTES + 1], [_PAYLOAD_BYTES - _WEIGHT_BYTES + 1, _PAYLOAD_BYTES + 1]):
            doc = _header()
            doc[_WEIGHT]["data_offsets"] = offsets
            with self.subTest(offsets=offsets), self.assertRaisesRegex(ValueError, "bounds or byte length"):
                contract.projection_offsets(_wire(doc), _PAYLOAD_BYTES)
        doc = _header()
        doc[_BIAS]["data_offsets"] = [_WEIGHT_BYTES - 1, _WEIGHT_BYTES - 1 + _BIAS_BYTES]
        with self.assertRaisesRegex(ValueError, "overlap"):
            contract.projection_offsets(_wire(doc), _PAYLOAD_BYTES)
        with self.assertRaisesRegex(ValueError, "bounds"):
            contract.projection_offsets(_wire(_header()), _WEIGHT_BYTES + _BIAS_BYTES - 1)

    def test_rejects_noninteger_nonpair_offsets_and_payload_sizes(self):
        for offsets in ([False, _WEIGHT_BYTES], [0.0, _WEIGHT_BYTES], ["0", _WEIGHT_BYTES], [0],
                        [0, _WEIGHT_BYTES, 7], {"first": 0, "last": _WEIGHT_BYTES}, None):
            doc = _header()
            doc[_WEIGHT]["data_offsets"] = offsets
            with self.subTest(offsets=offsets), self.assertRaisesRegex(ValueError, "pair of integers"):
                contract.projection_offsets(_wire(doc), _PAYLOAD_BYTES)
        for size in (True, False, "600000", float(_PAYLOAD_BYTES), -1, 0, None):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "positive integer"):
                contract.projection_offsets(_wire(_header()), size)

    def test_rejects_duplicate_keys_top_level_nested_and_unicode_escape(self):
        raw = _wire(_header())
        cases = (raw[:-1] + b',"dec_in_proj.weight":null}',
                 raw[:-1] + b',"dec_in_proj\\u002eweight":null}',
                 raw.replace(b'"shape":[2048,32,1]', b'"shape":[2048,32,1],"shape":[2048,32,1]'),
                 raw.replace(b'"format":"pt"', b'"format":"pt","format":"pt"'))
        for i, case in enumerate(cases):
            with self.subTest(case=i), self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                contract.projection_offsets(case, _PAYLOAD_BYTES)


class AudioConfigTests(unittest.TestCase):
    def test_returns_unrounded_channelwise_floats_and_accepts_finite_bound(self):
        doc = _config()
        doc["latents_mean"][:4] = [0.1, -0.0, -65504, 65504]
        doc["latents_std"][:3] = [0.3, 65504, 2.0**-24]
        raw = _wire(doc)
        mean, std = contract.audio_config(raw)
        self.assertEqual((mean, std), (doc["latents_mean"], doc["latents_std"]))
        self.assertTrue(all(type(value) is float for value in (*mean, *std)))
        self.assertNotEqual(mean[0], struct.unpack("<e", struct.pack("<e", mean[0]))[0])
        self.assertEqual(math.copysign(1.0, mean[1]), -1.0)
        mean[0] = 42.0
        self.assertEqual(contract.audio_config(raw)[0][0], 0.1)

    def test_requires_exact_typed_semantic_dimensions(self):
        for field, invalid in (("latent_channels", (True, "32", 32.0, 2048, None)),
                               ("sample_rate", (True, "32000", 32000.0, 44100, None))):
            for value in invalid:
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    contract.audio_config(_wire(_config() | {field: value}))

    def test_requires_exact_local_automodel(self):
        for value in (None, [], _LOCAL_CLASS, {}, {"AutoModel": "another_repo--" + _LOCAL_CLASS},
                      {"AutoModel": _LOCAL_CLASS + "\n"}, {"AutoModel": [_LOCAL_CLASS]}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "exact local audio AutoModel"):
                contract.audio_config(_wire(_config() | {"auto_map": value}))

    def test_rejects_wrong_normalization_length_and_typed_values(self):
        for field in ("latents_mean", "latents_std"):
            for value in (None, {}, "0" * 32, [1] * 31, [1] * 33):
                with self.subTest(field=field, value_type=type(value)), self.assertRaisesRegex(ValueError, "32-entry"):
                    contract.audio_config(_wire(_config() | {field: value}))
            for value in (True, False, "1", [1], {}, None, 65505, -65505, 10**300):
                doc = _config()
                doc[field][10] = value
                with self.subTest(field=field, value_type=type(value)), self.assertRaisesRegex(ValueError, "finite bounded"):
                    contract.audio_config(_wire(doc))

    def test_rejects_nonpositive_std_and_nonfinite_or_overflow_spellings(self):
        for value in (0, 0.0, -0.0, -1):
            doc = _config()
            doc["latents_std"][19] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "latents_std"):
                contract.audio_config(_wire(doc))
        placeholder = -100
        doc = _config()
        doc["latents_mean"][4] = placeholder
        raw = _wire(doc)
        for token in (b"NaN", b"Infinity", b"-Infinity", b"1e10000", b"-1e10000"):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "non-finite JSON"):
                contract.audio_config(raw.replace(str(placeholder).encode(), token))

    def test_rejects_duplicate_config_keys_and_does_not_reparse_subobjects(self):
        doc = _config()
        raw = _wire(doc)
        cases = (raw[:-1] + b',"sample_rate":32000}',
                 raw.replace(b'"AutoModel":', b'"AutoModel":null,"AutoModel":'))
        for i, case in enumerate(cases):
            with self.subTest(case=i), self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                contract.audio_config(case)
        doc["auto_map"] = json.dumps(doc["auto_map"])
        with self.assertRaisesRegex(ValueError, "exact local audio AutoModel"):
            contract.audio_config(_wire(doc))


class JSONEnvelopeTests(unittest.TestCase):
    def test_rejects_bad_json_root_encoding_size_and_deep_nesting_for_both_parsers(self):
        parsers = (contract.audio_config, lambda raw: contract.projection_offsets(raw, _PAYLOAD_BYTES))
        bad = (None, b"", b"\xff", b"{", b"{} trailing", b"null", b"[]", b"true", b'"{}"',
               b"\x00{\x00}", b" " * ((1 << 20) + 1), b"[" * 10000 + b"]" * 10000,
               bytearray(b"{}"), "{}")
        for i, parser in enumerate(parsers):
            for j, raw in enumerate(bad):
                with self.subTest(parser=i, case=j), self.assertRaises(ValueError):
                    parser(raw)


if __name__ == "__main__":
    unittest.main()
