"""Offline checks for the real-weight audit path; no model, torch or device."""
from contextlib import contextmanager
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import real_qkv as rq
else:
    import real_qkv as rq

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


@contextmanager
def shape(m, k, n):
    saved = {name: getattr(rq, name) for name in ("M", "K", "N", "PANEL", "PANELS", "X_BYTES", "PANEL_BYTES")}
    try:
        rq.M, rq.K, rq.N = m, k, n
        rq.PANEL = 2 if n % 2 == 0 else 1
        rq.PANELS = n // rq.PANEL
        rq.X_BYTES, rq.PANEL_BYTES = m * k, rq.PANEL * k
        yield
    finally:
        for name, value in saved.items():
            setattr(rq, name, value)


def build_safetensors(tensors, metadata=None):
    """tensors: list of (name, dtype, shape, data_bytes) in file order."""
    header, offset, blob = {}, 0, bytearray()
    if metadata is not None:
        header["__metadata__"] = metadata
    for name, dtype, dims, data in tensors:
        header[name] = {"dtype": dtype, "shape": list(dims), "data_offsets": [offset, offset + len(data)]}
        blob += data
        offset += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(raw)) + raw + bytes(blob)


class Header(unittest.TestCase):
    def make(self, **over):
        w = bytes(range(64)); s = struct.pack("<8f", *([0.5] * 8))
        base = {"dtype": "I8", "shape": [8, 8], "data_offsets": [0, 64]}
        return build_safetensors([("qkv_proj.weight", "I8", [8, 8], w),
                                  ("qkv_proj.weight_scale", "F32", [8], s)],
                                 metadata={"format": "pt"}), w, s

    def test_valid_header_and_tensor_table(self):
        raw, _, _ = self.make()
        header, data_offset = rq.parse_header(raw, len(raw))
        table = rq.tensor_table(header, data_offset, len(raw))
        self.assertEqual(sorted(table), ["qkv_proj.weight", "qkv_proj.weight_scale"])
        self.assertEqual((table["qkv_proj.weight"]["dtype"], table["qkv_proj.weight"]["shape"]),
                         ("I8", [8, 8]))

    def test_truncated_or_lying_headers_refuse(self):
        raw, _, _ = self.make()
        for bad in (raw[:4], raw[:8] + raw[10:], raw[:8] + b"{not json}" + raw[16:]):
            with self.subTest(size=len(bad)), self.assertRaises(rq.AuditError):
                rq.parse_header(bad, len(raw))
        header, data_offset = rq.parse_header(raw, len(raw))
        for mutate, code in (("out_of_bounds", "tensor_out_of_bounds"),
                             ("extent", "tensor_extent_mismatch"),
                             ("dtype", "tensor_dtype_or_shape"),
                             ("shape", "tensor_extent_mismatch")):
            altered = json.loads(json.dumps(header))
            if mutate == "out_of_bounds":
                altered["qkv_proj.weight"]["data_offsets"] = [4096, 4096 + 64]
            elif mutate == "extent":
                altered["qkv_proj.weight"]["data_offsets"] = [0, 63]
            elif mutate == "dtype":
                altered["qkv_proj.weight"]["dtype"] = "F64"
            else:
                altered["qkv_proj.weight"]["shape"] = [4, 4]
            # Keep the true length of BOTH payloads so these checks cannot pass
            # merely because the untouched scale happens to be out of bounds.
            with self.subTest(mutate=mutate), self.assertRaisesRegex(rq.AuditError, code):
                rq.tensor_table(altered, data_offset, len(raw))

    def test_duplicate_keys_gaps_overlaps_and_trailing_bytes_refuse(self):
        header = b'{"t":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"t":{}}'
        dup = struct.pack('<Q', len(header)) + header + b'!'
        with self.assertRaisesRegex(rq.AuditError, "duplicate_header_key"):
            rq.parse_header(dup, len(dup))
        for begin, size in ((0, 2), (2, 3), (1, 3)):
            table = {k: {"dtype": "I8", "shape": [1], "data_offsets": [i, i+1]}
                     for k, i in (("a", 0), ("b", begin))}
            with self.subTest(begin=begin, size=size), self.assertRaisesRegex(rq.AuditError, "tensor_extent_coverage"):
                rq.tensor_table(table, 0, size)


class Locate(unittest.TestCase):
    def test_unique_pair_and_fail_closed_variants(self):
        with shape(2, 512, 8):
            w = bytes(8 * 512); s = bytes(4 * 8)
            one = build_safetensors([("blocks.0.attn.qkv_proj.weight", "I8", [8, 512], w),
                                     ("blocks.0.attn.qkv_proj.weight_scale", "F32", [8], s)])
            header, off = rq.parse_header(one, len(one))
            table = rq.tensor_table(header, off, len(one))
            (wname, wmeta), (sname, smeta) = rq.locate_qkv(table)
            self.assertEqual((wname, sname), ("blocks.0.attn.qkv_proj.weight",
                                              "blocks.0.attn.qkv_proj.weight_scale"))
            dup = build_safetensors([("blocks.0.a.qkv_proj.weight", "I8", [8, 512], w),
                                     ("blocks.0.b.qkv_proj.weight", "I8", [8, 512], w),
                                     ("blocks.0.a.qkv_proj.weight_scale", "F32", [8], s)])
            header, off = rq.parse_header(dup, len(dup))
            with self.assertRaisesRegex(rq.AuditError, "qkv_weight_not_unique"):
                rq.locate_qkv(rq.tensor_table(header, off, len(dup)))
            noscale = build_safetensors([("blocks.0.a.qkv_proj.weight", "I8", [8, 512], w)])
            header, off = rq.parse_header(noscale, len(noscale))
            with self.assertRaisesRegex(rq.AuditError, "qkv_scale_not_unique"):
                rq.locate_qkv(rq.tensor_table(header, off, len(noscale)))
            wrong = build_safetensors([("blocks.0.a.qkv_proj.weight", "I8", [512, 8], w),
                                       ("blocks.0.a.qkv_proj.weight_scale", "F32", [8], s)])
            header, off = rq.parse_header(wrong, len(wrong))
            with self.assertRaisesRegex(rq.AuditError, "qkv_weight_not_unique"):
                rq.locate_qkv(rq.tensor_table(header, off, len(wrong)))
            two = build_safetensors([("blocks.0.a.qkv_proj.weight", "I8", [8, 512], w),
                                     ("blocks.0.a.qkv_proj.weight_scale", "F32", [8], s),
                                     ("blocks.1.a.qkv_proj.weight", "I8", [8, 512], w),
                                     ("blocks.1.a.qkv_proj.weight_scale", "F32", [8], s)])
            header, off = rq.parse_header(two, len(two))
            table = rq.tensor_table(header, off, len(two))
            self.assertEqual(rq.locate_qkv(table, 0)[0][0], "blocks.0.a.qkv_proj.weight")
            self.assertEqual(rq.locate_qkv(table, 1)[0][0], "blocks.1.a.qkv_proj.weight")
            with self.assertRaisesRegex(rq.AuditError, "qkv_weight_not_unique"):
                rq.locate_qkv(table, 2)


class Math(unittest.TestCase):
    def test_group_hadamard_matches_kronecker_convention(self):
        with self.assertRaises(rq.AuditError):
            rq.group_hadamard(32)
        for group in (16, 256):
            rows = rq.group_hadamard(group)
            self.assertEqual(len(rows), group)
            self.assertTrue(all(len(row) == group for row in rows))
            for i, row in enumerate(rows):
                self.assertAlmostEqual(sum(v * v for v in row), 1.0, places=12)
                for j, other in enumerate(rows):
                    self.assertAlmostEqual(sum(a * b for a, b in zip(row, other)),
                                           1.0 if i == j else 0.0, places=9)

    def test_activation_is_deterministic_bounded_and_rotated(self):
        with shape(2, 512, 8):
            a = rq.build_activation(seed=7); b = rq.build_activation(seed=7); c = rq.build_activation(seed=8)
            self.assertEqual(sha256(a).hexdigest(), sha256(b).hexdigest())
            self.assertNotEqual(sha256(a).hexdigest(), sha256(c).hexdigest())
            self.assertEqual(len(a), 2 * 512)
            signed = [v - 256 if v > 127 else v for v in a]
            self.assertTrue(all(-127 <= v <= 127 for v in signed))

    @unittest.skipUnless(HAS_NUMPY, "numpy")
    def test_reference_is_exact_against_bruteforce_and_output_layout(self):
        with shape(2, 8, 4):
            x = bytes(range(1, 17))
            w = bytes([(i % 251) - 125 & 0xFF for i in range(4 * 8)])
            got = rq.reference_i32(x, w)
            want = [[sum((x[m * 8 + k] - 256 if x[m * 8 + k] > 127 else x[m * 8 + k]) *
                         (w[n * 8 + k] - 256 if w[n * 8 + k] > 127 else w[n * 8 + k])
                         for k in range(8)) for n in range(4)] for m in range(2)]
            self.assertEqual(got.tolist(), want)
            blocked = rq.blocked_mn(got)
            self.assertEqual(len(blocked), 2 * 4 * 4)
            back, witnesses = rq.unblocked_mn(blocked)
            self.assertEqual(back.tolist(), got.tolist())
            self.assertEqual(witnesses, (int(got[0, 0]), int(got[0, 3])))
            report = rq.compare(blocked, got)
            self.assertTrue(report["exact_accumulator_match"])
            self.assertEqual((report["mismatching_i32_words"], report["max_abs_i32_difference"]), (0, 0))
            altered = bytearray(blocked); altered[-4:] = struct.pack("<i", struct.unpack("<i", altered[-4:])[0] + 3)
            bad = rq.compare(bytes(altered), got)
            self.assertFalse(bad["exact_accumulator_match"]); self.assertEqual(bad["mismatching_i32_words"], 1)

    def test_compare_without_numpy_handles_small_n_and_wide_difference(self):
        with shape(2, 8, 4):  # less than NN=16: no empty loop or reshape(0,...) allowed
            vals = (-2**31, -7, 0, 17, -13, 4, 8, 11)
            raw = struct.pack('<8i', *vals)
            expected = memoryview(raw).cast('i', (2, 4))
            self.assertEqual(rq.blocked_mn(expected), raw)
            self.assertTrue(rq.compare(raw, expected)['exact_accumulator_match'])
            changed = struct.pack('<i', 2**31 - 1) + raw[4:]
            report = rq.compare(changed, expected)
            self.assertEqual((report['mismatching_i32_words'], report['max_abs_i32_difference']),
                             (1, 2**32 - 1))
            self.assertEqual((report['witness_first'], report['witness_last']), (2**31 - 1, 17))
            self.assertNotEqual(report['got_i32_mn_sha256'], report['expected_i32_mn_sha256'])

    @unittest.skipUnless(HAS_NUMPY, "numpy")
    def test_audit_reads_only_declared_bytes_and_reports_identity(self):
        with shape(2, 512, 8):
            w = bytes([(i * 7) % 251 - 125 & 0xFF for i in range(8 * 512)])
            s = struct.pack("<8f", *([0.25] * 8))
            raw = build_safetensors([("blocks.0.attn.qkv_proj.weight", "I8", [8, 512], w),
                                     ("blocks.0.attn.qkv_proj.weight_scale", "F32", [8], s),
                                     ("unrelated", "F16", [4], b"\0" * 8)])
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "weights.safetensors"
                path.write_bytes(raw); path.chmod(0o400)
                hlen, = struct.unpack_from('<Q', raw)
                data = 8 + hlen
                with patch.object(rq.os, 'pread', wraps=os.pread) as pread:
                    report = rq.audit(str(path))
                self.assertEqual([c.args[1:] for c in pread.call_args_list],
                                 [(8, 0), (hlen, 8), (len(w), data), (len(s), data+len(w))])
                self.assertEqual(report["weights_bytes"], len(raw))
                self.assertEqual(report["qkv_weight"]["bytes"], len(w))
                self.assertEqual(report["qkv_weight"]["sha256"], sha256(w).hexdigest())
                self.assertEqual(report["qkv_scale"]["sha256"], sha256(s).hexdigest())
                self.assertEqual(report["header_bytes"], hlen)
                self.assertEqual(report["header_sha256"], sha256(raw[8:data]).hexdigest())
                self.assertEqual(report["blocked_bytes"], 2 * 8 * 4)
                self.assertEqual(len(report["expected_i32_mn_sha256"]), 64)
                with self.assertRaisesRegex(rq.AuditError, "weights_io_failed"):
                    rq.audit(str(Path(d) / "missing"))


if __name__ == "__main__":
    unittest.main()
