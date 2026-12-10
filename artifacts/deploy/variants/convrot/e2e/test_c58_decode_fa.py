"""C58 offline fixture and artifact-gate checks; never imports the NPU runner."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from . import c58_decode_fa as c58
from . import decode_av

try:
    import numpy as np
except ImportError:
    np = None


def sha(p):
    return hashlib.sha256(p).hexdigest()


def explicit_attention(q, k, v, live):
    """Tiny independent dense equivalent; entirely unrelated to group formulas."""
    d = q.shape[-1]
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k[:, :, :live, :], dtype=np.float64)
    v = np.asarray(v[:, :, :live, :], dtype=np.float64)
    scores = (q / np.sqrt(d)) @ np.swapaxes(k, -1, -2)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return ((weights / weights.sum(axis=-1, keepdims=True)) @ v).astype(np.float16)


@unittest.skipIf(np is None, 'NumPy unavailable')
class FixtureGates(unittest.TestCase):
    G = c58.Geometry(rows=16, live=13, heads=3, dim=16)

    def test_all_analytic_modes_match_independent_dense_cpu(self):
        for name in c58.CASES:
            with self.subTest(name=name):
                q, k, v = c58.fixture(np, name, self.G)
                for x in q, k, v:
                    self.assertEqual((x.dtype, x.shape), (np.dtype('float16'), self.G.shape))
                    self.assertTrue(x.flags.c_contiguous)
                result = explicit_attention(q, k, v, self.G.live)
                report = {}
                live = c58.inspect_output(np, name, result, report, self.G)
                self.assertEqual(live.shape, (self.G.heads, self.G.live, self.G.dim))
                self.assertEqual(report['checked_live_words'], self.G.heads * self.G.live * self.G.dim)
                self.assertLess(report['max_abs_error'], 2 ** -11)

    def test_native_qa_signs_and_boundary_and_strong_tail(self):
        g = c58.NATIVE
        q, k, v = c58.fixture(np, 'boundary', g)
        self.assertEqual(g.shape, (1, 32, 1920, 64))
        self.assertEqual((g.live, g.pad, g.live % 16), (1797, 123, 5))
        self.assertEqual((q[0,0,0,0], q[0,1,0,0], k[0,0,1796,0]), (4, -4, 20))
        self.assertTrue((k[0, :, 1797:] == 0).all())
        _, k2, v2 = c58.fixture(np, 'poison_tail', g)
        self.assertTrue(np.array_equal(k2[0, :, :1797], k[0, :, :1797]))
        self.assertTrue(np.array_equal(v2[0, :, :1797], v[0, :, :1797]))
        self.assertTrue((k2[0, :, 1797, 0] == 48).all())
        self.assertGreater(g.live - 1, 128)

    def test_poison_included_by_one_key_fails_and_exact_mask_passes(self):
        q, k, v = c58.fixture(np, 'poison_tail', self.G)
        baseline = explicit_attention(*c58.fixture(np, 'boundary', self.G), self.G.live)
        observed = explicit_attention(q, k, v, self.G.live)
        a, b = baseline[0, :, :self.G.live], observed[0, :, :self.G.live]
        self.assertEqual(c58._changed_half_words(np, a, b), 0)
        for bad_live in (self.G.live + 1, self.G.rows):
            with self.subTest(key_limit=bad_live), self.assertRaisesRegex(ValueError, 'analytic bound'):
                c58.inspect_output(np, 'poison_tail', explicit_attention(q, k, v, bad_live), {}, self.G)

    def test_last_real_key_not_dropped_or_diluted(self):
        q, k, v = c58.fixture(np, 'boundary', self.G)
        base = explicit_attention(q, k, v, self.G.live)
        q2, k2, v2 = c58.fixture(np, 'boundary_neutral', self.G)
        self.assertTrue(np.array_equal(q, q2) and np.array_equal(k, k2))
        self.assertTrue(np.array_equal(v[:, :, :self.G.live-1], v2[:, :, :self.G.live-1]))
        other = explicit_attention(q2, k2, v2, self.G.live)
        result = c58.boundary_effect(np, base[0, :, :self.G.live], other[0, :, :self.G.live], self.G)
        self.assertGreaterEqual(result['positive_query_min_abs_delta'], .65)
        self.assertLessEqual(result['negative_query_max_abs_delta'], 2*c58.ABS_ORACLE_LIMIT)
        self.assertEqual(result['only_changed_key'], self.G.live-1)
        with self.assertRaisesRegex(ValueError, 'analytic bound'):
            c58.inspect_output(np, 'boundary', explicit_attention(q,k,v,self.G.live-1), {}, self.G)

    def test_nan_in_any_allocated_frame_refuses_and_exact_is_bitwise(self):
        result = explicit_attention(*c58.fixture(np, 'uniform', self.G), self.G.live)
        result[0, 0, -1, 0] = np.nan  # padded query rows are finite too
        with self.assertRaisesRegex(ValueError, 'nonfinite allocated'):
            c58.inspect_output(np, 'uniform', result, {}, self.G)
        a, b = np.array([0.], dtype=np.float16), np.array([-0.], dtype=np.float16)
        self.assertEqual(c58._changed_half_words(np, a, b), 1)


class ArtifactGates(unittest.TestCase):
    def test_decoder_geometry_and_staged_driver_identity(self):
        g = c58.NATIVE
        self.assertEqual((g.rows, g.live, g.heads, g.dim, c58.DRIVER_SHA),
                         (decode_av.FA_ALLOC, decode_av.FA_ROWS, decode_av.FA_HEADS, decode_av.FA_DIM, decode_av.FA_SHA))
        p = Path(__file__).resolve().parents[1] / 'fa910a.py'
        self.assertEqual(sha(p.read_bytes()), c58.DRIVER_SHA)
        self.assertEqual((c58.PARENT, c58.COMMENT, c58.WALL_BUDGET_S), ('e2e20261210c59', '7580115664', 300))

    def test_pair_matches_actual_bytes_symbol_abi_and_key_limit(self):
        root = Path('/fake-private-c58')
        stem = 'b1_h32_n1920_d64_br128_bc240_c32_k1797_v3'
        payload = b'\x7fELFfixture-not-an-object'
        data = dict(sha256=sha(payload), binFileName=stem, binFileSuffix='.o', kernelName=stem+'__kernel0',
                    blockDim=32, magic='RT_DEV_BINARY_MAGIC_ELF', coreType='AiCore', parameters=[None]*5,
                    fa910a_key_seq_limit=1797, fa910a_kernel_version=3)
        meta = json.dumps(data).encode()
        def read(path, max_bytes, *, root):
            self.assertEqual(path.parent, root / 'fa_cache' / stem)
            self.assertLessEqual(len(payload if path.suffix == '.o' else meta), max_bytes)
            return payload if path.suffix == '.o' else meta
        c = SimpleNamespace(read_generated=read)
        proof = c58._read_pair(c, root, stem, 32, 32)
        self.assertEqual((proof['object_sha256'], proof['metadata_sha256'], proof['key_seq_limit']),
                         (sha(payload), sha(meta), 1797))
        self.assertEqual(proof['tensor_argument_count'], 5)
        for bad in (dict(sha256='0'*64), dict(kernelName='wrong'), dict(fa910a_key_seq_limit=1798),
                    dict(blockDim=True), dict(parameters=[None]*6)):
            meta = json.dumps(dict(data, **bad)).encode()
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                c58._read_pair(c, root, stem, 32, 32)


if __name__ == '__main__':
    unittest.main()
