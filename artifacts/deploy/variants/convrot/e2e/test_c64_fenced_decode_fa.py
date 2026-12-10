"""Source-only C64 fixture, replay, and bridge-contract tests; no device access."""
from __future__ import annotations

import copy
import ctypes
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from . import c64_fenced_decode_fa as c64
from . import c58_decode_fa as c58

try:
    import numpy as np
except ImportError:
    np = None


class HistoricalIdentity(unittest.TestCase):
    def test_source_binary_metadata_and_zero_result_are_pinned(self):
        work = Path(__file__).resolve().parent
        raw = (work / 'ts58_c58_20261210.json').read_bytes()
        self.assertEqual(c64._sha(raw), c64.C58_RECEIPT)
        self.assertEqual(c64._sha((work / 'c58_decode_fa.py').read_bytes()), c64.C58_SOURCE)
        got = json.loads(raw)
        self.assertFalse(got['completed'])
        self.assertIsNone(got['fa_kernel_pins'])
        artifact = got['built_artifact']
        self.assertEqual((artifact['cache_key'], artifact['key_seq_limit'], artifact['object_sha256'],
                          artifact['metadata_sha256']), (c64.STEM, 1797, c64.OBJ_SHA, c64.META_SHA))
        self.assertEqual(c64.G.shape, (1, 32, 1920, 64))
        self.assertEqual(c64.G.pad, 123)
        self.assertEqual(c58.ABS_ORACLE_LIMIT, .001953125)
        size = 2 * c64.G.heads * c64.G.live * c64.G.dim
        self.assertEqual(c64._sha(bytes(size)), c64.ZERO_LIVE_SHA)


@unittest.skipIf(np is None, 'Numerical fixture tests need NumPy')
class RawPacketContract(unittest.TestCase):
    g = c58.Geometry(rows=48, live=39, heads=2, dim=32)

    def test_coordinate_oracle_at_nz_cell_edges_and_signed_zero(self):
        g = self.g
        a = np.arange(np.prod(g.shape), dtype=np.uint16).reshape(g.shape).view(np.float16)
        a[0, 0, 16, 16] = -0.
        p = c64.expected_nz(np, a, g)
        self.assertEqual(p.shape, (1, 2, 2, 3, 16, 16))
        for h, row, col in [(0, 0, 0), (0, 15, 16), (0, 16, 16), (1, 38, 31), (0, 39, 17), (1, 47, 15)]:
            flat = (((h*2 + col//16)*3 + row//16)*16 + row%16)*16 + col%16
            self.assertEqual(p.view(np.uint16).reshape(-1)[flat], a.view(np.uint16)[0, h, row, col])
        self.assertEqual(c64._word_diff(np, c64.nz_to_nd(np, p, g), a), 0)
        self.assertNotEqual(c64._sha(p), c64._sha(a))

    def stub_operands(self):
        g = self.g
        host = c58.fixture(np, 'poison_tail', g)
        scratch = dict(zip(('q', 'k', 'v'), (c64.expected_nz(np, (host[0].astype('float32') / 32**.5).astype('float16'), g),
                                             *(c64.expected_nz(np, x, g) for x in host[1:])), strict=True))
        scratch['o'] = np.full(c64._nz_shape(g), c64.SENTINELS['o'], dtype='float16')
        scratch['l'] = np.full((1, g.heads, g.rows), c64.SENTINELS['l'], dtype='float32')
        return host, scratch

    def test_exact_preactual_hashes_and_sentinel_and_corruption_refusal(self):
        host, scratch = self.stub_operands()
        desc = dict.fromkeys(c64.BODY)
        proof = c64.audit_before_raw(np, host, scratch, desc, lambda x, _: x,
                                    self.g)
        self.assertEqual(set(proof), set(c64.BODY))
        for name in ('q', 'k', 'v'):
            self.assertEqual(proof[name]['packed_word_differences'], 0)
            self.assertEqual(proof[name]['roundtrip_nd_word_differences'], 0)
            self.assertEqual(proof[name]['expected_nz_sha256'], proof[name]['sha256'])
        for name in ('o', 'l'):
            self.assertEqual(proof[name]['still_sentinel_words'], proof[name]['words'])
        scratch['l'].flat[0] = 0
        failed = {}
        with self.assertRaisesRegex(ValueError, 'sentinel missing.*l'):
            c64.audit_before_raw(np, host, scratch, desc, lambda x, _: x, self.g, proof=failed)
        self.assertEqual(failed['l']['still_sentinel_words'], scratch['l'].size-1)
        scratch['v'].flat[42] = 42.
        failed = {}
        with self.assertRaisesRegex(ValueError, 'layout or bytes differ.*v'):
            c64.audit_before_raw(np, host, scratch, desc, lambda x, _: x, self.g, proof=failed)
        self.assertEqual(failed['v']['packed_word_differences'], 1)

    def test_physical_copy_uses_bounded_pointer_not_tensor_cpu(self):
        src = np.array([0.125, -0., -5.75], dtype='float16')
        events = []
        def read(dst, capacity, ptr, extent, direction):
            events.append((capacity, ptr, extent, direction))
            ctypes.memmove(dst, ptr, extent)
            return 0
        copy_stub = Mock(side_effect=read)
        physical = c64.PhysicalRead(np, SimpleNamespace(aclrtMemcpy=copy_stub))
        fake = SimpleNamespace(data_ptr=lambda: src.ctypes.data)
        out = physical(fake, dict(shape=(3,), dtype='torch.float16', bytes=6))
        self.assertEqual(c64._word_diff(np, src, out), 0)
        self.assertEqual(events, [(6, src.ctypes.data, 6, 2)])
        with self.assertRaisesRegex(ValueError, 'unbounded'):
            physical(fake, dict(shape=(3,), dtype='torch.float16', bytes=7))
        copy_stub.side_effect = None
        copy_stub.return_value = 1234
        with self.assertRaisesRegex(ValueError, 'D2H failed: 1234'):
            physical(fake, dict(shape=(3,), dtype='torch.float16', bytes=6))


class FenceContract(unittest.TestCase):
    def test_fence_matrix_and_stream_and_args_guards(self):
        expected = (17, b'kernel', 32, 10, 20, 30, 40, 50)
        for mode, before, after in c64.WRAPPER_LEGS:
            with self.subTest(mode=mode):
                calls = []
                lib = SimpleNamespace(fa910a_launch=lambda *a: calls.append(('launch', a)) or 0,
                                      fa910a_sync=lambda s: calls.append(('sync', s.value)) or 0)
                trace = {}
                shim = c64.FenceBridge(lib, lambda: calls.append(('torch',)), expected, 9,
                                       before=before, after=after, trace=trace)
                with self.assertRaisesRegex(ValueError, 'cached ABI'):
                    shim.fa910a_launch(*expected, ctypes.c_void_p(8))
                self.assertEqual(calls, [])
                shim.fa910a_launch(*expected, ctypes.c_void_p(9))
                self.assertEqual([x[0] for x in calls], (['torch', 'sync'] if before else []) + ['launch'] + (['sync'] if after else []))
                self.assertEqual(calls[2 if before else 0][1][:-1], expected)
                self.assertEqual(trace['launch_rc'], 0)
                with self.assertRaises(ValueError):
                    shim.fa910a_launch(*expected, ctypes.c_void_p(9))

    def test_scoped_bridge_restores_original_on_failure(self):
        driver = SimpleNamespace(_LIB=object())
        old = driver._LIB
        shim = object()
        with self.assertRaisesRegex(RuntimeError, 'lost launch'), c64._bridge_scope(driver, shim):
            self.assertIs(driver._LIB, shim)
            raise RuntimeError('lost launch')
        self.assertIs(driver._LIB, old)


class Classification(unittest.TestCase):
    @staticmethod
    def rows(passed, late_passed, raw=False):
        out = {}
        for case in c58.CASES:
            gates = dict(oracle_passed=passed, boundary_passed=passed, bitwise_passed=passed)
            late = dict(oracle_passed=late_passed, boundary_passed=late_passed, bitwise_passed=late_passed)
            h = 'right' if late_passed else 'wrong-late'
            early = 'right' if passed else 'wrong-early'
            out[case] = dict(**gates, raw_output_gates=late, raw_o=dict(sha256=h, nonfinite_words=0, still_sentinel_words=0),
                             raw_l=dict(sha256='L', nonfinite_words=0, still_sentinel_words=0, min=1.), raw_live_sha256=h,
                             raw_live_nonzero=1, live_sha256=early, result_sha256=early,
                             raw_nd={'sha256': h}, operand_sha256={'fixture': case},
                             raw_to_reported_word_differences=0 if passed == late_passed else 1,
                             raw_to_reported_live_word_differences=0 if passed == late_passed else 1)
            if raw:
                out[case]['raw_prelaunch'] = {
                    **{k: dict(packed_word_differences=0, roundtrip_nd_word_differences=0, nonfinite_words=0,
                               sha256=k, expected_nz_sha256=k) for k in ('q', 'k', 'v')},
                    **{k: dict(still_sentinel_words=1, words=1, nonfinite_words=0) for k in ('o', 'l')},
                }
        return out

    def test_supports_pre_only_vs_post_only_required_by_raw_oracle(self):
        case = self.rows
        pre = dict(baseline=case(False, False), pre_only=case(True, True), post_only=case(False, False),
                   both_fences=case(True, True), restored=case(False, False), raw_both=case(True, True, True))
        self.assertEqual(c64.classify(pre)['classification'], 'supports_stale_input_submission_before_raw_launch')
        post = dict(baseline=case(False, True), pre_only=case(False, True), post_only=case(True, True),
                    both_fences=case(True, True), restored=case(False, True), raw_both=case(True, True, True))
        measured = c64.classify(post)
        self.assertTrue(measured['baseline_late_raw_nz_gate'])
        self.assertEqual(measured['classification'], 'supports_stale_output_materialization_after_raw_launch')
        post['baseline'] = post['restored'] = case(False, False)
        self.assertEqual(c64.classify(post)['classification'], 'post_fence_helped_but_raw_evidence_does_not_isolate_after_ordering')

    def test_fully_fenced_raw_zero_or_lost_sentinel_is_never_accepted(self):
        rows = self.rows(True, True)
        legs = {name: copy.deepcopy(rows) for name, *_ in c64.WRAPPER_LEGS}
        legs['raw_both'] = self.rows(True, True, raw=True)
        for field in ('raw_live_nonzero', 'raw_prelaunch', 'raw_l'):
            bad = copy.deepcopy(legs)
            row = bad['raw_both']['uniform']
            if field == 'raw_live_nonzero':
                row[field] = 0
            elif field == 'raw_prelaunch':
                row[field].pop('l')
            else:
                row[field]['still_sentinel_words'] = 1
            with self.subTest(field=field):
                got = c64.classify(bad)
                self.assertIn(got['classification'], ('unresolved_missing_physical_input_or_sentinel_evidence',
                             'fenced_raw_kernel_or_bridge_path_failed_not_explained_by_wrapper_order'))
        drift = copy.deepcopy(legs)
        drift['restored']['poison_tail']['result_sha256'] = 'other'
        self.assertEqual(c64.classify(drift)['classification'], 'unresolved_baseline_restoration_drift')
        self.assertEqual(c64.classify(legs)['classification'], 'stock_failure_not_reproduced_in_controlled_scratch')

    def test_mask_and_repeat_cannot_pass_just_from_low_oracle_error(self):
        for k, field in (('poison_tail', 'bitwise_passed'), ('boundary_repeat', 'bitwise_passed'), ('boundary_neutral', 'boundary_passed')):
            with self.subTest(case=k):
                rows = self.rows(True, True)
                rows[k].pop(field)
                self.assertFalse(c64._leg_pass(rows))

    @unittest.skipIf(np is None, 'NumPy unavailable')
    def test_nonfinite_boundary_can_be_reported_with_strict_json(self):
        g = c58.Geometry(rows=16, live=13, heads=2, dim=16)
        bad = np.full(g.shape, np.nan, dtype='float16')
        with patch.object(c64, 'G', g):
            rows = {}
            ref = c64._gate_case_set(np, rows, None, 'boundary', bad, {})
            c64._gate_case_set(np, rows, ref, 'boundary_neutral', bad, {})
        self.assertFalse(rows['boundary_neutral']['boundary_passed'])
        self.assertFalse(rows['boundary_neutral']['oracle_passed'])
        json.dumps(rows, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
