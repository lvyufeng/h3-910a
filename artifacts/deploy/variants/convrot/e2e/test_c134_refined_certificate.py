"""Offline tests for the C134 refined pre-centering domain certificate.

Uses the real measured C124 per-head diagnostic rows (the same live operands C134 will see at
step 2 layer 49) as reference data for the exact re-derivation, plus synthetic rejections and a
fake-device exercise of the certificate entry point. No torch, torch_npu or device access.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import c134_refined_certificate as cert, c124_abs_envelope as env
else:
    import c134_refined_certificate as cert, c124_abs_envelope as env

HERE = Path(__file__).resolve().parent


def real_rows():
    r = json.loads((HERE / 'ts58_c124_20261210.json').read_bytes())
    d = r['diagnostic']
    rows = [dict(head=h['head'], qmax=h['qmax'], kmax=h['kmax'],
                 channel_units2=h['channel_units2'], proof=h['proof']) for h in d['heads']]
    return rows, d['original']


class RealC124Data(unittest.TestCase):
    def test_all_56_real_head_rows_recompute(self):
        rows, _ = real_rows()
        self.assertEqual(len(rows), 56)
        self.assertEqual([z['head'] for z in rows], list(range(56)))
        decisions = [cert.verify_head(z) for z in rows]
        self.assertTrue(all(decisions))
        self.assertEqual([z['proof']['method'] for z in rows].count('channel'), 53)
        self.assertEqual([z['proof']['method'] for z in rows].count('q'), 3)
        self.assertEqual([z['head'] for z in rows if z['proof']['method'] == 'q'], [11, 30, 47])
        for z in rows:
            self.assertIs(z['proof']['passed'], True)
            self.assertLessEqual(z['proof']['upper'], 16384)

    def test_real_report_assembles_and_verifies(self):
        rows, coarse = real_rows()
        report = cert.build_report(rows, coarse)
        self.assertTrue(cert.verify_report(report))
        self.assertTrue(report['certified'])
        self.assertEqual(report['unresolved'], [])
        self.assertEqual(report['worst_head'], 9)
        self.assertEqual(report['cube_upper'], 15094.176521302916)
        self.assertEqual(report['extra_extrema_d2h_bytes'], 2 * cert.D * 4 * 56 + 4 * 3)
        self.assertEqual(report['coarse']['extra_extrema_d2h_bytes'], 25600)

    def test_rejection_boundaries_are_exact(self):
        from fractions import Fraction
        limit = cert.LIMIT
        base = cert.base
        den = 1 - Fraction(base.OPS, 1 << 23)
        nmax = math.floor((Fraction(limit) * den - Fraction(base.OPS, 1 << 126)) * (1 << 48))
        self.assertLessEqual(base.cube_bound(nmax), limit)
        self.assertGreater(base.cube_bound(nmax + 1), limit)
        with self.assertRaises(ValueError):
            cert.channel_proof(nmax + 1)
        self.assertIs(cert.channel_proof(nmax)['passed'], True)

    def test_tampered_report_is_rejected(self):
        rows, coarse = real_rows()
        report = cert.build_report(rows, coarse)
        cases = [
            ('method', 'per_head_channel'),
            ('limit', 16385),
            ('rows', 12990),
            ('live', 12992),
            ('heads', 55),
            ('cube_upper', math.nextafter(report['cube_upper'], 0.)),
            ('worst_head', 11),
            ('unresolved', [9]),
            ('certified', False),
            ('extra_extrema_d2h_bytes', report['extra_extrema_d2h_bytes'] - 4),
            ('legacy_global', 1.0),
        ]
        for key, value in cases:
            bad = deepcopy(report)
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                cert.verify_report(bad)
        bad = deepcopy(report)
        bad['coarse']['refined_heads'] = 2
        with self.assertRaises(ValueError):
            cert.verify_report(bad)
        bad = deepcopy(report)
        bad['coarse']['worst_head'] = 12
        with self.assertRaises(ValueError):
            cert.verify_report(bad)
        bad = deepcopy(report)
        bad['evidence'][11]['proof']['upper'] = math.nextafter(
            bad['evidence'][11]['proof']['upper'], 0.)
        with self.assertRaises(ValueError):
            cert.verify_report(bad)
        bad = deepcopy(report)
        bad['evidence'][9]['channel_units2'] = str(int(bad['evidence'][9]['channel_units2']) + 10**18)
        with self.assertRaises(ValueError):
            cert.verify_report(bad)
        bad = deepcopy(report)
        bad['evidence'][11]['proof']['query_tiles'] = 13
        with self.assertRaises(ValueError):
            cert.verify_report(bad)
        bad = deepcopy(report)
        bad['evidence'][11]['proof']['passed'] = 1
        with self.assertRaises(ValueError):
            cert.verify_report(bad)
        bad = deepcopy(report)
        bad['evidence'][0], bad['evidence'][1] = bad['evidence'][1], bad['evidence'][0]
        with self.assertRaises(ValueError):
            cert.verify_report(bad)
        bad = deepcopy(report)
        bad['evidence'][11]['proof']['reductions'][0][1] = 1.0
        with self.assertRaises(ValueError):
            cert.verify_report(bad)
        bad = deepcopy(report)
        bad['coarse']['certified'] = True
        with self.assertRaises(ValueError):
            cert.verify_report(bad)
        bad = deepcopy(report)
        bad['evidence'][11]['qmax'] = 1024.0
        with self.assertRaises(ValueError):
            cert.verify_report(bad)
        bad = deepcopy(report)
        bad['evidence'][0]['qmax'] = 17.4063
        with self.assertRaises(ValueError):
            cert.verify_report(bad)

    def test_unresolved_pairs_are_valid_evidence_but_do_not_certify(self):
        rows, coarse = real_rows()
        proof = env.refine(rows[11]['qmax'], rows[11]['kmax'], lambda _: 20000.,
                           lambda a, b: 20000., lambda: None)
        self.assertIs(proof['method'], 'pairs')
        self.assertIs(proof['passed'], False)
        rows[11]['proof'] = proof
        self.assertIs(cert.verify_head(rows[11]), False)
        report = cert.build_report(rows, coarse)
        self.assertFalse(report['certified'])
        self.assertEqual(report['unresolved'], [11])
        self.assertTrue(cert.verify_report(report))

    def test_failing_side_proofs_are_not_accepted_as_certificates(self):
        rows, coarse = real_rows()
        row = rows[11]
        exact = env.ceiling(20000., row['qmax'], row['kmax'])
        # env.refine never returns method 'q' with passed=False; such a row must be rejected.
        forged = dict(method='q', upper=env.upward(exact), passed=False, rows=cert.N, live=cert.LIVE,
                      reductions=[['q', 20000., env.upward(exact)]], query_tiles=0)
        with self.assertRaises(ValueError):
            cert.verify_proof(row['qmax'], row['kmax'], row['channel_units2'], forged)
        # A pair proof whose reported upper was lowered to pretend it passes is rejected.
        proof = env.refine(row['qmax'], row['kmax'], lambda _: 20000., lambda a, b: 20000.,
                           lambda: None)
        bad = deepcopy(proof)
        bad['passed'] = True
        with self.assertRaises(ValueError):
            cert.verify_proof(row['qmax'], row['kmax'], row['channel_units2'], bad)


class _All:
    def all(self):
        return True


class _Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class _Out:
    def __init__(self, value):
        self.value = value

    def isfinite(self):
        return _All()

    def __ge__(self, other):
        return _All()

    def amax(self):
        return _Scalar(self.value)


class _Shaped:
    def __init__(self, shape, device='npu0', dtype='float16', value=None):
        self.shape = tuple(shape)
        self.device = device
        self.dtype = dtype
        self.value = value

    @property
    def ndim(self):
        return len(self.shape)

    def __getitem__(self, key):
        if len(self.shape) == 3:
            return _Matrix(self.shape[1:], self.device, self.dtype, self.value)
        if len(self.shape) == 4 and isinstance(key, tuple) and key[0] == 0:
            return _Matrix(self.shape[2:], self.device, self.dtype, key[1])
        if len(self.shape) == 2 and isinstance(key, slice):
            lo, hi, _ = key.indices(self.shape[0])
            return _Matrix((hi - lo, self.shape[1]), self.device, self.dtype, self.value)
        raise AssertionError('unexpected getitem')


class _Transpose:
    def __init__(self, base):
        self.base = base

    def contiguous(self):
        return _Matrix((self.base.shape[1], self.base.shape[0]), self.base.device, self.base.dtype,
                       self.base.value)


class _Matrix(_Shaped):
    @property
    def T(self):
        return _Transpose(self)

    def abs(self):
        return _Matrix(self.shape, self.device, self.dtype, self.value)

    def amax(self, dim=0, keepdim=False):
        shape = tuple(1 if i == dim else self.shape[i] for i in range(2)) if keepdim else ()
        return _Matrix(shape, self.device, self.dtype, self.value)

    def repeat(self, *dims):
        return _Matrix((self.shape[0] * dims[0], self.shape[1] * dims[1]), self.device,
                       self.dtype, self.value)

    def contiguous(self):
        return self


class _Vals(list):
    def __init__(self, values, head):
        super().__init__(values)
        self.head = head


class FakeDevice:
    float16 = 'float16'

    def __init__(self):
        pass

    def device(self, name):
        return 'npu0'


class TestCertifyFlow(unittest.TestCase):
    """Exercise the device-side entry point with fake tensors and a patched frozen C92."""

    def make(self):
        rows, coarse = real_rows()
        observed = {z['head']: (z['qmax'], z['kmax'], z['channel_units2'], z['proof'])
                    for z in rows}
        scaled = _Shaped((1, 56, cert.N, cert.D))
        k = _Shaped((1, 56, cert.N, cert.D))
        return coarse, observed, scaled, k

    def test_refined_flow_with_fakes(self):
        coarse, observed, scaled, k = self.make()
        t = FakeDevice()
        report = {}
        expected = {h: (v[0], v[1], int(v[2])) for h, v in observed.items()}

        def fake_maxima(bank, live):
            h = bank.value
            qmax, kmax, token, proof = observed[h]
            value = qmax if live == cert.N else kmax
            return _Vals([value] * cert.D, h)

        def fake_channel_total(cq, ck):
            need_h = cq.head
            self.assertEqual(ck.head, need_h)
            qmax, kmax, token, proof = observed[need_h]
            self.assertEqual((max(cq), max(ck)), (qmax, kmax))
            return int(token)

        def fake_base_certify(tt, sc, kk, auth, rep, *, live):
            rep.update(coarse)
            raise ValueError('uncertified C79 domain before raw launch: head=11 query_tile=8 '
                             'key_tile=7 upper=17785.81717553994 limit=16384')

        def fake_refine(qmax, kmax, one, full, check):
            check()
            m = one('q')
            for h, (qq, kk, token, proof) in observed.items():
                if (qq, kk) == (qmax, kmax) and proof['method'] == 'q':
                    obs = proof['reductions'][0][1]
                    self.assertEqual(m, 11803.10546875)
                    upper = env.ceiling(obs, qmax, kmax)
                    return dict(method='q', upper=env.upward(upper), passed=True, rows=cert.N,
                                live=cert.LIVE, reductions=[['q', obs, env.upward(upper)]],
                                query_tiles=0)
            raise AssertionError('unknown refined head')

        class Wide:
            def __init__(self):
                self.calls = []

            def _runtime(self, tt, auth):
                self.calls.append('runtime')

            def _mm(self, tt, left, right):
                self.calls.append((left.shape, right.shape))
                assert left.shape[1] == right.shape[0]
                assert left.device == 'npu0' and right.device == 'npu0'
                return _Out(11803.10546875)

        wide = Wide()
        prep = []
        with patch.object(cert.base, 'certify', fake_base_certify), \
             patch.object(cert.base, 'maxima', fake_maxima), \
             patch.object(cert.base, 'channel_total', fake_channel_total), \
             patch.object(cert.env, 'refine', fake_refine):
            result = cert.certify(t, scaled, k, lambda: True, report, live=cert.LIVE, wide=wide,
                                  prepare=lambda: prep.append(1))
        self.assertIs(result, True)
        self.assertTrue(cert.verify_report(report))
        self.assertEqual(report['coarse']['examined_heads'], 12)
        self.assertEqual(prep, [1])
        self.assertEqual(wide.calls[0], 'runtime')
        # 3 refined heads: q-side mm of shape (12992,128)@(128,16)
        self.assertEqual(sum(1 for c in wide.calls if c != 'runtime'), 3)


    def test_real_env_refine_closures_with_fakes(self):
        """Exercise one('k') and all 13 pair slabs through the real env.refine."""
        coarse, observed, scaled, k = self.make()
        t = FakeDevice()

        def fake_maxima(bank, live):
            h = bank.value
            qmax, kmax, token, proof = observed[h]
            value = qmax if live == cert.N else kmax
            return _Vals([value] * cert.D, h)

        def fake_channel_total(cq, ck):
            h = cq.head
            self.assertEqual(ck.head, h)
            qmax, kmax, token, proof = observed[h]
            self.assertEqual((max(cq), max(ck)), (qmax, kmax))
            return int(token)

        def fake_base_certify(tt, sc, kk, auth, rep, *, live):
            rep.update(coarse)
            raise ValueError('uncertified C79 domain before raw launch: head=11 query_tile=8 '
                             'key_tile=7 upper=17785.81717553994 limit=16384')

        class Wide:
            def __init__(self, q_value, k_value, full_value):
                self.q_value, self.k_value, self.full_value = q_value, k_value, full_value
                self.calls = []

            def _runtime(self, tt, auth):
                self.calls.append('runtime')

            def _mm(self, tt, left, right):
                self.calls.append((left.shape, right.shape))
                assert left.shape[1] == right.shape[0]
                assert left.device == 'npu0' and right.device == 'npu0'
                if left.shape[0] == cert.N:
                    return _Out(self.q_value)
                if left.shape[0] == 16:
                    return _Out(self.k_value)
                if left.shape[0] in (lo[1] - lo[0] for lo in env.TILES):
                    return _Out(self.full_value)
                raise AssertionError('unexpected mm shape')

        for qv, kv, fv, method in ((20000., 12000., 10000., 'k'),
                                   (20000., 20000., 10000., 'pairs')):
            with self.subTest(method=method):
                report = {}
                wide = Wide(qv, kv, fv)
                with patch.object(cert.base, 'certify', fake_base_certify), \
                     patch.object(cert.base, 'maxima', fake_maxima), \
                     patch.object(cert.base, 'channel_total', fake_channel_total):
                    result = cert.certify(t, scaled, k, lambda: True, report, live=cert.LIVE,
                                          wide=wide)
                self.assertIs(result, True)
                self.assertTrue(cert.verify_report(report))
                refined = [z for z in report['evidence'] if z['proof']['method'] == method]
                self.assertEqual([z['head'] for z in refined], [11, 30, 47])
                self.assertEqual(report['certified'], True)
                if method == 'k':
                    for z in refined:
                        self.assertEqual(len(z['proof']['reductions']), 2)
                        self.assertEqual([e[0] for e in z['proof']['reductions']], ['q', 'k'])
                    self.assertEqual(len(wide.calls), 1 + 3 * 2)
                else:
                    for z in refined:
                        self.assertEqual(len(z['proof']['reductions']), 15)
                        self.assertEqual([e[0] for e in z['proof']['reductions']],
                                         ['q', 'k'] + [a for a, _ in env.TILES])
                    self.assertEqual(len(wide.calls), 1 + 3 * 15)
                    self.assertEqual(report['extra_extrema_d2h_bytes'],
                                     2 * cert.D * 4 * 56 + 4 * 3 * 15)

    def test_coarse_pass_is_untouched(self):
        coarse, observed, scaled, k = self.make()
        report = {}

        def fake_base_certify(tt, sc, kk, auth, rep, *, live):
            rep.update(method='per_head_channel', limit=16384, certified=True, cube_upper=1.0)

        with patch.object(cert.base, 'certify', fake_base_certify):
            result = cert.certify(FakeDevice(), scaled, k, lambda: True, report,
                                  live=cert.LIVE, wide=object())
        self.assertIs(result, False)
        self.assertEqual(report, dict(method='per_head_channel', limit=16384, certified=True,
                                      cube_upper=1.0))

    def test_non_refusal_error_is_not_swallowed(self):
        coarse, observed, scaled, k = self.make()
        report = {}

        def fake_base_certify(tt, sc, kk, auth, rep, *, live):
            rep.update(certified=False)
            raise ValueError('expired before domain check')

        with patch.object(cert.base, 'certify', fake_base_certify):
            with self.assertRaisesRegex(ValueError, 'expired before domain check'):
                cert.certify(FakeDevice(), scaled, k, lambda: True, report,
                             live=cert.LIVE, wide=object())

    def test_bad_abi_rejected_before_base(self):
        coarse, observed, scaled, k = self.make()
        for wrong in (None, 'x', 12992, True):
            with self.subTest(live=wrong), self.assertRaises(ValueError):
                cert.certify(FakeDevice(), scaled, k, lambda: True, {}, live=wrong, wide=object())


if __name__ == '__main__':
    unittest.main()
