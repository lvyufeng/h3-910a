"""Offline regression for the C123 layer-49 certificate finding. No device, no weights.

Records two measured facts from the committed C123/C121 receipts so that neither
can be quietly re-asserted the other way round:

1. The conservative Q/K score-domain certificate gates EVERY backend, including the
   C100 dense tail. It is a property of the FP16 activation range, not of the
   kernel, so "route layer 49 to dense instead" is NOT a remedy.
2. Layer 49 is the only layer near the 16384 limit, and its bound grows
   monotonically across the three real steps of this request.

Any future candidate that claims to run an uncertified layer must first change the
certificate, which is a separately reviewed object.
"""
import hashlib
import inspect
import json
import unittest
from pathlib import Path

from . import c92_certified_domain as cert
from . import c100_tail_precision as dense
from . import c123_native_prefix as m

E = Path(__file__).resolve().parent
LIMIT = cert.LIMIT_QK
C121 = 'dab4b857c3ab4b51d42bf10ad5a92441b1c9c2ceb62fcbe7086127bed19ea44b'
C123 = '202c0e3a4cd0cd0eb31bac1df1aa848fe3ca1545a33eaafb2d98764a25fafc68'
WALK2 = 'c5d7598e6b419bbfa3daffbf9b8a7f356720c49427d02f121db317baeea9a509'
DENSE = m.fused.q100.BACKEND


def upper(row):
    return row['domain']['cube_upper']


class CertificateGatesEveryBackend(unittest.TestCase):
    def test_worker_certifies_before_it_selects_a_backend(self):
        body = inspect.getsource(m.attention)
        # The certificate is produced and required strictly before the branch.
        gate = body.index("row['domain']['certified']")
        for backend in ('q100.BACKEND', 'sealed-C109-dual-limb'):
            self.assertLess(gate, body.index(backend), backend)

    def test_dense_tail_runs_the_same_certificate(self):
        # The dense route is not an escape hatch: its own operator certifies
        # before it reaches _dense, and certify() raises when uncertified.
        body = inspect.getsource(dense.Hybrid.call)
        self.assertLess(body.index('base.certify('), body.index('_dense('))
        self.assertIn("need(report['certified']", inspect.getsource(cert.certify))

    def test_certify_raises_rather_than_returning_an_uncertified_report(self):
        src = inspect.getsource(cert.certify)
        self.assertIn("need(report['certified'],'uncertified C79 domain before raw launch", src)
        self.assertIn('bound<=LIMIT_QK', src)

    def test_the_refused_layer_never_launched_a_kernel(self):
        raw = (E / 'walk-2.json').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), WALK2)
        rows = json.loads(raw)['layers']
        refused = rows[49]
        # Refusal is pre-launch: no kernel work and no output exist for layer 49.
        self.assertFalse(refused['domain']['certified'])
        self.assertNotIn('successful_int8_launches', refused)
        self.assertNotIn('output_sha256', refused)
        self.assertNotIn('backend', refused)
        # ...and the layer before it did complete, on the same real chain.
        self.assertIn('output_sha256', rows[48])
        self.assertEqual(rows[49]['input_sha256'], rows[48]['output_sha256'])


class OnlyLayer49IsNearTheLimit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c121 = json.loads((E / 'ts58_c121_20261210.json').read_text())
        cls.walk2 = json.loads((E / 'walk-2.json').read_text())
        cls.s0 = cls.c121['steps'][0]['walk']['layers']
        cls.s1 = cls.c121['steps'][1]['walk']['layers']
        cls.s2 = cls.walk2['layers']

    def test_receipts_are_the_pinned_originals(self):
        self.assertEqual(hashlib.sha256((E / 'ts58_c121_20261210.json').read_bytes()).hexdigest(), C121)
        self.assertEqual(hashlib.sha256((E / 'ts58_c123_20261210.json').read_bytes()).hexdigest(), C123)

    def test_layer49_grows_monotonically_and_only_step2_exceeds(self):
        u0, u1, u2 = (upper(r) for r in (self.s0[49], self.s1[49], self.s2[49]))
        self.assertLess(u0, u1)
        self.assertLess(u1, u2)
        self.assertLess(u0, LIMIT)
        self.assertLess(u1, LIMIT)
        self.assertGreater(u2, LIMIT)
        # Growth is real and quantified, not noise: each step adds >9%.
        self.assertGreater(u1 / u0, 1.09)
        self.assertGreater(u2 / u1, 1.11)
        # Same head, same live-key maximum; the scaled query range is what moved.
        self.assertEqual(self.s1[49]['domain']['worst_head'], self.s2[49]['domain']['worst_head'])
        self.assertEqual(self.s1[49]['domain']['live_k_max'], self.s2[49]['domain']['live_k_max'])
        self.assertGreater(self.s2[49]['domain']['scaled_q_max'], self.s1[49]['domain']['scaled_q_max'])

    def test_every_other_layer_stays_far_below_the_limit(self):
        worst = 0.0
        for rows in (self.s0, self.s1):
            worst = max(worst, max(upper(r) for r in rows[:49]))
        worst = max(worst, max(upper(r) for r in self.s2[:49] if 'domain' in r))
        # No layer 0..48 ever came within 4x of the limit on any real step.
        self.assertLess(worst, LIMIT / 4)
        # Layer 49 is an outlier, not the top of a smooth distribution.
        self.assertGreater(upper(self.s1[49]), 4 * worst)

    def test_refusal_used_the_deepest_available_refinement(self):
        d = self.s2[49]['domain']
        self.assertEqual(d['method'], 'per_head_channel_and_tiles')
        self.assertGreaterEqual(d['refined_heads'], 1)
        self.assertIsNotNone(d['query_tile'])
        self.assertIsNotNone(d['key_tile'])
        # The bound that failed is the reported one; nothing was clamped.
        self.assertEqual(d['limit'], LIMIT)
        self.assertEqual(d['certified'], d['cube_upper'] <= LIMIT)


if __name__ == '__main__':
    unittest.main()
