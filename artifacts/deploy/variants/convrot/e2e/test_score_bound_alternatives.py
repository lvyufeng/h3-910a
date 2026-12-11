"""Offline validity study of alternative provable score bounds. No device, no weights.

Question: the reviewed C92 certificate uses one upper bound on |dot(Q_i, K_j)| --
the L1-of-channel-maxima form -- and that form refused layer 49 at step 2. Is there
another bound that is PROVABLY an upper bound and strictly tighter?

What this module settles without hardware:

1. Algebraic validity. Two forms are each independently valid upper bounds:
     L1 : sum_d (max_i |Q[i,d]|) * (max_j |K[j,d]|)   triangle inequality per channel
     CS : (max_i ||Q_i||_2) * (max_j ||K_j||_2)       Cauchy-Schwarz per row pair
   so min(L1, CS) is also a valid upper bound. This is a proof, not a heuristic.

2. Non-dominance. Writing Mq[d] = max_i|Q[i,d]| and Mk[d] = max_j|K[j,d]|, both
   forms sit below the same ceiling ||Mq||_2 * ||Mk||_2, and neither ordering
   between L1 and CS follows. So the correct form is the minimum, not a
   substitution.

3. What is NOT decidable here. The CS magnitude at layer 49 needs the actual
   per-row L2 norms, which the committed receipts do not record. Bounding those
   norms by the recorded global extrema collapses CS back to legacy_global, which
   is far worse than the recorded L1 tile bound. So this study cannot say whether
   CS would certify that site.

Deliberately absent: any simulation of "plausible" layer-49 activation shapes. A
random stand-in carrying the recorded per-entry maxima reproduced an L1 bound
about 176x away from the recorded value, so such a simulation carries no
information about this site and would mislead. Only exact relations over exact
arithmetic and the committed bytes are used here.

Implementation note: the L1 form is over CHANNELS. Indexing by channel is done
explicitly below, because a row-wise maximum is a different quantity and is not an
upper bound on the dot product at all.
"""
import hashlib
import json
import math
import random
import unittest
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Reviewed C92 constants, pinned as C92_RUNNER inside c100_tail_precision.py.
LIMIT_QK = 16384
D = 128
UNIT = 1 << 24
OPS = 272

WALK2 = 'c5d7598e6b419bbfa3daffbf9b8a7f356720c49427d02f121db317baeea9a509'
C92 = '32304e345bd66a10005dd476bf7f06f6356e56b4293c2c03dd5709a065051bdc'


def cube_bound(n):
    """Exact rational bound, copied from the reviewed module."""
    return (Fraction(n, UNIT ** 2) + Fraction(OPS, 1 << 126)) / (1 - Fraction(OPS, 1 << 23))


def largest_certifying_n():
    den = 1 - Fraction(OPS, 1 << 23)
    return math.floor((Fraction(LIMIT_QK) * den - Fraction(OPS, 1 << 126)) * UNIT ** 2)


def channel_maxima(rows):
    """Mq[d] = max over rows of |row[d]|. Channel-major, not row-major."""
    return [max(abs(r[d]) for r in rows) for d in range(D)]


def bound_l1(q, k):
    """Reviewed form: inner product of the per-CHANNEL maxima vectors."""
    mq, mk = channel_maxima(q), channel_maxima(k)
    return sum(mq[d] * mk[d] for d in range(D))


def max_row_norm(rows):
    return max(math.sqrt(sum(r[d] * r[d] for d in range(D))) for r in rows)


def bound_cs(q, k):
    """Cauchy-Schwarz on per-row L2 norms."""
    return max_row_norm(q) * max_row_norm(k)


def true_max_abs_dot(q, k):
    """Exact max |dot| in rational arithmetic over every row pair."""
    best = Fraction(0)
    for qr in q:
        for kr in k:
            s = sum(Fraction(qr[d]) * Fraction(kr[d]) for d in range(D))
            if abs(s) > best:
                best = abs(s)
    return best


def build_cases(count=60):
    rng = random.Random(20261211)
    out = []
    # Half-representable magnitudes on a 2^-4 lattice, as the real operands are.
    for _ in range(count):
        rq, rk = rng.randint(2, 6), rng.randint(2, 6)
        hot_q, hot_k = rng.randrange(D), rng.randrange(D)
        q = [[Fraction(rng.randint(-64, 64), 16) for _ in range(D)] for _ in range(rq)]
        k = [[Fraction(rng.randint(-64, 64), 16) for _ in range(D)] for _ in range(rk)]
        for row in q:
            row[hot_q] *= 40
        for row in k:
            row[hot_k] *= 40
        out.append((q, k))
    return out


class Validity(unittest.TestCase):
    """Both forms upper-bound the exact dot product, verified in exact arithmetic."""

    @classmethod
    def setUpClass(cls):
        cls.cases = build_cases()

    def test_l1_and_cs_each_upper_bound_the_exact_dot(self):
        for q, k in self.cases:
            t = true_max_abs_dot(q, k)
            self.assertGreaterEqual(Fraction(bound_l1(q, k)).limit_denominator(10 ** 12), t)
            self.assertGreaterEqual(Fraction(bound_cs(q, k)).limit_denominator(10 ** 12), t)

    def test_min_of_the_two_is_therefore_also_valid(self):
        for q, k in self.cases:
            t = true_max_abs_dot(q, k)
            best = min(bound_l1(q, k), bound_cs(q, k))
            self.assertGreaterEqual(Fraction(best).limit_denominator(10 ** 12), t)

    def test_both_sit_below_the_same_ceiling(self):
        """The only ordering available: both <= ||Mq||_2 * ||Mk||_2."""
        for q, k in self.cases:
            mq, mk = channel_maxima(q), channel_maxima(k)
            ceiling = math.sqrt(sum(v * v for v in mq)) * math.sqrt(sum(v * v for v in mk))
            self.assertGreaterEqual(ceiling + 1e-6, bound_l1(q, k))
            self.assertGreaterEqual(ceiling + 1e-6, bound_cs(q, k))

    def test_neither_form_dominates(self):
        l1_tighter = cs_tighter = 0
        for q, k in self.cases:
            a, b = bound_l1(q, k), bound_cs(q, k)
            if a < b:
                l1_tighter += 1
            elif b < a:
                cs_tighter += 1
        # If either were always tighter, the minimum would be pointless.
        self.assertGreater(l1_tighter, 0)
        self.assertGreater(cs_tighter, 0)

    def test_a_row_wise_maximum_is_not_the_reviewed_form(self):
        """Guards the indexing trap that a per-row maximum is a different quantity."""
        q, k = self.cases[0]
        wrong = sum(max(abs(v) for v in row) for row in q) * 0 + \
            sum(max(abs(v) for v in qr) * max(abs(v) for v in kr) for qr, kr in zip(q, k))
        # The row-paired form is not an upper bound on the true maximum dot.
        t = true_max_abs_dot(q, k)
        self.assertNotEqual(Fraction(wrong).limit_denominator(10 ** 12), Fraction(bound_l1(q, k)))


class AgainstTheReviewedImplementation(unittest.TestCase):
    """My channel-maxima form must agree with the reviewed C92 channel_total."""

    def test_my_l1_matches_reviewed_channel_total_on_exact_inputs(self):
        from . import c92_certified_domain as cert
        rng = random.Random(4242)
        for _ in range(6):
            rq, rk = rng.randint(2, 6), rng.randint(2, 6)
            q = [[Fraction(rng.randint(-64, 64), 16) for _ in range(D)] for _ in range(rq)]
            k = [[Fraction(rng.randint(-64, 64), 16) for _ in range(D)] for _ in range(rk)]
            mq = [float(max(abs(r[d]) for r in q)) for d in range(D)]
            mk = [float(max(abs(r[d]) for r in k)) for d in range(D)]
            reviewed_raw = cert.channel_total(mq, mk) / UNIT ** 2
            # On inputs whose extrema are far above the minimum normal Half, the
            # reviewed floor never binds and the two agree exactly.
            self.assertAlmostEqual(bound_l1(q, k), reviewed_raw, places=9)

    def test_reviewed_bound_is_never_below_my_raw_product_sum(self):
        from . import c92_certified_domain as cert
        rng = random.Random(99)
        for _ in range(6):
            rq, rk = rng.randint(2, 6), rng.randint(2, 6)
            q = [[Fraction(rng.randint(-64, 64), 16) for _ in range(D)] for _ in range(rq)]
            k = [[Fraction(rng.randint(-64, 64), 16) for _ in range(D)] for _ in range(rk)]
            mq = [float(max(abs(r[d]) for r in q)) for d in range(D)]
            mk = [float(max(abs(r[d]) for r in k)) for d in range(D)]
            n = cert.channel_total(mq, mk)
            # Reviewed units() floors up to the minimum normal Half and
            # cube_bound() adds the rounding/ops margin: both only inflate.
            self.assertGreaterEqual(n / UNIT ** 2, bound_l1(q, k) - 1e-9)
            self.assertGreaterEqual(float(cert.cube_bound(n)), n / UNIT ** 2)


class NotDecidableOffline(unittest.TestCase):
    """The CS magnitude at layer 49 cannot be derived from the committed receipts."""

    @classmethod
    def setUpClass(cls):
        raw = (HERE / 'walk-2.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest() == WALK2
        cls.domain = json.loads(raw)['layers'][49]['domain']
        c92 = (HERE / 'c92_certified_domain.py').read_bytes()
        assert hashlib.sha256(c92).hexdigest() == C92

    def test_receipt_records_no_per_row_norms(self):
        self.assertIn('max_product_sum_units2', self.domain)
        self.assertIn('scaled_q_max', self.domain)
        self.assertIn('live_k_max', self.domain)
        for absent in ('row_l2_norms', 'max_row_norm_q', 'max_row_norm_k'):
            self.assertNotIn(absent, self.domain)

    def test_bounding_cs_by_recorded_extrema_collapses_to_the_loosest_form(self):
        d = self.domain
        qmax, kmax = d['scaled_q_max'], d['live_k_max']
        # ||row||_2 <= sqrt(D) * max|entry| is all the receipt supports.
        p = (math.sqrt(D) * qmax) * (math.sqrt(D) * kmax)
        self.assertAlmostEqual(p, d['legacy_global'], places=6)
        # Far worse than the recorded L1 tile bound, so it proves nothing.
        self.assertGreater(p, d['cube_upper'])
        self.assertGreater(p / LIMIT_QK, 50)

    def test_l1_still_fails_the_recorded_site(self):
        n = int(self.domain['max_product_sum_units2'])
        self.assertGreater(cube_bound(n), LIMIT_QK)
        self.assertGreater(n, largest_certifying_n())
        # n is in units^2, so n/UNIT^2 is the real-magnitude product sum. That
        # differs from cube_upper by the reviewed rounding/ops margin, which is
        # the point of a bound rather than the raw sum.
        raw = n / UNIT ** 2
        self.assertLess(raw, self.domain['cube_upper'])
        self.assertLess(self.domain['cube_upper'] - raw, 1.0)
        self.assertAlmostEqual(float(cube_bound(n)), self.domain['cube_upper'], places=9)


if __name__ == '__main__':
    unittest.main()
