"""Offline test of what the 16384 score limit actually protects, from source.

No device, no weights. Reads the reviewed C79/C92 source and the committed
receipts, and pins the facts needed to reason about the layer-49 refusal without
inventing a mechanism.

Two things this settles:

1. 16384 is not an FP16 overflow guard. In c79_tik_softmax.wide_softmax the Half
   copy of the scores exists only to estimate the shift; the subtraction and exp
   are done on the ORIGINAL FP32 scores. FP16 survives to 65504.0, four octaves
   above 16384.

2. The committed C123/C121 chain records NO measured score. Its only score-like
   field is score_abs_bound, which is byte-identical to domain.cube_upper, i.e.
   the certificate itself. So no committed evidence says how close a real score
   at layer 49 comes to 16384.

The one receipt that does carry measured scores is C76, an 18-anchor roundoff
diagnostic at its own geometry. It is reported here only as a sanity check on
orders of magnitude, never as a layer-49 measurement.
"""
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

LIMIT_QK = 16384
FP16_MAX = 65504.0

C79 = 'c79_tik_softmax.py'
C92 = 'c92_certified_domain.py'
C76 = 'ts58_c76_20261210.json'


class LimitIsNotAnOverflowGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c79 = (HERE / C79).read_text()
        cls.c92 = (HERE / C92).read_text()

    def test_half_copy_is_only_a_shift_estimate(self):
        # The Half cast of the scores exists to compute the shift.
        self.assertIn("t.h_cast(tmp.reshape((n1*m*n0,)),scores.reshape((n1*m*n0,)),'none')", self.c79)
        # The shift is widened back to FP32 and subtracted from the ORIGINAL
        # FP32 scores; exp runs in FP32 on those.
        self.assertIn('t.h_cast(fm,hmax,', self.c79)
        self.assertIn('t.vec_sub(64,flat[g*m*n0],flat[g*m*n0],bx,', self.c79)
        self.assertIn('t.h_exp(flat,flat)', self.c79)
        # The docstring says the Half copy is never used as scores.
        self.assertIn('never use that copy as scores', self.c79)

    def test_limit_sits_far_below_the_fp16_ceiling(self):
        self.assertEqual(FP16_MAX, 65504.0)
        self.assertLess(LIMIT_QK, FP16_MAX)
        self.assertGreater(FP16_MAX / LIMIT_QK, 3.9)
        # 16384 is exactly 2^14, a round design constant rather than a guard
        # derived from the Half range.
        self.assertEqual(LIMIT_QK, 2 ** 14)

    def test_reviewed_domain_records_it_as_a_design_constant(self):
        c79fa = (HERE / 'c79_centered_fa.py').read_text()
        self.assertIn("DOMAIN={'score_abs_bound':16384", c79fa)
        self.assertIn("'layer_specific_constants':False", c79fa)
        # C92 keeps the same constant and the same limit.
        self.assertIn('LIMIT_QK=16384', self.c92)


class NoMeasuredScoreAtTheRefusedSite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.walks = {}
        for n in ('walk-0.json', 'walk-1.json', 'walk-2.json'):
            cls.walks[n] = json.loads((HERE / n).read_text())
        cls.c76 = json.loads((HERE / C76).read_text())

    def test_score_abs_bound_is_the_certificate_not_a_measurement(self):
        for name, walk in self.walks.items():
            for row in walk['layers']:
                if 'score_abs_bound' not in row:
                    continue
                # Byte-identical to the certificate's own upper bound.
                self.assertAlmostEqual(row['score_abs_bound'], row['domain']['cube_upper'],
                                       places=12, msg=f'{name} L{row["index"]}')

    def test_no_walk_records_an_observed_score_statistic(self):
        for name, walk in self.walks.items():
            for row in walk['layers']:
                for absent in ('score_min', 'score_max', 'score_rms', 'observed_score'):
                    self.assertNotIn(absent, row, f'{name} L{row["index"]}')

    def test_refused_layer_has_no_score_field_at_all(self):
        refused = self.walks['walk-2.json']['layers'][49]
        self.assertNotIn('score_abs_bound', refused)
        self.assertFalse(refused['domain']['certified'])

    def test_c76_measured_scores_are_orders_below_the_limit(self):
        cols = self.c76['row_stats_columns']
        rows = self.c76['row_stats']
        i_min, i_max = cols.index('score_min'), cols.index('score_max')
        worst = max(max(abs(r[i_min]), abs(r[i_max])) for r in rows)
        self.assertEqual(len(rows), 18)
        # Measured magnitudes are ~1e1; the limit is ~1e4.
        self.assertLess(worst, 100.0)
        self.assertLess(worst / LIMIT_QK, 0.01)
        # And far below the Half ceiling, so no overflow risk there either.
        self.assertLess(worst / FP16_MAX, 0.01)

    def test_c76_scope_is_not_the_refused_site(self):
        # C76 is an 18-anchor roundoff diagnostic; it must not be read as a
        # layer-49 measurement of this request.
        self.assertEqual(self.c76['disposition'], 'ATTRIBUTION_ONLY_NO_PROMOTION')
        self.assertFalse(self.c76['full_clip'])
        self.assertNotEqual(self.c76['run_id'], 'e2e20261210c123')


if __name__ == '__main__':
    unittest.main()
