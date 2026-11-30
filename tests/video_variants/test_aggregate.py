"""Aggregation tests: throughput, overlap proof, duplicates, warm-state identity."""

from __future__ import annotations

import unittest

from tests.video_variants import aggregate, fixtures, schema

WARM_REF_HIT = schema.WARM_STATE_WARM_REF_HIT
WARM_UNCACHED = schema.WARM_STATE_WARM_UNCACHED
COLD = schema.WARM_STATE_COLD
LEGACY = schema.WARM_STATE_LEGACY_CACHED


def demo_aggregate() -> dict:
    receipts = fixtures.validated_demo()
    return aggregate.aggregate(receipts)


class StatisticsTests(unittest.TestCase):
    def test_percentile_interpolates_and_handles_single_sample(self) -> None:
        self.assertEqual(aggregate.percentile([5.0], 0.95), 5.0)
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertAlmostEqual(aggregate.percentile(values, 0.50), 3.0)
        self.assertAlmostEqual(aggregate.percentile(values, 0.25), 2.0)

    def test_p95_floor_defaults_to_roadmap_40_samples(self) -> None:
        self.assertEqual(aggregate.DEFAULT_MIN_P95_SAMPLES, 40)
        withheld = aggregate.summarise([1.0] * 39)
        self.assertIsNone(withheld["p95"])
        self.assertFalse(withheld["p95_available"])
        self.assertIn("insufficient_samples", withheld["p95_reason"])
        available = aggregate.summarise([1.0] * 40)
        self.assertTrue(available["p95_available"])

    def test_max_interval_overlap_counts_touching_as_non_overlapping(self) -> None:
        self.assertEqual(aggregate.max_interval_overlap([(0.0, 10.0), (10.0, 20.0)]), 1)
        self.assertEqual(aggregate.max_interval_overlap([(0.0, 10.0), (5.0, 15.0)]), 2)
        self.assertEqual(aggregate.max_interval_overlap([(0.0, 10.0), (1.0, 2.0), (3.0, 4.0)]), 2)
        self.assertEqual(aggregate.max_interval_overlap([]), 0)


class DuplicateTests(unittest.TestCase):
    def test_repeated_post_and_duplicate_evidence_are_detected_and_dropped(self) -> None:
        receipts = fixtures.validated_demo()
        duplicates = aggregate.find_duplicates(receipts)
        self.assertEqual(len(duplicates["repeated_post"]), 1)
        result = aggregate.aggregate(receipts)
        self.assertEqual(result["counted_receipt_count"], len(receipts) - 1)
        joined = " ".join(result["warnings"])
        self.assertIn("repeated POST", joined)

    def test_same_evidence_id_twice_is_dropped(self) -> None:
        receipts = fixtures.validated_demo()
        receipts.append(dict(receipts[0]))
        result = aggregate.aggregate(receipts)
        self.assertTrue(result["duplicates"]["duplicate_evidence"])
        # The clone duplicates evidence_id and receipt_sha256; the fixture's
        # repeated POST is dropped as well, so two rows must not be counted.
        self.assertEqual(result["counted_receipt_count"], len(receipts) - 2)


class BucketTests(unittest.TestCase):
    def setUp(self) -> None:
        self.result = demo_aggregate()
        self.index = aggregate.index_buckets(self.result)

    def _row(self, variant: str, resolution: str, seconds: float, concurrency: int, warm: str) -> dict:
        return self.index[("910A", variant, resolution, seconds, concurrency, warm, "throughput")]

    def test_cold_and_warm_states_are_separate_buckets(self) -> None:
        warm = self._row("minimax-h3-original", "768p", 5.0, 1, WARM_REF_HIT)
        cold = self._row("minimax-h3-original", "768p", 5.0, 1, COLD)
        self.assertTrue(warm["steady_state"])
        self.assertTrue(warm["comparison_eligible"])
        self.assertFalse(cold["steady_state"])
        self.assertFalse(cold["comparison_eligible"])
        self.assertIn(cold, self.result["blocked_buckets"])
        self.assertIn("cold run is diagnostic", cold["blocked_reason"])

    def test_warm_uncached_and_warm_ref_hit_are_distinct(self) -> None:
        ref_hit = self._row("minimax-h3-original", "768p", 5.0, 1, WARM_REF_HIT)
        uncached = self._row("minimax-h3-original", "480p", 5.0, 1, WARM_UNCACHED)
        self.assertTrue(ref_hit["warm_state_known"])
        self.assertTrue(uncached["warm_state_known"])
        self.assertNotEqual(ref_hit["warm_state"], uncached["warm_state"])
        self.assertIn(uncached, self.result["reportable_buckets"])

    def test_legacy_cached_is_unknown_and_blocked(self) -> None:
        legacy = self._row("minimax-h3-original", "480p", 5.0, 1, LEGACY)
        self.assertFalse(legacy["warm_state_known"])
        self.assertIsNone(legacy["steady_state"])
        self.assertFalse(legacy["comparison_eligible"])
        self.assertIn(legacy, self.result["blocked_buckets"])
        self.assertIn("warm_state_ambiguous", legacy["blocked_reason"])
        self.assertIn("reference-cache", legacy["blocked_reason"])
        self.assertTrue(any("legacy warm_state='cached'" in warning for warning in self.result["warnings"]))

    def test_failed_and_unqualified_are_never_counted(self) -> None:
        totals = sum(row["counts"]["counted_for_throughput"] for row in self.result["buckets"])
        # 768p ref-hit baseline5 + turbo5 + C4 turbo5 + pika2, cold1+1,
        # legacy cached 5+5, warm_uncached 5+5.
        self.assertEqual(totals, 5 + 5 + 5 + 2 + 2 + 10 + 10)
        self.assertTrue(any(row["counts"]["failed"] for row in self.result["buckets"]))
        self.assertTrue(any(row["counts"]["unqualified"] for row in self.result["buckets"]))

    def test_concurrency_is_demonstrated_only_from_overlap(self) -> None:
        turbo_c4 = self._row("minimax-h3-turbo-fl2va-8-v12", "768p", 5.0, 4, WARM_REF_HIT)
        self.assertEqual(turbo_c4["throughput"]["observed_max_overlap"], 5)
        self.assertTrue(turbo_c4["throughput"]["concurrency_demonstrated"])
        self.assertIn(turbo_c4, self.result["reportable_buckets"])

    def test_queued_serial_requests_are_blocked_not_counted_as_concurrency(self) -> None:
        pika = self._row("minimax-h3-pika-fl2va-6", "768p", 5.0, 4, WARM_REF_HIT)
        self.assertEqual(pika["throughput"]["requested_concurrency"], 4)
        self.assertEqual(pika["throughput"]["observed_max_overlap"], 1)
        self.assertFalse(pika["throughput"]["concurrency_demonstrated"])
        self.assertIn("queued/serialized", pika["throughput"]["note"])
        self.assertIn("queued/serialized", pika["blocked_reason"])

    def test_qualified_per_card_hour_is_consistent_with_counts(self) -> None:
        turbo = self._row("minimax-h3-turbo-fl2va-8-v12", "768p", 5.0, 1, WARM_REF_HIT)
        throughput = turbo["throughput"]
        window_h = throughput["window_s"] / 3600.0
        self.assertAlmostEqual(throughput["qualified_per_hour"], 5 / window_h)
        self.assertAlmostEqual(throughput["qualified_per_card_hour"], 5 / (window_h * 8))

    def test_declared_window_overrides_observed_span(self) -> None:
        receipts = fixtures.validated_demo()
        declared = aggregate.aggregate(receipts, window_s=3600.0)
        row = aggregate.index_buckets(declared)[
            ("910A", "minimax-h3-original", "768p", 5.0, 1, WARM_REF_HIT, "throughput")
        ]
        self.assertEqual(row["throughput"]["declared_window_s"], 3600.0)
        self.assertAlmostEqual(row["throughput"]["qualified_per_hour"], 5.0)
        self.assertEqual(declared["window_scope"], "declared")

    def test_table_renders_reportable_rows_only(self) -> None:
        table = aggregate.format_table(self.result)
        self.assertIn("minimax-h3-turbo-fl2va-8-v12", table)
        self.assertIn("warm_ref_hit", table)
        self.assertIn("q/card-h", table)


class PairingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.result = demo_aggregate()

    def test_default_pairing_uses_warm_ref_hit(self) -> None:
        paired = aggregate.pair_rows(
            self.result,
            baseline_variant="minimax-h3-original",
            candidate_variant="minimax-h3-turbo-fl2va-8-v12",
            resolution="768p",
            requested_seconds=5.0,
            concurrency=1,
        )
        self.assertEqual(paired["baseline"]["description"]["warm_state"], WARM_REF_HIT)
        self.assertEqual(paired["candidate"]["description"]["warm_state"], WARM_REF_HIT)

    def test_warm_uncached_can_be_paired_explicitly(self) -> None:
        paired = aggregate.pair_rows(
            self.result,
            baseline_variant="minimax-h3-original",
            candidate_variant="minimax-h3-turbo-fl2va-8-v12",
            resolution="480p",
            requested_seconds=5.0,
            concurrency=1,
            warm_state=WARM_UNCACHED,
        )
        self.assertEqual(paired["candidate"]["description"]["warm_state"], WARM_UNCACHED)

    def test_legacy_cached_cannot_be_paired(self) -> None:
        with self.assertRaisesRegex(aggregate.AggregateError, "explicit warm state"):
            aggregate.pair_rows(
                self.result,
                baseline_variant="minimax-h3-original",
                candidate_variant="minimax-h3-turbo-fl2va-8-v12",
                resolution="480p",
                requested_seconds=5.0,
                concurrency=1,
                warm_state=LEGACY,
            )

    def test_missing_cell_raises(self) -> None:
        with self.assertRaises(aggregate.AggregateError):
            aggregate.pair_rows(
                self.result,
                baseline_variant="minimax-h3-original",
                candidate_variant="minimax-h3-turbo-fl2va-8-v12",
                resolution="768p",
                requested_seconds=10.0,
                concurrency=1,
            )


if __name__ == "__main__":
    unittest.main()