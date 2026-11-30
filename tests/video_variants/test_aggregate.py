"""Aggregation tests: throughput, overlap proof, duplicates, warm states, provenance.

Positive comparisons are exercised with contract-stub live receipts
(``fixtures.contract_live_receipt``); the demo fixtures are synthetic and must
stay descriptive/ineligible.
"""

from __future__ import annotations

import unittest

from tests.video_variants import aggregate, fixtures, schema

WARM_REF_HIT = schema.WARM_STATE_WARM_REF_HIT
WARM_UNCACHED = schema.WARM_STATE_WARM_UNCACHED
COLD = schema.WARM_STATE_COLD
LEGACY = schema.WARM_STATE_LEGACY_CACHED
BASELINE = "minimax-h3-original"
TURBO = "minimax-h3-turbo-fl2va-8-v12"
SIZES = {"480p": (832, 480), "768p": (1344, 768)}


def demo_aggregate() -> dict:
    receipts = fixtures.validated_demo()
    return aggregate.aggregate(receipts)


def live_result(
    *,
    resolution: str = "768p",
    warm: str = WARM_REF_HIT,
    samples: int = 5,
) -> dict:
    width, height = SIZES[resolution]
    receipts = []
    for variant in (BASELINE, TURBO):
        for index in range(samples):
            tag = f"{variant[-3:]}-{resolution}-{warm}-{index}"
            receipts.append(
                fixtures.contract_live_receipt(
                    evidence_id=f"ev-live-{tag}",
                    request_id=f"req-live-{tag}",
                    variant=variant,
                    variant_kind="distilled_lora" if variant == TURBO else "baseline",
                    resolution=resolution,
                    width=width,
                    height=height,
                    warm_state=warm,
                    submitted_offset_s=1000.0 * index,
                    service_s=45.0 if variant == TURBO else 180.0,
                    steps=8 if variant == TURBO else 49,
                )
            )
    validated = [schema.validate_receipt(receipt) for receipt in receipts]
    return aggregate.aggregate(validated)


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
        self.assertTrue(aggregate.summarise([1.0] * 40)["p95_available"])

    def test_max_interval_overlap_counts_touching_as_non_overlapping(self) -> None:
        self.assertEqual(aggregate.max_interval_overlap([(0.0, 10.0), (10.0, 20.0)]), 1)
        self.assertEqual(aggregate.max_interval_overlap([(0.0, 10.0), (5.0, 15.0)]), 2)
        self.assertEqual(aggregate.max_interval_overlap([]), 0)


class DuplicateTests(unittest.TestCase):
    def test_repeated_post_and_duplicate_evidence_are_detected_and_dropped(self) -> None:
        receipts = fixtures.validated_demo()
        duplicates = aggregate.find_duplicates(receipts)
        self.assertEqual(len(duplicates["repeated_post"]), 1)
        result = aggregate.aggregate(receipts)
        self.assertEqual(result["counted_receipt_count"], len(receipts) - 1)
        self.assertIn("repeated POST", " ".join(result["warnings"]))

    def test_same_evidence_id_twice_is_dropped(self) -> None:
        receipts = fixtures.validated_demo()
        receipts.append(dict(receipts[0]))
        result = aggregate.aggregate(receipts)
        self.assertTrue(result["duplicates"]["duplicate_evidence"])
        self.assertEqual(result["counted_receipt_count"], len(receipts) - 2)

    def test_duplicate_attempt_index_is_detected(self) -> None:
        receipts = fixtures.validated_demo()
        original = next(receipt for receipt in receipts if receipt["evidence_id"] == "ev-turbo-1")
        clone = dict(original)
        clone["evidence_id"] = "ev-turbo-1-double-logged"
        clone["request_id"] = "req-turbo-1-double-logged"
        receipts.append(clone)
        duplicates = aggregate.find_duplicates(receipts)
        self.assertTrue(duplicates["duplicate_attempt_index"])
        result = aggregate.aggregate(receipts)
        self.assertEqual(result["counted_receipt_count"], len(receipts) - 2)


class AttemptTests(unittest.TestCase):
    def test_retries_cost_attempts_but_not_extra_jobs(self) -> None:
        result = demo_aggregate()
        row = aggregate.index_buckets(result)[
            ("910A", TURBO, "768p", 5.0, 1, WARM_REF_HIT, "throughput")
        ]
        counts = row["counts"]
        # Five primaries + one genuine retry + one unqualified request in the cell.
        self.assertEqual(counts["logical_requests"], 6)
        self.assertEqual(counts["qualified_jobs"], 5)
        self.assertEqual(counts["attempts"], 7)
        self.assertEqual(counts["retries"], 1)
        self.assertEqual(counts["duplicate_posts"], 0)  # duplicate POST row was dropped
        self.assertAlmostEqual(row["attempts"]["attempts_per_job"], 7 / 6)
        self.assertGreater(
            row["throughput"]["attempts_per_hour"], row["throughput"]["qualified_per_hour"]
        )

    def test_duplicate_post_is_not_an_extra_attempt_in_the_bucket(self) -> None:
        receipts = fixtures.validated_demo()
        duplicate_posts = [r for r in receipts if r["attempt"]["kind"] == "duplicate_post"]
        self.assertEqual(len(duplicate_posts), 1)
        self.assertEqual(duplicate_posts[0]["attempt"]["retry_of_evidence_id"], "ev-turbo-0")


class BucketTests(unittest.TestCase):
    def setUp(self) -> None:
        self.result = demo_aggregate()
        self.index = aggregate.index_buckets(self.result)

    def _row(self, variant: str, resolution: str, seconds: float, concurrency: int, warm: str) -> dict:
        return self.index[("910A", variant, resolution, seconds, concurrency, warm, "throughput")]

    def test_cold_and_warm_states_are_separate_buckets(self) -> None:
        warm = self._row(BASELINE, "768p", 5.0, 1, WARM_REF_HIT)
        cold = self._row(BASELINE, "768p", 5.0, 1, COLD)
        self.assertTrue(warm["steady_state"])
        self.assertFalse(cold["steady_state"])
        self.assertIn("cold run is diagnostic", cold["blocked_reason"])

    def test_warm_uncached_and_warm_ref_hit_are_distinct(self) -> None:
        ref_hit = self._row(BASELINE, "768p", 5.0, 1, WARM_REF_HIT)
        uncached = self._row(BASELINE, "480p", 5.0, 1, WARM_UNCACHED)
        self.assertNotEqual(ref_hit["warm_state"], uncached["warm_state"])
        self.assertTrue(uncached["warm_state_known"])

    def test_legacy_cached_is_unknown_and_blocked(self) -> None:
        legacy = self._row(BASELINE, "480p", 5.0, 1, LEGACY)
        self.assertFalse(legacy["warm_state_known"])
        self.assertIsNone(legacy["steady_state"])
        self.assertIn("warm_state_ambiguous", legacy["blocked_reason"])
        self.assertTrue(any("legacy warm_state='cached'" in warning for warning in self.result["warnings"]))

    def test_synthetic_buckets_are_descriptive_but_ineligible(self) -> None:
        row = self._row(TURBO, "768p", 5.0, 1, WARM_REF_HIT)
        self.assertEqual(row["evidence_class"], "synthetic")
        self.assertFalse(row["provenance_eligible"])
        self.assertTrue(any("non-live evidence present" in warning for warning in self.result["warnings"]))

    def test_failed_and_unqualified_are_never_counted(self) -> None:
        totals = sum(row["counts"]["counted_for_throughput"] for row in self.result["buckets"])
        # 768p ref-hit baseline5 + turbo5+retry1 + C4 turbo5 + pika2, cold1+1,
        # legacy cached 5+5, warm_uncached 5+5.
        self.assertEqual(totals, 5 + 6 + 5 + 2 + 2 + 10 + 10)
        self.assertTrue(any(row["counts"]["failed"] for row in self.result["buckets"]))
        self.assertTrue(any(row["counts"]["unqualified"] for row in self.result["buckets"]))

    def test_concurrency_is_demonstrated_only_from_overlap(self) -> None:
        turbo_c4 = self._row(TURBO, "768p", 5.0, 4, WARM_REF_HIT)
        self.assertEqual(turbo_c4["throughput"]["observed_max_overlap"], 5)
        self.assertTrue(turbo_c4["throughput"]["concurrency_demonstrated"])

    def test_queued_serial_requests_are_blocked_not_counted_as_concurrency(self) -> None:
        pika = self._row("minimax-h3-pika-fl2va-6", "768p", 5.0, 4, WARM_REF_HIT)
        self.assertEqual(pika["throughput"]["observed_max_overlap"], 1)
        self.assertIn("queued/serialized", pika["blocked_reason"])

    def test_qualified_per_card_hour_uses_logical_jobs(self) -> None:
        turbo = self._row(TURBO, "768p", 5.0, 1, WARM_REF_HIT)
        throughput = turbo["throughput"]
        window_h = throughput["window_s"] / 3600.0
        self.assertAlmostEqual(throughput["qualified_per_hour"], 5 / window_h)
        self.assertAlmostEqual(throughput["qualified_per_card_hour"], 5 / (window_h * 8))

    def test_declared_window_overrides_observed_span(self) -> None:
        receipts = fixtures.validated_demo()
        declared = aggregate.aggregate(receipts, window_s=3600.0)
        row = aggregate.index_buckets(declared)[
            ("910A", BASELINE, "768p", 5.0, 1, WARM_REF_HIT, "throughput")
        ]
        self.assertEqual(row["throughput"]["declared_window_s"], 3600.0)
        self.assertAlmostEqual(row["throughput"]["qualified_per_hour"], 5.0)

    def test_table_shows_provenance_class(self) -> None:
        table = aggregate.format_table(self.result)
        self.assertIn("prov", table)
        self.assertIn("synthetic", table)
        self.assertIn("q/card-h", table)


class PairingTests(unittest.TestCase):
    def test_synthetic_buckets_cannot_be_paired(self) -> None:
        with self.assertRaisesRegex(aggregate.AggregateError, "not live"):
            aggregate.pair_rows(
                demo_aggregate(),
                baseline_variant=BASELINE,
                candidate_variant=TURBO,
                resolution="768p",
                requested_seconds=5.0,
                concurrency=1,
            )

    def test_default_pairing_uses_warm_ref_hit_for_live_receipts(self) -> None:
        paired = aggregate.pair_rows(
            live_result(),
            baseline_variant=BASELINE,
            candidate_variant=TURBO,
            resolution="768p",
            requested_seconds=5.0,
            concurrency=1,
        )
        self.assertTrue(paired["baseline"]["provenance_eligible"])
        self.assertEqual(paired["baseline"]["description"]["warm_state"], WARM_REF_HIT)

    def test_warm_uncached_can_be_paired_explicitly(self) -> None:
        paired = aggregate.pair_rows(
            live_result(resolution="480p", warm=WARM_UNCACHED),
            baseline_variant=BASELINE,
            candidate_variant=TURBO,
            resolution="480p",
            requested_seconds=5.0,
            concurrency=1,
            warm_state=WARM_UNCACHED,
        )
        self.assertEqual(paired["candidate"]["description"]["warm_state"], WARM_UNCACHED)

    def test_legacy_cached_cannot_be_paired(self) -> None:
        with self.assertRaisesRegex(aggregate.AggregateError, "explicit warm state"):
            aggregate.pair_rows(
                live_result(resolution="480p", warm=LEGACY),
                baseline_variant=BASELINE,
                candidate_variant=TURBO,
                resolution="480p",
                requested_seconds=5.0,
                concurrency=1,
                warm_state=LEGACY,
            )


if __name__ == "__main__":
    unittest.main()