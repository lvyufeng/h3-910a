"""Gate tests: verdicts must be PASS / FAIL / INSUFFICIENT_EVIDENCE / CONFOUNDED / INELIGIBLE.

Gate arithmetic is exercised with *contract-stub live receipts* from
``fixtures.contract_live_receipt`` (complete provenance chain, clearly labelled
hashes). Synthetic demo fixtures are used wherever the expected outcome is
INELIGIBLE.
"""

from __future__ import annotations

import copy
import unittest

from tests.video_variants import aggregate, fixtures, gates, schema

BASELINE = "minimax-h3-original"
TURBO = "minimax-h3-turbo-fl2va-8-v12"
WARM_REF_HIT = schema.WARM_STATE_WARM_REF_HIT
LEGACY = schema.WARM_STATE_LEGACY_CACHED
SIZES = {"480p": (832, 480), "768p": (1344, 768)}


def live_receipts(
    *,
    resolution: str = "768p",
    seconds: float = 5.0,
    concurrency: int = 1,
    warm: str = WARM_REF_HIT,
    samples: int = 5,
    overlap: bool = False,
) -> list[dict]:
    width, height = SIZES[resolution]
    receipts = []
    for variant in (BASELINE, TURBO):
        kind = "distilled_lora" if variant == TURBO else "baseline"
        service = 45.0 if variant == TURBO else 180.0
        steps = 8 if variant == TURBO else 49
        for index in range(samples):
            tag = f"{variant[-3:]}-{resolution}-{seconds:g}-C{concurrency}-{warm}-{index}"
            receipts.append(
                fixtures.contract_live_receipt(
                    evidence_id=f"ev-live-{tag}",
                    request_id=f"req-live-{tag}",
                    variant=variant,
                    variant_kind=kind,
                    resolution=resolution,
                    width=width,
                    height=height,
                    requested_seconds=seconds,
                    concurrency=concurrency,
                    warm_state=warm,
                    submitted_offset_s=0.0 if overlap else 1000.0 * index,
                    service_s=service,
                    steps=steps,
                )
            )
    return [schema.validate_receipt(receipt) for receipt in receipts]


def live_result(**kwargs) -> tuple[list[dict], dict]:
    receipts = live_receipts(**kwargs)
    return receipts, aggregate.aggregate(receipts)


def live_row(variant: str, resolution: str, seconds: float, concurrency: int, warm: str) -> dict:
    _, result = live_result(
        resolution=resolution, seconds=seconds, concurrency=concurrency, warm=warm,
        overlap=concurrency > 1,
    )
    return aggregate.index_buckets(result)[
        ("910A", variant, resolution, float(seconds), concurrency, warm, "throughput")
    ]


def paired_items(count: int = 20, *, baseline: float = 70.0, candidate: float = 69.6) -> list[dict]:
    return [{"vbench_total": {"baseline": baseline, "candidate": candidate}} for _ in range(count)]


def mixed_items() -> list[dict]:
    """Ten clear regressions and ten gains: the CI straddles the margin."""
    items = [{"vbench_total": {"baseline": 70.0, "candidate": 65.0}} for _ in range(10)]
    items += [{"vbench_total": {"baseline": 70.0, "candidate": 72.0}} for _ in range(10)]
    return items


class QualityGateTests(unittest.TestCase):
    def test_ci_inside_margin_passes(self) -> None:
        verdict = gates.quality_gate(
            paired_items(), metric="vbench_total", direction="higher_better", tolerance=1.0
        )
        self.assertEqual(verdict["verdict"], gates.PASS)
        self.assertEqual(verdict["decision"], "noninferior")
        self.assertIsNotNone(verdict["ci95"][0])
        self.assertIsNotNone(verdict["ci95"][1])

    def test_ci_entirely_below_margin_fails(self) -> None:
        verdict = gates.quality_gate(
            paired_items(baseline=70.0, candidate=60.0),
            metric="vbench_total",
            direction="higher_better",
            tolerance=1.0,
        )
        self.assertEqual(verdict["verdict"], gates.FAIL)
        self.assertEqual(verdict["decision"], "inferior")
        self.assertTrue(any("below tolerance margin" in reason for reason in verdict["reasons"]))

    def test_ci_crossing_margin_is_insufficient_not_pass(self) -> None:
        verdict = gates.quality_gate(
            mixed_items(), metric="vbench_total", direction="higher_better", tolerance=1.0
        )
        self.assertEqual(verdict["verdict"], gates.INSUFFICIENT)
        self.assertEqual(verdict["decision"], "undecided")
        self.assertLess(verdict["ci95"][0], -1.0)
        self.assertGreaterEqual(verdict["ci95"][1], -1.0)

    def test_min_items_is_floored_at_two(self) -> None:
        verdict = gates.quality_gate(
            paired_items(count=1),
            metric="vbench_total",
            direction="higher_better",
            tolerance=1.0,
            min_items=1,
        )
        self.assertEqual(verdict["effective_min_items"], 2)
        self.assertEqual(verdict["verdict"], gates.INSUFFICIENT)
        self.assertIsNone(verdict["ci95"][0])

    def test_two_finite_pairs_produce_a_real_interval(self) -> None:
        verdict = gates.quality_gate(
            paired_items(count=2), metric="vbench_total", direction="higher_better", tolerance=1.0, min_items=1
        )
        self.assertNotEqual(verdict["verdict"], gates.INSUFFICIENT)
        self.assertIsNotNone(verdict["ci95"][0])

    def test_non_finite_pairs_are_excluded_and_counted(self) -> None:
        items = paired_items(count=20)
        items[0] = {"vbench_total": {"baseline": float("nan"), "candidate": 70.0}}
        verdict = gates.quality_gate(
            items, metric="vbench_total", direction="higher_better", tolerance=1.0, min_items=20
        )
        self.assertEqual(verdict["invalid_pairs"], 1)
        self.assertEqual(verdict["n"], 19)
        self.assertEqual(verdict["verdict"], gates.INSUFFICIENT)

    def test_malformed_bounds_raise_instead_of_passing(self) -> None:
        for bad_tolerance in (float("nan"), float("inf"), -0.5):
            with self.assertRaises(gates.GateSpecError):
                gates.quality_gate(
                    paired_items(), metric="vbench_total", direction="higher_better", tolerance=bad_tolerance
                )
        for bad_alpha in (0.0, 1.0, float("nan")):
            with self.assertRaises(gates.GateSpecError):
                gates.quality_gate(
                    paired_items(),
                    metric="vbench_total",
                    direction="higher_better",
                    tolerance=1.0,
                    alpha=bad_alpha,
                )


class ProvenanceGateTests(unittest.TestCase):
    def test_synthetic_bucket_is_ineligible(self) -> None:
        result = aggregate.aggregate(fixtures.validated_demo())
        row = aggregate.index_buckets(result)[
            ("910A", TURBO, "768p", 5.0, 1, WARM_REF_HIT, "throughput")
        ]
        self.assertEqual(row["evidence_class"], "synthetic")
        verdict = gates.throughput_gate(row, min_qualified_per_card_hour=0.0)
        self.assertEqual(verdict["verdict"], gates.INELIGIBLE)
        self.assertIn("non-live evidence", verdict["reason"])

    def test_synthetic_concurrency_cannot_pass(self) -> None:
        result = aggregate.aggregate(fixtures.validated_demo())
        row = aggregate.index_buckets(result)[
            ("910A", TURBO, "768p", 5.0, 4, WARM_REF_HIT, "throughput")
        ]
        verdict = gates.concurrency_gate(row)
        self.assertEqual(verdict["verdict"], gates.INELIGIBLE)

    def test_live_bucket_is_eligible(self) -> None:
        row = live_row(TURBO, "768p", 5.0, 1, WARM_REF_HIT)
        self.assertTrue(row["provenance_eligible"])
        self.assertEqual(row["evidence_class"], "live")
        verdict = gates.throughput_gate(row, min_qualified_per_card_hour=0.0)
        self.assertEqual(verdict["verdict"], gates.PASS)


class ThroughputAndConcurrencyGateTests(unittest.TestCase):
    def test_throughput_gate_passes_with_zero_bound(self) -> None:
        verdict = gates.throughput_gate(
            live_row(TURBO, "768p", 5.0, 1, WARM_REF_HIT), min_qualified_per_card_hour=0.0
        )
        self.assertEqual(verdict["verdict"], gates.PASS)

    def test_throughput_gate_fails_with_impossible_bound(self) -> None:
        verdict = gates.throughput_gate(
            live_row(TURBO, "768p", 5.0, 1, WARM_REF_HIT), min_qualified_per_card_hour=1e9
        )
        self.assertEqual(verdict["verdict"], gates.FAIL)

    def test_p95_gate_is_insufficient_until_roadmap_sample_floor(self) -> None:
        verdict = gates.throughput_gate(
            live_row(TURBO, "768p", 5.0, 1, WARM_REF_HIT),
            min_qualified_per_card_hour=0.0,
            max_p95_latency_s=1000.0,
        )
        self.assertEqual(verdict["verdict"], gates.INSUFFICIENT)
        self.assertIn("p95", verdict["reason"])

    def test_legacy_cached_bucket_is_not_gate_eligible(self) -> None:
        verdict = gates.throughput_gate(
            live_row(TURBO, "480p", 5.0, 1, LEGACY), min_qualified_per_card_hour=0.0
        )
        self.assertEqual(verdict["verdict"], gates.INSUFFICIENT)
        self.assertIn("warm_state_ambiguous", verdict["reason"])

    def test_concurrency_gate_passes_on_real_overlap(self) -> None:
        verdict = gates.concurrency_gate(live_row(TURBO, "768p", 5.0, 4, WARM_REF_HIT))
        self.assertEqual(verdict["verdict"], gates.PASS)
        self.assertEqual(verdict["observed_max_overlap"], 5)

    def test_concurrency_gate_refuses_serialized_claim(self) -> None:
        _, result = live_result(resolution="768p", concurrency=4, warm=WARM_REF_HIT, overlap=False)
        row = aggregate.index_buckets(result)[
            ("910A", TURBO, "768p", 5.0, 4, WARM_REF_HIT, "throughput")
        ]
        self.assertEqual(row["throughput"]["observed_max_overlap"], 1)
        verdict = gates.concurrency_gate(row)
        self.assertEqual(verdict["verdict"], gates.INSUFFICIENT)
        self.assertIn("queued", verdict["reason"])


class SpeedupAndSuiteTests(unittest.TestCase):
    def _paired(self) -> dict:
        _, result = live_result()
        return aggregate.pair_rows(
            result,
            baseline_variant=BASELINE,
            candidate_variant=TURBO,
            resolution="768p",
            requested_seconds=5.0,
            concurrency=1,
        )

    def test_speedup_uses_paired_warm_buckets(self) -> None:
        verdict = gates.speedup_gate(self._paired(), metric="latency_s.p50", min_speedup=2.0)
        self.assertEqual(verdict["verdict"], gates.PASS)
        self.assertGreater(verdict["speedup"], 3.0)

    def test_speedup_fails_against_unrealistic_bound(self) -> None:
        verdict = gates.speedup_gate(self._paired(), metric="latency_s.p50", min_speedup=100.0)
        self.assertEqual(verdict["verdict"], gates.FAIL)

    def _spec(self, **cell_overrides) -> dict:
        cell = {"resolution": "768p", "requested_seconds": 5, "concurrency": 1,
                "warm_state": WARM_REF_HIT}
        cell.update(cell_overrides)
        return {
            "baseline_variant": BASELINE,
            "candidates": [TURBO],
            "cells": [cell],
            "throughput": {"min_qualified_per_card_hour": 0.0},
            "speedup": {"metric": "latency_s.p50", "min_speedup": 2.0},
            "quality": {
                "metric": "vbench_total",
                "direction": "higher_better",
                "tolerance": 1.0,
                "min_items": 20,
                "items": paired_items(),
            },
        }

    def test_suite_promotes_only_when_all_gates_pass(self) -> None:
        receipts, result = live_result()
        evaluation = gates.evaluate_suite(result, receipts, self._spec())
        self.assertTrue(evaluation["promote"], evaluation["promotion_blockers"])
        self.assertTrue(evaluation["provenance"]["live"])
        self.assertTrue(all(item["verdict"] == gates.PASS for item in evaluation["results"]))

    def test_synthetic_receipts_can_never_promote(self) -> None:
        receipts = fixtures.validated_demo()
        result = aggregate.aggregate(receipts)
        evaluation = gates.evaluate_suite(result, receipts, self._spec())
        self.assertFalse(evaluation["promote"])
        self.assertEqual(evaluation["provenance"]["evidence_classes"], ["synthetic"])
        self.assertEqual(evaluation["results"][0]["verdict"], gates.INELIGIBLE)

    def test_quality_regression_blocks_promotion(self) -> None:
        receipts, result = live_result()
        spec = self._spec()
        spec["quality"]["items"] = paired_items(baseline=70.0, candidate=60.0)
        evaluation = gates.evaluate_suite(result, receipts, spec)
        self.assertFalse(evaluation["promote"])
        self.assertTrue(any("quality" in blocker for blocker in evaluation["promotion_blockers"]))

    def test_legacy_cached_cell_is_insufficient(self) -> None:
        receipts, result = live_result(resolution="480p", warm=LEGACY)
        spec = self._spec(resolution="480p", warm_state=LEGACY)
        evaluation = gates.evaluate_suite(result, receipts, spec)
        self.assertFalse(evaluation["promote"])
        self.assertEqual(evaluation["results"][0]["verdict"], gates.INSUFFICIENT)

    def test_input_mismatch_confounds_the_suite(self) -> None:
        receipts, _ = live_result()
        tampered = []
        for receipt in receipts:
            if receipt["variant"]["id"] == TURBO:
                changed = copy.deepcopy(receipt)
                changed["input_fingerprint"]["prompt_sha256"] = schema.sha256_hex("different prompt")
                tampered.append(schema.validate_receipt(changed))
            else:
                tampered.append(receipt)
        result = aggregate.aggregate(tampered)
        evaluation = gates.evaluate_suite(result, tampered, self._spec())
        self.assertFalse(evaluation["input_identity"]["consistent"])
        self.assertFalse(evaluation["promote"])


if __name__ == "__main__":
    unittest.main()