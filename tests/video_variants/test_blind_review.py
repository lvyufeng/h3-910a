"""Blind-review tests: no variant leak, no early reveal, sane statistics."""

from __future__ import annotations

import json
import unittest

from tests.video_variants import blind_review, fixtures

BASELINE = "minimax-h3-original"
TURBO = "minimax-h3-turbo-fl2va-8-v12"


def packet_and_key(seed: int = 7):
    items = fixtures.demo_quality_items()
    return blind_review.make_packet(items, seed=seed)


def score_all(packet, key, *, favour_candidate=True, reviewer="r1"):
    rows = []
    for item in packet["items"]:
        item_key = key["items"][item["item_id"]]
        candidate_arm = next(
            arm for arm in ("A", "B") if item_key[arm]["variant"] == TURBO
        )
        baseline_arm = "A" if candidate_arm == "B" else "B"
        high, low = (5, 2) if favour_candidate else (2, 5)
        rows.append(
            {
                "item_id": item["item_id"],
                "preference": candidate_arm if favour_candidate else baseline_arm,
                "rating_A": high if candidate_arm == "A" else low,
                "rating_B": high if candidate_arm == "B" else low,
                "reviewer": reviewer,
            }
        )
    return rows


class PacketTests(unittest.TestCase):
    def test_packet_contains_no_variant_or_evidence_identifiers(self) -> None:
        packet, key = packet_and_key()
        serialised = json.dumps(packet)
        for variant in (BASELINE, TURBO):
            self.assertNotIn(variant, serialised)
        for item_key in key["items"].values():
            for arm in ("A", "B"):
                self.assertNotIn(item_key[arm]["evidence_id"], serialised)
        self.assertTrue(packet["variants_hidden"])
        self.assertEqual(packet["schema"], blind_review.PACKET_SCHEMA)

    def test_construction_is_deterministic_for_a_seed(self) -> None:
        first_packet, first_key = packet_and_key(seed=11)
        second_packet, second_key = packet_and_key(seed=11)
        self.assertEqual(first_packet, second_packet)
        self.assertEqual(first_key, second_key)

    def test_seed_changes_token_assignment(self) -> None:
        packet_a, _ = packet_and_key(seed=1)
        packet_b, _ = packet_and_key(seed=2)
        self.assertNotEqual(
            [item["tokens"]["A"]["token"] for item in packet_a["items"]],
            [item["tokens"]["A"]["token"] for item in packet_b["items"]],
        )

    def test_packet_requires_two_variants(self) -> None:
        items = fixtures.demo_quality_items()
        single = [item for item in items if item["variant"] == BASELINE]
        with self.assertRaisesRegex(blind_review.BlindReviewError, "exactly two variants"):
            blind_review.make_packet(single, seed=3)

    def test_packet_requires_one_fixed_input(self) -> None:
        items = fixtures.demo_quality_items()
        items[0] = dict(items[0], input_fingerprint="a-different-fixed-input")
        with self.assertRaisesRegex(blind_review.BlindReviewError, "same fixed input fingerprint"):
            blind_review.make_packet(items, seed=3)

    def test_score_sheet_has_no_arm_labels(self) -> None:
        packet, _ = packet_and_key()
        csv = blind_review.render_sheet_csv(packet)
        self.assertIn("token_A,token_B", csv)
        for variant in (BASELINE, TURBO):
            self.assertNotIn(variant, csv)
        self.assertEqual(len(csv.strip().splitlines()), len(packet["items"]) + 1)


class ScoringTests(unittest.TestCase):
    def test_incomplete_sheet_is_refused(self) -> None:
        packet, key = packet_and_key()
        rows = score_all(packet, key)[:-1]
        with self.assertRaisesRegex(blind_review.BlindReviewError, "before every packet item is scored"):
            blind_review.ingest_scores(packet, key, rows)

    def test_partial_reviewer_is_refused(self) -> None:
        packet, key = packet_and_key()
        rows = score_all(packet, key, reviewer="r1")
        rows += score_all(packet, key, reviewer="r2")[:-1]
        with self.assertRaisesRegex(blind_review.BlindReviewError, "did not score every item"):
            blind_review.ingest_scores(packet, key, rows)

    def test_invalid_preference_is_refused(self) -> None:
        packet, key = packet_and_key()
        rows = score_all(packet, key)
        rows[0]["preference"] = "C"
        with self.assertRaisesRegex(blind_review.BlindReviewError, "preference must be one of"):
            blind_review.ingest_scores(packet, key, rows)

    def test_rating_out_of_range_is_refused(self) -> None:
        packet, key = packet_and_key()
        rows = score_all(packet, key)
        rows[0]["rating_A"] = 9
        with self.assertRaisesRegex(blind_review.BlindReviewError, "must be in \\[1, 5\\]"):
            blind_review.ingest_scores(packet, key, rows)

    def test_candidate_win_rate_and_reveal_gating(self) -> None:
        packet, key = packet_and_key()
        rows = score_all(packet, key, favour_candidate=True)
        report = blind_review.ingest_scores(packet, key, rows, seed=5)
        self.assertEqual(report["items"], len(packet["items"]))
        self.assertEqual(report["candidate_variant"], TURBO)
        self.assertEqual(report["baseline_variant"], BASELINE)
        self.assertAlmostEqual(report["candidate_win_rate_decided"], 1.0)
        self.assertIsNone(report["reveal"])
        self.assertIn("reveal_requires", report)

    def test_reveal_only_after_complete_coverage(self) -> None:
        packet, key = packet_and_key()
        rows = score_all(packet, key)
        with self.assertRaises(blind_review.BlindReviewError):
            blind_review.ingest_scores(packet, key, rows[:-1], reveal=True)
        report = blind_review.ingest_scores(packet, key, rows, reveal=True)
        self.assertIsNotNone(report["reveal"])
        self.assertEqual(set(report["reveal"]), {item["item_id"] for item in packet["items"]})

    def test_baseline_favouring_scores_flip_the_win_rate(self) -> None:
        packet, key = packet_and_key()
        rows = score_all(packet, key, favour_candidate=False)
        report = blind_review.ingest_scores(packet, key, rows, seed=5)
        self.assertAlmostEqual(report["candidate_win_rate_decided"], 0.0)

    def test_explicit_baseline_variant_is_honoured(self) -> None:
        packet, key = packet_and_key()
        rows = score_all(packet, key, favour_candidate=True)
        report = blind_review.ingest_scores(packet, key, rows, baseline_variant=TURBO)
        self.assertEqual(report["baseline_variant"], TURBO)
        self.assertEqual(report["candidate_variant"], BASELINE)
        self.assertAlmostEqual(report["candidate_win_rate_decided"], 0.0)

    def test_agreement_requires_two_reviewers_and_variation(self) -> None:
        packet, key = packet_and_key()
        rows = score_all(packet, key, reviewer="r1")
        single = blind_review.ingest_scores(packet, key, rows)
        self.assertIsNone(single["krippendorff_alpha_ordinal"])
        self.assertFalse(single["agreement_available"])

        rows += score_all(packet, key, reviewer="r2", favour_candidate=True)
        two = blind_review.ingest_scores(packet, key, rows)
        self.assertIsNotNone(two["krippendorff_alpha_ordinal"])

    def test_alpha_is_one_for_identical_ordinal_ratings(self) -> None:
        units = [[1.0, 1.0], [3.0, 3.0], [5.0, 5.0]]
        self.assertAlmostEqual(blind_review.krippendorff_alpha_ordinal(units), 1.0)

    def test_alpha_is_none_without_variation(self) -> None:
        self.assertIsNone(blind_review.krippendorff_alpha_ordinal([[4.0, 4.0], [4.0, 4.0]]))


if __name__ == "__main__":
    unittest.main()