"""Schema validation tests: a receipt that cannot be trusted must be rejected."""

from __future__ import annotations

import copy
import unittest

from tests.video_variants import fixtures, schema


def valid_receipt() -> dict:
    return fixtures.make_receipt(
        evidence_id="ev-1",
        request_id="req-1",
        variant="minimax-h3-original",
        submitted_offset_s=0.0,
        service_s=180.0,
    )


class SchemaValidationTests(unittest.TestCase):
    def test_valid_receipt_is_normalised_with_derived_timings(self) -> None:
        receipt = schema.validate_receipt(valid_receipt())
        self.assertEqual(receipt["schema"], schema.SCHEMA_ID)
        self.assertAlmostEqual(receipt["timing"]["wall_s"], 180.0)
        self.assertAlmostEqual(receipt["timing"]["service_s"], 180.0)
        self.assertAlmostEqual(receipt["timing"]["queue_wait_s"], 0.0)
        self.assertEqual(receipt["media"]["frames_sha256"], receipt["media"]["frames_sha256"].lower())
        self.assertIn("receipt_sha256", receipt)
        self.assertEqual(len(receipt["receipt_sha256"]), 64)

    def test_wrong_schema_is_rejected(self) -> None:
        receipt = valid_receipt()
        receipt["schema"] = "something/else"
        with self.assertRaisesRegex(schema.ReceiptError, "schema must be"):
            schema.validate_receipt(receipt)

    def test_inconsistent_wall_time_is_rejected(self) -> None:
        receipt = valid_receipt()
        receipt["timing"]["wall_s"] = 999.0
        with self.assertRaisesRegex(schema.ReceiptError, "inconsistent with timestamps"):
            schema.validate_receipt(receipt)

    def test_stage_times_may_not_exceed_service_time(self) -> None:
        receipt = valid_receipt()
        receipt["timing"]["stage_s"] = {"dit": 500.0}
        with self.assertRaisesRegex(schema.ReceiptError, "exceeds observed service time"):
            schema.validate_receipt(receipt)

    def test_media_payload_is_forbidden(self) -> None:
        receipt = valid_receipt()
        receipt["media"]["frames"] = [1, 2, 3]
        with self.assertRaisesRegex(schema.ReceiptError, "must not carry payload"):
            schema.validate_receipt(receipt)

    def test_qualified_receipt_may_not_list_failures(self) -> None:
        receipt = valid_receipt()
        receipt["outcome"]["qualification"]["failures"] = ["regression"]
        with self.assertRaisesRegex(schema.ReceiptError, "cannot be true while failures"):
            schema.validate_receipt(receipt)

    def test_completed_unqualified_receipt_must_explain_why(self) -> None:
        receipt = valid_receipt()
        receipt["outcome"]["qualified"] = False
        with self.assertRaisesRegex(schema.ReceiptError, "must explain why"):
            schema.validate_receipt(receipt)

    def test_bad_sha_and_missing_sources_are_rejected(self) -> None:
        receipt = valid_receipt()
        receipt["variant"]["artifact_sha256"] = "not-a-sha"
        receipt["runtime"]["sources_sha256"] = {}
        with self.assertRaises(schema.ReceiptError) as context:
            schema.validate_receipt(receipt)
        message = str(context.exception)
        self.assertIn("64-character hex SHA-256", message)
        self.assertIn("sources_sha256 must be a non-empty object", message)

    def test_unknown_extra_fields_are_preserved_not_interpreted(self) -> None:
        receipt = valid_receipt()
        receipt["operator_note"] = "kept for humans"
        normalised = schema.validate_receipt(receipt)
        self.assertEqual(normalised["operator_note"], "kept for humans")

    def test_warm_states_are_explicit_and_legacy_is_kept_but_marked(self) -> None:
        for state in ("cold", "warm_uncached", "warm_ref_hit", "cached"):
            receipt = valid_receipt()
            receipt["state"]["warm_state"] = state
            normalised = schema.validate_receipt(receipt)
            self.assertEqual(normalised["state"]["warm_state"], state)
        for known in ("warm_uncached", "warm_ref_hit"):
            self.assertTrue(schema.warm_state_known(known))
        for ambiguous in ("cold", "cached", "warm"):
            self.assertFalse(schema.warm_state_known(ambiguous))
        bad = valid_receipt()
        bad["state"]["warm_state"] = "tepid"
        with self.assertRaisesRegex(schema.ReceiptError, "warm_state must be one of"):
            schema.validate_receipt(bad)

    def test_receipt_hash_is_stable_across_revalidation(self) -> None:
        normalised = schema.validate_receipt(valid_receipt())
        renormalised = schema.validate_receipt(normalised)
        self.assertEqual(normalised["receipt_sha256"], renormalised["receipt_sha256"])

    def test_canonical_hash_is_order_independent(self) -> None:
        left = {"b": 1, "a": [1, 2]}
        right = {"a": [1, 2], "b": 1}
        self.assertEqual(schema.canonical_sha256(left), schema.canonical_sha256(right))

    def test_validate_does_not_mutate_input(self) -> None:
        receipt = valid_receipt()
        before = copy.deepcopy(receipt)
        schema.validate_receipt(receipt)
        self.assertEqual(receipt, before)


if __name__ == "__main__":
    unittest.main()