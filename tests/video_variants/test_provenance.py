"""Provenance-bridge tests: synthetic/replay receipts can never pass as live.

The bridging contract added for prospective device receipts:

* ``provenance.source`` is mandatory to be *anything* other than unknown; only
  ``live`` can back a PASS or a live-vs-live comparison.
* live receipts must carry a complete chain: claimed host source + lease,
  fully-resident device residency, verified no-CPU-offload proof with evidence
  hash, and a provenance attestation hash.
* ``attempt`` distinguishes primary runs from retries and duplicate POSTs; a
  logical request counts as one job at most.
* fixtures/demo media hashes are contract stubs: they are classified synthetic
  and remain descriptive no matter how complete the surrounding numbers look.
"""

from __future__ import annotations

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

from tests.video_variants import aggregate, fixtures, gates, provenance, schema

BASELINE = "minimax-h3-original"
TURBO = "minimax-h3-turbo-fl2va-8-v12"


def _raw_contract_live(**overrides) -> dict:
    receipt = fixtures.contract_live_receipt(
        evidence_id="ev-live-1",
        request_id="req-live-1",
        variant=BASELINE,
        **overrides,
    )
    receipt["provenance"]["attestation_sha256"] = schema.sha256_hex("contract-attestation")
    receipt["runtime"]["no_cpu_offload"]["evidence_sha256"] = schema.sha256_hex("contract-no-offload")
    return receipt


def _minimal_spec() -> dict:
    return {
        "baseline_variant": BASELINE,
        "candidates": [TURBO],
        "cells": [{"resolution": "768p", "requested_seconds": 5, "concurrency": 1,
                   "warm_state": schema.WARM_STATE_WARM_REF_HIT}],
        "throughput": {"min_qualified_per_card_hour": 0.0},
    }


class ClassificationTests(unittest.TestCase):
    def test_demo_fixture_is_synthetic(self) -> None:
        receipt = schema.validate_receipt(fixtures.demo_receipts()[0])
        self.assertEqual(receipt["provenance"]["source"], "synthetic")
        self.assertEqual(schema.evidence_class(receipt), "synthetic")

    def test_absent_provenance_is_unknown(self) -> None:
        raw = fixtures.demo_receipts()[0]
        raw.pop("provenance")
        receipt = schema.validate_receipt(raw)
        self.assertEqual(receipt["provenance"]["source"], "unknown")
        self.assertEqual(schema.evidence_class(receipt), "unknown")

    def test_replay_is_replay(self) -> None:
        raw = _raw_contract_live()
        raw["provenance"]["source"] = "replay"
        receipt = schema.validate_receipt(raw)
        self.assertEqual(schema.evidence_class(receipt), "replay")

    def test_complete_contract_chain_is_live(self) -> None:
        receipt = schema.validate_receipt(_raw_contract_live())
        self.assertEqual(schema.evidence_class(receipt), "live")

    def test_defensive_classifier_downgrades_broken_chain(self) -> None:
        receipt = schema.validate_receipt(_raw_contract_live())
        broken = copy.deepcopy(receipt)
        broken["runtime"]["device_residency"]["mode"] = "cpu_offload"
        self.assertEqual(schema.evidence_class(broken), "unknown")

    def test_invalid_source_is_rejected(self) -> None:
        raw = fixtures.demo_receipts()[0]
        raw["provenance"]["source"] = "trust_me"
        with self.assertRaisesRegex(schema.ReceiptError, "provenance.source must be one of"):
            schema.validate_receipt(raw)


class LiveProofRequirementTests(unittest.TestCase):
    def _assert_live_rejected(self, raw: dict, needle: str) -> None:
        with self.assertRaisesRegex(schema.ReceiptError, needle):
            schema.validate_receipt(raw)

    def test_missing_host_source_is_rejected(self) -> None:
        raw = _raw_contract_live()
        raw["runtime"]["host_source"] = None
        self._assert_live_rejected(raw, "runtime.host_source")

    def test_unknown_host_source_is_rejected(self) -> None:
        raw = _raw_contract_live()
        raw["runtime"]["host_source"] = "somebody_elses_node"
        self._assert_live_rejected(raw, "host_source must be one of")

    def test_missing_lease_is_rejected(self) -> None:
        raw = _raw_contract_live()
        raw["runtime"]["lease_id"] = None
        self._assert_live_rejected(raw, "runtime.lease_id")

    def test_missing_residency_is_rejected(self) -> None:
        raw = _raw_contract_live()
        raw["runtime"]["device_residency"] = None
        self._assert_live_rejected(raw, "runtime.device_residency.mode")

    def test_cpu_offload_live_receipt_is_rejected(self) -> None:
        raw = _raw_contract_live()
        raw["runtime"]["device_residency"]["mode"] = "cpu_offload"
        self._assert_live_rejected(raw, "fully-resident")

    def test_unverified_no_offload_is_rejected(self) -> None:
        raw = _raw_contract_live()
        raw["runtime"]["no_cpu_offload"]["verified"] = False
        self._assert_live_rejected(raw, "no_cpu_offload.verified")

    def test_no_offload_without_evidence_hash_is_rejected(self) -> None:
        raw = _raw_contract_live()
        raw["runtime"]["no_cpu_offload"]["evidence_sha256"] = None
        self._assert_live_rejected(raw, "no_cpu_offload.evidence_sha256")

    def test_no_offload_with_bad_method_is_rejected(self) -> None:
        raw = _raw_contract_live()
        raw["runtime"]["no_cpu_offload"]["method"] = "because_i_said_so"
        self._assert_live_rejected(raw, "no_cpu_offload.method must be one of")

    def test_missing_attestation_is_rejected(self) -> None:
        raw = _raw_contract_live()
        raw["provenance"]["attestation_sha256"] = None
        self._assert_live_rejected(raw, "provenance.attestation_sha256")


class AttemptValidationTests(unittest.TestCase):
    def _attempt_receipt(self, attempt: dict) -> dict:
        raw = fixtures.make_receipt(
            evidence_id="ev-attempt-1",
            request_id="req-attempt-1",
            variant=BASELINE,
        )
        raw["attempt"] = attempt
        return raw

    def test_retry_requires_index_and_reference(self) -> None:
        with self.assertRaisesRegex(schema.ReceiptError, "retry attempt must have attempt.index >= 2"):
            schema.validate_receipt(self._attempt_receipt({"index": 1, "kind": "retry", "retry_of_evidence_id": "ev-x"}))
        with self.assertRaisesRegex(schema.ReceiptError, "retry attempt requires attempt.retry_of_evidence_id"):
            schema.validate_receipt(self._attempt_receipt({"index": 2, "kind": "retry"}))

    def test_primary_cannot_look_like_a_retry(self) -> None:
        with self.assertRaisesRegex(schema.ReceiptError, "primary attempt must have attempt.index == 1"):
            schema.validate_receipt(self._attempt_receipt({"index": 2, "kind": "primary"}))
        with self.assertRaisesRegex(schema.ReceiptError, "must not set attempt.retry_of_evidence_id"):
            schema.validate_receipt(
                self._attempt_receipt({"index": 1, "kind": "primary", "retry_of_evidence_id": "ev-x"})
            )

    def test_retry_cannot_reference_itself(self) -> None:
        with self.assertRaisesRegex(schema.ReceiptError, "must not reference the receipt itself"):
            schema.validate_receipt(
                self._attempt_receipt(
                    {"index": 2, "kind": "retry", "retry_of_evidence_id": "ev-attempt-1"}
                )
            )

    def test_unknown_attempt_kind_is_rejected(self) -> None:
        with self.assertRaisesRegex(schema.ReceiptError, "attempt.kind must be one of"):
            schema.validate_receipt(self._attempt_receipt({"index": 1, "kind": "maybe"}))

    def test_valid_retry_keeps_logical_grouping(self) -> None:
        receipt = schema.validate_receipt(
            self._attempt_receipt(
                {
                    "index": 2,
                    "kind": "retry",
                    "logical_id": "logical-42",
                    "retry_of_evidence_id": "ev-primary-42",
                    "reason": "client timeout",
                }
            )
        )
        self.assertEqual(schema.logical_request_id(receipt), "logical-42")
        self.assertEqual(schema.attempt_kind(receipt), "retry")


class NonLiveCannotPassTests(unittest.TestCase):
    def test_synthetic_suite_is_hard_blocked(self) -> None:
        receipts = fixtures.validated_demo()
        result = aggregate.aggregate(receipts)
        evaluation = gates.evaluate_suite(result, receipts, _minimal_spec())
        self.assertFalse(evaluation["promote"])
        self.assertEqual(evaluation["provenance"]["evidence_classes"], ["synthetic"])
        self.assertEqual(
            {item["verdict"] for item in evaluation["results"]}, {gates.INELIGIBLE}
        )
        self.assertIn("synthetic fixtures/replays cannot back E2E acceptance",
                      str(evaluation["results"][0]["failing_gates"]))

    def test_replay_suite_is_hard_blocked(self) -> None:
        raw = fixtures.demo_receipts()[:2]
        for index, receipt in enumerate(raw):
            receipt["provenance"]["source"] = "replay"
            receipt["evidence_id"] = f"ev-replay-{index}"
            receipt["request_id"] = f"req-replay-{index}"
        receipts = [schema.validate_receipt(receipt) for receipt in raw]
        result = aggregate.aggregate(receipts)
        evaluation = gates.evaluate_suite(result, receipts, _minimal_spec())
        self.assertFalse(evaluation["promote"])
        self.assertEqual(evaluation["provenance"]["evidence_classes"], ["replay"])

    def test_mock_media_hashes_do_not_create_live_evidence(self) -> None:
        # Flipping only the media hash cannot upgrade a synthetic receipt.
        raw = fixtures.demo_receipts()[0]
        raw["media"]["frames_sha256"] = schema.sha256_hex("looks-like-a-real-video")
        receipt = schema.validate_receipt(raw)
        self.assertEqual(schema.evidence_class(receipt), "synthetic")
        self.assertFalse(aggregate.aggregate([receipt])["buckets"][0]["provenance_eligible"])




class LocalArtifactHashingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_sha256_file_matches_hashlib_and_is_streamed(self) -> None:
        payload = b"x" * 100_000
        path = self.dir / "artifact.bin"
        path.write_bytes(payload)
        self.assertEqual(
            provenance.sha256_file(path, chunk_size=1024), hashlib.sha256(payload).hexdigest()
        )

    def test_sha256_file_rejects_missing_and_directories(self) -> None:
        with self.assertRaisesRegex(provenance.ProvenanceError, "not found"):
            provenance.sha256_file(self.dir / "missing.bin")
        with self.assertRaisesRegex(provenance.ProvenanceError, "not a regular file"):
            provenance.sha256_file(self.dir)

    def test_sha256_file_max_bytes_guard(self) -> None:
        path = self.dir / "big.bin"
        path.write_bytes(b"y" * 4096)
        with self.assertRaisesRegex(provenance.ProvenanceError, "max_bytes"):
            provenance.sha256_file(path, max_bytes=1024)

    def test_artifact_manifest_is_deterministic(self) -> None:
        first = self.dir / "a.bin"
        first.write_bytes(b"alpha")
        second = self.dir / "b.bin"
        second.write_bytes(b"beta")
        manifest = provenance.artifact_manifest({"b": second, "a": first})
        self.assertEqual(list(manifest), ["a", "b"])
        self.assertEqual(manifest["a"]["sha256"], hashlib.sha256(b"alpha").hexdigest())
        self.assertIn("path", manifest["a"])
        self.assertEqual(manifest["a"]["bytes"], 5)
        with self.assertRaises(provenance.ProvenanceError):
            provenance.artifact_manifest({})


class NoOffloadProofTests(unittest.TestCase):
    def _proof(self, **overrides):
        values = dict(
            host_source="claimed_owned",
            lease_id="lease-42",
            captured_unix=1_800_000_000.0,
            command="npu-smi info; ps -o rss",
            output_sha256=schema.sha256_hex("probe-output"),
            devices=[
                {
                    "index": index,
                    "total_memory_bytes": 34_359_738_368,
                    "used_memory_bytes": 30_000_000_000,
                    "resident_parameters_bytes": 28_000_000_000,
                }
                for index in range(8)
            ],
            host_rss_bytes=1_000_000_000,
            host_swap_bytes=0,
            observed_offload_bytes=0,
        )
        values.update(overrides)
        return provenance.build_no_offload_proof(**values)

    def test_valid_proof_yields_evidence_hash_and_receipt_block(self) -> None:
        proof = self._proof()
        validation = provenance.validate_no_offload_proof(proof)
        self.assertTrue(validation["valid"], validation["reasons"])
        self.assertEqual(len(validation["evidence_sha256"]), 64)
        block = provenance.proof_for_receipt(proof)
        self.assertTrue(block["verified"])
        self.assertEqual(block["evidence_sha256"], validation["evidence_sha256"])
        self.assertIn("host_source", provenance.canonical_dump(proof))

    def test_host_offload_makes_proof_invalid(self) -> None:
        validation = provenance.validate_no_offload_proof(self._proof(observed_offload_bytes=1024))
        self.assertFalse(validation["valid"])
        self.assertTrue(any("host-side offload" in reason for reason in validation["reasons"]))
        with self.assertRaisesRegex(provenance.ProvenanceError, "invalid no-offload proof"):
            provenance.proof_for_receipt(self._proof(observed_offload_bytes=1024))

    def test_bad_host_source_and_missing_lease_are_invalid(self) -> None:
        for overrides, needle in (
            ({"host_source": "borrowed"}, "host_source"),
            ({"lease_id": ""}, "lease_id"),
            ({"output_sha256": "not-a-sha"}, "output_sha256"),
            ({"captured_unix": float("nan")}, "captured_unix"),
            ({"devices": []}, "devices"),
            ({"host_rss_bytes": -1}, "host.rss_bytes"),
        ):
            validation = provenance.validate_no_offload_proof(self._proof(**overrides))
            self.assertFalse(validation["valid"], overrides)
            self.assertTrue(
                any(needle in reason for reason in validation["reasons"]),
                f"{overrides} -> {validation['reasons']}",
            )

    def test_inconsistent_device_memory_is_invalid(self) -> None:
        devices = [
            {"index": 0, "total_memory_bytes": 10, "used_memory_bytes": 11,
             "resident_parameters_bytes": 1}
        ]
        validation = provenance.validate_no_offload_proof(self._proof(devices=devices))
        self.assertFalse(validation["valid"])
        self.assertTrue(any("exceeds total_memory_bytes" in reason for reason in validation["reasons"]))

    def test_contract_receipt_hash_binds_the_proof_record(self) -> None:
        receipt = schema.validate_receipt(
            fixtures.contract_live_receipt(evidence_id="ev-c", request_id="req-c", variant=BASELINE)
        )
        self.assertEqual(schema.evidence_class(receipt), "live")
        self.assertEqual(
            receipt["runtime"]["no_cpu_offload"]["evidence_sha256"],
            receipt["runtime"]["no_cpu_offload"]["evidence_sha256"].lower(),
        )
        self.assertEqual(len(receipt["provenance"]["attestation_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()