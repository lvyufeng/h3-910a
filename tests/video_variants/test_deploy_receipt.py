"""Strict first-local complete A/V deploy receipt tests.

Covers the declared-unsigned trust contract: a deploy receipt can be acceptable
as a *complete, consistent local deploy record* while never becoming E2E
evidence. All fixtures are contract stubs (no real media/weights are present).
"""

from __future__ import annotations

import copy
import json
import unittest

from tests.video_variants import deploy_receipt, fixtures

AUDIO_SAMPLES = round((124 / 24.0) * 44100)


def stub(**overrides) -> dict:
    return fixtures.contract_deploy_receipt(**overrides)


def with_mutation(**mutations) -> dict:
    """Deep-copied stub; nested mutations are applied by dotted path."""
    receipt = copy.deepcopy(stub())
    for dotted, value in mutations.items():
        target = receipt
        parts = dotted.split(".")
        for part in parts[:-1]:
            target = target[int(part)] if isinstance(target, list) else target[part]
        last = int(parts[-1]) if isinstance(target, list) else parts[-1]
        target[last] = value
    return receipt


class StructuralValidationTests(unittest.TestCase):
    def test_contract_fixture_is_acceptable_but_never_e2e(self) -> None:
        result = deploy_receipt.check_deploy_receipt(stub())
        self.assertTrue(result["acceptable"], result["blockers"])
        self.assertEqual(result["trust"]["level"], deploy_receipt.TRUST_LEVEL)
        self.assertEqual(result["trust"]["scope"], "host_only")
        self.assertFalse(result["trust"]["signed"])
        self.assertFalse(result["trust"]["independent_verification"])
        self.assertFalse(result["trust"]["e2e_promotable"])
        self.assertIn("declared unsigned", result["note"])

    def test_receipt_hash_is_deterministic_and_stable(self) -> None:
        self.assertEqual(stub()["receipt_sha256"], stub()["receipt_sha256"])
        normalised = deploy_receipt.validate_deploy_receipt(stub())
        renormalised = deploy_receipt.validate_deploy_receipt(normalised)
        self.assertEqual(normalised["receipt_sha256"], renormalised["receipt_sha256"])

    def test_wrong_schema_is_rejected(self) -> None:
        receipt = stub()
        receipt["schema"] = "something/else"
        with self.assertRaisesRegex(deploy_receipt.DeployReceiptError, "schema must be"):
            deploy_receipt.validate_deploy_receipt(receipt)

    def test_expected_duration_must_match_rate_and_frames(self) -> None:
        receipt = stub()
        receipt["expected"]["audio"]["duration_s"] = 4.0
        with self.assertRaisesRegex(deploy_receipt.DeployReceiptError, "expected.audio duration inconsistent"):
            deploy_receipt.validate_deploy_receipt(receipt)
        receipt = stub()
        receipt["expected"]["video"]["duration_s"] = 4.0
        with self.assertRaisesRegex(deploy_receipt.DeployReceiptError, "expected.video duration inconsistent"):
            deploy_receipt.validate_deploy_receipt(receipt)

    def test_expected_task_and_outputs_are_strict(self) -> None:
        receipt = stub()
        receipt["expected"]["task"] = "TXT2IMG"
        with self.assertRaisesRegex(deploy_receipt.DeployReceiptError, "expected.task must be one of"):
            deploy_receipt.validate_deploy_receipt(receipt)
        receipt = stub()
        receipt["expected"]["outputs"] = ["video"]
        with self.assertRaisesRegex(deploy_receipt.DeployReceiptError, "complete A/V set"):
            deploy_receipt.validate_deploy_receipt(receipt)

    def test_duplicate_output_hash_is_rejected(self) -> None:
        receipt = stub()
        receipt["outputs"][1]["sha256"] = receipt["outputs"][0]["sha256"]
        with self.assertRaisesRegex(deploy_receipt.DeployReceiptError, "must be unique"):
            deploy_receipt.validate_deploy_receipt(receipt)

    def test_probe_duration_must_match_its_own_fields(self) -> None:
        receipt = stub()
        receipt["outputs"][0]["probe"]["duration_s"] = 4.0
        with self.assertRaisesRegex(deploy_receipt.DeployReceiptError, "probe duration inconsistent"):
            deploy_receipt.validate_deploy_receipt(receipt)

    def test_trust_claims_must_be_unsigned_and_declared(self) -> None:
        for path, value, needle in (
            ("trust.signed", True, "trust.signed=true"),
            ("trust.independent_verification", True, "must not claim independence"),
            ("verification.scope", "signed", "scope must be 'host_only'"),
            ("trust.declared", False, "trust.declared must be true"),
        ):
            receipt = with_mutation(**{path: value})
            with self.assertRaisesRegex(deploy_receipt.DeployReceiptError, needle):
                deploy_receipt.validate_deploy_receipt(receipt)

    def test_live_chain_is_mandatory(self) -> None:
        for path, value, needle in (
            ("host.host_source", "borrowed", "host_source"),
            ("host.lease_id", None, "lease_id"),
            ("host.device_residency.mode", "cpu_offload", "fully_resident"),
            ("host.no_cpu_offload.verified", False, "no_cpu_offload.verified"),
            ("provenance.attestation_sha256", None, "attestation_sha256"),
        ):
            receipt = with_mutation(**{path: value})
            with self.assertRaises(deploy_receipt.DeployReceiptError) as context:
                deploy_receipt.validate_deploy_receipt(receipt)
            self.assertIn(needle, str(context.exception))


class StrictCheckTests(unittest.TestCase):
    def _fail(self, receipt: dict) -> dict:
        result = deploy_receipt.check_deploy_receipt(receipt)
        self.assertFalse(result["acceptable"], result["blockers"])
        self.assertFalse(result["trust"]["e2e_promotable"])
        return result

    def test_model_identity_mismatch_fails(self) -> None:
        result = self._fail(with_mutation(**{"actual.model.id": "another-model"}))
        self.assertEqual(
            [check["check"] for check in result["checks"] if not check["ok"]], ["model_id"]
        )

    def test_artifact_hash_mismatch_fails(self) -> None:
        result = self._fail(
            with_mutation(**{"actual.model.artifact_sha256": "a" * 64})
        )
        failing = [check["check"] for check in result["checks"] if not check["ok"]]
        self.assertIn("model_artifact_sha256", failing)

    def test_task_and_steps_mismatch_fail(self) -> None:
        failing = {check["check"] for check in self._fail(with_mutation(**{"actual.task": "T2VA"}))["checks"] if not check["ok"]}
        self.assertIn("task", failing)
        failing = {check["check"] for check in self._fail(with_mutation(**{"actual.steps": 49}))["checks"] if not check["ok"]}
        self.assertIn("steps", failing)

    def test_missing_audio_output_is_partial(self) -> None:
        receipt = stub()
        receipt["outputs"] = [output for output in receipt["outputs"] if output["kind"] != "audio"]
        result = self._fail(receipt)
        failing = {check["check"] for check in result["checks"] if not check["ok"]}
        self.assertIn("outputs_complete", failing)
        self.assertIn("not_partial", failing)

    def test_frame_and_audio_shape_mismatch_fail(self) -> None:
        video = with_mutation(**{"outputs.0.probe.width": 1024})
        failing = {check["check"] for check in self._fail(video)["checks"] if not check["ok"]}
        self.assertIn("video.width", failing)

        audio = copy.deepcopy(stub())
        audio["outputs"][1]["probe"]["samples"] = AUDIO_SAMPLES - 1024
        audio["outputs"][1]["probe"]["duration_s"] = (AUDIO_SAMPLES - 1024) / 44100
        failing = {check["check"] for check in self._fail(audio)["checks"] if not check["ok"]}
        self.assertIn("audio.samples", failing)

    def test_replaced_file_breaks_host_manifest_binding(self) -> None:
        receipt = copy.deepcopy(stub())
        receipt["outputs"][0]["sha256"] = "b" * 64
        failing = {check["check"] for check in self._fail(receipt)["checks"] if not check["ok"]}
        self.assertIn("no_replacement", failing)

    def test_replacement_and_partial_declarations_fail(self) -> None:
        failing = {check["check"] for check in self._fail(with_mutation(**{"actual.replaced": True}))["checks"] if not check["ok"]}
        self.assertIn("no_replacement", failing)
        failing = {check["check"] for check in self._fail(with_mutation(**{"actual.partial": True}))["checks"] if not check["ok"]}
        self.assertIn("not_partial", failing)
        failing = {check["check"] for check in self._fail(with_mutation(**{"actual.complete": False}))["checks"] if not check["ok"]}
        self.assertIn("not_partial", failing)

    def test_unexpected_extra_output_fails_completeness(self) -> None:
        receipt = copy.deepcopy(stub())
        clone = copy.deepcopy(receipt["outputs"][2])  # second muxed_av
        clone["path"] = "/host/contract-stub/out_mux_extra.mp4"
        clone["sha256"] = "c" * 64
        receipt["outputs"].append(clone)
        receipt["verification"]["file_hashes"][clone["path"]] = clone["sha256"]
        receipt["retention"]["paths"].append(clone["path"])
        result = self._fail(receipt)
        failing = {check["check"] for check in result["checks"] if not check["ok"]}
        self.assertIn("outputs_complete", failing)

    def test_external_spec_must_match_declared_expectation(self) -> None:
        spec = {
            "model": dict(stub()["expected"]["model"]),
            "task": "FL2VA",
            "steps": 8,
            "audio": {"sample_rate_hz": 44100, "channels": 2, "samples": AUDIO_SAMPLES},
            "video": {"frame_count": 124, "width": 1344, "height": 768, "fps": 24.0},
            "outputs": ["video", "audio", "muxed_av"],
            "mode": {"resolution": "768p", "requested_seconds": 5.0},
            "nfe": 8,
        }
        result = deploy_receipt.check_deploy_receipt(stub(), spec=spec)
        self.assertTrue(result["acceptable"], result["blockers"])

        wrong = copy.deepcopy(spec)
        wrong["steps"] = 49
        result = deploy_receipt.check_deploy_receipt(stub(), spec=wrong)
        self.assertFalse(result["acceptable"])
        failing = {check["check"] for check in result["checks"] if not check["ok"]}
        self.assertIn("spec_match", failing)
        self.assertTrue(any("spec.steps" in blocker for blocker in result["blockers"]))

    def test_fixture_is_explicitly_a_stub(self) -> None:
        receipt = stub()
        self.assertTrue(all(str(output["path"]).startswith("/host/contract-stub/") for output in receipt["outputs"]))
        self.assertIn("contract stub", receipt["verification"]["command"])
        # Deterministic stub digests, not random "looks-real" values.
        self.assertEqual(stub()["outputs"][0]["sha256"], stub()["outputs"][0]["sha256"])


class StrictDeployEvidenceTests(unittest.TestCase):
    def _assert_invalid(self, receipt: dict, needle: str) -> None:
        with self.assertRaises(deploy_receipt.DeployReceiptError) as context:
            deploy_receipt.validate_deploy_receipt(receipt)
        self.assertIn(needle, str(context.exception))

    def test_replay_topology_and_offload_are_rejected(self) -> None:
        self._assert_invalid(with_mutation(**{"deploy.replay": True}), "deploy.replay must be false")
        self._assert_invalid(
            with_mutation(**{"deploy.card_model": "910B3"}), "910A-generation"
        )
        self._assert_invalid(
            with_mutation(**{"deploy.runtime_offload": "cpu_offload"}), "runtime_offload must be 'none'"
        )
        self._assert_invalid(
            with_mutation(**{"deploy.precision": "bf16"}), "deploy.precision must be one of"
        )
        self._assert_invalid(
            with_mutation(**{"deploy.warm_state": "cached"}), "warm_state must be explicit"
        )

    def test_topology_groups_must_cover_eight_devices_once(self) -> None:
        self._assert_invalid(
            with_mutation(**{"deploy.topology_groups": [[0, 1, 2, 3], [4, 5, 6]]}),
            "cover exactly devices 0-7",
        )
        self._assert_invalid(
            with_mutation(**{"deploy.topology_groups": [[0, 1, 2, 3], [3, 4, 5, 6, 7]]}),
            "cover exactly devices 0-7",
        )
        self._assert_invalid(
            with_mutation(**{"deploy.npu_device_count": 4}), "npu_device_count must be 8"
        )

    def test_media_payload_and_non_mp4_mux_are_rejected(self) -> None:
        self._assert_invalid(
            with_mutation(**{"outputs.0.bytes_base64": "AAAA"}), "media payload"
        )
        self._assert_invalid(
            with_mutation(**{"outputs.2.container": "wav"}), "must be an mp4 container"
        )

    def test_mode_must_be_a_supported_external_mode(self) -> None:
        self._assert_invalid(
            with_mutation(**{"expected.mode.resolution": "1080p"}),
            "expected.mode must be one of",
        )
        self._assert_invalid(
            with_mutation(**{"expected.mode.requested_seconds": 7.0}),
            "expected.mode must be one of",
        )

    def test_retention_must_be_legitimate(self) -> None:
        self._assert_invalid(
            with_mutation(**{"retention.deleted": True}), "retention.deleted must be false"
        )
        receipt = stub()
        receipt["retention"]["keep_until_unix"] = receipt["created_unix"] + 10.0
        self._assert_invalid(receipt, "keep_until_unix must be at least")

    def test_missing_muxed_clip_is_partial(self) -> None:
        receipt = stub()
        receipt["outputs"] = [output for output in receipt["outputs"] if output["kind"] != "muxed_av"]
        failing = {check["check"] for check in self._fail(receipt)["checks"] if not check["ok"]}
        self.assertIn("muxed_av_streams", failing)
        self.assertIn("outputs_complete", failing)

    def test_missing_stereo_or_bad_streams_fail(self) -> None:
        receipt = copy.deepcopy(stub())
        receipt["outputs"][2]["streams"][1]["channels"] = 1
        failing = {check["check"] for check in self._fail(receipt)["checks"] if not check["ok"]}
        self.assertIn("muxed_av_streams", failing)

        receipt = copy.deepcopy(stub())
        receipt["outputs"][2]["streams"] = [receipt["outputs"][2]["streams"][0]]
        failing = {check["check"] for check in self._fail(receipt)["checks"] if not check["ok"]}
        self.assertIn("muxed_av_streams", failing)

    def test_ffprobe_parse_must_match_recorded_streams(self) -> None:
        receipt = copy.deepcopy(stub())
        receipt["verification"]["ffprobe"]["parsed"]["streams"][0]["width"] = 1024
        failing = {check["check"] for check in self._fail(receipt)["checks"] if not check["ok"]}
        self.assertIn("ffprobe_parsed_matches", failing)

    def test_nfe_and_model_type_mismatch_fail(self) -> None:
        failing = {check["check"] for check in self._fail(with_mutation(**{"actual.nfe": 49}))["checks"] if not check["ok"]}
        self.assertIn("nfe", failing)
        failing = {
            check["check"]
            for check in self._fail(with_mutation(**{"actual.model.type": "base"}))["checks"]
            if not check["ok"]
        }
        self.assertIn("model_type", failing)

    def test_retention_path_mismatch_fails(self) -> None:
        receipt = stub()
        receipt["retention"]["paths"] = receipt["retention"]["paths"][:-1]
        failing = {check["check"] for check in self._fail(receipt)["checks"] if not check["ok"]}
        self.assertIn("retention_legitimate", failing)

    def _fail(self, receipt: dict) -> dict:
        result = deploy_receipt.check_deploy_receipt(receipt)
        self.assertFalse(result["acceptable"], result["blockers"])
        return result


class DeployCliTests(unittest.TestCase):
    def _run(self, argv: list[str], payload_path=None) -> tuple[int, str, str, dict | None]:
        import contextlib
        import io
        import tempfile
        from pathlib import Path

        from tests.video_variants import cli

        stdout, stderr = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.json"
            values = list(argv)
            if "--out" not in values and "deploy-check" in values:
                values += ["--out", str(path)]
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = cli.main(values)
            payload = json.loads(path.read_text()) if path.exists() else None
        return code, stdout.getvalue(), stderr.getvalue(), payload

    def test_cli_accepts_complete_declared_unsigned_deploy(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            receipt_path = Path(directory) / "deploy.json"
            receipt_path.write_text(json.dumps(fixtures.contract_deploy_receipt()))
            code, _, stderr, payload = self._run(["deploy-check", "--receipt", str(receipt_path)])
        self.assertEqual(code, 0, stderr)
        self.assertTrue(payload["acceptable"])
        self.assertFalse(payload["trust"]["e2e_promotable"])

    def test_cli_blocks_incomplete_deploy(self) -> None:
        import tempfile
        from pathlib import Path

        receipt = stub()
        receipt["outputs"] = [output for output in receipt["outputs"] if output["kind"] != "audio"]
        with tempfile.TemporaryDirectory() as directory:
            receipt_path = Path(directory) / "deploy.json"
            receipt_path.write_text(json.dumps(receipt))
            code, _, _, payload = self._run(["deploy-check", "--receipt", str(receipt_path)])
        self.assertEqual(code, 3)
        self.assertFalse(payload["acceptable"])
        self.assertIn("outputs_complete", [check["check"] for check in payload["checks"] if not check["ok"]])

    def test_cli_rejects_structural_error(self) -> None:
        import tempfile
        from pathlib import Path

        receipt = stub()
        receipt["trust"]["signed"] = True
        with tempfile.TemporaryDirectory() as directory:
            receipt_path = Path(directory) / "deploy.json"
            receipt_path.write_text(json.dumps(receipt))
            code, _, stderr, _ = self._run(["deploy-check", "--receipt", str(receipt_path)])
        self.assertEqual(code, 2)
        self.assertIn("trust.signed=true", stderr)


if __name__ == "__main__":
    unittest.main()