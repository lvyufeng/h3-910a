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


class FinalMuxAndHostTests(unittest.TestCase):
    """Compare an independent expected shape with all final-file declarations."""

    def assert_blocked(self, receipt: dict, *guards: str) -> None:
        result = deploy_receipt.check_deploy_receipt(receipt)
        self.assertFalse(result["acceptable"], result["checks"])
        self.assertFalse(result["trust"]["e2e_promotable"])
        failed = {check["check"] for check in result["checks"] if not check["ok"]}
        self.assertTrue(set(guards).issubset(failed), result["blockers"])

    def test_builder_requires_and_preserves_topology_and_retention(self) -> None:
        receipt = stub()
        fields = ("receipt_id", "created_unix", "expected", "actual", "outputs", "verification",
                  "trust", "provenance", "host", "deploy", "retention")
        built = deploy_receipt.build_deploy_receipt(**{key: copy.deepcopy(receipt[key]) for key in fields})
        self.assertEqual(built, receipt)
        result = deploy_receipt.check_deploy_receipt(built)
        self.assertTrue(result["acceptable"], result["blockers"])
        self.assertFalse(result["trust"]["e2e_promotable"])

    def test_mux_alone_supports_distinct_measured_audio_and_video_extents(self) -> None:
        receipt = stub()
        muxed = receipt["outputs"][2]
        receipt["outputs"] = [muxed]
        receipt["expected"]["outputs"] = ["muxed_av"]
        receipt["verification"]["file_hashes"] = {muxed["path"]: muxed["sha256"]}
        receipt["retention"]["paths"] = [muxed["path"]]
        # Synthetic, explicitly expected sample count, not a relaxation of
        # per-track counts or a claim about production AAC packet padding.
        samples = AUDIO_SAMPLES + 441
        duration = samples / 44100
        for target in (receipt["expected"]["audio"], muxed["streams"][1], muxed["probe"],
                       receipt["verification"]["ffprobe"]["parsed"]["streams"][1]):
            target.update(samples=samples, duration_s=duration)
        self.assertGreater(duration, muxed["streams"][0]["duration_s"])
        result = deploy_receipt.check_deploy_receipt(receipt, spec=copy.deepcopy(receipt["expected"]))
        self.assertTrue(result["acceptable"], result["blockers"])
        self.assertFalse(result["trust"]["e2e_promotable"])
        muxed["probe"]["duration_s"] = muxed["streams"][0]["duration_s"]
        self.assert_blocked(receipt, "muxed_av.probe.duration_s", "not_partial")

    def test_complete_intermediates_cannot_hide_a_truncated_final_audio_track(self) -> None:
        receipt = stub()
        for stream in (receipt["outputs"][2]["streams"][1],
                       receipt["verification"]["ffprobe"]["parsed"]["streams"][1]):
            stream.update(samples=1600, duration_s=1600 / 44100)
        self.assertEqual(receipt["outputs"][1]["probe"]["samples"], AUDIO_SAMPLES)
        self.assert_blocked(receipt, "muxed_av_streams", "ffprobe_parsed_matches", "not_partial")

    def test_mux_aggregate_is_never_replaced_by_intermediate_probes(self) -> None:
        for key, value in (("width", 832), ("samples", 1600), ("fps", 12.0), ("duration_s", .1)):
            with self.subTest(key=key):
                self.assert_blocked(with_mutation(**{f"outputs.2.probe.{key}": value}),
                                    f"muxed_av.probe.{key}", "not_partial")
        receipt = stub()
        del receipt["outputs"][2]["probe"]["samples"]
        self.assert_blocked(receipt, "muxed_av.probe.samples", "not_partial")

    def test_mux_requires_own_video_fps_audio_samples_and_track_durations(self) -> None:
        for index, key in ((0, "fps"), (0, "duration_s"), (1, "samples"), (1, "duration_s")):
            with self.subTest(track=index, key=key):
                receipt = stub()
                del receipt["outputs"][2]["streams"][index][key]
                del receipt["verification"]["ffprobe"]["parsed"]["streams"][index][key]
                self.assert_blocked(receipt, "muxed_av_streams", "ffprobe_parsed_matches", "not_partial")
        receipt = with_mutation(**{"outputs.2.streams.0.fps": 24.0001,
                                   "verification.ffprobe.parsed.streams.0.fps": 24.0001})
        self.assert_blocked(receipt, "muxed_av_streams")

    def test_parsed_tracks_agree_beyond_geometry_without_compounding_tolerance(self) -> None:
        for index, key, value in ((0, "codec_name", "mpeg2video"), (0, "fps", 12.),
                                  (1, "samples", 1600), (1, "duration_s", .04)):
            with self.subTest(track=index, key=key):
                self.assert_blocked(with_mutation(**{f"verification.ffprobe.parsed.streams.{index}.{key}": value}),
                                    "ffprobe_parsed_matches", "not_partial")
        receipt = stub()
        expected = receipt["expected"]["video"]["duration_s"]
        receipt["outputs"][2]["streams"][0]["duration_s"] = expected + .0009
        receipt["verification"]["ffprobe"]["parsed"]["streams"][0]["duration_s"] = expected + .0011
        self.assert_blocked(receipt, "ffprobe_parsed_matches")
        receipt["verification"]["ffprobe"]["parsed"]["streams"][0]["duration_s"] = expected
        self.assertTrue(deploy_receipt.check_deploy_receipt(receipt)["acceptable"])

    def test_mux_counts_are_typed_and_invalid_intermediate_rate_is_a_schema_error(self) -> None:
        for path, value in (("outputs.2.probe.samples", True), ("outputs.2.probe.channels", 2.0),
                            ("outputs.2.probe.fps", "24"), ("outputs.0.probe.fps", 0),
                            ("outputs.1.probe.sample_rate_hz", False)):
            with self.subTest(path=path, value=value), self.assertRaises(deploy_receipt.DeployReceiptError):
                deploy_receipt.check_deploy_receipt(with_mutation(**{path: value}))

    def test_host_affirmation_and_identity_are_checked(self) -> None:
        for path, value, guard in (
            ("verification.verified_on_host", False, "verified_on_host"),
            ("verification.host_alias", "another-claimed-host", "verification_host_match"),
            ("host.card_model", "910B3", "real_topology_no_offload"),
            ("host.card_count", 4, "real_topology_no_offload"),
            ("host.precision", "bf16", "real_topology_no_offload"),
        ):
            with self.subTest(path=path):
                self.assert_blocked(with_mutation(**{path: value}), guard)

    def test_declared_group_membership_not_just_device_count(self) -> None:
        for groups in ([[0, 1, 2, 3, 4, 5, 6, 7]], [[0, 1, 4, 5], [2, 3, 6, 7]],
                       [[0, 1], [2, 3], [4, 5], [6, 7]]):
            with self.subTest(groups=groups), self.assertRaisesRegex(deploy_receipt.DeployReceiptError,
                                                                     "two physical HCCS islands"):
                deploy_receipt.check_deploy_receipt(with_mutation(**{"deploy.topology_groups": groups}))
        # Order is immaterial, and matching unnumbered 910B declarations do
        # not grant authority; this is still only an unsigned fixture.
        receipt = with_mutation(**{"deploy.topology_groups": [[7, 5, 6, 4], [3, 0, 2, 1]],
                                   "host.card_model": "910B", "deploy.card_model": "910B"})
        result = deploy_receipt.check_deploy_receipt(receipt)
        self.assertTrue(result["acceptable"], result["blockers"])
        self.assertFalse(result["trust"]["e2e_promotable"])

    def test_historical_864_width_is_not_a_480p_deployment_cell(self) -> None:
        receipt = with_mutation(**{"expected.mode.resolution": "480p", "expected.video.width": 864,
                                   "expected.video.height": 480})
        with self.assertRaisesRegex(deploy_receipt.DeployReceiptError, "requires 832x480, got 864x480"):
            deploy_receipt.check_deploy_receipt(receipt)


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

    def test_cli_blocks_truncated_mux_tracks_without_touching_intermediates(self) -> None:
        import tempfile
        from pathlib import Path

        receipt = stub()
        with tempfile.TemporaryDirectory() as directory:
            receipt_path = Path(directory) / "deploy.json"
            for samples, expected_code in ((1600, 3), (AUDIO_SAMPLES, 0)):
                with self.subTest(samples=samples):
                    for track in (receipt["outputs"][2]["streams"][1],
                                  receipt["verification"]["ffprobe"]["parsed"]["streams"][1]):
                        track.update(samples=samples, duration_s=samples / 44100)
                    receipt_path.write_text(json.dumps(receipt))
                    code, _, stderr, result = self._run(["deploy-check", "--receipt", str(receipt_path)])
                    self.assertEqual(code, expected_code, stderr)
                    self.assertEqual(result["acceptable"], code == 0)
                    self.assertFalse(result["trust"]["e2e_promotable"])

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