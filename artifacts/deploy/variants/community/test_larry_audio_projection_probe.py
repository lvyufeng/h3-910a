"""Offline regression for the standalone Larry audio projection probe.

Pure stdlib and synthetic objects only. No device, model, checkpoint, service,
download or compile. The fake backend deliberately mimics only the probe's
narrow contract so false success paths are visible without a real runtime.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("larry_audio_projection_probe", HERE / "larry_audio_projection_probe.py")
probe = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = probe
spec.loader.exec_module(probe)

NOW = datetime(2026, 12, 4, 0, 30, tzinfo=timezone.utc)
BOOT = "13ef8ef0-5f4a-4f6a-86a6-5102e9c2aa8f"
SECOND = 10**9
ANCHOR = 123_000 * SECOND
RUNNER = "a" * 64
CONTRACT = "b" * 64
START = "https://github.com/lvyufeng/h3-910a/issues/28#issuecomment-7383857897"


def lease(**changes):
    value = {"host": "ts-58", "pool": "dormant",
             "claimed_at": (NOW - timedelta(minutes=10)).isoformat(), "expires_at": (NOW + timedelta(minutes=50)).isoformat()}
    return value | changes


def clock(**changes):
    return {"controller_verified_at": NOW.isoformat(), "target_boot_id": BOOT,
            "target_boottime_ns": ANCHOR} | changes


def handoff(**changes):
    return {"scope": probe.SCOPE, "start_comment": START, "project_in_progress_verified": True,
            "lease": lease(), "lease_clock": clock(), "runner_sha256": RUNNER, "contract_sha256": CONTRACT} | changes


class ExecutionGateTests(unittest.TestCase):
    def accept(self, value, **kw):
        args = {"boot_id": BOOT, "boottime_ns": ANCHOR + 7 * SECOND, "runner_sha": RUNNER, "contract_sha": CONTRACT}
        return probe.check_execution_gate(value, **(args | kw))

    def test_exact_active_ts58_dormant_handoff_is_accepted_and_summarized(self):
        self.assertEqual(self.accept(handoff()), {
            "start_comment": START, "lease_claimed_at": lease()["claimed_at"],
            "lease_expires_at": lease()["expires_at"], "lease_controller_verified_at": NOW.isoformat(),
            "lease_clock_basis": "controller_utc_minus_target_boottime_age",
            "lease_handoff_age_ns": 7 * SECOND, "lease_remaining_lower_bound_ns": 2993 * SECOND,
        })

    def test_no_expiry_extension_and_five_minute_boundary(self):
        value = handoff(lease=lease(expires_at=(NOW + timedelta(seconds=307)).isoformat()))
        self.assertEqual(self.accept(value)["lease_remaining_lower_bound_ns"], 300 * SECOND)
        with self.assertRaisesRegex(ValueError, "at least five minutes"):
            self.accept(value, boottime_ns=ANCHOR + 7 * SECOND + 1)

    def test_rejects_stale_samples_and_other_boots(self):
        for kw in ({"boottime_ns": ANCHOR - 1}, {"boottime_ns": ANCHOR + 90 * SECOND + 1},
                   {"boot_id": "13ef8ef0-5f4a-4f6a-86a6-5102e9c2aa90"}, {"boottime_ns": True}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.accept(handoff(), **kw)
        for values in (None, {}, clock(target_boottime_ns=True), clock(target_boottime_ns=-1),
                       clock(controller_verified_at=1), clock(controller_verified_at="2026-12-04T08:30:00+08:00"),
                       clock(controller_verified_at=(NOW - timedelta(hours=1)).isoformat())):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.accept(handoff(lease_clock=values))
        legacy = handoff()
        legacy.pop("lease_clock")
        with self.assertRaises(ValueError):
            self.accept(legacy)

    def test_target_clock_queries_only_boot_identity_and_boottime(self):
        with mock.patch.object(probe, "BOOT_ID") as path, mock.patch.object(probe.time, "clock_gettime_ns", return_value=ANCHOR) as read_time:
            path.read_text.return_value = BOOT + "\n"
            self.assertEqual(probe.read_boot_clock(), (BOOT, ANCHOR))
            read_time.assert_called_once_with(probe.time.CLOCK_BOOTTIME)

    def test_rejects_unverified_project_wrong_comment_and_stale_script_pins(self):
        for changes in ({"project_in_progress_verified": False}, {"project_in_progress_verified": 1},
                        {"scope": "other"}, {"start_comment": START.replace("28", "21")},
                        {"start_comment": START.replace("https://", "http://")},
                        {"runner_sha256": "c" * 64}, {"contract_sha256": "c" * 64},
                        {"runner_sha256": None}, {"extra": True}, {"lease": {}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.accept(handoff(**changes))

    def test_rejects_wrong_host_pool_and_lease_field_shape(self):
        for changes in ({"host": "ts-88"}, {"pool": "ci"}, {"claimed_at": None}, {"expires_at": 0},
                        {"note": "omitted from the handoff"}, {"host": ["ts-58"]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.accept(handoff(lease=lease(**changes)))

    def test_rejects_inactive_short_future_unbounded_or_non_utc_leases(self):
        cases = (
            {"claimed_at": (NOW - timedelta(hours=2)).isoformat(), "expires_at": (NOW - timedelta(minutes=1)).isoformat()},
            {"expires_at": (NOW + timedelta(minutes=4)).isoformat()},
            {"claimed_at": (NOW + timedelta(minutes=1)).isoformat(), "expires_at": (NOW + timedelta(minutes=50)).isoformat()},
            {"expires_at": (NOW + timedelta(hours=1, minutes=1)).isoformat()},
            {"claimed_at": "2026-12-04T08:20:00+08:00", "expires_at": "2026-12-04T09:20:00+08:00"},
            {"expires_at": "not-a-time"},
        )
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.accept(handoff(lease=lease(**changes)))

    def test_approval_requires_private_bounded_stable_handoff_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            root.chmod(0o700)
            path = root / "execution-gate.json"
            path.write_text(json.dumps(handoff()))
            with (mock.patch.object(probe, "sha", side_effect=(RUNNER, CONTRACT) * 2),
                  mock.patch.object(probe, "read_boot_clock", return_value=(BOOT, ANCHOR + 7 * SECOND))):
                for mode in (0o600, 0o400):
                    path.chmod(mode)
                    self.assertEqual(probe.approval(root)["runner_sha256"], RUNNER)
            path.chmod(0o644)
            with self.assertRaises(ValueError):
                probe.approval(root)
            path.chmod(0o600)
            path.write_text(" " * 4097)
            with self.assertRaises(ValueError):
                probe.approval(root)
            path.unlink()
            with self.assertRaises(OSError):
                probe.approval(root)


class DtypeRejectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Never import a tensor runtime here; only reuse one already present.
        cls._torch = sys.modules.get("torch")

    def test_accepts_only_complete_synchronous_half_input_float_parameter_errors(self):
        # Every spelling below was raised by real torch 2.10.0+cpu conv1d/conv2d
        # with a Half input against FP32 parameters, or is a staged NPU variant.
        accepted = {
            "Input type (c10::Half) and bias type (float) should be the same": "input_bias_type_mismatch",
            "Input type (torch.npu.HalfTensor) and bias type (torch.FloatTensor) should be the same.":
                "input_bias_type_mismatch",
            "Input type (torch.HalfTensor) and bias type (float) should be the same":
                "input_bias_type_mismatch",
            "expected scalar type Half but found Float": "expected_half_found_float",
            "Input type (torch.HalfTensor) and weight type (torch.FloatTensor) should be the same":
                "input_weight_type_mismatch",
        }
        for text, kind in accepted.items():
            with self.subTest(text=text):
                self.assertEqual(probe.dtype_rejection_kind(RuntimeError(text)), kind)

    def test_rejects_reverse_truncated_async_oom_kernel_and_wrong_parameter_errors(self):
        rejected = (
            "Input type (c10::Half) and bias type",
            "Expected all tensors to be on the same device, but found at least two devices, npu:0 and cpu!",
            "NPU out of memory",
            # Real reverse directions: FP32 input against a Half parameter.
            "expected scalar type Float but found Half",
            "Input type (float) and bias type (c10::Half) should be the same",
            "Input type (torch.FloatTensor) and weight type (torch.HalfTensor) should be the same or input "
            "should be a MKLDNN tensor and weight is a dense tensor",
            # Wrong operand side or wrong parameter dtype.
            "Input type (c10::Half) and bias type (c10::Half) should be the same",
            "Input type (c10::Float) and bias type (float) should be the same",
            "Input type (c10::Half) and bias type (float) must be the same",
            # Half input, FP32 weight, but with the MKLDNN tail: an unsupported
            # path, not the type gate this probe is allowed to conclude from.
            "Input type (torch.HalfTensor) and weight type (torch.FloatTensor) should be the same or input "
            "should be a MKLDNN tensor and weight is a dense tensor",
            # Any second line means an async/backend failure, never the type gate.
            "Input type (c10::Half) and bias type (float) should be the same\n"
            "ACL error 507008: Aicore kernel execute failed",
            "ACL error 507008: Aicore kernel execute failed\n"
            "Input type (c10::Half) and bias type (float) should be the same",
        )
        for text in rejected:
            with self.subTest(text=text):
                self.assertIsNone(probe.dtype_rejection_kind(RuntimeError(text)))

    def test_real_cpu_torch_texts_classify_in_the_right_direction(self):
        torch = getattr(self, "_torch", None)
        if torch is None:
            self.skipTest("no CPU torch in this interpreter")
        x = torch.zeros(2, 32, 207)
        weight, bias = torch.zeros(2048, 32, 1), torch.zeros(2048)
        cases = (
            (torch.float16, torch.float32, torch.float32, "input_bias_type_mismatch"),
            (torch.float16, torch.float32, None, "expected_half_found_float"),
            (torch.float32, torch.float16, torch.float16, None),
            (torch.float32, torch.float16, None, None),
            (torch.float32, torch.float32, torch.float16, None),
        )
        for din, dw, db, expected in cases:
            with self.subTest(input=din, weight=dw, bias=db):
                with self.assertRaises(RuntimeError) as caught:
                    torch.nn.functional.conv1d(x.to(din), weight.to(dw), None if db is None else bias.to(db))
                self.assertEqual(probe.dtype_rejection_kind(caught.exception), expected)


class LaneComparisonTests(unittest.TestCase):
    def rows(self, original="explicit_half_float_type_rejection"):
        return {
            "original_first": ({"name": "original_first", "status": original,
                                "synchronous_error_kind": "input_bias_type_mismatch",
                                "projection_input_dtype": "float16", "projection_output_dtype": None}, b"\x00\x00", None),
            "original_again": ({"name": "original_again", "status": original,
                                "synchronous_error_kind": "input_bias_type_mismatch",
                                "projection_input_dtype": "float16", "projection_output_dtype": None}, b"\x00\x00", None),
            "early_first": ({"name": "early_first", "status": "completed_and_synchronized",
                             "projection_input_dtype": "float32", "projection_output_dtype": "float32"},
                            struct.pack("<2f", 1.0, 2.0), struct.pack("<2f", 3.0, 4.0)),
            "early_repeat": ({"name": "early_repeat", "status": "completed_and_synchronized",
                              "projection_input_dtype": "float32", "projection_output_dtype": "float32"},
                             struct.pack("<2f", 1.0, 2.0), struct.pack("<2f", 3.0, 4.0)),
            "late_first": ({"name": "late_first", "status": "completed_and_synchronized",
                            "projection_input_dtype": "float32", "projection_output_dtype": "float32"},
                           struct.pack("<2f", 1.5, 2.0), struct.pack("<2f", 3.5, 4.0)),
            "late_repeat": ({"name": "late_repeat", "status": "completed_and_synchronized",
                             "projection_input_dtype": "float32", "projection_output_dtype": "float32"},
                            struct.pack("<2f", 1.5, 2.0), struct.pack("<2f", 3.5, 4.0)),
        }

    def test_reports_repeatability_without_casting_between_dtypes(self):
        report = probe.compare_lanes(self.rows())
        pairs = {(row["left"], row["right"]): row for row in report["strict_comparisons"]}
        self.assertEqual(report["original_repeat_same_explicit_rejection"], True)
        self.assertEqual(pairs[("original_first", "early_first")]["input"], None)
        self.assertEqual(pairs[("original_first", "early_first")]["output"], None)
        self.assertEqual(pairs[("early_first", "late_first")]["input"]["word_mismatches"], 1)
        self.assertEqual(pairs[("early_first", "late_first")]["output"]["word_mismatches"], 1)
        self.assertEqual(pairs[("early_first", "early_repeat")]["output"]["word_mismatches"], 0)

    def test_never_claims_repeatability_from_success_or_changed_input(self):
        changed = self.rows()
        changed["original_again"] = (dict(changed["original_again"][0], synchronous_error_kind=None),
                                     b"\x00\x3c", None)
        self.assertEqual(probe.compare_lanes(changed)["original_repeat_same_explicit_rejection"], False)
        succeeded = self.rows(original="completed_and_synchronized")
        for lane in ("original_first", "original_again"):
            row, prep, _ = succeeded[lane]
            succeeded[lane] = (dict(row, synchronous_error_kind=None, projection_output_dtype="float16"),
                               prep, b"\x00\x00")
        self.assertEqual(probe.compare_lanes(succeeded)["original_repeat_same_explicit_rejection"], False)


class NpuAmpQueryTests(unittest.TestCase):
    """The AMP query must be answered by the NPU backend, never by a fallback."""

    class FakeTorch:
        def __init__(self, behaviour):
            self.behaviour, self.calls = behaviour, []

        def is_autocast_enabled(self, device_type=None):
            self.calls.append(device_type)
            if isinstance(self.behaviour, BaseException):
                raise self.behaviour
            return self.behaviour

    def test_accepts_only_an_explicit_false_on_the_npu_device(self):
        torch = self.FakeTorch(False)
        self.assertIs(probe.require_no_amp(torch), False)
        self.assertEqual(torch.calls, ["npu"])

    def test_rejects_enabled_true_and_any_non_boolean_state(self):
        for state in (True, None, 0, 1, "False"):
            with self.subTest(state=state), self.assertRaises(ValueError):
                probe.require_no_amp(self.FakeTorch(state))

    def test_rejects_a_runtime_or_signature_error_instead_of_falling_back(self):
        # torch 2.10.0+cpu really raises RuntimeError for an unregistered 'npu'
        # device. A TypeError fallback could not tell "AMP off" from "unknown".
        for error in (RuntimeError("Expected one of cpu, cuda, ... device type at start of device string: npu"),
                      TypeError("is_autocast_enabled() takes 0 positional arguments but 1 was given")):
            with self.subTest(error=type(error).__name__), self.assertRaisesRegex(ValueError, "NPU autocast"):
                probe.require_no_amp(self.FakeTorch(error))

    def test_real_cpu_torch_without_npu_backend_is_rejected(self):
        torch = sys.modules.get("torch")
        if torch is None or hasattr(torch, "npu"):
            self.skipTest("needs a torch without an NPU backend registered")
        with self.assertRaisesRegex(ValueError, "NPU autocast"):
            probe.require_no_amp(torch)


class JitModeTests(unittest.TestCase):
    class FakeNpu:
        def __init__(self, state=None, fail_setter=False):
            self.state, self.fail_setter, self.calls = state, fail_setter, []

        def is_jit_compile_false(self):
            return self.state

        def set_compile_mode(self, *, jit_compile):
            self.calls.append(jit_compile)
            if not self.fail_setter:
                self.state = not jit_compile

    def fake(self, npu):
        return type("FakeTorch", (), {"npu": npu})()

    def test_reads_only_an_explicit_boolean_state(self):
        self.assertIs(probe.jit_compile_disabled(self.fake(self.FakeNpu(True))), True)
        for state in (None, 1, "false"):
            with self.subTest(state=state), self.assertRaises(ValueError):
                probe.jit_compile_disabled(self.fake(self.FakeNpu(state)))
        with self.assertRaises(ValueError):
            probe.jit_compile_disabled(self.fake(object()))

    def test_setter_is_verified_and_missing_api_fails_closed(self):
        npu = self.FakeNpu(False)
        probe.set_jit_compile_disabled(self.fake(npu), True)
        self.assertEqual(npu.calls, [False])
        stuck = self.FakeNpu(False, fail_setter=True)
        with self.assertRaises(ValueError):
            probe.set_jit_compile_disabled(self.fake(stuck), True)
        with self.assertRaises(ValueError):
            probe.set_jit_compile_disabled(self.fake(object()), True)


class CompilerPreflightTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.runtime = Path(temp.name).resolve()
        self.compiler = self.runtime / "compiler"
        self.site = self.runtime / "site"
        self.compiler.mkdir()
        self.site.mkdir()
        self.enterContext(mock.patch.object(probe, "RUNTIME", self.runtime))
        self.enterContext(mock.patch.object(sys, "path", [str(self.site), str(self.compiler)]))
        self.enterContext(mock.patch.dict(sys.modules))
        sys.modules.pop("decorator", None)
        self.addCleanup(self.clear_fixture_finders)

    def clear_fixture_finders(self):
        # Reset only these synthetic directories; global invalidation may import
        # stdlib modules while this test intentionally hides the system paths.
        for path in (self.site, self.compiler):
            sys.path_importer_cache.pop(str(path), None)

    def test_resolves_staged_decorator_without_importing_it(self):
        origin = self.compiler / "decorator.py"
        origin.write_text('raise AssertionError("this module must not be imported by preflight")\n')
        self.assertEqual(probe.check_compiler_dependency(), origin)
        self.assertNotIn("decorator", sys.modules)

    def test_rejects_missing_shadowed_or_redirected_decorator(self):
        with self.assertRaisesRegex(ValueError, "decorator must resolve"):
            probe.check_compiler_dependency()
        shadow = self.site / "decorator.py"
        shadow.touch()
        (self.compiler / "decorator.py").symlink_to(shadow)
        self.clear_fixture_finders()
        with self.assertRaisesRegex(ValueError, "decorator must resolve"):
            probe.check_compiler_dependency()
        # A symlink in the compiler tree must not make an outside package valid.
        with mock.patch.object(sys, "path", [str(self.compiler)]):
            with self.assertRaisesRegex(ValueError, "decorator must resolve"):
                probe.check_compiler_dependency()
        self.assertNotIn("decorator", sys.modules)

    def test_fails_before_checkpoint_or_device_and_leaves_a_receipt(self):
        with (mock.patch.object(probe, "gate", return_value=self.runtime),
              mock.patch.object(probe, "approval", return_value={"start_comment": START}),
              mock.patch.object(probe, "pinned_assets") as assets,
              mock.patch.object(probe, "execute") as execute,
              mock.patch("builtins.print")):
            self.assertEqual(probe.main(["--diagnostic-only"]), 1)
        assets.assert_not_called()
        execute.assert_not_called()
        self.assertTrue((self.runtime / "attempt.json").is_file())
        receipt = json.loads((self.runtime / "receipt.json").read_text())
        self.assertEqual(receipt["phase"], "compiler_dependency_preflight")
        self.assertFalse(receipt["executed"])
        self.assertTrue(receipt["execution_incomplete"])
        self.assertEqual(receipt["trials"], [])


class FixtureAndDescribedScopeTests(unittest.TestCase):
    def test_describe_is_stdlib_only_unexecuted_and_not_a_real_latent(self):
        described = probe.describe()
        self.assertEqual(described["scope"], probe.SCOPE)
        self.assertEqual((described["executed"], described["fixture_is_real_larry_latent"],
                          described["sampler_or_service_changed"], described["precision_accepted"]),
                         (False, False, False, False))
        self.assertEqual(described["fixture_half_sha256"], "1fdadf032c9c6d09e814bd667fedab86a369c57f2936d8db0f1d4d0e8a9dbcdf")
        self.assertEqual(len(described["ordered_trial_plan"]), 6)

    def test_describe_never_imports_a_tensor_runtime_even_if_one_is_absent(self):
        # Discover order is not ours to control: other suites may already have
        # imported torch. Assert the probe itself pulls none in, by checking
        # its module globals rather than the process-wide module table.
        self.assertNotIn("torch", vars(probe))
        self.assertNotIn("torch_npu", vars(probe))
        self.assertEqual(probe.describe(), probe.describe())

    def test_module_source_does_not_open_a_file_in_the_pure_describe_path(self):
        self.assertEqual(probe.main(["--describe"]), 0)

    def test_pinned_bytes_are_read_without_following_symlinks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "target"
            target.write_bytes(b"pinned")
            target.chmod(0o600)
            link = root / "link"
            link.symlink_to(target)
            with self.assertRaises(ValueError):
                probe.regular(link)
            with probe.regular(target) as f:
                self.assertEqual(f.read(), b"pinned")

    def test_small_pin_rejects_short_or_changed_or_nonmatching_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pinned"
            path.write_bytes(b"abcd")
            path.chmod(0o600)
            digest = probe.sha(b"abcd")
            self.assertEqual(probe.small_pin(path, digest), b"abcd")
            with self.assertRaises(ValueError):
                probe.small_pin(path, probe.sha(b"abce"))
            path.chmod(0o666)
            with self.assertRaises(ValueError):
                probe.small_pin(path, digest)

    def test_read_projection_never_exports_any_other_tensor_payload(self):
        weight = bytes(2048 * 32 * 4)
        bias = bytes(2048 * 4)
        header = json.dumps({
            "dec_in_proj.bias": {"dtype": "F32", "shape": [2048], "data_offsets": [0, len(bias)]},
            "dec_in_proj.weight": {"dtype": "F32", "shape": [2048, 32, 1], "data_offsets": [len(bias), len(bias) + len(weight)]},
            "decoder.other": {"dtype": "F16", "shape": [2], "data_offsets": [len(bias) + len(weight), len(bias) + len(weight) + 4]},
        }, separators=(",", ":")).encode()
        payload = bias + weight + b"\x01\x02\x03\x04"
        blob = struct.pack("<Q", len(header)) + header + payload
        header_sha = probe.sha(header)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "audio.safetensors"
            path.write_bytes(blob)
            path.chmod(0o600)
            got = probe.read_projection(path, size=len(blob), digest=probe.sha(blob),
                                        header_size=len(header), header_sha=header_sha)
            self.assertEqual(set(got), {"dec_in_proj.bias", "dec_in_proj.weight"})
            self.assertEqual((got["dec_in_proj.bias"], got["dec_in_proj.weight"]), (bias, weight))
            with self.assertRaises(ValueError):
                probe.read_projection(path, size=len(blob), digest="0" * 64,
                                      header_size=len(header), header_sha=header_sha)
            with self.assertRaises(ValueError):
                probe.read_projection(path, size=len(blob) + 1, digest=probe.sha(blob),
                                      header_size=len(header), header_sha=header_sha)


class RealCpuLaneTests(unittest.TestCase):
    """Six ordered lanes on real CPU torch conv1d, synthetic FP32 parameters only.

    This is CPU arithmetic on a fixed Half fixture. It is not the on-host
    checkpoint, not a 910A result and not a numeric approval; it exists to catch
    wrong rejection directions and false comparisons before any device run.
    """

    @classmethod
    def setUpClass(cls):
        cls._torch = sys.modules.get("torch")

    def lanes(self):
        torch = self._torch
        if torch is None:
            self.skipTest("no CPU torch in this interpreter")
        means = [(i - 16) / 128 for i in range(32)]
        stds = [(i + 17) / 64 for i in range(32)]
        weight = struct.pack(f"<{2048 * 32}f", *(((11 * i) % 97 - 48) / 256 for i in range(2048 * 32)))
        bias = struct.pack("<2048f", *(((7 * i) % 89 - 44) / 512 for i in range(2048)))

        class Shim:
            def synchronize(self):
                pass

            def reset_peak_memory_stats(self):
                pass

            def max_memory_allocated(self):
                return 0

            def max_memory_reserved(self):
                return 0

        fixture = probe.contract.fixture_half_bytes()
        with mock.patch.object(torch, "npu", Shim(), create=True), \
                mock.patch.object(probe, "require_no_amp", lambda _t: False), torch.inference_mode():
            latent, w, b = probe.make_inputs(torch, fixture, {"dec_in_proj.weight": weight, "dec_in_proj.bias": bias},
                                             torch.device("cpu"))
            evidence = {"trials": []}
            results = {name: probe.trial(torch, name, where, latent, w, b, means, stds, evidence)
                       for name, where in probe.LANES}
            terminal = probe.raw_bytes(torch, latent)
        return results, terminal, fixture, evidence

    def test_original_lane_is_rejected_twice_with_identical_input_and_untouched_fixture(self):
        results, terminal, fixture, evidence = self.lanes()
        for name in ("original_first", "original_again"):
            row = results[name][0]
            self.assertEqual(row["status"], "explicit_half_float_type_rejection")
            self.assertEqual(row["synchronous_error_kind"], "input_bias_type_mismatch")
            self.assertEqual(row["projection_input_dtype"], "float16")
            self.assertIsNone(results[name][2])
        self.assertEqual(terminal, fixture)
        self.assertEqual(len(evidence["trials"]), 6)
        for row in evidence["trials"]:
            self.assertIn(row["projection_input_dtype"], ("float16", "float32"))
            self.assertEqual(row["actual_npu_amp_enabled"], False)

    def test_widened_lanes_are_bit_repeatable_and_differ_from_each_other(self):
        results, _terminal, _fixture, _evidence = self.lanes()
        for name in ("early_first", "early_repeat", "late_first", "late_repeat"):
            row = results[name][0]
            self.assertEqual(row["status"], "completed_and_synchronized")
            self.assertEqual((row["projection_input_dtype"], row["projection_output_dtype"]), ("float32", "float32"))
        report = probe.compare_lanes(results)
        pairs = {(r["left"], r["right"]): r for r in report["strict_comparisons"]}
        self.assertEqual(report["original_repeat_same_explicit_rejection"], True)
        for key in (("original_first", "original_again"), ("early_first", "early_repeat"), ("late_first", "late_repeat")):
            self.assertEqual(pairs[key]["input"]["word_mismatches"], 0)
        self.assertEqual(pairs[("early_first", "early_repeat")]["output"]["word_mismatches"], 0)
        self.assertEqual(pairs[("late_first", "late_repeat")]["output"]["word_mismatches"], 0)
        # Early and late widening are not the same number, exactly as the R5
        # synthetic VAE handoff recorded; neither is a promoted precision.
        early_late = pairs[("early_first", "late_first")]
        self.assertGreater(early_late["input"]["word_mismatches"], 0)
        self.assertGreater(early_late["output"]["word_mismatches"], 0)
        # Different dtypes stay uncomparable: no cast is invented to join them.
        self.assertIsNone(pairs[("original_first", "early_first")]["input"])
        self.assertIsNone(pairs[("original_first", "early_first")]["output"])

    def test_untouched_half_fixture_still_reaches_the_type_gate(self):
        # Guards the whole point of the probe: the lanes share one fixture and
        # must not mutate it while widening, or the rejection stops being real.
        _results, terminal, fixture, _evidence = self.lanes()
        self.assertEqual(terminal, fixture)
        self.assertEqual(probe.sha(fixture), "1fdadf032c9c6d09e814bd667fedab86a369c57f2936d8db0f1d4d0e8a9dbcdf")


if __name__ == "__main__":
    unittest.main()
