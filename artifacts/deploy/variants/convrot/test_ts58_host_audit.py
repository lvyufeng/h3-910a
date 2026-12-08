"""Offline tests for the stdin auditor. All host, proc and NPU inputs are synthetic."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import ts58_host_audit as audit
else:
    import ts58_host_audit as audit

RUN = "i820261207a01"
BOOT = "6db7ad0c-f9bd-46ea-9444-9fc98292613c"
CLOCK = 123456789
COMMENT = "https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-123456"
BORDER = "+===========================+===============+====================================================+"


def npu_listing(*, model="910A", omitted=None, busy=None, unhealthy=None, active=None):
    # Match the two-table layout in the locally archived 25.5.2 diagnostic.
    rows = ["+------------------------------------------------------------------------------------------------+",
            "| npu-smi 25.5.2        Version: 25.5.2  |", BORDER,
            "| NPU   Name | Health | Power(W) Temp(C) Hugepages-Usage(page) |",
            "| Chip       | Bus-Id | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |", BORDER]
    for i in range(8):
        model_i = model if i % 2 == 0 else "Ascend910A"
        rows += [f"| {i}    {model_i} | {'Warning' if i == unhealthy else 'OK'} | 65.3 38 0 / 0 |",
                 f"| 0 | 0000:{i:02X}:00.0 | {2 if i == active else 0} 1273 / 13552 0 / 32768 |", BORDER]
    rows += ["| NPU     Chip  | Process id | Process name | Process memory(MB) |", BORDER]
    for i in range(8):
        if i == omitted:
            continue
        row = (f"| {i} 0 | 456 | unrelated_private_compute_command | 2712 |" if i == busy
               else f"| No running processes found in NPU {i} |")
        rows += [row, BORDER]
    return "\n".join(rows) + "\n"


class C02ProjectionTest(unittest.TestCase):
    """The auditor must keep every C02 station field and still drop unknown ones."""

    STAGED = ("run_convrot_ckquant.sh", "run_ckquant.py", "ck_activation_contract.py",
              "ck_epilogue_contract.py", "ck_projection_model.py", "run_real_qkv.py",
              "real_qkv.py", "real_qkv_inputs.py", "run_qkv_slab.py", "run_i8_micro.py",
              "qkv_i8_slab.py", "qkv_i8_fixture.py")

    def test_source_names_cover_the_c02_staged_set(self):
        self.assertTrue(set(self.STAGED) <= set(audit.SOURCE_NAMES))
        self.assertIn("run_convrot_ckquant.sh", audit.SOURCE_NAMES)

    def stations(self):
        return {
            "schema": "h3.convrot.projection_stations/v1",
            "activation_contract": "comfy-kitchen-0.2.42-cuda-activation-int8",
            "out_dtype": "bf16",
            "shape": {"m": 16, "n": 21504, "k": 5376},
            "stations": {name: hashlib.sha256(name.encode()).hexdigest() for name in
                         ("float_input", "activation_i8", "activation_row_scale",
                          "accumulator_i32", "output")},
            "pins": {name: hashlib.sha256(b"pin" + name.encode()).hexdigest() for name in
                     ("weight_sha256", "weight_scale_sha256", "header_sha256")},
            "blocked_accumulator_bytes": 1376256,
            "private_path": "/home/h3-weights/transformer.safetensors",
            "raw_activation": "SECRET",
        }

    def test_c02_receipt_projects_stations_and_tokens_without_data(self):
        manifest = self.stations()
        trial = {"phase": "complete", "activation_contract": manifest["activation_contract"],
                 "out_dtype": "bf16", "output_bytes": 688128, "epilogue_rows": 16,
                 "stations": manifest, "output_sha256": manifest["stations"]["output"],
                 "prepare_wall_s": 1.5, "float_input_sha256": "a" * 64,
                 "activation_i8_sha256": "b" * 64,
                 "activation_row_scale_sha256": "c" * 64}
        summary = audit.project_object({"trials": [trial]})["trials"][0]
        self.assertEqual(summary["stations"]["schema"], "h3.convrot.projection_stations/v1")
        self.assertEqual(summary["stations"]["shape"], {"m": 16, "n": 21504, "k": 5376})
        self.assertEqual(set(summary["stations"]["stations"]), set(manifest["stations"]))
        self.assertEqual(summary["stations"]["pins"], manifest["pins"])
        self.assertEqual(summary["stations"]["blocked_accumulator_bytes"], 1376256)
        self.assertEqual(summary["out_dtype"], "bf16")
        self.assertEqual(summary["output_bytes"], 688128)
        self.assertEqual(summary["epilogue_rows"], 16)
        self.assertEqual(summary["prepare_wall_s"], 1.5)
        self.assertEqual(summary["float_input_sha256"], "a" * 64)
        self.assertEqual((summary["activation_i8_sha256"], summary["activation_row_scale_sha256"]),
                         ("b" * 64, "c" * 64))
        self.assertNotIn("SECRET", repr(summary))
        self.assertNotIn("transformer.safetensors", repr(summary))

    def test_malformed_or_overlong_station_values_are_dropped(self):
        manifest = self.stations()
        manifest["stations"]["output"] = "not-a-digest"
        manifest["pins"]["header_sha256"] = "A" * 64
        manifest["unexpected"] = "SECRET"
        summary = audit.project_object({"trials": [{"stations": manifest}]})["trials"][0]
        self.assertNotIn("output", summary["stations"]["stations"])
        self.assertNotIn("header_sha256", summary["stations"]["pins"])

    def test_attempt_sources_keep_all_twelve_staged_names(self):
        sources = {name: hashlib.sha256(name.encode()).hexdigest() for name in self.STAGED}
        sources["private-array.raw"] = "SECRET"
        projected = audit.project_object({"sources": sources})["sources"]
        self.assertEqual(set(projected), set(self.STAGED))


class NpuTest(unittest.TestCase):
    def test_both_true_model_spellings_with_explicit_zero_evidence(self):
        report = audit.parse_npu_info(npu_listing())
        self.assertEqual(report["device_count"], 8)
        self.assertTrue(report["healthy"])
        self.assertEqual(report["util_by_npu"], [0] * 8)
        self.assertEqual(report["compute_pid_count"], 0)

    def test_no_false_model_positives(self):
        for name in ("910", "910B", "910A2", "Ascend910A2", "Fake910A", "910A-extra"):
            with self.subTest(name=name), self.assertRaises(audit.AuditError):
                audit.parse_npu_info(npu_listing(model=name))

    def test_headerless_table_still_requires_all_eight_explicit_negatives(self):
        header = "| NPU     Chip  | Process id | Process name | Process memory(MB) |\n"
        self.assertEqual(audit.parse_npu_info(npu_listing().replace(header, ""))["compute_pid_count"], 0)
        for source in (npu_listing(omitted=7), npu_listing(busy=0)):
            with self.assertRaises(audit.AuditError):
                audit.parse_npu_info(source.replace(header, ""))

    def test_incomplete_or_ambiguous_npu_table(self):
        source = npu_listing()
        for text in ("", npu_listing(omitted=7), source.rsplit(BORDER, 1)[0],
                     source.replace("0 1273 / 13552", "- 1273 / 13552", 1),
                     source.replace("| 0 | 0000:00:00.0 | 0 1273 / 13552 0 / 32768 |\n", ""),
                     source.replace("found in NPU 7", "found in NPU 6"),
                     source.replace("| NPU     Chip  | Process id | Process name | Process memory(MB) |", "| broken header |"),
                     source.replace("0000:07:00.0", "0000:06:00.0"),
                     source + "Error from vendor tool\n"):
            with self.subTest(text_length=len(text)), self.assertRaises(audit.AuditError):
                audit.parse_npu_info(text)

    def test_reports_aggregate_only_when_busy(self):
        report = audit.parse_npu_info(npu_listing(busy=0, unhealthy=3, active=1))
        self.assertEqual(report["compute_pid_count"], 1)
        self.assertFalse(report["healthy"])
        self.assertEqual(report["util_by_npu"][1], 2)
        self.assertNotIn("unrelated_private_compute_command", repr(report))
        self.assertNotIn("456", repr(report))


class HostTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.home = base / "home"
        self.home.mkdir()
        self.root = self.home / ("h3-convrot-i8-" + RUN)
        self.proc = base / "proc"
        self.boot = self.proc / "sys/kernel/random/boot_id"
        self.boot.parent.mkdir(parents=True)
        self.boot.write_text(BOOT + "\n")
        self.unix = self.proc / "net/unix"
        self.unix.parent.mkdir()
        self.unix.write_bytes(b" ".join(audit.UNIX_HEADER) + b"\n")
        self.make_pid(1, "/", b"/sbin/init\0")
        self.npu_smi = base / "npu-smi"
        self.npu_smi.write_bytes(b"not runnable; subprocess is mocked")
        self.npu_smi.chmod(0o700)
        self.runtime = self.home / "h3-variants-437-copied-runtime"
        for d in ("site", "compiler", "fa"):
            (self.runtime / d).mkdir(parents=True)
        self.bridge = self.runtime / "fa/libfa910a.so"
        self.bridge.write_bytes(b"fixture; no ELF")
        self.pin = hashlib.sha256(self.bridge.read_bytes()).hexdigest()
        self.python = base / "venv/bin/python"
        self.python.parent.mkdir(parents=True)
        self.python.symlink_to(self.npu_smi)
        self.cann = base / "cann-9.2.0"
        self.cann.mkdir()
        self.env = self.cann / "set_env.sh"
        self.env.write_text("must never be sourced")
        for replacement in (
                patch.multiple(audit, HOME=self.home, PROC=self.proc, RUNTIME=self.runtime,
                               BRIDGE=self.bridge, BRIDGE_PIN=self.pin, PYTHON=self.python,
                               CANN_ROOT=self.cann, CANN_ENV=self.env, NPU_SMI=(self.npu_smi,)),
                patch.object(audit.os, "uname", return_value=SimpleNamespace(
                    sysname="Linux", machine="aarch64", nodename="ascend58")),
                patch.object(audit.time, "clock_gettime_ns", return_value=CLOCK)):
            replacement.start()
            self.addCleanup(replacement.stop)
        patch_run = patch.object(audit.subprocess, "run", return_value=SimpleNamespace(
            returncode=0, stderr=b"", stdout=npu_listing().encode()))
        self.smi = patch_run.start()
        self.addCleanup(patch_run.stop)

    def make_pid(self, num, cwd, cmdline):
        directory = self.proc / str(num)
        directory.mkdir()
        (directory / "cmdline").write_bytes(cmdline)
        if cwd is not None:
            (directory / "cwd").symlink_to(cwd)
        return directory

    def make_root(self):
        self.root.mkdir(mode=0o700)
        self.root.chmod(0o700)

    def record(self, name, value):
        file = self.root / name
        file.write_text(json.dumps(value))
        return hashlib.sha256(file.read_bytes()).hexdigest()

    def add_unix(self, path):
        with self.unix.open("ab") as f:
            f.write(b"0000000000000000: 00000002 00000000 00010000 0001 01 123 " + os.fsencode(path) + b"\n")

    def audit(self, mode="reconcile", run=RUN):
        result = audit.audit(mode, run)
        self.assertEqual(result["root"], str(self.root))
        return result

    def test_preflight_fixed_metadata_and_handoff_clock(self):
        def smi_checked(*args, **kwargs):
            audit.time.clock_gettime_ns.assert_not_called()
            return SimpleNamespace(returncode=0, stderr=b"", stdout=npu_listing().encode())

        self.smi.side_effect = smi_checked
        out = self.audit("preflight")
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["boot_id"], BOOT)
        self.assertEqual(out["boottime_ns"], CLOCK)
        self.assertEqual(out["paths"]["python"], str(self.python))
        self.assertEqual(out["npu_smi_path"], str(self.npu_smi))
        self.assertEqual(out["npu_smi_sha256"], hashlib.sha256(self.npu_smi.read_bytes()).hexdigest())
        self.assertEqual(out["bridge_sha256"], self.pin)
        self.assertEqual(out["cann_env_sha256"], hashlib.sha256(self.env.read_bytes()).hexdigest())
        self.assertEqual(out["llvm_candidates"], [])
        self.assertFalse(self.root.exists())
        self.assertEqual(self.smi.call_args.args[0], [str(self.npu_smi), "info"])
        self.assertNotIn("ASCEND_RT_VISIBLE_DEVICES", self.smi.call_args.kwargs["env"])

    def test_preflight_only_reports_in_cann_llvm_candidate(self):
        (self.cann / "bin").mkdir()
        (self.cann / "tools/bisheng_compiler/bin").mkdir(parents=True)
        tool = self.cann / "bin/llvm-objdump"
        tool.write_bytes(b"never execute this")
        tool.chmod(0o700)
        (self.cann / "tools/bisheng_compiler/bin/llvm-objdump").symlink_to(self.npu_smi)
        self.assertEqual(self.audit("preflight")["llvm_candidates"], [str(tool)])

    def test_preflight_refuses_dangling_root_and_bad_bridge_pin(self):
        self.bridge.write_bytes(b"changed")
        out = self.audit("preflight")
        self.assertIn("preflight:bridge_sha256_mismatch", out["errors"])
        self.root.symlink_to(self.home / "absent")
        out = self.audit("preflight")
        self.assertIn("preflight:root_already_exists", out["errors"])
        self.smi.assert_not_called()

    def test_host_gate_and_invalid_run_id(self):
        with patch.object(audit.os, "uname", return_value=SimpleNamespace(
                sysname="Linux", machine="x86_64", nodename="ascend58")):
            self.assertEqual(self.audit("preflight")["errors"], ["host_mismatch"])
        for text in ("../escape", "I820261207A01", "small", "abc12345\n", "a" * 25):
            result = audit.audit("reconcile", text)
            self.assertFalse(result["cleanup_safe"])
            self.assertEqual(result["errors"], ["usage"])
            self.assertIsNone(result["root"])
        self.smi.assert_not_called()

    def test_failed_npu_command_redacts_stderr_and_preflight_has_no_clock(self):
        self.smi.return_value.stderr = b"secret vendor error"
        out = self.audit("preflight")
        self.assertFalse(out["ok"])
        self.assertIsNone(out["boottime_ns"])
        self.assertIn("preflight:npu_smi_command_failed", out["errors"])
        self.assertNotIn("secret", repr(out))

    def test_reconcile_clean_with_missing_artifacts_is_distinct(self):
        self.make_root()
        out = self.audit()
        self.assertTrue(out["cleanup_safe"], out)
        self.assertTrue(all(row["exists"] is False for row in out["files"].values()))
        self.assertEqual(out["scoped_pids"], [])
        self.assertEqual(out["root_ipc"], [])
        self.assertEqual(out["unix_sockets"], [])

    def test_reconcile_hashes_and_safe_projection_only(self):
        self.make_root()
        attempt = self.record("attempt.json", {"pid": 178, "run_id": RUN, "boot_id": BOOT,
            "boottime_ns": 10, "scope": "single-kernel", "start_comment": COMMENT, "token": "SECRET"})
        receipt = self.record("receipt.json", {"phase": "finished", "completed": True,
            "exact_accumulator_match": True, "device_scope": {"device_id": 0, "path": "/private"},
            "error_type": "KnownClass", "error_code": 19, "error": "raw stack trace SECRET",
            "trials": [{"k": 256, "comparison": {"mismatch_count": 0}, "command": "SECRET"}]})
        launcher = self.record("launcher-result.json", {"exit_code": 0, "wall_s": 1.2,
            "timeout_marker": False, "no_replay": True, "stdout": "SECRET"})
        (self.root / "launch.json").write_bytes(b"ignored, not json")
        out = self.audit()
        self.assertTrue(out["cleanup_safe"], out)
        self.assertNotIn("SECRET", repr(out))
        self.assertNotIn("/private", repr(out))
        self.assertFalse(out["attempt_pid_present"])
        self.assertEqual(out["files"]["attempt.json"]["sha256"], attempt)
        self.assertEqual(out["files"]["attempt.json"]["summary"]["start_comment"], COMMENT)
        self.assertEqual(out["files"]["receipt.json"]["sha256"], receipt)
        self.assertEqual(out["files"]["receipt.json"]["summary"]["trials"], [
            {"k": 256, "comparison": {"mismatch_count": 0}}])
        self.assertEqual(out["files"]["launcher-result.json"]["sha256"], launcher)
        self.assertEqual(out["files"]["launcher-result.json"]["summary"]["wall_s"], 1.2)

    def test_actual_trial_transfer_abi_and_launch_fields_stay_bounded(self):
        self.make_root()
        operand = {"shape": [2, 16, 16], "dtype": "torch.int32", "format": 2, "bytes": 2048}
        launch = {"sequence": 1, "sentinel": 536870912, "launch_rc": 0, "sync_rc": 0, "words": 512,
                  "mismatching_i32_words": 0, "max_abs_i32_difference": 0, "sentinel_words_remaining": 0,
                  "sentinel_h2d_bytes": 2048, "sentinel_h2d_and_sync_wall_s": 0.1,
                  "launch_and_sync_wall_s": 0.2, "readback_wall_s": 0.3, "readback_d2h_bytes": 2048,
                  "got_i32_mn_sha256": "a" * 64, "expected_i32_mn_sha256": "a" * 64,
                  "signed_witness_match": True, "exact_accumulator_match": True}
        trial = {"shape_mkn": [16, 2048, 32], "explicit_five_gm_abi_verified": True,
                 "object_sha256": "b" * 64, "mmad_instruction_lines": 1, "writeback_instruction_lines": 1,
                 "staging_h2d_payload_bytes": 98368, "staging_h2d_wall_s": 0.2,
                 "peak_allocated_bytes": 1048576, "peak_reserved_bytes": 2097152,
                 "operands": [operand] * 5, "launches": [launch, dict(launch, sequence=2)]}
        receipt = {"schema": "h3.convrot.integer_probe/v1", "device_scope": "Ascend910A/physical0",
                   "process_math_modes_restored": True, "original_modes": [False, False, True],
                   "trials": [trial]}
        self.record("receipt.json", receipt)
        self.assertEqual(self.audit()["files"]["receipt.json"]["summary"], receipt)
        for key, limit in (("operands", 5), ("launches", 2)):
            bad = dict(trial, **{key: [{}] * (limit + 1)})
            self.record("receipt.json", dict(receipt, trials=[bad]))
            self.assertIn("receipt.json:artifact_list_shape", self.audit()["errors"])
        self.record("receipt.json", dict(receipt, device_scope="Ascend910A/other/private"))
        self.assertNotIn("device_scope", self.audit()["files"]["receipt.json"]["summary"])

    def test_reconcile_rejects_invalid_or_unanchored_root(self):
        out = self.audit()
        self.assertFalse(out["root_exists"])
        self.assertFalse(out["cleanup_safe"])
        self.root.symlink_to(self.home)
        self.assertFalse(self.audit()["cleanup_safe"])
        self.root.unlink()
        self.root.mkdir(mode=0o755)
        self.root.chmod(0o755)
        self.assertFalse(self.audit()["cleanup_safe"])
        self.root.chmod(0o700)
        with patch.object(audit.os, "geteuid", return_value=os.geteuid() + 1):
            self.assertFalse(self.audit()["cleanup_safe"])

    def test_reconcile_rejects_symlink_hardlink_oversize_and_bad_json(self):
        self.make_root()
        p = self.root / "attempt.json"
        for bad in (b'{"pid": true}', b'{"pid":1,"pid":2}', b'{"pid":1,"raw":NaN}',
                    b'{"pid":1,"run_id":"anotherrun"}', b'{"pid":1,"boot_id":"another"}', b'{SECRET',
                    b'"not an object"', b' ' * (audit.MAX_JSON + 1)):
            with self.subTest(size=len(bad)):
                p.write_bytes(bad)
                out = self.audit()
                self.assertFalse(out["cleanup_safe"], out)
                self.assertNotIn("SECRET", repr(out))
        p.unlink()
        p.symlink_to(self.bridge)
        self.assertFalse(self.audit()["cleanup_safe"])
        p.unlink()
        os.link(self.bridge, p)
        self.assertFalse(self.audit()["cleanup_safe"])

    def test_pid_and_scope_from_cwd_argv_with_prefix_boundary(self):
        self.make_root()
        self.record("attempt.json", {"pid": 123})
        self.make_pid(123, "/", b"unrelated_process_secret\0")
        self.make_pid(211, str(self.root / "deleted-dir") + " (deleted)", b"/some/path\0")
        self.make_pid(212, "/", b"tool\0--dir=" + bytes(self.root) + b"/private\0")
        self.make_pid(213, "/", b"/bin/bash\0-c\0cd '" + bytes(self.root) + b"' && :\0")
        self.make_pid(214, str(self.root) + "other", b"tool\0" + bytes(self.root) + b"other\0")
        out = self.audit()
        self.assertFalse(out["cleanup_safe"], out)
        self.assertTrue(out["attempt_pid_present"])
        self.assertEqual(out["scoped_pids"], [211, 212, 213])
        self.assertNotIn("unrelated_process_secret", repr(out))
        self.assertNotIn("private", repr(out))

    def test_live_pid_unreadable_fails_closed(self):
        self.make_root()
        self.make_pid(100, None, b"not_a_kernel_thread\0")
        out = self.audit()
        self.assertFalse(out["cleanup_safe"])
        self.assertIn("proc:proc_scan_incomplete", out["errors"])
        self.assertNotIn("not_a_kernel_thread", repr(out))

    def test_kernel_thread_has_no_userspace_cwd(self):
        self.make_root()
        proc = self.make_pid(100, None, b"")
        (proc / "stat").write_bytes(b"100 (kthreadd) S 0 0 0 0 -1 2097152 0 0 0\n")
        out = self.audit()
        self.assertTrue(out["cleanup_safe"], out)

    def test_ipc_residue_is_root_scoped_and_read_only(self):
        self.make_root()
        (self.root / "sub").mkdir()
        fifo = self.root / "sub/guard.fifo"
        os.mkfifo(fifo)
        self.add_unix(self.root / "deleted.sock")
        self.add_unix("@" + str(self.root / "abstract"))
        self.add_unix(str(self.root) + "-another/private-secret.sock")
        self.add_unix("/another/secret.sock")
        out = self.audit()
        self.assertFalse(out["cleanup_safe"], out)
        self.assertEqual(out["root_ipc"], [{"path": str(fifo), "type": "fifo"}])
        self.assertEqual(out["unix_sockets"], [str(self.root / "deleted.sock"), "@" + str(self.root / "abstract")])
        self.assertNotIn("secret.sock", repr(out))
        self.assertTrue(fifo.exists())

    def test_unix_parse_error_and_busy_npu_fail_closed(self):
        self.make_root()
        self.unix.write_bytes(b"private malformed table")
        self.smi.return_value.stdout = npu_listing(busy=0).encode()
        out = self.audit()
        self.assertFalse(out["cleanup_safe"], out)
        self.assertIn("npu:npu_busy", out["errors"])
        self.assertIn("unix:unix_table_shape", out["errors"])
        self.assertEqual(out["npu"]["compute_pid_count"], 1)
        self.assertNotIn("private", repr(out))


class StdinTest(unittest.TestCase):
    def test_python_isolated_stdin_contract_never_reaches_hardware(self):
        source = Path(audit.__file__).read_bytes()
        proc = subprocess.run([sys.executable, "-I", "-B", "-", "reconcile", "../forbidden"],
                              input=source, capture_output=True, check=False)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stderr, b"")
        self.assertEqual(len(proc.stdout.splitlines()), 1)
        self.assertFalse(json.loads(proc.stdout)["cleanup_safe"])


if __name__ == "__main__":
    unittest.main()
