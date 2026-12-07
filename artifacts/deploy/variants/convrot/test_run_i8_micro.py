"""Standard-library checks only; never import a device backend or a compiler."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import os
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import run_i8_micro as p
else:
    import run_i8_micro as p

BOOT = "12345678-1234-1234-1234-123456789abc"
NAME = "h3_convrot_i8_m16_k256_n32"
SYMBOL = NAME + "__kernel0"
CCE = (f'extern "C" __global__ __aicore__ void {SYMBOL}(' +
       ", ".join(f'__gm__ {dt}* __restrict__ {name}' for name, dt in zip(p.ENTRY_NAMES, ("int8_t",) * 4 + ("int32_t",))) + ') { }')
DIS = (f'k.o: file format elf64-hiipu\nDisassembly of section .text:\n00000000 <{SYMBOL}>:\n'
       '       0:    00 00 00 00   MMAD x0 x1\n       4:    00 00 00 00   MOV_L0C32_TO_UB x0 x1\n')


class Gate(unittest.TestCase):
    def setUp(self):
        start = datetime(2026, 12, 7, 7, 20, 0, tzinfo=timezone.utc)
        self.boot_value = 900 * p.NS
        self.pins = {name: f"{i:064x}" for i, name in enumerate(p.SOURCES)}
        self.data = {"scope": p.SCOPE, "run_id": p.RUN_ID, "project_in_progress_verified": True,
                     "start_comment": "https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-12345",
                     "sources": self.pins.copy(), "bridge_sha256": p.BRIDGE_SHA, "cann_env_sha256": "a" * 64,
                     "lease": {"host": "ts-58", "pool": "dormant", "note": "#30:" + p.RUN_ID,
                               "claimed_at": start.isoformat(), "expires_at": (start + timedelta(minutes=40)).isoformat()},
                     "clock": {"controller_verified_at": (start + timedelta(seconds=12)).isoformat(),
                               "target_boot_id": BOOT, "target_boottime_ns": self.boot_value}}

    def check(self, v=None, age=4, boot=BOOT):
        return p.check_execution_gate(self.data if v is None else v,
                                      boot_id=boot, now_ns=self.boot_value + age * p.NS, source_hashes=self.pins)

    def test_valid_gate_deducts_full_target_age(self):
        self.assertEqual(self.check()["lease_remaining_lower_bound_ns"], (2400 - 12 - 4) * p.NS)
        self.assertEqual(self.check()["handoff_age_ns"], 4 * p.NS)

    def test_stale_future_and_reboot_refuse(self):
        for age in (-1, 91):
            with self.subTest(age=age), self.assertRaisesRegex(p.Stop, "expired_or_future_handoff"):
                self.check(age=age)
        with self.assertRaisesRegex(p.Stop, "wrong_target_clock"):
            self.check(boot="f" + BOOT[1:])

    def test_expired_near_expiry_or_forged_ttl_refuse(self):
        b = datetime.fromisoformat(self.data["lease"]["expires_at"])
        self.data["clock"]["controller_verified_at"] = (b - timedelta(seconds=423)).isoformat()
        with self.assertRaisesRegex(p.Stop, "insufficient_lease_time"):
            self.check()
        self.data["clock"]["controller_verified_at"] = b.isoformat()
        with self.assertRaisesRegex(p.Stop, "inactive_or_wrong_ttl"):
            self.check()
        self.data["lease"]["expires_at"] = (b + timedelta(minutes=2)).isoformat()
        with self.assertRaisesRegex(p.Stop, "inactive_or_wrong_ttl"):
            self.check()

    def test_different_task_source_or_issue_refuse(self):
        for section, key, value, error in (("lease", "note", "#28:larry", "wrong_lease"),
                                            ("lease", "pool", "ci", "wrong_lease"),
                                            ("sources", "quant_oracle.py", "0" * 64, "source_pin_mismatch"),
                                            (None, "start_comment", "https://github.com/lvyufeng/h3-910a/issues/28#issuecomment-1", "wrong_issue_binding"),
                                            (None, "project_in_progress_verified", 1, "wrong_scope_or_project")):
            data = deepcopy(self.data)
            (data if section is None else data[section])[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(p.Stop, error):
                self.check(data)


class KernelABI(unittest.TestCase):
    def setUp(self):
        obj = bytearray(64)
        obj[:6] = b"\x7fELF\x02\x01"
        struct.pack_into("<HH", obj, 16, 1, 0x1029)
        self.obj = bytes(obj)
        self.metadata = dict(binFileName=NAME, binFileSuffix=".o", kernelName=SYMBOL, coreType="AiCore", blockDim=1,
                             magic="RT_DEV_BINARY_MAGIC_ELF", opParaSize=0, sha256=p.digest(self.obj), parameters=[None] * 5)

    def test_object_identity_host_stub_and_workspace_rejection(self):
        self.assertEqual(p.prove_metadata(self.obj, self.metadata, NAME), SYMBOL)
        for fields in ({"blockDim": True}, {"kernelName": "other"}, {"sha256": "a" * 64}, {"opParaSize": 32},
                       {"parameters": [None] * 4}, {"workspace": {"num": 1, "size": [64]}}):
            with self.subTest(fields=fields), self.assertRaises(p.Stop):
                p.prove_metadata(self.obj, self.metadata | fields, NAME)
        stub = self.obj[:18] + struct.pack("<H", 183) + self.obj[20:]
        with self.assertRaises(p.Stop):
            p.prove_metadata(stub, self.metadata | {"sha256": p.digest(stub)}, NAME)

    def test_signature_requires_the_real_entry_and_typed_fifth_slot(self):
        self.assertTrue(p.prove_generated_signature(CCE, SYMBOL))
        for bad in (f"/* {CCE} */", CCE.replace(f"{SYMBOL}(", "other("),
                    CCE.replace("int32_t", "float"), CCE.replace("int8_t", "uint8_t"),
                    CCE.replace("abi_aux1_gm", "y_gm").replace("int32_t* __restrict__ y_gm", "int32_t* __restrict__ abi_aux1_gm"),
                    CCE.replace(", __gm__ int8_t* __restrict__ abi_aux0_gm", ""), CCE.replace(") {", ");")):
            with self.subTest(bad=bad):
                self.assertFalse(p.prove_generated_signature(bad, SYMBOL))

    def test_only_instructions_in_the_named_device_entry(self):
        self.assertEqual(p.instruction_evidence(DIS, SYMBOL), {"mmad_instruction_lines": 1, "writeback_instruction_lines": 1})
        for bad in (DIS.replace("elf64-hiipu", "elf64-littleaarch64"), DIS.replace(SYMBOL, "other"),
                    DIS.replace("0:    00", "not an instruction: 00"), DIS.replace("MOV_L0C32_TO_UB", "MOV_OUT_TO_L1"),
                    DIS.replace("       0:", "00000000 <other>:\n       0:")):
            with self.subTest(bad=bad), self.assertRaises(p.Stop):
                p.instruction_evidence(bad, SYMBOL)

    def test_exclusive_outputs_and_symlinks_refused(self):
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "test"
            p.write_new(a, b"receipt")
            with self.assertRaises(FileExistsError):
                p.write_new(a, b"cannot overwrite")
            self.assertEqual(p.read_small(a, 20, private=True), b"receipt")
            b = a.with_name("alias")
            b.symlink_to(a)
            with self.assertRaisesRegex(p.Stop, "noncanonical_input"):
                p.read_small(b, 20)

    def test_generated_read_bits_are_safe_only_inside_owned_private_root(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            work = root / "kernel_meta"
            work.mkdir(mode=0o755)
            obj = work / "tile.o"
            obj.write_bytes(self.obj)
            obj.chmod(0o644)
            # A generated 0644 object with a 0700 ancestor is private.
            self.assertEqual(p.read_generated(obj, 64, root=root), self.obj)
            # The same permission bits are still refused for a staged source/gate.
            with self.assertRaisesRegex(p.Stop, "nonprivate_input"):
                p.read_small(obj, 64, private=True)
            root.chmod(0o755)
            with self.assertRaisesRegex(p.Stop, "nonprivate_generated_root"):
                p.read_generated(obj, 64, root=root)
            root.chmod(0o700)
            work.chmod(0o775)
            with self.assertRaisesRegex(p.Stop, "uncontrolled_generated_directory"):
                p.read_generated(obj, 64, root=root)

    def test_generated_reads_refuse_links_writable_and_unbounded_files(self):
        with tempfile.TemporaryDirectory() as d:
            parent = Path(d).resolve()
            root = parent / "private"
            root.mkdir(mode=0o700)
            actual = parent / "tile.o"
            actual.write_bytes(self.obj)
            with self.assertRaisesRegex(p.Stop, "invalid_generated_path"):
                p.read_generated(root / ".." / actual.name, 64, root=root)
            with self.assertRaisesRegex(p.Stop, "invalid_generated_path"):
                p.read_generated(actual, 64, root=root)
            alias = root / "alias"
            alias.symlink_to(parent, target_is_directory=True)
            with self.assertRaises(OSError):
                p.read_generated(alias / actual.name, 64, root=root)
            symlink = root / "symlink.o"
            symlink.symlink_to(actual)
            hard = root / "hard.o"
            os.link(actual, hard)
            writable = root / "writable.o"
            writable.write_bytes(self.obj)
            writable.chmod(0o666)
            for path, cap in ((symlink, 64), (hard, 64), (writable, 64), (writable, 63)):
                with self.subTest(path=path.name, cap=cap), self.assertRaisesRegex(p.Stop, "uncontrolled_or_unbounded_generated_file"):
                    p.read_generated(path, cap, root=root)
            writable.chmod(0o644)
            with self.assertRaisesRegex(p.Stop, "uncontrolled_or_unbounded_generated_file"):
                p.read_generated(writable, 63, root=root)

    def test_cce_artifacts_in_private_root_still_require_typed_abi_and_device_evidence(self):
        # Pure fixture: the emitter and disassembler are both fakes, and no
        # production SDK, native object, or device backend is loaded.
        for good in (True, False):
            with self.subTest(good=good), tempfile.TemporaryDirectory() as d:
                root = Path(d).resolve()
                prior_cwd = Path.cwd()

                def fake_build(**kwargs):
                    self.assertEqual(kwargs["kernel_name"], NAME)
                    self.assertTrue(kwargs["config"]["save_temp_cce_file"])
                    meta = Path.cwd() / "kernel_meta"
                    meta.mkdir(mode=0o755)
                    contents = {NAME + ".o": self.obj, NAME + ".json": json.dumps(self.metadata).encode(),
                                NAME + ".cce": (CCE if good else CCE.replace("int32_t", "float")).encode()}
                    for name, raw in contents.items():
                        path = meta / name
                        path.write_bytes(raw)
                        path.chmod(0o644)

                emitter = SimpleNamespace(emit_kernel=lambda tik, k: (SimpleNamespace(BuildCCE=fake_build), NAME, (0,) * 4, (0,)))
                row = {"launches": []}
                try:
                    with patch.object(p, "ROOT", root), patch.object(p.subprocess, "run", return_value=SimpleNamespace(
                            returncode=0, stdout=DIS.encode())) as mock_dump:
                        if not good:
                            with self.assertRaisesRegex(p.Stop, "generated_five_gm_signature_not_proven"):
                                p.build_kernel(emitter, None, 256, "/not-an-executable", row)
                            mock_dump.assert_not_called()
                            self.assertNotIn("explicit_five_gm_abi_verified", row)
                        else:
                            path, sym = p.build_kernel(emitter, None, 256, "/not-an-executable", row)
                            self.assertEqual((path.name, sym), (NAME + ".o", SYMBOL))
                            mock_dump.assert_called_once()
                            self.assertTrue(row["explicit_five_gm_abi_verified"])
                        self.assertTrue(row["build_cce_returned"])
                        self.assertEqual(row["object_sha256"], p.digest(self.obj))
                        self.assertEqual(row["launches"], [])
                finally:
                    os.chdir(prior_cwd)

    def test_describe_and_wrong_host_do_not_load_native_runtime(self):
        args = [sys.executable, "-B", "-S", str(Path(p.__file__).resolve())]
        yes = subprocess.run([*args, "--describe"], capture_output=True, text=True, timeout=5, check=True)
        self.assertIn('"not_executed": true', yes.stdout)
        if os.uname().nodename != p.HOST:
            no = subprocess.run([*args, "--diagnostic-only"], capture_output=True, text=True, timeout=5)
            self.assertNotEqual(no.returncode, 0)
            self.assertIn("wrong_host", no.stderr)
            self.assertNotIn("ModuleNotFoundError", no.stderr)


if __name__ == "__main__":
    unittest.main()
