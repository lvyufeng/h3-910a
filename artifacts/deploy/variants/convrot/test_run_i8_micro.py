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
       ", ".join(f'__gm__ {dt}* __restrict__ {name}' for name, dt in zip(p.ENTRY_NAMES, ("int8_t",) * 4 + ("int32_t",))) + ''' ) {
  copy_gm_to_cbuf(l1a, (__gm__ int8_t *) x_gm, 0, 1, 128, 0, 0);
  copy_gm_to_cbuf(l1b, (__gm__ int8_t *) w_gm, 0, 1, 256, 0, 0);
  mad((__cc__ int32_t *) c, (__ca__ int8_t *) a, (__cb__ int8_t *) b, 16, 256, 32, 0);
  copy_matrix_cc_to_ubuf((__ubuf__ int32_t *) ub, (__cc__ int32_t *) c, 0, 1, 2);
  copy_ubuf_to_gm((__gm__ int32_t *) y_gm, (__ubuf__ int32_t *) ub, 0, 1, 64, 0, 0);
}''')
WORDS = (0x01020304, 0x05060708, 0x0A0B0C0D, 0x0E0F1011)
DIS = ('k.o: file format elf64-hiipu\nDisassembly of section .text:\n00000000 <LOCAL_ALIAS_AT_ENTRY>:\n'
       '       0:    01020304   MMAD.s8 x0 x1\n       4:    05060708   MOV_L0C32_TO_UB x0 x1\n'
       '       8:    0a0b0c0d   MOV_UB_TO_OUT x0 x1\n       c:    0e0f1011   NOP\n')
EXPECTED_INSTRUCTIONS = {"mmad_instruction_lines": 1, "writeback_instruction_lines": 1,
                         "ub_to_gm_instruction_lines": 1, "elf_kernel_text_bytes": 16}


def device_fixture():
    # Synthetic layout with real section/symbol structure, not instructions
    # from a deployed binary. No native tools are used by these tests.
    names = b"\0.text\0.symtab\0.shstrtab\0.strtab\0"
    function = b"\0" + SYMBOL.encode("ascii") + b"\0"
    sections = [
        (0,) * 10,
        (names.index(b".text"), 1, 6, 0, 176, 16, 0, 0, 4, 0),
        (names.index(b".symtab"), 2, 0, 0, 192, 48, 4, 1, 8, 24),
        (names.index(b".shstrtab"), 3, 0, 0, 240, len(names), 0, 0, 1, 0),
        (names.index(b".strtab"), 3, 0, 0, 280, len(function), 0, 0, 1, 0),
    ]
    obj = bytearray(384 + 64 * len(sections))
    obj[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HHIQQQIHHHHHH", obj, 16, 2, 0x1029, 1, 0, 64, 384, 0x860000, 64, 56, 2, 64, len(sections), 3)
    struct.pack_into("<4I", obj, 176, *WORDS)
    struct.pack_into("<IBBHQQ", obj, 216, 1, 0x12, 0, 1, 0, 16)
    obj[240:240 + len(names)] = names
    obj[280:280 + len(function)] = function
    for i, section in enumerate(sections):
        struct.pack_into("<IIQQQQIIQQ", obj, 384 + 64 * i, *section)
    return bytes(obj)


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
        self.obj = device_fixture()
        self.metadata = dict(binFileName=NAME, binFileSuffix=".o", kernelName=SYMBOL, coreType="AiCore", blockDim=1,
                             magic="RT_DEV_BINARY_MAGIC_ELF", opParaSize=0, sha256=p.digest(self.obj), parameters=[None] * 5)

    def test_object_identity_and_workspace_rejection(self):
        self.assertEqual(p.prove_metadata(self.obj, self.metadata, NAME), SYMBOL)
        for fields in ({"blockDim": True}, {"kernelName": "other"}, {"sha256": "a" * 64}, {"opParaSize": 32},
                       {"parameters": [None] * 4}, {"workspace": {"num": 1, "size": [64]}}):
            with self.subTest(fields=fields), self.assertRaises(p.Stop):
                p.prove_metadata(self.obj, self.metadata | fields, NAME)

    def test_elf_proves_exact_device_executable_and_unique_bounded_entry(self):
        self.assertEqual(p.device_kernel_span(self.obj, SYMBOL), p.KernelSpan(0, 176, 16))
        for offset, size, replacement in ((16, 2, 1), (18, 2, 183), (48, 4, 0), (40, 8, 1024),
                                           (220, 1, 0x02), (222, 2, 2), (224, 8, 4), (232, 8, 15)):
            altered = self.obj[:offset] + replacement.to_bytes(size, "little") + self.obj[offset + size:]
            with self.subTest(offset=offset), self.assertRaises(p.Stop):
                p.device_kernel_span(altered, SYMBOL)
        with self.assertRaisesRegex(p.Stop, "elf_kernel_entry_not_proven"):
            p.device_kernel_span(self.obj, "wrong_kernel__kernel0")

    def test_signature_requires_the_real_entry_and_typed_fifth_slot(self):
        self.assertTrue(p.prove_generated_signature(CCE, SYMBOL))
        for bad in (f"/* {CCE} */", CCE.replace(f"{SYMBOL}(", "other("),
                    CCE.replace("int32_t", "float"), CCE.replace("int8_t", "uint8_t"),
                    CCE.replace("abi_aux1_gm", "y_gm").replace("int32_t* __restrict__ y_gm", "int32_t* __restrict__ abi_aux1_gm"),
                    CCE.replace(", __gm__ int8_t* __restrict__ abi_aux0_gm", ""), CCE.replace(") {", ");")):
            with self.subTest(bad=bad):
                self.assertFalse(p.prove_generated_signature(bad, SYMBOL))

    def test_signed_source_cube_full_writeback_and_unused_aux(self):
        self.assertTrue(p.prove_generated_integer_flow(CCE, SYMBOL))
        for bad in (CCE.replace("__ca__ int8_t", "__ca__ uint8_t"),
                    CCE.replace("copy_ubuf_to_gm(", "drop_output("),
                    CCE.replace("(__gm__ int8_t *) w_gm", "(__gm__ int8_t *) abi_aux0_gm"),
                    CCE.replace("__ubuf__ int32_t *) ub", "__ubuf__ float *) ub")):
            with self.subTest(bad=bad):
                self.assertTrue(p.prove_generated_signature(bad, SYMBOL))
                self.assertFalse(p.prove_generated_integer_flow(bad, SYMBOL))

    def test_disassembly_uses_elf_span_and_exact_signed_instruction_tokens(self):
        span = p.device_kernel_span(self.obj, SYMBOL)
        self.assertEqual(p.instruction_evidence(DIS, span, self.obj), EXPECTED_INSTRUCTIONS)
        for bad in (DIS.replace("elf64-hiipu", "elf64-littleaarch64"), DIS.replace(".text:", ".data:"),
                    DIS.replace("MMAD.s8", "MMAD.f16"), DIS.replace("MMAD.s8", "MMAD"),
                    DIS.replace("0:    01020304", "10:    01020304"),
                    DIS.replace("01020304", "00000000"), DIS.replace("MMAD.s8", "NOP // MMAD.s8"),
                    DIS.replace("MOV_L0C32_TO_UB", "MOV_OUT_TO_L1"), DIS.replace("MOV_UB_TO_OUT", "NOP"),
                    DIS.replace("MOV_UB_TO_OUT", "MOV_UB_TO_OUTSIDE"),
                    DIS.replace("c:    0e0f1011   NOP", "c:    0e0f1011   MMAD.s8")):
            with self.subTest(bad=bad), self.assertRaises(p.Stop):
                p.instruction_evidence(bad, span, self.obj)

    @unittest.skipUnless(hasattr(os, "memfd_create"), "Linux memfd required")
    def test_sealed_object_binds_inspection_and_registration_bytes(self):
        with p.sealed_kernel_object(self.obj) as (fd, path):
            self.assertEqual(Path(path).read_bytes(), self.obj)
            with self.assertRaises(PermissionError):
                os.pwrite(fd, b"x", 0)
            with self.assertRaises(PermissionError):
                os.ftruncate(fd, len(self.obj) - 1)
        with self.assertRaises(OSError):
            os.fstat(fd)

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
            obj.write_bytes(b"compiled elf fixture")
            obj.chmod(0o640)
            # Observed CANN mode: still private under the 0700 run root.
            self.assertEqual(p.read_generated(obj, 64, root=root), b"compiled elf fixture")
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
            size = len(self.obj)
            with self.assertRaisesRegex(p.Stop, "invalid_generated_path"):
                p.read_generated(root / ".." / actual.name, size, root=root)
            with self.assertRaisesRegex(p.Stop, "invalid_generated_path"):
                p.read_generated(actual, size, root=root)
            alias = root / "alias"
            alias.symlink_to(parent, target_is_directory=True)
            with self.assertRaises(OSError):
                p.read_generated(alias / actual.name, size, root=root)
            symlink = root / "symlink.o"
            symlink.symlink_to(actual)
            hard = root / "hard.o"
            os.link(actual, hard)
            writable = root / "writable.o"
            writable.write_bytes(self.obj)
            writable.chmod(0o666)
            for path in (symlink, hard, writable):
                with self.subTest(path=path.name), self.assertRaisesRegex(p.Stop, "uncontrolled_or_unbounded_generated_file"):
                    p.read_generated(path, size, root=root)
            writable.chmod(0o644)
            with self.assertRaisesRegex(p.Stop, "uncontrolled_or_unbounded_generated_file"):
                p.read_generated(writable, size - 1, root=root)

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
                            with self.assertRaisesRegex(p.Stop, "generated_five_gm_or_integer_flow_not_proven"):
                                with p.build_kernel(emitter, None, 256, "/not-an-executable", row):
                                    self.fail("must not yield an object for registration")
                            mock_dump.assert_not_called()
                            self.assertNotIn("explicit_five_gm_abi_verified", row)
                        else:
                            with p.build_kernel(emitter, None, 256, "/not-an-executable", row) as (path, sym):
                                self.assertEqual(sym, SYMBOL)
                                self.assertEqual(Path(path).read_bytes(), self.obj)
                                mock_dump.assert_called_once()
                                fd, = mock_dump.call_args.kwargs["pass_fds"]
                                self.assertEqual(path, f"/proc/self/fd/{fd}")
                                self.assertEqual(mock_dump.call_args.args[0][-1], path)
                                self.assertTrue(row["explicit_five_gm_abi_verified"])
                                self.assertFalse(row["registered_from_sealed_bytes"])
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
