"""Read-only ascend58 handoff evidence; transport this source to Python stdin.

    python -I -B - preflight i820261207a01
    python -I -B - reconcile i820261207a01

One JSON object on stdout; 0 means the requested gate passed, 1 means it
failed, 2 means invalid CLI. Evidence is a snapshot, never launch or cleanup
permission. No shell, CANN sourcing, imports of runtime code, or writes.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

HOST = "ascend58"
HOME = Path("/home")
PROC = Path("/proc")
RUNTIME = HOME / "h3-variants-437-copied-runtime"
PYTHON = HOME / "h3-variants-21-cpython-20261130/venv/bin/python"
CANN_ROOT = Path("/usr/local/Ascend/cann-9.2.0")
CANN_ENV = CANN_ROOT / "set_env.sh"
BRIDGE = RUNTIME / "fa/libfa910a.so"
BRIDGE_PIN = "bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043"
NPU_SMI = tuple(map(Path, ("/usr/local/sbin/npu-smi", "/usr/bin/npu-smi",
                          "/usr/local/bin/npu-smi", "/usr/local/Ascend/driver/tools/npu-smi",
                          "/usr/local/Ascend/driver/bin/npu-smi")))
LLVM_CANDIDATES = tuple(base + "/llvm-objdump" for base in (
    "bin", "compiler/ccec_compiler/bin", "aarch64-linux/ccec_compiler/bin", "aarch64-linux/bin",
    "tools/ccec_compiler/bin", "aarch64-linux/llvm/bin", "tools/bisheng_compiler/bin",
    "aarch64-linux/tools/bisheng_compiler/bin",
))

RUN_ID = re.compile(r"[a-z0-9]{8,24}")
BOOT_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
FILES = ("attempt.json", "receipt.json", "launcher-result.json")
DEVICES = set(range(8))
MAX_JSON = 64 * 1024
MAX_CMDLINE = 4 * 1024 * 1024
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
FILE_FLAGS = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC


class AuditError(Exception):
    """Only caller-selected constant codes may be exposed."""


def ensure(condition, code):
    if not condition:
        raise AuditError(code)


def fingerprint(st):
    return (st.st_dev, st.st_ino, st.st_mode, st.st_uid, st.st_nlink,
            st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def at_stat(fd, name):
    return os.stat(name, dir_fd=fd, follow_symlinks=False)


def optional_stat(fd, name):
    try:
        return at_stat(fd, name)
    except FileNotFoundError:
        return None


def read_fd(fd, limit, code):
    # A byte beyond the bound distinguishes EOF from a truncated read.
    with os.fdopen(fd, "rb") as stream:
        data = stream.read(limit + 1)
    ensure(len(data) <= limit, code)
    return data


def fixed_sha(path, limit, *, executable=False):
    # The explicitly named installed files may be package/venv symlinks.
    # Only the opened regular file is hashed, with no executable inspection.
    before = path.stat()
    ensure(stat.S_ISREG(before.st_mode) and 0 < before.st_size <= limit, "file_metadata")
    ensure(not executable or os.access(path, os.X_OK), "file_not_executable")
    with open(path, "rb", opener=lambda p, f: os.open(p, f | os.O_NONBLOCK | os.O_CLOEXEC)) as stream:
        ensure(fingerprint(os.fstat(stream.fileno())) == fingerprint(before), "file_changed")
        digest = hashlib.sha256()
        size = 0
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(chunk)
            ensure(size <= limit, "file_changed")
            digest.update(chunk)
        ensure(size == before.st_size and fingerprint(path.stat()) == fingerprint(before), "file_changed")
    return digest.hexdigest()


BORDER = re.compile(r"\+(?:[-=]+\+)+")
BUS = re.compile(r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]")
NUMBER = re.compile(r"[0-9]{1,10}")


def parse_npu_info(output):
    """Recognize both tables, including explicit process coverage for each NPU."""
    ensure(len(output) <= 256 * 1024 and output.endswith("\n"), "npu_output_shape")
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    ensure(len(lines) >= 2 and BORDER.fullmatch(lines[0]) and BORDER.fullmatch(lines[-1]), "npu_output_shape")
    rows = []
    for line in lines:
        if BORDER.fullmatch(line):
            continue
        ensure(line.startswith("|") and line.endswith("|"), "npu_output_shape")
        rows.append([" ".join(part.split()) for part in line[1:-1].split("|")])
    ensure(len(rows) >= 22 and len(rows[0]) == 1 and
           re.fullmatch(r"npu-smi [0-9.]+ Version:\s*[0-9.]+", rows[0][0], re.I), "npu_header")
    ensure(len(rows[1]) == len(rows[2]) == 3 and rows[1][:2] == ["NPU Name", "Health"] and
           rows[2][:2] == ["Chip", "Bus-Id"] and rows[2][2].lower().startswith("aicore(%) "), "npu_header")
    devices = {}
    buses = set()
    for i in range(3, 19, 2):
        top, chip = rows[i:i + 2]
        ensure(len(top) == len(chip) == 3, "npu_device_row")
        match = re.fullmatch(r"([0-7]) (910A|Ascend910A)", top[0])
        ensure(match is not None, "npu_model_or_id")
        idx = int(match[1])
        bus = chip[1].lower()
        util = chip[2].split(" ")[0]
        ensure(idx not in devices and bus not in buses and BUS.fullmatch(bus) and
               NUMBER.fullmatch(chip[0]) and NUMBER.fullmatch(util) and int(util) <= 100 and
               bool(top[1]) and bool(top[2]), "npu_device_row")
        buses.add(bus)
        devices[idx] = (match[2], top[1] == "OK", int(util), int(chip[0]))
    ensure(set(devices) == DEVICES, "npu_device_coverage")
    process_rows = rows[19:]
    header = ["npu chip", "process id", "process name", "process memory(mb)"]
    has_header = [s.lower() for s in process_rows[0]] == header
    # Some versions omit the empty process header. In that case only eight
    # explicit per-card negatives qualify; never treat a missing table as idle.
    if has_header:
        process_rows = process_rows[1:]
    idle = set()
    busy = set()
    pids = set()
    for row in process_rows:
        if len(row) == 1:
            match = re.fullmatch(r"No running processes found in NPU ([0-7])", row[0])
            ensure(match is not None, "npu_process_row")
            idx = int(match[1])
            ensure(idx not in idle and idx not in busy, "npu_process_overlap")
            idle.add(idx)
        else:
            ensure(has_header and len(row) == 4, "npu_process_row")
            match = re.fullmatch(r"([0-7]) ([0-9]{1,10})", row[0])
            ensure(match is not None and NUMBER.fullmatch(row[1]) and int(row[1]) > 0 and
                   bool(row[2]) and NUMBER.fullmatch(row[3]), "npu_process_row")
            idx = int(match[1])
            ensure(idx not in idle and int(match[2]) == devices[idx][3], "npu_process_overlap")
            busy.add(idx)
            pids.add(int(row[1]))
    ensure(idle | busy == DEVICES, "npu_process_coverage")
    return {
        "device_count": len(devices), "model_by_npu": [devices[i][0] for i in range(8)],
        "healthy": all(d[1] for d in devices.values()),
        "util_by_npu": [devices[i][2] for i in range(8)],
        "compute_pid_count": len(pids),
    }


def record_npu(out):
    for path in NPU_SMI:
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        break
    else:
        raise AuditError("npu_smi_missing")
    before = fingerprint(path.stat())
    out["npu_smi_path"] = str(path)
    out["npu_smi_sha256"] = fixed_sha(path, 256 * 1024**2, executable=True)
    ensure(fingerprint(path.stat()) == before, "npu_smi_changed")
    # No inherited visibility filters, PATH lookup, CANN env, or child kill;
    # the caller owns the outer deadline.
    proc = subprocess.run([str(path), "info"], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd="/",
                          env={"LC_ALL": "C", "PATH": "/usr/sbin:/usr/bin:/sbin:/bin"})
    ensure(fingerprint(path.stat()) == before, "npu_smi_changed")
    ensure(proc.returncode == 0 and not proc.stderr.strip(), "npu_smi_command_failed")
    npu = parse_npu_info(proc.stdout.decode("utf-8", errors="strict"))
    out["npu"] = npu
    ensure(npu["healthy"], "npu_unhealthy")
    ensure(not npu["compute_pid_count"] and not any(npu["util_by_npu"]), "npu_busy")


def record_clock(out):
    path = PROC / "sys/kernel/random/boot_id"
    boot = read_fd(os.open(path, FILE_FLAGS), 64, "boot_id_invalid").decode("ascii").strip()
    ensure(BOOT_UUID.fullmatch(boot) is not None, "boot_id_invalid")
    out["boot_id"] = boot
    out["boottime_ns"] = time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def record_runtime(out):
    for path in (RUNTIME, RUNTIME / "site", RUNTIME / "compiler"):
        ensure(stat.S_ISDIR(path.stat().st_mode) and os.access(path, os.R_OK | os.X_OK), "runtime_directory")
    ensure(stat.S_ISREG(PYTHON.stat().st_mode) and os.access(PYTHON, os.X_OK), "python_not_executable")
    out["bridge_sha256"] = fixed_sha(BRIDGE, 256 * 1024**2)
    ensure(out["bridge_sha256"] == BRIDGE_PIN, "bridge_sha256_mismatch")
    out["cann_env_sha256"] = fixed_sha(CANN_ENV, 1024**2)
    cann = CANN_ROOT.resolve(strict=True)
    candidates = []
    for rel in LLVM_CANDIDATES:
        path = CANN_ROOT / rel
        try:
            resolved = path.resolve(strict=True)
            mode = resolved.stat().st_mode
        except (FileNotFoundError, NotADirectoryError):
            continue  # A hint, not a prerequisite or a compiler invocation.
        if cann in resolved.parents and stat.S_ISREG(mode) and os.access(path, os.X_OK):
            candidates.append(str(path))
    out["llvm_candidates"] = candidates


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        ensure(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def bad_constant(_):
    raise AuditError("nonfinite_json")


# Closed projection of the diagnostic receipt. No raw error, stdout, source,
# disassembly, pointer, tensor bytes, or arbitrary string/path leaves the host.
INT_FIELDS = frozenset("""
    schema pid boottime_ns exit_code returncode device device_id device_index k m n K M N mismatches
    mismatch_count elements elements_compared compared max_abs_error first_mismatch_index core_count
    handoff_age_ns lease_remaining_lower_bound_ns model_forwards collectives
    format bytes sequence sentinel launch_rc sync_rc sentinel_words_remaining words mismatching_i32_words
    max_abs_i32_difference staging_h2d_payload_bytes sentinel_h2d_bytes readback_d2h_bytes
    output_bytes epilogue_rows blocked_accumulator_bytes
    input_prelaunch_d2h_bytes input_audit_d2h_bytes peak_allocated_bytes peak_reserved_bytes sentinel_prelaunch_d2h_bytes
    writeback_instruction_lines ub_to_gm_instruction_lines elf_kernel_text_bytes isa_chain_groups
    witness_positive_i32 witness_negative_i32 witness_first_i32 witness_last_i32
    compiler_core_count l1_bytes l0c_bytes ub_bytes block_dim mmad_instruction_lines error_code timeout_marker
""".split())
BOOL_FIELDS = frozenset("""
    ok passed completed exact_accumulator_match timeout_marker timed_out no_replay launched compiled executed
    compare_ok kernel_dispatched precision_accepted model_asset_loaded service_started amp_enabled
    tik_matmul_s8s8s32_capability process_math_modes_restored build_cce_returned explicit_five_gm_abi_verified registration_nonnull
    repeat_i32_words_identical operands_unchanged signed_witness_match registered_from_sealed_bytes isa_chain_ordered
    input_prelaunch_exact sentinel_prelaunch_exact reused_b05_object witness_match weight_scale_applied weight_read_attempted
""".split())
TIME_FIELDS = frozenset("""
    wall_s elapsed_s build_s launch_s compile_s run_s kernel_s diagnostic_wall_s build_wall_s registration_wall_s
    staging_h2d_wall_s sentinel_h2d_and_sync_wall_s launch_and_sync_wall_s readback_wall_s prepare_wall_s
    input_prelaunch_d2h_wall_s sentinel_prelaunch_d2h_wall_s input_audit_d2h_wall_s fixture_prepare_wall_s
""".split())
TOKEN_FIELDS = frozenset("""
    phase scope status error_type error_code dtype stage torch torch_npu tbe_initial_full_soc actual_compile_full_soc actual_compile_arch
    clock_basis activation_contract out_dtype
""".split())
SHA_FIELDS = frozenset("""
    cann_env_sha256 sdk_env_sha256 bridge_sha256 kernel_sha256 source_sha256 object_sha256 metadata_sha256
    generated_signature_cce_sha256 disassembly_sha256 compiler_tool_sha256 fixture_sha256 expected_sha256
    actual_sha256 input_sha256 output_sha256 got_i32_mn_sha256 expected_i32_mn_sha256
    header_sha256 weight_sha256 weight_scale_sha256 activation_sha256 packed_weight_sha256
    packed_activation_sha256 measured_oracle_sha256 b05_receipt_sha256
    float_input_sha256 activation_i8_sha256 activation_row_scale_sha256
""".split())
SOURCE_NAMES = ("run_convrot_i8_micro.sh", "run_i8_micro.py", "tik_i8_micro.py", "quant_oracle.py",
                "run_convrot_qkv.sh", "run_qkv_slab.py", "qkv_i8_slab.py", "qkv_i8_fixture.py",
                "run_convrot_real_qkv.sh", "run_real_qkv.py", "real_qkv_inputs.py", "real_qkv.py",
                "run_convrot_ckquant.sh", "run_ckquant.py", "ck_activation_contract.py",
                "ck_epilogue_contract.py", "ck_projection_model.py")
VECTOR_FIELDS = {"shape", "shape_mkn", "device_ids", "physical_devices", "visible_devices"}
MAP_FIELDS = {"comparison", "compare", "result", "device_scope", "timings", "summary", "witness",
              "stations", "pins"}
LIST_FIELDS = {"trials": (0, 2), "launches": (1, 2), "operands": (1, 5)}
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:+-]{0,95}")
SHA = re.compile(r"[0-9a-f]{64}")
COMMENT = re.compile(r"https://github\.com/lvyufeng/h3-910a/issues/30#issuecomment-[1-9][0-9]{0,15}")
SCHEMAS = {"h3.convrot.integer_attempt/v1", "h3.convrot.integer_probe/v1", "h3.convrot.integer_launcher_result/v1",
           "h3.convrot.projection_stations/v1"}


def project_object(body, depth=0):
    result = {}
    for key, value in body.items():
        if key in LIST_FIELDS:
            level, maximum = LIST_FIELDS[key]
            ensure(depth == level and isinstance(value, list) and len(value) <= maximum and
                   all(isinstance(item, dict) for item in value), "artifact_list_shape")
            result[key] = [project_object(item, depth + 1) for item in value]
        elif key in BOOL_FIELDS and type(value) is bool:
            result[key] = value
        elif key in INT_FIELDS and type(value) is int and -(2**63) <= value < 2**63:
            result[key] = value
        elif key in TIME_FIELDS and type(value) in (float, int) and 0 <= value <= 1e9 and math.isfinite(value):
            result[key] = value
        elif isinstance(value, str):
            if ((key in TOKEN_FIELDS and TOKEN.fullmatch(value)) or
                    (key in SHA_FIELDS and SHA.fullmatch(value)) or
                    (key == "device_scope" and value == "Ascend910A/physical0") or
                    (key == "timing_scope" and value ==
                     "host wall incl sync; explicit copies separately; no profiler or kernel event time") or
                    (key == "kernel_symbol" and (re.fullmatch(r"h3_convrot_i8_m16_k(?:256|2048)_n32__kernel0", value)
                                                  or value == "h3_convrot_qkv_i8_m16_k5376_n21504_b24__kernel0")) or
                    (key == "isa_opcode_histogram" and re.fullmatch(
                        r"[A-Z0-9_.]{1,32}:[0-9]{1,7}(?:;[A-Z0-9_.]{1,32}:[0-9]{1,7}){0,23}", value)) or
                    (key == "isa_token_pattern" and re.fullmatch(r"[MWD]{1,4096}", value)) or
                    (key == "schema" and value in SCHEMAS) or
                    (key == "run_id" and RUN_ID.fullmatch(value)) or
                    (key == "boot_id" and BOOT_UUID.fullmatch(value)) or
                    (key == "start_comment" and COMMENT.fullmatch(value))):
                result[key] = value
        elif key in VECTOR_FIELDS and isinstance(value, list) and len(value) <= 16 and all(
                type(n) is int and -(2**63) <= n < 2**63 for n in value):
            result[key] = value
        elif key == "shape" and isinstance(value, dict) and set(value) == {"m", "n", "k"} and \
                all(type(value[item]) is int and -(2**63) <= value[item] < 2**63 for item in value):
            result[key] = {item: value[item] for item in ("m", "n", "k")}
        elif key in ("stations", "pins") and isinstance(value, dict) and depth >= 2 and value and all(
                isinstance(item, str) and SHA.fullmatch(item) for item in value.values()):
            result[key] = dict(value)
        elif key == "first_mismatch_mn" and isinstance(value, list) and len(value) == 2 and all(
                type(n) is int and 0 <= n < limit for n, limit in zip(value, (16, 21504))):
            result[key] = value
        elif key == "original_modes" and isinstance(value, list) and len(value) == 3 and all(type(x) is bool for x in value):
            result[key] = value
        elif key == "sources" and depth == 0 and isinstance(value, dict):
            result[key] = {name: value[name] for name in SOURCE_NAMES
                           if isinstance(value.get(name), str) and SHA.fullmatch(value[name])}
        elif depth < 3 and key in MAP_FIELDS and isinstance(value, dict):
            result[key] = project_object(value, depth + 1)
    return result


def record_artifact(out, rootfd, name):
    row = out["files"][name]
    before = optional_stat(rootfd, name)
    row["exists"] = before is not None
    if before is None:
        return
    ensure(stat.S_ISREG(before.st_mode) and before.st_uid == os.geteuid() and
           before.st_nlink == 1 and 0 < before.st_size <= MAX_JSON, "artifact_metadata")
    fd = os.open(name, FILE_FLAGS, dir_fd=rootfd)
    try:
        ensure(fingerprint(os.fstat(fd)) == fingerprint(before), "artifact_changed")
        data = read_fd(os.dup(fd), MAX_JSON, "artifact_size")
        ensure(len(data) == before.st_size and fingerprint(os.fstat(fd)) == fingerprint(before) and
               fingerprint(at_stat(rootfd, name)) == fingerprint(before), "artifact_changed")
    finally:
        os.close(fd)
    row["sha256"] = hashlib.sha256(data).hexdigest()
    row["bytes"] = len(data)
    body = json.loads(data.decode("utf-8"), object_pairs_hook=unique_object, parse_constant=bad_constant)
    ensure(isinstance(body, dict), "artifact_not_object")
    if "run_id" in body:
        ensure(body["run_id"] == out["run_id"], "artifact_run_id_mismatch")
    if "root" in body:
        ensure(body["root"] == out["root"], "artifact_root_mismatch")
    if "boot_id" in body:
        ensure(out["boot_id"] is not None and body["boot_id"] == out["boot_id"], "artifact_boot_id_mismatch")
    if name == "attempt.json":
        pid = body.get("pid")
        ensure(type(pid) is int and 0 < pid < 2**31, "attempt_pid_invalid")
        out["attempt_pid"] = pid
    row["summary"] = project_object(body)


def scope_path(path, root):
    return path in (root, root + b" (deleted)") or path.startswith(root + b"/")


def argv_pattern(root):
    # Recognize exact argv paths, --flag=paths, and literal paths in -c text.
    # Never disclose the argv or substring; do not confuse a sibling run root.
    return re.compile(rb"(?:^|[\x00\s=\"';:,(])" + re.escape(root) + rb"(?=$|[/\x00\s\"';:,)=])")


def non_userspace_process(pidfd):
    line = read_fd(os.open("stat", FILE_FLAGS, dir_fd=pidfd), 8192, "proc_stat_size")
    fields = line.rsplit(b")", 1)[-1].split()
    ensure(len(fields) >= 7 and len(fields[0]) == 1, "proc_stat_shape")
    # /proc/PID/stat field 9 = flags; PF_KTHREAD has no userspace cwd/argv.
    return fields[0] in (b"Z", b"X", b"x") or int(fields[6]) & 0x00200000


def record_processes(out):
    root = os.fsencode(out["root"])
    matching_arg = argv_pattern(root)
    procfd = os.open(PROC, DIR_FLAGS)
    found = []
    failed = False
    try:
        # Do not certify a scan that cannot even see the host's PID 1.
        ensure(optional_stat(procfd, "1") is not None, "proc_visibility")
        with os.scandir(procfd) as entries:
            for entry in entries:
                name = entry.name
                if not name.isascii() or not name.isdecimal():
                    continue
                try:
                    pidfd = os.open(name, DIR_FLAGS, dir_fd=procfd)
                except FileNotFoundError:
                    continue  # Directory vanished before examination.
                except OSError:
                    failed = True
                    continue
                try:
                    argv = read_fd(os.open("cmdline", FILE_FLAGS, dir_fd=pidfd), MAX_CMDLINE, "proc_argv_size")
                    if matching_arg.search(argv):
                        found.append(int(name))
                        continue
                    ensure(not argv or argv.endswith(b"\x00"), "proc_argv_shape")
                    try:
                        cwd = os.fsencode(os.readlink("cwd", dir_fd=pidfd))
                    except FileNotFoundError:
                        if not argv and non_userspace_process(pidfd):
                            continue
                        raise
                    ensure(cwd.startswith(b"/"), "proc_cwd_shape")
                    if scope_path(cwd, root):
                        found.append(int(name))
                except (OSError, AuditError, ValueError):
                    if optional_stat(procfd, name) is not None:
                        failed = True
                finally:
                    os.close(pidfd)
        if out["attempt_pid"] is not None:
            out["attempt_pid_present"] = optional_stat(procfd, str(out["attempt_pid"])) is not None
    finally:
        os.close(procfd)
        out["scoped_pids"] = sorted(set(found))
    ensure(not failed, "proc_scan_incomplete")


def record_root_ipc(out, rootfd):
    found = []
    dev = os.fstat(rootfd).st_dev
    seen = 0

    def walk(fd, relative, depth=0):
        nonlocal seen
        ensure(depth < 64, "root_tree_depth")
        before = fingerprint(os.fstat(fd))
        with os.scandir(fd) as entries:
            for entry in entries:
                seen += 1
                ensure(seen <= 20000, "root_tree_size")
                name = entry.name
                st = at_stat(fd, name)
                ensure(st.st_dev == dev, "root_tree_mount")
                child = relative + "/" + name
                if stat.S_ISDIR(st.st_mode):
                    sub = os.open(name, DIR_FLAGS, dir_fd=fd)
                    try:
                        ensure(fingerprint(os.fstat(sub)) == fingerprint(st), "root_tree_changed")
                        walk(sub, child, depth + 1)
                        ensure(fingerprint(at_stat(fd, name)) == fingerprint(st), "root_tree_changed")
                    finally:
                        os.close(sub)
                elif stat.S_ISSOCK(st.st_mode) or stat.S_ISFIFO(st.st_mode):
                    ensure(len(found) < 256, "root_ipc_size")
                    found.append({"path": child, "type": "socket" if stat.S_ISSOCK(st.st_mode) else "fifo"})
                else:
                    ensure(stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode), "root_tree_special")
        ensure(fingerprint(os.fstat(fd)) == before, "root_tree_changed")

    try:
        walk(rootfd, out["root"])
    finally:
        out["root_ipc"] = sorted(found, key=lambda item: item["path"])


UNIX_HEADER = b"Num RefCount Protocol Flags Type St Inode Path".split()
UNIX_ROW = re.compile(rb"[0-9a-fA-F]+:(?:[ \t]+[0-9a-fA-F]+){5}[ \t]+[0-9]+(?:[ \t]+(.*))?")


def record_unix(out):
    root = os.fsencode(out["root"])
    data = read_fd(os.open(PROC / "net/unix", FILE_FLAGS), 8 * 1024**2, "unix_size")
    rows = data.split(b"\n")
    ensure(rows[0].split() == UNIX_HEADER and rows[-1] == b"", "unix_table_shape")
    found = []
    for line in rows[1:-1]:
        match = UNIX_ROW.fullmatch(line)
        ensure(match is not None, "unix_table_row")
        path = match[1]
        if path and scope_path(path[1:] if path.startswith(b"@") else path, root):
            ensure(len(found) < 256, "unix_scoped_size")
            found.append(os.fsdecode(path))
    out["unix_sockets"] = sorted(set(found))


def check(out, label, fn, *args):
    try:
        fn(*args)
    except AuditError as error:
        out["errors"].append(f"{label}:{error.args[0]}")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        # Never print exception strings, worker data, or command stderr.
        out["errors"].append(f"{label}:read_or_parse_error")


def audit(mode, run_id):
    reconcile = mode == "reconcile"
    out = {"schema": 1, "mode": mode, "run_id": run_id, "host": HOST, "root": None,
           "ok": False, "errors": [], "boot_id": None, "boottime_ns": None, "npu": None,
           "npu_smi_path": None, "npu_smi_sha256": None}
    if reconcile:
        out.update(cleanup_safe=False, root_exists=None, owner_uid=os.geteuid(),
                   files={name: {"exists": None, "sha256": None, "summary": None} for name in FILES},
                   attempt_pid=None, attempt_pid_present=None, scoped_pids=None, root_ipc=None, unix_sockets=None)
    else:
        out.update(cann_env_sha256=None, bridge_sha256=None, llvm_candidates=[], paths={
            "runtime": str(RUNTIME), "site": str(RUNTIME / "site"), "compiler": str(RUNTIME / "compiler"),
            "python": str(PYTHON), "cann_env": str(CANN_ENV), "bridge": str(BRIDGE),
        })
    if mode not in ("preflight", "reconcile") or not RUN_ID.fullmatch(run_id):
        out.update(mode=None, run_id=None, errors=["usage"])
        return out
    name = f"h3-convrot-i8-{run_id}"
    out["root"] = str(HOME / name)
    uname = os.uname()
    if (uname.sysname, uname.machine, uname.nodename) != ("Linux", "aarch64", HOST):
        out["errors"].append("host_mismatch")
        return out

    def run_checks():
        homefd = os.open(HOME, DIR_FLAGS)
        try:
            before = optional_stat(homefd, name)
            if not reconcile:
                ensure(before is None, "root_already_exists")
                record_runtime(out)
                record_npu(out)
                ensure(optional_stat(homefd, name) is None, "root_already_exists")
                record_clock(out)  # The handoff clock is sampled after all gates.
                return

            out["root_exists"] = before is not None
            if before is None:
                out["errors"].append("root:missing")
                for row in out["files"].values():
                    row["exists"] = False
                check(out, "proc", record_processes, out)
                check(out, "unix", record_unix, out)
                check(out, "npu", record_npu, out)
                return
            ensure(stat.S_ISDIR(before.st_mode) and before.st_uid == os.geteuid() and
                   stat.S_IMODE(before.st_mode) == 0o700, "root_not_owned_0700_directory")
            rootfd = os.open(name, DIR_FLAGS, dir_fd=homefd)
            try:
                ensure(fingerprint(os.fstat(rootfd)) == fingerprint(before), "root_changed")
                check(out, "clock", record_clock, out)
                for filename in FILES:
                    check(out, filename, record_artifact, out, rootfd, filename)
                check(out, "npu", record_npu, out)
                check(out, "proc", record_processes, out)
                check(out, "root_ipc", record_root_ipc, out, rootfd)
                check(out, "unix", record_unix, out)
                ensure(fingerprint(at_stat(homefd, name)) == fingerprint(before), "root_changed")
            finally:
                os.close(rootfd)
        finally:
            os.close(homefd)

    check(out, mode, run_checks)
    if reconcile:
        if out["attempt_pid_present"] or out["scoped_pids"]:
            out["errors"].append("process_residue")
        if out["root_ipc"] or out["unix_sockets"]:
            out["errors"].append("ipc_residue")
        out["cleanup_safe"] = not out["errors"]
    out["ok"] = not out["errors"]
    return out


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        args = (None, "")
    out = audit(*args)
    print(json.dumps(out, separators=(",", ":"), ensure_ascii=True, allow_nan=False))
    return 0 if out["ok"] else (2 if out["errors"] == ["usage"] else 1)


if __name__ == "__main__":
    raise SystemExit(main())
