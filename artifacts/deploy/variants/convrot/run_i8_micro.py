#!/usr/bin/env python3
"""One approved #30 ts-58 operator diagnostic. Never a model or service entry."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes
from datetime import datetime, timedelta
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import time

RUN_ID = "i820261207a01"
HOST = "ascend58"
ROOT = Path("/home/h3-convrot-i8-" + RUN_ID)
RUNTIME = Path("/home/h3-variants-437-copied-runtime")
VENV = Path("/home/h3-variants-21-cpython-20261130/venv")
SDK = Path("/usr/local/Ascend/cann-9.2.0")
BRIDGE = RUNTIME / "fa/libfa910a.so"
BRIDGE_SHA = "bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043"
SCOPE = "convrot_ts58_card0_i8_i32_synthetic_only"
BOOT = Path("/proc/sys/kernel/random/boot_id")
NS = 10**9
SOURCES = ("run_convrot_i8_micro.sh", "run_i8_micro.py", "tik_i8_micro.py", "quant_oracle.py")
SOURCE_LIMIT = 128 * 1024
ENTRY_NAMES = ("x_gm", "w_gm", "abi_aux0_gm", "abi_aux1_gm", "y_gm")
DIRECTORIES = {"HOME": "home", "TMPDIR": "tmp", "XDG_CACHE_HOME": "cache", "ASCEND_CACHE_PATH": "cann",
               "ASCEND_WORK_PATH": "cann", "ASCEND_PROCESS_LOG_PATH": "log", "TORCH_EXTENSIONS_DIR": "extensions"}
GUARDS = {"ASCEND_RT_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
          "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "TORCH_COMPILE_DISABLE": "1"}
HEX = re.compile(r"[0-9a-f]{64}")
BOOT_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
ISSUE_COMMENT = re.compile(r"https://github\.com/lvyufeng/h3-910a/issues/30#issuecomment-[1-9][0-9]{0,15}")


class Stop(RuntimeError):
    """Only fixed diagnostic codes are exported; raw errors stay on the host."""


def require(ok, code):
    if not ok:
        raise Stop(code)


def digest(data):
    return sha256(data).hexdigest()


def stamp(s):
    return s.st_dev, s.st_ino, s.st_mode, s.st_uid, s.st_nlink, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def read_small(path, maximum, *, private=False):
    require(path.resolve(strict=True) == path, "noncanonical_input")
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        before = os.fstat(f.fileno())
        require(stat.S_ISREG(before.st_mode) and 0 < before.st_size <= maximum, "unbounded_input")
        if private:
            require(before.st_uid == os.geteuid() and not before.st_mode & 0o077, "nonprivate_input")
        raw = f.read(maximum + 1)
        require(len(raw) == before.st_size and stamp(before) == stamp(os.fstat(f.fileno())) == stamp(path.stat()),
                "changed_input")
    return raw


def read_generated(path, maximum, *, root):
    """Read compiler output only under an owner-private experiment directory.

    Some compiler stages choose file modes explicitly. The enclosing 0700 root
    supplies privacy even for 0644 output. This is not used for staged sources
    or the execution gate, which must still be owner-private files themselves.
    """
    require(path.is_absolute() and path.is_relative_to(root), "invalid_generated_path")
    relative = path.relative_to(root)
    require(root.is_absolute() and root.resolve(strict=True) == root and relative.parts
            and ".." not in relative.parts, "invalid_generated_path")
    owner = os.geteuid()
    dirs = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
    with ExitStack() as stack:
        def open_dir(p, *, parent=None):
            fd = os.open(p, dirs, dir_fd=parent)
            stack.callback(os.close, fd)
            return fd, os.fstat(fd)

        fd, first = open_dir(root)
        require(first.st_uid == owner and stat.S_IMODE(first.st_mode) == 0o700, "nonprivate_generated_root")
        anchors = [(None, root, stamp(first))]
        for name in relative.parts[:-1]:
            parent = fd
            fd, s = open_dir(name, parent=parent)
            require(s.st_dev == first.st_dev and s.st_uid == owner and not s.st_mode & 0o022,
                    "uncontrolled_generated_directory")
            anchors.append((parent, name, stamp(s)))
        name = relative.name
        initial = os.stat(name, dir_fd=fd, follow_symlinks=False)
        require(stat.S_ISREG(initial.st_mode) and initial.st_dev == first.st_dev and initial.st_uid == owner
                and initial.st_nlink == 1 and not initial.st_mode & 0o022 and 0 < initial.st_size <= maximum,
                "uncontrolled_or_unbounded_generated_file")
        handle = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=fd)
        with os.fdopen(handle, "rb") as f:
            before = os.fstat(f.fileno())
            require(stamp(before) == stamp(initial), "generated_file_changed")
            raw = f.read(maximum + 1)
            require(len(raw) == before.st_size and stamp(before) == stamp(os.fstat(f.fileno()))
                    == stamp(os.stat(name, dir_fd=fd, follow_symlinks=False)), "generated_file_changed")
            for parent, name, expected in reversed(anchors):
                require(stamp(os.stat(name, dir_fd=parent, follow_symlinks=False)) == expected, "generated_directory_changed")
    return raw


def write_new(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def record(name, value):
    write_new(ROOT / name, (json.dumps(value, allow_nan=False, sort_keys=True) + "\n").encode())


def private_dir(path):
    s = path.lstat()
    return stat.S_ISDIR(s.st_mode) and stat.S_IMODE(s.st_mode) == 0o700 and s.st_uid == os.geteuid() and path.resolve() == path


def check_execution_gate(value, *, boot_id, now_ns, source_hashes):
    keys = {"scope", "run_id", "start_comment", "project_in_progress_verified", "lease", "clock", "sources", "cann_env_sha256", "bridge_sha256"}
    require(type(value) is dict and set(value) == keys, "bad_gate_keys")
    require((value["scope"], value["run_id"]) == (SCOPE, RUN_ID) and value["project_in_progress_verified"] is True,
            "wrong_scope_or_project")
    require(isinstance(value["start_comment"], str) and ISSUE_COMMENT.fullmatch(value["start_comment"]), "wrong_issue_binding")
    require(set(source_hashes) == set(SOURCES) and value["sources"] == source_hashes, "source_pin_mismatch")
    require(value["bridge_sha256"] == BRIDGE_SHA and isinstance(value["cann_env_sha256"], str)
            and HEX.fullmatch(value["cann_env_sha256"]), "bad_sdk_or_bridge_pin")
    lease, clock = value["lease"], value["clock"]
    require(type(lease) is dict and set(lease) == {"host", "pool", "claimed_at", "expires_at", "note"}
            and (lease["host"], lease["pool"], lease["note"]) == ("ts-58", "dormant", "#30:" + RUN_ID), "wrong_lease")
    require(type(clock) is dict and set(clock) == {"controller_verified_at", "target_boot_id", "target_boottime_ns"}
            and type(boot_id) is str and BOOT_ID.fullmatch(boot_id) and clock["target_boot_id"] == boot_id
            and type(now_ns) is int and type(clock["target_boottime_ns"]) is int, "wrong_target_clock")
    anchor = clock["target_boottime_ns"]
    age = now_ns - anchor
    require(anchor >= 0 and 0 <= age <= 90 * NS, "expired_or_future_handoff")
    try:
        a, b, now = (datetime.fromisoformat(v) for v in (lease["claimed_at"], lease["expires_at"], clock["controller_verified_at"]))
    except (TypeError, ValueError) as exc:
        raise Stop("bad_lease_timestamps") from exc
    require(all(t.utcoffset() == timedelta(0) for t in (a, b, now)) and b - a == timedelta(minutes=40)
            and a <= now < b, "inactive_or_wrong_ttl")
    remaining = (b - now) // timedelta(microseconds=1) * 1000 - age
    require(remaining >= 420 * NS, "insufficient_lease_time")
    return {"start_comment": value["start_comment"], "lease": lease, "handoff_age_ns": age,
            "lease_remaining_lower_bound_ns": remaining, "clock_basis": "controller_utc_minus_target_boottime_age"}


def require_run_root():
    require((platform.system(), platform.machine(), socket.gethostname(), sys.byteorder) == ("Linux", "aarch64", HOST, "little"),
            "wrong_host")
    require(Path.cwd() == ROOT and Path(__file__).resolve().parent == ROOT and private_dir(ROOT), "wrong_run_root")
    require(Path(sys.prefix) == VENV and sys.dont_write_bytecode and sys.flags.no_user_site, "wrong_python")
    require(all(os.environ.get(k) == v for k, v in GUARDS.items()), "missing_isolation_env")
    require(not any(os.environ.get(k) for k in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LD_PRELOAD", "ASCEND_VISIBLE_DEVICES", "ASCEND_CUSTOM_OPP_PATH")),
            "inherited_worker_or_sdk")
    require(all(os.environ.get(k) == str(ROOT / v) and private_dir(ROOT / v) for k, v in DIRECTORIES.items()), "nonprivate_cache")
    require((ROOT / "launcher-started").is_file() and not any(os.path.lexists(ROOT / x) for x in ("attempt.json", "receipt.json", "private-error.txt")),
            "launch_intent_missing_or_already_consumed")


def module_origin(name, roots):
    spec = importlib.util.find_spec(name)
    path = None if spec is None or spec.origin is None else Path(spec.origin).resolve()
    require(path is not None and path.is_file() and any(path.is_relative_to(p) for p in roots), "unexpected_staged_module_origin")
    return path


def resolve_objdump(sdk):
    # Existing CANN tool only. No installations, shell lookups, or probes of other hosts.
    bases = [sdk / s for s in ("bin", "compiler/ccec_compiler/bin", "aarch64-linux/ccec_compiler/bin",
                                "aarch64-linux/bin", "tools/ccec_compiler/bin", "aarch64-linux/llvm/bin",
                                "tools/bisheng_compiler/bin", "aarch64-linux/tools/bisheng_compiler/bin")]
    if (ccec := shutil.which("ccec")) is not None:
        bases.insert(0, Path(ccec).resolve().parent)
    if (llvm := shutil.which("llvm-objdump")) is not None:
        bases.insert(0, Path(llvm).resolve().parent)
    for base in bases:
        p = (base / "llvm-objdump").resolve()
        if p.is_relative_to(sdk) and p.is_file() and os.access(p, os.X_OK):
            return p
    raise Stop("cann_device_objdump_missing")


def prove_metadata(obj, metadata, name):
    """The TIK JSON only proves arity and object identity, not pointer order."""
    keys = ("binFileName", "binFileSuffix", "kernelName", "coreType", "blockDim", "magic", "opParaSize", "sha256")
    require(type(metadata) is dict, "invalid_kernel_metadata")
    got = tuple(metadata.get(k) for k in keys)
    expected = (name, ".o", name + "__kernel0", "AiCore", 1, "RT_DEV_BINARY_MAGIC_ELF", 0, digest(obj))
    require(got == expected and type(got[4]) is int and type(got[6]) is int and len(obj) >= 64
            and obj[:6] == b"\x7fELF\x02\x01" and struct.unpack_from("<HH", obj, 16) == (1, 0x1029),
            "metadata_object_identity_or_abi")
    params = metadata.get("parameters")
    require(type(params) is list and len(params) == 5 and all(p is None for p in params), "unexpected_metadata_parameters")
    workspace = metadata.get("workspace")
    require(workspace is None or (type(workspace) is dict and workspace.get("num") == 0 and not workspace.get("size")),
            "unexpected_workspace")
    return got[2]


def prove_generated_signature(src, symbol):
    """Names, exact slot order and pointer types must be visible in fresh CCE.

    Do not derive a launch ABI from TIK's Python input list or metadata count
    alone. Unknown generated syntax is intentional refusal, never a guess.
    """
    clean = re.sub(r"/\*[\s\S]*?\*/|//[^\n]*", "", src)
    regex = rf"\bvoid\s+{re.escape(symbol)}\s*\(([^(){{}}]{{1,1600}})\)\s*\{{"
    matches = re.findall(regex, clean)
    if len(matches) != 1:
        return False
    args = matches[0].split(",")
    if len(args) != 5:
        return False
    for i, (arg, name) in enumerate(zip(args, ENTRY_NAMES)):
        if arg.count("*") != 1 or not re.search(r"\b__gm__\b", arg):
            return False
        dt, identifier = arg.split("*")
        dt = " ".join(w for w in dt.split() if w not in ("__gm__", "const", "volatile"))
        identifier = " ".join(w for w in identifier.split() if w not in ("__gm__", "__restrict__", "__restrict", "restrict"))
        # CCE on this target emits the fixed DSP C integer types; aliases below
        # are bounded to signed 8-bit and ABI 32-bit int, never plain char.
        types = {"int8_t", "int8", "signed char"} if i < 4 else {"int32_t", "int32", "int", "signed int"}
        if dt not in types or not re.fullmatch(re.escape(name) + r"(?:_[0-9]+)?", identifier):
            return False
    return True


def candidate_cce_hash(build_dir, symbol):
    candidates = []
    examined = 0
    for root in (build_dir, ROOT / "tmp", ROOT / "cann"):
        for cur, dirs, files in os.walk(root, followlinks=False):
            examined += len(dirs) + len(files) + 1
            require(examined <= 4096, "unbounded_compiler_outputs")
            for name in files:
                if name.endswith(".cce"):
                    p = Path(cur) / name
                    raw = read_generated(p, 2 * 1024 * 1024, root=ROOT)
                    if prove_generated_signature(raw.decode(errors="strict"), symbol):
                        candidates.append(digest(raw))
    require(len(set(candidates)) == 1, "generated_five_gm_signature_not_proven")
    return candidates[0]


def instruction_evidence(text, symbol):
    require(re.search(r"\bfile format elf64-hiipu\b", text, re.I), "not_device_elf_or_missing_entry")
    entry = rf"^\s*[0-9a-fA-F]+\s+<{re.escape(symbol)}>:\s*$"
    matches = list(re.finditer(entry, text, re.M))
    require(len(matches) == 1, "not_device_elf_or_missing_entry")
    body = re.split(r"^\s*[0-9a-fA-F]+\s+<[^>]+>:\s*$|^Disassembly of section", text[matches[0].end():], maxsplit=1, flags=re.M)[0]
    lines = [line for line in body.splitlines() if re.match(r"^\s*[0-9a-fA-F]+:\s", line)]
    cube = sum(bool(re.search(r"\bMMAD(?:[._][A-Z0-9]+)*\b", s, re.I)) for s in lines)
    writeback = sum(bool(re.search(r"\b(?:MOV_L0C32_TO_UB|MOV_L0C32_TO_UBUF|COPY_MATRIX_CC_TO_UBUF)\b", s, re.I)) for s in lines)
    require(cube > 0 and writeback > 0, "cube_or_writeback_not_proven_in_device_elf")
    return {"mmad_instruction_lines": cube, "writeback_instruction_lines": writeback}


def build_kernel(micro, tik, k, llvm, row):
    row["phase"] = "tik_emit_and_build"
    work = ROOT / f"build-k{k}"
    work.mkdir(mode=0o700)
    t0 = time.perf_counter()
    os.chdir(work)
    try:
        instance, name, inputs, outputs = micro.emit_kernel(tik, k)
        require(len(inputs) == 4 and len(outputs) == 1, "emitter_interface_changed")
        instance.BuildCCE(kernel_name=name, inputs=list(inputs), outputs=list(outputs),
                          config={"dump_cce_code": False, "save_temp_cce_file": True})
        row["build_cce_returned"] = True
    finally:
        os.chdir(ROOT)
        row["build_wall_s"] = time.perf_counter() - t0
    row["phase"] = "compiler_output_read"
    obj_path = work / "kernel_meta" / (name + ".o")
    obj = read_generated(obj_path, 2 * 1024 * 1024, root=ROOT)
    row["object_sha256"] = digest(obj)
    raw_meta = read_generated(obj_path.with_suffix(".json"), 65_536, root=ROOT)
    row.update(phase="device_binary_abi_gate", metadata_sha256=digest(raw_meta))
    symbol = prove_metadata(obj, json.loads(raw_meta), name)
    row["kernel_symbol"] = symbol
    row["generated_signature_cce_sha256"] = candidate_cce_hash(work, symbol)
    dump = subprocess.run([str(llvm), "-f", "-d", "-t", str(obj_path)], cwd=work, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=20, check=False)
    require(dump.returncode == 0 and 0 < len(dump.stdout) <= 2 * 1024 * 1024, "device_disassembly_failed")
    write_new(work / "device-disassembly.txt", dump.stdout)
    row["disassembly_sha256"] = digest(dump.stdout)
    row.update(instruction_evidence(dump.stdout.decode(errors="replace"), symbol), explicit_five_gm_abi_verified=True)
    require(read_generated(obj_path, 2 * 1024 * 1024, root=ROOT) == obj, "generated_object_changed")
    return obj_path, symbol


def native_bridge():
    lib = ctypes.CDLL(str(BRIDGE))
    cv = ctypes.c_void_p
    for name, args, result in (
        ("fa910a_init", (ctypes.c_int,), ctypes.c_int),
        ("fa910a_register", (ctypes.c_char_p, ctypes.c_char_p), cv),
        ("fa910a_launch", (cv, ctypes.c_char_p, ctypes.c_uint32, cv, cv, cv, cv, cv, cv), ctypes.c_int),
        ("fa910a_sync", (cv,), ctypes.c_int),
    ):
        call = getattr(lib, name)
        call.argtypes = args
        call.restype = result
    require(lib.fa910a_init(0) == 0, "bridge_init_failed")
    return lib


def raw_i8(value):
    return bytes(v & 0xFF for v in value.cpu().reshape(-1).tolist())


def validate_operands(torch, torch_npu, tensors, k):
    report, extents = [], []
    for x, dt, shape in zip(tensors, (torch.int8,) * 4 + (torch.int32,),
                            ((k // 32, 16, 32), (k // 32, 32, 32), (32,), (32,), (2, 16, 16)), strict=True):
        require(x.device.type in ("npu", "privateuseone") and x.device.index == 0 and x.dtype == dt and tuple(x.shape) == shape
                and x.is_contiguous() and x.storage_offset() == 0, "invalid_gm_operand_layout_or_dtype")
        fmt = torch_npu.get_npu_format(x)
        ptr, size = x.data_ptr(), x.numel() * x.element_size()
        require(fmt in (0, 2) and ptr > 0 and ptr % 32 == 0 and all(ptr + size <= lo or hi <= ptr for lo, hi in extents),
                "invalid_gm_format_alignment_or_alias")
        extents.append((ptr, ptr + size))
        report.append({"shape": shape, "dtype": str(dt), "format": fmt, "bytes": size})
    return report


def execute_case(torch, torch_npu, micro, lib, obj, symbol, k, row):
    row["phase"] = "register_kernel"
    t0 = time.perf_counter()
    handle = lib.fa910a_register(os.fsencode(obj), symbol.encode("ascii"))
    row["registration_wall_s"] = time.perf_counter() - t0
    require(bool(handle), "device_object_registration_failed")
    row.update(phase="synthetic_operand_transfer", registration_nonnull=True)
    f = micro.make_tile_fixture(k)
    aback, bback = f["a_k1_m_k0"], f["b_k1_n_k0"]
    dev = torch.device("npu", 0)
    torch.npu.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    a = torch.frombuffer(bytearray(aback), dtype=torch.int8).reshape(k // 32, 16, 32).to(dev)
    b = torch.frombuffer(bytearray(bback), dtype=torch.int8).reshape(k // 32, 32, 32).to(dev)
    aux0 = torch.tensor([17] * 32, dtype=torch.int8).to(dev)
    aux1 = torch.tensor([-19] * 32, dtype=torch.int8).to(dev)
    out = torch.empty((2, 16, 16), dtype=torch.int32, device=dev)
    torch.npu.synchronize()
    tensors = (a, b, aux0, aux1, out)
    row.update(staging_h2d_wall_s=time.perf_counter() - t0, staging_h2d_payload_bytes=len(aback) + len(bback) + 64,
               operands=validate_operands(torch, torch_npu, tensors, k), phase="integer_launches")
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    require(bool(stream.value), "no_current_npu_stream")
    hashes = []
    for i, mark in enumerate((1 << 29, -(1 << 29)), 1):
        trace = {"sequence": i, "sentinel": mark}
        row["launches"].append(trace)
        seed = torch.full((2, 16, 16), mark, dtype=torch.int32, device="cpu")
        t0 = time.perf_counter()
        out.copy_(seed)
        torch.npu.synchronize()
        trace.update(sentinel_h2d_bytes=2048, sentinel_h2d_and_sync_wall_s=time.perf_counter() - t0)
        t0 = time.perf_counter()
        rc = lib.fa910a_launch(handle, symbol.encode("ascii"), 1, *(t.data_ptr() for t in tensors), stream)
        trace["launch_rc"] = rc
        require(rc == 0, "rt_integer_kernel_launch_failed")
        sync_rc = lib.fa910a_sync(stream)
        trace.update(sync_rc=sync_rc, launch_and_sync_wall_s=time.perf_counter() - t0)
        require(sync_rc == 0, "rt_integer_kernel_sync_failed")
        t0 = time.perf_counter()
        words = out.cpu().reshape(-1).tolist()
        trace.update(readback_wall_s=time.perf_counter() - t0, readback_d2h_bytes=2048)
        raw = struct.pack("<512i", *words)
        trace.update(micro.compare_acc(f, raw), sentinel_words_remaining=words.count(mark))
        hashes.append(digest(raw))
        require(trace["exact_accumulator_match"] and not trace["sentinel_words_remaining"]
                and trace.get("signed_witness_match", True), "integer_accumulator_mismatch")
    row.update(repeat_i32_words_identical=hashes[0] == hashes[1],
               peak_allocated_bytes=torch.npu.max_memory_allocated(0), peak_reserved_bytes=torch.npu.max_memory_reserved(0))
    row["operands_unchanged"] = (raw_i8(a), raw_i8(b), raw_i8(aux0), raw_i8(aux1)) == (aback, bback, bytes([17]) * 32, bytes([(-19) & 255]) * 32)
    row["input_audit_d2h_bytes"] = len(aback) + len(bback) + 64
    require(row["repeat_i32_words_identical"] and row["operands_unchanged"], "repeat_or_operand_integrity_failure")
    row["phase"] = "complete"


def perform(report, sdk_path):
    report["phase"] = "pinned_runtime_import"
    roots = (RUNTIME / "site", VENV / "lib/python3.12/site-packages")
    origins = {k: module_origin(k, roots) for k in ("torch", "torch_npu")}
    module_origin("decorator", (RUNTIME / "compiler", sdk_path))
    tbe_origin = module_origin("tbe", (sdk_path,))
    llvm = resolve_objdump(sdk_path)
    report["compiler_tool_sha256"] = digest(read_small(llvm, 256 * 1024 * 1024))
    import torch
    import torch_npu
    require({m.__name__: Path(m.__file__).resolve() for m in (torch, torch_npu)} == origins, "loaded_torch_origin_changed")
    require(str(torch.__version__) == "2.10.0+cpu" and str(torch_npu.__version__) == "2.10.0.post7", "unexpected_torch_version")
    report.update(phase="single_card_initialization", torch=str(torch.__version__), torch_npu=str(torch_npu.__version__))
    require(torch.npu.device_count() == 1, "not_exactly_one_visible_device")
    torch.npu.set_device(0)
    require(torch.npu.get_device_name(0) == "Ascend910A", "not_true_ascend910a")
    require(not torch.distributed.is_initialized() and torch.is_autocast_enabled("npu") is False, "distributed_or_amp_active")
    report.update(device_scope="Ascend910A/physical0", amp_enabled=False)
    matmul, conv = torch.npu.matmul, torch.npu.conv
    original = (matmul.allow_hf32, conv.allow_hf32, torch.npu.is_jit_compile_false())
    require(all(type(x) is bool for x in original), "unverified_math_modes")
    report["original_modes"] = original
    try:
        matmul.allow_hf32 = False
        conv.allow_hf32 = False
        torch.npu.set_compile_mode(jit_compile=False)
        require((matmul.allow_hf32, conv.allow_hf32, torch.npu.is_jit_compile_false()) == (False, False, True), "cannot_disable_hf32_or_jit")
        report["phase"] = "tik_target_and_capability"
        import tbe
        import tbe.common.platform as plat
        from tbe import tik
        require(Path(tbe.__file__).resolve() == tbe_origin and Path(tik.__file__).resolve().is_relative_to(sdk_path), "loaded_tik_origin_changed")
        # Select the already confirmed physical SoC via the supported per-process
        # API. No config patch, substitute target, or process-wide SDK mutation.
        try:
            report["tbe_initial_full_soc"] = plat.get_soc_spec("FULL_SOC_VERSION")
        except RuntimeError:
            report["tbe_initial_full_soc"] = "uninitialized_or_unreadable"
        plat.set_current_compile_soc_info("Ascend910A")
        report["actual_compile_full_soc"] = plat.get_soc_spec("FULL_SOC_VERSION")
        report["actual_compile_arch"] = plat.get_soc_spec("Compiler_arch")
        require(report["actual_compile_full_soc"] == "Ascend910A" and report["actual_compile_arch"] == "dav-c100", "tbe_target_mismatch")
        report["tik_matmul_s8s8s32_capability"] = plat.api_check_support("tik.matmul", "s8s8s32") is True
        require(report["tik_matmul_s8s8s32_capability"], "sdk_does_not_accept_integer_cube_path")
        import tik_i8_micro as micro
        require(Path(micro.__file__).resolve() == ROOT / "tik_i8_micro.py", "emitter_origin_changed")
        with torch.inference_mode():
            # Establish the already selected Torch stream before using fa910a_init(0).
            context = torch.empty((32,), dtype=torch.int8, device="npu:0")
            torch.npu.synchronize()
            require(context.device.index == 0, "failed_torch_npu_context")
            lib = native_bridge()
            for k in micro.K_VALUES:
                report["phase"] = f"case_k{k}"
                row = {"shape_mkn": [16, k, 32], "launches": []}
                report["trials"].append(row)
                obj, sym = build_kernel(micro, tik, k, llvm, row)
                execute_case(torch, torch_npu, micro, lib, obj, sym, k, row)
    finally:
        matmul.allow_hf32, conv.allow_hf32 = original[:2]
        torch.npu.set_compile_mode(jit_compile=not original[2])
        report["process_math_modes_restored"] = (matmul.allow_hf32, conv.allow_hf32, torch.npu.is_jit_compile_false()) == original
        require(report["process_math_modes_restored"], "math_modes_not_restored")


def native_failure_code(exc):
    if isinstance(exc, Stop):
        return str(exc)
    if isinstance(exc, FileNotFoundError):
        return "required_private_or_staged_file_missing"
    if isinstance(exc, ModuleNotFoundError):
        return "staged_python_dependency_missing"
    text = str(exc)[:8192]
    if "tensor_mov" in text and re.search(r"not support|unsupported|invalid dtype|not implemented|not found", text, re.I):
        return "sdk_tensor_mov_rejected"
    if re.search(r"(?:s8s8s32|int8|int32)", text, re.I) and re.search(r"not support|unsupported|invalid dtype|not implemented", text, re.I):
        return "sdk_rejected_integer_dtype_or_instruction"
    if re.search(r"(?:E[HBC][0-9]{4}|RT_ERROR|ACL_ERROR|AICORE_EXCEPTION|ERR00[0-9]{3})", text):
        return "native_runtime_or_compiler_reported_error"
    return "unclassified_native_or_setup_error"


def stop_on_term(*_):
    raise Stop("timeout_term_observed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--describe", action="store_true")
    modes.add_argument("--diagnostic-only", action="store_true")
    args = ap.parse_args()
    if args.describe:
        print(json.dumps({"scope": SCOPE, "run_id": RUN_ID, "host": HOST, "device": 0,
                          "candidate_shapes": [[16, 256, 32], [16, 2048, 32]], "not_executed": True}, sort_keys=True))
        return 0
    require_run_root()
    started = time.perf_counter()
    boot = BOOT.read_text(encoding="ascii").strip()
    signal.signal(signal.SIGTERM, stop_on_term)
    report = {"schema": "h3.convrot.integer_probe/v1", "scope": SCOPE, "run_id": RUN_ID, "completed": False,
              "exact_accumulator_match": False, "phase": "lease_and_sources", "trials": [], "precision_accepted": False,
              "model_forwards": 0, "model_asset_loaded": False, "service_started": False, "collectives": 0,
              "timing_scope": "host wall incl sync; explicit copies separately; no profiler or kernel event time"}
    rc = 1
    try:
        pins = {p: digest(read_small(ROOT / p, SOURCE_LIMIT, private=True)) for p in SOURCES}
        gate = json.loads(read_small(ROOT / "execution-gate.json", 8192, private=True))
        handoff = check_execution_gate(gate, boot_id=boot, now_ns=time.clock_gettime_ns(time.CLOCK_BOOTTIME), source_hashes=pins)
        record("attempt.json", {"schema": "h3.convrot.integer_attempt/v1", "scope": SCOPE, "run_id": RUN_ID, "pid": os.getpid(),
                                "boot_id": boot, "boottime_ns": time.clock_gettime_ns(time.CLOCK_BOOTTIME), "sources": pins, **handoff})
        sdk = SDK.resolve(strict=True)
        report["phase"] = "pre_staged_environment_identity"
        require(digest(read_small((SDK / "set_env.sh").resolve(strict=True), SOURCE_LIMIT)) == gate["cann_env_sha256"]
                and digest(read_small(BRIDGE, 4 * 1024 * 1024)) == BRIDGE_SHA, "changed_sdk_env_or_launcher")
        report["sdk_env_sha256"], report["bridge_sha256"] = gate["cann_env_sha256"], BRIDGE_SHA
        perform(report, sdk)
        report.update(completed=True, exact_accumulator_match=True, phase="integer_diagnostic_complete_not_approved")
        rc = 0
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        report["error_code"] = native_failure_code(exc)
        write_new(ROOT / "private-error.txt", (type(exc).__name__ + ": " + str(exc)).encode(errors="replace")[:8192])
    report["diagnostic_wall_s"] = time.perf_counter() - started
    record("receipt.json", report)
    # Native stdout is stored privately by the shell. The controller reads the
    # constrained receipt via its read-only auditor, not the native console.
    return rc


if __name__ == "__main__":
    sys.exit(main())
