#!/usr/bin/env python3
"""One approved #30 ts-58 operator diagnostic. Never a model or service entry."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import ctypes
from collections import Counter
from datetime import datetime, timedelta
import fcntl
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
from typing import NamedTuple

RUN_ID = "i820261207a02"
HOST = "ascend58"
ROOT = Path("/home/h3-convrot-i8-" + RUN_ID)
RUNTIME = Path("/home/h3-variants-437-copied-runtime")
VENV = Path("/home/h3-variants-21-cpython-20261130/venv")
SDK = Path("/usr/local/Ascend/cann-9.2.0")
OBJDUMP_SHA = "1c5c3632e8168ee23e443d5047102e525928b45b34b689161487540ff8534409"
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
    return checked_handoff(value, boot_id=boot_id, now_ns=now_ns, source_hashes=source_hashes,
                           scope=SCOPE, run_id=RUN_ID, sources=SOURCES)


def checked_handoff(value, *, boot_id, now_ns, source_hashes, scope, run_id, sources):
    keys = {"scope", "run_id", "start_comment", "project_in_progress_verified", "lease", "clock", "sources", "cann_env_sha256", "bridge_sha256"}
    require(type(value) is dict and set(value) == keys, "bad_gate_keys")
    require((value["scope"], value["run_id"]) == (scope, run_id) and value["project_in_progress_verified"] is True,
            "wrong_scope_or_project")
    require(isinstance(value["start_comment"], str) and ISSUE_COMMENT.fullmatch(value["start_comment"]), "wrong_issue_binding")
    require(set(source_hashes) == set(sources) and value["sources"] == source_hashes, "source_pin_mismatch")
    require(value["bridge_sha256"] == BRIDGE_SHA and isinstance(value["cann_env_sha256"], str)
            and HEX.fullmatch(value["cann_env_sha256"]), "bad_sdk_or_bridge_pin")
    lease, clock = value["lease"], value["clock"]
    require(type(lease) is dict and set(lease) == {"host", "pool", "claimed_at", "expires_at", "note"}
            and (lease["host"], lease["pool"], lease["note"]) == ("ts-58", "dormant", "#30:" + run_id), "wrong_lease")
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
    check_private_runtime_root(ROOT, __file__)


def check_private_runtime_root(root, entry_file):
    require((platform.system(), platform.machine(), socket.gethostname(), sys.byteorder) == ("Linux", "aarch64", HOST, "little"),
            "wrong_host")
    require(Path.cwd() == root and Path(entry_file).resolve().parent == root and private_dir(root), "wrong_run_root")
    require(Path(sys.prefix) == VENV and sys.dont_write_bytecode and sys.flags.no_user_site, "wrong_python")
    require(all(os.environ.get(k) == v for k, v in GUARDS.items()), "missing_isolation_env")
    require(not any(os.environ.get(k) for k in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LD_PRELOAD", "ASCEND_VISIBLE_DEVICES", "ASCEND_CUSTOM_OPP_PATH")),
            "inherited_worker_or_sdk")
    require(all(os.environ.get(k) == str(root / v) and private_dir(root / v) for k, v in DIRECTORIES.items()), "nonprivate_cache")
    require((root / "launcher-started").is_file() and not any(os.path.lexists(root / x) for x in ("attempt.json", "receipt.json", "private-error.txt")),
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
    return exact_kernel_metadata(obj, metadata, name, block_dim=1)


def exact_kernel_metadata(obj, metadata, name, *, block_dim):
    """The TIK JSON binds this object and arity, not pointer order or its entry."""
    keys = ("binFileName", "binFileSuffix", "kernelName", "coreType", "blockDim", "magic", "opParaSize", "sha256")
    require(type(metadata) is dict, "invalid_kernel_metadata")
    got = tuple(metadata.get(k) for k in keys)
    expected = (name, ".o", name + "__kernel0", "AiCore", block_dim, "RT_DEV_BINARY_MAGIC_ELF", 0, digest(obj))
    require(got == expected and type(got[4]) is int and type(got[6]) is int, "metadata_object_identity_or_abi")
    params = metadata.get("parameters")
    require(type(params) is list and len(params) == 5 and all(p is None for p in params), "unexpected_metadata_parameters")
    workspace = metadata.get("workspace")
    require(workspace is None or (type(workspace) is dict and workspace.get("num") == 0 and not workspace.get("size")),
            "unexpected_workspace")
    return got[2]


class KernelSpan(NamedTuple):
    address: int
    offset: int
    size: int


def device_kernel_span(obj, symbol):
    """Validate the observed dav-c100 device ET_EXEC, not an aarch64 wrapper.

    The vendor disassembler labels by address and can pick a local alias at 0.
    Bind the expected entry to the ELF's static symbol table and executable
    section instead. Only this fixed one-function object layout is accepted.
    """
    require(64 <= len(obj) <= 2 * 1024 * 1024 and obj[:7] == b"\x7fELF\x02\x01\x01", "not_hiipu_elf64_le")
    typ, mach, ver, entry, phoff, shoff, flags, hsz, phsz, phn, shsz, shn, names = struct.unpack_from("<HHIQQQIHHHHHH", obj, 16)
    require((typ, mach, ver, flags, hsz, phsz, shsz) == (2, 0x1029, 1, 0x860000, 64, 56, 64)
            and 1 <= phn <= 16 and 4 <= shn <= 32 and 0 < names < shn
            and 64 <= phoff <= phoff + phsz * phn <= len(obj) and 64 <= shoff <= shoff + shsz * shn <= len(obj), "unexpected_device_elf_header")
    sections = [struct.unpack_from("<IIQQQQIIQQ", obj, shoff + i * shsz) for i in range(shn)]

    def data(section):
        off, n = section[4:6]
        require(64 <= off <= off + n <= len(obj), "elf_section_out_of_bounds")
        return obj[off:off + n]

    def read_name(strtab, offset):
        require(0 <= offset < len(strtab), "elf_bad_name_offset")
        end = strtab.find(b"\0", offset, min(len(strtab), offset + 256))
        require(end >= 0, "elf_unterminated_name")
        return strtab[offset:end]

    require(sections[names][1] == 3, "elf_missing_section_names")
    shnames = data(sections[names]); data_names = [read_name(shnames, s[0]) for s in sections]
    exec_indices = [i for i, s in enumerate(sections) if s[2] & 4]
    require(len(exec_indices) == 1, "elf_expected_one_executable_section")
    i = exec_indices[0]; text = sections[i]
    require(data_names[i] == b".text" and text[1:3] == (1, 6) and 4 <= len(data(text)) <= 256 * 1024
            and text[3] % 4 == text[5] % 4 == 0, "elf_bad_text_section")
    symtabs = [s for s in sections if s[1] == 2]
    require(len(symtabs) == 1 and not any(s[1] == 11 for s in sections), "elf_expected_single_static_symbol_table")
    table = symtabs[0]; syms = data(table); link = table[6]
    require(0 < link < shn and sections[link][1] == 3 and table[9] == 24 and 24 <= len(syms) <= 24 * 128
            and len(syms) % 24 == 0, "elf_bad_symbol_table")
    symnames = data(sections[link]); candidate = []
    other_text_functions = 0
    expected_name = symbol.encode("ascii")
    for name, info, other, index, value, size in struct.iter_unpack("<IBBHQQ", syms):
        nm = read_name(symnames, name)
        if nm == expected_name:
            candidate.append((info, other, index, value, size))
        elif index == i and (info & 15) == 2:
            other_text_functions += 1
    require(candidate == [(0x12, 0, i, text[3], text[5])] and entry == text[3], "elf_kernel_entry_not_proven")
    require(not other_text_functions, "elf_unexpected_second_function")
    return KernelSpan(text[3], text[4], text[5])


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


def prove_generated_integer_flow(src, symbol):
    if not prove_generated_signature(src, symbol):
        return False
    clean = re.sub(r"/\*[\s\S]*?\*/|//[^\n]*", "", src)
    start = re.search(rf"\bvoid\s+{re.escape(symbol)}\s*\([^(){{}}]{{1,1600}}\)\s*\{{", clean)
    body = clean[start.end():]
    if re.search(r"\b(?:half|float|float16_t|float32_t|bfloat16_t)\b", body):
        return False

    def calls(name):
        return re.findall(rf"\b{name}\s*\(([^;]{{1,2048}})\)\s*;", body)

    def typed(call, *cast_types):
        for space, dt in cast_types:
            if not re.search(rf"\(\s*{space}\s+{dt}\s*\*\s*\)", call):
                return False
        return True

    def names(call):
        return re.findall(r"\b(?:x_gm|w_gm|y_gm|abi_aux[01]_gm)(?:_[0-9]+)?\b", call)

    def narrow_names(call):
        return [re.sub(r"_[0-9]+$", "", name) for name in names(call)]

    copies = calls("copy_gm_to_cbuf")
    cubes = calls("mad")
    from_l0c = calls("copy_matrix_cc_to_ubuf")
    to_gm = calls("copy_ubuf_to_gm")
    return (len(copies) == 2 and sorted(narrow_names(c) for c in copies) == [["w_gm"], ["x_gm"]]
            and all(typed(c, ("__gm__", "int8_t")) for c in copies)
            and 1 <= len(cubes) <= 128 and all(typed(c, ("__cc__", "int32_t"), ("__ca__", "int8_t"),
                                                      ("__cb__", "int8_t")) for c in cubes)
            and len(from_l0c) == 1 and typed(from_l0c[0], ("__ubuf__", "int32_t"), ("__cc__", "int32_t"))
            and len(to_gm) == 1 and typed(to_gm[0], ("__gm__", "int32_t"), ("__ubuf__", "int32_t"))
            and narrow_names(to_gm[0]) == ["y_gm"] and sorted(narrow_names(body)) == ["w_gm", "x_gm", "y_gm"])


def candidate_cce_hash(build_dir, symbol, *, run_root=None):
    run_root = ROOT if run_root is None else run_root
    candidates = []
    examined = 0
    for root in (build_dir, run_root / "tmp", run_root / "cann"):
        for cur, dirs, files in os.walk(root, followlinks=False):
            examined += len(dirs) + len(files) + 1
            require(examined <= 4096, "unbounded_compiler_outputs")
            for name in files:
                if name.endswith(".cce"):
                    p = Path(cur) / name
                    raw = read_generated(p, 2 * 1024 * 1024, root=run_root)
                    if prove_generated_integer_flow(raw.decode(errors="strict"), symbol):
                        candidates.append(digest(raw))
    require(len(set(candidates)) == 1, "generated_five_gm_or_integer_flow_not_proven")
    return candidates[0]


def _span_instructions(text, span, obj):
    """Exact in-span instructions whose encoded words match the sealed ELF bytes."""
    require(re.search(r"\bfile format elf64-hiipu\b", text, re.I), "not_hiipu_disassembly")
    section = None
    rows = []
    for line in text.splitlines():
        if match := re.fullmatch(r"Disassembly of section ([A-Za-z0-9_.$]+):", line.strip()):
            section = match[1]
            continue
        if section != ".text":
            continue
        match = re.fullmatch(r"\s*([0-9a-fA-F]{1,16}):\s*([0-9a-fA-F]{8})\s+([A-Za-z][A-Za-z0-9_.]*)(?:[ \t]+.*)?", line)
        if not match:
            continue
        address, word, op = int(match[1], 16), int(match[2], 16), match[3]
        if address < span.address or address + 4 > span.address + span.size or address % 4:
            continue
        pos = span.offset + address - span.address
        raw = obj[pos:pos + 4]
        require(len(raw) == 4 and word in {int.from_bytes(raw, "little"), int.from_bytes(raw, "big")},
                "decoded_word_does_not_match_elf")
        rows.append((address, op.upper()))
    require(rows and len({address for address, _ in rows}) == len(rows), "disassembly_spans_empty_or_ambiguous")
    return sorted(rows)


def instruction_evidence(text, span, obj, *, single_group=True):
    """Prove a real signed cube -> L0C -> UB -> GM chain inside one ELF span.

    A02's one-tile program has exactly one chain, so its default keeps the
    strict global address order and exact opcode names. A full-K tiled program
    legitimately contains one chain per panel, so those callers use
    isa_chain_evidence, which records the observed opcode families and chain
    order for the numeric launch to settle.
    """
    rows = _span_instructions(text, span, obj)
    key = {"MMAD.S8": [], "MOV_L0C32_TO_UB": [], "MOV_UB_TO_OUT": []}
    other_mmads = 0
    for address, op in rows:
        if op in key:
            key[op].append(address)
        elif op.startswith("MMAD"):
            other_mmads += 1
    cube, wb, dma = (key[name] for name in ("MMAD.S8", "MOV_L0C32_TO_UB", "MOV_UB_TO_OUT"))
    require(other_mmads == 0 and cube and wb and dma, "signed_cube_or_complete_writeback_not_proven")
    if single_group:
        require(max(cube) < min(wb) and max(wb) < min(dma), "signed_cube_or_complete_writeback_not_proven")
        return {"mmad_instruction_lines": len(cube), "writeback_instruction_lines": len(wb),
                "ub_to_gm_instruction_lines": len(dma), "elf_kernel_text_bytes": span.size}
    tokens = {address: "M" for address in cube} | {address: "W" for address in wb} | {address: "D" for address in dma}
    stream = "".join(tokens[address] for address in sorted(tokens))
    require(re.fullmatch(r"(?:M+W+D+)+", stream) is not None, "signed_cube_or_complete_writeback_not_proven")
    return {"mmad_instruction_lines": len(cube), "writeback_instruction_lines": len(wb),
            "ub_to_gm_instruction_lines": len(dma), "isa_chain_groups": len(re.findall(r"M+W+D+", stream)),
            "elf_kernel_text_bytes": span.size}


CUBE_SIGNED = "MMAD.S8"
CUBE_ANY = re.compile(r"MMAD\.[A-Z0-9_]+")
WRITEBACK = re.compile(r"MOV_L0C[0-9]*_TO_UB(?:UF|F)?")
OUTBOUND = re.compile(r"MOV_UB(?:UF|F)?_TO_(?:GM|OUT)")


def isa_chain_evidence(text, span, obj):
    """Record the opcode families and chain order of a multi-panel span.

    Requirements stay fail-closed where they are structural: at least one
    signed cube, exactly the signed cube family, and at least one L0C->UB and
    one UB->out move. The order is *reported*, not assumed: the following
    two-sentinel launch and the exact 344,064-word comparison are what certify
    this program for the tested shape.
    """
    rows = _span_instructions(text, span, obj)
    cube, wb, dma, foreign = [], [], [], []
    for address, op in rows:
        if op == CUBE_SIGNED:
            cube.append(address)
        elif CUBE_ANY.fullmatch(op):
            foreign.append(op)
        elif WRITEBACK.fullmatch(op):
            wb.append(address)
        elif OUTBOUND.fullmatch(op):
            dma.append(address)
    require(not foreign and cube and wb and dma, "signed_cube_or_complete_writeback_not_proven")
    tokens = {address: "M" for address in cube} | {address: "W" for address in wb} | {address: "D" for address in dma}
    stream = "".join(tokens[address] for address in sorted(tokens))
    ordered = re.fullmatch(r"(?:M+W+D+)+", stream) is not None
    histogram = ";".join(f"{op}:{count}" for op, count in
                         sorted(Counter(op for _, op in rows).items())[:16])
    result = {"mmad_instruction_lines": len(cube), "writeback_instruction_lines": len(wb),
              "ub_to_gm_instruction_lines": len(dma), "isa_chain_ordered": ordered,
              "isa_chain_groups": len(re.findall(r"M+W+D+", stream)),
              "isa_opcode_histogram": histogram, "elf_kernel_text_bytes": span.size}
    if len(stream) <= 4096:
        result["isa_token_pattern"] = stream
    return result


@contextmanager
def sealed_kernel_object(obj):
    """Bind the inspected bytes to llvm-objdump and to the legacy fopen bridge."""
    fd = os.memfd_create("h3-convrot-i8-object", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        with os.fdopen(os.dup(fd), "wb") as f:
            f.write(obj)
        seals = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals)
        require(fcntl.fcntl(fd, fcntl.F_GET_SEALS) == seals and os.fstat(fd).st_size == len(obj)
                and os.pread(fd, len(obj), 0) == obj, "verified_object_cannot_be_sealed")
        yield fd, f"/proc/self/fd/{fd}"
    finally:
        os.close(fd)


@contextmanager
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
    span = device_kernel_span(obj, symbol)
    row["generated_signature_cce_sha256"] = candidate_cce_hash(work, symbol)
    with sealed_kernel_object(obj) as (fd, sealed_path):
        dump = subprocess.run([str(llvm), "-f", "-d", "-t", sealed_path], cwd=work, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, pass_fds=(fd,), timeout=20, check=False)
        require(dump.returncode == 0 and 0 < len(dump.stdout) <= 2 * 1024 * 1024, "device_disassembly_failed")
        write_new(work / "device-disassembly.txt", dump.stdout)
        row["disassembly_sha256"] = digest(dump.stdout)
        row.update(instruction_evidence(dump.stdout.decode(errors="strict"), span, obj),
                   explicit_five_gm_abi_verified=True, registered_from_sealed_bytes=False)
        require(read_generated(obj_path, 2 * 1024 * 1024, root=ROOT) == obj, "generated_object_changed")
        yield sealed_path, symbol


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
    cpu = value.cpu().reshape(-1)
    require(cpu.device.type == "cpu" and cpu.dtype == value.dtype, "synthetic_int8_readback_dtype_changed")
    return bytes(v & 0xFF for v in cpu.tolist())


def read_i32_words(value):
    cpu = value.cpu().reshape(-1)
    require(cpu.device.type == "cpu" and cpu.dtype == value.dtype and cpu.numel() == 512, "synthetic_int32_readback_dtype_changed")
    return cpu.tolist()


def validate_operands(torch, torch_npu, tensors, k):
    return exact_gm_operands(torch, torch_npu, tensors,
                             ((k // 32, 16, 32), (k // 32, 32, 32), (32,), (32,), (2, 16, 16)))


def exact_gm_operands(torch, torch_npu, tensors, shapes):
    report, extents = [], []
    for x, dt, shape in zip(tensors, (torch.int8,) * 4 + (torch.int32,), shapes, strict=True):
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
    require(row.get("explicit_five_gm_abi_verified") is True, "device_object_gate_missing")
    row["phase"] = "register_kernel"
    t0 = time.perf_counter()
    handle = lib.fa910a_register(os.fsencode(obj), symbol.encode("ascii"))
    row["registration_wall_s"] = time.perf_counter() - t0
    require(bool(handle), "device_object_registration_failed")
    row.update(phase="synthetic_operand_transfer", registration_nonnull=True, registered_from_sealed_bytes=True)
    f = micro.make_tile_fixture(k)
    aback, bback = f["a_k1_m_k0"], f["b_k1_n_k0"]
    expected_inputs = aback, bback, bytes([17]) * 32, bytes([(-19) & 255]) * 32
    dev = torch.device("npu", 0)
    torch.npu.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    a = torch.frombuffer(bytearray(aback), dtype=torch.int8).reshape(k // 32, 16, 32).to(dev)
    b = torch.frombuffer(bytearray(bback), dtype=torch.int8).reshape(k // 32, 32, 32).to(dev)
    aux0 = torch.tensor([17] * 32, dtype=torch.int8, device="cpu").to(dev)
    aux1 = torch.tensor([-19] * 32, dtype=torch.int8, device="cpu").to(dev)
    out = torch.empty((2, 16, 16), dtype=torch.int32, device=dev)
    torch.npu.synchronize()
    tensors = (a, b, aux0, aux1, out)
    payload_bytes = len(aback) + len(bback) + 64
    row.update(staging_h2d_wall_s=time.perf_counter() - t0, staging_h2d_payload_bytes=payload_bytes,
               operands=validate_operands(torch, torch_npu, tensors, k), phase="verify_input_copy")
    t0 = time.perf_counter()
    row["input_prelaunch_exact"] = tuple(raw_i8(t) for t in tensors[:4]) == expected_inputs
    row.update(input_prelaunch_d2h_bytes=payload_bytes, input_prelaunch_d2h_wall_s=time.perf_counter() - t0)
    require(row["input_prelaunch_exact"], "signed_operand_roundtrip_mismatch_before_launch")
    row["phase"] = "integer_launches"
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
        trace["sentinel_prelaunch_exact"] = read_i32_words(out) == [mark] * 512
        trace.update(sentinel_prelaunch_d2h_bytes=2048, sentinel_prelaunch_d2h_wall_s=time.perf_counter() - t0)
        require(trace["sentinel_prelaunch_exact"], "int32_sentinel_not_present_before_launch")
        t0 = time.perf_counter()
        rc = lib.fa910a_launch(handle, symbol.encode("ascii"), 1, *(t.data_ptr() for t in tensors), stream)
        trace["launch_rc"] = rc
        require(rc == 0, "rt_integer_kernel_launch_failed")
        sync_rc = lib.fa910a_sync(stream)
        trace.update(sync_rc=sync_rc, launch_and_sync_wall_s=time.perf_counter() - t0)
        require(sync_rc == 0, "rt_integer_kernel_sync_failed")
        t0 = time.perf_counter()
        words = read_i32_words(out)
        trace.update(readback_wall_s=time.perf_counter() - t0, readback_d2h_bytes=2048)
        raw = struct.pack("<512i", *words)
        trace.update(micro.compare_acc(f, raw), sentinel_words_remaining=words.count(mark))
        if k == 2048:
            # Only two fixed synthetic scalar witnesses are included in the receipt.
            logical = micro.decode_acc_n1_m_n0(raw)
            trace.update(witness_positive_i32=logical[8 * micro.N + 16], witness_negative_i32=logical[9 * micro.N + 16])
        hashes.append(digest(raw))
        require(trace["exact_accumulator_match"] and not trace["sentinel_words_remaining"]
                and trace.get("signed_witness_match", True), "integer_accumulator_mismatch")
    row.update(repeat_i32_words_identical=hashes[0] == hashes[1],
               peak_allocated_bytes=torch.npu.max_memory_allocated(0), peak_reserved_bytes=torch.npu.max_memory_reserved(0))
    t0 = time.perf_counter()
    row["operands_unchanged"] = tuple(raw_i8(t) for t in tensors[:4]) == expected_inputs
    row.update(input_audit_d2h_bytes=payload_bytes, input_audit_d2h_wall_s=time.perf_counter() - t0)
    require(row["repeat_i32_words_identical"] and row["operands_unchanged"], "repeat_or_operand_integrity_failure")
    row["phase"] = "complete"


def perform(report, sdk_path):
    def run_cases(torch, torch_npu, plat, tik, llvm, lib):
        import tik_i8_micro as micro
        require(Path(micro.__file__).resolve() == ROOT / "tik_i8_micro.py", "emitter_origin_changed")
        for k in micro.K_VALUES:
            report["phase"] = f"case_k{k}"
            row = {"shape_mkn": [16, k, 32], "launches": []}
            report["trials"].append(row)
            with build_kernel(micro, tik, k, llvm, row) as (obj, sym):
                execute_case(torch, torch_npu, micro, lib, obj, sym, k, row)
    with_checked_runtime(report, sdk_path, run_cases)


def with_checked_runtime(report, sdk_path, run_cases):
    report["phase"] = "pinned_runtime_import"
    roots = (RUNTIME / "site", VENV / "lib/python3.12/site-packages")
    origins = {k: module_origin(k, roots) for k in ("torch", "torch_npu")}
    module_origin("decorator", (RUNTIME / "compiler", sdk_path))
    tbe_origin = module_origin("tbe", (sdk_path,))
    llvm = resolve_objdump(sdk_path)
    report["compiler_tool_sha256"] = digest(read_small(llvm, 256 * 1024 * 1024))
    require(report["compiler_tool_sha256"] == OBJDUMP_SHA, "device_disassembler_identity_changed")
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
        with torch.inference_mode():
            # Establish the already selected Torch stream before using fa910a_init(0).
            context = torch.empty((32,), dtype=torch.int8, device="npu:0")
            torch.npu.synchronize()
            require(context.device.index == 0, "failed_torch_npu_context")
            run_cases(torch, torch_npu, plat, tik, llvm, native_bridge())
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
