#!/usr/bin/env python3
"""Standalone Larry audio Conv1d boundary diagnostic; never a worker overlay.

Only run --diagnostic-only on an explicitly authorized, freshly leased ts-58,
after the tracked experiment is ready. --describe is CPU/std-lib only. Nothing
here enables a new cast in Larry, imports model code, or starts a service.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import socket
import stat
import struct
import sys
import time
from time import perf_counter

if __package__:
    from . import larry_audio_probe_contract as contract
else:
    import larry_audio_probe_contract as contract

LATENT_SHAPE, PROJECTION_SHAPE = contract.LATENT_SHAPE, contract.PROJECTION_SHAPE

HOST = "ascend58"
HOME = Path("/home")
SCOPE = "larry_first_audio_projection_only"
RUNTIME = HOME / "h3-variants-437-copied-runtime"
PYTHON = HOME / "h3-variants-21-cpython-20261130/venv"
MODEL = HOME / "h3-variants-437-fl2va-source"
AUDIO = MODEL / "FL2VA/audio_vae"
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
MIN_REMAINING_NS = 300 * 10**9
MAX_HANDOFF_AGE_NS = 90 * 10**9
TREE_REVISION = "0919fb684102ef115126612f3fbb84d1027e7317"
TREE_MANIFEST_SHA = "27505a455257e52ba4d56757ab849e8480a4f21b1cfeaa1ffae4035ed6859eb9"
MODEL_BYTES = 605_429_308
MODEL_SHA = "37dddc2f3e6d5d5139d823d5ea283bbf304dadcb885b1ccda818aa13dade5ea2"
HEADER_BYTES = 122_960
HEADER_SHA = "c1a7c0a5c9f1905ba1f1659df4180f94ccf8ba614a07f526edb31bef2b37f3e2"
OMNI = RUNTIME / "omni/vllm_omni/diffusion/models/minimax_h3"
SOURCE_PINS = {
    MODEL / "verified-tree.json": "8a8b517d68c06d7b4fa480f29bde24f849382f5dc575441eacf7fbd8f7c59392",
    OMNI / "pipeline_minimax_h3.py": "f4be02f3aa3ee273a02bff491931fdf84a1acf4ee50051bd9d3106434514d473",
    OMNI / "vae.py": "b890a0e9a5558dbdaa8d3cc37ae2a6d4e4dc22305509b017c57043c20625eaf9",
    AUDIO / "config.json": "d8f3bcc62e23c7e9806970fa63cca6139c06faa3797cf9c94034f60db8512771",
    AUDIO / "minimax_h3_audio_vae.py": "63bc0dab6def69480cfd77ea820f9a9a84fc4bd6e56868e4f45ec1e1e200578f",
    AUDIO / "dac_audio_vae.py": "ec04939602d4710d039e83f558a7572547669652f7fa967e3de0a3b6c48cfd48",
}
LANES = (
    ("original_first", "none"),
    ("early_first", "before"),
    ("early_repeat", "before"),
    ("late_first", "after"),
    ("late_repeat", "after"),
    ("original_again", "none"),
)
PRIVATE_DIRS = {
    "HOME": "home", "TMPDIR": "tmp", "XDG_CACHE_HOME": "cache",
    "ASCEND_CACHE_PATH": "cann", "ASCEND_WORK_PATH": "cann",
    "ASCEND_PROCESS_LOG_PATH": "log", "TORCH_EXTENSIONS_DIR": "extensions",
}
REQUIRED_ENV = {
    "ASCEND_RT_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "TORCH_COMPILE_DISABLE": "1",
}
# Only these complete single-line messages mean "Half input against FP32
# projection parameters". Spellings were taken from real torch 2.10.0+cpu
# conv1d rejections: the bias form prints lowercase "float", the weight-only
# form is "expected scalar type Half but found Float" (expected = input dtype,
# found = weight dtype). Their reverses -- FP32 input against a Half parameter
# -- are NOT evidence and must never match. Any second line means an async or
# backend failure. NPU-only spellings below are direction-unambiguous but have
# not been observed on this host's runtime, so they are accepted, not proven.
_HALF = r"(?:c10::Half|torch\.npu\.HalfTensor|torch\.HalfTensor|torch\.npu\.Half|torch\.Half|Half|half)"
_FLOAT = r"(?:float|Float|c10::Float|torch\.npu\.FloatTensor|torch\.FloatTensor|torch\.npu\.Float|torch\.Float)"
DTYPE_REJECTIONS = {
    "input_bias_type_mismatch": re.compile(
        rf"Input type \({_HALF}\) and bias type \({_FLOAT}\) should be the same\.?"),
    "input_weight_type_mismatch": re.compile(
        rf"Input type \({_HALF}\) and weight type \({_FLOAT}\) should be the same\.?"),
    "expected_half_found_float": re.compile(r"expected scalar type Half but found Float\.?"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def describe():
    return {
        "scope": SCOPE,
        "executed": False, "needs_authorized_live_lease_and_project_registration": True,
        "expected_host": HOST, "expected_physical_device": 0, "latent_shape": LATENT_SHAPE,
        "projection_weight_shape": PROJECTION_SHAPE, "projection_dtype": "float32",
        "fixture_half_sha256": sha(contract.fixture_half_bytes()), "fixture_is_real_larry_latent": False,
        "ordered_trial_plan": LANES, "checkpoint_sha256": MODEL_SHA,
        "header_sha256": HEADER_SHA, "tree_manifest_sha256": TREE_MANIFEST_SHA,
        "source_pins": {p.name: pin for p, pin in SOURCE_PINS.items()},
        "sampler_or_service_changed": False, "precision_accepted": False,
    }


def private_dir(path):
    if path.resolve() != path or not path.is_dir():
        return False
    s = path.stat()
    return s.st_uid == os.geteuid() and not s.st_mode & 0o077


def gate():
    """Local guards supplement, not replace, devbox's live lease and Issue check."""
    if (platform.system(), platform.machine(), socket.gethostname(), sys.byteorder) != (
        "Linux", "aarch64", HOST, "little",
    ):
        raise ValueError("exact leased ts-58 / Linux aarch64 expected")
    if Path(sys.prefix) != PYTHON or not sys.dont_write_bytecode or not sys.flags.no_user_site:
        raise ValueError("use the staged private venv with -s -B")
    root = Path.cwd()
    if (root.parent != HOME or not re.fullmatch(r"h3-larry-audio-probe-[a-z0-9]{8,32}", root.name)
            or not private_dir(root) or Path(__file__).resolve().parent != root):
        raise ValueError("new canonical owner-private diagnostic root required")
    if any(os.environ.get(k) != v for k, v in REQUIRED_ENV.items()):
        raise ValueError("require offline no-autoload, no-compile and only physical device 0")
    if any(os.environ.get(k) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LD_PRELOAD")):
        raise ValueError("inherited worker/group state is not permitted")
    if os.environ.get("ASCEND_VISIBLE_DEVICES", "0") != "0":
        raise ValueError("inherited Ascend visibility differs")
    for key, subdir in PRIVATE_DIRS.items():
        p = root / subdir
        if os.environ.get(key) != str(p) or not private_dir(p):
            raise ValueError(f"{key} must point to its experiment-private directory")
    return root


def regular(path):
    if path.resolve() != path:
        raise ValueError("input path is not canonical")
    return open(path, "rb", buffering=0, opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK))


def fingerprint(s):
    if not stat.S_ISREG(s.st_mode) or s.st_uid != os.geteuid() or s.st_mode & 0o022:
        raise ValueError("input must be a stable owner-controlled regular file")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def small_pin(path, expected):
    with regular(path) as f:
        before = fingerprint(os.fstat(f.fileno()))
        if not 0 < before[2] <= 1 << 20:
            raise ValueError("input does not match bounded source/config size")
        data = f.read((1 << 20) + 1)
        if len(data) != before[2] or before != fingerprint(os.fstat(f.fileno())) or sha(data) != expected:
            raise ValueError("pinned source/config checksum mismatch")
    return data


def read_boot_clock():
    """Sample elapsed time including suspend; never consult the host wall clock."""
    return BOOT_ID.read_text(encoding="ascii").strip(), time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def check_execution_gate(value, *, boot_id, boottime_ns, runner_sha, contract_sha):
    """Check the attestation, not the authority to take a lease.

    The target samples BOOTTIME *before* the controller verifies the live
    lease. Subtracting the full sample age thus conservatively bounds the
    remaining time without comparing the machines' wall clocks.
    """
    fields = {"scope", "start_comment", "project_in_progress_verified", "lease", "lease_clock",
              "runner_sha256", "contract_sha256"}
    if type(value) is not dict or set(value) != fields:
        raise ValueError("missing exact execution handoff fields")
    comment = value["start_comment"]
    if (value["scope"] != SCOPE or value["project_in_progress_verified"] is not True
            or type(comment) is not str
            or not re.fullmatch(r"https://github\.com/lvyufeng/h3-910a/issues/28#issuecomment-[1-9][0-9]{0,15}", comment)
            or value["runner_sha256"] != runner_sha or value["contract_sha256"] != contract_sha):
        raise ValueError("need the verified start comment, Project status and script pins")
    lease, clock = value["lease"], value["lease_clock"]
    if (type(lease) is not dict or set(lease) != {"host", "pool", "claimed_at", "expires_at"}
            or (lease["host"], lease["pool"]) != ("ts-58", "dormant")
            or any(type(lease[k]) is not str for k in ("claimed_at", "expires_at"))):
        raise ValueError("need the exact freshly granted ts-58 lease")
    if (type(clock) is not dict or set(clock) != {"controller_verified_at", "target_boot_id", "target_boottime_ns"}
            or type(clock["controller_verified_at"]) is not str
            or type(boot_id) is not str
            or not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", boot_id)
            or clock["target_boot_id"] != boot_id
            or type(clock["target_boottime_ns"]) is not int or type(boottime_ns) is not int):
        raise ValueError("need a controller UTC handoff bound to this target boot")
    anchor = clock["target_boottime_ns"]
    age = boottime_ns - anchor
    if anchor < 0 or not 0 <= age <= MAX_HANDOFF_AGE_NS:
        raise ValueError("target BOOTTIME sample is future or stale; do not launch")
    try:
        start, end, verified = map(datetime.fromisoformat, (
            lease["claimed_at"], lease["expires_at"], clock["controller_verified_at"],
        ))
    except ValueError as exc:
        raise ValueError("lease and verification timestamps must be ISO-8601") from exc
    if (any(t.utcoffset() != timedelta(0) for t in (verified, start, end)) or start > verified
            or end - start > timedelta(hours=1)):
        raise ValueError("controller must verify an active UTC lease with a bounded TTL")
    remaining = ((end - verified) // timedelta(microseconds=1)) * 1000 - age
    if remaining < MIN_REMAINING_NS:
        raise ValueError("lease must have at least five minutes after elapsed handoff time")
    return {"start_comment": comment, "lease_claimed_at": lease["claimed_at"], "lease_expires_at": lease["expires_at"],
            "lease_clock_basis": "controller_utc_minus_target_boottime_age",
            "lease_controller_verified_at": clock["controller_verified_at"],
            "lease_handoff_age_ns": age, "lease_remaining_lower_bound_ns": remaining}


def approval(root):
    with regular(root / "execution-gate.json") as f:
        st = os.fstat(f.fileno())
        before = fingerprint(st)
        if st.st_mode & 0o077 or not 0 < st.st_size <= 4096:
            raise ValueError("execution handoff must be owner-private and bounded")
        raw = f.read(4097)
        if len(raw) != st.st_size or before != fingerprint(os.fstat(f.fileno())):
            raise ValueError("execution handoff changed while reading")
    runner_sha, contract_sha = sha(Path(__file__).read_bytes()), sha(Path(contract.__file__).read_bytes())
    boot_id, boottime_ns = read_boot_clock()
    return check_execution_gate(json.loads(raw), boot_id=boot_id, boottime_ns=boottime_ns,
                                runner_sha=runner_sha, contract_sha=contract_sha) | {
        "runner_sha256": runner_sha, "contract_sha256": contract_sha,
    }


def read_projection(path, *, size=MODEL_BYTES, digest=MODEL_SHA, header_size=HEADER_BYTES, header_sha=HEADER_SHA):
    """Rehash pinned checkpoint on host; materialize exactly two tensor slices."""
    with regular(path) as f:
        fd = f.fileno()
        before = fingerprint(os.fstat(fd))
        if before[2] != size or not 0 < header_size <= 1 << 20 or size <= 8 + header_size:
            raise ValueError("audio checkpoint length mismatch")
        if len(length := os.pread(fd, 8, 0)) != 8 or struct.unpack("<Q", length)[0] != header_size:
            raise ValueError("audio checkpoint header length mismatch")
        header = os.pread(fd, header_size, 8)
        if len(header) != header_size or sha(header) != header_sha:
            raise ValueError("audio checkpoint header checksum mismatch")
        bounds = contract.projection_offsets(header, size - 8 - header_size)
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("audio checkpoint full checksum mismatch")
        projections = {name: os.pread(fd, hi - lo, 8 + header_size + lo) for name, (lo, hi) in bounds.items()}
        if any(len(projections[name]) != hi - lo for name, (lo, hi) in bounds.items()):
            raise ValueError("short projection read")
        if before != fingerprint(os.fstat(fd)):
            raise ValueError("audio checkpoint changed during verification")
    return projections


def pinned_assets():
    if not private_dir(RUNTIME) or not private_dir(MODEL):
        raise ValueError("approved owner-private runtime and FL2VA trees required")
    data = {path: small_pin(path, pin) for path, pin in SOURCE_PINS.items()}
    receipt = json.loads(data[MODEL / "verified-tree.json"])
    if tuple(receipt.get(k) for k in ("host", "partition", "revision", "verified", "objects", "bytes", "pinned_manifest_sha256")) != (
        HOST, "FL2VA", TREE_REVISION, True, 81, 144_051_182_625, TREE_MANIFEST_SHA,
    ):
        raise ValueError("wrong original FL2VA stage receipt")
    means, stds = contract.audio_config(data[AUDIO / "config.json"])
    return means, stds, read_projection(AUDIO / "model.safetensors")


def check_module_origin(name, roots):
    """Resolve a top-level module without importing it, and reject fallback paths."""
    spec = importlib.util.find_spec(name)
    origin = None if spec is None or spec.origin is None else Path(spec.origin).resolve()
    if origin is None or not origin.is_file() or not any(origin.is_relative_to(p) for p in roots):
        raise ValueError(f"{name} must resolve to a file from the pre-staged runtime")
    return origin


def check_compiler_dependency():
    # CANN/GE hit this dependency during AB02 initialization, before a trial.
    # Do not import it here or fall back to a global or user-site installation.
    return check_module_origin("decorator", (RUNTIME / "compiler",))


def jit_compile_disabled(torch):
    """Read the staged runtime's JIT flag; never guess when the API is absent."""
    reader = getattr(getattr(torch, "npu", None), "is_jit_compile_false", None)
    state = None if reader is None else reader()
    if type(state) is not bool:
        raise ValueError("staged torch_npu does not expose a boolean JIT-compile state")
    return state


def set_jit_compile_disabled(torch, disabled):
    setter = getattr(getattr(torch, "npu", None), "set_compile_mode", None)
    if setter is None:
        raise ValueError("staged torch_npu does not expose set_compile_mode")
    setter(jit_compile=not disabled)
    if jit_compile_disabled(torch) is not disabled:
        raise ValueError("cannot establish the requested process-local JIT mode")


def dtype_rejection_kind(exc):
    """Recognize only a complete, single-line synchronous Half-input/F32-param error."""
    text = str(exc).strip()
    return next((name for name, pattern in DTYPE_REJECTIONS.items() if pattern.fullmatch(text)), None)


def make_inputs(torch, fixture, projection, device):
    def make(data, kind, shape):
        return torch.frombuffer(bytearray(data), dtype=kind).reshape(shape).to(device=device)

    return (
        make(fixture, torch.float16, LATENT_SHAPE),
        make(projection["dec_in_proj.weight"], torch.float32, PROJECTION_SHAPE),
        make(projection["dec_in_proj.bias"], torch.float32, PROJECTION_SHAPE[:1]),
    )


def normalize(torch, latent, means, stds, placement):
    if placement not in ("none", "before", "after"):
        raise ValueError("unrecognized diagnostic placement")
    # Companion to the pinned MiniMaxH3AudioVAE.decode_latent; fixed operation
    # order. Deliberately do not call a shared VAE or use FMA/addcmul.
    z = latent.float() if placement == "before" else latent
    mean = torch.tensor(means, device=z.device, dtype=z.dtype).view(1, LATENT_SHAPE[1], 1)
    std = torch.tensor(stds, device=z.device, dtype=z.dtype).view(1, LATENT_SHAPE[1], 1)
    normalized = z * std + mean
    incoming = normalized.float() if placement == "after" else normalized
    return z, normalized, incoming


def dtype_name(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def raw_bytes(torch, tensor):
    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def require_no_amp(torch):
    """Require the staged runtime to answer the NPU AMP query itself.

    A privateuseone/fallback answer cannot distinguish "AMP off" from "AMP state
    unknown for this backend", and torch 2.10.0+cpu raises RuntimeError for an
    unregistered 'npu' device. So only an explicit False on 'npu' is accepted;
    no TypeError fallback is allowed to stand in for the real NPU state.
    """
    try:
        enabled = torch.is_autocast_enabled("npu")
    except (RuntimeError, TypeError) as exc:
        raise ValueError("staged runtime cannot report NPU autocast state") from exc
    if enabled is not False:
        raise ValueError("could not verify non-autocast audio path")
    return enabled


def trial(torch, name, placement, latent, weight, bias, means, stds, evidence):
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    row = {"name": name, "placement": placement, "status": "started"}
    evidence["trials"].append(row)
    start = perf_counter()
    z, normalized, incoming = normalize(torch, latent, means, stds, placement)
    torch.npu.synchronize()
    row["widen_and_normalize_wall_ms"] = (perf_counter() - start) * 1_000
    row.update(vae_latent_dtype=dtype_name(z), normalized_dtype=dtype_name(normalized),
               projection_input_dtype=dtype_name(incoming), projection_weight_dtype=dtype_name(weight),
               projection_bias_dtype=dtype_name(bias), actual_npu_amp_enabled=require_no_amp(torch))
    latent_dtype = "float32" if placement == "before" else "float16"
    if (any(x.device != latent.device for x in (z, normalized, incoming, weight, bias))
            or (dtype_name(z), dtype_name(normalized), dtype_name(incoming), dtype_name(weight), dtype_name(bias)) != (
                latent_dtype, latent_dtype, "float16" if placement == "none" else "float32", "float32", "float32",
            ) or any(tuple(x.shape) != LATENT_SHAPE for x in (z, normalized, incoming))
            or tuple(weight.shape) != PROJECTION_SHAPE or tuple(bias.shape) != PROJECTION_SHAPE[:1]):
        raise ValueError("unexpected normalized latent/parameter route")
    t0 = perf_counter()
    prep = raw_bytes(torch, incoming)
    row["input_readback_wall_ms_outside_op_scope"] = (perf_counter() - t0) * 1_000
    row["projection_input_sha256"] = contract.compare_words(prep, prep, dtype=row["projection_input_dtype"])["left_sha256"]
    row["status"] = "projection_called"
    start = perf_counter()
    output = None
    try:
        output = torch.nn.functional.conv1d(incoming, weight, bias)
    except RuntimeError as exc:
        kind = dtype_rejection_kind(exc)
        if placement != "none" or kind is None:
            raise
        row["synchronous_error_kind"] = kind
    torch.npu.synchronize()  # A sync/async backend error is never the type-gate evidence above.
    row["conv1d_call_and_sync_wall_ms"] = (perf_counter() - start) * 1_000
    row["peak_process_allocator_bytes"] = {"allocated": torch.npu.max_memory_allocated(),
                                           "reserved": torch.npu.max_memory_reserved()}
    if "synchronous_error_kind" in row:
        row["status"] = "explicit_half_float_type_rejection"
        return row, prep, None
    if (output is None or output.device != latent.device
            or tuple(output.shape) != (LATENT_SHAPE[0], PROJECTION_SHAPE[0], LATENT_SHAPE[2])):
        raise ValueError("projected activation is missing, not on-device or wrong shape")
    if dtype_name(output) not in ("float32", "float16") or (placement != "none" and output.dtype != torch.float32):
        raise ValueError("unexpected projection output dtype")
    t0 = perf_counter()
    projected = raw_bytes(torch, output)
    row["output_readback_wall_ms_outside_op_scope"] = (perf_counter() - t0) * 1_000
    dtype = dtype_name(output)
    row.update(status="completed_and_synchronized", projection_output_dtype=dtype,
               projection_output_sha256=contract.compare_words(projected, projected, dtype=dtype)["left_sha256"])
    return row, prep, projected


def compare_trials(lhs, rhs):
    a, ain, aout = lhs
    b, bin_, bout = rhs
    result = {"left": a["name"], "right": b["name"], "statuses_equal": a["status"] == b["status"]}
    for key, x, y in (("input", ain, bin_), ("output", aout, bout)):
        dtype = a.get(f"projection_{key}_dtype")
        if dtype is not None and dtype == b.get(f"projection_{key}_dtype") and x is not None and y is not None:
            result[key] = contract.compare_words(x, y, dtype=dtype)
        else:
            result[key] = None  # No dtype cast to manufacture a comparable output.
    return result


def compare_lanes(results):
    pairs = (("original_first", "original_again"), ("early_first", "early_repeat"),
             ("late_first", "late_repeat"), ("early_first", "late_first"), ("original_first", "early_first"))
    comparisons = [compare_trials(results[a], results[b]) for a, b in pairs]
    first, again = (results[k][0] for k in pairs[0])
    repeat_input = comparisons[0]["input"]
    return {
        "strict_comparisons": comparisons,
        "original_repeat_same_explicit_rejection": bool(
            first["status"] == again["status"] == "explicit_half_float_type_rejection"
            and first.get("synchronous_error_kind") and first["synchronous_error_kind"] == again.get("synchronous_error_kind")
            and repeat_input and repeat_input["word_mismatches"] == 0
        ),
    }


def execute(report, means, stds, projection):
    report["phase"] = "tensor_runtime_import"
    roots = (RUNTIME / "site", PYTHON / "lib/python3.12/site-packages")
    origins = {name: check_module_origin(name, roots) for name in ("torch", "torch_npu")}
    import torch
    import torch_npu

    if (Path(torch.__file__).resolve(), Path(torch_npu.__file__).resolve()) != tuple(origins.values()):
        raise ValueError("loaded module provenance differs")
    report["phase"] = "device_initialization"
    if torch.npu.device_count() != 1:
        raise ValueError("exactly one device should be visible")
    torch.npu.set_device(0)
    if torch.npu.get_device_name(0) != "Ascend910A":
        raise ValueError("diagnostic is restricted to a true Ascend 910A")
    if torch.distributed.is_initialized():
        raise ValueError("no distributed process group in this diagnostic")
    report.update(device="Ascend910A", torch=str(torch.__version__), torch_npu=str(torch_npu.__version__))
    report["phase"] = "process_math_guard"
    report["npu_amp_at_entry"] = require_no_amp(torch)
    matmul, conv = torch.npu.matmul, torch.npu.conv
    old_modes = (matmul.allow_hf32, conv.allow_hf32)
    old_jit_disabled = jit_compile_disabled(torch)
    if any(type(v) is not bool for v in (*old_modes, old_jit_disabled)):
        raise ValueError("cannot record exact process math flags")
    report["hf32_process_original"] = dict(zip(("matmul", "conv"), old_modes))
    report["jit_compile_disabled_original"] = old_jit_disabled
    try:
        matmul.allow_hf32 = False
        conv.allow_hf32 = False
        if matmul.allow_hf32 is not False or conv.allow_hf32 is not False:
            raise ValueError("cannot establish no-HF32 process-only math")
        report["hf32_disabled_during_comparison"] = True
        # Process-local from here until exit. No warmup builds or runtime/image install.
        set_jit_compile_disabled(torch, True)
        report["jit_compile_disabled_during_comparison"] = True
        device = torch.device("npu", 0)
        fixture = contract.fixture_half_bytes()
        report["phase"] = "operand_transfer"
        with torch.inference_mode():
            start = perf_counter()
            latent, weight, bias = make_inputs(torch, fixture, projection, device)
            torch.npu.synchronize()
            report["initial_three_transfers_and_sync_wall_ms"] = (perf_counter() - start) * 1_000
            if any(x.device != device for x in (latent, weight, bias)) or dtype_name(latent) != "float16":
                raise ValueError("not the exact half fixture / three device operands")
            report["phase"] = "conv1d_trials"
            results = {name: trial(torch, name, where, latent, weight, bias, means, stds, report) for name, where in LANES}
            report["same_terminal_half_bytes_verified"] = raw_bytes(torch, latent) == fixture
            if not report["same_terminal_half_bytes_verified"]:
                raise ValueError("terminal fixture was modified")
            report.update(compare_lanes(results))
    finally:
        matmul.allow_hf32, conv.allow_hf32 = old_modes
        set_jit_compile_disabled(torch, old_jit_disabled)
        report["hf32_process_flags_restored"] = (matmul.allow_hf32, conv.allow_hf32) == old_modes
        report["jit_process_flag_restored"] = jit_compile_disabled(torch) is old_jit_disabled
        if not report["hf32_process_flags_restored"] or not report["jit_process_flag_restored"]:
            raise ValueError("process math state did not restore")


def write_new(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(value, f, allow_nan=False, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--describe", action="store_true")
    command.add_argument("--diagnostic-only", action="store_true")
    args = parser.parse_args(argv)
    plan = describe()
    if args.describe:
        print(json.dumps(plan, sort_keys=True))
        return 0
    root = gate()
    if os.path.lexists(root / "receipt.json"):
        raise FileExistsError("do not overwrite a past result")
    attestation = {"host": HOST, "pid": os.getpid(), "fixture_half_sha256": plan["fixture_half_sha256"], **approval(root)}
    write_new(root / "attempt.json", attestation)
    report = {**plan, "attempt": attestation, "trials": [], "phase": "compiler_dependency_preflight",
              "full_vae_or_av_executed": False, "dit_forwards": 0, "weights_or_activations_exported": False,
              "scope_limits": {"rank_max": None, "actual_kernel_or_copy_trace": None, "distributed_group": False,
                               "timings_are_single_process_wall_not_cuda_or_acl_event_times": True}}
    t0 = perf_counter()
    try:
        check_compiler_dependency()
        report.update(staged_decorator_origin_verified=True, phase="pinned_assets")
        asset_start = perf_counter()
        means, stds, projection = pinned_assets()
        report.update(asset_verification_wall_s=perf_counter() - asset_start, on_host_checkpoint_sha256_verified=True,
                      materialized_projection_bytes=sum(map(len, projection.values())))
        execute(report, means, stds, projection)
        report.update(executed=True, phase="completed_awaiting_review")
        rc = 0  # Receipt collection is success, not parity, adoption or deployability.
    except Exception as exc:
        report.update(error_type=type(exc).__name__, execution_incomplete=True)
        # Native error strings stay on this host under the owner-private root.
        write_new(root / "private-error.json", {"type": type(exc).__name__, "details": str(exc)[:4096]})
        rc = 1
    report["diagnostic_wall_s"] = perf_counter() - t0
    write_new(root / "receipt.json", report)
    print(json.dumps(report, allow_nan=False, sort_keys=True), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
