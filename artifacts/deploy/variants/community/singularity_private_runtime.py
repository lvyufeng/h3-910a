#!/usr/bin/env python3
"""R323: prepare/check an exact NEW private Singularity runtime; never launches.

Host operator explicitly runs prepare on ascend88. It copies the source runtime,
atomically replaces only two source files in the NEW copy, adds the exact R126
streaming-only compatibility module and produces a receipt. Existing Turbo
guards stay untouched/inactive (H3_VARIANT_ID must be absent). The independent
Singularity guard rejects alternate request roles and native schedule fallback.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import time

ALIAS = "minimax-h3-singularity-v2-ref2va"
SOURCE = Path("/data2/h3-variants-437-copied-runtime")
TARGET = Path("/data2/h3-variants-323-singularity-runtime")
MODEL = Path("/data2/h3-variants-323-singularity-control/model")
RUN = Path("/data2/h3-variants-323-singularity-run")
PORT = 28476
COMPAT = Path("/data2/h3-variants-322-vae-control/runtime_overlay/nan_compat_r126.py")
CANARY = Path("/data2/h3-variants-322-vae-control/exact-nan-322.json")
NAN_SHA = "425b31ed105dc490a2d9817a3769fa6a1c9f337bb21c63656cfc6c39eb0c4252"
HELPER = "entrypoints/openai/video/generation/helpers.py"
PIPE = "diffusion/models/minimax_h3/pipeline_minimax_h3.py"
PINS = {HELPER: "d5bc5cb997b83a7295231b72977ce1e0db45e1874df154b7f4b3264091958829",
        PIPE: "f4be02f3aa3ee273a02bff491931fdf84a1acf4ee50051bd9d3106434514d473"}
FORM_ANCHOR = "    input_references = input_references or []\n    input_reference_bytes: bytes | None = None\n"
FORM_INSERT = '''    # R323: independent native Ref2VA route, not the legacy Turbo gate.
    import os as _sing_os
    if _sing_os.environ.get("H3_SINGULARITY_PROFILE"):
        _sx = _parse_form_json(extra_params, expected_type=dict) or {}
        _sr = input_references or []
        _bad = (
            _sing_os.environ.get("H3_SINGULARITY_PROFILE") != "minimax-h3-singularity-v2-ref2va"
            or _sing_os.environ.get("H3_VARIANT_ID")
            or model != "minimax-h3-singularity-v2-ref2va" or num_inference_steps != 50
            or flow_shift != 12 or guidance_scale != 1 or generate_sound is not True
            or _sx != {"task": "ref2va", "audio_flow_shift": 3}
            or len(_sr) != 1 or input_reference is not None or lora is not None
            or num_outputs_per_prompt != 1 or num_frames not in (124, 243) or fps != 24
            or size not in ("832x480", "864x480", "1344x768")
            or seconds not in ("5", "10", 5, 10)
            or (num_frames == 124) != (str(seconds) == "5")
            or any(x is not None for x in (control_reference, control_type, image_reference,
                video_reference, audio_reference, source_video, source_audio, video_noise_mask,
                audio_noise_mask, negative_prompt, guidance_scale_2, true_cfg_scale, boundary_ratio,
                width, height, short_edge, aspect_ratio, start_time_seconds, sound_duration,
                frame_interpolation_exp, frame_interpolation_scale, frame_interpolation_model_path))
            or enable_frame_interpolation not in (None, False) or quality != "lossless"
        )
        if not _bad:
            _bad = (Path(_sr[0].filename or "").suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"))
        if _bad:
            raise HTTPException(status_code=422, detail=(
                "Independent Singularity requires its exact model, native50/12/3, Ref2VA, "
                "one inline input_references image, 124/243 frames, generated sound, no LoRA/URL/edit/Turbo."))
'''
PIPE_ANCHOR = "        base_schedule, num_steps = self._resolve_sigma_positions(task, sampling)\n"
PIPE_INSERT = '''        import os as _sing_os
        if _sing_os.environ.get("H3_SINGULARITY_PROFILE"):
            if (_sing_os.environ.get("H3_VARIANT_ID")
                    or _sing_os.environ.get("H3_SINGULARITY_PROFILE") != "minimax-h3-singularity-v2-ref2va"
                    or self.partition != "ref2va" or task != "ref2va"
                    or base_schedule is not None or num_steps != 50
                    or sampling.num_inference_steps != 50 or self._fasth3 is not None
                    or float(extra.get("flow_shift", self.default_video_shift)) != 12
                    or float(extra.get("audio_flow_shift", self.default_audio_shift)) != 3):
                raise OmniClientError("Independent Singularity refused a changed/native-default/Turbo trajectory")
            logger.info("h3_singularity_native_request alias=%s partition=%s task=%s nfe=%d shifts=12/3",
                        _sing_os.environ["H3_SINGULARITY_PROFILE"], self.partition, task, num_steps)
'''
DECODE_ANCHOR = "        from vllm_omni.diffusion.utils.chunked_video import decode_to_mp4 as decode_chunks_to_mp4\n"
DECODE_INSERT = '''        import os as _sing_decode_os
        if _sing_decode_os.environ.get("H3_SINGULARITY_PROFILE"):
            from singularity_compat.nan_compat_r126 import half_nan_scope as _sing_nan_scope
            _sing_decode_original = decode_chunks_to_mp4
            def decode_chunks_to_mp4(*args, **kwargs):
                import time as _sing_time
                _start = _sing_time.perf_counter()
                with _sing_nan_scope() as _counter:
                    _video = _sing_decode_original(*args, **kwargs)
                logger.info("h3_singularity_stream_decode nan_compat_calls=%d wall_s=%.6f",
                            _counter["calls"], _sing_time.perf_counter() - _start)
                return _video
'''


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_bytes(path, pin=None):
    if not path.is_absolute() or path.resolve() != path or not path.is_file() or path.stat().st_size > 2 * 1024**2:
        raise ValueError("Expected a small canonical exact source")
    data = path.read_bytes()
    if pin and hashlib.sha256(data).hexdigest() != pin:
        raise ValueError(f"Exact source mismatch: {path}")
    return data


def patch_source(data, which):
    if hashlib.sha256(data).hexdigest() != PINS[which]:
        raise ValueError("Source is not the reviewed private R322 stage")
    text = data.decode()
    if which == HELPER:
        if text.count(FORM_ANCHOR) != 1:
            raise ValueError("Expected one normal multipart parser anchor")
        # pathlib.Path is already imported by the exact native helper.
        text = text.replace(FORM_ANCHOR, FORM_INSERT + FORM_ANCHOR)
    else:
        if text.count(PIPE_ANCHOR) != 1 or text.count(DECODE_ANCHOR) != 1:
            raise ValueError("Expected exact native request/stream decode anchors")
        text = text.replace(PIPE_ANCHOR, PIPE_ANCHOR + PIPE_INSERT)
        text = text.replace(DECODE_ANCHOR, DECODE_ANCHOR + DECODE_INSERT)
    compile(text, which, "exec")
    return text.encode()


def private_root(path, *, exists=True):
    if not path.is_absolute() or path.resolve() != path or path.parent != Path("/data2") or not path.name.startswith("h3-variants-"):
        raise ValueError("Only canonical explicit /data2/h3-variants-* scratch roots")
    if exists and (not path.is_dir() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077):
        raise ValueError("Existing root must be owner-private")
    if not exists and (path.exists() or path.is_symlink()):
        raise FileExistsError("New independent runtime required")


def validate_model(model, *, rehash_shards=True):
    if model != MODEL or model.resolve() != model:
        raise ValueError("Wrong exact materialized model root")
    from singularity_launch import SINGULARITY, PREPARE_RECEIPT_SHA, BASE_MANIFEST_SHA
    preflight = json.loads(source_bytes(model / "preflight.json"))
    if (preflight.get("alias"), preflight.get("scope"), preflight.get("service_enabled"),
        preflight.get("converted", {}).get("prepare_receipt_sha256"), preflight.get("official_assets", {}).get("manifest_sha256")) != (
        ALIAS, "private_singularity_ref2va_preflight_not_service_or_inference", False, PREPARE_RECEIPT_SHA, BASE_MANIFEST_SHA):
        raise ValueError("Missing actual full converted/official-asset preflight")
    cfg = json.loads(source_bytes(model / "runtime_config.json"))
    if (cfg.get("model"), cfg.get("model_class_name"), cfg.get("task_type"), cfg.get("dtype"),
        cfg.get("enable_cpu_offload"), cfg.get("enable_layerwise_offload"), cfg.get("enable_distributed_layerwise_offload")) != (
        str(model / "Ref2VA"), "MiniMaxH3Pipeline", "ref2va", "float16", False, False, False):
        raise ValueError("Native role or resident dtype/offload contract differs")
    expected_parallel = {"tensor_parallel_size": 2, "ulysses_degree": 4, "ring_degree": 1, "allgather_degree": 1,
                         "text_encoder_tp_size": 8, "cfg_parallel_size": 1, "vae_patch_parallel_size": 8, "use_hsdp": False}
    if cfg.get("parallel_config") != expected_parallel or cfg.get("lora_path") is not None or cfg.get("diffusion_offload_config") is not None:
        raise ValueError("No parallel/offload/adapter fallback permitted")
    part = model / "Ref2VA"
    index = json.loads(source_bytes(part / "model_index.json"))
    release = index.get("_minimax_h3", {})
    if release.get("partition") != "ref2va" or release.get("tasks") != ["ref2va"] or release.get("base_schedule") is not None or release.get("sigma_shift_scales") != {"video": 12., "audio": 3.}:
        raise ValueError("Not the independently indexed native Ref2VA partition")
    if (model / "FL2VA").exists():
        raise ValueError("Do not expose an alternate FL2VA model through this root")
    # Repeat full converted readback after materialization; a stale preflight
    # record cannot authorize changed trunk bytes on the NPU receiver.
    if set(preflight.get("converted", {}).get("shards", {})) != {f"model-{i:05d}-of-00013.safetensors" for i in range(1, 14)}:
        raise ValueError("Full exact 13 converted shards required, not a thin preflight marker")
    if (preflight["converted"].get("files_bytes"), preflight["converted"].get("full_readback_reverified_now")) != (66280485392, True):
        raise ValueError("Missing complete converted full-byte readback")
    if (preflight["official_assets"].get("host"), preflight["official_assets"].get("root")) != ("ascend88", "/data2/h3-variants-322-ref2va"):
        raise ValueError("Official assets must use the exact verified Ref2VA receiver")
    official_root = Path(preflight["official_assets"]["root"])
    official_receipt = official_root / "verified-tree.json"
    if digest(official_receipt) != preflight["official_assets"].get("stage_receipt_sha256"):
        raise ValueError("Official assets receiver receipt changed since full role preflight")
    for role in ("text_encoder", "processor", "tokenizer", "video_vae", "audio_vae"):
        if (part / role).resolve(strict=True) != Path("/data2/h3-variants-322-ref2va/Ref2VA") / role:
            raise ValueError("A required component points outside the approved official Ref2VA role")
    trunk = (part / "transformer").resolve(strict=True)
    for name, row in preflight["converted"]["shards"].items():
        path = trunk / name
        if path.resolve() != path or path.stat().st_size != row["bytes"]:
            raise ValueError("Converted native shard path/size changed since CPU/full-byte preflight")
        if rehash_shards and digest(path) != row["sha256"]:
            raise ValueError("Converted native shard changed since CPU/full-byte preflight")
    return preflight


def prepare(source=SOURCE, target=TARGET, compat=COMPAT, canary=CANARY, model=MODEL):
    if (source, target, compat, canary, model) != (SOURCE, TARGET, COMPAT, CANARY, MODEL):
        raise ValueError("R323 operator must use exact reviewed paths")
    private_root(source); private_root(target, exists=False)
    # Setup checks the complete receipt/shape/path scope, but defers the one
    # expensive 66 GB receiver rehash to check immediately before actual start.
    validate_model(model, rehash_shards=False)
    compat_data = source_bytes(compat, NAN_SHA)
    proof = json.loads(source_bytes(canary))
    if (proof.get("host"), proof.get("passed"), proof.get("calls"), proof.get("scope_restored"), proof.get("source_sha256")) != (
        "ascend88", True, 24, True, NAN_SHA):
        raise ValueError("Passing same-host R126 bit-level compatibility canary required")
    patches = {name: patch_source(source_bytes(source / "omni/vllm_omni" / name, pin), name) for name, pin in PINS.items()}
    claim = target.with_name(target.name + ".prepare.claim")
    with claim.open("x") as handle:
        json.dump({"alias": ALIAS, "pid": os.getpid(), "source": str(source)}, handle)
    # No symlink tree that could route writes to installed/runtime source files.
    shutil.copytree(source, target, symlinks=True)
    target.chmod(0o700)
    # Before any replacement, prove every patched parent is a physical path in
    # the new copy; symlinked Python binaries elsewhere are never edited.
    for name in patches:
        path = target / "omni/vllm_omni" / name
        if path.resolve() != path or not path.is_file():
            raise ValueError("Copied patch destination points outside its new runtime")
    for name, data in patches.items():
        path = target / "omni/vllm_omni" / name
        pending = path.with_suffix(".singularity-pending")
        with pending.open("xb") as handle: handle.write(data)
        os.replace(pending, path)
    package = target / "singularity_compat"; package.mkdir(mode=0o700)
    (package / "__init__.py").write_text("")
    with (package / "nan_compat_r126.py").open("xb") as handle: handle.write(compat_data)
    report = {"scope": "isolated_singularity_ref2va_native_runtime", "alias": ALIAS, "source": str(source),
        "target": str(target), "model": str(model), "inputs": PINS,
        "outputs": {name: hashlib.sha256(data).hexdigest() for name, data in patches.items()},
        "nan_compat_sha256": NAN_SHA, "compat_canary_sha256": digest(canary),
        "request_wire": "one inline multipart input_references image; task=ref2va",
        "schedule": {"evaluations": 50, "video_shift": 12, "audio_shift": 3, "native": True},
        "runtime_cpu_offload": False, "existing_runtime_or_model_modified": False, "service_started": False}
    with (target / "singularity-runtime.json").open("x") as handle: json.dump(report, handle, indent=2)
    return report


def check(target=TARGET, model=MODEL):
    if target != TARGET or model != MODEL:
        raise ValueError("Wrong private instance paths")
    private_root(target); validate_model(model)
    report = json.loads(source_bytes(target / "singularity-runtime.json"))
    if (report.get("scope"), report.get("alias"), report.get("model"), report.get("nan_compat_sha256")) != (
        "isolated_singularity_ref2va_native_runtime", ALIAS, str(model), NAN_SHA):
        raise ValueError("Wrong independent runtime receipt")
    if set(report.get("outputs", {})) != set(PINS) or report.get("inputs") != PINS:
        raise ValueError("Exact helper and pipeline patch census required")
    for name, sha in report["outputs"].items():
        source_bytes(target / "omni/vllm_omni" / name, sha)
    source_bytes(target / "singularity_compat/nan_compat_r126.py", NAN_SHA)
    fa = target / "omni/vllm_omni/diffusion/attention/backends/fa910a.py"
    source_bytes(fa, "f4252782f5e0b7c059e8466495d4f85986b8e8df6d87ba4efa6d8ccfffc3fbb1")
    source_bytes(target / "fa/libfa910a.so", "bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "check"))
    p.add_argument("--expect-host", required=True, choices=("ascend88",))
    a = p.parse_args()
    if os.uname().sysname != "Linux" or socket.gethostname() != a.expect_host:
        p.error("Only the explicitly leased exact operator host")
    os.umask(0o077)
    print(json.dumps(prepare() if a.action == "prepare" else check(), indent=2), flush=True)


if __name__ == "__main__":
    main()
