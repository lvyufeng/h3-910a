"""Strict first-local complete audiovisual (A/V) deploy receipt.

Purpose
-------
Record, as early as possible, that the *first local complete* deploy produced a
complete A/V output for an explicitly expected model/task/steps/audio/video
shape — without ever pretending that an unsigned, host-only file check is
independent trust.

Trust model (deliberately explicit)
-----------------------------------
* ``verification.scope`` must be ``"host_only"``: hashes were produced on the
  candidate host, by a declared command. This is a *declaration*, not a
  signature and not independent verification.
* ``trust.signed`` and ``trust.independent_verification`` must be **false**.
  Claims of signing/independent verification are rejected: this harness cannot
  verify them offline and must not launder them into trust.
* The checker therefore returns ``e2e_promotable: false`` unconditionally. A
  deploy receipt can be *acceptable as a deploy completeness record* while still
  being ineligible as E2E evidence (which is reserved for live receipts verified
  through :mod:`provenance` and the gates).
* The embedded ``provenance``/``host`` blocks are validated with the same live
  chain as normal receipts (claimed host, lease, fully-resident, no-offload
  evidence, attestation) so the deploy receipt cannot substitute a weaker chain.

Strictness
----------
* Expected shape is declared once; actual deploy values must match it exactly
  (model id/revision/artifact hash, task, steps, audio rate/channels/samples,
  video frame count/width/height/fps).
* All expected output kinds must be present exactly once (``video`` and
  ``audio``; ``muxed_av`` optional only if declared). Missing output → partial.
* Every output must be bound to the host-side file hash manifest
  (``verification.file_hashes``) with the same SHA-256, and output hashes must be
  distinct, so a file cannot be silently replaced by another artifact or reused
  for two roles.
* Output durations must agree with their own probe fields and with the expected
  shape; frame counts and audio sample counts must match exactly.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

from . import schema

DEPLOY_SCHEMA = "h3.video_variant.deploy_receipt/v1"
CHECK_SCHEMA = "h3.video_variant.deploy_receipt_check/v1"
TASKS = ("T2VA", "FL2VA", "REF2VA", "I2VA")
MODEL_TYPES = ("base", "distilled_lora", "renoise")
# Unnumbered 910B is the 910A-generation silicon; suffixed SKUs (910B3,
# 910PremiumA, …) are different hardware and are rejected here.
PINNED_CARD_MODELS = ("910A", "910B")
PINNED_PRECISIONS = ("fp16",)  # 910A has no native BF16
MODE_DIMENSIONS = {
    ("480p", 5.0): (832, 480),
    ("480p", 10.0): (832, 480),
    ("768p", 5.0): (1344, 768),
    ("768p", 10.0): (1344, 768),
}
ALL_OUTPUT_KINDS = ("video", "audio", "muxed_av")
REQUIRED_OUTPUTS = ("muxed_av",)  # the deliverable must be a playable MP4 with stereo audio
TRUST_LEVEL = "declared_unsigned_host_file_verified"
DURATION_TOLERANCE_S = 1e-3
RETENTION_MIN_S = 3600.0  # evidence must be retained for at least one hour after the deploy


class DeployReceiptError(ValueError):
    """Raised when a deploy receipt is structurally invalid or untrustworthy."""

    def __init__(self, message: str, problems: Iterable[str] | None = None) -> None:
        self.problems = list(problems or [])
        detail = message if not self.problems else message + ": " + "; ".join(self.problems)
        super().__init__(detail)


# --------------------------------------------------------------------------- #
# Small typed accessors (same style as schema, local to this contract)
# --------------------------------------------------------------------------- #
def _mapping(value: Any, path: str, problems: list[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        problems.append(f"{path} must be an object, got {type(value).__name__}")
        return {}
    return value


def _str(value: Any, path: str, problems: list[str]) -> str:
    if not isinstance(value, str) or not value.strip():
        problems.append(f"{path} must be a non-empty string")
        return ""
    return value


def _int(value: Any, path: str, problems: list[str], *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        problems.append(f"{path} must be an integer, got {type(value).__name__}")
        return -1
    if value < minimum:
        problems.append(f"{path} must be >= {minimum}, got {value}")
    return value


def _number(value: Any, path: str, problems: list[str], *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        problems.append(f"{path} must be a number, got {type(value).__name__}")
        return float("nan")
    number = float(value)
    if not math.isfinite(number):
        problems.append(f"{path} must be finite")
    elif positive and number <= 0:
        problems.append(f"{path} must be > 0, got {number}")
    return number


def _sha(value: Any, path: str, problems: list[str]) -> str:
    text = _str(value, path, problems)
    if text and (len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text.lower())):
        problems.append(f"{path} must be a 64-character hex SHA-256")
    return text.lower()


def _bool(value: Any, path: str, problems: list[str]) -> bool | None:
    if not isinstance(value, bool):
        problems.append(f"{path} must be a boolean")
        return None
    return value


# --------------------------------------------------------------------------- #
# Construction helpers (used by fixtures/operators; no measurement here)
# --------------------------------------------------------------------------- #
def make_expected(
    *,
    model_id: str,
    revision: str,
    artifact_sha256: str,
    model_type: str = "distilled_lora",
    task: str,
    steps: int,
    nfe: int | None = None,
    sample_rate_hz: int,
    channels: int,
    samples: int,
    frame_count: int,
    width: int,
    height: int,
    fps: float,
    resolution: str = "768p",
    requested_seconds: float = 5.0,
    outputs: Iterable[str] = ("video", "audio", "muxed_av"),
) -> dict[str, Any]:
    """Build the expected shape block with derived durations."""
    return {
        "model": {
            "id": model_id,
            "type": model_type,
            "revision": revision,
            "artifact_sha256": artifact_sha256,
        },
        "task": task,
        "steps": int(steps),
        "nfe": int(nfe if nfe is not None else steps),
        "mode": {"resolution": resolution, "requested_seconds": float(requested_seconds)},
        "audio": {
            "sample_rate_hz": int(sample_rate_hz),
            "channels": int(channels),
            "samples": int(samples),
            "duration_s": int(samples) / float(sample_rate_hz),
        },
        "video": {
            "frame_count": int(frame_count),
            "width": int(width),
            "height": int(height),
            "fps": float(fps),
            "duration_s": int(frame_count) / float(fps),
        },
        "outputs": list(outputs),
    }


def build_deploy_receipt(
    *,
    receipt_id: str,
    created_unix: float,
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    outputs: Iterable[Mapping[str, Any]],
    verification: Mapping[str, Any],
    trust: Mapping[str, Any],
    provenance: Mapping[str, Any],
    host: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble and validate a deploy receipt (shapes are supplied by the host)."""
    receipt = {
        "schema": DEPLOY_SCHEMA,
        "receipt_id": receipt_id,
        "created_unix": created_unix,
        "expected": dict(expected),
        "actual": dict(actual),
        "outputs": [dict(output) for output in outputs],
        "verification": dict(verification),
        "trust": dict(trust),
        "provenance": dict(provenance),
        "host": dict(host),
    }
    return validate_deploy_receipt(receipt)


# --------------------------------------------------------------------------- #
# Structural validation
# --------------------------------------------------------------------------- #
_AUDIO_PROBE_KEYS = ("sample_rate_hz", "channels", "samples", "duration_s")
_VIDEO_PROBE_KEYS = ("frame_count", "width", "height", "fps", "duration_s")


def _validate_expected(expected: Mapping[str, Any], problems: list[str]) -> dict[str, Any]:
    model = _mapping(expected.get("model"), "expected.model", problems)
    _str(model.get("id"), "expected.model.id", problems)
    _str(model.get("revision"), "expected.model.revision", problems)
    _sha(model.get("artifact_sha256"), "expected.model.artifact_sha256", problems)
    model_type = _str(model.get("type"), "expected.model.type", problems)
    if model_type and model_type not in MODEL_TYPES:
        problems.append(f"expected.model.type must be one of {MODEL_TYPES}, got {model_type!r}")

    task = _str(expected.get("task"), "expected.task", problems)
    if task and task.upper() not in TASKS:
        problems.append(f"expected.task must be one of {TASKS}, got {task!r}")
    _int(expected.get("steps"), "expected.steps", problems, minimum=1)
    nfe = _int(expected.get("nfe"), "expected.nfe", problems, minimum=1)
    if isinstance(expected.get("steps"), int) and nfe > 0 and expected.get("steps") != nfe:
        problems.append(
            f"expected.nfe must equal expected.steps (declared NFE); got nfe={nfe}, steps={expected.get('steps')}"
        )

    mode = _mapping(expected.get("mode"), "expected.mode", problems)
    resolution = _str(mode.get("resolution"), "expected.mode.resolution", problems)
    requested_seconds = _number(
        mode.get("requested_seconds"), "expected.mode.requested_seconds", problems, positive=True
    )

    audio = _mapping(expected.get("audio"), "expected.audio", problems)
    sample_rate = _int(audio.get("sample_rate_hz"), "expected.audio.sample_rate_hz", problems, minimum=1)
    channels = _int(audio.get("channels"), "expected.audio.channels", problems, minimum=1)
    if channels not in (1, 2) and channels > 0:
        problems.append("expected.audio.channels must be 1 or 2")
    samples = _int(audio.get("samples"), "expected.audio.samples", problems, minimum=1)
    audio_duration = _number(audio.get("duration_s"), "expected.audio.duration_s", problems, positive=True)

    video = _mapping(expected.get("video"), "expected.video", problems)
    frame_count = _int(video.get("frame_count"), "expected.video.frame_count", problems, minimum=1)
    width = _int(video.get("width"), "expected.video.width", problems, minimum=1)
    height = _int(video.get("height"), "expected.video.height", problems, minimum=1)
    fps = _number(video.get("fps"), "expected.video.fps", problems, positive=True)
    video_duration = _number(video.get("duration_s"), "expected.video.duration_s", problems, positive=True)

    outputs = expected.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        problems.append("expected.outputs must be a non-empty list")
        outputs = []
    for kind in outputs:
        if kind not in ALL_OUTPUT_KINDS:
            problems.append(f"expected.outputs entry {kind!r} must be one of {ALL_OUTPUT_KINDS}")
    if len(set(outputs)) != len(outputs):
        problems.append("expected.outputs must not contain duplicates")
    missing_required = [kind for kind in REQUIRED_OUTPUTS if kind not in outputs]
    if missing_required:
        problems.append(f"expected.outputs must include the complete A/V set {REQUIRED_OUTPUTS}")

    if sample_rate > 0 and samples > 0 and math.isfinite(audio_duration):
        derived = samples / sample_rate
        if abs(derived - audio_duration) > DURATION_TOLERANCE_S:
            problems.append(
                f"expected.audio duration inconsistent: samples/rate={derived:.6f}s vs declared {audio_duration:.6f}s"
            )
    if fps > 0 and frame_count > 0 and math.isfinite(video_duration):
        derived = frame_count / fps
        if abs(derived - video_duration) > DURATION_TOLERANCE_S:
            problems.append(
                f"expected.video duration inconsistent: frames/fps={derived:.6f}s vs declared {video_duration:.6f}s"
            )
    if resolution and math.isfinite(requested_seconds):
        dimensions = MODE_DIMENSIONS.get((resolution, float(requested_seconds)))
        if dimensions is None:
            problems.append(
                "expected.mode must be one of "
                f"{sorted(MODE_DIMENSIONS)}; got {(resolution, requested_seconds)!r}"
            )
        elif (width, height) != dimensions:
            problems.append(
                f"expected.mode {resolution}/{requested_seconds:g}s requires {dimensions[0]}x{dimensions[1]}, "
                f"got {width}x{height}"
            )
    return {
        "model": dict(model),
        "task": task.upper() if task else task,
        "steps": expected.get("steps"),
        "nfe": expected.get("nfe"),
        "mode": {"resolution": resolution, "requested_seconds": requested_seconds},
        "audio": dict(audio),
        "video": dict(video),
        "outputs": list(outputs),
    }


_FORBIDDEN_OUTPUT_KEYS = ("bytes_base64", "content", "data", "frames", "media", "payload")


def _validate_stream(stream: Mapping[str, Any], path: str, problems: list[str]) -> dict[str, Any]:
    codec_type = _str(stream.get("codec_type"), f"{path}.codec_type", problems)
    if codec_type not in ("video", "audio"):
        problems.append(f"{path}.codec_type must be 'video' or 'audio', got {codec_type!r}")
    codec_name = _str(stream.get("codec_name"), f"{path}.codec_name", problems)
    for key in ("duration_s",):
        if key in stream:
            _number(stream.get(key), f"{path}.{key}", problems, positive=True)
    if codec_type == "video":
        for key in ("width", "height", "frame_count"):
            if key in stream:
                _int(stream.get(key), f"{path}.{key}", problems, minimum=1)
        if "fps" in stream:
            _number(stream.get("fps"), f"{path}.fps", problems, positive=True)
    elif codec_type == "audio":
        if "channels" in stream:
            channels = _int(stream.get("channels"), f"{path}.channels", problems, minimum=1)
            if channels > 2:
                problems.append(f"{path}.channels must be 1 or 2 (stereo evidence), got {channels}")
        if "sample_rate_hz" in stream:
            _int(stream.get("sample_rate_hz"), f"{path}.sample_rate_hz", problems, minimum=1)
        if "samples" in stream:
            _int(stream.get("samples"), f"{path}.samples", problems, minimum=1)
    return {"codec_type": codec_type, "codec_name": codec_name, **dict(stream)}


def _validate_output(output: Mapping[str, Any], index: int, problems: list[str]) -> dict[str, Any]:
    path = f"outputs[{index}]"
    for forbidden in _FORBIDDEN_OUTPUT_KEYS:
        if forbidden in output:
            problems.append(f"{path}.{forbidden} is forbidden (hashes/counts/streams only, no media payload)")
    kind = _str(output.get("kind"), f"{path}.kind", problems)
    if kind and kind not in ALL_OUTPUT_KINDS:
        problems.append(f"{path}.kind must be one of {ALL_OUTPUT_KINDS}, got {kind!r}")
    _str(output.get("path"), f"{path}.path", problems)
    _sha(output.get("sha256"), f"{path}.sha256", problems)
    _int(output.get("bytes"), f"{path}.bytes", problems, minimum=1)
    container = _str(output.get("container"), f"{path}.container", problems)
    if container and container not in ("mp4", "wav", "m4a"):
        problems.append(f"{path}.container must be one of ('mp4','wav','m4a'), got {container!r}")
    streams_raw = output.get("streams")
    if not isinstance(streams_raw, list) or not streams_raw:
        problems.append(f"{path}.streams must be a non-empty list of probed streams")
        streams_raw = []
    streams = [
        _validate_stream(
            _mapping(stream, f"{path}.streams[{stream_index}]", problems),
            f"{path}.streams[{stream_index}]",
            problems,
        )
        for stream_index, stream in enumerate(streams_raw)
    ]
    if kind == "muxed_av" and container != "mp4":
        problems.append(f"{path} is the muxed A/V deliverable and must be an mp4 container")
    probe = _mapping(output.get("probe"), f"{path}.probe", problems)
    duration = _number(probe.get("duration_s"), f"{path}.probe.duration_s", problems, positive=True)
    if kind == "video":
        for key in _VIDEO_PROBE_KEYS:
            if key == "duration_s":
                continue
            if key in ("frame_count", "width", "height"):
                _int(probe.get(key), f"{path}.probe.{key}", problems, minimum=1)
            else:
                _number(probe.get(key), f"{path}.probe.{key}", problems, positive=True)
        if all(k in probe for k in ("frame_count", "fps")) and math.isfinite(duration):
            derived = int(probe["frame_count"]) / float(probe["fps"])
            if abs(derived - duration) > DURATION_TOLERANCE_S:
                problems.append(
                    f"{path}.probe duration inconsistent with frame_count/fps: {derived:.6f}s vs {duration:.6f}s"
                )
    elif kind == "audio":
        for key in _AUDIO_PROBE_KEYS:
            if key == "duration_s":
                continue
            if key in ("sample_rate_hz", "samples"):
                _int(probe.get(key), f"{path}.probe.{key}", problems, minimum=1)
            elif key == "channels":
                channels = _int(probe.get(key), f"{path}.probe.{key}", problems, minimum=1)
                if channels not in (1, 2) and channels > 0:
                    problems.append(f"{path}.probe.channels must be 1 or 2")
        if all(k in probe for k in ("sample_rate_hz", "samples")) and math.isfinite(duration):
            derived = int(probe["samples"]) / float(probe["sample_rate_hz"])
            if abs(derived - duration) > DURATION_TOLERANCE_S:
                problems.append(f"{path}.probe duration inconsistent: {derived:.6f}s vs {duration:.6f}s")
    return {**dict(output), "container": container, "streams": streams}


def validate_deploy_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a deploy receipt and return a normalised copy.

    Raises :class:`DeployReceiptError` with every problem found.
    """
    problems: list[str] = []
    if not isinstance(receipt, Mapping):
        raise DeployReceiptError("receipt must be a JSON object")
    if receipt.get("schema") != DEPLOY_SCHEMA:
        problems.append(f"schema must be {DEPLOY_SCHEMA!r}, got {receipt.get('schema')!r}")
    receipt_id = _str(receipt.get("receipt_id"), "receipt_id", problems)
    created_unix = _number(receipt.get("created_unix"), "created_unix", problems, positive=True)

    expected = _validate_expected(_mapping(receipt.get("expected"), "expected", problems), problems)

    actual = _mapping(receipt.get("actual"), "actual", problems)
    actual_model = _mapping(actual.get("model"), "actual.model", problems)
    _str(actual_model.get("id"), "actual.model.id", problems)
    _str(actual_model.get("revision"), "actual.model.revision", problems)
    _sha(actual_model.get("artifact_sha256"), "actual.model.artifact_sha256", problems)
    actual_model_type = _str(actual_model.get("type"), "actual.model.type", problems)
    _str(actual.get("task"), "actual.task", problems)
    _int(actual.get("steps"), "actual.steps", problems, minimum=1)
    _int(actual.get("nfe"), "actual.nfe", problems, minimum=1)
    complete = _bool(actual.get("complete"), "actual.complete", problems)
    partial = _bool(actual.get("partial"), "actual.partial", problems)
    replaced = _bool(actual.get("replaced"), "actual.replaced", problems)

    outputs_raw = receipt.get("outputs")
    if not isinstance(outputs_raw, list) or not outputs_raw:
        problems.append("outputs must be a non-empty list")
        outputs_raw = []
    outputs = [
        _validate_output(_mapping(output, f"outputs[{index}]", problems), index, problems)
        for index, output in enumerate(outputs_raw)
    ]
    output_paths = [str(output.get("path")) for output in outputs]
    if len(set(output_paths)) != len(output_paths):
        problems.append("outputs.path values must be unique")
    output_hashes = [str(output.get("sha256")).lower() for output in outputs]
    if len(set(output_hashes)) != len(output_hashes):
        problems.append("outputs.sha256 values must be unique (one file cannot fill two roles)")

    verification = _mapping(receipt.get("verification"), "verification", problems)
    scope = _str(verification.get("scope"), "verification.scope", problems)
    if scope and scope != "host_only":
        problems.append(
            f"verification.scope must be 'host_only' (unsigned declared host check), got {scope!r}"
        )
    verified_on_host = _bool(verification.get("verified_on_host"), "verification.verified_on_host", problems)
    _str(verification.get("host_alias"), "verification.host_alias", problems)
    _str(verification.get("command"), "verification.command", problems)
    _number(verification.get("captured_unix"), "verification.captured_unix", problems, positive=True)
    _sha(verification.get("output_sha256"), "verification.output_sha256", problems)
    file_hashes = _mapping(verification.get("file_hashes"), "verification.file_hashes", problems)
    if not file_hashes:
        problems.append("verification.file_hashes must map every output path to a host-side SHA-256")
    for path, digest in file_hashes.items():
        _str(path, "verification.file_hashes path", problems)
        _sha(digest, f"verification.file_hashes[{path!r}]", problems)

    ffprobe = _mapping(verification.get("ffprobe"), "verification.ffprobe", problems)
    _str(ffprobe.get("command"), "verification.ffprobe.command", problems)
    _number(ffprobe.get("captured_unix"), "verification.ffprobe.captured_unix", problems, positive=True)
    _sha(ffprobe.get("output_sha256"), "verification.ffprobe.output_sha256", problems)
    parsed = _mapping(ffprobe.get("parsed"), "verification.ffprobe.parsed", problems)
    parsed_streams = parsed.get("streams")
    if not isinstance(parsed_streams, list) or not parsed_streams:
        problems.append("verification.ffprobe.parsed.streams must be a non-empty parsed ffprobe stream list")
        parsed_streams = []
    for stream_index, stream in enumerate(parsed_streams):
        stream_map = _mapping(stream, f"verification.ffprobe.parsed.streams[{stream_index}]", problems)
        _validate_stream(
            stream_map, f"verification.ffprobe.parsed.streams[{stream_index}]", problems
        )

    deploy = _mapping(receipt.get("deploy"), "deploy", problems)
    card_model = _str(deploy.get("card_model"), "deploy.card_model", problems)
    if card_model and card_model not in PINNED_CARD_MODELS:
        problems.append(
            f"deploy.card_model must be one of {PINNED_CARD_MODELS} (real 910A-generation topology); "
            f"got {card_model!r}"
        )
    device_count = _int(deploy.get("npu_device_count"), "deploy.npu_device_count", problems, minimum=1)
    if device_count > 0 and device_count != 8:
        problems.append(f"deploy.npu_device_count must be 8 for the accepted topology, got {device_count}")
    groups = deploy.get("topology_groups")
    if not isinstance(groups, list) or not groups:
        problems.append("deploy.topology_groups must list the physical device groups (e.g. [[0,1,2,3],[4,5,6,7]])")
    else:
        flattened: list[int] = []
        for group_index, group in enumerate(groups):
            if not isinstance(group, list) or not group:
                problems.append(f"deploy.topology_groups[{group_index}] must be a non-empty list of device ids")
                continue
            for device in group:
                if isinstance(device, bool) or not isinstance(device, int):
                    problems.append(f"deploy.topology_groups[{group_index}] device ids must be integers")
                else:
                    flattened.append(device)
        if sorted(flattened) != list(range(8)):
            problems.append(
                f"deploy.topology_groups must cover exactly devices 0-7 without overlap; got {flattened}"
            )
    replay = _bool(deploy.get("replay"), "deploy.replay", problems)
    if replay is True:
        problems.append("deploy.replay must be false: a replay is not live deploy evidence")
    runtime_offload = _str(deploy.get("runtime_offload"), "deploy.runtime_offload", problems)
    if runtime_offload and runtime_offload != "none":
        problems.append(
            f"deploy.runtime_offload must be 'none' (no runtime CPU offload), got {runtime_offload!r}"
        )
    precision = _str(deploy.get("precision"), "deploy.precision", problems)
    if precision and precision not in PINNED_PRECISIONS:
        problems.append(f"deploy.precision must be one of {PINNED_PRECISIONS}, got {precision!r}")
    warm_state = _str(deploy.get("warm_state"), "deploy.warm_state", problems)
    if warm_state and not schema.warm_state_known(warm_state):
        problems.append(
            "deploy.warm_state must be explicit (warm_uncached or warm_ref_hit); "
            f"legacy/ambiguous value {warm_state!r} is not acceptable"
        )

    retention = _mapping(receipt.get("retention"), "retention", problems)
    keep_until = _number(retention.get("keep_until_unix"), "retention.keep_until_unix", problems, positive=True)
    if math.isfinite(keep_until) and math.isfinite(created_unix):
        if keep_until < created_unix + RETENTION_MIN_S:
            problems.append(
                f"retention.keep_until_unix must be at least {RETENTION_MIN_S:g}s after created_unix "
                f"({created_unix + RETENTION_MIN_S:g}); got {keep_until:g}"
            )
    deleted = _bool(retention.get("deleted"), "retention.deleted", problems)
    if deleted is True:
        problems.append("retention.deleted must be false: deploy evidence must remain retained")
    retention_paths = retention.get("paths")
    if not isinstance(retention_paths, list) or not retention_paths:
        problems.append("retention.paths must list every retained output path")
        retention_paths = []
    for index, path in enumerate(retention_paths):
        _str(path, f"retention.paths[{index}]", problems)

    trust = _mapping(receipt.get("trust"), "trust", problems)
    declared = _bool(trust.get("declared"), "trust.declared", problems)
    signed = _bool(trust.get("signed"), "trust.signed", problems)
    independent = _bool(trust.get("independent_verification"), "trust.independent_verification", problems)
    if signed is True:
        problems.append("trust.signed=true is not supported or verifiable offline; declared-unsigned only")
    if independent is True:
        problems.append(
            "trust.independent_verification=true is not verifiable offline; host-only checks must not claim independence"
        )
    if declared is False:
        problems.append("trust.declared must be true (this contract is an unsigned declaration)")

    provenance = _mapping(receipt.get("provenance"), "provenance", problems)
    host = _mapping(receipt.get("host"), "host", problems)
    problems.extend(schema.validate_live_provenance_blocks(provenance, host, label="deploy receipt"))

    if problems:
        raise DeployReceiptError(f"invalid deploy receipt {receipt_id or '<no receipt_id>'!r}", problems)

    normalised = dict(receipt)
    normalised.update(
        {
            "receipt_id": receipt_id,
            "created_unix": created_unix,
            "expected": expected,
            "actual": {
                "model": {**dict(actual_model), "type": actual_model_type},
                "task": str(actual.get("task")).upper(),
                "steps": int(actual.get("steps")),
                "nfe": int(actual.get("nfe")),
                "complete": complete,
                "partial": partial,
                "replaced": replaced,
            },
            "outputs": outputs,
            "verification": {
                "scope": scope,
                "verified_on_host": verified_on_host,
                "host_alias": verification.get("host_alias"),
                "command": verification.get("command"),
                "captured_unix": float(verification.get("captured_unix")),
                "output_sha256": str(verification.get("output_sha256")).lower(),
                "file_hashes": {path: str(digest).lower() for path, digest in file_hashes.items()},
                "signed": signed,
                "independent_verification": independent,
                "ffprobe": {
                    "command": ffprobe.get("command"),
                    "captured_unix": float(ffprobe.get("captured_unix")),
                    "output_sha256": str(ffprobe.get("output_sha256")).lower(),
                    "parsed": {"streams": [dict(stream) for stream in parsed_streams]},
                },
            },
            "deploy": {
                "card_model": card_model,
                "npu_device_count": device_count,
                "topology_groups": groups,
                "replay": replay,
                "runtime_offload": runtime_offload,
                "precision": precision,
                "warm_state": warm_state,
            },
            "retention": {
                "keep_until_unix": keep_until,
                "deleted": deleted,
                "paths": list(retention_paths),
            },
            "trust": {"declared": True, "signed": False, "independent_verification": False},
            "provenance": dict(provenance),
            "host": dict(host),
        }
    )
    hashable = {key: value for key, value in normalised.items() if key != "receipt_sha256"}
    normalised["receipt_sha256"] = schema.canonical_sha256(hashable)
    return normalised


# --------------------------------------------------------------------------- #
# Strict checks
# --------------------------------------------------------------------------- #
def _close(left: float, right: float, tolerance: float = DURATION_TOLERANCE_S) -> bool:
    return abs(float(left) - float(right)) <= tolerance


def _field_check(name: str, expected: Any, actual: Any, *, reason: str | None = None) -> dict[str, Any]:
    ok = expected == actual
    return {
        "check": name,
        "ok": ok,
        "expected": expected,
        "actual": actual,
        "reason": None if ok else (reason or f"{name} mismatch: expected {expected!r}, got {actual!r}"),
    }


def check_deploy_receipt(
    receipt: Mapping[str, Any], *, spec: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Run strict deploy checks on a validated (or unvalidated) receipt.

    Returns ``acceptable`` (deploy completeness) plus an explicit trust block.
    It never sets ``e2e_promotable`` to true: an unsigned host-only check is not
    independent E2E evidence.
    """
    normalised = validate_deploy_receipt(receipt)
    checks: list[dict[str, Any]] = []

    if spec is not None:
        problems = _compare_spec(normalised["expected"], spec)
        checks.append(
            {
                "check": "spec_match",
                "ok": not problems,
                "reason": None if not problems else "; ".join(problems),
            }
        )

    expected = normalised["expected"]
    actual = normalised["actual"]
    checks.append(_field_check("model_id", expected["model"]["id"], actual["model"]["id"]))
    checks.append(_field_check("model_revision", expected["model"]["revision"], actual["model"]["revision"]))
    checks.append(
        _field_check(
            "model_artifact_sha256",
            expected["model"]["artifact_sha256"],
            actual["model"]["artifact_sha256"],
        )
    )
    checks.append(_field_check("task", expected["task"], actual["task"]))
    checks.append(_field_check("steps", expected["steps"], actual["steps"]))
    checks.append(_field_check("nfe", expected["nfe"], actual["nfe"]))
    checks.append(_field_check("model_type", expected["model"]["type"], actual["model"]["type"]))

    outputs_by_kind: dict[str, dict[str, Any]] = {}
    for output in normalised["outputs"]:
        outputs_by_kind.setdefault(output["kind"], output)

    expected_kinds = list(expected["outputs"])
    actual_kinds = [output["kind"] for output in normalised["outputs"]]
    checks.append(
        {
            "check": "outputs_complete",
            "ok": sorted(expected_kinds) == sorted(actual_kinds),
            "expected": sorted(expected_kinds),
            "actual": sorted(actual_kinds),
            "reason": None
            if sorted(expected_kinds) == sorted(actual_kinds)
            else f"expected output kinds {sorted(expected_kinds)}, got {sorted(actual_kinds)}",
        }
    )

    muxed_probe = outputs_by_kind.get("muxed_av", {}).get("probe", {})
    video_expected = expected["video"]
    # Separate intermediates are optional; the muxed probe is the fallback source.
    video = outputs_by_kind.get("video", {}).get("probe", muxed_probe)
    for key in ("frame_count", "width", "height"):
        checks.append(_field_check(f"video.{key}", video_expected[key], video.get(key)))
    checks.append(_field_check("video.fps", video_expected["fps"], video.get("fps")))
    video_duration_ok = (
        "duration_s" in video and _close(video_expected["duration_s"], video["duration_s"])
    )
    checks.append(
        {
            "check": "video.duration_s",
            "ok": video_duration_ok,
            "expected": video_expected["duration_s"],
            "actual": video.get("duration_s"),
            "reason": None if video_duration_ok else "video duration does not match expected frame_count/fps",
        }
    )

    audio_expected = expected["audio"]
    audio = outputs_by_kind.get("audio", {}).get("probe", muxed_probe)
    for key in ("sample_rate_hz", "channels", "samples"):
        checks.append(_field_check(f"audio.{key}", audio_expected[key], audio.get(key)))
    audio_duration_ok = (
        "duration_s" in audio and _close(audio_expected["duration_s"], audio["duration_s"])
    )
    checks.append(
        {
            "check": "audio.duration_s",
            "ok": audio_duration_ok,
            "expected": audio_expected["duration_s"],
            "actual": audio.get("duration_s"),
            "reason": None if audio_duration_ok else "audio duration does not match expected samples/rate",
        }
    )

    # MP4 stream evidence: the muxed deliverable must be a playable mp4 with one
    # video stream (frames/resolution) and one stereo audio stream.
    muxed = outputs_by_kind.get("muxed_av")
    stream_problems: list[str] = []
    muxed_streams = []
    if muxed is None:
        stream_problems.append("missing muxed_av output")
    else:
        if muxed.get("container") != "mp4":
            stream_problems.append(f"muxed_av container is {muxed.get('container')!r}, expected 'mp4'")
        muxed_streams = list(muxed.get("streams") or [])
        video_streams = [stream for stream in muxed_streams if stream.get("codec_type") == "video"]
        audio_streams = [stream for stream in muxed_streams if stream.get("codec_type") == "audio"]
        if len(video_streams) != 1:
            stream_problems.append(f"muxed_av must contain exactly one video stream, got {len(video_streams)}")
        else:
            stream = video_streams[0]
            for key in ("width", "height", "frame_count"):
                if key not in stream:
                    stream_problems.append(f"video stream missing {key} (frame evidence required)")
                elif stream[key] != video_expected[key]:
                    stream_problems.append(f"video stream {key}={stream[key]!r} != expected {video_expected[key]!r}")
            if "fps" in stream and not _close(stream["fps"], video_expected["fps"]):
                stream_problems.append(f"video stream fps={stream['fps']!r} != expected {video_expected['fps']!r}")
        if len(audio_streams) != 1:
            stream_problems.append(f"muxed_av must contain exactly one audio stream, got {len(audio_streams)}")
        else:
            stream = audio_streams[0]
            if stream.get("channels") != 2:
                stream_problems.append(f"audio stream must be stereo (2 channels), got {stream.get('channels')!r}")
            if "sample_rate_hz" not in stream:
                stream_problems.append("audio stream missing sample_rate_hz")
            elif stream["sample_rate_hz"] != audio_expected["sample_rate_hz"]:
                stream_problems.append(
                    f"audio stream sample_rate_hz={stream['sample_rate_hz']!r} != "
                    f"expected {audio_expected['sample_rate_hz']!r}"
                )
    checks.append(
        {
            "check": "muxed_av_streams",
            "ok": not stream_problems,
            "reason": "; ".join(stream_problems) or None,
            "streams": muxed_streams,
        }
    )

    # Local ffprobe JSON must have been parsed and agree with the recorded streams.
    parsed_streams = list(normalised["verification"]["ffprobe"]["parsed"]["streams"])
    probe_problems: list[str] = []
    parsed_kinds = [stream.get("codec_type") for stream in parsed_streams]
    record_kinds = [stream.get("codec_type") for stream in muxed_streams]
    if sorted(parsed_kinds) != sorted(record_kinds):
        probe_problems.append(f"ffprobe parsed codec_types {parsed_kinds} != recorded {record_kinds}")
    parsed_by_kind: dict[str, dict[str, Any]] = {}
    for stream in parsed_streams:
        parsed_by_kind.setdefault(str(stream.get("codec_type")), stream)
    recorded_by_kind: dict[str, dict[str, Any]] = {}
    for stream in muxed_streams:
        recorded_by_kind.setdefault(str(stream.get("codec_type")), stream)
    for kind in ("video", "audio"):
        parsed_stream = parsed_by_kind.get(kind)
        recorded_stream = recorded_by_kind.get(kind)
        if parsed_stream is None or recorded_stream is None:
            continue
        for key in ("width", "height", "frame_count", "channels", "sample_rate_hz"):
            if key in recorded_stream and parsed_stream.get(key) != recorded_stream.get(key):
                probe_problems.append(
                    f"ffprobe {kind}.{key}={parsed_stream.get(key)!r} != recorded {recorded_stream.get(key)!r}"
                )
    checks.append(
        {
            "check": "ffprobe_parsed_matches",
            "ok": not probe_problems,
            "reason": "; ".join(probe_problems) or None,
        }
    )

    # Real 910A-generation topology, no replay, no runtime offload.
    deploy = normalised["deploy"]
    topology_problems: list[str] = []
    if deploy["replay"] is not False:
        topology_problems.append("deploy.replay is not false")
    if deploy["card_model"] not in PINNED_CARD_MODELS:
        topology_problems.append(f"card_model {deploy['card_model']!r} is not a pinned 910A-generation model")
    if deploy["npu_device_count"] != 8:
        topology_problems.append(f"npu_device_count={deploy['npu_device_count']!r} != 8")
    try:
        flattened = [device for group in deploy["topology_groups"] for device in group]
    except (TypeError, KeyError):
        flattened = []
    if sorted(flattened) != list(range(8)):
        topology_problems.append("topology groups do not cover devices 0-7 exactly once")
    if deploy["runtime_offload"] != "none":
        topology_problems.append(f"runtime_offload={deploy['runtime_offload']!r} != 'none'")
    if deploy["precision"] not in PINNED_PRECISIONS:
        topology_problems.append(f"precision {deploy['precision']!r} not in {PINNED_PRECISIONS}")
    if not schema.warm_state_known(deploy["warm_state"]):
        topology_problems.append(f"warm_state {deploy['warm_state']!r} is not explicit")
    checks.append(
        {
            "check": "real_topology_no_offload",
            "ok": not topology_problems,
            "reason": "; ".join(topology_problems) or None,
            "deploy": deploy,
        }
    )

    retention = normalised["retention"]
    retention_problems: list[str] = []
    if retention["deleted"] is True:
        retention_problems.append("retention.deleted is true")
    if retention["keep_until_unix"] < normalised["created_unix"] + RETENTION_MIN_S:
        retention_problems.append(
            f"retention.keep_until_unix is less than created_unix+{RETENTION_MIN_S:g}s"
        )
    retained = set(retention["paths"])
    expected_paths = {output["path"] for output in normalised["outputs"]}
    if retained != expected_paths:
        retention_problems.append("retention.paths do not exactly cover the deployed output files")
    checks.append(
        {
            "check": "retention_legitimate",
            "ok": not retention_problems,
            "reason": "; ".join(retention_problems) or None,
        }
    )

    manifest = normalised["verification"]["file_hashes"]
    binding_problems: list[str] = []
    for output in normalised["outputs"]:
        path = output["path"]
        if path not in manifest:
            binding_problems.append(f"{output['kind']} path {path!r} missing from host file hash manifest")
        elif manifest[path] != output["sha256"]:
            binding_problems.append(
                f"{output['kind']} hash {output['sha256'][:12]}… does not match host manifest {manifest[path][:12]}…"
            )
    if set(manifest) != {output["path"] for output in normalised["outputs"]}:
        binding_problems.append("host file hash manifest paths do not exactly match output paths")
    checks.append(
        {
            "check": "no_replacement",
            "ok": not binding_problems and actual["replaced"] is False,
            "reason": "; ".join(binding_problems)
            or (None if actual["replaced"] is False else "actual.replaced is true"),
        }
    )

    complete = (
        actual["complete"] is True
        and actual["partial"] is False
        and sorted(actual_kinds) == sorted(expected_kinds)
        and video_duration_ok
        and audio_duration_ok
    )
    checks.append(
        {
            "check": "not_partial",
            "ok": complete,
            "reason": None
            if complete
            else "receipt declares or measures an incomplete/partial A/V deploy",
        }
    )

    checks.append(
        {
            "check": "trust_declared_unsigned",
            "ok": normalised["verification"]["scope"] == "host_only"
            and normalised["trust"]["signed"] is False
            and normalised["trust"]["independent_verification"] is False,
            "reason": "unsigned host-only declaration (not independent verification)",
        }
    )

    blockers = [check["reason"] for check in checks if not check["ok"] and check["reason"]]
    acceptable = all(check["ok"] for check in checks)
    return {
        "schema": CHECK_SCHEMA,
        "receipt_id": normalised["receipt_id"],
        "receipt_sha256": normalised["receipt_sha256"],
        "acceptable": acceptable,
        "checks": checks,
        "blockers": blockers,
        "trust": {
            "level": TRUST_LEVEL,
            "scope": "host_only",
            "signed": False,
            "independent_verification": False,
            "declared": True,
            # Unsigned host-only declarations are never E2E evidence.
            "e2e_promotable": False,
        },
        "expected": {
            "model": expected["model"],
            "task": expected["task"],
            "steps": expected["steps"],
            "nfe": expected["nfe"],
            "mode": expected["mode"],
            "audio": expected["audio"],
            "video": expected["video"],
            "outputs": expected["outputs"],
        },
        "deploy": normalised["deploy"],
        "retention": normalised["retention"],
        "actual": actual,
        "note": (
            "acceptable=True only records a complete, consistent local A/V deploy. "
            "It is a declared unsigned host-only check and must not be presented as "
            "independent E2E acceptance."
        ),
    }


_SPEC_FIELDS = ("model", "task", "steps", "nfe", "mode", "audio", "video", "outputs")


def _compare_spec(expected: Mapping[str, Any], spec: Mapping[str, Any]) -> list[str]:
    """Compare a deploy receipt's declared expectation with an external spec.

    Durations are compared with a small tolerance; identity fields exactly.
    """
    problems: list[str] = []
    for field in _SPEC_FIELDS:
        if field not in spec:
            continue
        wanted = spec[field]
        got = expected.get(field)
        if field in ("audio", "video"):
            wanted_map = wanted if isinstance(wanted, Mapping) else {}
            got_map = got if isinstance(got, Mapping) else {}
            for key, value in wanted_map.items():
                if key == "duration_s":
                    continue
                if got_map.get(key) != value:
                    problems.append(f"spec.{field}.{key}: expected {value!r}, receipt declares {got_map.get(key)!r}")
        elif field == "outputs":
            if sorted(wanted) != sorted(got):
                problems.append(f"spec.outputs: expected {sorted(wanted)}, receipt declares {sorted(got)}")
        elif field == "mode":
            wanted_map = wanted if isinstance(wanted, Mapping) else {}
            got_map = got if isinstance(got, Mapping) else {}
            if "resolution" in wanted_map and wanted_map["resolution"] != got_map.get("resolution"):
                problems.append(
                    f"spec.mode.resolution: expected {wanted_map['resolution']!r}, "
                    f"got {got_map.get('resolution')!r}"
                )
            if "requested_seconds" in wanted_map and not _close(
                float(wanted_map["requested_seconds"]), float(got_map.get("requested_seconds", -1))
            ):
                problems.append(
                    f"spec.mode.requested_seconds: expected {wanted_map['requested_seconds']!r}, "
                    f"got {got_map.get('requested_seconds')!r}"
                )
        elif field == "model":
            wanted_map = wanted if isinstance(wanted, Mapping) else {}
            got_map = got if isinstance(got, Mapping) else {}
            for key in ("id", "type", "revision", "artifact_sha256"):
                if key in wanted_map and wanted_map[key] != got_map.get(key):
                    problems.append(f"spec.model.{key}: expected {wanted_map[key]!r}, got {got_map.get(key)!r}")
        elif got != wanted:
            problems.append(f"spec.{field}: expected {wanted!r}, receipt declares {got!r}")
    return problems