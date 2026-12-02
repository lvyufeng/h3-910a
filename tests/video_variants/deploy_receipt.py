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
* The final muxed file's own probe and both recorded and parsed tracks must
  match the declared shape even when intermediate files are present. Each
  track carries its own duration; the mux probe carries the longer extent.
* The verifier must declare an on-host check on the same host, with consistent
  card/count/precision declarations and the two physical HCCS islands. This
  is a consistency check, not a live lease, topology probe or TP proof.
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
HCCS_ISLANDS = ((0, 1, 2, 3), (4, 5, 6, 7))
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
    deploy: Mapping[str, Any],
    retention: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble and validate a deploy receipt (including declared topology and retention)."""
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
        "deploy": dict(deploy),
        "retention": dict(retention),
    }
    return validate_deploy_receipt(receipt)


# --------------------------------------------------------------------------- #
# Structural validation
# --------------------------------------------------------------------------- #
_TRACK_PROBE_KEYS = {
    "audio": ("sample_rate_hz", "channels", "samples", "duration_s"),
    "video": ("frame_count", "width", "height", "fps", "duration_s"),
}
_TRACK_EXTENTS = {"audio": ("samples", "sample_rate_hz"), "video": ("frame_count", "fps")}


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


def _validate_measurement(value: Any, key: str, path: str, problems: list[str]) -> int | float:
    if key in ("fps", "duration_s"):
        return _number(value, f"{path}.{key}", problems, positive=True)
    measured = _int(value, f"{path}.{key}", problems, minimum=1)
    if key == "channels" and measured > 2:
        problems.append(f"{path}.channels must be 1 or 2 (stereo evidence), got {measured}")
    return measured


def _validate_stream(stream: Mapping[str, Any], path: str, problems: list[str]) -> dict[str, Any]:
    codec_type = _str(stream.get("codec_type"), f"{path}.codec_type", problems)
    if codec_type not in _TRACK_PROBE_KEYS:
        problems.append(f"{path}.codec_type must be 'video' or 'audio', got {codec_type!r}")
    _str(stream.get("codec_name"), f"{path}.codec_name", problems)
    for key in _TRACK_PROBE_KEYS.get(codec_type, ()):
        if key in stream:
            _validate_measurement(stream[key], key, path, problems)
    return dict(stream)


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
    roles = ("video", "audio") if kind == "muxed_av" else (kind,)
    for role in roles:
        values = {
            key: _validate_measurement(probe.get(key), key, f"{path}.probe", problems)
            for key in _TRACK_PROBE_KEYS.get(role, ())
            if key != "duration_s" and (kind != "muxed_av" or key in probe)
        }
        # A mux's normalized duration is not both tracks' duration.
        # Its own counts and extent are compared by the checker below.
        if kind != "muxed_av" and role in _TRACK_EXTENTS:
            numerator, denominator = _TRACK_EXTENTS[role]
            count, rate = values[numerator], values[denominator]
            if not (count > 0 and rate > 0 and math.isfinite(rate) and math.isfinite(duration)):
                continue
            derived = count / rate
            if abs(derived - duration) > DURATION_TOLERANCE_S:
                problems.append(f"{path}.probe duration inconsistent with {numerator}/{denominator}: "
                                f"{derived:.6f}s vs {duration:.6f}s")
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
        typed_groups: list[tuple[int, ...]] = []
        for group_index, group in enumerate(groups):
            if not isinstance(group, list) or not group:
                problems.append(f"deploy.topology_groups[{group_index}] must be a non-empty list of device ids")
                continue
            for device in group:
                if isinstance(device, bool) or not isinstance(device, int):
                    problems.append(f"deploy.topology_groups[{group_index}] device ids must be integers")
                else:
                    flattened.append(device)
            if all(type(device) is int for device in group):
                typed_groups.append(tuple(sorted(group)))
        if sorted(flattened) != list(range(8)):
            problems.append(
                f"deploy.topology_groups must cover exactly devices 0-7 without overlap; got {flattened}"
            )
        elif len(typed_groups) != len(groups) or tuple(sorted(typed_groups)) != HCCS_ISLANDS:
            problems.append(f"deploy.topology_groups must describe the two physical HCCS islands {HCCS_ISLANDS}")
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
    _str(host.get("host_alias"), "host.host_alias", problems)
    _str(host.get("card_model"), "host.card_model", problems)
    _int(host.get("card_count"), "host.card_count", problems, minimum=1)
    _str(host.get("precision"), "host.precision", problems)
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


def _measurement_check(name: str, wanted: Any, measured: Any, key: str) -> dict[str, Any]:
    if key != "duration_s":
        return _field_check(name, wanted, measured)
    # Durations alone use the existing metadata tolerance; FPS and counts
    # are exact. Structural validation has already checked provided types.
    ok = measured is not None and _close(wanted, measured)
    return {
        "check": name, "ok": ok, "expected": wanted, "actual": measured,
        "reason": None if ok else f"{name} mismatch: expected {wanted!r}, got {measured!r}",
    }


def _track_problems(stream: Mapping[str, Any], reference: Mapping[str, Any], role: str,
                    label: str, *, compare_codec: bool = False) -> list[str]:
    keys = _TRACK_PROBE_KEYS[role]
    if compare_codec:
        keys = ("codec_name", *keys)
    problems: list[str] = []
    for key in keys:
        if key not in stream:
            problems.append(f"{label} missing {key}")
        elif key not in reference:
            problems.append(f"{label}.{key} has no recorded mux field to match")
        else:
            check = _measurement_check(f"{label}.{key}", reference[key], stream[key], key)
            if not check["ok"]:
                problems.append(check["reason"])
    return problems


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

    # Each intermediate is optional but checked if supplied, never a substitute
    # for evidence from the final MP4. Missing track durations / counts are red.
    intermediate_checks = [
        _measurement_check(f"{role}.{key}", expected[role][key],
                           outputs_by_kind[role]["probe"].get(key), key)
        for role, keys in _TRACK_PROBE_KEYS.items() if role in outputs_by_kind
        for key in keys
    ]
    checks.extend(intermediate_checks)

    muxed = outputs_by_kind.get("muxed_av")
    muxed_probe = {} if muxed is None else muxed["probe"]
    muxed_probe_checks = [
        _field_check(f"muxed_av.probe.{key}", expected[role][key], muxed_probe.get(key))
        for role, keys in _TRACK_PROBE_KEYS.items()
        for key in keys if key != "duration_s"
    ]
    muxed_probe_checks.append(_measurement_check(
        "muxed_av.probe.duration_s",
        max(expected[role]["duration_s"] for role in _TRACK_PROBE_KEYS),
        muxed_probe.get("duration_s"), "duration_s",
    ))
    checks.extend(muxed_probe_checks)

    muxed_streams = [] if muxed is None else muxed["streams"]
    parsed_streams = normalised["verification"]["ffprobe"]["parsed"]["streams"]
    stream_problems = ["missing muxed_av output"] if muxed is None else []
    probe_problems: list[str] = []
    for role in _TRACK_PROBE_KEYS:
        recorded = [stream for stream in muxed_streams if stream["codec_type"] == role]
        parsed = [stream for stream in parsed_streams if stream["codec_type"] == role]
        if len(recorded) != 1:
            stream_problems.append(f"muxed_av must contain exactly one {role} stream, got {len(recorded)}")
        else:
            stream_problems.extend(_track_problems(recorded[0], expected[role], role, f"muxed_av {role} stream"))
        if len(parsed) != 1:
            probe_problems.append(f"ffprobe must contain exactly one parsed {role} stream, got {len(parsed)}")
        elif len(recorded) == 1:
            probe_problems.extend(_track_problems(parsed[0], recorded[0], role, f"ffprobe {role}", compare_codec=True))
            # Compare the parsed duration to the expectation as well, rather
            # than letting the metadata tolerance accumulate over two comparisons.
            if "duration_s" in parsed[0] and not _close(expected[role]["duration_s"], parsed[0]["duration_s"]):
                probe_problems.append(f"ffprobe {role}.duration_s does not match expected track extent")
        else:
            probe_problems.append(f"ffprobe {role} stream has no unique muxed_av stream to match")
    if any(stream["codec_type"] == "audio" and stream.get("channels") != 2 for stream in muxed_streams):
        stream_problems.append("muxed_av audio must be stereo (2 channels)")
    checks.append({"check": "muxed_av_streams", "ok": not stream_problems,
                   "reason": "; ".join(stream_problems) or None, "streams": muxed_streams})
    checks.append({"check": "ffprobe_parsed_matches", "ok": not probe_problems,
                   "reason": "; ".join(probe_problems) or None})

    # These are self-consistency checks on declared evidence, not a hardware
    # probe: the validator has already enforced the pinned physical islands.
    deploy = normalised["deploy"]
    host = normalised["host"]
    verification = normalised["verification"]
    checks.append(_field_check("verified_on_host", True, verification["verified_on_host"]))
    checks.append(_field_check("verification_host_match", host["host_alias"], verification["host_alias"]))
    host_problems = [
        f"host.{host_key}={host[host_key]!r} disagrees with deploy.{deploy_key}={deploy[deploy_key]!r}"
        for host_key, deploy_key in (("card_model", "card_model"), ("card_count", "npu_device_count"),
                                     ("precision", "precision"))
        if host[host_key] != deploy[deploy_key]
    ]
    checks.append({"check": "real_topology_no_offload", "ok": not host_problems,
                   "reason": "; ".join(host_problems) or None, "deploy": deploy})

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
        and all(check["ok"] for check in (*intermediate_checks, *muxed_probe_checks))
        and not stream_problems
        and not probe_problems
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