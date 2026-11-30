"""Receipt schema, validation and canonical hashing for variant comparisons.

A receipt is the *only* thing this package consumes from a run. It must be
self-contained: an operator (or root) emits one JSON object per submitted
request, and every claim downstream is derived from these objects. Media never
travels through the receipt: only SHA-256 digests, frame/sample counts and
scalars are allowed.

Schema id: ``h3.video_variant.receipt/v1``

Design rules
------------
* Fail closed: unknown/missing required data raises :class:`ReceiptError`.
* Extra keys are preserved (forward compatible) but never interpreted.
* Timings are validated for internal consistency; derived fields always win over
  operator-supplied duplicates so a receipt cannot claim both a "service time"
  and a contradictory wall time.
* ``queue_wait_s`` is the gap between client submit and server start. Throughput
  is computed from *completed and qualified* requests only, so queued work can
  never be mistaken for served work.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, Mapping

SCHEMA_ID = "h3.video_variant.receipt/v1"
SUPPORTED_RESOLUTIONS = ("480p", "768p")
SUPPORTED_SECONDS = (5.0, 10.0)
SUPPORTED_CONCURRENCY = (1, 2, 4)
# Thermal / reference-cache state. ``cold`` is a fresh engine start.
# ``warm_uncached`` is a warm engine with **no** reference-cache reuse;
# ``warm_ref_hit`` is a warm engine where the reference cache was hit.
# ``cached`` is the legacy ambiguous value kept for old receipts: it does not
# record whether the reference cache was hit, so it is never compared against the
# explicit states above.
WARM_STATE_COLD = "cold"
WARM_STATE_WARM_UNCACHED = "warm_uncached"
WARM_STATE_WARM_REF_HIT = "warm_ref_hit"
WARM_STATE_LEGACY_CACHED = "cached"
WARM_STATES_KNOWN = (WARM_STATE_WARM_UNCACHED, WARM_STATE_WARM_REF_HIT)
SUPPORTED_WARM_STATES = (
    WARM_STATE_COLD,
    WARM_STATE_WARM_UNCACHED,
    WARM_STATE_WARM_REF_HIT,
    WARM_STATE_LEGACY_CACHED,
)


def warm_state_known(state: str) -> bool:
    """True when the receipt records enough to distinguish reference-cache state."""
    return state in WARM_STATES_KNOWN

SUPPORTED_STATUSES = ("completed", "failed", "cancelled")
SUPPORTED_PURPOSES = ("throughput", "quality", "repeatability")
RELATIVE_TIME_TOLERANCE_S = 0.05  # only checks cross-field consistency


class ReceiptError(ValueError):
    """Raised when a receipt cannot be trusted for comparison."""

    def __init__(self, message: str, problems: Iterable[str] | None = None) -> None:
        self.problems = list(problems or [])
        detail = message if not self.problems else message + ": " + "; ".join(self.problems)
        super().__init__(detail)


# --------------------------------------------------------------------------- #
# Canonical serialisation / hashing
# --------------------------------------------------------------------------- #
def canonical_json(obj: Any) -> str:
    """Deterministic JSON used for hashing and receipts written by this package."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def canonical_sha256(obj: Any) -> str:
    return sha256_hex(canonical_json(obj))


# --------------------------------------------------------------------------- #
# Typed accessors (strict, no magic coercion)
# --------------------------------------------------------------------------- #
def _require_mapping(value: Any, path: str, problems: list[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        problems.append(f"{path} must be an object, got {type(value).__name__}")
        return {}
    return value


def _require_str(value: Any, path: str, problems: list[str], *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        problems.append(f"{path} must be a string, got {type(value).__name__}")
        return ""
    if not allow_empty and not value.strip():
        problems.append(f"{path} must be a non-empty string")
    return value


def _require_number(value: Any, path: str, problems: list[str], *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        problems.append(f"{path} must be a number, got {type(value).__name__}")
        return float("nan")
    number = float(value)
    if not math.isfinite(number):
        problems.append(f"{path} must be finite")
    elif minimum is not None and number < minimum:
        problems.append(f"{path} must be >= {minimum}, got {number}")
    return number


def _require_int(value: Any, path: str, problems: list[str], *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        problems.append(f"{path} must be an integer, got {type(value).__name__}")
        return -1
    if minimum is not None and value < minimum:
        problems.append(f"{path} must be >= {minimum}, got {value}")
    return value


def _require_sha(value: Any, path: str, problems: list[str]) -> str:
    text = _require_str(value, path, problems)
    if text and (len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text.lower())):
        problems.append(f"{path} must be a 64-character hex SHA-256, got {text!r}")
    return text.lower()


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one receipt and return a normalised copy with derived timings.

    Raises :class:`ReceiptError` with every problem found (not just the first).
    """
    problems: list[str] = []
    if not isinstance(receipt, Mapping):
        raise ReceiptError("receipt must be a JSON object", [f"got {type(receipt).__name__}"])

    schema = receipt.get("schema")
    if schema != SCHEMA_ID:
        problems.append(f"schema must be {SCHEMA_ID!r}, got {schema!r}")

    evidence_id = _require_str(receipt.get("evidence_id"), "evidence_id", problems)
    request_id = _require_str(receipt.get("request_id"), "request_id", problems)

    variant = _require_mapping(receipt.get("variant"), "variant", problems)
    variant_id = _require_str(variant.get("id"), "variant.id", problems)
    variant_kind = _require_str(variant.get("kind"), "variant.kind", problems)
    artifact_sha = _require_sha(variant.get("artifact_sha256"), "variant.artifact_sha256", problems)

    runtime = _require_mapping(receipt.get("runtime"), "runtime", problems)
    host_alias = _require_str(runtime.get("host_alias"), "runtime.host_alias", problems)
    card_model = _require_str(runtime.get("card_model"), "runtime.card_model", problems)
    card_count = _require_int(runtime.get("card_count"), "runtime.card_count", problems, minimum=1)
    precision = _require_str(runtime.get("precision"), "runtime.precision", problems)
    sources_sha = runtime.get("sources_sha256")
    if not isinstance(sources_sha, Mapping) or not sources_sha:
        problems.append("runtime.sources_sha256 must be a non-empty object of name -> sha256")
    else:
        for name, digest in sources_sha.items():
            _require_sha(digest, f"runtime.sources_sha256[{name!r}]", problems)

    workload = _require_mapping(receipt.get("workload"), "workload", problems)
    resolution = _require_mapping(workload.get("resolution"), "workload.resolution", problems)
    width = _require_int(resolution.get("width"), "workload.resolution.width", problems, minimum=1)
    height = _require_int(resolution.get("height"), "workload.resolution.height", problems, minimum=1)
    resolution_label = _require_str(resolution.get("label"), "workload.resolution.label", problems)
    requested_seconds = _require_number(
        workload.get("requested_seconds"), "workload.requested_seconds", problems, minimum=0.0
    )
    frames = _require_int(workload.get("frames"), "workload.frames", problems, minimum=1)
    steps = _require_int(workload.get("steps"), "workload.steps", problems, minimum=1)
    concurrency = _require_int(workload.get("concurrency"), "workload.concurrency", problems, minimum=1)
    seed = _require_int(workload.get("seed"), "workload.seed", problems)

    fingerprint = _require_mapping(receipt.get("input_fingerprint"), "input_fingerprint", problems)
    prompt_sha = _require_sha(fingerprint.get("prompt_sha256"), "input_fingerprint.prompt_sha256", problems)
    images = fingerprint.get("image_sha256")
    if not isinstance(images, list):
        problems.append("input_fingerprint.image_sha256 must be a list (possibly empty)")
        images = []
    for index, digest in enumerate(images):
        _require_sha(digest, f"input_fingerprint.image_sha256[{index}]", problems)

    state = _require_mapping(receipt.get("state"), "state", problems)
    warm_state = _require_str(state.get("warm_state"), "state.warm_state", problems)
    if warm_state and warm_state not in SUPPORTED_WARM_STATES:
        problems.append(f"state.warm_state must be one of {SUPPORTED_WARM_STATES}, got {warm_state!r}")

    timing = _require_mapping(receipt.get("timing"), "timing", problems)
    submitted = _require_number(timing.get("submitted_unix"), "timing.submitted_unix", problems)
    started = _require_number(timing.get("started_unix"), "timing.started_unix", problems)
    finished = _require_number(timing.get("finished_unix"), "timing.finished_unix", problems)

    queue_wait = _require_number(timing.get("queue_wait_s"), "timing.queue_wait_s", problems, minimum=0.0)
    latency = _require_number(timing.get("latency_s"), "timing.latency_s", problems, minimum=0.0)
    wall = _require_number(timing.get("wall_s"), "timing.wall_s", problems, minimum=0.0)

    stage_s = timing.get("stage_s")
    if not isinstance(stage_s, Mapping):
        problems.append("timing.stage_s must be an object")
        stage_s = {}
    for name, value in stage_s.items():
        _require_number(value, f"timing.stage_s[{name!r}]", problems, minimum=0.0)

    dit_steps = timing.get("dit_step_rank_max_s")
    if dit_steps is not None:
        if not isinstance(dit_steps, list) or not dit_steps:
            problems.append("timing.dit_step_rank_max_s must be a non-empty list when present")
        else:
            for index, value in enumerate(dit_steps):
                _require_number(value, f"timing.dit_step_rank_max_s[{index}]", problems, minimum=0.0)

    outcome = _require_mapping(receipt.get("outcome"), "outcome", problems)
    status = _require_str(outcome.get("status"), "outcome.status", problems)
    if status and status not in SUPPORTED_STATUSES:
        problems.append(f"outcome.status must be one of {SUPPORTED_STATUSES}, got {status!r}")
    qualified = outcome.get("qualified")
    if not isinstance(qualified, bool):
        problems.append("outcome.qualified must be a boolean")
        qualified = False
    qualification = outcome.get("qualification")
    if not isinstance(qualification, Mapping):
        problems.append("outcome.qualification must be an object with checks/failures")
        qualification = {}
    checks = qualification.get("checks", {})
    failures = qualification.get("failures", [])
    if not isinstance(checks, Mapping):
        problems.append("outcome.qualification.checks must be an object")
    else:
        for name, value in checks.items():
            if not isinstance(value, bool):
                problems.append(f"outcome.qualification.checks[{name!r}] must be boolean")
    if not isinstance(failures, list):
        problems.append("outcome.qualification.failures must be a list")
    elif qualified and failures:
        problems.append("outcome.qualified cannot be true while failures are listed")

    media = _require_mapping(receipt.get("media"), "media", problems)
    frames_sha = _require_sha(media.get("frames_sha256"), "media.frames_sha256", problems)
    frame_count = _require_int(media.get("frame_count"), "media.frame_count", problems, minimum=1)
    audio_sha = media.get("audio_sha256")
    if audio_sha is not None:
        _require_sha(audio_sha, "media.audio_sha256", problems)
    audio_samples = media.get("audio_samples")
    if audio_samples is not None:
        _require_int(audio_samples, "media.audio_samples", problems, minimum=0)
    for forbidden in ("frames", "video", "audio", "bytes", "data"):
        if forbidden in media:
            problems.append(f"media must not carry payload {forbidden!r} (hashes/counts only)")

    purpose = receipt.get("purpose")
    if purpose not in SUPPORTED_PURPOSES:
        problems.append(f"purpose must be one of {SUPPORTED_PURPOSES}, got {purpose!r}")

    # Cross-field timing consistency (derived values are authoritative).
    if not problems:
        if not (submitted <= started <= finished):
            problems.append("timing must satisfy submitted_unix <= started_unix <= finished_unix")
        derived_queue = started - submitted
        derived_service = finished - started
        derived_wall = finished - submitted
        for name, derived, supplied in (
            ("queue_wait_s", derived_queue, queue_wait),
            ("latency_s", derived_wall, latency),
            ("wall_s", derived_wall, wall),
        ):
            if abs(derived - supplied) > RELATIVE_TIME_TOLERANCE_S:
                problems.append(
                    f"timing.{name} inconsistent with timestamps: supplied {supplied:.3f}s, derived {derived:.3f}s"
                )
        stage_total = float(sum(float(v) for v in stage_s.values())) if stage_s else None
        if stage_total is not None and stage_total - derived_service > RELATIVE_TIME_TOLERANCE_S:
            problems.append(
                f"timing.stage_s sum {stage_total:.3f}s exceeds observed service time {derived_service:.3f}s"
            )
        if status == "completed" and not qualified and not failures:
            problems.append("a completed unqualified receipt must explain why in outcome.qualification.failures")

    if problems:
        raise ReceiptError(f"invalid receipt {evidence_id or '<no evidence_id>'!r}", problems)

    normalised = dict(receipt)
    normalised.update(
        {
            "evidence_id": evidence_id,
            "request_id": request_id,
            "variant": {
                "id": variant_id,
                "kind": variant_kind,
                "artifact_sha256": artifact_sha,
            },
            "runtime": {
                "host_alias": host_alias,
                "card_model": card_model,
                "card_count": card_count,
                "precision": precision,
                "sources_sha256": dict(sources_sha),
            },
            "workload": {
                "resolution": {"width": width, "height": height, "label": resolution_label},
                "requested_seconds": requested_seconds,
                "frames": frames,
                "steps": steps,
                "concurrency": concurrency,
                "seed": seed,
            },
            "input_fingerprint": {
                "prompt_sha256": prompt_sha,
                "image_sha256": list(images),
            },
            "state": {"warm_state": warm_state},
            "timing": {
                "submitted_unix": submitted,
                "started_unix": started,
                "finished_unix": finished,
                "queue_wait_s": started - submitted,
                "latency_s": finished - submitted,
                "wall_s": finished - submitted,
                "service_s": finished - started,
                "stage_s": {name: float(value) for name, value in stage_s.items()},
                "dit_step_rank_max_s": [float(v) for v in dit_steps] if dit_steps else None,
            },
            "outcome": {
                "status": status,
                "qualified": qualified,
                "qualification": {"checks": dict(checks), "failures": [str(f) for f in failures]},
                "error": outcome.get("error"),
            },
            "media": {
                "frames_sha256": frames_sha,
                "frame_count": frame_count,
                "audio_sha256": audio_sha,
                "audio_samples": audio_samples,
            },
            "purpose": purpose,
        }
    )
    # queue_wait is derived purely from timestamps; :func:`validate_receipt`
    # already proved the operator-supplied value agrees within tolerance.
    normalised["receipt_sha256"] = canonical_sha256(normalised)
    return normalised


# --------------------------------------------------------------------------- #
# Helpers used by aggregation
# --------------------------------------------------------------------------- #
def bucket_key(receipt: Mapping[str, Any], *, include_host: bool = True) -> tuple[Any, ...]:
    """Comparison bucket: variant + card + workload + concurrency + thermal state."""
    workload = receipt["workload"]
    runtime = receipt["runtime"]
    key: tuple[Any, ...] = (
        runtime["card_model"] if include_host else "*",
        receipt["variant"]["id"],
        workload["resolution"]["label"],
        float(workload["requested_seconds"]),
        int(workload["concurrency"]),
        receipt["state"]["warm_state"],
        receipt["purpose"],
    )
    return key


def input_identity(receipt: Mapping[str, Any]) -> tuple[Any, ...]:
    """Identity of the *fixed input* a comparison is only valid within."""
    workload = receipt["workload"]
    fingerprint = receipt["input_fingerprint"]
    return (
        fingerprint["prompt_sha256"],
        tuple(fingerprint["image_sha256"]),
        int(workload["seed"]),
    )


def workload_identity(receipt: Mapping[str, Any]) -> tuple[Any, ...]:
    workload = receipt["workload"]
    resolution = workload["resolution"]
    return (
        resolution["label"],
        int(resolution["width"]),
        int(resolution["height"]),
        float(workload["requested_seconds"]),
        int(workload["frames"]),
        int(workload["steps"]),
    )


def describe_key(key: tuple[Any, ...]) -> dict[str, Any]:
    card, variant, resolution, seconds, concurrency, warm_state, purpose = key
    return {
        "card_model": card,
        "variant": variant,
        "resolution": resolution,
        "requested_seconds": seconds,
        "concurrency": concurrency,
        "warm_state": warm_state,
        "purpose": purpose,
    }


def load_receipts(paths: Iterable[str]) -> list[dict[str, Any]]:
    """Load and validate receipts from JSON files.

    Each file may contain one receipt object or a list of them. Only local
    paths are accepted; no URL handling exists in this module on purpose.
    """
    receipts: list[dict[str, Any]] = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, Mapping):
            payload = [payload]
        if not isinstance(payload, list):
            raise ReceiptError(f"{path}: expected an object or list of objects")
        for index, item in enumerate(payload):
            try:
                receipts.append(validate_receipt(item))
            except ReceiptError as exc:
                raise ReceiptError(f"{path}[{index}]: {exc}") from exc
    return receipts