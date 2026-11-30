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

# Provenance: synthetic fixtures and replays must never be able to reach a PASS
# or a live-vs-live comparison. ``live`` is the only class usable for decisions.
PROVENANCE_SOURCES = ("live", "synthetic", "replay")
EVIDENCE_CLASSES = ("live", "synthetic", "replay", "unknown")
HOST_SOURCES = ("claimed_owned", "dormant_opt_in", "ci_opt_in")
DEVICE_RESIDENCY_MODES = ("fully_resident", "cpu_offload", "distributed_layerwise_offload")
NO_OFFLOAD_METHODS = ("operator_memory_evidence", "npu_mem_and_process_rss")
ATTEMPT_KINDS = ("primary", "retry", "duplicate_post")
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

    # Provenance: absent means "unknown" (never live). Synthetic fixtures must
    # declare themselves so they cannot be mistaken for device evidence.
    provenance_source = "unknown"
    provenance_generated_by: str | None = None
    provenance_recorded_by: str | None = None
    provenance_attestation: str | None = None
    provenance_raw = receipt.get("provenance")
    if provenance_raw is not None:
        provenance = _require_mapping(provenance_raw, "provenance", problems)
        provenance_source = _require_str(provenance.get("source"), "provenance.source", problems)
        if provenance_source and provenance_source not in PROVENANCE_SOURCES:
            problems.append(
                f"provenance.source must be one of {PROVENANCE_SOURCES}, got {provenance_source!r}"
            )
        for name in ("generated_by", "recorded_by"):
            value = provenance.get(name)
            if value is not None:
                text = _require_str(value, f"provenance.{name}", problems)
                if name == "generated_by":
                    provenance_generated_by = text
                else:
                    provenance_recorded_by = text
        attestation_raw = provenance.get("attestation_sha256")
        if attestation_raw is not None:
            provenance_attestation = _require_sha(
                attestation_raw, "provenance.attestation_sha256", problems
            )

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

    # Host source and no-offload proof. Optional for synthetic/replay receipts
    # (the fields are meaningless there), mandatory for live evidence below.
    host_source: str | None = None
    host_source_raw = runtime.get("host_source")
    if host_source_raw is not None:
        host_source = _require_str(host_source_raw, "runtime.host_source", problems)
        if host_source not in HOST_SOURCES:
            problems.append(f"runtime.host_source must be one of {HOST_SOURCES}, got {host_source!r}")
    lease_id: str | None = None
    if runtime.get("lease_id") is not None:
        lease_id = _require_str(runtime.get("lease_id"), "runtime.lease_id", problems)

    residency_mode: str | None = None
    max_host_bytes: int | None = None
    residency_raw = runtime.get("device_residency")
    if residency_raw is not None:
        residency = _require_mapping(residency_raw, "runtime.device_residency", problems)
        mode_raw = residency.get("mode")
        # ``None`` is accepted only as an "absent" placeholder so that a normalised
        # synthetic receipt can be re-validated (round trip). Live evidence still
        # requires an explicit mode below.
        if mode_raw is None and provenance_source != "live":
            pass
        else:
            residency_mode = _require_str(
                mode_raw, "runtime.device_residency.mode", problems
            )
        if residency_mode and residency_mode not in DEVICE_RESIDENCY_MODES:
            problems.append(
                f"runtime.device_residency.mode must be one of {DEVICE_RESIDENCY_MODES}, "
                f"got {residency_mode!r}"
            )
        if residency.get("max_host_bytes_offloaded") is not None:
            max_host_bytes = _require_int(
                residency.get("max_host_bytes_offloaded"),
                "runtime.device_residency.max_host_bytes_offloaded",
                problems,
                minimum=0,
            )

    no_offload_verified: bool | None = None
    no_offload_method: str | None = None
    no_offload_evidence: str | None = None
    proof_raw = runtime.get("no_cpu_offload")
    if proof_raw is not None:
        proof = _require_mapping(proof_raw, "runtime.no_cpu_offload", problems)
        verified = proof.get("verified")
        if verified is None and provenance_source != "live":
            pass  # absent placeholder from a normalised synthetic receipt
        elif not isinstance(verified, bool):
            problems.append("runtime.no_cpu_offload.verified must be a boolean")
        else:
            no_offload_verified = verified
        method = proof.get("method")
        if method is not None:
            no_offload_method = _require_str(method, "runtime.no_cpu_offload.method", problems)
            if no_offload_method not in NO_OFFLOAD_METHODS:
                problems.append(
                    f"runtime.no_cpu_offload.method must be one of {NO_OFFLOAD_METHODS}, "
                    f"got {no_offload_method!r}"
                )
        if proof.get("evidence_sha256") is not None:
            no_offload_evidence = _require_sha(
                proof.get("evidence_sha256"), "runtime.no_cpu_offload.evidence_sha256", problems
            )

    if provenance_source == "live":
        if host_source is None:
            problems.append("live receipt requires runtime.host_source (claimed_owned/dormant_opt_in/ci_opt_in)")
        if lease_id is None:
            problems.append("live receipt requires runtime.lease_id (proof of an explicitly claimed host)")
        if residency_mode is None:
            problems.append("live receipt requires runtime.device_residency.mode")
        elif residency_mode != "fully_resident":
            problems.append(
                "live receipt must prove fully-resident execution; "
                f"runtime.device_residency.mode is {residency_mode!r} (no runtime CPU offload allowed)"
            )
        if no_offload_verified is not True:
            problems.append("live receipt requires runtime.no_cpu_offload.verified = true")
        if no_offload_method is None:
            problems.append("live receipt requires runtime.no_cpu_offload.method")
        if no_offload_evidence is None:
            problems.append("live receipt requires runtime.no_cpu_offload.evidence_sha256")
        if provenance_attestation is None:
            problems.append("live receipt requires provenance.attestation_sha256")

    # Attempt / retry bookkeeping.
    attempt_index = 1
    attempt_logical_id = request_id
    attempt_kind = "primary"
    attempt_retry_of: str | None = None
    attempt_reason: str | None = None
    attempt_raw = receipt.get("attempt")
    if attempt_raw is not None:
        attempt = _require_mapping(attempt_raw, "attempt", problems)
        attempt_index = _require_int(attempt.get("index"), "attempt.index", problems, minimum=1)
        logical_id_raw = attempt.get("logical_id")
        if logical_id_raw is not None:
            attempt_logical_id = _require_str(logical_id_raw, "attempt.logical_id", problems)
        attempt_kind = _require_str(attempt.get("kind", "primary"), "attempt.kind", problems)
        if attempt_kind and attempt_kind not in ATTEMPT_KINDS:
            problems.append(f"attempt.kind must be one of {ATTEMPT_KINDS}, got {attempt_kind!r}")
        retry_of_raw = attempt.get("retry_of_evidence_id")
        if retry_of_raw is not None:
            attempt_retry_of = _require_str(
                retry_of_raw, "attempt.retry_of_evidence_id", problems
            )
            if attempt_retry_of == evidence_id:
                problems.append("attempt.retry_of_evidence_id must not reference the receipt itself")
        if attempt.get("reason") is not None:
            attempt_reason = _require_str(attempt.get("reason"), "attempt.reason", problems)
        if attempt_kind == "primary":
            if attempt_index != 1:
                problems.append("primary attempt must have attempt.index == 1")
            if attempt_retry_of is not None:
                problems.append("primary attempt must not set attempt.retry_of_evidence_id")
        elif attempt_kind in ("retry", "duplicate_post"):
            if attempt_index < 2:
                problems.append(f"{attempt_kind} attempt must have attempt.index >= 2")
            if attempt_retry_of is None:
                problems.append(f"{attempt_kind} attempt requires attempt.retry_of_evidence_id")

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
                "host_source": host_source,
                "lease_id": lease_id,
                "device_residency": {
                    "mode": residency_mode,
                    "max_host_bytes_offloaded": max_host_bytes,
                },
                "no_cpu_offload": {
                    "verified": no_offload_verified,
                    "method": no_offload_method,
                    "evidence_sha256": no_offload_evidence,
                },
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
            "provenance": {
                "source": provenance_source,
                "generated_by": provenance_generated_by,
                "recorded_by": provenance_recorded_by,
                "attestation_sha256": provenance_attestation,
            },
            "attempt": {
                "index": attempt_index,
                "logical_id": attempt_logical_id,
                "kind": attempt_kind,
                "retry_of_evidence_id": attempt_retry_of,
                "reason": attempt_reason,
            },
        }
    )
    # queue_wait is derived purely from timestamps; :func:`validate_receipt`
    # already proved the operator-supplied value agrees within tolerance.
    # Hash the normalised content without the hash field itself so that a
    # re-validated receipt keeps a stable ``receipt_sha256``.
    hashable = {key: value for key, value in normalised.items() if key != "receipt_sha256"}
    normalised["receipt_sha256"] = canonical_sha256(hashable)
    return normalised


# --------------------------------------------------------------------------- #
# Provenance classification
# --------------------------------------------------------------------------- #
def validate_live_provenance_blocks(
    provenance: Mapping[str, Any], runtime: Mapping[str, Any], *, label: str = "live receipt"
) -> list[str]:
    """Return problems for an embedded live provenance/runtime proof pair.

    Shared by the normal receipt validator and the deploy-receipt checker so both
    enforce the same chain. Unsigned declarations are accepted here; the caller is
    responsible for downgrading trust (see ``deploy_receipt``).
    """
    problems: list[str] = []
    if provenance.get("source") != "live":
        problems.append(f"{label}: provenance.source must be 'live', got {provenance.get('source')!r}")
    attestation = provenance.get("attestation_sha256")
    if not isinstance(attestation, str) or len(attestation) != 64 or any(
        ch not in "0123456789abcdef" for ch in attestation.lower()
    ):
        problems.append(f"{label}: provenance.attestation_sha256 must be a 64-character hex SHA-256")
    host_source = runtime.get("host_source")
    if host_source not in HOST_SOURCES:
        problems.append(f"{label}: runtime.host_source must be one of {HOST_SOURCES}, got {host_source!r}")
    lease_id = runtime.get("lease_id")
    if not isinstance(lease_id, str) or not lease_id.strip():
        problems.append(f"{label}: runtime.lease_id must be a non-empty string")
    residency = runtime.get("device_residency") or {}
    mode = residency.get("mode") if isinstance(residency, Mapping) else None
    if mode != "fully_resident":
        problems.append(
            f"{label}: runtime.device_residency.mode must be 'fully_resident' "
            f"(no runtime CPU offload), got {mode!r}"
        )
    proof = runtime.get("no_cpu_offload") or {}
    if not isinstance(proof, Mapping) or proof.get("verified") is not True:
        problems.append(f"{label}: runtime.no_cpu_offload.verified must be true")
    else:
        if proof.get("method") not in NO_OFFLOAD_METHODS:
            problems.append(
                f"{label}: runtime.no_cpu_offload.method must be one of {NO_OFFLOAD_METHODS}"
            )
        evidence = proof.get("evidence_sha256")
        if not isinstance(evidence, str) or len(evidence) != 64 or any(
            ch not in "0123456789abcdef" for ch in evidence.lower()
        ):
            problems.append(
                f"{label}: runtime.no_cpu_offload.evidence_sha256 must be a 64-character hex SHA-256"
            )
    return problems


def evidence_class(receipt: Mapping[str, Any]) -> str:
    """Classify a receipt as usable evidence.

    Only ``live`` may reach a PASS or a live-vs-live comparison. ``synthetic``
    and ``replay`` receipts are descriptive only; missing provenance is
    ``unknown`` (also ineligible). The live check is repeated here defensively
    on top of schema validation: source, claimed host, fully-resident mode and
    verified no-offload proof must all be present.
    """
    provenance = receipt.get("provenance") or {}
    source = str(provenance.get("source", "unknown"))
    if source in ("synthetic", "replay"):
        return source
    if source != "live":
        return "unknown"
    runtime = receipt.get("runtime") or {}
    residency = runtime.get("device_residency") or {}
    proof = runtime.get("no_cpu_offload") or {}
    if (
        runtime.get("host_source") in HOST_SOURCES
        and residency.get("mode") == "fully_resident"
        and proof.get("verified") is True
        and proof.get("evidence_sha256")
        and provenance.get("attestation_sha256")
    ):
        return "live"
    return "unknown"


def logical_request_id(receipt: Mapping[str, Any]) -> str:
    """Group key for attempts of one intended request (defaults to request_id)."""
    attempt = receipt.get("attempt") or {}
    return str(attempt.get("logical_id") or receipt["request_id"])


def attempt_kind(receipt: Mapping[str, Any]) -> str:
    attempt = receipt.get("attempt") or {}
    return str(attempt.get("kind") or "primary")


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