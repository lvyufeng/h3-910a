"""Offline aggregation of variant receipts into latency / throughput tables.

Everything here is pure computation over already-validated receipts. The two
properties that matter most:

1. **Only completed *and* qualified requests count as served work.** A queued
   request, a failed request or an unqualified sample never contributes to
   ``qualified_per_hour``.
2. **Concurrency is claimed from measured interval overlap, never from the
   requested batch size.** If four submissions were served one after another on
   one card, ``observed_max_overlap`` is 1 and the bucket is marked
   ``concurrency_demonstrated=False``; the CLI then refuses to report a
   concurrency-scaled throughput for it.

Provenance is tracked per bucket: only ``live`` receipts (claimed host, fully
resident execution, verified no-offload proof) can back a PASS or a live-vs-live
comparison. Synthetic fixtures, replays and receipts without provenance stay
descriptive and are refused by :func:`pair_rows` and the gates.

Attempts and jobs are different units: retries and duplicate POSTs consume card
time (``attempts``) but a logical request is counted as a completed/qualified job
at most once, so retry storms cannot inflate throughput.

Thermal / reference-cache states are always separate buckets: ``cold`` (fresh
engine), ``warm_uncached`` (warm engine, no reference-cache reuse) and
``warm_ref_hit`` (reference cache hit). The legacy ``cached`` value is preserved
for reading old receipts but is *ambiguous* (unknown reference-cache state), so it
is excluded from comparisons and gates. Percentiles over tiny samples are reported
as ``None`` with an explicit ``insufficient_samples`` reason instead of a
misleading number.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

from . import schema

# Defaults are deliberately conservative: they are gates, not cosmetics.
DEFAULT_MIN_SAMPLES = 5
DEFAULT_MIN_P95_SAMPLES = 40  # roadmap convention: p95 needs a 40-sample floor
DEFAULT_THROUGHPUT_PURPOSES = ("throughput",)


class AggregateError(ValueError):
    """Raised when the receipt set cannot support the requested aggregation."""


# --------------------------------------------------------------------------- #
# Statistics helpers (no numpy; explicit sample counts)
# --------------------------------------------------------------------------- #
def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile of a non-empty sequence, q in [0, 1]."""
    if not values:
        return None
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"percentile q must be in [0, 1], got {q}")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarise(values: Sequence[float], *, min_p95_samples: int = DEFAULT_MIN_P95_SAMPLES) -> dict[str, Any]:
    """Summarise one metric with explicit sample-count gating."""
    samples = [float(v) for v in values]
    result: dict[str, Any] = {
        "n": len(samples),
        "mean": (sum(samples) / len(samples)) if samples else None,
        "min": min(samples) if samples else None,
        "max": max(samples) if samples else None,
        "p50": percentile(samples, 0.50),
        "p95": None,
        "p95_available": False,
    }
    if len(samples) >= min_p95_samples:
        result["p95"] = percentile(samples, 0.95)
        result["p95_available"] = True
    elif samples:
        result["p95_reason"] = f"insufficient_samples: p95 needs >= {min_p95_samples}, got {len(samples)}"
    return result


def max_interval_overlap(intervals: Iterable[tuple[float, float]]) -> int:
    """Maximum number of simultaneously open ``[start, end)`` intervals.

    Used to prove (or disprove) that "concurrency N" really overlapped on one
    card. Touching endpoints do not count as overlap.
    """
    events: list[tuple[float, int]] = []
    for start, end in intervals:
        if end < start:
            raise ValueError(f"interval ends before it starts: {start}..{end}")
        if end == start:
            continue
        events.append((start, 1))
        events.append((end, -1))
    # Ends sort before starts at equal timestamps: touching intervals do not overlap.
    events.sort(key=lambda item: (item[0], item[1]))
    current = 0
    peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    return peak


# --------------------------------------------------------------------------- #
# Duplicate / repeat detection
# --------------------------------------------------------------------------- #
def find_duplicates(receipts: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Find duplicate evidence rows and repeated POSTs.

    * ``duplicate_evidence``: the same ``evidence_id`` appears twice (bad
      bookkeeping; the second row is never counted).
    * ``repeated_post``: two rows share ``request_id`` (a client retry that the
      server actually served twice, or a double-logged response). Count the
      request once and flag it.
    * ``identical_rows``: byte-identical receipts (same canonical SHA) other
      than the evidence id, i.e. duplicated files merged accidentally.
    """
    by_evidence: dict[str, list[int]] = {}
    by_request: dict[str, list[int]] = {}
    by_sha: dict[str, list[int]] = {}
    by_attempt: dict[tuple[str, int], list[int]] = {}
    for index, receipt in enumerate(receipts):
        by_evidence.setdefault(receipt["evidence_id"], []).append(index)
        by_request.setdefault(receipt["request_id"], []).append(index)
        by_sha.setdefault(receipt.get("receipt_sha256", ""), []).append(index)
        attempt = receipt.get("attempt") or {}
        by_attempt.setdefault(
            (schema.logical_request_id(receipt), int(attempt.get("index", 1))), []
        ).append(index)

    def rows(indices: Sequence[int]) -> list[dict[str, Any]]:
        return [
            {
                "index": index,
                "evidence_id": receipts[index]["evidence_id"],
                "request_id": receipts[index]["request_id"],
                "variant": receipts[index]["variant"]["id"],
            }
            for index in indices
        ]

    return {
        "duplicate_evidence": [rows(indices) for indices in by_evidence.values() if len(indices) > 1],
        "repeated_post": [rows(indices) for indices in by_request.values() if len(indices) > 1],
        "identical_rows": [rows(indices) for indices in by_sha.values() if len(indices) > 1],
        "duplicate_attempt_index": [rows(indices) for indices in by_attempt.values() if len(indices) > 1],
    }


def _duplicate_indices(receipts: Sequence[Mapping[str, Any]]) -> set[int]:
    """Indices to drop from counting (keep the earliest row of each identity)."""
    drop: set[int] = set()
    seen_evidence: set[str] = set()
    seen_request: set[str] = set()
    seen_sha: set[str] = set()
    seen_attempt: set[tuple[str, int]] = set()
    for index, receipt in enumerate(receipts):
        evidence = receipt["evidence_id"]
        request = receipt["request_id"]
        digest = receipt.get("receipt_sha256", "")
        attempt = receipt.get("attempt") or {}
        attempt_key = (schema.logical_request_id(receipt), int(attempt.get("index", 1)))
        if (
            evidence in seen_evidence
            or request in seen_request
            or (digest and digest in seen_sha)
            or attempt_key in seen_attempt
        ):
            drop.add(index)
            continue
        seen_evidence.add(evidence)
        seen_request.add(request)
        seen_attempt.add(attempt_key)
        if digest:
            seen_sha.add(digest)
    return drop


# --------------------------------------------------------------------------- #
# Bucket aggregation
# --------------------------------------------------------------------------- #
def _bucket_samples(
    receipts: Sequence[Mapping[str, Any]],
    *,
    purposes: Sequence[str],
    card_count_hint: int | None,
) -> dict[str, Any]:
    completed = [r for r in receipts if r["outcome"]["status"] == "completed"]
    qualified = [r for r in completed if r["outcome"]["qualified"]]
    counted = [r for r in qualified if r["purpose"] in purposes]
    failed = [r for r in receipts if r["outcome"]["status"] != "completed"]
    unqualified = [r for r in completed if not r["outcome"]["qualified"]]

    latencies = [float(r["timing"]["latency_s"]) for r in counted]
    services = [float(r["timing"]["service_s"]) for r in counted]
    queues = [float(r["timing"]["queue_wait_s"]) for r in counted]

    window_s = 0.0
    if counted:
        window_s = max(r["timing"]["finished_unix"] for r in counted) - min(
            r["timing"]["submitted_unix"] for r in counted
        )
    card_count = card_count_hint
    if card_count is None:
        counts = {int(r["runtime"]["card_count"]) for r in receipts}
        card_count = max(counts) if counts else None

    interval_overlap = max_interval_overlap(
        (float(r["timing"]["started_unix"]), float(r["timing"]["finished_unix"])) for r in counted
    ) if counted else 0
    requested_concurrency = max((int(r["workload"]["concurrency"]) for r in receipts), default=1)

    # Jobs are logical requests; attempts are physical runs. Retries and duplicate
    # POSTs consume card time (attempts) but must not inflate completed/qualified
    # job rates.
    counted_jobs = {schema.logical_request_id(r) for r in counted}
    completed_jobs = {schema.logical_request_id(r) for r in completed}
    all_jobs = {schema.logical_request_id(r) for r in receipts}
    retry_attempts = sum(1 for r in receipts if schema.attempt_kind(r) == "retry")
    duplicate_posts = sum(1 for r in receipts if schema.attempt_kind(r) == "duplicate_post")

    throughput: dict[str, Any] = {
        "window_s": window_s if counted else None,
        "card_count": card_count,
        "requested_concurrency": requested_concurrency,
        "observed_max_overlap": interval_overlap,
        "concurrency_demonstrated": None,
        "completed_per_hour": None,
        "qualified_per_hour": None,
        "qualified_per_card_hour": None,
        "attempts_per_hour": None,
        "note": None,
    }
    if counted and window_s > 0 and card_count:
        window_h = window_s / 3600.0
        throughput["completed_per_hour"] = len(completed_jobs) / window_h
        throughput["qualified_per_hour"] = len(counted_jobs) / window_h
        throughput["qualified_per_card_hour"] = len(counted_jobs) / (window_h * card_count)
        throughput["attempts_per_hour"] = len(counted) / window_h
    if requested_concurrency > 1:
        throughput["concurrency_demonstrated"] = interval_overlap >= requested_concurrency
        if not throughput["concurrency_demonstrated"]:
            throughput["note"] = (
                f"queued/serialized: observed overlap {interval_overlap} < requested {requested_concurrency}; "
                "do not report concurrency-scaled throughput"
            )
    else:
        throughput["concurrency_demonstrated"] = True
        if interval_overlap > 1:
            throughput["note"] = f"unexpected overlap {interval_overlap} with requested concurrency 1"

    dit_steps: list[float] = []
    for receipt in counted:
        values = receipt["timing"].get("dit_step_rank_max_s") or []
        if values:
            dit_steps.append(max(float(v) for v in values))

    # A bucket must describe one configuration: averaging runs with different
    # step counts, precision, artifact or card count would be meaningless.
    consistency = {
        "steps": sorted({int(r["workload"]["steps"]) for r in receipts}),
        "precision": sorted({str(r["runtime"]["precision"]) for r in receipts}),
        "artifact_sha256": sorted({str(r["variant"]["artifact_sha256"]) for r in receipts}),
        "card_count": sorted({int(r["runtime"]["card_count"]) for r in receipts}),
    }
    inconsistent = [name for name, values in consistency.items() if len(values) > 1]

    # Reference-cache identity: ``cached`` (legacy) cannot be told apart from a
    # warm run with or without reference-cache reuse, so it is never compared.
    warm_state = str(receipts[0]["state"]["warm_state"])
    known = schema.warm_state_known(warm_state)
    steady_state = True if known else (False if warm_state == schema.WARM_STATE_COLD else None)

    # Provenance: a bucket is only usable for a PASS / live comparison when every
    # receipt is live evidence. Mixed or synthetic buckets remain descriptive.
    classes = sorted({schema.evidence_class(r) for r in receipts})
    evidence_class = classes[0] if len(classes) == 1 else "mixed"
    provenance_eligible = evidence_class == "live"

    return {
        "counts": {
            "submitted": len(receipts),
            "completed": len(completed),
            "qualified": len(qualified),
            "counted_for_throughput": len(counted),
            "failed": len(failed),
            "unqualified": len(unqualified),
            "attempts": len(receipts),
            "retries": retry_attempts,
            "duplicate_posts": duplicate_posts,
            "logical_requests": len(all_jobs),
            "completed_jobs": len(completed_jobs),
            "qualified_jobs": len(counted_jobs),
        },
        "attempts": {
            "total": len(receipts),
            "retries": retry_attempts,
            "duplicate_posts": duplicate_posts,
            "logical_requests": len(all_jobs),
            "attempts_per_job": (len(receipts) / len(all_jobs)) if all_jobs else None,
        },
        "latency_s": summarise(latencies),
        "service_s": summarise(services),
        "queue_wait_s": summarise(queues),
        "throughput": throughput,
        "dit_step_rank_max_s": summarise(dit_steps),
        "consistency": consistency,
        "inconsistent_fields": inconsistent,
        "warm_state": warm_state,
        "warm_state_known": known,
        "comparison_eligible": known,
        "steady_state": steady_state,
        "evidence_class": evidence_class,
        "evidence_classes": classes,
        "provenance_eligible": provenance_eligible,
        "qualification_failures": sorted(
            {failure for receipt in unqualified for failure in receipt["outcome"]["qualification"]["failures"]}
        ),
    }


def aggregate(
    receipts: Sequence[Mapping[str, Any]],
    *,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    min_p95_samples: int = DEFAULT_MIN_P95_SAMPLES,
    throughput_purposes: Sequence[str] = DEFAULT_THROUGHPUT_PURPOSES,
    window_s: float | None = None,
) -> dict[str, Any]:
    """Group validated receipts into comparison buckets and summarise them.

    ``window_s`` lets an operator declare the real campaign window (submit of the
    first request to completion of the last *intended* request) so idle gaps are
    not silently excluded. When omitted the observed span is used and marked.
    """
    for receipt in receipts:
        if receipt.get("schema") != schema.SCHEMA_ID:
            raise AggregateError(f"unvalidated receipt {receipt.get('evidence_id')!r}: run schema.validate_receipt first")

    duplicates = find_duplicates(receipts)
    dropped = _duplicate_indices(receipts)
    kept = [r for index, r in enumerate(receipts) if index not in dropped]

    buckets: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for receipt in kept:
        buckets.setdefault(schema.bucket_key(receipt), []).append(receipt)

    rows: list[dict[str, Any]] = []
    for key in sorted(buckets, key=lambda item: tuple("" if x is None else str(x) for x in item)):
        members = buckets[key]
        summary = _bucket_samples(members, purposes=throughput_purposes, card_count_hint=None)
        summary["description"] = schema.describe_key(key)
        summary["sample_gate"] = {
            "min_samples": min_samples,
            "min_p95_samples": min_p95_samples,
            "enough_samples": summary["latency_s"]["n"] >= min_samples,
            "enough_for_p95": summary["latency_s"]["n"] >= min_p95_samples,
        }
        if window_s is not None:
            summary["throughput"]["declared_window_s"] = window_s
            counted = summary["counts"]["counted_for_throughput"]
            cards = summary["throughput"]["card_count"]
            if counted and cards:
                summary["throughput"]["qualified_per_hour"] = counted / (window_s / 3600.0)
                summary["throughput"]["qualified_per_card_hour"] = counted / ((window_s / 3600.0) * cards)
        rows.append(summary)

    allowed, blocked = [], []
    for row in rows:
        throughput = row["throughput"]
        reason = None
        if row["counts"]["counted_for_throughput"] == 0:
            reason = "no completed qualified throughput samples"
        elif row["warm_state"] == schema.WARM_STATE_COLD:
            reason = "cold run is diagnostic; warm up and rerun as warm_uncached/warm_ref_hit"
        elif not row["warm_state_known"]:
            reason = (
                "warm_state_ambiguous: legacy 'cached' does not record reference-cache state; "
                "rerun with warm_uncached or warm_ref_hit"
            )
        elif not throughput["concurrency_demonstrated"]:
            # A serialized "concurrency" run invalidates the cell regardless of
            # how many samples it has; say so before mentioning sample counts.
            reason = throughput["note"] or "concurrency not demonstrated"
        elif row["inconsistent_fields"]:
            reason = f"inconsistent configuration within bucket: {row['inconsistent_fields']}"
        elif not row["sample_gate"]["enough_samples"]:
            reason = f"insufficient_samples: {row['latency_s']['n']} < {min_samples}"
        row["blocked_reason"] = reason
        (blocked if reason else allowed).append(row)

    return {
        "schema": "h3.video_variant.aggregate/v1",
        "receipt_count": len(receipts),
        "counted_receipt_count": len(kept),
        "duplicates": duplicates,
        "buckets": rows,
        "reportable_buckets": allowed,
        "blocked_buckets": blocked,
        "warnings": _warnings(rows, duplicates, throughput_purposes),
        "window_scope": "declared" if window_s is not None else "derived_from_observed_span",
        "notes": [
            "Cold and cached buckets are separate; do not average them.",
            "Only completed and qualified throughput-purpose requests count as served work.",
            "Concurrency is claimed only when measured start/finish overlap reaches the requested degree.",
            "p95 is withheld below the configured sample floor rather than guessed.",
        ],
    }


def _warnings(
    rows: Sequence[Mapping[str, Any]],
    duplicates: Mapping[str, Sequence[Any]],
    throughput_purposes: Sequence[str],
) -> list[str]:
    warnings: list[str] = []
    if duplicates["duplicate_evidence"]:
        warnings.append(f"{len(duplicates['duplicate_evidence'])} duplicated evidence_id groups were dropped")
    if duplicates["repeated_post"]:
        warnings.append(
            f"{len(duplicates['repeated_post'])} repeated POST (shared request_id) groups counted once"
        )
    if duplicates["identical_rows"]:
        warnings.append(f"{len(duplicates['identical_rows'])} byte-identical receipt groups counted once")
    non_live = sorted(
        {
            f"{row['description']['variant']}({row['evidence_class']})"
            for row in rows
            if not row["provenance_eligible"]
        }
    )
    if non_live:
        warnings.append(
            "non-live evidence present "
            f"({non_live}); descriptive only, ineligible for PASS and live comparison"
        )
    legacy = sorted(
        {
            row["description"]["variant"]
            for row in rows
            if row["description"]["warm_state"] == schema.WARM_STATE_LEGACY_CACHED
        }
    )
    if legacy:
        warnings.append(
            f"legacy warm_state='cached' receipts present for {legacy}; ambiguous reference-cache state, "
            "excluded from comparisons and gates"
        )
    for row in rows:
        if row["counts"]["failed"]:
            warnings.append(
                f"{row['description']['variant']} {row['description']['resolution']} "
                f"C={row['description']['concurrency']} {row['description']['warm_state']}: "
                f"{row['counts']['failed']} failed request(s) excluded"
            )
        if row["description"]["purpose"] not in throughput_purposes and row["counts"]["qualified"]:
            warnings.append(
                f"{row['description']['variant']} {row['description']['purpose']}: qualified but not counted "
                f"for throughput (purposes={list(throughput_purposes)})"
            )
    return warnings


# --------------------------------------------------------------------------- #
# Pairing helpers for gates
# --------------------------------------------------------------------------- #
def index_buckets(result: Mapping[str, Any]) -> dict[tuple[Any, ...], Mapping[str, Any]]:
    index: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for row in result["buckets"]:
        description = row["description"]
        key = (
            description["card_model"],
            description["variant"],
            description["resolution"],
            description["requested_seconds"],
            description["concurrency"],
            description["warm_state"],
            description["purpose"],
        )
        index[key] = row
    return index


def pair_rows(
    result: Mapping[str, Any],
    *,
    baseline_variant: str,
    candidate_variant: str,
    resolution: str,
    requested_seconds: float,
    concurrency: int,
    card_model: str | None = None,
    purpose: str = "throughput",
    warm_state: str = schema.WARM_STATE_WARM_REF_HIT,
) -> dict[str, Any]:
    """Return the baseline/candidate bucket pair for one identical comparison cell.

    ``warm_state`` must be one of the explicit states (``warm_uncached`` or
    ``warm_ref_hit``). Legacy ``cached`` receipts are refused: their
    reference-cache identity is unknown, so pairing them would confound the
    comparison.
    """
    if not schema.warm_state_known(warm_state):
        raise AggregateError(
            f"pairing requires an explicit warm state (warm_uncached or warm_ref_hit), got {warm_state!r}"
        )
    index = index_buckets(result)
    matches: list[tuple[tuple[Any, ...], Mapping[str, Any], Mapping[str, Any]]] = []
    for key, row in index.items():
        card, variant, res, seconds, conc, warm, row_purpose = key
        if (
            variant == baseline_variant
            and res == resolution
            and float(seconds) == float(requested_seconds)
            and conc == concurrency
            and row_purpose == purpose
            and warm == warm_state
            and (card_model is None or card == card_model)
        ):
            candidate_key = (card, candidate_variant, res, float(seconds), conc, warm_state, purpose)
            if candidate_key in index:
                matches.append((key, row, index[candidate_key]))
    if not matches:
        raise AggregateError(
            "no paired baseline/candidate bucket for "
            f"{baseline_variant!r} vs {candidate_variant!r} at {resolution}/{requested_seconds}s/C={concurrency}"
        )
    if len(matches) > 1 and card_model is None:
        cards = sorted({match[0][0] for match in matches})
        raise AggregateError(f"ambiguous card models {cards}; pass card_model explicitly")
    _, baseline, candidate = matches[0]
    for label, row in (("baseline", baseline), ("candidate", candidate)):
        if not row.get("provenance_eligible"):
            raise AggregateError(
                f"{label} bucket evidence_class={row.get('evidence_class')!r} is not live; "
                "synthetic/replay/unknown receipts cannot back a live comparison or a PASS"
            )
    return {"baseline": baseline, "candidate": candidate, "card_model": matches[0][0][0]}


def format_table(result: Mapping[str, Any]) -> str:
    """Human-readable fixed-width table of reportable buckets."""
    header = (
        f"{'card':<8} {'variant':<28} {'res':<6} {'sec':>4} {'C':>2} {'state':<13} {'prov':<9} "
        f"{'n':>3} {'p50':>7} {'p95':>7} {'q/hr':>8} {'q/card-h':>9} {'overlap':>7}"
    )
    lines = [header, "-" * len(header)]
    for row in result["reportable_buckets"]:
        description = row["description"]
        throughput = row["throughput"]
        p50 = row["latency_s"]["p50"]
        p95 = row["latency_s"]["p95"]
        lines.append(
            f"{description['card_model']:<8} {description['variant']:<28} {description['resolution']:<6} "
            f"{description['requested_seconds']:>4g} {description['concurrency']:>2} "
            f"{description['warm_state']:<13} {row['evidence_class']:<9} {row['latency_s']['n']:>3} "
            f"{f'{p50:.2f}' if p50 is not None else 'n/a':>7} "
            f"{f'{p95:.2f}' if p95 is not None else 'n/a':>7} "
            f"{_fmt(throughput['qualified_per_hour']):>8} {_fmt(throughput['qualified_per_card_hour']):>9} "
            f"{throughput['observed_max_overlap']:>7}"
        )
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"