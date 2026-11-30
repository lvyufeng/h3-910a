"""Bounded run-matrix planner.

This module is a *planner*, not a launcher. It turns an experiment matrix
(variants x resolution x requested seconds x same-card concurrency x thermal
state) into an explicit, budgeted run list that an operator can execute against
real hosts.

Hard rules encoded here:

* nothing is executed — there is no ``subprocess``/``socket`` import anywhere in
  this package, and the plan carries ``"executes": false``;
* the plan is refused if it exceeds a declared budget (runs, card-hours, wall
  hours), so a matrix cannot silently expand;
* cold runs are bounded: one cold sample per variant/card cell, because cold
  starts are diagnostic and expensive, never steady-state throughput;
* throughput cells are only planned for cached state; cold cells are labelled
  diagnostic and excluded by the aggregator anyway;
* the plan never names a concrete host or downloads weights; the operator binds
  ``host_alias``/``card_count`` at execution time.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Sequence

RESOLUTIONS = ("480p", "768p")
SECONDS = (5.0, 10.0)
CONCURRENCY = (1, 2, 4)
# Explicit engine/reference-cache states. Legacy "cached" is deliberately not a
# plan state: it cannot distinguish a warm run with no reference-cache reuse from
# a repeat run with reference-cache hits, and that distinction is the point.
WARM_STATE_COLD = "cold"
WARM_STATE_WARM_UNCACHED = "warm_uncached"
WARM_STATE_WARM_REF_HIT = "warm_ref_hit"
WARM_STATES = (WARM_STATE_COLD, WARM_STATE_WARM_UNCACHED, WARM_STATE_WARM_REF_HIT)


class PlanError(ValueError):
    """Raised for malformed matrices or unsupported cells."""


class PlanBudgetError(PlanError):
    """Raised when a matrix exceeds the declared run/card-hour budget."""


# --------------------------------------------------------------------------- #
# Estimation
# --------------------------------------------------------------------------- #
def estimate_duration_s(
    *,
    resolution: str,
    requested_seconds: float,
    concurrency: int,
    estimates: Mapping[str, Any],
) -> float:
    """Estimate one request's wall duration from operator-supplied anchors.

    ``estimates`` shape::

        {"card_count": 8,
         "per_request_s": {"480p": {"5": 20.0, "10": 35.0},
                            "768p": {"5": 60.0, "10": 110.0}},
         "concurrency_efficiency": {"1": 1.0, "2": 1.7, "4": 2.8}}

    ``concurrency_efficiency`` is aggregate served work per unit time relative to
    concurrency 1; per-request latency at concurrency C therefore scales by
    ``C / efficiency``. Values must be supplied explicitly — the planner will not
    invent a speedup.
    """
    c = int(concurrency)
    if c not in CONCURRENCY:
        raise PlanError(f"unsupported concurrency {c}; expected one of {CONCURRENCY}")
    # Operator anchors use the compact form ("5"), not the float repr ("5.0").
    seconds_key = f"{float(requested_seconds):g}"
    per_request = estimates.get("per_request_s", {}).get(resolution, {}).get(seconds_key)
    if per_request is None:
        raise PlanError(
            f"missing per_request_s estimate for {resolution}/{requested_seconds}s; "
            "provide the operator-measured anchor instead of guessing"
        )
    efficiency = estimates.get("concurrency_efficiency", {}).get(str(c), 1.0)
    if efficiency <= 0:
        raise PlanError(f"concurrency_efficiency for C={c} must be > 0")
    latency = float(per_request) * (c / float(efficiency))
    # Per-card throughput is aggregate: C requests per latency window.
    return float(latency)


def estimate_card_seconds(
    *,
    resolution: str,
    requested_seconds: float,
    concurrency: int,
    samples: int,
    estimates: Mapping[str, Any],
) -> float:
    per_sample = estimate_duration_s(
        resolution=resolution,
        requested_seconds=float(requested_seconds),
        concurrency=concurrency,
        estimates=estimates,
    )
    card_count = int(estimates.get("card_count", 1))
    if card_count < 1:
        raise PlanError("estimates.card_count must be >= 1")
    return per_sample * int(samples) * card_count


# --------------------------------------------------------------------------- #
# Matrix expansion
# --------------------------------------------------------------------------- #
def build_plan(
    *,
    variants: Sequence[str],
    cards: Sequence[str],
    budget: Mapping[str, Any],
    estimates: Mapping[str, Any],
    resolutions: Sequence[str] = RESOLUTIONS,
    seconds: Sequence[float] = SECONDS,
    concurrency: Sequence[int] = CONCURRENCY,
    warm_states: Sequence[str] = WARM_STATES,
    samples_per_cell: int = 5,
    min_samples_for_p95: int = 40,
) -> dict[str, Any]:
    """Expand and bound a comparison matrix.

    Returns a JSON-serialisable plan with one entry per request. ``samples_per_cell``
    is applied to cached cells; cold cells are capped at one sample per
    (variant, card, resolution, seconds, concurrency) tuple.
    """
    if not variants:
        raise PlanError("at least one variant is required")
    if not cards:
        raise PlanError("at least one card model is required")
    for state in warm_states:
        if state == "cached":
            raise PlanError(
                "legacy warm state 'cached' is ambiguous (unknown reference-cache state); "
                "plan warm_uncached and warm_ref_hit separately"
            )
        if state not in WARM_STATES:
            raise PlanError(f"unsupported warm state {state!r}")
    if samples_per_cell < 1:
        raise PlanError("samples_per_cell must be >= 1")
    for value in resolutions:
        if value not in RESOLUTIONS:
            raise PlanError(f"unsupported resolution {value!r}")
    for value in seconds:
        if float(value) not in SECONDS:
            raise PlanError(f"unsupported requested_seconds {value!r}")
    for value in concurrency:
        if int(value) not in CONCURRENCY:
            raise PlanError(f"unsupported concurrency {value!r}")

    max_runs = int(budget.get("max_runs", 0) or 0)
    max_card_hours = float(budget.get("max_card_hours", 0.0) or 0.0)
    max_wall_hours = float(budget.get("max_wall_hours", 0.0) or 0.0)
    if max_runs <= 0:
        raise PlanBudgetError("budget.max_runs must be a positive integer")
    if max_card_hours <= 0:
        raise PlanBudgetError("budget.max_card_hours must be positive")
    card_count = int(estimates.get("card_count", 1))

    runs: list[dict[str, Any]] = []
    for card in cards:
        for variant in variants:
            for resolution in resolutions:
                for requested_seconds in seconds:
                    for degree in concurrency:
                        for state in warm_states:
                            samples = 1 if state == "cold" else int(samples_per_cell)
                            if state == "cold" and degree != 1:
                                # Cold is an engine-level diagnostic; repeating it
                                # per concurrency degree multiplies cost for no
                                # extra information.
                                continue
                            for sample in range(samples):
                                runs.append(
                                    {
                                        "run_id": f"{variant}:{card}:{resolution}:{requested_seconds:g}s:C{degree}:{state}:{sample:02d}",
                                        "variant": variant,
                                        "card_model": card,
                                        "resolution": resolution,
                                        "requested_seconds": float(requested_seconds),
                                        "concurrency": int(degree),
                                        "warm_state": state,
                                        "purpose": "repeatability" if sample else "throughput",
                                        "estimated_duration_s": estimate_duration_s(
                                            resolution=resolution,
                                            requested_seconds=float(requested_seconds),
                                            concurrency=int(degree),
                                            estimates=estimates,
                                        ),
                                    }
                                )

    total_card_seconds = float(sum(run["estimated_duration_s"] for run in runs)) * card_count
    card_hours = total_card_seconds / 3600.0
    wall_hours_lower_bound = card_hours / card_count if card_count else None
    if len(runs) > max_runs:
        raise PlanBudgetError(f"matrix expands to {len(runs)} runs > budget.max_runs {max_runs}")
    if card_hours > max_card_hours:
        raise PlanBudgetError(
            f"estimated {card_hours:.2f} card-hours > budget.max_card_hours {max_card_hours:.2f}"
        )
    if wall_hours_lower_bound is not None and wall_hours_lower_bound > max_wall_hours:
        raise PlanBudgetError(
            f"estimated wall lower bound {wall_hours_lower_bound:.2f}h > budget.max_wall_hours {max_wall_hours:.2f}"
        )

    per_cell: dict[str, int] = {}
    for run in runs:
        cell = f"{run['variant']}|{run['card_model']}|{run['resolution']}|{run['requested_seconds']:g}s|C{run['concurrency']}|{run['warm_state']}"
        per_cell[cell] = per_cell.get(cell, 0) + 1

    return {
        "schema": "h3.video_variant.plan/v1",
        "executes": False,
        "operator_required": True,
        "safety": {
            "network_access": False,
            "host_lease_required": True,
            "cold_runs_capped": "1 per variant/card/resolution/seconds at concurrency 1",
            "never_counts_queued_work": True,
            "rejects_repeated_post": True,
            "forbidden_actions": [
                "auto-claim a host",
                "download model weights",
                "upload or relay media",
                "write GitHub state",
            ],
        },
        "budget": {
            "max_runs": max_runs,
            "max_card_hours": max_card_hours,
            "max_wall_hours": max_wall_hours,
            "estimated_runs": len(runs),
            "estimated_card_hours": card_hours,
            "estimated_wall_hours_lower_bound": wall_hours_lower_bound,
        },
        "estimates": dict(estimates),
        "sampling": {
            "samples_per_warm_cell": int(samples_per_cell),
            "min_samples_for_p95": int(min_samples_for_p95),
            "cold_rule": "warmup/diagnostic only; one sample per cell at C=1; excluded from throughput",
            "warm_state_semantics": {
                "warm_uncached": "warm engine, no reference-cache reuse",
                "warm_ref_hit": "warm engine, reference-cache hits (repeat-input regime)",
                "cached_legacy": "rejected: cannot distinguish the two warm regimes",
            },
        },
        "cells": per_cell,
        "runs": runs,
        "acceptance_template": {
            "throughput": {"min_qualified_per_card_hour": None, "max_p95_latency_s": None},
            "speedup": {"metric": "latency_s.p50", "min_speedup": None},
            "quality": {
                "metric": None,
                "direction": "higher_better",
                "tolerance": None,
                "min_items": 20,
                "items": [],
            },
            "note": "Fill the null bounds and gate items before running; do not move them afterwards.",
        },
        "receipt_requirements": [
            "schema=h3.video_variant.receipt/v1",
            "unique evidence_id per POST and unique request_id per served request",
            "provenance.source=live for any receipt used in a PASS/comparison; synthetic/replay/unknown are descriptive only",
            "live receipts require runtime.host_source, runtime.lease_id, device_residency.mode=fully_resident, "
            "no_cpu_offload.verified=true with evidence_sha256, and provenance.attestation_sha256",
            "attempt.index/kind/logical_id/retry_of_evidence_id record retries and duplicate POSTs",
            "queue_wait_s/latency_s/wall_s consistent with submitted/started/finished timestamps",
            "media hashes and counts only (no payloads)",
            "outcome.qualification.failures explains every unqualified completed request",
        ],
    }


def to_markdown(plan: Mapping[str, Any], *, max_rows: int = 40) -> str:
    """Render the plan as a reviewable Markdown summary."""
    lines = [
        f"# Run plan ({plan['schema']})",
        "",
        f"- executes: **{plan['executes']}** (operator binds hosts; this tool never launches)",
        f"- estimated runs: {plan['budget']['estimated_runs']}",
        f"- estimated card-hours: {plan['budget']['estimated_card_hours']:.2f}",
        f"- estimated wall lower bound: {plan['budget']['estimated_wall_hours_lower_bound']}",
        f"- cold rule: {plan['sampling']['cold_rule']}",
        "- warm states: " + ", ".join(sorted(plan["sampling"]["warm_state_semantics"])),
        "",
        "| run_id | estimated s |",
        "|---|---:|",
    ]
    for run in plan["runs"][:max_rows]:
        lines.append(f"| {run['run_id']} | {run['estimated_duration_s']:.1f} |")
    if len(plan["runs"]) > max_rows:
        lines.append(f"| … {len(plan['runs']) - max_rows} more | |")
    lines.extend(["", "## Safety", ""])
    for key, value in plan["safety"].items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines) + "\n"