"""Pre-registered gates for variant throughput and quality decisions.

A gate is intentionally boring: it takes already-measured numbers and returns one
of four verdicts with machine-readable reasons.

``PASS``                  every required condition was met on sufficient samples.
``FAIL``                  enough evidence, and the measured value missed a bound.
``INSUFFICIENT_EVIDENCE`` not enough samples, p95 withheld, or a required
                          measurement is absent. This is *not* a pass.
``CONFOUNDED``            the comparison itself is invalid: different fixed
                          inputs, different precision/card, or a serialized
                          "concurrency" bucket.

Nothing here re-derives timings; it consumes :mod:`aggregate` output so the
throughput rules (qualified-only counting, overlap-proven concurrency) are
enforced once, in one place.
"""

from __future__ import annotations

import math
import random
from typing import Any, Iterable, Mapping, Sequence

from . import aggregate, schema

PASS = "PASS"
FAIL = "FAIL"
INSUFFICIENT = "INSUFFICIENT_EVIDENCE"
CONFOUNDED = "CONFOUNDED"
INELIGIBLE = "INELIGIBLE"  # non-live provenance: synthetic/replay/unknown evidence


class GateSpecError(ValueError):
    """Raised when a gate specification is malformed."""


# --------------------------------------------------------------------------- #
# Quality comparisons (paired, fixed input)
# --------------------------------------------------------------------------- #
def _bootstrap_mean_ci(
    values: Sequence[float],
    *,
    seed: int = 0,
    iterations: int = 2000,
    confidence: float = 0.95,
) -> tuple[float | None, float | None]:
    """Deterministic percentile bootstrap CI for a mean (stdlib only)."""
    if len(values) < 2:
        return (None, None)
    rng = random.Random(seed)
    means = []
    for _ in range(iterations):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    lower = max(0, int((1.0 - confidence) / 2.0 * len(means)) - 1)
    upper = min(len(means) - 1, int((1.0 + confidence) / 2.0 * len(means)))
    return means[lower], means[upper]


def _sign_test_two_sided(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test p-value for wins vs losses."""
    trials = wins + losses
    if trials == 0:
        return 1.0
    observed = min(wins, losses)
    tail = sum(math.comb(trials, k) for k in range(0, observed + 1)) / (2**trials)
    return min(1.0, 2.0 * tail)


QUALITY_MIN_ITEMS = 2


def _finite_spec_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GateSpecError(f"{name} must be a finite number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise GateSpecError(f"{name} must be finite, got {number!r}")
    return number


def quality_gate(
    paired: Sequence[Mapping[str, Any]],
    *,
    metric: str,
    direction: str,
    tolerance: float,
    min_items: int = QUALITY_MIN_ITEMS,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Non-inferiority gate for a candidate against a baseline on paired items.

    Decision rule (three-way, so a straddling confidence interval can never be
    reported as a pass):

    * ``PASS`` — 95 % bootstrap CI lower bound is at or above ``-tolerance``
      (candidate is non-inferior within the pre-registered margin);
    * ``FAIL`` — CI upper bound is *below* ``-tolerance`` (clearly worse);
    * ``INSUFFICIENT_EVIDENCE`` — the CI crosses the margin, or there are fewer
      than ``max(min_items, 2)`` finite pairs. A gate can never pass without an
      actual confidence interval.

    ``paired`` items carry ``{"metric": {"baseline": x, "candidate": y}}`` for
    the same fixed input. Non-finite values are excluded and counted as
    ``invalid_pairs`` rather than silently poisoning the statistics.
    """
    if direction not in ("higher_better", "lower_better"):
        raise GateSpecError(f"direction must be higher_better/lower_better, got {direction!r}")
    tolerance = _finite_spec_number(tolerance, "tolerance")
    if tolerance < 0:
        raise GateSpecError("tolerance must be >= 0")
    alpha = _finite_spec_number(alpha, "alpha")
    if not 0.0 < alpha < 1.0:
        raise GateSpecError(f"alpha must be in (0, 1), got {alpha}")
    if isinstance(min_items, bool) or not isinstance(min_items, int):
        raise GateSpecError("min_items must be an integer")
    effective_min = max(QUALITY_MIN_ITEMS, int(min_items))

    pairs: list[tuple[float, float]] = []
    missing = 0
    invalid = 0
    for item in paired:
        entry = item.get(metric)
        if entry is None:
            missing += 1
            continue
        try:
            baseline = float(entry["baseline"])
            candidate = float(entry["candidate"])
        except (KeyError, TypeError, ValueError):
            invalid += 1
            continue
        if not (math.isfinite(baseline) and math.isfinite(candidate)):
            invalid += 1
            continue
        pairs.append((baseline, candidate))

    base_result: dict[str, Any] = {
        "gate": "quality",
        "metric": metric,
        "direction": direction,
        "n": len(pairs),
        "missing_items": missing,
        "invalid_pairs": invalid,
        "effective_min_items": effective_min,
        "tolerance": tolerance,
    }
    if len(pairs) < effective_min:
        return {
            **base_result,
            "verdict": INSUFFICIENT,
            "reason": (
                f"insufficient_items: {len(pairs)} finite pairs < {effective_min}"
                + (f" ({invalid} non-finite/invalid pairs excluded)" if invalid else "")
            ),
            "ci95": [None, None],
            "decision": "undetermined",
        }

    diffs = []
    for baseline, candidate in pairs:
        # Positive diff means the candidate is better under the requested direction.
        diffs.append((candidate - baseline) if direction == "higher_better" else (baseline - candidate))
    mean_diff = sum(diffs) / len(diffs)
    worse = sum(1 for diff in diffs if diff < 0)
    better = sum(1 for diff in diffs if diff > 0)
    tied = len(diffs) - worse - better
    p_value = _sign_test_two_sided(better, worse)
    ci_low, ci_high = _bootstrap_mean_ci(diffs, seed=seed, iterations=2000)
    if ci_low is None or ci_high is None:
        return {
            **base_result,
            "verdict": INSUFFICIENT,
            "reason": "ci_unavailable: bootstrap interval could not be computed",
            "ci95": [None, None],
            "decision": "undetermined",
        }

    margin = -tolerance
    reasons: list[str] = []
    if ci_low >= margin:
        verdict, decision = PASS, "noninferior"
    elif ci_high < margin:
        verdict, decision = FAIL, "inferior"
        reasons.append(
            f"regression CI upper bound {ci_high:.6g} is below tolerance margin {margin:.6g}"
        )
    else:
        verdict, decision = INSUFFICIENT, "undecided"
        reasons.append(
            f"CI95 [{ci_low:.6g}, {ci_high:.6g}] crosses tolerance margin {margin:.6g}; "
            "collect more fixed-input items before deciding"
        )
    if tied == len(diffs):
        reasons.append("all pairs tied; no discriminative signal")

    return {
        **base_result,
        "verdict": verdict,
        "decision": decision,
        "mean_diff_favouring_candidate": mean_diff,
        "ci95": [ci_low, ci_high],
        "margin": margin,
        "better": better,
        "worse": worse,
        "tied": tied,
        "sign_test_p": p_value,
        "alpha": alpha,
        "reasons": reasons,
    }


def input_identity_check(receipts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every comparable cell must use one fixed input identity across arms.

    Two variants are only comparable when prompt/images/seed and the workload
    shape are identical *between the arms*. The check therefore groups by
    everything except the variant: card, resolution, requested seconds,
    concurrency, thermal state and purpose. A mismatch makes the comparison
    *confounded*, not merely noisy.
    """
    cells: dict[tuple[Any, ...], dict[str, set[Any]]] = {}
    for receipt in receipts:
        key = schema.bucket_key(receipt)[:1] + schema.bucket_key(receipt)[2:]
        cell = cells.setdefault(key, {"inputs": set(), "workloads": set(), "variants": set()})
        cell["inputs"].add(schema.input_identity(receipt))
        # Step count is deliberately excluded: it is the *variable* under test
        # (49 evaluations vs an 8-step distilled arm). Shape and duration must
        # match; the per-bucket consistency check owns step/precision mixing.
        workload = receipt["workload"]
        cell["workloads"].add(
            (
                int(workload["resolution"]["width"]),
                int(workload["resolution"]["height"]),
                float(workload["requested_seconds"]),
                int(workload["frames"]),
            )
        )
        cell["variants"].add(receipt["variant"]["id"])
    problems = []
    for key, cell in cells.items():
        card, rest = key[0], key[1:]
        description = {
            "card_model": card,
            "resolution": rest[0],
            "requested_seconds": rest[1],
            "concurrency": rest[2],
            "warm_state": rest[3],
            "purpose": rest[4],
            "variants": sorted(cell["variants"]),
        }
        if len(cell["inputs"]) > 1:
            problems.append(
                {
                    "cell": description,
                    "kind": "input_mismatch",
                    "distinct_identities": len(cell["inputs"]),
                }
            )
        if len(cell["workloads"]) > 1:
            problems.append(
                {
                    "cell": description,
                    "kind": "workload_mismatch",
                    "distinct_workloads": len(cell["workloads"]),
                }
            )
    return {"consistent": not problems, "problems": problems}


# --------------------------------------------------------------------------- #
# Throughput / latency / speedup gates
# --------------------------------------------------------------------------- #
def provenance_verdict(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return an INELIGIBLE verdict when a bucket is not backed by live evidence."""
    if row.get("provenance_eligible", False):
        return None
    evidence_class = row.get("evidence_class", "unknown")
    return {
        "gate": "provenance",
        "gate_row": row.get("description"),
        "verdict": INELIGIBLE,
        "evidence_class": evidence_class,
        "reason": (
            f"non-live evidence (evidence_class={evidence_class!r}): synthetic/replay/unknown receipts "
            "cannot support a PASS or a live comparison"
        ),
    }


def _blocked_reason(row: Mapping[str, Any]) -> str | None:
    if row.get("blocked_reason"):
        return row["blocked_reason"]
    if not row.get("warm_state_known", True):
        return (
            "warm_state_ambiguous: legacy 'cached' does not record reference-cache state; "
            "rerun with warm_uncached or warm_ref_hit"
        )
    if not row.get("comparison_eligible", True):
        return "cold/diagnostic bucket is not comparison eligible"
    counts = row["counts"]
    if counts["counted_for_throughput"] == 0:
        return "no completed qualified throughput samples"
    if not row["sample_gate"]["enough_samples"]:
        return f"insufficient_samples: {row['latency_s']['n']}"
    if row["inconsistent_fields"]:
        return f"inconsistent configuration within bucket: {row['inconsistent_fields']}"
    if not row["throughput"]["concurrency_demonstrated"]:
        return row["throughput"]["note"] or "concurrency not demonstrated"
    return None


def throughput_gate(
    row: Mapping[str, Any],
    *,
    min_qualified_per_card_hour: float,
    max_p95_latency_s: float | None = None,
    min_samples: int = aggregate.DEFAULT_MIN_SAMPLES,
) -> dict[str, Any]:
    """Gate one aggregated bucket on qualified throughput and (optionally) p95."""
    provenance = provenance_verdict(row)
    if provenance is not None:
        return provenance
    blocked = _blocked_reason(row)
    throughput = row["throughput"]
    qualified_rate = throughput["qualified_per_card_hour"]
    if blocked:
        return {
            "gate": "throughput",
            "gate_row": row["description"],
            "verdict": INSUFFICIENT,
            "reason": blocked,
            "qualified_per_card_hour": qualified_rate,
        }
    if row["latency_s"]["n"] < min_samples:
        return {
            "gate": "throughput",
            "gate_row": row["description"],
            "verdict": INSUFFICIENT,
            "reason": f"insufficient_samples: {row['latency_s']['n']} < {min_samples}",
            "qualified_per_card_hour": qualified_rate,
        }
    if qualified_rate is None or not math.isfinite(float(qualified_rate)):
        return {
            "gate": "throughput",
            "gate_row": row["description"],
            "verdict": INSUFFICIENT,
            "reason": "throughput unavailable (zero or undeclared window)",
            "qualified_per_card_hour": qualified_rate,
        }
    reasons: list[str] = []
    if float(qualified_rate) < min_qualified_per_card_hour:
        reasons.append(
            f"qualified_per_card_hour {float(qualified_rate):.3f} < bound {min_qualified_per_card_hour:.3f}"
        )
    p95 = row["latency_s"]["p95"]
    if max_p95_latency_s is not None:
        if not row["latency_s"]["p95_available"]:
            return {
                "gate": "throughput",
                "gate_row": row["description"],
                "verdict": INSUFFICIENT,
                "reason": row["latency_s"].get("p95_reason", "p95 unavailable"),
                "qualified_per_card_hour": qualified_rate,
            }
        if p95 is not None and p95 > max_p95_latency_s:
            reasons.append(f"p95 latency {p95:.3f}s > bound {max_p95_latency_s:.3f}s")
    return {
        "gate": "throughput",
        "gate_row": row["description"],
        "verdict": PASS if not reasons else FAIL,
        "qualified_per_card_hour": float(qualified_rate),
        "p95_latency_s": p95,
        "reasons": reasons,
    }


def concurrency_gate(row: Mapping[str, Any]) -> dict[str, Any]:
    """Require that a claimed concurrency degree really overlapped on the card."""
    provenance = provenance_verdict(row)
    if provenance is not None:
        return provenance
    throughput = row["throughput"]
    requested = int(throughput["requested_concurrency"])
    observed = int(throughput["observed_max_overlap"])
    if requested <= 1:
        return {
            "gate": "concurrency",
            "gate_row": row["description"],
            "verdict": PASS if observed <= 1 else CONFOUNDED,
            "requested": requested,
            "observed_max_overlap": observed,
            "reason": None if observed <= 1 else f"unexpected overlap {observed} at concurrency 1",
        }
    if observed >= requested:
        return {
            "gate": "concurrency",
            "gate_row": row["description"],
            "verdict": PASS,
            "requested": requested,
            "observed_max_overlap": observed,
        }
    return {
        "gate": "concurrency",
        "gate_row": row["description"],
        "verdict": INSUFFICIENT,
        "requested": requested,
        "observed_max_overlap": observed,
        "reason": (
            f"observed overlap {observed} < requested {requested}: requests were queued, not concurrent; "
            "do not report concurrency-scaled throughput"
        ),
    }


def speedup_gate(
    paired: Mapping[str, Any],
    *,
    metric: str = "latency_s.p50",
    min_speedup: float,
) -> dict[str, Any]:
    """Compare baseline and candidate for one identical cached cell."""
    baseline = paired["baseline"]
    candidate = paired["candidate"]
    for label, row in (("baseline", baseline), ("candidate", candidate)):
        provenance = provenance_verdict(row)
        if provenance is not None:
            provenance["gate"] = "speedup"
            provenance["reason"] = f"{label}: {provenance['reason']}"
            return provenance
    confound = _same_cell_confound(baseline, candidate)
    if confound:
        return {"gate": "speedup", "verdict": CONFOUNDED, "reason": confound}
    if _blocked_reason(baseline) or _blocked_reason(candidate):
        return {
            "gate": "speedup",
            "verdict": INSUFFICIENT,
            "reason": f"baseline: {_blocked_reason(baseline)}; candidate: {_blocked_reason(candidate)}",
        }
    base_value = _metric_value(baseline, metric)
    cand_value = _metric_value(candidate, metric)
    if base_value is None or cand_value is None:
        return {
            "gate": "speedup",
            "verdict": INSUFFICIENT,
            "reason": f"{metric} unavailable on one side",
        }
    if cand_value <= 0:
        return {"gate": "speedup", "verdict": CONFOUNDED, "reason": "candidate metric is non-positive"}
    speedup = base_value / cand_value
    return {
        "gate": "speedup",
        "gate_row": baseline["description"],
        "metric": metric,
        "baseline": base_value,
        "candidate": cand_value,
        "speedup": speedup,
        "min_speedup": min_speedup,
        "verdict": PASS if speedup >= min_speedup else FAIL,
        "reasons": [] if speedup >= min_speedup else [f"speedup {speedup:.3f} < bound {min_speedup:.3f}"],
    }


def _metric_value(row: Mapping[str, Any], metric: str) -> float | None:
    scope, _, name = metric.partition(".")
    if scope == "throughput" and name:
        value = row["throughput"].get(name)
    elif scope in ("latency_s", "service_s", "queue_wait_s"):
        value = row[scope].get(name)
    else:
        raise GateSpecError(f"unsupported metric {metric!r}; use latency_s.p50, service_s.mean, throughput.qualified_per_hour ...")
    return None if value is None else float(value)


def _same_cell_confound(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> str | None:
    left, right = baseline["description"], candidate["description"]
    for field in ("card_model", "resolution", "requested_seconds", "concurrency", "warm_state", "purpose"):
        if left[field] != right[field]:
            return f"cell mismatch on {field}: {left[field]!r} vs {right[field]!r}"
    if left["variant"] == right["variant"]:
        return "baseline and candidate are the same variant"
    return None


# --------------------------------------------------------------------------- #
# Suite evaluation
# --------------------------------------------------------------------------- #
REQUIRED_SPEC_KEYS = ("baseline_variant", "candidates", "cells")


def evaluate_suite(
    aggregate_result: Mapping[str, Any],
    receipts: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate every declared candidate/cell pair against the pre-registered spec.

    ``spec`` shape::

        {
          "baseline_variant": "minimax-h3-original",
          "candidates": ["minimax-h3-turbo-fl2va-8-v12", ...],
          "cells": [{"resolution": "768p", "requested_seconds": 5, "concurrency": 1}],
          "throughput": {"min_qualified_per_card_hour": 0.0,
                          "max_p95_latency_s": null},
          "speedup": {"metric": "latency_s.p50", "min_speedup": 1.0},
          "quality": {"metric": "vbench_total", "direction": "higher_better",
                       "tolerance": 1.0, "min_items": 20, "items": [...]}
        }
    """
    for key in REQUIRED_SPEC_KEYS:
        if key not in spec:
            raise GateSpecError(f"spec missing required key {key!r}")
    identity = input_identity_check(receipts)
    classes = sorted({schema.evidence_class(receipt) for receipt in receipts})
    provenance = {
        "evidence_classes": classes,
        "receipt_count": len(receipts),
        "live": classes == ["live"],
    }
    results: list[dict[str, Any]] = []
    confounded = not identity["consistent"]

    if not provenance["live"]:
        # Fail closed before any arithmetic: a synthetic/replay/unknown receipt set
        # can never produce a PASS, no matter how complete the quality sheet is.
        ineligible = []
        for candidate in spec["candidates"]:
            for cell in spec["cells"]:
                ineligible.append(
                    {
                        "candidate": candidate,
                        "cell": dict(cell),
                        "verdict": INELIGIBLE,
                        "failing_gates": [
                            {
                                "gate": "provenance",
                                "verdict": INELIGIBLE,
                                "reasons": [
                                    f"evidence classes {classes} are not live; "
                                    "synthetic fixtures/replays cannot back E2E acceptance"
                                ],
                            }
                        ],
                    }
                )
        return {
            "schema": "h3.video_variant.gates/v1",
            "spec": dict(spec),
            "input_identity": identity,
            "provenance": provenance,
            "results": ineligible,
            "promote": False,
            "promotion_blockers": [
                f"{item['candidate']} {item['cell']}: INELIGIBLE (provenance {classes})"
                for item in ineligible
            ],
            "notes": [
                "Provenance gate: only live receipts (claimed host, fully resident, verified no-offload proof) may be compared.",
                "Synthetic fixtures and replays are descriptive only; INELIGIBLE is a hard block, not a sample-size hint.",
            ],
        }

    throughput_spec = dict(spec.get("throughput") or {})
    speedup_spec = dict(spec.get("speedup") or {})
    quality_spec = dict(spec.get("quality") or {})

    for candidate in spec["candidates"]:
        for cell in spec["cells"]:
            try:
                paired = aggregate.pair_rows(
                    aggregate_result,
                    baseline_variant=spec["baseline_variant"],
                    candidate_variant=candidate,
                    resolution=cell["resolution"],
                    requested_seconds=float(cell["requested_seconds"]),
                    concurrency=int(cell.get("concurrency", 1)),
                    card_model=cell.get("card_model"),
                    warm_state=str(cell.get("warm_state", schema.WARM_STATE_WARM_REF_HIT)),
                )
            except aggregate.AggregateError as exc:
                results.append(
                    {
                        "candidate": candidate,
                        "cell": dict(cell),
                        "verdict": INSUFFICIENT,
                        "reason": str(exc),
                    }
                )
                continue
            speed_gate = speedup_gate(
                paired,
                metric=str(speedup_spec.get("metric", "latency_s.p50")),
                min_speedup=float(speedup_spec.get("min_speedup", 1.0)),
            )
            conc_gate = concurrency_gate(paired["candidate"])
            throughput_gate_result = throughput_gate(
                paired["candidate"],
                min_qualified_per_card_hour=float(throughput_spec.get("min_qualified_per_card_hour", 0.0)),
                max_p95_latency_s=(
                    None
                    if throughput_spec.get("max_p95_latency_s") is None
                    else float(throughput_spec["max_p95_latency_s"])
                ),
            )
            gates = [speed_gate, conc_gate, throughput_gate_result]
            if quality_spec:
                gate = quality_gate(
                    list(quality_spec.get("items") or []),
                    metric=str(quality_spec["metric"]),
                    direction=str(quality_spec["direction"]),
                    tolerance=float(quality_spec["tolerance"]),
                    min_items=int(quality_spec.get("min_items", 20)),
                    alpha=float(quality_spec.get("alpha", 0.05)),
                )
                gate["candidate"] = candidate
                gates.append(gate)
            verdicts = [gate["verdict"] for gate in gates]
            if INELIGIBLE in verdicts:
                verdict = INELIGIBLE
            elif confounded or CONFOUNDED in verdicts:
                verdict = CONFOUNDED
            elif FAIL in verdicts:
                verdict = FAIL
            elif INSUFFICIENT in verdicts:
                verdict = INSUFFICIENT
            else:
                verdict = PASS
            failing = [
                {"gate": gate["gate"], "verdict": gate["verdict"], "reasons": gate.get("reasons") or [gate.get("reason")]}
                for gate in gates
                if gate["verdict"] != PASS
            ]
            results.append(
                {
                    "candidate": candidate,
                    "cell": dict(cell),
                    "card_model": paired["card_model"],
                    "verdict": verdict,
                    "failing_gates": failing,
                    "gates": gates,
                }
            )
    promote = bool(results) and all(result["verdict"] == PASS for result in results)
    return {
        "schema": "h3.video_variant.gates/v1",
        "spec": dict(spec),
        "input_identity": identity,
        "provenance": provenance,
        "results": results,
        "promote": promote,
        "promotion_blockers": [
            f"{result['candidate']} {result['cell']}: {result['verdict']} "
            f"({', '.join(str(item['gate']) for item in result.get('failing_gates', [])) or 'no gate detail'})"
            for result in results
            if result["verdict"] != PASS
        ],
        "notes": [
            "Provenance gate: only live evidence can be compared or promoted; synthetic fixtures are INELIGIBLE.",
            "INSUFFICIENT_EVIDENCE is not a pass; it means more fixed-input samples are required.",
            "Quality PASS requires a 95% bootstrap CI entirely inside the margin; a straddling CI is INSUFFICIENT.",
            "Cells pair only explicit warm states (warm_uncached/warm_ref_hit); legacy 'cached' is refused.",
            "CONFOUNDED invalidates the cell (input/workload mismatch or queued concurrency).",
            "Promotion requires every declared candidate/cell gate to PASS.",
        ],
    }