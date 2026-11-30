"""Randomised blind A/B review over evidence IDs (media never leaves the server).

Threat model
------------
A reviewer must not be able to tell which variant produced a clip, and the
operator must not be able to reveal the mapping early and then "adjust" scores.
Both are enforced structurally:

* the **packet** contains opaque tokens, the media SHA-256 and the fixed-input
  fingerprint — never a variant name, artifact hash or evidence id;
* the **key** maps tokens to variants and lives in a separate object that the
  packet writer never serialises;
* :func:`ingest_scores` refuses to produce a per-variant breakdown while any item
  is unscored, and exposes the reveal table only when ``reveal=True`` after full
  coverage.

The blinding is over variant *labels*, not over the fixed input: every item in a
packet must share one input fingerprint, otherwise the A/B is not like-for-like.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Iterable, Mapping, Sequence

PACKET_SCHEMA = "h3.video_variant.blind_packet/v1"
KEY_SCHEMA = "h3.video_variant.blind_key/v1"
REPORT_SCHEMA = "h3.video_variant.blind_report/v1"
PREFERENCES = ("A", "B", "tie")


class BlindReviewError(ValueError):
    """Raised when a packet/key/score sheet violates the blind contract."""


# --------------------------------------------------------------------------- #
# Packet construction
# --------------------------------------------------------------------------- #
def make_packet(items: Sequence[Mapping[str, Any]], *, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(packet, key)`` for a fixed-input two-arm comparison.

    ``items`` entries must contain ``evidence_id``, ``variant`` and
    ``media_sha256`` (plus optional descriptive fields). Exactly two distinct
    variants are required, and all items must share one ``input_fingerprint``
    (prompt/images/seed) so the arms are comparable.
    """
    if len(items) < 2:
        raise BlindReviewError("need at least two items for an A/B packet")
    variants = sorted({str(item["variant"]) for item in items})
    if len(variants) != 2:
        raise BlindReviewError(f"blind A/B needs exactly two variants, got {variants}")

    fingerprints = {str(item.get("input_fingerprint", "")) for item in items}
    if len(fingerprints) != 1:
        raise BlindReviewError(
            "all items in a blind packet must share the same fixed input fingerprint; "
            f"got {len(fingerprints)} distinct values"
        )
    evidence_ids = [str(item["evidence_id"]) for item in items]
    if len(set(evidence_ids)) != len(evidence_ids):
        raise BlindReviewError("duplicate evidence_id in blind packet")

    rng = random.Random(seed)
    packet_items: list[dict[str, Any]] = []
    key_items: dict[str, Any] = {}
    for index, item in enumerate(items):
        item_id = f"item-{index:03d}"
        token_ids = {arm: f"t-{rng.getrandbits(48):012x}" for arm in ("A", "B")}
        # Randomise which arm gets the candidate without leaking the variant.
        order = ["A", "B"] if rng.random() < 0.5 else ["B", "A"]
        variant = str(item["variant"])
        assignment = {order[0]: variant, order[1]: variants[1] if variant == variants[0] else variants[0]}
        packet_items.append(
            {
                "item_id": item_id,
                "input_fingerprint": str(item.get("input_fingerprint", "")),
                "tokens": {
                    arm: {
                        "token": token_ids[arm],
                        "media_sha256": str(item["media_sha256"]),
                        "resolution": item.get("resolution"),
                        "requested_seconds": item.get("requested_seconds"),
                        "concurrency": item.get("concurrency"),
                    }
                    for arm in ("A", "B")
                },
            }
        )
        key_items[item_id] = {
            arm: {
                "token": token_ids[arm],
                "variant": assignment[arm],
                "evidence_id": evidence_ids[index],
            }
            for arm in ("A", "B")
        }

    packet = {
        "schema": PACKET_SCHEMA,
        "seed": int(seed),
        "variants_hidden": True,
        "arms": ["A", "B"],
        "instruction": (
            "Score both arms per item (1-5) and state a preference. Media stays on the server; "
            "this packet carries only tokens, hashes and scalars."
        ),
        "items": packet_items,
    }
    key = {"schema": KEY_SCHEMA, "seed": int(seed), "items": key_items}
    return packet, key


def score_sheet_rows(packet: Mapping[str, Any]) -> list[dict[str, str]]:
    """Rows for a CSV/JSON score sheet (empty preference/ratings to be filled)."""
    rows = []
    for item in packet["items"]:
        rows.append(
            {
                "item_id": item["item_id"],
                "token_A": item["tokens"]["A"]["token"],
                "token_B": item["tokens"]["B"]["token"],
                "preference": "",
                "rating_A": "",
                "rating_B": "",
                "reviewer": "",
                "comment": "",
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Agreement statistics
# --------------------------------------------------------------------------- #
def krippendorff_alpha_ordinal(units: Sequence[Sequence[float]]) -> float | None:
    """Krippendorff's alpha with the ordinal difference function.

    ``units`` is a list of per-item rating lists (one entry per reviewer that
    scored that item). Returns ``None`` when there is no variation to explain.
    """
    raters = [list(unit) for unit in units if len([v for v in unit if v is not None]) >= 2]
    if not raters:
        return None
    observed_values = [float(v) for unit in raters for v in unit if v is not None]
    counts: dict[float, int] = {}
    for value in observed_values:
        counts[value] = counts.get(value, 0) + 1
    total = len(observed_values)
    if total < 2:
        return None

    ordered = sorted(counts)
    # Ordinal delta: squared distance between cumulative mid-ranks.
    def delta(value_a: float, value_b: float) -> float:
        if value_a == value_b:
            return 0.0
        rank_a = ordered.index(value_a)
        rank_b = ordered.index(value_b)
        low, high = sorted((rank_a, rank_b))
        inner = sum(counts[ordered[index]] for index in range(low, high + 1))
        subtracted = (counts[ordered[low]] + counts[ordered[high]]) / 2.0
        return (inner - subtracted) ** 2

    observed_disagreement = 0.0
    pairs = 0
    for unit in raters:
        values = [float(v) for v in unit if v is not None]
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                observed_disagreement += delta(values[i], values[j])
                pairs += 1
    if pairs == 0:
        return None
    observed_disagreement /= pairs

    expected = 0.0
    expected_pairs = 0
    for i, value_i in enumerate(observed_values):
        for j, value_j in enumerate(observed_values):
            if i == j:
                continue
            expected += delta(value_i, value_j)
            expected_pairs += 1
    if expected_pairs == 0:
        return None
    expected_disagreement = expected / expected_pairs
    if expected_disagreement == 0:
        return None
    return 1.0 - observed_disagreement / expected_disagreement


def _bootstrap_ci(
    values: Sequence[float],
    *,
    seed: int,
    iterations: int = 2000,
    confidence: float = 0.95,
) -> tuple[float | None, float | None]:
    if len(values) < 2:
        return None, None
    rng = random.Random(seed)
    means = []
    for _ in range(iterations):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    lower_index = max(0, int((1.0 - confidence) / 2.0 * len(means)) - 1)
    upper_index = min(len(means) - 1, int((1.0 + confidence) / 2.0 * len(means)))
    return means[lower_index], means[upper_index]


def _sign_test_two_sided(wins: int, losses: int) -> float:
    trials = wins + losses
    if trials == 0:
        return 1.0
    observed = min(wins, losses)
    tail = sum(math.comb(trials, k) for k in range(0, observed + 1)) / (2**trials)
    return min(1.0, 2.0 * tail)


# --------------------------------------------------------------------------- #
# Score ingestion
# --------------------------------------------------------------------------- #
def _validate_scores(packet: Mapping[str, Any], key: Mapping[str, Any], scores: Sequence[Mapping[str, Any]]) -> None:
    if packet.get("schema") != PACKET_SCHEMA:
        raise BlindReviewError(f"packet schema must be {PACKET_SCHEMA}")
    if key.get("schema") != KEY_SCHEMA:
        raise BlindReviewError(f"key schema must be {KEY_SCHEMA}")
    if packet.get("seed") != key.get("seed"):
        raise BlindReviewError("packet and key seeds differ; refusing to mix runs")
    item_ids = {item["item_id"] for item in packet["items"]}
    for row in scores:
        item_id = row.get("item_id")
        if item_id not in item_ids:
            raise BlindReviewError(f"score row for unknown item {item_id!r}")
        preference = str(row.get("preference", "")).strip() or "tie"
        if preference not in PREFERENCES:
            raise BlindReviewError(f"{item_id}: preference must be one of {PREFERENCES}, got {preference!r}")
        for arm in ("A", "B"):
            value = row.get(f"rating_{arm}")
            if value in (None, ""):
                continue
            try:
                rating = float(value)
            except (TypeError, ValueError) as exc:
                raise BlindReviewError(f"{item_id}: rating_{arm} must be numeric") from exc
            if not 1.0 <= rating <= 5.0:
                raise BlindReviewError(f"{item_id}: rating_{arm} must be in [1, 5], got {rating}")


def ingest_scores(
    packet: Mapping[str, Any],
    key: Mapping[str, Any],
    scores: Sequence[Mapping[str, Any]],
    *,
    seed: int = 0,
    reveal: bool = False,
    min_reviewers_for_agreement: int = 2,
    baseline_variant: str | None = None,
) -> dict[str, Any]:
    """Validate a complete score sheet and compute the blind report.

    Raises :class:`BlindReviewError` if any packet item is unscored, so a partial
    sheet can never leak a per-variant conclusion. ``reveal=True`` adds the
    token-to-variant table (only reachable after full coverage).
    """
    _validate_scores(packet, key, scores)
    packet_items = {item["item_id"]: item for item in packet["items"]}
    scored = {str(row["item_id"]) for row in scores}
    missing = sorted(set(packet_items) - scored)
    if missing:
        raise BlindReviewError(
            "refusing to report before every packet item is scored; missing: " + ", ".join(missing)
        )

    # group by reviewer; a reviewer sees every item
    by_reviewer: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in scores:
        reviewer = str(row.get("reviewer") or "reviewer-0")
        item_id = str(row["item_id"])
        if item_id in by_reviewer.setdefault(reviewer, {}):
            raise BlindReviewError(f"duplicate score for {item_id} from reviewer {reviewer!r}")
        by_reviewer[reviewer][item_id] = row

    for reviewer, rows in by_reviewer.items():
        missing_for_reviewer = sorted(set(packet_items) - set(rows))
        if missing_for_reviewer:
            raise BlindReviewError(
                f"reviewer {reviewer!r} did not score every item; missing {missing_for_reviewer}"
            )

    per_item: list[dict[str, Any]] = []
    preference_counts = {"A": 0, "B": 0, "tie": 0}
    for item_id in sorted(packet_items):
        votes = {"A": 0, "B": 0, "tie": 0}
        ratings = {"A": [], "B": []}
        for reviewer, rows in by_reviewer.items():
            row = rows[item_id]
            preference = str(row.get("preference", "")).strip() or "tie"
            votes[preference] += 1
            for arm in ("A", "B"):
                value = row.get(f"rating_{arm}")
                if value not in (None, ""):
                    ratings[arm].append(float(value))
        preference_counts["tie"] += votes["tie"]
        for arm in ("A", "B"):
            preference_counts[arm] += votes[arm]
        per_item.append(
            {
                "item_id": item_id,
                "votes": votes,
                "mean_rating_A": statistics.fmean(ratings["A"]) if ratings["A"] else None,
                "mean_rating_B": statistics.fmean(ratings["B"]) if ratings["B"] else None,
            }
        )

    # reviewer agreement over the ordinal ratings
    units: list[list[float]] = []
    for item_id in sorted(packet_items):
        unit = []
        for rows in by_reviewer.values():
            for arm in ("A", "B"):
                value = rows[item_id].get(f"rating_{arm}")
                if value not in (None, ""):
                    unit.append(float(value))
        units.append(unit)
    alpha = krippendorff_alpha_ordinal(units) if len(by_reviewer) >= min_reviewers_for_agreement else None

    # decode preferences to variants using the key
    decoded_items: list[dict[str, Any]] = []
    wins = {"candidate": 0, "baseline": 0, "tie": 0}
    ratings_by_variant: dict[str, list[float]] = {}
    variants = sorted({entry["variant"] for entry in key["items"].values() for entry in entry.values()})
    if len(variants) != 2:
        raise BlindReviewError(f"key must describe exactly two variants, got {variants}")
    if baseline_variant is None:
        baseline_variant, candidate_variant = variants[0], variants[1]
    else:
        if baseline_variant not in variants:
            raise BlindReviewError(f"baseline_variant {baseline_variant!r} not present in key")
        baseline_variant = str(baseline_variant)
        candidate_variant = variants[0] if variants[1] == baseline_variant else variants[1]
    for item in per_item:
        mapping = key["items"][item["item_id"]]
        arm_variant = {arm: mapping[arm]["variant"] for arm in ("A", "B")}
        item["variant_by_arm"] = arm_variant
        item["variant_votes"] = {"baseline": 0, "candidate": 0, "tie": 0}
        for arm in ("A", "B"):
            for reviewer_vote in range(item["votes"][arm]):
                variant = arm_variant[arm]
                bucket = "candidate" if variant == candidate_variant else "baseline"
                item["variant_votes"][bucket] += 1
        decoded_items.append(item)
        for bucket in ("candidate", "baseline", "tie"):
            wins[bucket] += item["variant_votes"][bucket]
        for arm in ("A", "B"):
            rating = item[f"mean_rating_{arm}"]
            if rating is not None:
                ratings_by_variant.setdefault(arm_variant[arm], []).append(rating)

    decided = wins["candidate"] + wins["baseline"]
    win_rate = (wins["candidate"] / decided) if decided else None
    ci_low, ci_high = _bootstrap_ci(
        [
            1.0 if item["variant_votes"]["candidate"] > item["variant_votes"]["baseline"] else
            0.0 if item["variant_votes"]["candidate"] < item["variant_votes"]["baseline"] else 0.5
            for item in decoded_items
        ],
        seed=seed,
        iterations=2000,
    )
    sign_p = _sign_test_two_sided(wins["candidate"], wins["baseline"])

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "blind": True,
        "packet_seed": packet.get("seed"),
        "items": len(packet_items),
        "reviewers": sorted(by_reviewer),
        "baseline_variant": baseline_variant,
        "candidate_variant": candidate_variant,
        "preference_votes": wins,
        "candidate_win_rate_decided": win_rate,
        "candidate_win_rate_ci95": [ci_low, ci_high],
        "sign_test_p": sign_p,
        "mean_mean_rating_by_variant": {
            variant: statistics.fmean(values) for variant, values in sorted(ratings_by_variant.items())
        },
        "krippendorff_alpha_ordinal": alpha,
        "agreement_available": alpha is not None,
        "per_item": decoded_items,
        "caveats": [
            "A win rate near 0.5 does not prove equivalence; report the CI and the item count.",
            "Ratings are reviewer-dependent; alpha < 0.4 means the sheet is not reliable enough to act on alone.",
            "This report is blind to the operator too until declared sample sizes are scored.",
        ],
    }
    if reveal:
        report["reveal"] = {
            item_id: {
                arm: {
                    "token": key["items"][item_id][arm]["token"],
                    "variant": key["items"][item_id][arm]["variant"],
                    "evidence_id": key["items"][item_id][arm]["evidence_id"],
                }
                for arm in ("A", "B")
            }
            for item_id in sorted(key["items"])
        }
    else:
        report["reveal"] = None
        report["reveal_requires"] = "call with reveal=True after full coverage"
    return report


def render_sheet_csv(packet: Mapping[str, Any]) -> str:
    """CSV text for reviewers (no variant identifiers, no media bytes)."""
    rows = score_sheet_rows(packet)
    header = ["item_id", "token_A", "token_B", "preference", "rating_A", "rating_B", "reviewer", "comment"]
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(str(row[column]) for column in header))
    return "\n".join(lines) + "\n"