"""Synthetic, schema-valid receipts for tests and ``cli demo``.

Nothing here represents a real measurement. The fixtures exist so the harness can
be unit-tested without a host, a GPU/NPU or any media, and so an operator can see
the expected receipt shape with ``python -m tests.video_variants.cli demo``.

Every fixture is generated deterministically (no clocks, no randomness outside
the declared seeded generator), so tests can assert exact numbers.
"""

from __future__ import annotations

import hashlib
from typing import Any, Iterable, Sequence

from . import schema

BASE_UNIX = 1_800_000_000.0  # arbitrary fixed epoch for reproducible tests


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_receipt(
    *,
    evidence_id: str,
    request_id: str,
    variant: str,
    variant_kind: str = "baseline",
    artifact: str | None = None,
    card_model: str = "910A",
    card_count: int = 8,
    precision: str = "fp16",
    resolution: str = "768p",
    width: int = 1344,
    height: int = 768,
    requested_seconds: float = 5.0,
    frames: int = 124,
    steps: int = 49,
    concurrency: int = 1,
    warm_state: str = "warm_ref_hit",
    submitted_offset_s: float = 0.0,
    queue_wait_s: float = 0.0,
    service_s: float = 180.0,
    stage_s: dict[str, float] | None = None,
    dit_step_s: Sequence[float] | None = None,
    status: str = "completed",
    qualified: bool = True,
    failures: Iterable[str] = (),
    purpose: str = "throughput",
    seed: int = 1234,
    prompt: str = "a red ball bouncing left to right",
    images: Sequence[str] = ("first.png", "last.png"),
    media_tag: str | None = None,
) -> dict[str, Any]:
    """Build one schema-valid receipt dict (not yet validated)."""
    submitted = BASE_UNIX + float(submitted_offset_s)
    started = submitted + float(queue_wait_s)
    finished = started + float(service_s)
    if stage_s is None:
        stage_s = {"encode": service_s * 0.1, "dit": service_s * 0.8, "decode": service_s * 0.1}
    tag = media_tag if media_tag is not None else f"{variant}:{resolution}:{requested_seconds}:{seed}:{submitted_offset_s}"
    receipt = {
        "schema": schema.SCHEMA_ID,
        "evidence_id": evidence_id,
        "request_id": request_id,
        "variant": {
            "id": variant,
            "kind": variant_kind,
            "artifact_sha256": artifact or _digest(f"artifact:{variant}"),
        },
        "runtime": {
            "host_alias": "fixture-host",
            "card_model": card_model,
            "card_count": card_count,
            "precision": precision,
            "sources_sha256": {"pipeline": _digest("pipeline-source"), "runtime": _digest("runtime-source")},
        },
        "workload": {
            "resolution": {"width": width, "height": height, "label": resolution},
            "requested_seconds": float(requested_seconds),
            "frames": frames,
            "steps": steps,
            "concurrency": int(concurrency),
            "seed": int(seed),
        },
        "input_fingerprint": {
            "prompt_sha256": _digest(prompt),
            "image_sha256": [_digest(image) for image in images],
        },
        "state": {"warm_state": warm_state},
        "timing": {
            "submitted_unix": submitted,
            "started_unix": started,
            "finished_unix": finished,
            "queue_wait_s": float(queue_wait_s),
            "latency_s": finished - submitted,
            "wall_s": finished - submitted,
            "stage_s": {name: float(value) for name, value in stage_s.items()},
            "dit_step_rank_max_s": [float(v) for v in dit_step_s] if dit_step_s else None,
        },
        "outcome": {
            "status": status,
            "qualified": qualified,
            "qualification": {"checks": {"finite": True}, "failures": list(failures)},
            "error": None if status == "completed" else "synthetic failure",
        },
        "media": {
            "frames_sha256": _digest(f"frames:{tag}"),
            "frame_count": frames,
            "audio_sha256": _digest(f"audio:{tag}"),
            "audio_samples": 165600,
        },
        "purpose": purpose,
    }
    return receipt


def demo_receipts() -> list[dict[str, Any]]:
    """A small coherent set covering the interesting aggregation cases.

    * 768p/5s C1, ``warm_ref_hit``: baseline and turbo, five samples each
    * 768p/5s C4, ``warm_ref_hit``: five genuinely overlapping requests
    * 768p/5s C4 pika: two requests that claim C=4 but were served serially
    * cold diagnostics: one sample per variant (excluded from throughput)
    * 480p/5s C1 legacy ``cached``: ambiguous reference-cache state, must never
      be paired with the explicit warm states
    * 480p/5s C1 ``warm_uncached``: warm engine with no reference-cache reuse,
      a separate explicit bucket that *is* comparison eligible
    * one failed request, one unqualified request and one repeated POST
    """
    receipts: list[dict[str, Any]] = []
    baseline = "minimax-h3-original"
    turbo = "minimax-h3-turbo-fl2va-8-v12"

    for sample in range(5):
        receipts.append(
            make_receipt(
                evidence_id=f"ev-base-{sample}",
                request_id=f"req-base-{sample}",
                variant=baseline,
                submitted_offset_s=sample * 200.0,
                service_s=185.0 + sample,
            )
        )
        receipts.append(
            make_receipt(
                evidence_id=f"ev-turbo-{sample}",
                request_id=f"req-turbo-{sample}",
                variant=turbo,
                variant_kind="distilled_lora",
                submitted_offset_s=sample * 60.0,
                service_s=44.0 + sample * 0.5,
                steps=8,
                dit_step_s=[3.9, 3.95, 4.0, 4.05, 4.1, 4.15, 4.2, 4.25],
            )
        )

    # Genuine concurrency: five overlapping requests, same slice of the timeline.
    for slot in range(5):
        receipts.append(
            make_receipt(
                evidence_id=f"ev-turbo-c4-{slot}",
                request_id=f"req-turbo-c4-{slot}",
                variant=turbo,
                variant_kind="distilled_lora",
                concurrency=4,
                submitted_offset_s=1200.0,
                service_s=120.0 + slot,
                steps=8,
            )
        )

    # Claimed C=2/4 but served strictly serially: must be flagged as insufficient.
    serial = "minimax-h3-pika-fl2va-6"
    for slot in range(2):
        receipts.append(
            make_receipt(
                evidence_id=f"ev-pika-serial-{slot}",
                request_id=f"req-pika-serial-{slot}",
                variant=serial,
                variant_kind="renoise",
                concurrency=4,
                submitted_offset_s=1600.0 + slot * 50.0,
                queue_wait_s=slot * 50.0,
                service_s=50.0,
                steps=6,
            )
        )

    for variant, kind in ((baseline, "baseline"), (turbo, "distilled_lora")):
        receipts.append(
            make_receipt(
                evidence_id=f"ev-cold-{variant}",
                request_id=f"req-cold-{variant}",
                variant=variant,
                variant_kind=kind,
                submitted_offset_s=2600.0,
                service_s=900.0,
                warm_state="cold",
                steps=8 if variant == turbo else 49,
            )
        )

    # Legacy ambiguous "cached": same cell as warm_uncached, different bucket.
    for variant, kind, duration in ((baseline, "baseline", 90.0), (turbo, "distilled_lora", 25.0)):
        for sample in range(5):
            receipts.append(
                make_receipt(
                    evidence_id=f"ev-legacy-{variant[-4:]}-{sample}",
                    request_id=f"req-legacy-{variant[-4:]}-{sample}",
                    variant=variant,
                    variant_kind=kind,
                    resolution="480p",
                    width=832,
                    height=480,
                    submitted_offset_s=3200.0 + sample * 120.0,
                    service_s=duration + sample * 0.5,
                    warm_state="cached",
                    steps=8 if variant == turbo else 49,
                )
            )

    # Explicit warm-no-reference-cache state: comparison eligible.
    for variant, kind, duration in ((baseline, "baseline", 95.0), (turbo, "distilled_lora", 27.0)):
        for sample in range(5):
            receipts.append(
                make_receipt(
                    evidence_id=f"ev-uncached-{variant[-4:]}-{sample}",
                    request_id=f"req-uncached-{variant[-4:]}-{sample}",
                    variant=variant,
                    variant_kind=kind,
                    resolution="480p",
                    width=832,
                    height=480,
                    submitted_offset_s=3600.0 + sample * 120.0,
                    service_s=duration + sample * 0.5,
                    warm_state="warm_uncached",
                    steps=8 if variant == turbo else 49,
                )
            )

    receipts.append(
        make_receipt(
            evidence_id="ev-failed",
            request_id="req-failed",
            variant=baseline,
            submitted_offset_s=4000.0,
            status="failed",
            qualified=False,
            failures=["oom"],
        )
    )
    receipts.append(
        make_receipt(
            evidence_id="ev-unqualified",
            request_id="req-unqualified",
            variant=turbo,
            variant_kind="distilled_lora",
            submitted_offset_s=4100.0,
            qualified=False,
            failures=["prompt_adherence_regression"],
            steps=8,
        )
    )

    # Same request_id as an existing POST: a retry that must be counted once.
    receipts.append(
        make_receipt(
            evidence_id="ev-turbo-0-retry",
            request_id="req-turbo-0",
            variant=turbo,
            variant_kind="distilled_lora",
            submitted_offset_s=0.0,
            service_s=44.0,
            steps=8,
        )
    )
    return receipts


def validated_demo() -> list[dict[str, Any]]:
    return [schema.validate_receipt(receipt) for receipt in demo_receipts()]


# A minimal, schema-valid quality item list for the blind-review demo.
def demo_quality_items() -> list[dict[str, Any]]:
    items = []
    for index in range(6):
        for variant in ("minimax-h3-original", "minimax-h3-turbo-fl2va-8-v12"):
            items.append(
                {
                    "evidence_id": f"ev-q-{index}-{variant[-4:]}",
                    "variant": variant,
                    "media_sha256": _digest(f"media:{index}:{variant}"),
                    "input_fingerprint": _digest("fixed-prompt-and-two-anchors"),
                    "resolution": "768p",
                    "requested_seconds": 5,
                    "concurrency": 1,
                }
            )
    return items