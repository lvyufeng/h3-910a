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

from . import deploy_receipt, provenance, schema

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
    provenance_source: str = "synthetic",
    attempt_index: int = 1,
    attempt_logical_id: str | None = None,
    attempt_kind: str = "primary",
    retry_of_evidence_id: str | None = None,
    attempt_reason: str | None = None,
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
        "provenance": {
            "source": provenance_source,
            "generated_by": "tests.video_variants.fixtures",
            "recorded_by": None,
            "attestation_sha256": None,
        },
        "attempt": {
            "index": int(attempt_index),
            "logical_id": attempt_logical_id or request_id,
            "kind": attempt_kind,
            "retry_of_evidence_id": retry_of_evidence_id,
            "reason": attempt_reason,
        },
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

    # Same request_id as an existing POST: a duplicate POST that must be counted once.
    receipts.append(
        make_receipt(
            evidence_id="ev-turbo-0-dup-post",
            request_id="req-turbo-0",
            variant=turbo,
            variant_kind="distilled_lora",
            submitted_offset_s=0.0,
            service_s=44.0,
            steps=8,
            attempt_index=2,
            attempt_kind="duplicate_post",
            retry_of_evidence_id="ev-turbo-0",
            attempt_reason="lost client response; re-POST",
        )
    )
    # A genuine retry with a new request_id: it costs card time (attempts) but must
    # not be counted as an extra completed job under the same logical request.
    receipts.append(
        make_receipt(
            evidence_id="ev-turbo-0-retry",
            request_id="req-turbo-0-retry1",
            variant=turbo,
            variant_kind="distilled_lora",
            submitted_offset_s=250.0,
            service_s=44.0,
            steps=8,
            attempt_index=2,
            attempt_logical_id="req-turbo-0",
            attempt_kind="retry",
            retry_of_evidence_id="ev-turbo-0",
            attempt_reason="client timeout after submit",
        )
    )
    return receipts


def validated_demo() -> list[dict[str, Any]]:
    return [schema.validate_receipt(receipt) for receipt in demo_receipts()]


CONTRACT_STUB_NOTE = (
    "Structurally complete live-provenance receipt for exercising the evaluator's "
    "positive path. Every hash here is a contract stub, not a measurement: never "
    "use these receipts as evidence of a real run."
)


def contract_live_receipt(**kwargs: Any) -> dict[str, Any]:
    """Build a structurally live-provenance receipt (contract stub, not a measurement).

    The provenance chain (claimed host, lease, fully-resident residency, verified
    no-offload proof, attestation) is complete so tests can exercise the only path
    that may reach PASS. ``media_tag`` defaults to a clearly-labelled stub value.
    """
    kwargs.setdefault("media_tag", "contract-stub-not-a-measurement")
    receipt = make_receipt(provenance_source="live", **kwargs)
    receipt["provenance"].update(
        {
            "recorded_by": "tests.video_variants.fixtures.contract_live_receipt",
            "attestation_sha256": _digest("contract-stub-attestation"),
        }
    )
    # Build a real proof record and hash it through the same validator a live
    # operator would use; the stub command/output are clearly labelled.
    proof = provenance.build_no_offload_proof(
        host_source="claimed_owned",
        lease_id="lease-contract-stub",
        captured_unix=BASE_UNIX,
        command="contract stub: npu-smi info + ps rss (not a real probe)",
        output_sha256=_digest("contract-stub-probe-output"),
        devices=[
            {
                "index": index,
                "total_memory_bytes": 34_359_738_368,
                "used_memory_bytes": 30_000_000_000,
                "resident_parameters_bytes": 28_000_000_000,
            }
            for index in range(8)
        ],
        host_rss_bytes=1_000_000_000,
    )
    receipt["runtime"].update(
        {
            "host_source": "claimed_owned",
            "lease_id": "lease-contract-stub",
            "device_residency": {"mode": "fully_resident", "max_host_bytes_offloaded": 0},
            "no_cpu_offload": provenance.proof_for_receipt(proof),
        }
    )
    receipt["provenance"]["attestation_sha256"] = schema.canonical_sha256(
        {
            "receipt_evidence_id": receipt["evidence_id"],
            "no_offload_evidence_sha256": receipt["runtime"]["no_cpu_offload"]["evidence_sha256"],
            "note": "contract stub attestation, not a real measurement",
        }
    )
    return receipt


def contract_deploy_receipt(**overrides: Any) -> dict[str, Any]:
    """Structurally complete deploy receipt for the strict A/V deploy contract.

    Every hash is a contract stub, the host is the contract-stub host, and the
    trust block says declared/unsigned. This is a *shape fixture* for tests,
    never evidence of a real deploy: do not present it as E2E acceptance.
    """
    anchor = contract_live_receipt(
        evidence_id="ev-deploy-contract",
        request_id="req-deploy-contract",
        variant="minimax-h3-turbo-fl2va-8-v12",
        variant_kind="distilled_lora",
        steps=8,
        media_tag="contract-stub-deploy-not-a-measurement",
    )
    audio_samples = round((124 / 24.0) * 44100)
    expected = deploy_receipt.make_expected(
        model_id="minimax-h3-turbo-fl2va-8-v12",
        model_type="distilled_lora",
        revision="0" * 40,
        artifact_sha256=_digest("contract-stub-model-artifact"),
        task="FL2VA",
        steps=8,
        nfe=8,
        sample_rate_hz=44100,
        channels=2,
        samples=audio_samples,
        frame_count=124,
        width=1344,
        height=768,
        fps=24.0,
        resolution="768p",
        requested_seconds=5.0,
        outputs=("video", "audio", "muxed_av"),
    )
    actual = {
        "model": dict(expected["model"]),
        "task": "FL2VA",
        "steps": 8,
        "nfe": 8,
        "complete": True,
        "partial": False,
        "replaced": False,
    }
    video_stream = {
        "codec_type": "video",
        "codec_name": "h264",
        "width": 1344,
        "height": 768,
        "frame_count": 124,
        "fps": 24.0,
        "duration_s": 124 / 24.0,
    }
    audio_stream = {
        "codec_type": "audio",
        "codec_name": "aac",
        "channels": 2,
        "sample_rate_hz": 44100,
        "samples": audio_samples,
        "duration_s": audio_samples / 44100,
    }
    video_path = "/host/contract-stub/out_video.mp4"
    audio_path = "/host/contract-stub/out_audio.wav"
    muxed_path = "/host/contract-stub/out_av.mp4"
    outputs = [
        {
            "kind": "video",
            "path": video_path,
            "sha256": _digest("contract-stub-video-bytes"),
            "bytes": 1_000_000,
            "container": "mp4",
            "streams": [dict(video_stream)],
            "probe": {
                "frame_count": 124,
                "width": 1344,
                "height": 768,
                "fps": 24.0,
                "duration_s": 124 / 24.0,
            },
        },
        {
            "kind": "audio",
            "path": audio_path,
            "sha256": _digest("contract-stub-audio-bytes"),
            "bytes": 500_000,
            "container": "wav",
            "streams": [dict(audio_stream)],
            "probe": {
                "sample_rate_hz": 44100,
                "channels": 2,
                "samples": audio_samples,
                "duration_s": audio_samples / 44100,
            },
        },
        {
            "kind": "muxed_av",
            "path": muxed_path,
            "sha256": _digest("contract-stub-muxed-bytes"),
            "bytes": 1_400_000,
            "container": "mp4",
            "streams": [dict(video_stream), dict(audio_stream)],
            "probe": {
                "frame_count": 124,
                "width": 1344,
                "height": 768,
                "fps": 24.0,
                "sample_rate_hz": 44100,
                "channels": 2,
                "samples": audio_samples,
                "duration_s": 124 / 24.0,
            },
        },
    ]
    verification = {
        "scope": "host_only",
        "verified_on_host": True,
        "host_alias": anchor["runtime"]["host_alias"],
        "command": "contract stub: sha256sum + ffprobe -of json (not a real probe)",
        "captured_unix": BASE_UNIX + 10.0,
        "output_sha256": _digest("contract-stub-verification-output"),
        "file_hashes": {
            video_path: outputs[0]["sha256"],
            audio_path: outputs[1]["sha256"],
            muxed_path: outputs[2]["sha256"],
        },
        "signed": False,
        "independent_verification": False,
        "ffprobe": {
            "command": "contract stub: ffprobe -v error -of json -show_streams out_av.mp4",
            "captured_unix": BASE_UNIX + 10.0,
            "output_sha256": _digest("contract-stub-ffprobe-output"),
            "parsed": {"streams": [dict(video_stream), dict(audio_stream)]},
        },
    }
    created_unix = BASE_UNIX + 20.0
    receipt = {
        "schema": deploy_receipt.DEPLOY_SCHEMA,
        "receipt_id": "deploy-contract-stub-001",
        "created_unix": created_unix,
        "expected": expected,
        "actual": actual,
        "outputs": outputs,
        "verification": verification,
        "trust": {"declared": True, "signed": False, "independent_verification": False},
        "provenance": anchor["provenance"],
        "host": anchor["runtime"],
        "deploy": {
            "card_model": "910A",
            "npu_device_count": 8,
            "topology_groups": [[0, 1, 2, 3], [4, 5, 6, 7]],
            "replay": False,
            "runtime_offload": "none",
            "precision": "fp16",
            "warm_state": "warm_ref_hit",
        },
        "retention": {
            "keep_until_unix": created_unix + 86400.0,
            "deleted": False,
            "paths": [video_path, audio_path, muxed_path],
        },
    }
    receipt.update(overrides)
    return deploy_receipt.validate_deploy_receipt(receipt)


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