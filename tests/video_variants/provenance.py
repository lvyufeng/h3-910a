"""Local artifact hashing and read-only no-offload topology proof.

This module is the *bridge* between a prospective live device run and the
receipts consumed by :mod:`aggregate`/``gates``: a runtime can hash its own
artifacts locally, capture a read-only residency proof, and write the resulting
digests into a receipt's provenance block.

It is deliberately:

* **local and read-only** — files are opened ``"rb"`` and streamed; nothing is
  downloaded, uploaded, executed or mutated;
* **stdlib-only** — no ``numpy``/``torch``/``requests``;
* **structural, not cryptographic** — there is no signing key here. The proof is
  self-declared evidence whose hash binds the exact JSON that was recorded; only
  the operator/host can attest *truthfulness*. The evaluator therefore treats a
  valid proof as a required gate, not as proof of sincerity.

A live receipt's ``runtime.no_cpu_offload.evidence_sha256`` is expected to be the
``evidence_sha256`` returned by :func:`validate_no_offload_proof`, i.e. the
canonical hash of the recorded proof JSON.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import schema

PROOF_SCHEMA = "h3.video_variant.no_offload_proof/v1"
DEFAULT_CHUNK_SIZE = 1 << 20  # 1 MiB


class ProvenanceError(ValueError):
    """Raised when local artifacts or a proof record are malformed."""


# --------------------------------------------------------------------------- #
# Local artifact hashing (read-only, streaming)
# --------------------------------------------------------------------------- #
def sha256_file(
    path: str | Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_bytes: int | None = None,
) -> str:
    """Stream-hash a local regular file without loading it into memory.

    ``max_bytes`` is a safety cap for accidental huge artifacts; exceeding it
    raises instead of silently hashing gigabytes.
    """
    if chunk_size <= 0:
        raise ProvenanceError("chunk_size must be positive")
    file_path = Path(path)
    if not file_path.exists():
        raise ProvenanceError(f"artifact not found: {file_path}")
    if not file_path.is_file():
        raise ProvenanceError(f"artifact is not a regular file: {file_path}")
    digest = hashlib.sha256()
    total = 0
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if max_bytes is not None and total > max_bytes:
                raise ProvenanceError(
                    f"{file_path} exceeds max_bytes {max_bytes} while hashing"
                )
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def artifact_manifest(paths: Mapping[str, str | Path]) -> dict[str, dict[str, Any]]:
    """Hash a named set of local artifacts into a deterministic manifest.

    Names must be unique; the returned object maps ``name`` to
    ``{path, sha256, bytes}`` sorted by name so two operators producing the same
    files get byte-identical canonical JSON.
    """
    if not paths:
        raise ProvenanceError("artifact_manifest requires at least one artifact")
    manifest: dict[str, dict[str, Any]] = {}
    for name, path in sorted(paths.items()):
        if not name:
            raise ProvenanceError("artifact names must be non-empty")
        file_path = Path(path)
        if not file_path.is_file():
            raise ProvenanceError(f"artifact {name!r} is not a regular file: {file_path}")
        manifest[name] = {
            "path": str(file_path),
            "sha256": sha256_file(file_path),
            "bytes": file_path.stat().st_size,
        }
    return manifest


# --------------------------------------------------------------------------- #
# No-offload topology proof (read-only record)
# --------------------------------------------------------------------------- #
def build_no_offload_proof(
    *,
    host_source: str,
    lease_id: str,
    captured_unix: float,
    command: str,
    output_sha256: str,
    devices: Iterable[Mapping[str, Any]],
    host_rss_bytes: int,
    host_swap_bytes: int = 0,
    observed_offload_bytes: int = 0,
) -> dict[str, Any]:
    """Assemble a proof record from read-only observations.

    ``devices`` entries carry what a probe saw per accelerator, e.g.
    ``{"index": 0, "total_memory_bytes": 34359738368, "used_memory_bytes": 30000000000,
    "resident_parameters_bytes": 28000000000}``. Nothing is measured here; this
    function only records the operator's observations in a canonical shape.
    """
    device_records = []
    for device in devices:
        record = dict(device)
        device_records.append(record)
    proof = {
        "schema": PROOF_SCHEMA,
        "host_source": host_source,
        "lease_id": lease_id,
        "captured_unix": float(captured_unix),
        "command": command,
        "output_sha256": output_sha256,
        "devices": device_records,
        "host": {"rss_bytes": int(host_rss_bytes), "swap_bytes": int(host_swap_bytes)},
        "observed_offload_bytes": int(observed_offload_bytes),
    }
    return proof


def _finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def validate_no_offload_proof(proof: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a no-offload proof structurally and return its evidence hash.

    A proof is valid only when it records a claimed host, an explicit lease, at
    least one accelerator with non-negative memory figures, non-negative host
    RSS/swap, a hashable probe output, and **zero** bytes observed offloaded.
    The returned ``evidence_sha256`` is the canonical hash of the proof.
    """
    problems: list[str] = []
    if not isinstance(proof, Mapping):
        raise ProvenanceError("proof must be a JSON object")
    if proof.get("schema") != PROOF_SCHEMA:
        problems.append(f"schema must be {PROOF_SCHEMA!r}")
    if proof.get("host_source") not in schema.HOST_SOURCES:
        problems.append(f"host_source must be one of {schema.HOST_SOURCES}")
    lease_id = proof.get("lease_id")
    if not isinstance(lease_id, str) or not lease_id.strip():
        problems.append("lease_id must be a non-empty string")
    if not _finite_number(proof.get("captured_unix")) or float(proof.get("captured_unix")) <= 0:
        problems.append("captured_unix must be a positive finite timestamp")
    command = proof.get("command")
    if not isinstance(command, str) or not command.strip():
        problems.append("command must describe the read-only probe that produced the output")
    output_sha = proof.get("output_sha256")
    if not isinstance(output_sha, str) or len(output_sha) != 64 or any(
        ch not in "0123456789abcdef" for ch in output_sha.lower()
    ):
        problems.append("output_sha256 must be a 64-character hex SHA-256")

    devices = proof.get("devices")
    if not isinstance(devices, list) or not devices:
        problems.append("devices must be a non-empty list")
    else:
        seen: set[int] = set()
        for index, device in enumerate(devices):
            if not isinstance(device, Mapping):
                problems.append(f"devices[{index}] must be an object")
                continue
            device_index = device.get("index")
            if isinstance(device_index, bool) or not isinstance(device_index, int) or device_index < 0:
                problems.append(f"devices[{index}].index must be a non-negative integer")
            elif device_index in seen:
                problems.append(f"devices[{index}].index {device_index} is duplicated")
            else:
                seen.add(device_index)
            total = device.get("total_memory_bytes")
            used = device.get("used_memory_bytes")
            resident = device.get("resident_parameters_bytes")
            for name, value in (
                ("total_memory_bytes", total),
                ("used_memory_bytes", used),
                ("resident_parameters_bytes", resident),
            ):
                if value is None:
                    continue
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    problems.append(f"devices[{index}].{name} must be a non-negative integer")
            if isinstance(total, int) and isinstance(used, int) and used > total:
                problems.append(f"devices[{index}].used_memory_bytes exceeds total_memory_bytes")

    host = proof.get("host")
    if not isinstance(host, Mapping):
        problems.append("host must be an object with rss_bytes/swap_bytes")
    else:
        for name in ("rss_bytes", "swap_bytes"):
            value = host.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                problems.append(f"host.{name} must be a non-negative integer")

    offload = proof.get("observed_offload_bytes")
    if isinstance(offload, bool) or not isinstance(offload, int) or offload < 0:
        problems.append("observed_offload_bytes must be a non-negative integer")
    elif offload != 0:
        problems.append(
            f"observed_offload_bytes is {offload}: host-side offload detected, so the run is not fully resident"
        )

    try:
        evidence_sha = schema.canonical_sha256(proof)
    except (TypeError, ValueError):
        # e.g. NaN in a malformed proof: no canonical hash can be produced.
        evidence_sha = None
    return {
        "schema": "h3.video_variant.no_offload_proof_validation/v1",
        "valid": not problems,
        "reasons": problems,
        "evidence_sha256": evidence_sha,
        "summary": {
            "host_source": proof.get("host_source"),
            "devices": len(devices) if isinstance(devices, list) else 0,
            "observed_offload_bytes": offload,
        },
    }


def proof_for_receipt(proof: Mapping[str, Any]) -> dict[str, Any]:
    """Return the ``runtime.no_cpu_offload`` block for a receipt.

    Raises :class:`ProvenanceError` if the proof is invalid, so an operator
    cannot emit a "verified" flag without the supporting record.
    """
    validation = validate_no_offload_proof(proof)
    if not validation["valid"]:
        raise ProvenanceError("invalid no-offload proof: " + "; ".join(validation["reasons"]))
    return {
        "verified": True,
        "method": "npu_mem_and_process_rss",
        "evidence_sha256": validation["evidence_sha256"],
    }


def canonical_dump(proof: Mapping[str, Any]) -> str:
    """Canonical JSON text of a proof (what the evidence hash covers)."""
    return json.dumps(proof, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)