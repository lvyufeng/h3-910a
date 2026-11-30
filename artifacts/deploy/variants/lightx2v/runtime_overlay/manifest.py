#!/usr/bin/env python3
"""Literal identity pins for the deployed private clone and the public reference.

The overlay may only run against the *exact* files it was written for.  Two kinds
of pins are recorded here:

* **artifact** files: full SHA-256, always enforced exactly;
* **source** files of the deployed clone: the owner supplied 7-hex prefixes
  (``f811b4d…``, ``a8673e…``, ``b4e071b…``).  A prefix is not an identity, so the
  manifest stores it as ``sha256_prefix`` with ``sha256=None`` and verification
  reports ``prefix-only`` unless a full digest is filled in.  The overlay refuses
  to claim a verified deployment on prefix-only pins.

Nothing in this module touches the filesystem except :func:`digest`/`verify`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

UPSTREAM_GIT_COMMIT = "8656334235"
UPSTREAM_REPO = "vllm-project/vllm-omni"

#: Full digests for the two adapter artifacts (already used by the guard).
ARTIFACT_SHA256 = {
    "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors":
        "1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c",
    "minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors":
        "4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39",
}


@dataclass(frozen=True)
class Pin:
    role: str
    filename: str
    sha256: str | None
    sha256_prefix: str | None
    note: str = ""

    @property
    def exact(self) -> bool:
        return bool(self.sha256 and len(self.sha256) == 64)


#: Source files of the deployed private clone (vLLM 0.30.0 / Omni 0.30.0+npu).
#: Digests were computed from the owner's source-only audit copy; the 7-hex
#: prefixes the owner quoted are kept so a mismatch is self-explanatory.
AUDIT_DIGESTS: dict[str, str] = {
    "lora_old.py": "f811b4d754d295eebb0d6940f60af307e401da54f1adb12ae2dd97b942e24c2f",
    "npu_lora_old.py": "a8673e58060c4d632bbc39fb7df049080e247fb23bf95a97959d8315d3fe2171",
    "lora_model_old.py": "2a5987431597e10dc18a9b87eceee1f3f7d01a91dccd5c1a993978e38a549a5f",
    "lora_weights_old.py": "300249f2f58a7bae51c840bf9cec9866653e085b0a6efa0c09a927fd44d9f6cc",
    "pipeline_old.py": "f4be02f3aa3ee273a02bff491931fdf84a1acf4ee50051bd9d3106434514d473",
    "time_request_old.py": "c20569799afd74c984e6a323a12c0a587dc6c70d84d375770c81cdccb503de9e",
    "new/lora.py": "77cadbd7790a486b381753da69716750084553646fc4606d48b14396672be170",
    "new/npu/lora.py": "b3034be39f648ccbc68d6b35036150e679ffae1b5e75b3e827190c36de631dc4",
    "new/time_request.py": "c1b4b4027ec6756037fcdf929523afa196e95d8d273444f4e7efaf0cf04cc0c9",
}

DEPLOYED_SOURCE_PINS: tuple[Pin, ...] = (
    Pin("deployed_lora", "lora_old.py",
        AUDIT_DIGESTS["lora_old.py"], "f811b4d", "old mixed-rank-unaware Turbo loader"),
    Pin("deployed_npu_lora", "npu_lora_old.py",
        AUDIT_DIGESTS["npu_lora_old.py"], "a8673e", "NPU native-layout LoRA path"),
    Pin("deployed_lora_model", "lora_model_old.py",
        AUDIT_DIGESTS["lora_model_old.py"], None, "old LoRAModel.from_lora_tensors"),
    Pin("deployed_lora_weights", "lora_weights_old.py",
        AUDIT_DIGESTS["lora_weights_old.py"], None, "old LoRA weight containers"),
    Pin("deployed_pipeline", "pipeline_old.py",
        AUDIT_DIGESTS["pipeline_old.py"], "b4e071b",
        "correct private-guard pipeline copy (f4be...); the quoted b4e071b prefix is the "
        "verified original ancestor, not this file"),
    Pin("deployed_time_request", "time_request_old.py",
        AUDIT_DIGESTS["time_request_old.py"], None, "old schedule helper"),
)

#: Files the overlay's semantics were transcribed from (public release).
PUBLIC_REFERENCE_PINS: tuple[Pin, ...] = (
    Pin("reference_lora", "new/lora.py", AUDIT_DIGESTS["new/lora.py"], None,
        f"public commit {UPSTREAM_GIT_COMMIT}"),
    Pin("reference_npu_lora", "new/npu/lora.py", AUDIT_DIGESTS["new/npu/lora.py"], None,
        f"public commit {UPSTREAM_GIT_COMMIT}"),
    Pin("reference_time_request", "new/time_request.py", AUDIT_DIGESTS["new/time_request.py"],
        None, f"public commit {UPSTREAM_GIT_COMMIT}"),
)

#: Public reference the overlay logic was transcribed from.
UPSTREAM_PIN = Pin("upstream_reference", "vllm_omni/diffusion/models/minimax_h3/lora.py",
                   None, None, f"git commit {UPSTREAM_GIT_COMMIT}")


def digest(path: str | Path, chunk: int = 8 * 1024 * 1024) -> str:
    sha = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            sha.update(block)
    return sha.hexdigest()


def verify(path: str | Path, pin: Pin, *, require_exact: bool = True) -> dict:
    """Compare one file against its pin and report exactly how it matched."""

    actual = digest(path)
    if pin.exact:
        matched = actual == pin.sha256
        return {"role": pin.role, "file": str(path), "actual": actual,
                "status": "exact" if matched else "mismatch", "matched": matched}
    if pin.sha256_prefix:
        matched = actual.startswith(pin.sha256_prefix)
        if require_exact:
            return {"role": pin.role, "file": str(path), "actual": actual,
                    "status": "prefix-only", "matched": None,
                    "prefix": pin.sha256_prefix,
                    "reason": "prefix is not an identity; fill in the full SHA-256 to enable activation"}
        return {"role": pin.role, "file": str(path), "actual": actual,
                "status": "prefix", "matched": matched, "prefix": pin.sha256_prefix}
    return {"role": pin.role, "file": str(path), "actual": actual,
            "status": "unpinned", "matched": None}


def verify_audit_dir(root: str | Path, pins: tuple[Pin, ...] | None = None) -> dict:
    """Verify every pinned file under one audit root; report mismatches."""

    root = Path(root)
    pins = pins or (*DEPLOYED_SOURCE_PINS, *PUBLIC_REFERENCE_PINS)
    results = []
    for pin in pins:
        path = root / pin.filename
        if not path.is_file():
            results.append({"role": pin.role, "file": str(path), "status": "missing", "matched": None})
            continue
        results.append(verify(path, pin))
    mismatched = [r["role"] for r in results if r["status"] == "mismatch"]
    missing = [r["role"] for r in results if r["status"] == "missing"]
    return {
        "root": str(root),
        "files": results,
        "mismatched": mismatched,
        "missing": missing,
        "all_exact": not mismatched and not missing,
        "quoted_prefix_conflicts": [
            {"role": pin.role, "quoted_prefix": pin.sha256_prefix,
             "actual": AUDIT_DIGESTS.get(pin.filename)}
            for pin in pins
            if pin.sha256_prefix and not AUDIT_DIGESTS.get(pin.filename, "").startswith(pin.sha256_prefix)
        ],
    }


def readiness(pins: tuple[Pin, ...] = DEPLOYED_SOURCE_PINS) -> dict:
    """What must be filled in before the overlay may claim a verified deployment."""

    unresolved = [pin.role for pin in pins if not pin.exact]
    return {
        "upstream_commit": UPSTREAM_GIT_COMMIT,
        "artifact_pins_exact": len(ARTIFACT_SHA256),
        "deployed_pins_exact": len(pins) - len(unresolved),
        "unresolved_roles": unresolved,
        "verified_deployment": not unresolved,
        "note": "source pins are 7-hex prefixes supplied by the owner; they identify "
                "a scratch copy but do not verify it",
    }


if __name__ == "__main__":
    print(json.dumps(readiness(), indent=2))