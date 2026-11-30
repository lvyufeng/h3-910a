#!/usr/bin/env python3
"""Planned private loader and launcher for the FastH3 V2 eight-step T2VA lane.

The lane is *planned*: it validates a local checkpoint's JSON contract and
produces the exact vLLM-Omni serving plan, but it never starts a server, never
reads a weight tensor, never downloads anything and never reaches the network.
The host that owns the checkpoint executes the plan.

Fail-closed policy (the point of this module)
---------------------------------------------
The V2 release was trained with VSA at sparsity 0.8 / tile 64.  On true 910A no
trained VSA tile-selection or compression-gate operator exists in this
repository (only dense TIK/TBE FlashAttention is committed).  This launcher
therefore refuses with :class:`SparseBackendUnavailable` instead of silently
running dense attention, which would be a different model than the one released.
The only way through is an explicit :class:`SparseBackendCapability` carrying the
operator digest and the two numeric verifications the roadmap demands
(trained gate wiring + identical reference numerics).

The roadmap's allowed alternative is a *separate* FastH3 V1 dense 4-step control
experiment, never a relabelled V2 run; :func:`dense_control_guidance` records that
requirement and this module deliberately does not fabricate such a plan.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Mapping

from upstream_contract import (
    FASTVIDEO_KERNEL_VERSION,
    V2_CONTRACT_FILENAME,
    V2_MODEL_INDEX_FILENAME,
    V2_NATIVE_VAE_REVISION,
    V2_PROVENANCE_FILENAME,
    VLLM_OMNI_COMMIT,
    VLLM_OMNI_REPO,
    VSA_910A_AVAILABLE,
    VSA_910A_BLOCKER,
    VSA_BACKEND,
)
from v2_contract import (
    ContractViolation,
    FastH3V2Contract,
    SparseBackendUnavailable,
    check_request_contract,
    check_serving_contract,
    keep_blocks,
    load_v2_metadata_file,
    require_sparse_execution,
    resolve_v2_native_vaes,
    validate_vsa_policy,
)

#: Metadata this lane reads.  The pinned adapter treats ``provenance.json`` as
#: optional for the public V2 export and falls back to its compatibility VAE
#: revision, so only these two files are required.
CONTRACT_FILES: Final[tuple[str, ...]] = (
    V2_MODEL_INDEX_FILENAME,
    V2_CONTRACT_FILENAME,
)

#: Files the upstream checkpoint downloader may stage (pipeline 231); provenance
#: is listed separately because it is optional for V2.
OPTIONAL_CONTRACT_FILES: Final[tuple[str, ...]] = (V2_PROVENANCE_FILENAME,)

#: Request-side defaults the V2 contract pins; the plan repeats them explicitly.
PLANNED_TASK: Final = "fl2va"


@dataclass(frozen=True)
class SparseBackendCapability:
    """Measured availability of the trained VSA operator on one target."""

    target: str
    available: bool
    implementation_sha256: str | None = None
    gate_weights_verified: bool = False
    reference_numerics_verified: bool = False
    evidence: str = ""

    def __post_init__(self) -> None:
        if self.available:
            if not self.implementation_sha256:
                raise SparseBackendUnavailable(
                    "a claimed-available VSA backend must record the implementation "
                    "SHA-256; an unproven claim is refused")
            if not self.gate_weights_verified:
                raise SparseBackendUnavailable(
                    "the trained VSA compression-gate wiring has not been verified "
                    "for this target; refusing to launch")
            if not self.reference_numerics_verified:
                raise SparseBackendUnavailable(
                    "the operator has not been shown to match the reference masked "
                    "attention numerics on this target; refusing to launch")
            if not self.evidence:
                raise SparseBackendUnavailable(
                    "an available VSA backend must cite its on-host evidence")

    def receipt(self) -> dict[str, object]:
        return {
            "target": self.target,
            "backend": VSA_BACKEND,
            "available": self.available,
            "implementation_sha256": self.implementation_sha256,
            "gate_weights_verified": self.gate_weights_verified,
            "reference_numerics_verified": self.reference_numerics_verified,
            "evidence": self.evidence,
        }


#: The measured state of true 910A: the trained sparse operator is absent.
VSA_ON_910A: Final = SparseBackendCapability(
    target="910A",
    available=VSA_910A_AVAILABLE,
    evidence=VSA_910A_BLOCKER,
)


@dataclass(frozen=True)
class PrivateCheckpoint:
    """A local FastH3 V2 checkpoint root, validated from metadata only."""

    root: Path
    contract: FastH3V2Contract
    native_vaes: dict[str, object]
    metadata_files: tuple[str, ...]

    def receipt(self) -> dict[str, object]:
        return {
            "root": str(self.root),
            "contract": self.contract.fingerprint(),
            "native_vaes": dict(self.native_vaes),
            "metadata_files": list(self.metadata_files),
            "weights_read": False,
            "network_used": False,
        }


def load_private_checkpoint(model_root: Path | str) -> PrivateCheckpoint:
    """Validate a local checkpoint directory using JSON metadata only.

    Raises if a required metadata file is missing, if the contract is not the V2
    T2VA release, or if the base-model provenance pin is absent.  It reads no
    tensor data and performs no download.
    """
    root = Path(model_root)
    if not root.is_dir():
        raise ContractViolation(f"checkpoint root is not a directory: {root}")
    missing = [name for name in CONTRACT_FILES if not (root / name).is_file()]
    if missing:
        raise ContractViolation(
            f"checkpoint root {root} is missing required contract file(s): "
            f"{missing}; this lane only accepts a staged local checkpoint")
    weights_dir = root / "transformer"
    if not weights_dir.is_dir():
        raise ContractViolation(
            f"checkpoint root {root} has no transformer/ component directory; the "
            "plan can only be produced for a staged checkpoint")
    contract = load_v2_metadata_file(root / V2_CONTRACT_FILENAME)
    native_vaes = resolve_v2_native_vaes(root)
    return PrivateCheckpoint(
        root=root,
        contract=contract,
        native_vaes=native_vaes,
        metadata_files=CONTRACT_FILES + tuple(
            name for name in OPTIONAL_CONTRACT_FILES if (root / name).is_file()),
    )


def plan_v2_launch(
    contract: FastH3V2Contract,
    capability: SparseBackendCapability,
    *,
    partition: str = PLANNED_TASK,
    fastvideo_vsa_topk: int | None = None,
    lora_path: str | None = None,
    ring_degree: int = 1,
    allgather_degree: int = 1,
    num_inference_steps: int | None = None,
    flow_shift: float | None = None,
    audio_flow_shift: float | None = None,
    guidance_scale: float | None = None,
) -> dict[str, object]:
    """Build the exact V2 serving plan, or fail closed.

    Every gate runs before a plan is returned: serving contract, trained-VSA
    availability, pinned VSA policy, and the request contract.  There is no dense
    fallback branch.
    """
    serving = check_serving_contract(
        contract,
        partition=partition,
        attention_backend=VSA_BACKEND,
        fastvideo_vsa_topk=fastvideo_vsa_topk,
        lora_path=lora_path,
        ring_degree=ring_degree,
        allgather_degree=allgather_degree,
    )
    availability = require_sparse_execution(
        target=capability.target,
        backend_available=capability.available,
        implementation_sha256=capability.implementation_sha256,
    )
    vsa = validate_vsa_policy(contract.vsa_sparsity, contract.vsa_tile_size)
    request = check_request_contract(
        contract,
        num_inference_steps=num_inference_steps,
        flow_shift=flow_shift,
        audio_flow_shift=audio_flow_shift,
        guidance_scale=guidance_scale,
    )
    ladders = contract.sigma_ladders()
    if len(ladders["video"]) - 1 != contract.num_inference_steps:
        raise ContractViolation(
            f"video ladder has {len(ladders['video']) - 1} intervals but the "
            f"contract runs {contract.num_inference_steps} forwards")
    if len(ladders["audio"]) - 1 != contract.num_inference_steps:
        raise ContractViolation(
            f"audio ladder has {len(ladders['audio']) - 1} intervals but the "
            f"contract runs {contract.num_inference_steps} forwards")
    return {
        "lane": "fasth3-v2-8-step-t2va",
        "model_id": contract.model_id,
        "partition": serving["partition"],
        "task": contract.task,
        "attention_backend": serving["attention_backend"],
        "requires_trained_vsa": True,
        "dense_fallback_permitted": False,
        "service_args": {
            "--task-type": serving["partition"],
            "--diffusion-attention-backend": serving["attention_backend"],
            "--num-inference-steps": request["num_inference_steps"],
            "--guidance-scale": request["guidance_scale"],
            "flow_shift": request["flow_shift"],
            "audio_flow_shift": request["audio_flow_shift"],
        },
        "checkpoint": contract.fingerprint(),
        "schedule": {
            "positions": list(contract.sigma_positions),
            "video": list(ladders["video"]),
            "audio": list(ladders["audio"]),
            "video_intervals": len(ladders["video"]) - 1,
            "audio_intervals": len(ladders["audio"]) - 1,
            "shift_composition_verified": False,
        },
        "vsa": {
            **vsa,
            "backend": VSA_BACKEND,
            "requires_gate_weights": True,
            "keep_rule": "ceil",
            "keep_rule_proven": True,
            "keep_blocks_for_64_blocks": keep_blocks(64, contract.vsa_sparsity),
            "keep_blocks_note": (
                "kept key blocks per query block = ceil((1 - sparsity) * n) clamped "
                "to [1, n]; the H3 geometry has separate prefix and video regions, "
                "so the planner (vsa_h3_replay) computes the real counts"),
        },
        "availability": availability,
        "capability": capability.receipt(),
        "upstream_pins": {
            "vllm_omni_repo": VLLM_OMNI_REPO,
            "vllm_omni_commit": VLLM_OMNI_COMMIT,
            "fastvideo_kernel": f"fastvideo-kernel=={FASTVIDEO_KERNEL_VERSION}",
            "v2_native_vae_revision": V2_NATIVE_VAE_REVISION,
        },
        "official_npu_path": (
            "the pinned operator's forward_npu is plain dense SDPA and does not "
            "apply the learned compression gate, and the V2 serving check refuses "
            "to start without the fastvideo kernel; an NPU run must not be "
            "labelled FastH3 V2"),
        "requires_fastvideo_kernel": True,
        "planned": True,
        "executed": False,
        "weights_read": False,
        "network_used": False,
        "host_execution_required": True,
    }


def plan_from_checkpoint_root(
    model_root: Path | str,
    capability: SparseBackendCapability,
    **request: object,
) -> dict[str, object]:
    """Convenience: load a local checkpoint and plan its V2 launch."""
    checkpoint = load_private_checkpoint(model_root)
    plan = plan_v2_launch(checkpoint.contract, capability, **request)  # type: ignore[arg-type]
    plan["checkpoint_root"] = str(checkpoint.root)
    plan["checkpoint_native_vaes"] = dict(checkpoint.native_vaes)
    return plan


def refuse_dense_label(model_label: str) -> None:
    """Refuse presenting a dense run under the V2 identity."""
    lowered = str(model_label).lower()
    if "v2" in lowered and ("dense" in lowered or "sdpa" in lowered):
        raise ContractViolation(
            f"refusing to label {model_label!r}: a dense run is not the V2 "
            "release and must not be presented as one")


def dense_control_guidance() -> dict[str, object]:
    """Record the roadmap's allowed fallback: a *separate* V1 dense control.

    This lane does not implement that control because no V1 checkpoint contract
    is pinned in this repository; it only records the boundary so a dense run
    cannot be relabelled as FastH3 V2.
    """
    return {
        "allowed_alternative": "FastH3 V1 dense 4-step control, as a separate ID",
        "same_lane": False,
        "may_be_presented_as_v2": False,
        "blocked_reason": (
            "no FastH3 V1 checkpoint contract or revision is pinned in this "
            "repository; fabricating one would violate the roadmap's "
            "evidence-only rule"),
        "requirements": (
            "pin the V1 release revision and its own inference contract, then "
            "build it as its own lane with its own identity and acceptance"),
        "source": "docs/h3-910a-variant-roadmap.md line 32",
    }


def verify_plan_has_no_dense_fallback(plan: Mapping[str, object]) -> bool:
    """Assert a produced plan keeps the fail-closed sparse contract."""
    if plan.get("requires_trained_vsa") is not True:
        raise ContractViolation("plan does not require the trained VSA operator")
    if plan.get("dense_fallback_permitted") is not False:
        raise ContractViolation("plan permits a dense fallback")
    if plan.get("executed") is not False or plan.get("weights_read") is not False:
        raise ContractViolation("a planned launch must not claim execution or weight reads")
    service = plan.get("service_args") or {}
    backend = service.get("--diffusion-attention-backend")
    if str(backend).upper() != VSA_BACKEND:
        raise ContractViolation(f"plan backend {backend!r} is not {VSA_BACKEND}")
    return True


def plan_digest(plan: Mapping[str, object]) -> str:
    """Stable SHA-256 over the JSON plan for a receipt."""
    import hashlib

    payload = json.dumps(plan, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "CONTRACT_FILES",
    "OPTIONAL_CONTRACT_FILES",
    "PLANNED_TASK",
    "PrivateCheckpoint",
    "SparseBackendCapability",
    "VSA_ON_910A",
    "dense_control_guidance",
    "load_private_checkpoint",
    "plan_digest",
    "plan_from_checkpoint_root",
    "plan_v2_launch",
    "refuse_dense_label",
    "verify_plan_has_no_dense_fallback",
]