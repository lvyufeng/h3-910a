#!/usr/bin/env python3
"""FastH3 V2 eight-step T2VA contract: parse, validate, schedule, gates.

This is the lane's runnable checkpoint-contract parser.  It mirrors what the
pinned vLLM-Omni pipeline does with a *modular* FastH3 checkpoint:

    fastvideo_inference.json -> FastH3CheckpointSpec.from_metadata
    -> check_serving_contract(partition=fl2va, backend=FASTVIDEO_VSA, no topk)
    -> release_metadata() (partition/tasks/shifts/base_schedule)
    -> per-modality sigma ladders through the H3 time-shift map

and it refuses anything that is the Omni PDD-8 ref2va export.  It reads JSON
metadata only: no weights, no tensors, no network, no torch/numpy import.

Two facts are pinned *inferences*, not verified upstream behaviour, and are
marked as such:

``SCHEDULE_INTERPRETATION_VERIFIED = False``
    The pinned pipeline passes both the release's own boundary positions and the
    pinned shift scale into ``minimax_h3_time_shift_sigmas``.  The vendored body
    of that helper always applies ``f_s(u) = s*u / (1 + (s-1)*u)``, so this lane
    applies it to the release positions.  Confirm against the exact upstream
    ``time_request.py`` on the host before calling the ladder official.

``VSA_KEEP_ROUNDING``
    The checkpoint pins sparsity 0.8 and tile 64 but rejects a fixed top-k
    override, so the block count is derived upstream from sparsity and tile
    count.  The pinned text does not say how the result is rounded; this module
    exposes the rounding explicitly and never pretends one is verified.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

from upstream_contract import (
    BASE_MODEL_ID,
    PDD_DISCRIMINATORS,
    PDD_REJECTED_VALUES,
    V2_AUDIO_SHIFT,
    V2_CONTRACT_FILENAME,
    V2_MODEL_ID,
    V2_PROVENANCE_FILENAME,
    V2_RELEASE_METADATA,
    V2_REQUIRED_METADATA,
    V2_SIGMA_POSITIONS,
    V2_VIDEO_SHIFT,
    VSA_BACKEND,
    VSA_CHECKPOINT_BACKEND,
    VSA_910A_AVAILABLE,
    VSA_910A_BLOCKER,
)


class LaneError(RuntimeError):
    """Base class for every refusal in this lane."""


class ContractViolation(LaneError):
    """The metadata does not describe the FastH3 V2 eight-step T2VA release."""


class PddContractRejected(ContractViolation):
    """The metadata describes the Omni PDD-8 dense export, not FastH3 V2."""


class SparseBackendUnavailable(LaneError):
    """The trained VSA sparse execution is not available on the target."""


class DenseSubstitutionForbidden(LaneError):
    """Refusing to run this lane with dense attention instead of trained VSA."""


class ScheduleError(LaneError):
    """A sigma ladder cannot be derived from the requested positions."""


#: V2 uses eight real transformer forwards; ``num_inference_steps`` is that count.
V2_NUM_INFERENCE_STEPS: Final = 8

#: The only VSA policy the V2 checkpoint is trained with.
V2_VSA_SPARSITY: Final = 0.8
V2_VSA_TILE_SIZE: Final = 64

#: Guards for the derived block count; not an upstream-verified rounding rule.
VSA_KEEP_ROUNDINGS: Final[tuple[str, ...]] = ("ceil", "floor", "round_half_up")
VSA_KEEP_ROUNDING_UNVERIFIED: Final = True


# ---------------------------------------------------------------------------
# Metadata parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FastH3V2Contract:
    """Validated FastH3 V2 8-step T2VA checkpoint contract."""

    model_id: str
    schema_version: str
    dmd_denoising_steps: tuple[int, ...]
    transformer_forwards: int
    video_scheduler_shift: float
    audio_scheduler_shift: float
    guidance_scale: float
    attention_backend: str
    vsa_sparsity: float
    vsa_tile_size: int
    task: str

    # -- derived contract ---------------------------------------------------
    @property
    def partition(self) -> str:
        return "fl2va"

    @property
    def tasks(self) -> tuple[str, ...]:
        return ("t2va",)

    @property
    def sigma_positions(self) -> tuple[float, ...]:
        return V2_SIGMA_POSITIONS

    @property
    def num_inference_steps(self) -> int:
        """Real transformer forwards; the denoise loop runs len(sigmas)-1."""
        return self.transformer_forwards

    @property
    def vsa_backend(self) -> str:
        return VSA_BACKEND

    @property
    def checkpoint_attention_backend(self) -> str:
        return VSA_CHECKPOINT_BACKEND

    def release_metadata(self) -> dict[str, object]:
        """The pipeline schema, exactly as the upstream parser emits it."""
        return {
            "partition": self.partition,
            "tasks": list(self.tasks),
            "sigma_shift_scales": {"video": self.video_scheduler_shift,
                                   "audio": self.audio_scheduler_shift},
            "base_schedule": list(self.sigma_positions),
        }

    def sigma_ladders(self) -> dict[str, tuple[float, ...]]:
        """Video and audio ladders: shift applied to the release positions."""
        return {
            "video": time_shift_sigmas(self.sigma_positions, self.video_scheduler_shift),
            "audio": time_shift_sigmas(self.sigma_positions, self.audio_scheduler_shift),
        }

    def fingerprint(self) -> dict[str, object]:
        """Everything a receipt needs to identify this contract."""
        return {
            "model_id": self.model_id,
            "schema_version": self.schema_version,
            "task": self.task,
            "partition": self.partition,
            "transformer_forwards": self.transformer_forwards,
            "dmd_denoising_steps": list(self.dmd_denoising_steps),
            "video_scheduler_shift": self.video_scheduler_shift,
            "audio_scheduler_shift": self.audio_scheduler_shift,
            "guidance_scale": self.guidance_scale,
            "attention_backend": self.attention_backend,
            "vsa_sparsity": self.vsa_sparsity,
            "vsa_tile_size": self.vsa_tile_size,
        }


def _is_pdd_metadata(metadata: Mapping[str, object]) -> bool:
    """Mirror the pinned parser's PDD discriminator."""
    if metadata.get("pdd_steps") is not None:
        return True
    return metadata.get("schema") == PDD_REJECTED_VALUES["schema"]


def parse_v2_metadata(metadata: Mapping[str, object]) -> FastH3V2Contract:
    """Validate a decoded ``fastvideo_inference.json`` mapping for the V2 lane."""
    if not isinstance(metadata, Mapping):
        raise ContractViolation(
            f"fastvideo_inference.json must decode to a mapping, got {type(metadata).__name__}")
    if _is_pdd_metadata(metadata):
        raise PddContractRejected(
            "metadata describes the Omni PDD-8 dense export (pdd_steps/schema); "
            "this lane serves the FastH3 V2 8-step T2VA release, not PDD")
    present = [key for key in PDD_DISCRIMINATORS if metadata.get(key) is not None]
    if present:
        raise PddContractRejected(
            "PDD-only field(s) present in a V2 contract: " + ", ".join(sorted(present)))

    for key, expected in V2_REQUIRED_METADATA.items():
        actual = metadata.get(key)
        if actual != expected:
            raise ContractViolation(
                f"unsupported FastH3 contract: {key}={actual!r}, expected {expected!r}")

    steps = metadata["dmd_denoising_steps"]
    if not isinstance(steps, list) or not all(
            isinstance(value, int) and not isinstance(value, bool) for value in steps):
        raise ContractViolation(
            f"dmd_denoising_steps must be a list of plain ints, got {steps!r}")
    if list(steps) != list(V2_REQUIRED_METADATA["dmd_denoising_steps"]):
        raise ContractViolation(
            f"dmd_denoising_steps must be exactly "
            f"{V2_REQUIRED_METADATA['dmd_denoising_steps']}, got {list(steps)}")
    if str(metadata["task"]).lower() != "t2av":
        raise ContractViolation(
            f"FastH3 V2 is a pure-text T2VA release; task must be t2av, "
            f"got {metadata['task']!r}")
    if metadata["attention_backend"] != VSA_CHECKPOINT_BACKEND:
        raise ContractViolation(
            f"FastH3 V2 declares attention_backend={VSA_CHECKPOINT_BACKEND}, "
            f"got {metadata['attention_backend']!r}")
    if float(metadata["guidance_scale"]) != 1.0:
        raise ContractViolation("FastH3 V2 requires guidance_scale=1.0")

    contract = FastH3V2Contract(
        model_id=str(metadata["model_id"]),
        schema_version=str(metadata["schema_version"]),
        dmd_denoising_steps=tuple(int(value) for value in steps),
        transformer_forwards=int(metadata["transformer_forwards"]),
        video_scheduler_shift=float(metadata["video_scheduler_shift"]),
        audio_scheduler_shift=float(metadata["audio_scheduler_shift"]),
        guidance_scale=float(metadata["guidance_scale"]),
        attention_backend=str(metadata["attention_backend"]),
        vsa_sparsity=float(metadata["vsa_sparsity"]),
        vsa_tile_size=int(metadata["vsa_tile_size"]),
        task=str(metadata["task"]),
    )
    validate_v2_contract(contract)
    return contract


def validate_v2_contract(contract: FastH3V2Contract) -> None:
    """Cross-check the derived contract invariants (defensive, cheap)."""
    if contract.model_id != V2_MODEL_ID:
        raise ContractViolation(f"unexpected model_id {contract.model_id!r}")
    if contract.transformer_forwards != V2_NUM_INFERENCE_STEPS:
        raise ContractViolation(
            f"FastH3 V2 runs {V2_NUM_INFERENCE_STEPS} transformer forwards, got "
            f"{contract.transformer_forwards}")
    if (contract.video_scheduler_shift, contract.audio_scheduler_shift) != (
            V2_VIDEO_SHIFT, V2_AUDIO_SHIFT):
        raise ContractViolation(
            "FastH3 V2 requires video/audio scheduler shifts 10.0/3.0, got "
            f"{contract.video_scheduler_shift}/{contract.audio_scheduler_shift}")
    if contract.vsa_sparsity != V2_VSA_SPARSITY:
        raise ContractViolation(
            f"FastH3 V2 pins VSA sparsity={V2_VSA_SPARSITY}, got {contract.vsa_sparsity}")
    if contract.vsa_tile_size != V2_VSA_TILE_SIZE:
        raise ContractViolation(
            f"FastH3 V2 pins VSA tile size={V2_VSA_TILE_SIZE}, got "
            f"{contract.vsa_tile_size}")
    if contract.guidance_scale != 1.0:
        raise ContractViolation("FastH3 V2 requires guidance_scale=1.0")
    if contract.schema_version != V2_REQUIRED_METADATA["schema_version"]:
        raise ContractViolation(
            f"unexpected schema_version {contract.schema_version!r}")
    if contract.tasks != ("t2va",):
        raise ContractViolation(f"unexpected task list {contract.tasks!r}")


def load_v2_metadata_file(path: Path | str) -> FastH3V2Contract:
    """Parse a local ``fastvideo_inference.json``; never downloads anything."""
    path = Path(path)
    if not path.is_file():
        raise ContractViolation(f"metadata file not found: {path}")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractViolation(f"{path} is not valid JSON: {exc}") from exc
    return parse_v2_metadata(metadata)


def load_v2_checkpoint_root(model_root: Path | str) -> FastH3V2Contract:
    """Load the contract from the upstream file layout the pinned loader expects."""
    root = Path(model_root)
    contract = load_v2_metadata_file(root / V2_CONTRACT_FILENAME)
    require_v2_provenance(root)
    return contract


# ---------------------------------------------------------------------------
# Serving / request gates (mirror the pinned check_serving_contract/check_request)
# ---------------------------------------------------------------------------


def check_serving_contract(
    contract: FastH3V2Contract,
    *,
    partition: str,
    attention_backend: str,
    fastvideo_vsa_topk: int | None = None,
    lora_path: str | None = None,
    ring_degree: int = 1,
    allgather_degree: int = 1,
) -> dict[str, object]:
    """Apply the V2 serving gate; raise on every deviation the release rejects."""
    if partition != contract.partition:
        raise ContractViolation(
            f"FastH3 V2 requires --task-type fl2va, got {partition!r}")
    if lora_path:
        raise ContractViolation("FastH3 V2 is a full checkpoint; LoRA adapters are unsupported")
    if str(attention_backend).upper() != VSA_BACKEND:
        if str(attention_backend).upper() in {"TORCH_SDPA", "FLASH_ATTN", "FLASHINFER_ATTN",
                                              "AUTO", "DENSE", "SDPA"}:
            raise DenseSubstitutionForbidden(
                f"FastH3 V2 was trained with {VSA_BACKEND}; refusing dense backend "
                f"{attention_backend!r}. Running the V2 checkpoint dense would not be "
                "the trained model.")
        raise ContractViolation(
            f"FastH3 V2 requires --diffusion-attention-backend {VSA_BACKEND}, "
            f"got {attention_backend!r}")
    if fastvideo_vsa_topk is not None:
        raise ContractViolation(
            f"FastH3 V2 pins VSA sparsity={contract.vsa_sparsity:g}; remove the fixed "
            f"{'fastvideo_vsa_topk'} override")
    if int(ring_degree) != 1 or int(allgather_degree) != 1:
        raise ContractViolation(
            "FastH3 V2 supports local attention or pure Ulysses sequence parallelism "
            f"(ring_degree={ring_degree}, allgather_degree={allgather_degree})")
    return {
        "partition": partition,
        "attention_backend": VSA_BACKEND,
        "fastvideo_vsa_topk": None,
        "lora_path": None,
        "ring_degree": int(ring_degree),
        "allgather_degree": int(allgather_degree),
    }


def check_request_contract(
    contract: FastH3V2Contract,
    *,
    num_inference_steps: int | None = None,
    flow_shift: float | None = None,
    audio_flow_shift: float | None = None,
    guidance_scale: float | None = None,
    lora_request: object | None = None,
    timesteps: object | None = None,
    sigmas: object | None = None,
) -> dict[str, object]:
    """Apply the pinned per-request gate for the V2 release."""
    if lora_request is not None:
        raise ContractViolation("FastH3 V2 does not accept per-request LoRA adapters")
    if timesteps is not None or sigmas is not None:
        raise ContractViolation("FastH3 V2 does not accept custom timesteps or sigmas")
    steps = contract.num_inference_steps if num_inference_steps is None else int(
        num_inference_steps)
    if steps != contract.num_inference_steps:
        raise ContractViolation(
            f"FastH3 V2 requires num_inference_steps={contract.num_inference_steps}, "
            f"got {steps}")
    video_shift = contract.video_scheduler_shift if flow_shift is None else float(flow_shift)
    if video_shift != contract.video_scheduler_shift:
        raise ContractViolation(
            f"FastH3 V2 requires flow_shift={contract.video_scheduler_shift:g}, "
            f"got {video_shift:g}")
    audio_shift = (contract.audio_scheduler_shift if audio_flow_shift is None
                   else float(audio_flow_shift))
    if audio_shift != contract.audio_scheduler_shift:
        raise ContractViolation(
            f"FastH3 V2 requires audio_flow_shift={contract.audio_scheduler_shift:g}, "
            f"got {audio_shift:g}")
    guidance = contract.guidance_scale if guidance_scale is None else float(guidance_scale)
    if guidance != 1.0:
        raise ContractViolation(f"FastH3 V2 requires guidance_scale=1, got {guidance:g}")
    return {
        "num_inference_steps": steps,
        "flow_shift": video_shift,
        "audio_flow_shift": audio_shift,
        "guidance_scale": guidance,
    }


# ---------------------------------------------------------------------------
# Schedule: H3 rectified-flow time-shift ladder
# ---------------------------------------------------------------------------


def _shift_unit(value: float, shift_scale: float) -> float:
    """H3 rectified-flow time shift ``f_s(u) = s*u / (1 + (s-1)*u)``."""
    return shift_scale * value / (1.0 + (shift_scale - 1.0) * value)


def time_shift_sigmas(
    positions: Sequence[float],
    shift_scale: float,
    *,
    drop_consecutive_duplicates: bool = True,
) -> tuple[float, ...]:
    """Apply the H3 time shift to boundary positions and validate the ladder.

    Mirrors the vendored uniform-path helper: map every position through the
    shift, optionally fold consecutive duplicates (``unique_consecutive``), and
    require the ladder to end at exactly 0.0.  The shift is strictly increasing
    on [0, 1] for ``shift_scale > 0``, so the fold is a no-op for the V2
    positions; it is kept because the pinned helper does it.
    """
    scale = float(shift_scale)
    if not scale > 0:
        raise ScheduleError(f"shift_scale must be > 0, got {shift_scale!r}")
    values = [float(value) for value in positions]
    if len(values) < 2:
        raise ScheduleError(f"a sigma ladder needs at least two points, got {len(values)}")
    for value in values:
        if not 0.0 <= value <= 1.0:
            raise ScheduleError(f"positions must lie in [0, 1], got {value!r}")
    for left, right in zip(values, values[1:]):
        if left < right:
            raise ScheduleError(
                f"positions must be non-increasing, got {left!r} then {right!r}")
    if values[-1] != 0.0:
        raise ScheduleError(f"positions must end at 0.0, got {values[-1]!r}")

    shifted = [_shift_unit(value, scale) for value in values]
    if drop_consecutive_duplicates:
        folded: list[float] = []
        for value in shifted:
            if not folded or folded[-1] != value:
                folded.append(value)
        shifted = folded
    if shifted[-1] != 0.0:
        raise ScheduleError(f"shifted ladder must end at 0.0, got {shifted[-1]!r}")
    for left, right in zip(shifted, shifted[1:]):
        if drop_consecutive_duplicates:
            if not left > right:
                raise ScheduleError(
                    f"shifted ladder must be strictly decreasing, got {left!r} "
                    f"then {right!r}")
        elif not left >= right:
            raise ScheduleError(
                f"shifted ladder must be non-increasing, got {left!r} then {right!r}")
    return tuple(shifted)


def v2_sigma_ladders() -> dict[str, tuple[float, ...]]:
    """The ladders of the pinned V2 release (shift applied to its positions)."""
    return {
        "video": time_shift_sigmas(V2_SIGMA_POSITIONS, V2_VIDEO_SHIFT),
        "audio": time_shift_sigmas(V2_SIGMA_POSITIONS, V2_AUDIO_SHIFT),
    }


# ---------------------------------------------------------------------------
# VSA policy and block-count derivation
# ---------------------------------------------------------------------------


def keep_blocks(n_blocks: int, sparsity: float, rounding: str = "round_half_up") -> int:
    """Derive how many key/value blocks a query block keeps.

    The checkpoint pins sparsity and tile size and rejects a fixed top-k, so the
    count is ``(1 - sparsity) * n_blocks`` rounded somehow.  The pinned text does
    not specify the rounding, so it is a caller-visible argument and every result
    is at least 1 and at most ``n_blocks``.
    """
    if not isinstance(n_blocks, int) or isinstance(n_blocks, bool) or n_blocks <= 0:
        raise ContractViolation(f"n_blocks must be a positive int, got {n_blocks!r}")
    if not 0.0 <= float(sparsity) < 1.0:
        raise ContractViolation(f"sparsity must lie in [0, 1), got {sparsity!r}")
    exact = (1.0 - float(sparsity)) * n_blocks
    if rounding == "ceil":
        keep = int(exact) + (0 if exact == int(exact) else 1)
    elif rounding == "floor":
        keep = int(exact)
    elif rounding == "round_half_up":
        keep = int(exact // 1) + (1 if exact % 1 >= 0.5 else 0)
    else:
        raise ContractViolation(
            f"rounding must be one of {VSA_KEEP_ROUNDINGS}, got {rounding!r}")
    return max(1, min(n_blocks, keep))


def validate_vsa_policy(sparsity: float, tile_size: int) -> dict[str, object]:
    """Refuse any VSA policy other than the one the V2 release was trained with."""
    if float(sparsity) != V2_VSA_SPARSITY:
        raise ContractViolation(
            f"FastH3 V2 pins VSA sparsity={V2_VSA_SPARSITY}, got {sparsity!r}; a "
            "different ratio is a different (untrained) operator")
    if int(tile_size) != V2_VSA_TILE_SIZE:
        raise ContractViolation(
            f"FastH3 V2 pins VSA tile size={V2_VSA_TILE_SIZE}, got {tile_size!r}")
    if not 0.0 < float(sparsity) < 1.0:
        raise DenseSubstitutionForbidden(
            f"sparsity={sparsity!r} would make the operator dense")
    return {"vsa_sparsity": float(sparsity), "vsa_tile_size": int(tile_size),
            "topk_override": None}


def require_v2_provenance(model_root: Path | str) -> dict[str, object]:
    """Validate the V2 provenance file *offline*; never fetch the base model.

    The pinned loader resolves the frozen base VAEs from this file
    (``resolve_native_vaes``).  A planned loader must not download them, so this
    function only checks the pinned shape and returns the staging requirement.
    """
    root = Path(model_root)
    provenance_path = root / V2_PROVENANCE_FILENAME
    if not provenance_path.is_file():
        raise ContractViolation(
            f"FastH3 V2 requires {V2_PROVENANCE_FILENAME} pinning the base model "
            f"revision; missing at {provenance_path}")
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractViolation(f"{provenance_path} is not valid JSON: {exc}") from exc
    base = provenance.get("base_model")
    prefix = f"hf://{BASE_MODEL_ID}@"
    if not isinstance(base, str) or not base.startswith(prefix) or base == prefix:
        raise ContractViolation(
            f"FastH3 V2 provenance must pin a {BASE_MODEL_ID} base revision "
            f"(hf://{BASE_MODEL_ID}@<revision>), got {base!r}; the lane will not "
            "guess or download a base model")
    revision = base[len(prefix):]
    return {
        "base_model": BASE_MODEL_ID,
        "base_revision": revision,
        "vae_components_required": ["FL2VA/video_vae", "FL2VA/audio_vae"],
        "download_performed": False,
        "note": ("planned loader validates the pin only; staging the two VAE "
                 "components happens on the host that owns the checkpoint"),
    }


def target_vsa_availability(target: str = "910A") -> dict[str, object]:
    """Report whether trained VSA sparse execution exists on the target."""
    normalized = str(target).strip().lower()
    if normalized in {"910a", "ascend910a", "910a-generation"}:
        return {"target": "910A", "backend": VSA_BACKEND,
                "trained_vsa_available": VSA_910A_AVAILABLE,
                "fail_closed": not VSA_910A_AVAILABLE,
                "reason": VSA_910A_BLOCKER}
    return {"target": normalized, "backend": VSA_BACKEND,
            "trained_vsa_available": None, "fail_closed": True,
            "reason": ("this lane only records 910A availability; another target "
                       "needs its own measured capability record")}


def require_sparse_execution(
    *,
    target: str = "910A",
    backend_available: bool | None = None,
    implementation_sha256: str | None = None,
) -> dict[str, object]:
    """Fail closed unless trained VSA execution is actually present.

    A caller's ``backend_available=True`` can never upgrade a target this
    repository has measured as unavailable: 910A is refused even when the flag is
    set, so the fail-closed property cannot be bypassed by a configuration
    mistake.  For other targets the flag must still come with a recorded
    implementation digest, and there is deliberately no dense fallback.
    """
    availability = target_vsa_availability(target)
    recorded = availability["trained_vsa_available"]
    if recorded is False:
        raise SparseBackendUnavailable(
            f"{VSA_BACKEND} trained sparse execution is unavailable for target "
            f"{availability['target']!r}: {availability['reason']}. The lane fails "
            "closed; it never substitutes dense attention.")
    available = recorded if backend_available is None else bool(backend_available)
    if not available:
        raise SparseBackendUnavailable(
            f"{VSA_BACKEND} trained sparse execution is unavailable for target "
            f"{availability['target']!r}: {availability['reason']}. The lane fails "
            "closed; it never substitutes dense attention.")
    if not implementation_sha256:
        raise SparseBackendUnavailable(
            f"{VSA_BACKEND} availability was claimed for {availability['target']!r} "
            "without a recorded implementation SHA-256; refusing an unproven claim")
    return {"target": availability["target"], "backend": VSA_BACKEND,
            "trained_vsa_available": True,
            "implementation_sha256": implementation_sha256,
            "dense_fallback": False}


__all__ = [
    "ContractViolation",
    "DenseSubstitutionForbidden",
    "FastH3V2Contract",
    "LaneError",
    "PddContractRejected",
    "ScheduleError",
    "SparseBackendUnavailable",
    "V2_NUM_INFERENCE_STEPS",
    "V2_VSA_SPARSITY",
    "V2_VSA_TILE_SIZE",
    "VSA_KEEP_ROUNDINGS",
    "VSA_KEEP_ROUNDING_UNVERIFIED",
    "check_request_contract",
    "check_serving_contract",
    "keep_blocks",
    "load_v2_checkpoint_root",
    "load_v2_metadata_file",
    "parse_v2_metadata",
    "require_sparse_execution",
    "require_v2_provenance",
    "target_vsa_availability",
    "time_shift_sigmas",
    "v2_sigma_ladders",
    "validate_v2_contract",
    "validate_vsa_policy",
]