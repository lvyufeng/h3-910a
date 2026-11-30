#!/usr/bin/env python3
"""Bridge between the released Pika FL2VA wrapper contract and an H3 DiT forward.

What this owns
--------------
The *semantics* of ``pika_h3/core/wrapper.py``, verified against the pinned
source, expressed as a thin adapter around an injected DiT callable:

* ``x0 = x_t + sigma * v`` in FP32, cast once to the latent dtype — the released
  transformer predicts velocity ``v = x0 - eps``, not x0.
* Per-row conditioning timesteps: text and target rows inherit the video clean
  time; keyframe / visual-reference rows are pinned at ``max(t_video, 0.999)``;
  audio-reference rows are clean at ``1.0``.
* Reference augmentation noise at ``t = 0.999`` drawn **once per request** and
  cached on the entry, so every step sees the same noised anchors.
* The conditioning precision policy (``bf16_conditioning_v1`` for FL2VA,
  ``fp32_conditioning_v1`` for Ref2VA).

What this deliberately does NOT own
-----------------------------------
Row *ordering*. The released ``packing.py`` layout is not ported here, so the
caller supplies its own role→row-index mapping. Inventing an order would look
complete while being unverifiable against the release; the seam is therefore
explicit and the tests assert the bridge refuses to guess.

``MISSING`` in ``pika_tensor_runtime`` remains the authoritative list of what
still has to exist before a real sample can be produced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import pika_contract as contract
import pika_scheduler as scheduler
from pika_tensor_runtime import AUGMENTATION_SEED_OFFSET, TensorBackend

# Upstream ``G.KEYFRAME_NOISE_AUG``: anchors are noised to clean time 0.999.
KEYFRAME_NOISE_AUG = 0.999

# Roles a packed document contains. The *order* is the caller's layout; the
# bridge only decides which clean-time each role receives.
ROLE_TEXT = "text"
ROLE_CONDITION_VIDEO = "condition_video"
ROLE_CONDITION_AUDIO = "condition_audio"
ROLE_TARGET_VIDEO = "target_video"
ROLE_TARGET_AUDIO = "target_audio"
ROLES = (ROLE_TEXT, ROLE_CONDITION_VIDEO, ROLE_CONDITION_AUDIO, ROLE_TARGET_VIDEO, ROLE_TARGET_AUDIO)

# Latent field names that the precision policy treats as floating latents.
LATENT_FIELDS = frozenset({"latents", "video_latents", "audio_latents"})

POLICY_LATENT_DTYPE = {
    "bf16_conditioning_v1": "bfloat16",
    "fp32_conditioning_v1": "float32",
}


class BridgeError(RuntimeError):
    """The bridge was asked to do something the released contract does not define."""


@dataclass(frozen=True)
class RoleTimesteps:
    """Clean-time value for each row role at one step."""

    text: float
    condition_video: float
    condition_audio: float
    target_video: float
    target_audio: float

    def as_dict(self) -> dict[str, float]:
        return {
            ROLE_TEXT: self.text,
            ROLE_CONDITION_VIDEO: self.condition_video,
            ROLE_CONDITION_AUDIO: self.condition_audio,
            ROLE_TARGET_VIDEO: self.target_video,
            ROLE_TARGET_AUDIO: self.target_audio,
        }


def role_timesteps(video_sigma: float, audio_sigma: float) -> RoleTimesteps:
    """Map the step's sigmas to the per-role clean times.

    sigma is the noise level; the transformer is fed clean time ``1 - sigma``.
    """
    t_video = scheduler.timestep_from_sigma(video_sigma)
    t_audio = scheduler.timestep_from_sigma(audio_sigma)
    return RoleTimesteps(
        text=t_video,
        # Note the asymmetry: anchors are pinned to at least 0.999, i.e. almost
        # fully noised, regardless of how clean the target already is.
        condition_video=max(t_video, KEYFRAME_NOISE_AUG),
        # Audio references are clean, not noised.
        condition_audio=1.0,
        target_video=t_video,
        target_audio=t_audio,
    )


@dataclass
class RowTimesteps:
    """Flattened per-row timestep table in the caller's packed order."""

    unique_values: list[float]
    indices: list[int]
    role_values: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "unique_values": list(self.unique_values),
            "indices": list(self.indices),
            "role_values": dict(self.role_values),
        }


def assemble_row_timesteps(
    role_indices: Mapping[str, Sequence[int]],
    *,
    video_sigma: float,
    audio_sigma: float,
    total_rows: int | None = None,
) -> RowTimesteps:
    """Build the packed per-row timestep table from a caller-supplied layout.

    ``role_indices`` maps each role to the packed row indices it occupies. The
    bridge cannot derive this from the release because ``packing.py`` is not
    ported, so a missing or inconsistent mapping is an error rather than a guess.
    """
    unknown = sorted(set(role_indices) - set(ROLES))
    if unknown:
        raise BridgeError(f"unknown row roles {unknown}; expected a subset of {list(ROLES)}")
    roles = role_timesteps(video_sigma, audio_sigma).as_dict()
    values = roles
    seen = {role: sorted(int(i) for i in role_indices.get(role, ())) for role in ROLES}
    counts = [len(seen[role]) for role in ROLES]
    total = sum(counts) if total_rows is None else int(total_rows)
    if sum(counts) != total:
        raise BridgeError(
            f"role_indices cover {sum(counts)} rows but the document has {total}; "
            f"counts={dict(zip(ROLES, counts))}"
        )
    taken: dict[int, str] = {}
    for role in ROLES:
        for index in seen[role]:
            if index < 0 or index >= total:
                raise BridgeError(f"role {role!r} references row {index} outside [0, {total})")
            if index in taken:
                raise BridgeError(f"row {index} assigned to both {taken[index]!r} and {role!r}")
            taken[index] = role
    if len(taken) != total:
        missing = sorted(set(range(total)) - set(taken))
        raise BridgeError(f"rows without a role: {missing[:16]}{'…' if len(missing) > 16 else ''}")
    unique: list[float] = []
    indices: list[int] = []
    for index in range(total):
        value = values[taken[index]]
        if value not in unique:
            unique.append(value)
        indices.append(unique.index(value))
    return RowTimesteps(unique_values=unique, indices=indices, role_values=values)


def velocity_to_x0(x_t: Any, velocity: Any, sigma: float, backend: TensorBackend, *, dtype: str) -> Any:
    """``x0 = x_t + sigma * v`` in FP32, cast once (upstream wrapper)."""
    if tuple(backend.shape(x_t)) != tuple(backend.shape(velocity)):
        raise BridgeError(
            f"x_t and velocity shapes differ: {tuple(backend.shape(x_t))} vs {tuple(backend.shape(velocity))}"
        )
    sigma = float(sigma)
    # Rearranged as x_t*1 + v*sigma so it reuses the backend's FP32 blend path.
    return backend.affine(x_t, velocity, 1.0, sigma, dtype)


def noise_condition_latents(
    latents: Any,
    *,
    backend: TensorBackend,
    generator: Any = None,
    t: float = KEYFRAME_NOISE_AUG,
    dtype: str = "float32",
) -> Any:
    """Anchor augmentation: ``x = t*x0 + (1-t)*eps`` at ``t = 0.999``.

    Note the weight order is the **clean-time** convention, opposite to
    ``add_noise``: at ``t = 0.999`` the result is almost all noise.
    """
    t = float(t)
    if not 0.0 <= t <= 1.0:
        raise BridgeError(f"anchor clean time must be in [0, 1], got {t}")
    eps = backend.randn(backend.shape(latents), generator, dtype="float32")
    return backend.affine(latents, eps, t, 1.0 - t, dtype)


def scalar_sigma(value: Any, backend: TensorBackend, name: str) -> float:
    """Upstream ``_scalar_sigma``: one uniform timestep per modality.

    Also accepts a plain Python float: the scheduler passes sigmas as scalars,
    and a scalar is uniform by construction.
    """
    if not hasattr(value, "shape"):
        return float(value)
    shape = tuple(backend.shape(value))
    if len(shape) == 0:
        return float(backend.to_python(value))
    if shape[0] != 1:
        raise BridgeError(f"{name}: H3 packs one document per forward (batch must be 1), got {shape}")
    total = 1
    for dim in shape[1:]:
        total *= dim
    flat = [float(v) for v in backend.flatten(value)]
    if total > 1 and any(v != flat[0] for v in flat):
        raise BridgeError(f"{name}: H3 uses one timestep per modality; per-row sigmas must be equal")
    return flat[0]


@dataclass(frozen=True)
class PrecisionPlan:
    """Resolved conditioning precision and whether it matches the release."""

    policy: str
    prompt_dtype: str
    latent_dtype: str
    policy_latent_dtype: str
    stack_latent_dtype: str
    matches_release: bool
    deviation: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "prompt_dtype": self.prompt_dtype,
            "latent_dtype": self.latent_dtype,
            "policy_latent_dtype": self.policy_latent_dtype,
            "stack_latent_dtype": self.stack_latent_dtype,
            "matches_release": self.matches_release,
            "deviation": self.deviation,
        }


def resolve_precision(
    policy: str,
    *,
    stack_latent_dtype: str = "float16",
    prompt_dtype: str = "bfloat16",
    strict: bool = False,
) -> PrecisionPlan:
    """Resolve the conditioning precision and record any deviation from the release.

    The 910A stack runs FP16 matrices, while FL2VA conditions in BF16 and Ref2VA
    in FP32. That mismatch is a *declared deviation*, never a silent substitution:
    with ``strict=True`` it is an error.
    """
    if policy not in contract.NUMERICS_POLICIES:
        raise BridgeError(f"unknown numerics policy {policy!r}; expected one of {contract.NUMERICS_POLICIES}")
    policy_latent = POLICY_LATENT_DTYPE[policy]
    matches = policy_latent == stack_latent_dtype
    deviation = None
    if not matches:
        deviation = (
            f"release {policy} conditions latents in {policy_latent}; this stack runs {stack_latent_dtype}. "
            "Measured comparison plus an explicit decision is required before any quality claim."
        )
        if strict:
            raise BridgeError(f"strict precision: {deviation}")
    return PrecisionPlan(
        policy=policy,
        prompt_dtype=prompt_dtype,
        # The release casts latents to the policy dtype; the stack's latent dtype
        # is what actually flows, so report it separately rather than pretend.
        latent_dtype=policy_latent if matches else stack_latent_dtype,
        policy_latent_dtype=policy_latent,
        stack_latent_dtype=stack_latent_dtype,
        matches_release=matches,
        deviation=deviation,
    )


def apply_conditioning_precision(
    conditioning: Mapping[str, Any],
    plan: PrecisionPlan,
    backend: TensorBackend,
) -> dict[str, Any]:
    """Apply the policy to a conditioning dict (upstream ``prepare_conditioning``).

    ``prompt_embeds`` always goes to the prompt dtype. Under the FP32 policy the
    floating latent fields stay FP32; under the BF16 policy they follow the prompt
    dtype. Non-latent metadata keeps its own dtype.
    """
    result: dict[str, Any] = {}
    for key, value in conditioning.items():
        if value is None:
            result[key] = None
            continue
        if hasattr(value, "shape"):
            if key == "prompt_embeds":
                result[key] = backend.astype(value, plan.prompt_dtype)
            elif key in LATENT_FIELDS and policy_is_fp32(plan.policy):
                result[key] = backend.astype(value, "float32")
            elif policy_is_bf16(plan.policy):
                result[key] = backend.astype(value, plan.prompt_dtype)
            else:
                result[key] = value
            continue
        if isinstance(value, list):
            result[key] = [_apply_entry_precision(entry, plan, backend) for entry in value]
            continue
        result[key] = value
    return result


def _apply_entry_precision(entry: Any, plan: PrecisionPlan, backend: TensorBackend) -> Any:
    if not isinstance(entry, Mapping):
        return entry
    out: dict[str, Any] = {}
    for key, value in entry.items():
        if hasattr(value, "shape"):
            if policy_is_bf16(plan.policy):
                out[key] = backend.astype(value, plan.prompt_dtype)
            elif key in LATENT_FIELDS:
                out[key] = backend.astype(value, "float32")
            else:
                out[key] = value
        else:
            out[key] = value
    return out


def policy_is_bf16(policy: str) -> bool:
    return policy == "bf16_conditioning_v1"


def policy_is_fp32(policy: str) -> bool:
    return policy == "fp32_conditioning_v1"


@dataclass
class BridgeStepResult:
    """One bridge call's outputs and the metadata a receipt needs."""

    video_x0: Any
    audio_x0: Any
    sigma_video: float
    sigma_audio: float
    row_timesteps: RowTimesteps | None
    precision: PrecisionPlan | None
    notes: list[str] = field(default_factory=list)


class PikaH3Bridge:
    """Adapts an H3 DiT forward to the released wrapper's ``x0`` contract.

    ``dit_forward`` must accept ``hidden_states``, ``audio_hidden_states``,
    ``encoder_hidden_states``, ``timestep``, ``timestep_indices`` plus whatever
    packed-layout tensors the caller's implementation needs, and return
    ``(velocity_video_rows, velocity_audio_rows)``.
    """

    def __init__(
        self,
        dit_forward: Callable[..., tuple[Any, Any]],
        *,
        backend: TensorBackend,
        partition: str = contract.FL2VA,
        latent_dtype: str = "float16",
        prompt_dtype: str = "bfloat16",
        n_condition_video_rows: int = 0,
        n_condition_audio_rows: int = 0,
        strict_precision: bool = False,
        keyframe_noise_aug: float = KEYFRAME_NOISE_AUG,
        rows_to_external: Callable[[Any, Any], Any] | None = None,
    ) -> None:
        if partition != contract.FL2VA:
            raise BridgeError(
                f"this bridge implements the {contract.FL2VA!r} partition only; {partition!r} uses a different "
                "adapter and trunk and is not claimed here"
            )
        manifest = contract.load_manifest(partition)
        validated = contract.validate_manifest(manifest, partition)
        self.partition = partition
        self.dit_forward = dit_forward
        self.backend = backend
        self.manifest = manifest
        self.policy = validated["numerics_policy"]
        self.latent_dtype = latent_dtype
        self.precision = resolve_precision(
            self.policy,
            stack_latent_dtype=latent_dtype,
            prompt_dtype=prompt_dtype,
            strict=strict_precision,
        )
        self.n_condition_video_rows = int(n_condition_video_rows)
        self.n_condition_audio_rows = int(n_condition_audio_rows)
        self.keyframe_noise_aug = float(keyframe_noise_aug)
        # Upstream converts packed rows back to external latents before returning
        # (``video_rows_to_external`` / ``audio_rows_to_external`` inside
        # packing.py, which is NOT ported). Callers that hand back packed rows
        # must supply that conversion; the bridge will not guess it.
        self.rows_to_external = rows_to_external
        if self.n_condition_video_rows < 0 or self.n_condition_audio_rows < 0:
            raise BridgeError("condition row counts must be non-negative")
        # Anchor noise is drawn once per request and reused by every step.
        self._anchor_cache: dict[int, Any] = {}
        # Populated only when the bridge is used through ``as_generator()``.
        self.last_result: BridgeStepResult | None = None

    # ------------------------------------------------------------------ anchors
    def noise_anchor(self, latents: Any, *, generator: Any = None) -> Any:
        """Noise one anchor once, cache it by identity, reuse on every step."""
        key = id(latents)
        cached = self._anchor_cache.get(key)
        if cached is not None:
            return cached
        noised = noise_condition_latents(
            latents,
            backend=self.backend,
            generator=generator,
            t=self.keyframe_noise_aug,
            dtype=self.latent_dtype,
        )
        self._anchor_cache[key] = noised
        return noised

    def reset_anchor_cache(self) -> None:
        """New request: anchors must be re-noised, not carried over."""
        self._anchor_cache.clear()

    # ------------------------------------------------------------------- forward
    def __call__(
        self,
        *,
        noisy_image_or_video: Any,
        noisy_audio: Any,
        timestep: Any,
        audio_timestep: Any,
        conditional_dict: Mapping[str, Any] | None = None,
        row_timesteps: RowTimesteps | None = None,
        layout_inputs: Mapping[str, Any] | None = None,
        frozen_video_latents: Any = None,
        frozen_audio_latents: Any = None,
    ) -> BridgeStepResult:
        conditional = dict(conditional_dict or {})
        sigma_v = scalar_sigma(timestep, self.backend, "timestep")
        sigma_a = scalar_sigma(audio_timestep, self.backend, "audio_timestep")
        freeze_video = frozen_video_latents is not None
        freeze_audio = frozen_audio_latents is not None

        video_in = frozen_video_latents if freeze_video else noisy_image_or_video
        audio_in = frozen_audio_latents if freeze_audio else noisy_audio
        if video_in is None or audio_in is None:
            raise BridgeError("MiniMax-H3 always packs video AND audio rows; both branches are required")

        shaped = self.backend.shape(video_in)
        if len(shaped) < 5:
            raise BridgeError(
                f"video latents must be [B, F, C, H, W]; got shape {shaped}. A 4-D tensor means the packed-row "
                "form was passed where external latents were expected (or vice versa)."
            )

        # The model consumes clean times, not sigmas: upstream builds ``unique_t``
        # from exactly these role values and passes ``timestep_indices`` alongside.
        role_clean = role_timesteps(sigma_v, sigma_a)
        v_video, v_audio = self.dit_forward(
            hidden_states=video_in,
            audio_hidden_states=audio_in,
            encoder_hidden_states=conditional.get("prompt_embeds"),
            timestep=None if row_timesteps is None else row_timesteps.unique_values,
            timestep_indices=None if row_timesteps is None else row_timesteps.indices,
            role_timesteps=role_clean.as_dict(),
            **(dict(layout_inputs) if layout_inputs else {}),
        )
        # Condition rows are inputs, not predictions: drop them before converting.
        if self.n_condition_video_rows:
            v_video = self._slice_rows(v_video, self.n_condition_video_rows, "video")
        if self.n_condition_audio_rows:
            v_audio = self._slice_rows(v_audio, self.n_condition_audio_rows, "audio")
        # The released wrapper adds in ROW space and then unpacks. Adding in
        # external space is equivalent because both the add and the cast are
        # elementwise and the row<->external map is a pure permutation, but the
        # caller must still supply that map if it returns packed rows.
        v_video = self._to_external(v_video, video_in, "video")
        v_audio = self._to_external(v_audio, audio_in, "audio")

        notes: list[str] = []
        if freeze_video:
            video_x0 = video_in
            notes.append("video branch frozen at sigma 0 (v2a/a2v); no x0 conversion")
        else:
            video_x0 = velocity_to_x0(video_in, v_video, sigma_v, self.backend, dtype=self.latent_dtype)
        if freeze_audio:
            audio_x0 = audio_in
            notes.append("audio branch frozen at sigma 0; no x0 conversion")
        else:
            audio_x0 = velocity_to_x0(audio_in, v_audio, sigma_a, self.backend, dtype=self.latent_dtype)

        if self.precision.deviation:
            notes.append(f"declared precision deviation: {self.precision.deviation}")
        return BridgeStepResult(
            video_x0=video_x0,
            audio_x0=audio_x0,
            sigma_video=sigma_v,
            sigma_audio=sigma_a,
            row_timesteps=row_timesteps,
            precision=self.precision,
            notes=notes,
        )

    def _to_external(self, velocity: Any, reference: Any, what: str) -> Any:
        if tuple(self.backend.shape(velocity)) == tuple(self.backend.shape(reference)):
            return velocity
        if self.rows_to_external is None:
            raise BridgeError(
                f"{what} velocity has shape {tuple(self.backend.shape(velocity))} but the latents are "
                f"{tuple(self.backend.shape(reference))}. Upstream converts packed rows with "
                "video_rows_to_external/audio_rows_to_external in packing.py, which is not ported here; "
                "pass rows_to_external=... or return external-shaped velocity."
            )
        converted = self.rows_to_external(velocity, reference)
        if tuple(self.backend.shape(converted)) != tuple(self.backend.shape(reference)):
            raise BridgeError(
                f"rows_to_external returned {tuple(self.backend.shape(converted))} for {what}; "
                f"expected {tuple(self.backend.shape(reference))}"
            )
        return converted

    def _slice_rows(self, tensor: Any, count: int, what: str = "rows") -> Any:
        slicer = getattr(self.backend, "narrow_rows", None)
        if slicer is None:
            raise BridgeError(
                f"backend {getattr(self.backend, 'name', '?')!r} cannot drop {count} leading condition {what} rows; "
                "implement narrow_rows or pass pre-sliced velocities"
            )
        return slicer(tensor, count)

    # --------------------------------------------------------------- generator
    def as_generator(
        self,
        *,
        row_timesteps: RowTimesteps | None = None,
        layout_inputs: Mapping[str, Any] | None = None,
    ) -> Callable[..., tuple[Any, Any]]:
        """Return a callable with the released generator signature.

        ``pika_scheduler.run_renoise`` expects ``(x0_video, x0_audio)``; this
        adapter keeps ``__call__`` returning the richer ``BridgeStepResult`` while
        exposing the plain tuple the sampler consumes. The most recent result is
        retained on ``self.last_result`` for receipts.
        """
        self.last_result = None

        def generator(
            *,
            noisy_image_or_video: Any,
            conditional_dict: Mapping[str, Any] | None = None,
            timestep: Any,
            noisy_audio: Any,
            audio_timestep: Any,
            frozen_video_latents: Any = None,
            frozen_audio_latents: Any = None,
            **kwargs: Any,
        ) -> tuple[Any, Any]:
            result = self(
                noisy_image_or_video=noisy_image_or_video,
                noisy_audio=noisy_audio,
                timestep=timestep,
                audio_timestep=audio_timestep,
                conditional_dict=conditional_dict,
                row_timesteps=row_timesteps,
                layout_inputs=layout_inputs,
                frozen_video_latents=frozen_video_latents,
                frozen_audio_latents=frozen_audio_latents,
            )
            self.last_result = result
            return result.video_x0, result.audio_x0

        return generator

    # ------------------------------------------------------------------- report
    def describe(self) -> dict[str, Any]:
        return {
            "partition": self.partition,
            "release_id": self.manifest["release_id"],
            "policy": self.policy,
            "precision": self.precision.as_dict(),
            "latent_dtype": self.latent_dtype,
            "keyframe_noise_aug": self.keyframe_noise_aug,
            "n_condition_video_rows": self.n_condition_video_rows,
            "n_condition_audio_rows": self.n_condition_audio_rows,
            "owns_row_order": False,
            "owns_rows_to_external": self.rows_to_external is not None,
            "row_order_note": (
                "Upstream packing.py layout is not ported; the caller supplies role_indices. "
                "The bridge refuses to derive an order it cannot verify against the release."
            ),
        }