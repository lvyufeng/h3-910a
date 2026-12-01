#!/usr/bin/env python3
"""Isolated private-runtime binding for the exact Larry v4 six-step candidate.

This module is the *wiring* layer that composes already-audited pieces into one
runnable, self-checking request path. It adds no new numerics of its own:

* release identity comes from :mod:`community_contract` (``LARRY``),
* the 259-projection activation bypass comes from :mod:`larry_bypass`
  (``install`` / ``BypassInstallation``),
* the six-step dual-clock sampler and native packed-row bridge come from
  :mod:`larry_native_denoise` (``Request`` / ``Layout`` / ``bind_native_branch`` /
  ``denoise_request`` / ``noise_from_latents``),
* the pinned vendor arithmetic comes from :mod:`larry_sampler`.

What this file actually contributes:

1. **Release and response pins.** A :class:`ReleasePin` that refuses any alias,
   digest or size other than the audited artefact, and a :class:`ResponsePin`
   that validates the *returned receipt* — six evaluations, the pinned sigma
   ladders, half state dtype, the ``seed``/``seed+1`` generator split, anchors
   bitwise preserved, and the three "not verified" flags still false.
2. **Same-request native branch derivation.** One runtime is bound to exactly one
   native branch instance and one layout fingerprint; handing it a second
   request's branch (or a rebuilt layout) is refused instead of silently
   denoising the wrong packing.
3. **The correct local noise stream.** ``seed`` for video and ``seed+1`` for
   audio, from two *independent* device generators, drawn in the released
   external latent shape and only then patchified. Drawing packed rows directly
   would consume a different stream, so it is not offered.
4. **A single-true-layer canary and a patch-installer syntax proof**, so a host
   run can prove the hook actually executes on a real module before trusting a
   whole pipeline.
5. **Hard refusal to overclaim.** There is no flag in this file that turns
   ``full_av_verified``, ``precision_claimed`` or ``pipeline_verified`` true.

Not done here, by design: no model load, no weight/media access, no live-runtime
edit, no monkeypatch of production, no CPU offload, no removal of the existing
half/finite guards, and no audio/video quality or precision claim.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

import community_contract as CC
import larry_bypass as LB
import larry_native_denoise as ND
import larry_sampler as VS

#: The only release this runtime will bind.
PINNED_ALIAS = CC.LARRY.alias
PINNED_SHA256 = CC.LARRY.sha256
PINNED_SIZE = CC.LARRY.size
PINNED_PROJECTIONS = 259
EVALUATIONS = 6
STATE_DTYPE_BY_PRECISION = {"fp16-candidate": "float16", "bf16-reference": "bfloat16"}

#: Fields the returned receipt must carry, and the values that make it honest.
RESPONSE_REQUIRED = (
    "alias",
    "task",
    "evaluations",
    "scheduler",
    "video_sigmas",
    "audio_sigmas",
    "raw_contract",
    "sampler_velocity_contract",
    "noise_mode",
    "rng_device",
    "video_seed",
    "audio_seed",
    "precision",
    "calls",
    "anchors_bitwise_preserved",
    "native_model_bound",
    "full_pipeline_or_video_verified",
)

#: Claims this runtime must never assert without a separate measurement.
FORBIDDEN_CLAIMS = {
    "full_pipeline_or_video_verified": (
        "a request-scoped denoise is not a pipeline run, a decoded video, or an A/V check"
    ),
    "cuda_bf16_rng_identity_claimed": (
        "device RNG streams are not the CUDA/BF16 reference stream; parity must be measured"
    ),
    "native_x0_scheduler_used": "the native x0/Euler scheduler is not this path",
    "flashgen_or_hf_fallback": "no student/FlashGen or HF fallback may be used",
}


class LarryRuntimeError(RuntimeError):
    """The private runtime was asked to do something it cannot verify."""


class RngParityNotClaimed(LarryRuntimeError):
    """Raised when a caller asks this runtime to certify RNG parity."""


# ------------------------------------------------------------------ release pin
@dataclass(frozen=True)
class ReleasePin:
    """The audited artefact identity, plus the fields a runtime binds against."""

    alias: str
    repository: str
    revision: str
    filename: str
    sha256: str
    size: int
    partition: str
    tasks: tuple[str, ...]

    @classmethod
    def from_contract(cls) -> "ReleasePin":
        release = CC.LARRY
        return cls(
            alias=release.alias,
            repository=release.repository,
            revision=release.revision,
            filename=release.filename,
            sha256=release.sha256,
            size=release.size,
            partition=release.partition,
            tasks=tuple(release.tasks),
        )

    def require(self, *, alias: str, sha256: str, size: int) -> "ReleasePin":
        """Fail closed unless the caller supplies the audited release verbatim."""
        expected = self
        if alias != expected.alias:
            raise LarryRuntimeError(f"release alias {alias!r} is not the audited {expected.alias!r}")
        if sha256 != expected.sha256:
            raise LarryRuntimeError("release digest differs from the audited artefact")
        if int(size) != expected.size:
            raise LarryRuntimeError("release size differs from the audited artefact")
        return expected

    def summary(self) -> dict:
        return {
            "alias": self.alias,
            "repository": self.repository,
            "revision": self.revision,
            "filename": self.filename,
            "sha256": self.sha256,
            "size": self.size,
            "partition": self.partition,
            "tasks": list(self.tasks),
        }


# ----------------------------------------------------------------- response pin
@dataclass(frozen=True)
class ResponsePin:
    """What a correct Larry request receipt must say, and must not claim."""

    alias: str = PINNED_ALIAS
    evaluations: int = EVALUATIONS
    scheduler: str = ND.BRIDGE_SCHEDULER
    raw_contract: str = ND.RAW_CONTRACT
    sampler_velocity_contract: str = VS.CONTRACT
    video_sigmas: tuple[float, ...] = ND.VIDEO_SIGMAS
    audio_sigmas: tuple[float, ...] = ND.AUDIO_SIGMAS

    def validate(self, receipt: dict) -> dict:
        """Validate one receipt; returns a normalized copy or raises."""
        if not isinstance(receipt, dict):
            raise LarryRuntimeError("denoise receipt must be a mapping")
        missing = [key for key in RESPONSE_REQUIRED if key not in receipt]
        if missing:
            raise LarryRuntimeError(f"denoise receipt is missing {missing}")
        if receipt["alias"] != self.alias:
            raise LarryRuntimeError(f"receipt alias {receipt['alias']!r} is not the pinned release")
        if int(receipt["evaluations"]) != self.evaluations:
            raise LarryRuntimeError(
                f"receipt performed {receipt['evaluations']} evaluations, pinned contract is {self.evaluations}"
            )
        if len(receipt["calls"]) != self.evaluations:
            raise LarryRuntimeError("receipt call log disagrees with its evaluation count")
        if receipt["scheduler"] != self.scheduler:
            raise LarryRuntimeError("receipt scheduler is not the pinned dual-clock Euler bridge")
        if receipt["raw_contract"] != self.raw_contract:
            raise LarryRuntimeError("receipt did not consume raw positive native logits")
        if receipt["sampler_velocity_contract"] != self.sampler_velocity_contract:
            raise LarryRuntimeError("receipt sampler velocity contract differs from the pinned slope-scaled one")
        if tuple(receipt["video_sigmas"]) != tuple(self.video_sigmas):
            raise LarryRuntimeError("video sigma ladder differs from the pinned six-step ladder")
        if tuple(receipt["audio_sigmas"]) != tuple(self.audio_sigmas):
            raise LarryRuntimeError("audio sigma ladder differs from the pinned dual-clock ladder")
        precision = receipt["precision"]
        if precision not in STATE_DTYPE_BY_PRECISION:
            raise LarryRuntimeError(f"receipt precision lane {precision!r} is not supported")
        if (int(receipt["video_seed"]), int(receipt["audio_seed"])) != (
            int(receipt["video_seed"]),
            int(receipt["video_seed"]) + 1,
        ):
            raise LarryRuntimeError("Larry noise uses seed and seed+1, never native same-seed audio")
        if not receipt["anchors_bitwise_preserved"]:
            raise LarryRuntimeError("condition/reference anchors changed during the request")
        if not receipt["native_model_bound"]:
            raise LarryRuntimeError("receipt was produced without a bound native model")
        for claim, reason in FORBIDDEN_CLAIMS.items():
            if claim in receipt and receipt[claim] not in (False, None):
                raise LarryRuntimeError(f"receipt asserts {claim!r}; {reason}")
        return dict(receipt)


RESPONSE = ResponsePin()


# ------------------------------------------------------------------ noise source
class SeededTorchOps(ND.TorchOps):
    """TorchOps plus the two RNG primitives the seeded stream needs.

    Verified on the 910A host: ``torch.Generator`` accepts ``0``,
    ``torch.device("npu:0")`` and ``"npu"`` as the same logical device 0 and
    produces identical FP16 words, so the caller's explicit ``rng_device`` is
    passed through unchanged rather than normalised behind its back.
    """

    def generator(self, seed: int, device=None):
        # One generator per role, created from the request seed, never continued
        # across roles: the audio stream is seed+1, not the video stream's tail.
        kwargs = {} if device is None else {"device": device}
        generator = self.torch.Generator(**kwargs)
        return generator.manual_seed(int(seed))

    def randn(self, shape, generator, *, dtype, device):
        return self.torch.randn(tuple(int(v) for v in shape), generator=generator, dtype=dtype, device=device)


def device_label(rng_device) -> str:
    """A non-empty receipt label for an explicitly chosen RNG device.

    ``0`` is logical device 0 and is valid for ``torch.Generator``, but it is
    falsy, and the pinned receipt validator treats an empty label as "no
    provenance". The generator keeps the caller's exact value; only the recorded
    label is normalised so device 0 is not mistaken for "unspecified".
    """
    if rng_device is None or rng_device == "":
        raise LarryRuntimeError(
            "the RNG device must be named explicitly (0 is logical device 0, not 'unspecified')"
        )
    if isinstance(rng_device, bool):
        raise LarryRuntimeError("a boolean is not an RNG device")
    if isinstance(rng_device, int):
        return f"logical-device:{rng_device}"
    text = str(rng_device)
    return text if text else f"logical-device:{rng_device!r}"


def seeded_noise(
    request,
    *,
    ops,
    video_latent_shape,
    audio_latent_shape,
    provenance: str,
    rng_device: str,
    mode: str = "device-seeded-candidate",
):
    """Draw video with ``seed`` and audio with ``seed+1``, then pack exactly.

    The draw happens in the **released external latent shape** and is then
    patchified by ``noise_from_latents``; drawing packed rows directly would
    consume a different stream. RNG *implementation* parity is not claimed and
    cannot be turned on here.
    """
    request.validate()
    state_dtype = STATE_DTYPE_BY_PRECISION.get(request.precision)
    if state_dtype is None:
        raise LarryRuntimeError(f"precision lane {request.precision!r} has no declared state dtype")
    if not provenance:
        raise LarryRuntimeError("an explicit noise provenance string is required")
    if rng_device is None or rng_device == "":
        raise LarryRuntimeError(
            "the RNG device must be named explicitly (0 is logical device 0, not 'unspecified')"
        )
    # Both generators are created explicitly on the requested RNG device; on
    # 910A ``0``/``torch.device("npu:0")``/``"npu"`` are the same logical device 0.
    video_generator = ops.generator(request.seed, rng_device)
    audio_generator = ops.generator(request.seed + 1, rng_device)
    if video_generator is audio_generator:
        raise LarryRuntimeError("video and audio must not share one generator instance")
    dtype = {"float16": ops.torch.float16, "bfloat16": ops.torch.bfloat16}[state_dtype]
    video_latent = ops.randn(video_latent_shape, video_generator, dtype=dtype, device=rng_device)
    audio_latent = ops.randn(audio_latent_shape, audio_generator, dtype=dtype, device=rng_device)
    video_rows, audio_rows, receipt = ND.noise_from_latents(
        video_latent,
        audio_latent,
        request=request,
        provenance=provenance,
        mode=mode,
        rng_device=device_label(rng_device),
        ops=ops,
    )
    if receipt.video_seed != request.seed or receipt.audio_seed != request.seed + 1:
        raise LarryRuntimeError("packed noise receipt does not carry the seed/seed+1 split")
    return video_rows, audio_rows, receipt


# ------------------------------------------------------------- private runtime
#: Attributes the pinned ``MiniMaxH3DenoiseBranch`` must expose for this runtime.
#: Verified against denoise_loop_old.py: host-side ``img_pos``/``audio_pos``/
#: ``update_mask``/``audio_update_mask`` plus ``token_tags_dev`` and the two
#: extents. A name drift here is a hard failure, not a silent fallback.
PINNED_BRANCH_ATTRIBUTES = (
    "seq_len",
    "used_len",
    "img_pos",
    "audio_pos",
    "update_mask",
    "audio_update_mask",
    "token_tags_dev",
)


def assert_branch_surface(branch) -> None:
    """Fail closed unless the object really is the pinned branch surface."""
    missing = [name for name in PINNED_BRANCH_ATTRIBUTES if not hasattr(branch, name)]
    if missing:
        raise LarryRuntimeError(
            f"native branch is missing {missing}; the pinned MiniMaxH3DenoiseBranch exposes "
            f"{list(PINNED_BRANCH_ATTRIBUTES)}"
        )


def assert_pinned_native_sources(model_class=None, branch_class=None, *, require_classes=False) -> dict:
    """Check the actual audited source files against the tracked pins.

    Mirrors ``larry_native_denoise.bind_native_branch``'s own pin check so a
    caller can prove the pin *before* building a model. ``require_classes=False``
    returns the pins without a file check when the classes are not importable
    (e.g. on a host with no vLLM tree).
    """
    import hashlib
    import inspect
    from pathlib import Path as _Path

    if branch_class is None or model_class is None:
        if require_classes:
            raise LarryRuntimeError("both the model and branch classes are required for a source pin")
        return {"checked": False, "reason": "classes not supplied", "pins": dict(ND.NATIVE_PINS)}
    # Only the real vLLM tree can be pinned; a stand-in class must say so rather
    # than pass a check it never underwent.
    for name, klass in (("transformer", model_class), ("branch", branch_class)):
        if not str(getattr(klass, "__module__", "")).startswith("vllm_omni"):
            return {
                "checked": False,
                "reason": f"{name} class {klass!r} is not from the pinned vllm_omni tree",
                "pins": dict(ND.NATIVE_PINS),
            }
    observed = {}
    for name, klass in (("transformer", model_class), ("branch", branch_class)):
        try:
            path = inspect.getsourcefile(klass)
        except TypeError as error:  # class reports itself as builtin: no auditable file
            raise LarryRuntimeError(f"cannot locate the audited source file for {name}: {error}") from error
        if path is None:
            raise LarryRuntimeError(f"cannot locate the audited source file for {name}")
        digest = hashlib.sha256(_Path(path).read_bytes()).hexdigest()
        if digest != ND.NATIVE_PINS[name]:
            raise LarryRuntimeError(
                f"native {name} source {path} differs from the audited pin; re-audit instead of fallback"
            )
        observed[name] = digest
    return {"checked": True, "pins": observed}


@dataclass(frozen=True)
class BranchFingerprint:
    """Identity of the one native branch this runtime is allowed to denoise."""

    seq_len: int
    used_len: int
    video_positions: tuple[int, ...]
    audio_positions: tuple[int, ...]
    token_tags: tuple[int, ...]

    @classmethod
    def of(cls, branch, ops) -> "BranchFingerprint":
        """Fingerprint the REAL ``MiniMaxH3DenoiseBranch`` surface.

        Positions/masks are read from the branch's host-side tensors
        (``img_pos``/``audio_pos``/``update_mask``/``audio_update_mask``), which
        the pinned class keeps deliberately off-device so a request never pays a
        device sync for them. ``token_tags`` exists only in its device form
        (``token_tags_dev``), matching what ``bind_native_branch`` already reads.
        """
        assert_branch_surface(branch)
        return cls(
            seq_len=int(branch.seq_len),
            used_len=int(branch.used_len),
            video_positions=ops.sequence(branch.img_pos),
            audio_positions=ops.sequence(branch.audio_pos),
            token_tags=ops.sequence(branch.token_tags_dev),
        )

    def describe(self) -> dict:
        return {
            "seq_len": self.seq_len,
            "used_len": self.used_len,
            "video_rows": len(self.video_positions),
            "audio_rows": len(self.audio_positions),
        }


class PrivateRuntime:
    """One released Larry request bound to one verified native branch."""

    def __init__(self, *, request, model, branch, installation, call, layout, ops, fingerprint, source_pin=None):
        self.request = request
        self.model = model
        self.branch = branch
        self.installation = installation
        self.call = call
        self.layout = layout
        self.ops = ops
        self.fingerprint = fingerprint
        self.source_pin = source_pin or {"checked": False, "reason": "runtime built without bind()"}
        self.restored = False
        self._noise: tuple | None = None
        self._result: tuple | None = None

    # -- construction ---------------------------------------------------
    @classmethod
    def bind(cls, model, branch, *, installation, request, alias=None, sha256=None, size=None, ops=None):
        """Bind release + bypass + branch, or fail before any request runs."""
        release = ReleasePin.from_contract()
        if alias is not None or sha256 is not None or size is not None:
            release.require(
                alias=alias if alias is not None else release.alias,
                sha256=sha256 if sha256 is not None else release.sha256,
                size=size if size is not None else release.size,
            )
        if request.alias != release.alias:
            raise LarryRuntimeError("request alias is not the pinned release")
        if installation is None:
            raise LarryRuntimeError("an independently installed 259-projection bypass is required")
        if getattr(installation, "restored", False):
            raise LarryRuntimeError("bypass installation was already restored")
        if len(getattr(installation, "bindings", ())) != PINNED_PROJECTIONS:
            raise LarryRuntimeError(
                f"expected exactly {PINNED_PROJECTIONS} bound projections, "
                f"got {len(getattr(installation, 'bindings', ()))}"
            )
        ops = SeededTorchOps() if ops is None else ops
        if not hasattr(ops, "generator"):
            raise LarryRuntimeError(
                "the runtime needs an RNG-capable ops (SeededTorchOps); ND.TorchOps has no generator "
                "and would make prepare_noise fail later instead of here"
            )
        assert_branch_surface(branch)
        source_pin = assert_pinned_native_sources(type(model), type(branch))
        call, layout = ND.bind_native_branch(model, branch, request=request, installation=installation, ops=ops)
        fingerprint = BranchFingerprint.of(branch, ops)
        return cls(
            request=request,
            model=model,
            branch=branch,
            installation=installation,
            call=call,
            layout=layout,
            ops=ops,
            fingerprint=fingerprint,
            source_pin=source_pin,
        )

    # -- same-request guard ---------------------------------------------
    def describe(self) -> dict:
        return {
            "alias": self.request.alias,
            "task": self.request.task,
            "seed": self.request.seed,
            "precision": self.request.precision,
            "evaluations": self.request.evaluations,
            "branch": self.fingerprint.describe(),
            "noise_ready": self._noise is not None,
            "ran": self._result is not None,
            "restored": self.restored,
        }

    def require_same_branch(self, branch) -> None:
        """Refuse a second branch: one runtime owns one request's packing."""
        if branch is not self.branch:
            raise LarryRuntimeError(
                "this runtime is bound to a different native branch; a second request must "
                "create its own runtime rather than reuse this packing"
            )
        other = BranchFingerprint.of(branch, self.ops)
        if other != self.fingerprint:
            raise LarryRuntimeError("the bound branch layout changed under the runtime")

    # -- noise -----------------------------------------------------------
    def prepare_noise(self, *, video_latent_shape, audio_latent_shape, provenance, rng_device, mode="device-seeded-candidate"):
        if self.restored:
            raise LarryRuntimeError("runtime was restored; bind a new one")
        self._noise = seeded_noise(
            self.request,
            ops=self.ops,
            video_latent_shape=video_latent_shape,
            audio_latent_shape=audio_latent_shape,
            provenance=provenance,
            rng_device=rng_device,
            mode=mode,
        )
        return self._noise

    # -- run -------------------------------------------------------------
    def run(self, *, video_rows=None, audio_rows=None, noise_receipt=None, progress=None, cancel=None):
        """Run the six pinned evaluations and validate the returned receipt."""
        if self.restored:
            raise LarryRuntimeError("runtime was restored; bind a new one")
        if video_rows is None or audio_rows is None:
            if self._noise is None:
                raise LarryRuntimeError(
                    "no noise supplied and none prepared; callers must provide exact seeds+values, "
                    "never a native _initial_noise fallback"
                )
            video_rows, audio_rows, noise_receipt = self._noise
        elif noise_receipt is None:
            raise LarryRuntimeError(
                "caller-supplied rows require an explicit NoiseReceipt; unprovenanced noise is refused"
            )
        out = ND.denoise_request(
            self.call,
            request=self.request,
            layout=self.layout,
            initial_video_rows=video_rows,
            initial_audio_rows=audio_rows,
            noise_receipt=noise_receipt,
            ops=self.ops,
            progress=progress,
            cancel=cancel,
        )
        video, audio, receipt = out
        validated = RESPONSE.validate(receipt)
        if validated["precision"] != self.request.precision:
            raise LarryRuntimeError("receipt precision lane differs from the bound request")
        self._result = (video, audio, validated)
        return video, audio, validated

    # -- teardown --------------------------------------------------------
    def restore(self) -> dict:
        if self.restored:
            raise LarryRuntimeError("installation already restored")
        stats = self.installation.restore()
        self.restored = True
        return {
            "restored": True,
            "installer": stats,
            "runtime": self.describe(),
        }

    # -- honest status ---------------------------------------------------
    def status(self) -> dict:
        return {
            "release": ReleasePin.from_contract().summary(),
            "request": {
                "alias": self.request.alias,
                "task": self.request.task,
                "seed": self.request.seed,
                "precision": self.request.precision,
                "evaluations": self.request.evaluations,
            },
            "branch": self.fingerprint.describe(),
            "projections_bound": len(self.installation.bindings),
            "full_av_verified": False,
            "pipeline_verified": False,
            "precision_claimed": False,
            "rng_parity_claimed": False,
            "canary_layers_verified": 0,
            "native_source_pin": dict(self.source_pin),
            "scope": "request-scoped native denoise wiring only",
        }


# ------------------------------------------------------------------- canary
def canary_single_layer(model, installation, module_name, layer_input, *, ops=None) -> dict:
    """Execute one *true* patched layer twice (baseline vs candidate) and diff it.

    This proves the hook runs inside a real module forward — nothing about the
    model, the sampler, or precision. The module's forward is put back to the
    candidate binding afterwards, so the installation stays usable.
    """
    if installation is None or getattr(installation, "restored", False):
        raise LarryRuntimeError("live installation required for the layer canary")
    binding = next((b for b in installation.bindings if b.plan.module == module_name), None)
    if binding is None:
        raise LarryRuntimeError(f"{module_name!r} is not one of the {PINNED_PROJECTIONS} bound projections")
    module = model.get_submodule(module_name)
    if module is not binding.module:
        raise LarryRuntimeError("canary target is not the module the installation patched")
    if module.forward is not binding.replacement:
        raise LarryRuntimeError("canary target forward is not the installed candidate")
    ops = ND.TorchOps() if ops is None else ops
    candidate = binding.replacement(layer_input)
    try:
        module.forward = binding.original
        baseline = module.forward(layer_input)
    finally:
        module.forward = binding.replacement
    if module.forward is not binding.replacement:
        raise LarryRuntimeError("canary failed to restore the installed candidate forward")
    candidate_bits = ops.digest(candidate)
    baseline_bits = ops.digest(baseline)
    finite_check = getattr(ops, "is_finite", None)
    return {
        "module": module_name,
        "role": binding.plan.role,
        "rank": binding.plan.rank,
        "candidate_sha256": candidate_bits,
        "baseline_sha256": baseline_bits,
        "candidate_differs_from_baseline": candidate_bits != baseline_bits,
        "candidate_finite": None if finite_check is None else bool(finite_check(candidate)),
        "baseline_finite": None if finite_check is None else bool(finite_check(baseline)),
        "precision_claimed": False,
        "full_model_or_av_verified": False,
        "elements": len(getattr(candidate, "values", ())),
    }


# ------------------------------------------------------- installer syntax proof
#: The only edits a private installer may make, named rather than applied.
INSTALLER_POINTS = (
    ("vllm_omni.diffusion.models.minimax_h3.denoise_loop", "minimax_h3_denoise_loop", "larry_six_step_callback"),
    ("vllm_omni.diffusion.models.minimax_h3.pipeline", "MiniMaxH3Pipeline.diffuse", "larry_request_scope"),
)


def installer_plan() -> dict:
    """Describe the private patch without applying it."""
    return {
        "edits": [{"module": module, "attribute": attribute, "replacement": name} for module, attribute, name in INSTALLER_POINTS],
        "applied": False,
        "live_runtime_written": False,
        "requires_restart": True,
        "note": (
            "a private installer must be proven syntactically and behaviourally before it is used; "
            "this runtime never writes production files"
        ),
    }


def syntax_proof(source: str) -> dict:
    """Prove installer code parses and compiles, without executing it."""
    if not isinstance(source, str) or not source.strip():
        raise LarryRuntimeError("installer source must be a non-empty string")
    tree = ast.parse(source)
    compile(tree, "<larry_private_installer>", "exec")
    functions = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    return {
        "parsed": True,
        "compiled": True,
        "functions": functions,
        "statements": len(tree.body),
        "executed": False,
    }


__all__ = [
    "BranchFingerprint",
    "EVALUATIONS",
    "FORBIDDEN_CLAIMS",
    "INSTALLER_POINTS",
    "LarryRuntimeError",
    "PINNED_ALIAS",
    "PINNED_PROJECTIONS",
    "PINNED_SHA256",
    "PINNED_SIZE",
    "PrivateRuntime",
    "RESPONSE",
    "RESPONSE_REQUIRED",
    "ReleasePin",
    "ResponsePin",
    "RngParityNotClaimed",
    "PINNED_BRANCH_ATTRIBUTES",
    "STATE_DTYPE_BY_PRECISION",
    "assert_branch_surface",
    "assert_pinned_native_sources",
    "SeededTorchOps",
    "canary_single_layer",
    "device_label",
    "installer_plan",
    "seeded_noise",
    "syntax_proof",
]