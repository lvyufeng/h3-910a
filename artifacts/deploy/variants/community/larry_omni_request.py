#!/usr/bin/env python3
"""Larry v4 native lifecycle for the private Omni worker (offline operator path).

This is the *lifecycle* half of the Larry integration: spec validation, startup
binding of the 259 audited projections, per-request native arms with independent
seeds, and the six-step receipt check. It composes the already-audited pieces and
adds no numerics:

* ``larry_bypass.install`` — the 259-projection activation bypass,
* ``larry_private_runtime`` — release/response pins, seeded ``seed``/``seed+1``
  noise, same-request branch ownership,
* ``larry_native_denoise`` — native packed-row bridge and the six-step sampler,
* ``community_contract.LARRY`` — the released artefact identity.

It deliberately is **not** Pika and **not** Turbo: the sampler is the original
pinned dual-clock Euler at six evaluations, the noise is a fresh ``seed``/
``seed+1`` pair, and both alternates are refused by name.

Nothing here touches a device, a remote host, a checkpoint or a production file.
The launcher in ``runtime/serve_larry_variant.sh`` calls
:func:`install_from_environment` from the *private* runtime overlay; this module
only proves the contract and records what remains unmeasured
(:func:`readiness_gaps`).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import community_contract as CC
import larry_bypass as LB
import larry_native_denoise as ND
import larry_private_runtime as PR

#: What this operator path is, in one string that a receipt can carry.
SCOPE = "private_larry_v4_fl2va_base_t2va_six_step_native"

#: Private, disposable endpoint. Nothing else may reuse these.
EXPECTED_HOST = "ascend58"
LOOPBACK = "127.0.0.1"
PORT = 28490
SERVED_NAME = "minimax-h3-larry-v4-fl2va-t2va-6"

#: Release identity: FL2VA base + Larry adapter, T2VA first.
PARTITION = "FL2VA"
FIRST_TASK = "t2va"
SUPPORTED_TASKS = ("t2va",)
STEPS = 6
VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
TP_SIZE = 8
PROJECTIONS = PR.PINNED_PROJECTIONS

#: Environment the private runtime overlay reads at model-ready time.
ENV_ENABLE = "H3_LARRY_OMNI_STARTUP"
ENV_RECEIPT = "H3_LARRY_OMNI_RECEIPT"
ENV_ACK_FP16 = "H3_ACK_LARRY_FP16_CANDIDATE"
ENV_ARTIFACT = "H3_LARRY_ARTIFACT"

#: Named refusals: other candidates whose wiring must not be reused here.
REFUSED_FAMILIES = {
    "pika": "Pika's renoise sampler and FP32 latent stream are a different sampler",
    "turbo": "Turbo/FlashGen students are distilled checkpoints, not the Larry six-step path",
    "euler": "the bare native Euler loop is deterministic and is not this sampler",
    "student": "distilled students are out of scope",
}

#: Exactly what is still unproven. Kept in code so a receipt cannot imply more.
READINESS_GAPS = (
    "no device or service run: startup binding, 259 hook execution and the six steps are unmeasured",
    "no decoded video/audio and no A/V completeness check",
    "physical TP8 shard residency is validated structurally, not measured on the eight cards",
    "FP16 conditions in the 291 target modules are a numerical candidate, not upstream BF16 equivalence",
    "NPU RNG word identity is only known for the verified Generator forms, not for a full trajectory",
    "conditional FL2VA/Ref2VA requests are refused; only t2va is wired here",
    "service-level latency, memory and concurrency are unmeasured",
)


class LarryLifecycleError(RuntimeError):
    """The operator path was asked for something it cannot verify or must not do."""


# ------------------------------------------------------------------- the spec
@dataclass(frozen=True)
class LarryServiceSpec:
    """One disposable private endpoint serving exactly one pinned candidate."""

    alias: str = CC.LARRY.alias
    partition: str = PARTITION
    task: str = FIRST_TASK
    steps: int = STEPS
    video_shift: float = VIDEO_SHIFT
    audio_shift: float = AUDIO_SHIFT
    tp_size: int = TP_SIZE
    port: int = PORT
    host: str = EXPECTED_HOST
    served_name: str = SERVED_NAME
    precision: str = "fp16-candidate"

    def validate(self) -> "LarryServiceSpec":
        if self.alias != CC.LARRY.alias:
            raise LarryLifecycleError(
                f"only the audited Larry release {CC.LARRY.alias!r} may be served, got {self.alias!r}"
            )
        if self.partition != PARTITION:
            raise LarryLifecycleError(f"this path serves the {PARTITION} base only")
        if self.task not in SUPPORTED_TASKS:
            raise LarryLifecycleError(
                f"only {list(SUPPORTED_TASKS)} is wired; {self.task!r} needs independent conditional evidence"
            )
        if (self.steps, self.video_shift, self.audio_shift) != (STEPS, VIDEO_SHIFT, AUDIO_SHIFT):
            raise LarryLifecycleError(
                f"pin is {STEPS} evaluations at shifts {VIDEO_SHIFT}/{AUDIO_SHIFT}; "
                f"got {self.steps} at {self.video_shift}/{self.audio_shift}"
            )
        if self.tp_size != TP_SIZE or self.tp_size % 2:
            raise LarryLifecycleError(f"the audited topology is physical TP{TP_SIZE}")
        if not (28440 <= int(self.port) <= 28549):
            raise LarryLifecycleError("use a dedicated private loopback port in 28440..28549")
        if self.precision != "fp16-candidate":
            raise LarryLifecycleError(
                "only the explicit FP16 candidate lane is wired here; bf16-reference needs a separate audit"
            )
        return self

    def summary(self) -> dict[str, Any]:
        return {
            "scope": SCOPE,
            "alias": self.alias,
            "partition": self.partition,
            "task": self.task,
            "steps": self.steps,
            "video_shift": self.video_shift,
            "audio_shift": self.audio_shift,
            "tp_size": self.tp_size,
            "precision": self.precision,
            "endpoint": f"{LOOPBACK}:{self.port}",
            "served_name": self.served_name,
            "host": self.host,
            "sampler": ND.BRIDGE_SCHEDULER,
            "projections": PROJECTIONS,
        }


def refuse_other_families(environ: Mapping[str, str] | None = None) -> None:
    """Refuse to start with another candidate's wiring already switched on."""
    env = os.environ if environ is None else environ
    present = []
    if env.get("H3_VARIANT_ID"):
        present.append(f"H3_VARIANT_ID={env['H3_VARIANT_ID']}")
    if env.get("H3_VARIANT_ADAPTER"):
        present.append("H3_VARIANT_ADAPTER is set")
    if env.get("TURBO_ADAPTER"):
        present.append("TURBO_ADAPTER is set")
    if env.get("PIKA_RPC_TIMEOUT_S") or env.get("H3_PIKA_NATIVE_SIXSTEP"):
        present.append("a Pika runtime knob is set")
    if present:
        raise LarryLifecycleError(
            "this endpoint is Larry-only and never composes with another candidate: " + ", ".join(present)
        )
    if str(env.get(ENV_ENABLE, "")).strip() not in ("1", "true", "yes", "on"):
        raise LarryLifecycleError(f"startup binding requires {ENV_ENABLE}=1 from the private launcher")


# ------------------------------------------------------- startup binding (259)
def projection_surface(model: Any) -> list[str]:
    """The 259 adapter target modules this model must actually expose."""
    names = sorted(key[: -len(".weight")] for key in CC.adapter_pairs())
    if len(names) != PROJECTIONS:
        raise LarryLifecycleError(
            f"pinned adapter surface has {len(names)} targets, expected {PROJECTIONS}"
        )
    for name in names:
        try:
            model.get_submodule(name)
        except AttributeError as error:
            raise LarryLifecycleError(f"model has no adapter target {name!r}") from error
    return names


def tp8_plan(receipt: Mapping[str, Any] | None) -> dict[str, Any]:
    """Require a physical TP8 plan, not a logical 8-way shard count."""
    if not receipt:
        raise LarryLifecycleError("physical TP plan receipt required before installing on eight cards")
    ranks = tuple(int(rank) for rank in receipt.get("ranks", ()))
    if ranks != tuple(range(TP_SIZE)):
        raise LarryLifecycleError(f"physical TP8 must use ranks 0..7, got {ranks}")
    islands = receipt.get("islands")
    if islands != [[0, 1, 2, 3], [4, 5, 6, 7]]:
        raise LarryLifecycleError("physical topology must record the two 910A HCCS islands 0-3/4-7")
    if not receipt.get("measured_rank_local"):
        raise LarryLifecycleError("TP plan must be measured rank-local, not inferred")
    return {"ranks": list(ranks), "islands": islands, "tp_size": TP_SIZE}


@dataclass
class StartupBinding:
    """Outcome of installing the 259 hooks at model-ready time."""

    installation: Any
    receipt: dict
    targets: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not getattr(self.installation, "restored", False) and len(
            getattr(self.installation, "bindings", ())
        ) == PROJECTIONS

    def summary(self) -> dict[str, Any]:
        return {
            "scope": SCOPE,
            "projections_bound": len(getattr(self.installation, "bindings", ())),
            "ready": self.ready,
            "receipt": dict(self.receipt),
        }


def install_at_startup(
    model: Any,
    *,
    artifact: Any,
    tp: Any,
    spec: LarryServiceSpec | None = None,
    tp_receipt: Mapping[str, Any] | None = None,
    acknowledge_fp16_candidate: bool = False,
    installer: Any = None,
    source_pin: Mapping[str, Any] | None = None,
) -> StartupBinding:
    """Install the audited 259 projections on an already-loaded model.

    Every precondition is checked *before* the installer is called, so a refused
    request never leaves a half-patched model behind.
    """
    spec = (spec or LarryServiceSpec()).validate()
    if not acknowledge_fp16_candidate:
        raise LarryLifecycleError(
            "FP16 candidate lane requires the explicit acknowledgement; it is not BF16/F32 equivalence"
        )
    targets = projection_surface(model)
    plan = tp8_plan(tp_receipt)
    if getattr(getattr(model, "arch", None), "pdd_steps", 0) or getattr(model, "use_adaln_curves", False):
        raise LarryLifecycleError("PDD/pruned/curve bases are not the unmodified Larry baseline")
    if source_pin is None:
        source_pin = PR.assert_pinned_native_sources(type(model), _branch_class_or_none(model))
    if not source_pin.get("checked"):
        raise LarryLifecycleError(
            "native source pin could not be verified for this model; refusing to install: "
            f"{source_pin.get('reason')}"
        )
    run_installer = LB.install if installer is None else installer
    installation = run_installer(
        model,
        artifact,
        tp=tp,
        alias=spec.alias,
        precision=spec.precision,
        acknowledge_fp16_candidate=acknowledge_fp16_candidate,
    )
    bindings = getattr(installation, "bindings", ())
    if len(bindings) != PROJECTIONS:
        raise LarryLifecycleError(f"installer bound {len(bindings)} projections, expected {PROJECTIONS}")
    bound = {binding.plan.module for binding in bindings}
    if bound != set(targets):
        raise LarryLifecycleError("installer bound a different projection set than the pinned surface")
    receipt = dict(getattr(installation, "receipt", {}))
    if (receipt.get("alias"), receipt.get("projection_count"), receipt.get("precision")) != (
        spec.alias,
        PROJECTIONS,
        spec.precision,
    ):
        raise LarryLifecycleError("installer receipt disagrees with the served candidate")
    return StartupBinding(installation=installation, receipt=receipt, targets=targets)


def _branch_class_or_none(model: Any) -> Any:
    """The pipeline's branch class, when the worker exposes it; else None."""
    return getattr(model, "denoise_branch_class", None)


# --------------------------------------------------------------- request arms
@dataclass(frozen=True)
class RequestArms:
    """Per-request native arms: one branch, one layout, two independent seeds."""

    request: ND.Request
    video_seed: int
    audio_seed: int
    task: str

    def summary(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "video_seed": self.video_seed,
            "audio_seed": self.audio_seed,
            "evaluations": self.request.evaluations,
            "scheduler": self.request.scheduler,
            "precision": self.request.precision,
        }


def request_arms(*, seed: int, spec: LarryServiceSpec | None = None, padding_evidence: str = "") -> RequestArms:
    """Build the two independent-seed arms for one request.

    ``seed`` drives video and ``seed + 1`` the audio stream — the released split,
    never the native same-seed audio path. Conditional tasks are refused here.
    """
    spec = (spec or LarryServiceSpec()).validate()
    if spec.task not in SUPPORTED_TASKS:
        raise LarryLifecycleError(f"{spec.task!r} is not wired; only {list(SUPPORTED_TASKS)}")
    request = ND.Request(
        alias=spec.alias,
        task=spec.task,
        seed=int(seed),
        precision=spec.precision,
        padding_evidence=padding_evidence,
        acknowledge_fp16_candidate=True,
    )
    request.validate()
    if request.evaluations != STEPS or request.scheduler != ND.BRIDGE_SCHEDULER:
        raise LarryLifecycleError("request did not resolve to the pinned six-step bridge")
    return RequestArms(request=request, video_seed=request.seed, audio_seed=request.seed + 1, task=spec.task)


def arms_from_native_branch(branch: Any, *, seed: int, ops: Any = None, padding_evidence: str = "") -> tuple[RequestArms, ND.Layout, PR.BranchFingerprint]:
    """Bind one request's arms to the branch the worker already prepared.

    The layout is read from the live branch surface (real attribute names), so a
    fabricated arrangement cannot enter a run.
    """
    PR.assert_branch_surface(branch)
    arms = request_arms(seed=seed, padding_evidence=padding_evidence)
    ops = ND.TorchOps() if ops is None else ops
    layout = ND.Layout(
        int(branch.seq_len),
        int(branch.used_len),
        ops.sequence(branch.text_pos_dev),
        ops.sequence(branch.img_pos),
        ops.sequence(branch.audio_pos),
        ops.sequence(branch.update_mask),
        ops.sequence(branch.audio_update_mask),
        ops.sequence(branch.token_tags_dev),
    )
    layout.validate(arms.request)
    fingerprint = PR.BranchFingerprint.of(branch, ops)
    return arms, layout, fingerprint


# ------------------------------------------------------------- lifecycle glue
def install_from_environment(model: Any, *, artifact: Any, tp: Any, tp_receipt: Mapping[str, Any] | None = None) -> StartupBinding:
    """Private-runtime entry point: install iff the launcher switched this on."""
    refuse_other_families()
    if not os.environ.get(ENV_RECEIPT):
        raise LarryLifecycleError(f"{ENV_RECEIPT} must point at a private receipt path")
    binding = install_at_startup(
        model,
        artifact=artifact,
        tp=tp,
        tp_receipt=tp_receipt,
        acknowledge_fp16_candidate=os.environ.get(ENV_ACK_FP16) == "1",
    )
    receipt_path = Path(os.environ[ENV_RECEIPT])
    if receipt_path.resolve() != receipt_path or receipt_path.exists():
        raise LarryLifecycleError("receipt path must be a new canonical private path")
    payload = {
        "scope": SCOPE,
        "binding": binding.summary(),
        "spec": LarryServiceSpec().summary(),
        "readiness_gaps": list(READINESS_GAPS),
        "device_verified": False,
        "av_verified": False,
        "service_verified": False,
    }
    receipt_path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return binding


def readiness_report() -> dict[str, Any]:
    """What this offline path does and does not prove."""
    return {
        "scope": SCOPE,
        "wired": [
            "spec validation (release, partition, t2va only, six steps, 12/3 shifts, TP8, private port)",
            "startup binding preconditions and 259-projection verification",
            "request arms with independent seed/seed+1",
            "native layout read from the real branch surface",
            "six-step receipt pin (scheduler, sigma ladders, anchors, no overclaim)",
        ],
        "refused_families": dict(REFUSED_FAMILIES),
        "gaps": list(READINESS_GAPS),
        "device_verified": False,
        "av_verified": False,
        "service_verified": False,
        "precision_claimed": False,
    }


# ---------------------------------------------------------------------- CLI
def _cli(argv: Sequence[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(
            "larry_omni_request.py: offline contract for the private Larry v4 T2VA endpoint.\n"
            "  --plan     print the pinned spec and readiness gaps as JSON\n"
            "  --check    validate the spec and refusal rules, exit 0 when consistent\n"
            "  --gaps     print only the readiness gaps\n"
            "This CLI never loads a model, installs a hook, or contacts a host."
        )
        return 0 if argv else 2
    command = argv[0]
    if len(argv) != 1:
        print(f"unexpected arguments after {command}", file=sys.stderr)
        return 2
    if command == "--plan":
        print(json.dumps({"spec": LarryServiceSpec().summary(), "readiness": readiness_report()}, indent=1, sort_keys=True))
        return 0
    if command == "--check":
        spec = LarryServiceSpec().validate()
        refuse_other_families({ENV_ENABLE: "1"})
        if spec.task not in SUPPORTED_TASKS or spec.steps != STEPS:
            return 1
        print(json.dumps({"ok": True, "spec": spec.summary()}, sort_keys=True))
        return 0
    if command == "--gaps":
        print(json.dumps({"gaps": list(READINESS_GAPS)}, indent=1))
        return 0
    print(f"unknown command {command!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = [
    "AUDIO_SHIFT",
    "ENV_ACK_FP16",
    "ENV_ARTIFACT",
    "ENV_ENABLE",
    "ENV_RECEIPT",
    "EXPECTED_HOST",
    "FIRST_TASK",
    "LOOPBACK",
    "LarryLifecycleError",
    "LarryServiceSpec",
    "PARTITION",
    "PORT",
    "PROJECTIONS",
    "READINESS_GAPS",
    "REFUSED_FAMILIES",
    "RequestArms",
    "SCOPE",
    "SERVED_NAME",
    "STEPS",
    "SUPPORTED_TASKS",
    "StartupBinding",
    "TP_SIZE",
    "VIDEO_SHIFT",
    "arms_from_native_branch",
    "install_at_startup",
    "install_from_environment",
    "projection_surface",
    "readiness_report",
    "refuse_other_families",
    "request_arms",
    "tp8_plan",
]