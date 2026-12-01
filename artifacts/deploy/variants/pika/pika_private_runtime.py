#!/usr/bin/env python3
"""Bind the **all-312** Pika FL2VA adapter into the private Omni request sampler.

Standalone binder. It does not edit the runtime, the manager, or any other
variant: it installs one instance-level loader hook on a live pipeline object and
can put it back.

Pinned source: ``pipeline_old.py`` SHA256
``f4be02f3aa3ee273a02bff491931fdf84a1acf4ee50051bd9d3106434514d473``.
The hook point is the real request-mode ABI::

    MiniMaxH3Pipeline._load_diffusion_lora_adapter(
        *, lora_request, lora_path, dtype
    ) -> tuple[LoRAModel, PEFTHelper] | None

That method currently tries the Turbo loader and then the native FlashGen loader,
and returns ``None`` for anything else -- which is exactly why the published Pika
adapter never reaches the sampler. This binder adds the third branch and, crucially,
records the artifact as **Pika original FL2VA**: it is neither Turbo nor FlashGen,
so it must not populate ``_turbo_lora_specs`` / ``_native_lora_adapter_ids`` /
``_lora_sigma_schedules``. Leaving those empty is what preserves the original Pika
six-forward schedule, video shift 12 / audio shift 3, instead of a distilled one.

Two failure modes this module exists to prevent:

1. **Misclassification.** A Pika artifact silently treated as Turbo would run 4
   distilled forwards with Turbo shifts. Refused by :func:`assert_not_distilled`
   and audited by :func:`assert_classifiers_untouched`.
2. **Hidden invalid activation routing.** A LoRAModel may carry 312 names while the
   live manager registers fewer wrappers (a block-name mismatch), leaving slices
   silently inactive -- the sampler would then run with a partially applied adapter
   and produce plausible but wrong output. :func:`audit_live_manager` requires
   every expected module to be wrapped with every expected slice active and no
   wrapper outside the expected set.
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import pika_peft_dynamic as P

#: Exact source this binder's hook contract was read from.
PINNED_PIPELINE_SHA256 = "f4be02f3aa3ee273a02bff491931fdf84a1acf4ee50051bd9d3106434514d473"

#: ABI the binder depends on; verified by AST before anything is imported.
REQUIRED_PIPELINE_METHODS = ("_load_diffusion_lora_adapter", "diffuse", "prepare_encode")
REQUIRED_PIPELINE_MODULE_ATTRS = ("MiniMaxH3DenoiseBranch",)

CLASSIFICATION = "pika-original-fl2va"
FORBIDDEN_CLASSIFICATIONS = ("turbo", "flashgen", "native-flashgen", "lightx2v", "distilled")

#: Classifier state on the pipeline that must stay untouched for a Pika adapter.
CLASSIFIER_ATTRS = ("_turbo_lora_specs", "_native_lora_adapter_ids", "_lora_sigma_schedules")

EXPECTED_MODULES = 312
EXPECTED_FC1 = 52
EXPECTED_BLOCKS = 52

#: Pika original sampler contract, from the pinned manifests/contract.
SAMPLER = "renoise"
FORWARD_CALLS = 6
RENOISE_DRAWS = 10
VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
FP16_CANDIDATE = "float16"
LATENT_DTYPE = "float32"


class PrivateRuntimeError(RuntimeError):
    """The private runtime cannot be bound as declared."""


# --------------------------------------------------------------------- pinning
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_pinned_pipeline(path: Path) -> dict[str, Any]:
    """Verify the captured ``pipeline_old.py`` by SHA and by AST ABI.

    Both are checked before the pipeline is ever imported, so a moved or edited
    runtime is refused rather than silently hooked.
    """
    path = Path(path)
    if not path.is_file():
        raise PrivateRuntimeError(f"pinned pipeline source not found: {path}")
    actual = sha256_file(path)
    if actual != PINNED_PIPELINE_SHA256:
        raise PrivateRuntimeError(
            f"pipeline_old.py SHA256 is {actual}, expected {PINNED_PIPELINE_SHA256}. "
            "Refusing to bind against an unpinned runtime."
        )
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    pipeline_classes = [node.name for node in classes if node.name == 'MiniMaxH3Pipeline' and
                        set(REQUIRED_PIPELINE_METHODS) <= {x.name for x in node.body
                            if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))}]
    if len(pipeline_classes) != 1:
        raise PrivateRuntimeError('exact MiniMaxH3Pipeline must own all required request-mode methods')
    compile(tree,str(path),'exec')
    return {
        "sha256": actual,
        "pipeline_classes": pipeline_classes,
        "verified_methods": list(REQUIRED_PIPELINE_METHODS),
    }


# ---------------------------------------------------------------- classification
def assert_not_distilled(*, filename: str, key_format: str = "", denoise_steps: int = FORWARD_CALLS) -> None:
    """A Pika artifact must never be routed through a distilled-checkpoint path."""
    lowered = str(filename).lower()
    for marker in FORBIDDEN_CLASSIFICATIONS:
        if marker in lowered:
            raise PrivateRuntimeError(
                f"artifact name {filename!r} carries the distilled marker {marker!r}; "
                "the Pika original adapter must not be classified as Turbo/FlashGen"
            )
    if key_format in ("minimax-h3-native", "minimax-h3-turbo"):
        raise PrivateRuntimeError(
            f"key_format {key_format!r} belongs to a distilled release; Pika is a Diffusers PEFT artifact"
        )
    if int(denoise_steps) != FORWARD_CALLS:
        raise PrivateRuntimeError(
            f"Pika's original sampler has {FORWARD_CALLS} forwards, got {denoise_steps}. "
            "A different step count means a distilled schedule, which this binder refuses."
        )


def classifier_snapshot(pipeline: Any) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    for name in CLASSIFIER_ATTRS:
        value = getattr(pipeline, name, None)
        if value is None:
            continue
        if isinstance(value, Mapping):
            snapshot[name] = dict(value)
        elif isinstance(value, (set, list, tuple)):
            snapshot[name] = list(value)
        else:
            snapshot[name] = value
    return snapshot


def assert_classifiers_untouched(pipeline: Any, before: Mapping[str, Any], *, adapter_id: int) -> None:
    """Pika must not appear in the Turbo/native classifier state."""
    for name in CLASSIFIER_ATTRS:
        if name not in before:
            continue
        current = getattr(pipeline, name, None)
        if isinstance(current, Mapping):
            if adapter_id in current:
                raise PrivateRuntimeError(
                    f"{name} gained adapter {adapter_id}; a Pika adapter must not be registered as distilled"
                )
            if set(current) != set(before[name]):
                raise PrivateRuntimeError(f"{name} changed key set during a Pika bind")
        elif isinstance(current, (set, list, tuple)):
            if adapter_id in current:
                raise PrivateRuntimeError(
                    f"{name} gained adapter {adapter_id}; a Pika adapter must not be registered as distilled"
                )
            if len(current) != len(before[name]):
                raise PrivateRuntimeError(f"{name} changed size during a Pika bind")


# ------------------------------------------------------------- all-312 planning
def plan_all_312(header: Mapping[str, Any]) -> dict[str, Any]:
    """Prove the artifact is the full 312-module FL2VA adapter before binding."""
    report = P.validate_real_header(header)
    if not report["ok"]:
        raise PrivateRuntimeError(f"real header fails the pinned contract: {report['problems']}")
    receipt = P.conversion_receipt(header)
    modules = {entry["native_module"] for entry in receipt["entries"]}
    fc1 = set(receipt["fc1_modules"])
    if len(modules) != EXPECTED_MODULES:
        raise PrivateRuntimeError(f"expected {EXPECTED_MODULES} native modules, got {len(modules)}")
    if len(fc1) != EXPECTED_FC1:
        raise PrivateRuntimeError(f"expected {EXPECTED_FC1} fc1 modules, got {len(fc1)}")
    blocks = {entry["native_module"].rsplit(".", 2)[0] for entry in receipt["entries"]}
    if len(blocks) != EXPECTED_BLOCKS:
        raise PrivateRuntimeError(f"expected {EXPECTED_BLOCKS} blocks, got {len(blocks)}")
    if any(name.endswith(".attn.qkv_proj") for name in modules):
        raise PrivateRuntimeError("conversion produced a merged qkv module; q/k/v must stay independent")
    return {
        "module_count": len(modules),
        "fc1_count": len(fc1),
        "block_count": len(blocks),
        "modules": sorted(modules),
        "rank": report["rank"],
        "alpha": report["alpha"],
        "swiglu_order": P.REAL_SWIGLU_ORDER,
    }


def build_all_312_adapter(
    library: Any,
    header: Mapping[str, Any],
    load_tensor: Callable[[str], Any],
    *,
    dtype: str = FP16_CANDIDATE,
) -> Any:
    """Build the real manager-ready LoRAModel for all 312 modules.

    Reuses the audited conversion (native names, three independent q/k/v A and B,
    fc1 gate/up packing) and then requires the built model to be complete.
    """
    plan = plan_all_312(header)
    bundle = P.build_manager_ready(library, header, load_tensor, dtype=dtype)
    if len(bundle.loras) != plan["module_count"]:
        raise PrivateRuntimeError(
            f"built {len(bundle.loras)} LoRA modules, expected {plan['module_count']}"
        )
    if len(bundle.fc1_packed) != plan["fc1_count"]:
        raise PrivateRuntimeError(f"packed {len(bundle.fc1_packed)} fc1 modules, expected {plan['fc1_count']}")
    if len(bundle.qkv_independent) != plan["block_count"] * 3:
        raise PrivateRuntimeError(
            f"independent q/k/v entries {len(bundle.qkv_independent)} != {plan['block_count'] * 3}"
        )
    return bundle


# ------------------------------------------- hidden invalid activation routing
@dataclass
class RoutingAudit:
    """What the live manager actually activated, against what was expected."""

    expected_modules: int
    wrapped_modules: int
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    inactive_slices: dict[str, list[int]] = field(default_factory=dict)
    slice_count_mismatch: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unexpected or self.inactive_slices or self.slice_count_mismatch)

    def summary(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "expected_modules": self.expected_modules,
            "wrapped_modules": self.wrapped_modules,
            "missing": self.missing[:8],
            "unexpected": self.unexpected[:8],
            "inactive_slices": {k: v for k, v in list(self.inactive_slices.items())[:8]},
            "slice_count_mismatch": {k: list(v) for k, v in list(self.slice_count_mismatch.items())[:8]},
        }


def expected_slices(native_module: str) -> int:
    """Slices the manager must activate for one native module name."""
    if native_module.endswith(".attn.qkv_proj"):
        return 3
    if native_module.endswith(".mlp.fc1"):
        return 2
    return 1


def physical_wrapper_names(logical_names: Iterable[str], *, component='transformer', require_full_census=True) -> frozenset[str]:
    """Convert logical LoRA targets to separately checked native vLLM wrappers.

    312 logical modules are not 312 wrappers: Q/K/V stay three active A/B slices
    in one wrapper, and one packed fc1 contributes two slices. Validate every
    logical triplet before accepting the 208 physical wrapper names.
    """
    names=set(logical_names)
    kinds={}; out=set()
    for name in names:
        if not isinstance(name,str) or not name:
            raise PrivateRuntimeError('invalid adapter module name')
        fully=name if name.startswith(component+'.') else component+'.'+name
        base, _, leaf=fully.rpartition('.')
        if leaf in {'to_q','to_k','to_v'} and base.endswith('.attn'):
            slot=base+'.qkv_proj'; kinds.setdefault(slot,set()).add(leaf)
        else:
            if fully.endswith('.attn.qkv_proj'):
                raise PrivateRuntimeError('Pika logical LoRA never contains a merged A/QKV')
            slot=fully
        out.add(slot)
    if any(leaves!={'to_q','to_k','to_v'} for leaves in kinds.values()):
        raise PrivateRuntimeError('each physical QKV wrapper requires three distinct logical slice names')
    if require_full_census and (len(names),len(kinds),len(out))!=(312,52,208):
        raise PrivateRuntimeError('expected 312 logical targets and 208 native wrappers from the actual release')
    return frozenset(out)


def audit_live_manager(manager: Any, expected_modules: Iterable[str]) -> RoutingAudit:
    """Fail closed on partially routed activations.

    ``manager`` is the live ``DiffusionLoRAManager``; ``manager._lora_modules`` maps
    the *registered* module names to wrappers. A name present in the LoRAModel but
    absent here is silently inactive at run time, which is the hidden failure this
    audit forbids.
    """
    expected = sorted(set(expected_modules))
    wrappers = getattr(manager, "_lora_modules", None)
    if not isinstance(wrappers, Mapping):
        raise PrivateRuntimeError("live manager exposes no _lora_modules mapping; cannot audit routing")
    registered = {str(name) for name in wrappers}
    audit = RoutingAudit(expected_modules=len(expected), wrapped_modules=len(registered))
    for name in expected:
        if name not in registered:
            audit.missing.append(name)
    expected_set = set(expected)
    for name in sorted(registered - expected_set):
        audit.unexpected.append(name)
    for name in expected:
        if name not in wrappers:
            continue
        wrapper = wrappers[name]
        active = getattr(wrapper, "_diffusion_lora_active_slices", None)
        wanted = expected_slices(name)
        if active is None:
            audit.inactive_slices.setdefault(name, list(range(wanted)))
            continue
        active_list = [bool(v) for v in active]
        if len(active_list) != wanted:
            audit.slice_count_mismatch[name] = (len(active_list), wanted)
            continue
        off = [index for index, value in enumerate(active_list) if not value]
        if off:
            audit.inactive_slices[name] = off
    return audit


def require_routing(audit: RoutingAudit) -> dict[str, Any]:
    if not audit.ok:
        raise PrivateRuntimeError(
            "hidden invalid activation routing: "
            f"missing={audit.missing[:4]}, unexpected={audit.unexpected[:4]}, "
            f"inactive_slices={list(audit.inactive_slices.items())[:4]}, "
            f"slice_count_mismatch={list(audit.slice_count_mismatch.items())[:4]}"
        )
    return audit.summary()


# -------------------------------------------------------------- request binder
@dataclass
class RequestDeclaration:
    """Exactly which request the binder is claiming to serve."""

    task: str
    partition: str
    request_seed: int
    renoise_seed: int
    video_shift: float = VIDEO_SHIFT
    audio_shift: float = AUDIO_SHIFT
    forward_calls: int = FORWARD_CALLS
    sampler: str = SAMPLER
    adapter_dtype: str = FP16_CANDIDATE
    latent_dtype: str = LATENT_DTYPE

    def validate(self) -> None:
        if self.task not in ("t2va", "fl2va"):
            raise PrivateRuntimeError(f"only T2VA/FL2VA are wired, got task {self.task!r}")
        if self.partition != "fl2va":
            raise PrivateRuntimeError(
                f"Pika original adapter is the FL2VA artifact; partition must be 'fl2va', got {self.partition!r}"
            )
        if self.task == "t2va" and self.partition != "fl2va":
            raise PrivateRuntimeError("T2VA runs on the FL2VA partition in the released mapping")
        if self.forward_calls != FORWARD_CALLS or self.sampler != SAMPLER:
            raise PrivateRuntimeError("the original Pika schedule is six renoise forwards; it was changed")
        if self.video_shift != VIDEO_SHIFT or self.audio_shift != AUDIO_SHIFT:
            raise PrivateRuntimeError(
                f"original Pika shifts are video {VIDEO_SHIFT} / audio {AUDIO_SHIFT}, got "
                f"{self.video_shift} / {self.audio_shift}"
            )
        if self.renoise_seed != self.request_seed + 1:
            raise PrivateRuntimeError(
                "Pika draws initial noise from the request seed and re-noising from seed+1; "
                "a different renoise stream is a different sample"
            )

    def summary(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "partition": self.partition,
            "request_seed": self.request_seed,
            "renoise_seed": self.renoise_seed,
            "sampler": self.sampler,
            "forward_calls": self.forward_calls,
            "shifts": {"video": self.video_shift, "audio": self.audio_shift},
            "adapter_dtype": self.adapter_dtype,
            "latent_dtype": self.latent_dtype,
            "fl2va_status": "first_partition_wired__ref2va_not_claimed",
        }


def request_declaration(*, task: str = "t2va", request_seed: int) -> RequestDeclaration:
    declaration = RequestDeclaration(
        task=task,
        partition="fl2va",
        request_seed=int(request_seed),
        renoise_seed=int(request_seed) + 1,
    )
    declaration.validate()
    return declaration


def assert_no_seed_substitution(declaration: RequestDeclaration, *, native_seed: int | None) -> None:
    """Refuse a native same-seed substitution without an explicit proof record.

    The native loop derives its own noise from the request seed; Pika draws initial
    noise and re-noising noise from two different streams. Reusing the native
    same-seed draw would silently change the sample, so it is refused unless a
    caller supplies a declared proof (not implemented here, by design).
    """
    if native_seed is None:
        return
    if int(native_seed) == declaration.request_seed:
        raise PrivateRuntimeError(
            f"native same-seed substitution (seed {native_seed}) is not declared for the Pika sampler; "
            "Pika uses seed and seed+1 streams. Refusing to reuse a native draw."
        )


# ------------------------------------------------------------------- install
@dataclass
class PikaBinding:
    """Handle for one installed Pika loader hook."""

    pipeline: Any
    adapter_id: int
    classification: str
    lora_model: Any
    peft_helper: Any
    declaration: RequestDeclaration
    classifiers_before: dict[str, Any]
    _previous: Callable[..., Any] | None = None
    installed: bool = True

    def describe(self) -> dict[str, Any]:
        return {
            "classification": self.classification,
            "adapter_id": self.adapter_id,
            "is_turbo": False,
            "is_flashgen": False,
            "modules": len(getattr(self.lora_model, "loras", {}) or {}),
            "request": self.declaration.summary(),
        }

    def uninstall(self) -> None:
        if not self.installed:
            return
        if self._previous is not None:
            object.__setattr__(self.pipeline, "_load_diffusion_lora_adapter", self._previous)
        self.installed = False


def install_pika_loader(
    pipeline: Any,
    *,
    lora_model: Any,
    peft_helper: Any,
    declaration: RequestDeclaration,
    adapter_id: int,
    artifact_name: str = "fl2va/adapter.safetensors",
    key_format: str = "diffusers-peft",
) -> PikaBinding:
    """Add the Pika branch to the request-mode loader, instance-scoped.

    Only this pipeline object is touched; the class and other variants are not.
    The previous bound method is restored by :meth:`PikaBinding.uninstall`.
    """
    declaration.validate()
    assert_not_distilled(filename=artifact_name, key_format=key_format,
                         denoise_steps=declaration.forward_calls)
    if not callable(getattr(pipeline, "_load_diffusion_lora_adapter", None)):
        raise PrivateRuntimeError("pipeline has no _load_diffusion_lora_adapter; wrong runtime")
    before = classifier_snapshot(pipeline)
    previous = pipeline._load_diffusion_lora_adapter

    def pika_aware_loader(*, lora_request: Any, lora_path: Any, dtype: Any) -> Any:
        request_id = int(getattr(lora_request, "lora_int_id", adapter_id))
        if request_id != int(adapter_id):
            return previous(lora_request=lora_request, lora_path=lora_path, dtype=dtype)
        # Deliberately returns the Pika pair and nothing else: no turbo spec, no
        # native sigma schedule, so the sampler keeps the original six forwards.
        return lora_model, peft_helper

    object.__setattr__(pipeline, "_load_diffusion_lora_adapter", pika_aware_loader)
    binding = PikaBinding(
        pipeline=pipeline,
        adapter_id=int(adapter_id),
        classification=CLASSIFICATION,
        lora_model=lora_model,
        peft_helper=peft_helper,
        declaration=declaration,
        classifiers_before=before,
        _previous=previous,
    )
    assert_classifiers_untouched(pipeline, before, adapter_id=adapter_id)
    return binding


def run_six_forward(*, sampler: Callable[..., Any], **kwargs: Any) -> dict[str, Any]:
    """Drive the real six-forward renoise sampler and audit its own evidence.

    ``sampler`` is ``pika_native_denoise`` from the audited denoise module; nothing
    here re-implements it or substitutes the native loop.
    """
    result = sampler(**kwargs)
    sampler_name = getattr(result, "sampler", None)
    calls = int(getattr(result, "forward_calls", -1))
    draws = int(getattr(result, "renoise_draws", -1))
    if sampler_name != SAMPLER:
        raise PrivateRuntimeError(f"sampler reports {sampler_name!r}, expected the original {SAMPLER!r}")
    if calls != FORWARD_CALLS:
        raise PrivateRuntimeError(f"sampler ran {calls} forwards, expected the original {FORWARD_CALLS}")
    if draws != RENOISE_DRAWS:
        raise PrivateRuntimeError(f"sampler drew {draws} renoise tensors, expected {RENOISE_DRAWS}")
    return {
        "sampler": sampler_name,
        "forward_calls": calls,
        "renoise_draws": draws,
        "records": len(getattr(result, "records", []) or []),
        "result": result,
    }


def binding_report(
    *,
    binding: PikaBinding,
    plan: Mapping[str, Any],
    routing: RoutingAudit,
    sampler: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One auditable receipt for the bind. Nothing is inferred beyond it."""
    return {
        "classification": binding.classification,
        "distilled_classification": False,
        "adapter_id": binding.adapter_id,
        "modules_planned": plan["module_count"],
        "fc1_planned": plan["fc1_count"],
        "blocks_planned": plan["block_count"],
        "rank": plan["rank"],
        "alpha": plan["alpha"],
        "swiglu_order": plan["swiglu_order"],
        "request": binding.declaration.summary(),
        "routing": routing.summary(),
        "sampler": dict(sampler) if sampler is not None else None,
        "native_same_seed_substitution": False,
        "reference_flows_present": False,
        "reference_flow_note": (
            "no reference/decode flow is present in this binder; only the latent row pair "
            "and its sampler evidence are produced"
        ),
        "hands_off": ["Singularity", "Larry", "lightx2v", "community runtimes"],
    }


if __name__ == "__main__":
    import json
    import sys

    header_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if header_path is None:
        print(json.dumps({"pinned_pipeline_sha256": PINNED_PIPELINE_SHA256,
                          "classification": CLASSIFICATION,
                          "expected_modules": EXPECTED_MODULES}, indent=2))
    else:
        header = json.loads(header_path.read_text(encoding="utf-8"))
        print(json.dumps(plan_all_312(header), indent=2, default=str))