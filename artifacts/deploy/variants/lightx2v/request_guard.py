#!/usr/bin/env python3
"""Enforceable request guard for the LightX2V v1.2 / v1.0 Turbo variants.

This is the piece that stops the failure mode found in review: a server with a
statically loaded PEFT adapter serves an *undistilled* run when the request omits
``lora`` (or names a different one), and a request that also omits the steps or
shift silently falls back to the base schedule.  The guard therefore treats every
one of those fields as mandatory and rejects the request instead of defaulting.

Contract enforced for an 8-step v1.2 request:

* an explicit ``model``/variant ID equal to the requested alias -- no implicit
  default, so a caller can never get the base model by accident;
* ``task`` in ``{fl2va, t2va}`` for an fl2v artifact (Ref2VA is a different file
  and must not be substituted);
* ``num_inference_steps == 8`` and ``flow_shift == 12``, ``audio_flow_shift == 3``;
* a ``lora`` entry that names the pinned artifact with ``scale == 1.0``
  (``alpha/rank`` is applied by the loader; a request-level scale other than 1.0
  would silently change the distilled strength);
* refusals for the known traps: a ``base_schedule`` pin on a v1.2 run (the
  adapter supplies the schedule), any ``--lora-application merged`` request when
  the runtime only supports runtime activation, and quantisation flags.

The module is a pure function plus a CLI so it can be called from a server
middleware or from a test without importing vLLM, torch or the pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))

import variant_contract as contract  # noqa: E402


@dataclass
class Verdict:
    alias: str
    violations: list[str] = field(default_factory=list)
    facts: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.violations

    def refuse(self, message: str) -> None:
        self.violations.append(message)

    def as_dict(self) -> dict:
        return {
            "alias": self.alias,
            "accepted": self.ok,
            "violations": self.violations,
            "facts": self.facts,
        }


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def enforce(
    alias: str,
    request: Mapping[str, Any],
    *,
    extra_params: Mapping[str, Any] | None = None,
) -> Verdict:
    """Validate one generation request against the variant contract.

    ``request`` carries the wire-level sampling fields; ``extra_params`` is the
    nested JSON blob the Omni API accepts.  Both spellings are accepted so the
    guard can sit in front of either entry point.
    """

    spec = contract.get(alias)
    verdict = Verdict(alias=alias)
    if not isinstance(request, Mapping) or (extra_params is not None and not isinstance(extra_params, Mapping)):
        verdict.refuse("request and extra_params must be objects")
        return verdict
    extra = dict(extra_params or {})
    controls = {"model", "task", "num_inference_steps", "flow_shift", "audio_flow_shift", "lora",
                "base_schedule", "lora_application", "quantization"}
    for key in sorted(controls & request.keys() & extra.keys()):
        if request[key] != extra[key]:
            verdict.refuse(f"conflicting top-level and extra_params field: {key}")
    # Backend form fields (particularly model, steps and LoRA activation) must
    # be explicit at the root; extra_params cannot correct or supply them.
    for key in sorted({"model", "num_inference_steps", "lora"} & extra.keys() - request.keys()):
        verdict.refuse(f"{key} must be a top-level field")
    merged: dict[str, Any] = {**extra, **request}
    verdict.facts["contract"] = {
        "artifact": spec.artifact,
        "steps": spec.num_inference_steps,
        "flow_shift": spec.flow_shift,
        "audio_flow_shift": spec.audio_flow_shift,
        "task": spec.task,
        "scale": 1.0,
        "effective_delta_scale": spec.effective_delta_scale,
    }

    # --- explicit model / variant identity ------------------------------
    model = merged.get("model")
    if model is None:
        verdict.refuse(
            "missing explicit model: a request that names no variant must not fall back "
            f"to the base model; send model={alias!r}"
        )
    elif str(model) != alias:
        verdict.refuse(f"model={model!r} does not match the guarded variant {alias!r}")

    # --- task family ----------------------------------------------------
    task = merged.get("task")
    if task is None:
        verdict.refuse(f"missing task: this artifact serves {spec.task!r} and cannot be defaulted")
    elif str(task) not in ("fl2va", "t2va"):
        verdict.refuse(
            f"task={task!r} is not served by {spec.artifact}; Ref2VA needs its own artifact"
        )

    # --- sampling contract ---------------------------------------------
    steps = merged.get("num_inference_steps")
    if steps is None:
        verdict.refuse(
            "missing num_inference_steps: the default 49-step schedule would silently run "
            f"instead of the distilled {spec.num_inference_steps}"
        )
    elif _as_float(steps) != float(spec.num_inference_steps):
        verdict.refuse(f"num_inference_steps={steps!r}, artifact requires {spec.num_inference_steps}")

    flow = merged.get("flow_shift")
    if flow is None:
        verdict.refuse(f"missing flow_shift: artifact requires {spec.flow_shift:g}")
    elif _as_float(flow) != spec.flow_shift:
        verdict.refuse(f"flow_shift={flow!r}, artifact requires {spec.flow_shift:g}")

    audio_flow = merged.get("audio_flow_shift")
    if audio_flow is not None and _as_float(audio_flow) != spec.audio_flow_shift:
        verdict.refuse(f"audio_flow_shift={audio_flow!r}, family requires {spec.audio_flow_shift:g}")

    # --- the adapter must actually be active ---------------------------
    lora = merged.get("lora")
    if lora is None:
        verdict.refuse(
            "missing lora entry: a statically loaded PEFT adapter stays inactive without it, "
            "so the run would be undistilled while the request claims few-step sampling"
        )
    elif not isinstance(lora, Mapping):
        verdict.refuse(f"lora must be an object, got {type(lora).__name__}")
    else:
        path = str(lora.get("path") or "")
        if not path.endswith(spec.artifact):
            verdict.refuse(
                f"lora.path={path!r} does not name the pinned artifact {spec.artifact!r}; "
                "renamed or substituted artifacts are refused"
            )
        scale = lora.get("scale", 1.0)
        if _as_float(scale) != 1.0:
            verdict.refuse(
                f"lora.scale={scale!r}; the published contract runs at scale 1.0 with "
                f"alpha={spec.alpha} (effective {spec.effective_delta_scale:.6g})"
            )
        verdict.facts["lora"] = {"path": path, "scale": scale}

    # --- known traps ----------------------------------------------------
    if merged.get("base_schedule") is not None:
        verdict.refuse(
            "base_schedule pinned in request: the adapter supplies the distilled schedule; "
            "pinning another one would sample a different trajectory than it was trained for"
        )
    if str(merged.get("lora_application") or "").lower() == "merged":
        verdict.refuse(
            "lora_application=merged is not supported for these artifacts; they require "
            "runtime activation"
        )
    quant = merged.get("quantization")
    if quant not in (None, "", "none"):
        verdict.refuse(
            f"quantization={quant!r}: this variant is an unquantised FP16 adapter on an FP16 "
            "base; quantising changes the accepted precision contract"
        )
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alias", required=True, choices=sorted(contract.VARIANTS))
    parser.add_argument("--request", type=Path, required=True, help="JSON request body")
    parser.add_argument("--json", type=Path, help="write the verdict here")
    args = parser.parse_args(argv)

    body = json.loads(args.request.read_text())
    if not isinstance(body, dict):
        parser.error("request JSON must be an object")
    extra = body.pop("extra_params", None)
    if isinstance(extra, str):
        extra = json.loads(extra)
    verdict = enforce(args.alias, body, extra_params=extra)
    text = json.dumps(verdict.as_dict(), indent=2, sort_keys=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")
    print(text)
    return 0 if verdict.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())