#!/usr/bin/env python3
"""Capability probe for the deployed private runtime (read-only, no model load).

Run on the staging host before activation:

    python3 -m runtime_overlay.probe --json /tmp/overlay_probe.json

It imports the installed ``minimax_h3.lora`` / ``npu.lora`` modules and the vLLM
LoRA primitives, then reports:

* every symbol :mod:`overlay` must build on (missing ⇒ activation refused);
* whether the deployed ``LoRAModel.from_lora_tensors`` accepts ``weights_mapper``
  (if not, the overlay pre-maps names itself, which is equivalent);
* the deployed ``TurboSpec`` dataclass fields;
* whether the NPU native-layout module is present (we do **not** patch it);
* CUDA-only risk: vLLM's punica kernels are CUDA-oriented; if the deployed
  runtime has no NPU punica equivalent the dynamic path may be unusable there.
  This probe can only report availability -- it deliberately does not claim the
  NPU path is equivalent.

Exit codes: ``0`` prerequisites complete, ``2`` blocked (report says why),
``3`` could not import the runtime here (expected off-host).
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:  # package import
    from . import mapping as m
    from . import overlay
except ImportError:  # direct execution
    import mapping as m
    import overlay

LORA_MODULE = "vllm_omni.diffusion.models.minimax_h3.lora"
NPU_LORA_MODULE = "vllm_omni.diffusion.models.minimax_h3.npu.lora"
PIPELINE_MODULE = "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3"


def _module_report(name: str) -> dict:
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - any import failure is a finding
        return {"name": name, "imported": False, "error": f"{type(exc).__name__}: {exc}"}
    caps = overlay.probe_module(module) if name == LORA_MODULE else {}
    relevant = [
        attr for attr in dir(module)
        if any(token in attr.lower() for token in ("turbo", "lora", "sigma", "adaln"))
    ]
    return {
        "name": name,
        "imported": True,
        "file": getattr(module, "__file__", None),
        "attributes": sorted(relevant)[:40],
        **caps,
    }


def _vllm_report() -> dict:
    report: dict = {}
    for name in ("vllm.lora.lora_model", "vllm.lora.lora_weights",
                 "vllm.lora.peft_helper", "vllm.lora.punica"):
        try:
            module = importlib.import_module(name)
            report[name] = {
                "imported": True,
                "attributes": sorted(a for a in dir(module) if not a.startswith("_"))[:30],
            }
        except Exception as exc:  # noqa: BLE001
            report[name] = {"imported": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        from vllm.lora.lora_model import LoRAModel

        report["from_lora_tensors_params"] = list(
            inspect.signature(LoRAModel.from_lora_tensors).parameters
        )
        report["supports_weights_mapper"] = "weights_mapper" in report["from_lora_tensors_params"]
    except Exception as exc:  # noqa: BLE001
        report["from_lora_tensors_params"] = []
        report["supports_weights_mapper"] = None
        report["error"] = f"{type(exc).__name__}: {exc}"
    try:
        from vllm.lora.lora_weights import PackedLoRALayerWeights

        report["packed_lora_available"] = True
        report["packed_lora_fields"] = (
            [f.name for f in PackedLoRALayerWeights.__dataclass_fields__.values()]
            if hasattr(PackedLoRALayerWeights, "__dataclass_fields__") else []
        )
    except Exception:  # noqa: BLE001
        report["packed_lora_available"] = False
    return report


def probe() -> dict:
    report: dict = {
        "upstream_commit": m.UPSTREAM_COMMIT,
        "supported_artifacts": list(m.SUPPORTED_FILENAMES),
        "modules": {},
        "vllm": {},
        "blocked": [],
    }
    lora = _module_report(LORA_MODULE)
    report["modules"]["lora"] = lora
    report["modules"]["npu_lora"] = _module_report(NPU_LORA_MODULE)
    report["modules"]["pipeline"] = _module_report(PIPELINE_MODULE)
    report["vllm"] = _vllm_report()

    if not lora.get("imported"):
        report["blocked"].append(f"{LORA_MODULE} not importable (expected off-host)")
        report["exit_code"] = 3
        return report
    missing = lora.get("missing") or []
    if missing:
        report["blocked"].append(f"deployed lora module lacks: {', '.join(missing)}")
    if report["vllm"].get("packed_lora_available") is False:
        report["blocked"].append("PackedLoRALayerWeights unavailable: fc1 gate/up packing impossible")
    if report["vllm"].get("supports_weights_mapper") is False:
        report["notes"] = ["no weights_mapper: overlay pre-maps tensor names before the call"]
    if report["modules"]["npu_lora"].get("imported") and report["modules"]["npu_lora"].get("missing"):
        report["blocked"].append(
            "deployed npu.lora module lacks overlay prerequisites; NPU native path remains unsupported"
        )
    punica = report["vllm"].get("vllm.lora.punica") or {}
    report["cuda_only_risk"] = {
        "punica_imported": bool(punica.get("imported")),
        "cuda_available": _cuda_available(),
        "note": "punica kernels are CUDA-oriented; availability here does not prove the NPU "
                "backend executes them. Device-level execution must be validated on staging.",
    }
    report["ready_for_activation"] = not report["blocked"]
    report["exit_code"] = 0 if report["ready_for_activation"] else 2
    return report


def _cuda_available() -> bool | None:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path, help="write the probe report here")
    args = parser.parse_args(argv)
    report = probe()
    text = json.dumps(report, indent=2, sort_keys=True, default=str)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")
    print(text)
    return int(report.get("exit_code", 0))


if __name__ == "__main__":
    raise SystemExit(main())