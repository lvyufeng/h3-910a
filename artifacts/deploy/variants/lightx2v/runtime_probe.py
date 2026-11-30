#!/usr/bin/env python3
"""Server-only probe: what does the *deployed* runtime know about these artefacts?

This answers *one* question with evidence: does the installed module recognise
these artefacts at all?  It does **not** prove the sampler, the schedule pin, or
that a static adapter gets activated -- a PEFT adapter loaded at startup stays
inactive unless every request carries the ``lora`` field, which is gate G5 in
``preflight_variant.sh``.  Treat a positive probe as "this runtime has a table
entry", never as "launching this is safe".  It imports only the installed ``minimax_h3.lora`` module and reads
its attributes; it does not build a pipeline, allocate an accelerator, load
weights or start a server.

Run it on the reference server, not on a laptop: locally the module does not
exist.  Exit codes:

* ``0``  runtime inspected, report written
* ``3``  could not import the module here (expected off-server) — report says so,
         and the caller must fall back to the streaming premerge path
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import variant_contract as contract  # noqa: E402

MODULE_NAME = "vllm_omni.diffusion.models.minimax_h3.lora"
NATIVE_MODULE_NAME = "vllm_omni.diffusion.models.minimax_h3.npu.lora"


def _module_digest(module) -> dict:
    path = getattr(module, "__file__", None)
    info = {"file": path}
    if path and Path(path).is_file():
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        info["sha256"] = digest.hexdigest()
    return info


def _turbo_spec_fields(module) -> dict:
    spec_cls = getattr(module, "TurboSpec", None)
    if spec_cls is None:
        return {"present": False}
    out: dict = {"present": True, "repr": repr(spec_cls)}
    if is_dataclass(spec_cls):
        out["fields"] = [f.name for f in spec_cls.__dataclass_fields__.values()]
    try:
        out["signature"] = str(inspect.signature(spec_cls))
    except (TypeError, ValueError):  # pragma: no cover - C level classes
        pass
    return out


def _supported_artifact_mentions(module) -> dict:
    """Find which published artefact names the module hard-codes, if any."""

    wanted = [spec.artifact for spec in contract.VARIANTS.values()]
    found: dict[str, list[str]] = {name: [] for name in wanted}
    wanted_set = set(wanted)
    text_attrs: dict[str, str] = {}
    for attr_name in dir(module):
        if attr_name.startswith("__"):
            continue
        try:
            value = getattr(module, attr_name)
        except Exception:  # noqa: BLE001 - probing third-party module
            continue
        if isinstance(value, str):
            text_attrs[attr_name] = value
        elif isinstance(value, (tuple, list, set, frozenset)):
            for item in value:
                if isinstance(item, str) and item in wanted_set:
                    found[item].append(attr_name)
        elif isinstance(value, dict):
            for key in value:
                if isinstance(key, str) and key in wanted_set:
                    found[key].append(f"{attr_name}[key]")
    # Also scan the module source for the names, which catches lookups built at
    # call time rather than as module-level constants.
    path = getattr(module, "__file__", None)
    source_scan: dict[str, bool] = {}
    if path and Path(path).is_file():
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        for name in wanted:
            source_scan[name] = name in text
    return {"attribute_hits": {k: v for k, v in found.items() if v}, "source_mentions": source_scan}


def probe() -> dict:
    report: dict = {
        "module": MODULE_NAME,
        "imported": False,
        "runtime_supports_pinned_artifacts": False,
        "decision": "unknown",
    }
    try:
        import importlib
        importlib.import_module("torch")  # noqa: F401 - surfaces a clear message if absent
        module = importlib.import_module(MODULE_NAME)
    except Exception as exc:  # noqa: BLE001 - any import failure means "cannot decide here"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["decision"] = "cannot-probe-use-premerge"
        report["exit_code"] = 3
        return report

    report["imported"] = True
    report["module_info"] = _module_digest(module)
    report["TurboSpec"] = _turbo_spec_fields(module)
    report["artifact_support"] = _supported_artifact_mentions(module)

    native: dict = {"module": NATIVE_MODULE_NAME, "imported": False}
    try:
        import importlib
        native_module = importlib.import_module(NATIVE_MODULE_NAME)
        native.update({"imported": True, "module_info": _module_digest(native_module)})
        names = [n for n in dir(native_module) if "lora" in n.lower() or "sigma" in n.lower()]
        native["relevant_attributes"] = sorted(names)[:25]
    except Exception as exc:  # noqa: BLE001
        native["error"] = f"{type(exc).__name__}: {exc}"
    report["native_adapter_module"] = native

    mentions = report["artifact_support"]["source_mentions"]
    supported = [name for name, hit in mentions.items() if hit]
    report["runtime_supports_pinned_artifacts"] = len(supported) == len(contract.VARIANTS)
    report["supported_pinned_artifacts"] = supported
    missing = [spec.artifact for spec in contract.VARIANTS.values() if spec.artifact not in supported]
    report["missing_pinned_artifacts"] = missing
    report["decision"] = "runtime-adapter" if not missing else "premerge-required-for-missing"
    report["exit_code"] = 0
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path, help="write the probe report here")
    args = parser.parse_args(argv)
    report = probe()
    text = json.dumps(report, indent=2, sort_keys=True, default=str)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return int(report.get("exit_code", 0))


if __name__ == "__main__":
    raise SystemExit(main())