#!/usr/bin/env python3
"""Read-only capability delta between the deployed v0.30 loader and public 865633.

Run against the owner's source-only audit copy:

    python3 -m runtime_overlay.delta_report \
        --audit-dir /private/tmp/h3-overlay-321-source.8CR79RRC \
        --json /tmp/overlay_delta.json

What it establishes (from code, not from a validator):

1. the deployed loader already has every symbol the overlay reuses
   (``TurboSpec``, ``_select_turbo_file``, ``_TURBO_WEIGHTS_MAPPER``,
   ``_pack_h3_turbo_fc1``), so the patch is small;
2. it lacks exactly the v1.2 pieces: shift override, AdaLN branch, per-target
   alpha, mixed rank;
3. **mixed rank is not materialised by the old loader**: every module is built
   with ``LoRALayerWeights.from_config(module_name, peft_helper)`` (rank = the
   global PEFT ``r``) and the model keeps one global rank.  A rank-16 AdaLN pair
   therefore requires a **per-layer post-construction override**, and whether the
   kernel/buffer path honours it cannot be proven from these files -- it needs the
   on-host assertion listed under ``mixed_rank.host_checks``;
4. the public reference constants used by ``mapping.py`` match ``new/lora.py``
   literally (cross-checked, not copied by eye).

Exit codes: 0 delta established, 2 audit files missing/mismatched, 3 public
reference constants disagree.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

try:  # package import
    from . import manifest, mapping as m
except ImportError:  # direct execution
    import manifest
    import mapping as m

AUDIT_DEFAULT = Path("/private/tmp/h3-overlay-321-source.8CR79RRC")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _line(text: str, needle: str) -> dict | None:
    for number, line in enumerate(text.splitlines(), 1):
        if needle in line:
            return {"line": number, "snippet": line.strip()}
    return None


def _top_level(text: str) -> set[str]:
    names = set()
    for match in re.finditer(r"^(?:def|class)\s+(\w+)", text, re.MULTILINE):
        names.add(match.group(1))
    for match in re.finditer(r"^(_?[A-Z][A-Z0-9_]+)\s*[:=]", text, re.MULTILINE):
        names.add(match.group(1))
    return names


def _function_body(text: str, name: str) -> str:
    match = re.search(rf"^def {re.escape(name)}\((?:.|\n)*?(?=^\S)", text, re.MULTILINE)
    return match.group(0) if match else ""


def _constructs(text: str) -> dict:
    """Extract the TurboSpec field values the loader actually constructs."""

    found: dict = {}
    for key in ("rank", "video_shift", "audio_shift"):
        match = re.search(rf"^\s*{key}=(.+),$", text, re.MULTILINE)
        if match:
            found[key] = match.group(1).strip()
    return found


def analyse(audit_dir: Path) -> dict:
    old = _read(audit_dir / "lora_old.py")
    new = _read(audit_dir / "new" / "lora.py")
    old_model = _read(audit_dir / "lora_model_old.py")
    old_weights = _read(audit_dir / "lora_weights_old.py")
    old_npu = _read(audit_dir / "npu_lora_old.py")
    new_time = _read(audit_dir / "new" / "time_request.py")

    old_names, new_names = _top_level(old), _top_level(new)
    missing_in_old = sorted(
        name for name in new_names - old_names
        if any(token in name.lower() for token in ("adaln", "alpha", "turbo", "shift", "tensors"))
    )

    evidence = {
        "old_parse_has_no_v1_2_shift_override": _line(old, '_TURBO_VIDEO_SHIFT_768P if match.group("res")'),
        "new_parse_uses_shift_table": _line(new, "_TURBO_VIDEO_SHIFT_BY_NAME.get("),
        "new_shift_table_entry": _line(new, '_TURBO_V1_2_8STEP_FILENAME: 12.0'),
        "old_targets_have_no_adaln": _line(old, "_TURBO_TARGETS = frozenset"),
        "new_declares_adaln_targets": _line(new, "_TURBO_EXPECTED_ADALN_RAW_TARGETS"),
        "new_declares_alpha_suffix": _line(new, '_ALPHA_SUFFIX = ".alpha"'),
        "new_returns_structured_tensors": _line(new, "class _TurboTensors"),
        "new_requires_adaln": _line(new, "require_adaln"),
        "old_per_module_rank_from_global_peft_r": _line(
            old_model, "LoRALayerWeights.from_config("
        ),
        "old_model_stores_one_global_rank": _line(old_model, "self.rank = rank"),
        "old_model_ctor_uses_global_r": _line(old_model, "return cls(lora_model_id, peft_helper.r, loras)"),
        "old_npu_insists_uniform_rank": _line(old_npu, "requires lora_rank={_NATIVE_RANK}"),
        "old_fc1_packer_available": _line(old, "def _pack_h3_turbo_fc1"),
        "new_time_request_default_steps": _line(
            new_time, "MINIMAX_H3_DEFAULT_NUM_INFERENCE_STEPS"
        ),
    }

    new_consts = dict(re.findall(r"^(_TURBO_\w+)\s*=\s*([0-9.]+)", new, re.MULTILINE))
    expected_consts = {
        "_TURBO_RANK": m.TURBO_RANK,
        "_TURBO_HIDDEN_SIZE": m.HIDDEN_SIZE,
        "_TURBO_ATTENTION_INNER_SIZE": m.ATTENTION_INNER_SIZE,
        "_TURBO_FFN_HIDDEN_SIZE": m.FFN_HIDDEN_SIZE,
        "_TURBO_TIME_EMBED_DIM": m.TIME_EMBED_DIM,
        "_TURBO_AUDIO_SHIFT": m.AUDIO_SHIFT,
        "_TURBO_DEFAULT_ALPHA": m.TURBO_DEFAULT_ALPHA,
    }
    constant_checks = {}
    for name, ours in expected_consts.items():
        theirs = new_consts.get(name)
        constant_checks[name] = {
            "reference": theirs,
            "mapping": ours,
            "match": theirs is not None and abs(float(theirs) - float(ours)) < 1e-9,
        }

    mix = {
        "verdict": "per-layer override required; kernel/buffer acceptance unproven from these files",
        "why": "the deployed loader builds every LoRALayerWeights with rank = PEFT global r and "
               "stores one LoRAModel.rank; rank-16 AdaLN pairs therefore inherit the wrong rank "
               "until the overlay overrides it after construction",
        "tensor_consistency": "after the override, rank must equal lora_a.shape[0] and "
                              "lora_b.shape[1] for every module (the overlay sets it to the "
                              "artifact's own rank, so shapes and rank agree by construction)",
        "host_checks": [
            "after load: for every lora: weights.rank == weights.lora_a.shape[0] == weights.lora_b.shape[1]",
            "after load: set(weights.rank) == {128, 16} and lora_model.rank == 128",
            "after the LoRA manager packs buffers: the AdaLN modules' A/B tensors are zero-padded "
            "to the manager's max rank, not rejected",
            "one 8-step forward with the adapter active produces finite output and the pipeline's "
            "sigma points equal minimax_h3_time_shift_sigmas(8, 12)",
        ],
        "note": "the clone's own native path asserts a uniform metadata rank, so mixed rank is not "
                "exercised by its shipped tests; do not claim support from validation alone",
    }

    return {
        "audit_dir": str(audit_dir),
        "verification": manifest.verify_audit_dir(audit_dir),
        "public_reference": {
            "sha256": manifest.AUDIT_DIGESTS["new/lora.py"],
            "announced_sha256": "77cadbd7790a486b381753da69716750084553646fc4606d48b14396672be170",
            "commit": m.UPSTREAM_COMMIT,
        },
        "old_has_missing": {
            "missing_in_old": missing_in_old,
            "reusable_by_overlay": sorted(
                name for name in old_names
                if name in {"TurboSpec", "_select_turbo_file", "parse_turbo_filename",
                            "_validate_and_convert_tensors", "_pack_h3_turbo_fc1",
                            "load_minimax_h3_turbo_lora", "_TURBO_WEIGHTS_MAPPER"}
            ),
        },
        "reference_constants": constant_checks,
        "pipeline_lineage": {
            "file": "pipeline_old.py",
            "sha256": manifest.AUDIT_DIGESTS["pipeline_old.py"],
            "owner_confirmed": "correct private-guard copy (f4be02f3...)",
            "quoted_ancestor_prefix": "b4e071b",
            "note": "the b4e071b prefix is the verified original ancestor; this copy adds the "
                    "private composed guard and is the file the overlay targets",
        },
        "evidence": evidence,
        "mixed_rank": mix,
        "overlay_plan": {
            "replace_loader": "load_minimax_h3_turbo_lora (mixed rank, per-target alpha, AdaLN)",
            "wrap_parse": "parse_turbo_filename (v1.2 shift 12 via dataclasses.replace)",
            "reuse": ["_select_turbo_file", "TurboSpec", "_pack_h3_turbo_fc1",
                       "LoRAModel.from_lora_tensors", "PEFTHelper", "WeightsMapper"],
            "no_pipeline_patch_required_for_lora_binding":
                "pipeline_old.py calls load_minimax_h3_turbo_lora and stores the spec; its composed "
                "guard is task-119's concern and the overlay refuses merged application instead",
        },
        "time_request_reference": _line(new_time, "linspace") is not None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audit-dir", type=Path, default=AUDIT_DEFAULT)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if not args.audit_dir.is_dir():
        print(json.dumps({"error": f"audit dir not found: {args.audit_dir}"}, indent=2))
        return 2
    report = analyse(args.audit_dir)
    text = json.dumps(report, indent=2, sort_keys=True, default=str)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")
    print(text)
    if not report["verification"]["all_exact"]:
        return 2
    if not all(item["match"] for item in report["reference_constants"].values()):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())