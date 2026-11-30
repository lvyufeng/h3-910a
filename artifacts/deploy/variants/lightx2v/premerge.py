#!/usr/bin/env python3
"""Read-only merge *audit* for a LightX2V Turbo variant.  ``--apply`` is disabled.

Status: **planner/audit only.**  Writing a merged checkpoint is hard-disabled
(``--apply`` refuses, exit 2) because three things that determine correctness are
not established in this repository, and guessing any of them would silently
produce wrong weights or a wrong schedule:

1. **Exact base shard layout.**  The native checkpoint in this repo has been
   observed both with an HF-style ``model.safetensors.index.json`` and as a bare
   ``*.safetensors`` glob (``scripts/merge_distill_lora.py``).  A planner that
   assumes one name fails on the other.  ``discover_layout`` now recognises all
   of them and reports which one it found; none is assumed.
2. **Fused-vs-split projection grouping.**  PEFT modules can be named either
   ``attn.qkv_proj`` / ``fc1`` or ``q_proj``+``k_proj``+``v_proj`` /
   ``gate_proj``+``up_proj``.  Mapping one style onto the other requires the
   row order of the fused weight *and* the SwiGLU gate/up order, which upstream
   publishes only in the runtime loader.  The audit therefore refuses when the
   adapter and base styles differ instead of concatenating in a guessed order.
3. **The distilled schedule.**  LightX2V's contract for these files lives in the
   *runtime's filename-keyed table*, not in the adapter metadata (unlike the
   FlashGen native adapter, which stores ``base_schedule``).  A premerged plain
   checkpoint has nothing to sample 4/8 steps from unless
   ``FL2VA/model_index.json`` pins ``_minimax_h3.base_schedule`` and
   ``_minimax_h3.sigma_shift_scales`` (video 6 or 12, audio 3).  Deriving those
   numbers here would be inventing the publisher's contract.

This module is still useful: it verifies the artefact through the guard, resolves
every adapter module against the real base, reports dtype exceptions, projection
grouping, layout and the missing schedule pin, and refuses.  Nothing is written.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import inspect_artifact as guard  # noqa: E402
import variant_contract as contract  # noqa: E402
from safetensors_header import TensorEntry, read_header, stream_sha256  # noqa: E402

A_SUFFIXES = (".lora_A.default.weight", ".lora_A.weight")
B_SUFFIXES = (".lora_B.default.weight", ".lora_B.weight")
ALPHA_SUFFIXES = (".alpha", ".lora_alpha.default")

COMPONENT_PREFIXES = ("transformer.", "transformers_ref.", "text_encoder.")

#: HF and Diffusers spell the shard index differently; both exist in the wild.
INDEX_CANDIDATES = (
    "model.safetensors.index.json",
    "diffusion_pytorch_model.safetensors.index.json",
    "diffusion_pytorch_model.index.json",
)

#: Projection spellings that must not be mixed blindly.
FUSED_MARKERS = ("qkv_proj", "in_proj", "fc1", "qkv")
SPLIT_MARKERS = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")


@dataclass
class AdapterPair:
    module: str
    rank: int
    in_features: int = 0
    out_features: int = 0


@dataclass
class Audit:
    alias: str
    artifact: str
    model: str
    variant: str
    blockers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    facts: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.blockers

    def as_dict(self) -> dict:
        return {
            "alias": self.alias,
            "artifact": self.artifact,
            "model": self.model,
            "variant": self.variant,
            "merge_applied": False,
            "apply_disabled_reason": (
                "hard-disabled pending exact base layout, fused-vs-split projection "
                "mapping and the distilled base_schedule/shift pin"
            ),
            "ready_to_merge": self.ok,
            "blockers": self.blockers,
            "warnings": self.warnings,
            "facts": self.facts,
        }


def discover_layout(transformer_dir: Path) -> dict:
    """Identify the shard layout without assuming one spelling."""

    if not transformer_dir.is_dir():
        return {"found": False, "reason": f"{transformer_dir} is not a directory"}
    for name in INDEX_CANDIDATES:
        candidate = transformer_dir / name
        if candidate.is_file():
            try:
                index = json.loads(candidate.read_text())
            except json.JSONDecodeError as exc:
                return {"found": False, "reason": f"{candidate.name} is not JSON: {exc}"}
            weight_map = index.get("weight_map") or {}
            shards = sorted(set(weight_map.values()))
            missing = [shard for shard in shards if not (transformer_dir / shard).is_file()]
            return {
                "found": True,
                "format": "hf_index" if name.startswith("model.") else "diffusers_index",
                "index": str(candidate),
                "shards": shards,
                "missing_shards": missing,
                "weight_map": weight_map,
            }
    shards = sorted(p.name for p in transformer_dir.glob("*.safetensors"))
    if not shards:
        return {"found": False, "reason": "no *.safetensors and no recognised index"}
    return {
        "found": True,
        "format": "bare_glob",
        "index": None,
        "shards": shards,
        "missing_shards": [],
        "weight_map": None,
    }


def base_weight_keys(transformer_dir: Path, layout: dict) -> tuple[set[str], dict[str, str]]:
    """Return ``(keys, key -> shard)`` for the base weights."""

    keys: set[str] = set()
    key_to_shard: dict[str, str] = {}
    weight_map = layout.get("weight_map")
    for shard in layout["shards"]:
        _, entries = read_header(transformer_dir / shard)
        for name in entries:
            keys.add(name)
            key_to_shard[name] = shard
    if weight_map:
        mapped = {k: weight_map[k] for k in weight_map if k in keys}
        key_to_shard.update(mapped)
    return keys, key_to_shard


def read_adapter_pairs(lora: Path) -> tuple[dict[str, AdapterPair], dict[str, str], dict[str, TensorEntry]]:
    metadata, entries = read_header(lora)
    grouped: dict[str, dict[str, TensorEntry]] = {}
    for name, entry in entries.items():
        for suffix, role in ((s, "A") for s in A_SUFFIXES):
            if name.endswith(suffix):
                grouped.setdefault(name[: -len(suffix)], {})[role] = entry
                break
        else:
            for suffix in B_SUFFIXES:
                if name.endswith(suffix):
                    grouped.setdefault(name[: -len(suffix)], {})["B"] = entry
                    break
    pairs: dict[str, AdapterPair] = {}
    for module, roles in grouped.items():
        if "A" not in roles or "B" not in roles:
            continue
        a, b = roles["A"], roles["B"]
        pairs[module] = AdapterPair(module, a.shape[0], a.shape[1], b.shape[0])
    return pairs, metadata, entries


def resolve(module: str, base_keys: set[str]) -> str | None:
    """Map one adapter module onto a base weight key, trying both prefix spellings."""

    plain = [module] if module.endswith(".weight") else [f"{module}.weight"]
    candidates = list(plain)
    for prefix in COMPONENT_PREFIXES:
        if module.startswith(prefix):
            stripped = module[len(prefix):]
            candidates.extend([stripped] if stripped.endswith(".weight") else [f"{stripped}.weight"])
        else:
            candidates.extend(f"{prefix}{candidate}" for candidate in plain)
    return next((candidate for candidate in candidates if candidate in base_keys), None)


def projection_style(modules: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for module in modules:
        # Accept both adapter modules (…attn.qkv_proj) and base weights
        # (…attn.qkv_proj.weight): the discriminator is the projection name.
        leaf = module[: -len(".weight")] if module.endswith(".weight") else module
        tail = leaf.rsplit(".", 1)[-1]
        if tail in SPLIT_MARKERS:
            counts["split"] = counts.get("split", 0) + 1
        elif any(marker in tail for marker in FUSED_MARKERS):
            counts["fused"] = counts.get("fused", 0) + 1
    return counts


def audit(alias: str, artifact: Path, model: Path, variant: str,
          *, expected_sha256: str | None = None) -> Audit:
    spec = contract.get(alias)
    result = Audit(alias=alias, artifact=str(artifact), model=str(model), variant=variant)

    # 1. The artefact must pass the guard first; never plan against an unverified file.
    verification = guard.inspect_artifact(alias, artifact, expected_sha256=expected_sha256)
    result.facts["artifact_guard"] = {
        "exit_code": verification.exit_code,
        "passed": verification.exit_code == 0,
        "sha256": verification.observations.get("sha256"),
    }
    if verification.exit_code != 0:
        result.blockers.append(
            "artefact guard did not pass (exit "
            f"{verification.exit_code}); fix the file before any merge plan"
        )
        return result

    # 2. Locate the base model tree and its shard layout.
    partition_dir = model / variant
    partition_index = partition_dir / "model_index.json"
    layout = discover_layout(partition_dir / "transformer")
    result.facts["layout"] = {k: v for k, v in layout.items() if k != "weight_map"}
    if not layout.get("found"):
        result.blockers.append(f"base transformer layout not identified: {layout.get('reason')}")
        return result
    if layout["format"] == "bare_glob":
        result.warnings.append(
            "base transformer has no shard index (bare *.safetensors glob); shard membership "
            "cannot be pinned, which blocks any byte-exact merge"
        )
    if layout.get("missing_shards"):
        result.blockers.append(f"index references missing shards: {layout['missing_shards'][:5]}")

    # 3. Partition index must exist and must not already pin a distilled schedule.
    if not partition_index.is_file():
        result.blockers.append(f"partition index missing: {partition_index}")
    else:
        try:
            partition = json.loads(partition_index.read_text())
        except json.JSONDecodeError as exc:
            result.blockers.append(f"{partition_index} is not JSON: {exc}")
            partition = {}
        release = partition.get("_minimax_h3") or {}
        result.facts["partition_index"] = {
            "partition": partition.get("partition"),
            "tasks": partition.get("tasks"),
            "sigma_shift_scales": release.get("sigma_shift_scales"),
            "base_schedule": release.get("base_schedule"),
        }
        if release.get("base_schedule") is not None:
            result.blockers.append(
                "source partition already pins _minimax_h3.base_schedule; fusing a few-step "
                "adapter into it would produce a checkpoint whose schedule disagrees with its "
                "weights"
            )
        if partition.get("partition") not in (None, variant.lower()):
            result.warnings.append(
                f"partition field is {partition.get('partition')!r}, expected {variant.lower()!r}"
            )

    # 4. Resolve every adapter module against the real base keys.
    pairs, metadata, _ = read_adapter_pairs(artifact)
    base_keys, key_to_shard = base_weight_keys(partition_dir / "transformer", layout)
    mapping: dict[str, str] = {}
    unmapped: list[str] = []
    for module in sorted(pairs):
        target = resolve(module, base_keys)
        if target is None:
            unmapped.append(module)
        else:
            mapping[module] = target
    result.facts["adapter"] = {
        "module_count": len(pairs),
        "mapped": len(mapping),
        "unmapped": unmapped[:20],
        "metadata_keys": sorted(metadata),
        "declares_base_schedule": "base_schedule" in metadata,
    }
    if unmapped:
        result.blockers.append(
            f"{len(unmapped)} adapter module(s) do not resolve to a base weight, "
            f"e.g. {unmapped[:3]}"
        )
    # 5. Projection grouping must match; a fused/split mismatch needs the upstream
    #    row order and the SwiGLU gate/up order, which are not published here.
    adapter_style = projection_style(sorted(pairs))
    # Judge the base by every weight it exposes, not only the mapped ones, so a
    # fused/split disagreement is visible even when names fail to resolve.
    base_style = projection_style(sorted(base_keys))
    result.facts["projection_style"] = {"adapter": adapter_style, "base": base_style}
    if adapter_style and base_style and set(adapter_style) != set(base_style):
        result.blockers.append(
            "adapter and base use different projection grouping "
            f"(adapter {adapter_style} vs base {base_style}); fused QKV row order and "
            "SwiGLU gate/up order are not published, so the merge must not concatenate "
            "in a guessed order"
        )

    if not mapping:
        result.blockers.append("no adapter module resolved; nothing to merge")
        return result


    # 6. Precision exceptions: the 910A contract keeps the original FP32
    #    front/time/final/VAE parameters.  A merged weight that is not FP16 in the
    #    base is such an exception and must not be silently narrowed.
    dtype_issues: list[str] = []
    per_weight: dict[str, dict] = {}
    for module, key in mapping.items():
        shard = key_to_shard.get(key)
        if shard is None:  # pragma: no cover - mapping came from base keys
            continue
        _, entries = read_header(partition_dir / "transformer" / shard)
        entry = entries.get(key)
        if entry is None:  # pragma: no cover
            continue
        per_weight[key] = {"shard": shard, "dtype": entry.dtype, "shape": list(entry.shape)}
        if entry.dtype != "F16":
            dtype_issues.append(f"{key} is {entry.dtype}")
    result.facts["target_weights"] = {
        "count": len(per_weight),
        "dtype_histogram": _histogram(v["dtype"] for v in per_weight.values()),
        "non_fp16": dtype_issues[:10],
    }
    if dtype_issues:
        result.blockers.append(
            f"{len(dtype_issues)} merged weight(s) are not FP16 in the base "
            f"({dtype_issues[:3]}); narrowing an FP32 precision exception would change the "
            "contract, and widening it would change the sampling graph"
        )

    # 7. The distilled schedule cannot be derived from this adapter.
    if "base_schedule" not in metadata:
        result.blockers.append(
            "adapter metadata carries no base_schedule, and LightX2V's step/shift contract "
            "lives in the runtime's filename-keyed table; a premerged plain checkpoint would "
            "have no 4/8-step schedule unless FL2VA/model_index.json pins "
            "_minimax_h3.base_schedule + sigma_shift_scales, which this tool must not invent"
        )

    # 8. Staging must never live inside the source model tree.
    result.facts["staging_check"] = {
        "note": "merge staging is refused inside the model root; not reached because apply is disabled"
    }
    result.blockers.append(
        "writing is hard-disabled pending the three layout/mapping/schedule prerequisites above"
    )
    return result


def _histogram(values) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        out[str(value)] = out.get(str(value), 0) + 1
    return dict(sorted(out.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alias", required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--variant", default="FL2VA")
    parser.add_argument("--json", type=Path, help="write the audit report here")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="disabled: refuses and exits 2 until the layout/mapping/schedule prerequisites are pinned",
    )
    args = parser.parse_args(argv)

    if args.apply:
        payload = {
            "alias": args.alias,
            "merge_applied": False,
            "error": (
                "write path is hard-disabled: exact base shard layout, fused-vs-split "
                "projection mapping and the distilled base_schedule/shift pin are unverified. "
                "Run the read-only audit and pin those first."
            ),
            "artifact": str(args.artifact),
        }
        text = json.dumps(payload, indent=2, sort_keys=True)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 2

    report = audit(args.alias, args.artifact, args.model, args.variant)
    payload = report.as_dict()
    payload["artifact_sha256_reported"] = stream_sha256(args.artifact) if args.artifact.is_file() else None
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())