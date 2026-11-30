#!/usr/bin/env python3
"""Fail-closed guard for the two LightX2V FL2VA Turbo artefacts.

Two modes:

``--artifact PATH``
    Inspect a downloaded ``.safetensors`` **before** any server loads it:
    filename-is-contract, locked SHA-256, layout markers, LoRA pair integrity,
    rank/alpha, and (for ``8step_v1.2``) the genuine rank-16 AdaLN branch.

``--request-*``
    Check the sampling parameters a client is about to send against the
    artefact contract: steps, flow shift, task family, adapter scale.

Exit codes are part of the contract:

* ``0``  verified / request accepted
* ``2``  contract violation (wrong file, wrong SHA, fused export, bad pair,
         mis-scaled request) — must not proceed
* ``3``  unverifiable here (the upstream publisher does not publish the tensor
         key names, so a rank-16 branch with unexpected names is reported for a
         server-side decision instead of being silently accepted)

The tool never loads full tensors, never writes to the model tree, and never
starts a server.  The only file it writes is the optional ``--receipt`` JSON.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import variant_contract as contract  # noqa: E402
from safetensors_header import (  # noqa: E402
    SafetensorsFormatError,
    TensorEntry,
    read_header,
    stream_sha256,
)

# PEFT names the same factor either with or without an adapter name segment.
A_SUFFIXES = (".lora_A.default.weight", ".lora_A.weight")
B_SUFFIXES = (".lora_B.default.weight", ".lora_B.weight")
ALPHA_SUFFIXES = (".alpha", ".lora_alpha.default", ".lora_alpha")

#: Modules whose rank must equal the contract rank for the main branch.
ADALN_HINT = re.compile(r"adaln", re.IGNORECASE)


def ADALN_BLOCK_TEMPLATE_RE(template: str):
    """Turn ``transformer_blocks.{index}.adaln_proj.linear`` into a full-match regex."""

    pattern = re.escape(template).replace(r"\{index\}", r"\d+")
    return re.compile(rf"^{pattern}$")


@dataclass
class Finding:
    code: str
    detail: str
    ok: bool = False
    severity: str = "error"


@dataclass
class Report:
    alias: str
    artifact: str | None = None
    mode: str = "artifact"
    observations: dict = field(default_factory=dict)
    findings: list = field(default_factory=list)
    exit_code: int = 0

    def fail(self, code: str, detail: str, exit_code: int = 2) -> None:
        self.findings.append(Finding(code, detail, ok=False))
        self.exit_code = max(self.exit_code, exit_code)

    def note(self, code: str, detail: str) -> None:
        self.findings.append(Finding(code, detail, ok=True, severity="info"))

    def as_dict(self) -> dict:
        return {
            "alias": self.alias,
            "artifact": self.artifact,
            "mode": self.mode,
            "exit_code": self.exit_code,
            "passed": self.exit_code == 0,
            "observations": self.observations,
            "findings": [asdict(f) for f in self.findings],
        }


def _strip_suffix(key: str) -> tuple[str, str] | None:
    for suffix in A_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], "A"
    for suffix in B_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], "B"
    for suffix in ALPHA_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], "alpha"
    return None


def _classify(entries: dict[str, TensorEntry], report: Report) -> dict[str, dict[str, str]]:
    pairs: dict[str, dict[str, str]] = {}
    unknown: list[str] = []
    for key in entries:
        stripped = _strip_suffix(key)
        if stripped is None:
            unknown.append(key)
            continue
        module, role = stripped
        pairs.setdefault(module, {})[role] = key
    if unknown:
        report.observations["unclassified_tensor_count"] = len(unknown)
        report.observations["unclassified_tensor_examples"] = sorted(unknown)[:8]
    return pairs


def inspect_artifact(alias: str, artifact: Path, *, expected_sha256: str | None = None) -> Report:
    """Inspect ``artifact`` against the contract.

    ``expected_sha256`` exists so the same guard can be exercised against
    synthetic fixtures (and against a freshly downloaded file before its digest
    is pinned); production callers leave it unset so the locked digest wins.
    """

    spec = contract.get(alias)
    expected_sha = expected_sha256 or spec.sha256
    report = Report(alias=alias, artifact=str(artifact), mode="artifact")

    # --- filename is the contract ---------------------------------------
    if artifact.name != spec.artifact:
        report.fail(
            "artifact_filename_mismatch",
            f"expected file name {spec.artifact!r}, got {artifact.name!r}; the upstream "
            "recipe treats a renamed artefact as a hard error rather than a guess",
        )
    for marker in spec.forbidden_markers:
        if marker in artifact.name:
            report.fail(
                "fused_comfyui_export",
                f"file name contains {marker!r}; the publisher's ComfyUI exports fuse "
                "Q/K/V and are not supported by this runtime",
            )

    if not artifact.is_file():
        report.fail("artifact_missing", f"not a regular file: {artifact}")
        return report

    # --- locked SHA ------------------------------------------------------
    report.observations["size_bytes"] = artifact.stat().st_size
    digest = stream_sha256(artifact)
    report.observations["sha256"] = digest
    report.observations["sha256_expected"] = expected_sha
    if digest != expected_sha:
        report.fail(
            "sha256_mismatch",
            f"SHA-256 {digest} != locked {expected_sha} at revision {spec.revision}; "
            "do not substitute a different artefact or revision",
        )
    else:
        report.note("sha256_verified", f"matches pinned revision {spec.revision}")

    # --- header ----------------------------------------------------------
    try:
        metadata, entries = read_header(artifact)
    except SafetensorsFormatError as exc:
        report.fail("header_unreadable", str(exc))
        return report

    report.observations["metadata"] = metadata
    report.observations["tensor_count"] = len(entries)
    report.observations["dtypes"] = sorted({e.dtype for e in entries.values()})
    joined_metadata = " ".join(f"{k}={v}" for k, v in metadata.items()).lower()
    for marker in spec.forbidden_markers:
        if marker in joined_metadata:
            report.fail(
                "fused_comfyui_export",
                f"metadata marks {marker!r}; this is not the Diffusers-layout file",
            )

    pairs = _classify(entries, report)
    if not pairs:
        report.fail("no_lora_pairs", "header exposes no PEFT lora_A/lora_B factors")
        return report

    # --- pair integrity and rank ----------------------------------------
    orphans = sorted(m for m, roles in pairs.items() if not {"A", "B"} <= set(roles))
    if orphans:
        report.fail(
            "orphan_lora_factor",
            f"{len(orphans)} module(s) have only one of A/B, e.g. {orphans[:5]}",
        )

    ranks: dict[int, int] = {}
    mismatched: list[str] = []
    for module, roles in pairs.items():
        if not {"A", "B"} <= set(roles):
            continue
        a = entries[roles["A"]]
        b = entries[roles["B"]]
        if len(a.shape) != 2 or len(b.shape) != 2:
            mismatched.append(f"{module}: non-2D factor {a.shape}/{b.shape}")
            continue
        rank_a, rank_b = a.shape[0], b.shape[1]
        if rank_a != rank_b:
            mismatched.append(f"{module}: A rank {rank_a} != B rank {rank_b}")
            continue
        # PEFT convention: A is [rank, in_features], B is [out_features, rank],
        # so B @ A composes to [out_features, in_features] with nothing inferred
        # about the base weight here.
        if min(a.shape[1], b.shape[0]) <= 0:
            mismatched.append(f"{module}: empty factor {a.shape}/{b.shape}")
            continue
        ranks[rank_a] = ranks.get(rank_a, 0) + 1
    if mismatched:
        report.fail("malformed_lora_pair", f"{len(mismatched)} bad pair(s): {mismatched[:5]}")

    report.observations["module_count"] = len(pairs)
    if spec.main_pair_count is not None:
        main_only = (
            len([m for m in pairs if _rank_of(pairs, entries, m) == spec.rank])
            if spec.adaln.present
            else len(pairs)
        )
        report.observations["main_pair_count"] = main_only
        report.observations["main_pair_count_expected"] = spec.main_pair_count
        # Exact inventory enforcement lives in oracle.py, which validates the
        # complete published target set (312 + 51) against header facts.
        if main_only != spec.main_pair_count:
            report.note(
                "pair_count_differs_from_published",
                f"measured {main_only} rank-{spec.rank} pairs, published inventory is "
                f"{spec.main_pair_count}; oracle.py enforces the exact set",
            )
    report.observations["rank_histogram"] = {str(k): v for k, v in sorted(ranks.items())}

    # --- main branch rank ------------------------------------------------
    # Rank, not the module name, separates the two branches: the rank-128 pairs
    # are the LoRA proper and anything else belongs to the optional
    # timestep-modulation branch.  Names are only used as corroboration later.
    adaln_modules = sorted(m for m in pairs if ADALN_HINT.search(m))
    main_modules = [m for m in pairs if _rank_of(pairs, entries, m) == spec.rank]
    other_modules = [m for m in pairs if m not in set(main_modules)]
    if spec.rank not in ranks:
        report.fail(
            "contract_rank_absent",
            f"no factor pair has rank {spec.rank}; observed {sorted(ranks)}",
        )
    if other_modules and not spec.adaln.present:
        report.fail(
            "unexpected_rank_on_main_branch",
            f"{len(other_modules)} module(s) are not rank {spec.rank} and the contract "
            f"declares no auxiliary branch: {other_modules[:5]}",
        )
    elif spec.adaln.present and spec.adaln.rank is not None:
        stray = [m for m in other_modules if _rank_of(pairs, entries, m) != spec.adaln.rank]
        if stray:
            report.fail(
                "unexpected_rank_outside_adaln",
                f"{len(stray)} module(s) are neither rank {spec.rank} nor the declared "
                f"rank-{spec.adaln.rank} modulation branch: {stray[:5]}",
            )

    # --- alpha -----------------------------------------------------------
    declared_alpha = None
    for key in ("alpha", "lora_alpha", "h3_turbo_alpha"):
        if key in metadata:
            try:
                declared_alpha = int(float(metadata[key]))
            except ValueError:
                report.fail("alpha_unparseable", f"metadata {key}={metadata[key]!r}")
            break
    per_pair_alpha = sorted(m for m, roles in pairs.items() if "alpha" in roles)
    report.observations["declared_alpha_metadata"] = declared_alpha
    report.observations["per_pair_alpha_module_count"] = len(per_pair_alpha)
    if spec.alpha is None:
        if declared_alpha is None:
            report.fail(
                "alpha_undeclared",
                "contract pins no alpha and the file declares none; upstream warns that "
                "alpha=8 is not a neutral default for every artefact",
                exit_code=3,
            )
        else:
            report.note("alpha_measured", f"file declares alpha={declared_alpha}")
    elif declared_alpha not in (None, spec.alpha):
        report.fail(
            "alpha_mismatch",
            f"file declares alpha={declared_alpha}, contract says {spec.alpha}",
        )
    elif declared_alpha is None:
        report.note(
            "alpha_not_in_metadata",
            "contract alpha not repeated in metadata; verify against the publisher before "
            "trusting scale*alpha/rank",
        )

    # --- v1.2 AdaLN branch ----------------------------------------------
    _check_adaln(spec, report, entries, pairs, ranks, adaln_modules, main_modules)

    # --- observed module families (evidence, not a decision) -------------
    families: dict[str, int] = {}
    for module in pairs:
        tail = module.rsplit(".", 1)[-1]
        families[tail] = families.get(tail, 0) + 1
    report.observations["module_tail_histogram"] = dict(
        sorted(families.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
    )
    return report


def _rank_of(pairs: dict[str, dict[str, str]], entries: dict[str, TensorEntry], module: str) -> int | None:
    roles = pairs.get(module, {})
    if "A" not in roles:
        return None
    return entries[roles["A"]].shape[0]


def _check_adaln(
    spec: contract.VariantContract,
    report: Report,
    entries: dict[str, TensorEntry],
    pairs: dict[str, dict[str, str]],
    ranks: dict[int, int],
    adaln_modules: list[str],
    main_modules: list[str],
) -> None:
    adaln = spec.adaln
    if not adaln.present:
        if adaln_modules:
            report.observations["adaln_modules_unexpected"] = len(adaln_modules)
            report.fail(
                "unexpected_adaln_branch",
                f"contract expects no timestep-modulation branch but {len(adaln_modules)} "
                f"AdaLN-looking module(s) exist, e.g. {adaln_modules[:3]}; the wrong "
                "artefact may have been downloaded",
            )
        else:
            report.note("no_adaln_branch", "artefact carries only the rank-128 main branch")
        return

    # Rank is the discriminator the publisher *does* disclose (every main-branch
    # pair is 128, the modulation branch is 16), the count is disclosed (50
    # blocks + the output layer), and every pair carries its own alpha.  Key
    # *names* are not published, so a name that does not literally say "adaln"
    # (the output layer is the likely one) must not be treated as a mismatch:
    # it is reported, and the structural evidence decides.
    rank_matched = [m for m in pairs if _rank_of(pairs, entries, m) == adaln.rank]
    if adaln.key_prefix_known and adaln.norm_module and adaln.block_module_template:
        # Verified key names: the output norm carries no "adaln" substring, so
        # match it explicitly instead of relying on the name hint.
        named = {
            m
            for m in pairs
            if m == adaln.norm_module
            or ADALN_BLOCK_TEMPLATE_RE(adaln.block_module_template).match(m)
        }
    else:
        named = set(adaln_modules)
    by_rank = set(rank_matched)
    report.observations["adaln_expected_pairs"] = adaln.expected_pairs
    report.observations["adaln_pairs_by_rank"] = len(by_rank)
    report.observations["adaln_pairs_by_name"] = len(named)
    report.observations["adaln_rank"] = adaln.rank
    report.observations["adaln_rank_matched_without_adaln_name"] = sorted(by_rank - named)[:5]

    if not by_rank:
        report.fail(
            "adaln_branch_missing",
            f"contract requires a rank-{adaln.rank} timestep-modulation branch, but no "
            f"factor pair has that rank; observed ranks {sorted(ranks)}",
        )
        return

    if named - by_rank:
        report.fail(
            "adaln_rank_disagrees_with_name",
            f"{len(named - by_rank)} AdaLN-named module(s) are not rank {adaln.rank}, "
            f"e.g. {sorted(named - by_rank)[:3]}; the file does not look like the published "
            "v1.2 layout",
        )
        return

    if by_rank != named:
        report.note(
            "adaln_names_partially_undisclosed",
            f"{len(by_rank - named)} rank-{adaln.rank} pair(s) do not carry 'adaln' in the "
            "module name (expected for the output layer, since the publisher does not "
            f"document key names): {sorted(by_rank - named)[:3]}",
        )

    if adaln.expected_pairs is not None and len(by_rank) != adaln.expected_pairs:
        report.fail(
            "adaln_pair_count_mismatch",
            f"expected {adaln.expected_pairs} rank-{adaln.rank} pairs "
            "(50 DiT blocks + the output layer), measured "
            f"{len(by_rank)}; do not load a partially adapted artefact",
        )

    alpha_modules = sorted(m for m in by_rank if "alpha" in pairs[m])
    report.observations["adaln_pairs_with_own_alpha"] = len(alpha_modules)
    if adaln.alpha is not None and len(alpha_modules) != len(by_rank):
        report.fail(
            "adaln_alpha_missing",
            f"contract says every one of the {len(by_rank)} rank-{adaln.rank} pairs stores "
            f"its own alpha tensor, but only {len(alpha_modules)} do; applying 16/16 "
            "uniformly would guess the publisher's scaling",
            exit_code=3,
        )
    if not report.exit_code:
        report.note(
            "adaln_branch_verified",
            f"{len(by_rank)} rank-{adaln.rank} pair(s) with their own alpha, applied at "
            f"scale*alpha/{adaln.rank}",
        )


def check_request(
    alias: str,
    *,
    steps: int | None,
    flow_shift: float | None,
    task: str | None,
    scale: float | None,
    audio_flow_shift: float | None = None,
) -> Report:
    spec = contract.get(alias)
    report = Report(alias=alias, mode="request")
    report.observations["contract"] = {
        "num_inference_steps": spec.num_inference_steps,
        "denoiser_forwards": spec.denoiser_forwards,
        "flow_shift": spec.flow_shift,
        "audio_flow_shift": spec.audio_flow_shift,
        "task": spec.task,
        "effective_delta_scale": spec.effective_delta_scale,
    }
    if steps is not None and steps != spec.num_inference_steps:
        report.fail(
            "steps_mismatch",
            f"request wants {steps} steps, artefact {spec.artifact} is distilled for "
            f"{spec.num_inference_steps}",
        )
    if flow_shift is not None and abs(flow_shift - spec.flow_shift) > 1e-9:
        report.fail(
            "flow_shift_mismatch",
            f"request flow_shift={flow_shift}, artefact requires {spec.flow_shift} "
            "(768p files are 6, except 8step_v1.2 which is 12)",
        )
    if audio_flow_shift is not None and abs(audio_flow_shift - spec.audio_flow_shift) > 1e-9:
        report.fail(
            "audio_flow_shift_mismatch",
            f"request audio_flow_shift={audio_flow_shift}, family requires {spec.audio_flow_shift}",
        )
    if task is not None and task != spec.task:
        report.fail(
            "task_mismatch",
            f"request task={task!r}, this artefact serves {spec.task!r} (T2VA/FL2VA); "
            "Ref2VA artefacts are a different file and must not be substituted",
        )
    if scale is not None and abs(scale - 1.0) > 1e-9:
        report.fail(
            "scale_not_unity",
            f"adapter scale={scale}; the published contract is applied at scale 1.0 and "
            f"alpha={spec.alpha}, so scale*alpha/rank is {spec.effective_delta_scale:.6g}",
        )
    if not report.findings:
        report.note("request_matches_contract", "steps/shift/task/scale match the artefact")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alias", required=True, help="prospective variant alias, e.g. minimax-h3-turbo-fl2va-8-v12")
    parser.add_argument("--artifact", type=Path, help="path to the downloaded .safetensors")
    parser.add_argument("--receipt", type=Path, help="optional JSON receipt to write")
    parser.add_argument("--request-steps", type=int)
    parser.add_argument("--request-flow-shift", type=float)
    parser.add_argument("--request-audio-flow-shift", type=float)
    parser.add_argument("--request-task")
    parser.add_argument("--request-scale", type=float)
    args = parser.parse_args(argv)

    artifact_mode = args.artifact is not None
    request_mode = args.request_steps is not None or args.request_flow_shift is not None or args.request_task is not None
    if artifact_mode == request_mode:
        parser.error("choose exactly one of --artifact or the --request-* checks")

    if artifact_mode:
        report = inspect_artifact(args.alias, args.artifact)
    else:
        report = check_request(
            args.alias,
            steps=args.request_steps,
            flow_shift=args.request_flow_shift,
            audio_flow_shift=args.request_audio_flow_shift,
            task=args.request_task,
            scale=args.request_scale,
        )

    payload = report.as_dict()
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(text + "\n", encoding="utf-8")
    print(text)
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())