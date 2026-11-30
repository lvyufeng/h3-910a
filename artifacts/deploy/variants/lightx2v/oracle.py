#!/usr/bin/env python3
"""Independent oracle for the LightX2V v1.2 8-step adapter.

Purpose: decide, *before* anything is launched or merged, whether an artifact and
a base checkpoint agree with the pinned upstream contract, and -- if they do --
emit the exact offline compose plan (which adapter rows land in which native
weight rows, in which dtype) without writing anything.

The oracle is deliberately independent of the deployed runtime: it re-derives the
mapping from ``upstream_contract.py`` and compares it against the *observed*
headers.  A runtime that silently disagrees will therefore fail this oracle
instead of producing a wrong video.

Inputs are header facts only -- ``{tensor name: (dtype, shape)}`` -- so it runs
from a bounded header read, needs no accelerator, and can be exercised in tests
with synthetic facts.

Exit codes: ``0`` pass, ``2`` contract violation, ``3`` something the oracle
cannot decide here (must be answered on hardware).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import upstream_contract as up  # noqa: E402
from safetensors_header import read_header  # noqa: E402

ALIAS_4 = "minimax-h3-turbo-fl2va-4-v10"
ALIAS_8 = "minimax-h3-turbo-fl2va-8-v12"
EXPECTED_FILENAMES = {
    ALIAS_4: "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
    ALIAS_8: up.V1_2_8STEP_FILENAME,
}
#: Declared per-artifact alphas (publisher metadata / verified artifact facts).
EXPECTED_ALPHAS = {ALIAS_4: 128.0, ALIAS_8: 128.0}
ADALN_ALPHA = up.ADALN_ALPHA


@dataclass
class Oracle:
    alias: str
    findings: list[dict] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    exit_code: int = 0

    def fail(self, code: str, detail: str, exit_code: int = 2) -> None:
        self.findings.append({"code": code, "ok": False, "detail": detail})
        self.exit_code = max(self.exit_code, exit_code)

    def note(self, code: str, detail: str) -> None:
        self.findings.append({"code": code, "ok": True, "detail": detail})

    @property
    def passed(self) -> bool:
        return self.exit_code == 0

    def as_dict(self) -> dict:
        return {
            "alias": self.alias,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "facts": self.facts,
            "findings": self.findings,
        }


def _split(name: str) -> tuple[str, str] | None:
    for suffix, side in ((up.LORA_A_SUFFIX, "A"), (up.LORA_B_SUFFIX, "B"), (up.ALPHA_SUFFIX, "alpha")):
        if name.endswith(suffix):
            return name[: -len(suffix)], side
    return None


def check_artifact(
    alias: str,
    facts: dict[str, tuple[str, tuple[int, ...]]],
    *,
    metadata: dict[str, str] | None = None,
    filename: str | None = None,
    accept_legacy_vector_alpha: bool = False,
    alpha_values: dict[str, float] | None = None,
) -> Oracle:
    """Validate one artifact's header facts against the pinned contract."""

    oracle = Oracle(alias=alias)
    if alias not in EXPECTED_FILENAMES:
        oracle.fail("unknown_alias", f"{alias!r} is not a supported variant alias")
        return oracle
    expected_name = EXPECTED_FILENAMES[alias]
    if filename is not None and filename != expected_name:
        oracle.fail(
            "filename_is_the_contract",
            f"expected {expected_name!r}, got {filename!r}; the filename encodes the sampler contract",
        )
    require_adaln = alias == ALIAS_8
    spec = up.turbo_spec_from_filename(expected_name)
    assert spec is not None
    oracle.facts["expected_spec"] = spec

    # --- pair extraction -------------------------------------------------
    pairs: dict[str, dict[str, str]] = {}
    alphas: dict[str, str] = {}
    for name in facts:
        split = _split(name)
        if split is None:
            oracle.fail("unconsumed_tensor", f"{name!r} is not a LoRA pair or alpha tensor")
            continue
        target, side = split
        if side == "alpha":
            alphas[target] = name
        else:
            pairs.setdefault(target, {})[side] = name

    incomplete = sorted(t for t, sides in pairs.items() if set(sides) != {"A", "B"})
    if incomplete:
        oracle.fail("incomplete_pairs", f"{len(incomplete)} target(s) missing one side: {incomplete[:5]}")

    observed = set(pairs)
    expected = up.expected_raw_targets(require_adaln=require_adaln)
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    oracle.facts["target_counts"] = {
        "observed": len(observed),
        "expected": len(expected),
        "rank128_expected": len(up.expected_raw_targets(require_adaln=False)),
        "adaln_expected": len(up.ADALN_RAW_TARGETS) if require_adaln else 0,
        "missing": missing[:8],
        "unexpected": unexpected[:8],
    }
    if missing:
        oracle.fail("missing_targets", f"{len(missing)} published target(s) absent: {missing[:5]}")
    if unexpected:
        oracle.fail("unexpected_targets", f"{len(unexpected)} non-published target(s): {unexpected[:5]}")

    # --- shape, rank, alpha per target ----------------------------------
    rank128_ranks: set[int] = set()
    adaln_ranks: set[int] = set()
    per_target_alpha: dict[str, float] = {}
    for target in sorted(observed & expected):
        sides = pairs[target]
        if set(sides) != {"A", "B"}:
            continue
        a_shape = facts[sides["A"]][1]
        b_shape = facts[sides["B"]][1]
        is_adaln = target in up.ADALN_RAW_TARGETS
        if is_adaln:
            suffix = "norm_out.linear" if target == up.ADALN_NORM_TARGET else "adaln_proj.linear"
            in_dim, out_dim = up.ADALN_TARGET_DIMS[suffix]
            want_rank = up.ADALN_RANK
            adaln_ranks.add(a_shape[0] if a_shape else 0)
        else:
            suffix = next(s for s in up.RAW_TARGET_SUFFIXES if target.endswith(s))
            in_dim, out_dim = up.RAW_TARGET_DIMS[suffix]
            want_rank = up.TURBO_RANK
            rank128_ranks.add(a_shape[0] if a_shape else 0)
        want_a = (want_rank, in_dim)
        want_b = (out_dim, want_rank)
        if tuple(a_shape) != want_a or tuple(b_shape) != want_b:
            oracle.fail(
                "shape_mismatch",
                f"{target}: A{a_shape}/B{b_shape} != A{want_a}/B{want_b}",
            )
        if target in alphas:
            dtype, shape = facts[alphas[target]]
            rank = len(shape)
            # The verified v1.2 artifact stores 363 rank-0 ``.alpha`` tensors with
            # shape [] and dtype BF16.  A rank-1 [1] tensor is accepted only when
            # the caller explicitly opts into the legacy contract.
            if rank == 0:
                pass
            elif rank == 1 and shape[0] == 1 and accept_legacy_vector_alpha:
                oracle.note("alpha_rank1_legacy", f"{alphas[target]} uses the optional [1] contract")
            else:
                oracle.fail(
                    "alpha_not_scalar",
                    f"{alphas[target]} has shape {shape}; the verified artifact uses rank-0 [] "
                    "(pass --accept-rank1-alpha only for a separate accepted contract)",
                )
            if dtype != "BF16":
                oracle.note("alpha_dtype", f"{alphas[target]} is {dtype}, verified artifact uses BF16")
            per_target_alpha[target] = None  # literal value checked from the real file below

    oracle.facts["ranks"] = {
        "rank128_pair_ranks": sorted(rank128_ranks),
        "adaln_pair_ranks": sorted(adaln_ranks),
    }
    if rank128_ranks and rank128_ranks != {up.TURBO_RANK}:
        oracle.fail("main_rank_wrong", f"rank-128 pairs report ranks {sorted(rank128_ranks)}")
    if require_adaln and adaln_ranks != {up.ADALN_RANK}:
        oracle.fail("adaln_rank_wrong", f"AdaLN pairs report ranks {sorted(adaln_ranks)}")

    # --- alpha coverage: all-or-nothing, and the two groups differ ------
    if alphas:
        missing_alpha = sorted(observed - set(alphas))
        stray_alpha = sorted(set(alphas) - observed)
        if missing_alpha or stray_alpha:
            oracle.fail(
                "alpha_coverage",
                f"per-target alphas must cover every pair: missing={len(missing_alpha)} "
                f"{missing_alpha[:3]}, stray={len(stray_alpha)} {stray_alpha[:3]}",
            )
        if require_adaln and not per_target_alpha:
            oracle.fail("adaln_alpha_missing", "v1.2 needs a per-target alpha for every AdaLN pair")
    elif require_adaln:
        oracle.fail("adaln_alpha_missing", "v1.2 artifact carries no per-target alpha tensors")

    # --- literal alpha values, decoded with the standard library only ----
    if alpha_values:
        expected_main = EXPECTED_ALPHAS[alias]
        bad: list[str] = []
        for target, value in sorted(alpha_values.items()):
            want = ADALN_ALPHA if target in up.ADALN_RAW_TARGETS else expected_main
            if abs(value - want) > 1e-6:
                bad.append(f"{target}={value:g} (want {want:g})")
        oracle.facts["alpha_values"] = {
            "checked": len(alpha_values),
            "main_alpha": expected_main,
            "adaln_alpha": ADALN_ALPHA if require_adaln else None,
        }
        if bad:
            oracle.fail("alpha_value_mismatch", f"{len(bad)} literal alpha(s) wrong: {bad[:5]}")
        else:
            oracle.note("alpha_values_verified", f"{len(alpha_values)} rank-0 alpha tensors decoded")

    metadata = metadata or {}
    declared = metadata.get("alpha")
    oracle.facts["declared_metadata_alpha"] = declared
    if declared is not None:
        try:
            value = float(declared)
        except (TypeError, ValueError):
            oracle.fail("alpha_unparseable", f"metadata alpha={declared!r}")
        else:
            if require_adaln and value not in (EXPECTED_ALPHAS[alias],):
                oracle.fail(
                    "alpha_pin_mismatch",
                    f"metadata alpha={value:g}, verified artifact declares {EXPECTED_ALPHAS[alias]:g}",
                )
    key_format = metadata.get("key_format")
    if key_format not in (None, "minimax-h3-diffusers"):
        oracle.fail("key_format", f"artifact declares key_format={key_format!r}")
    if not require_adaln:
        oracle.note("four_step_artifact", "rank-128 pairs only; no timestep-modulation branch")
    else:
        oracle.note(
            "v1_2_branch_verified",
            f"{len(up.ADALN_RAW_TARGETS)} AdaLN pairs (50 blocks + norm_out.linear) at rank "
            f"{up.ADALN_RANK}, alpha {ADALN_ALPHA:g}, shift {spec['video_shift']:g}/{spec['audio_shift']:g}",
        )
    return oracle


def compose_plan(
    alias: str,
    artifact_facts: dict[str, tuple[str, tuple[int, ...]]],
    base_facts: dict[str, tuple[str, tuple[int, ...]]],
    *,
    main_alpha: float,
) -> Oracle:
    """Derive the offline merge plan and prove its arithmetic from headers only.

    Every step is checked against the *base* header: the fused weight must exist
    with the expected shape, the row range must fit inside it, and the target
    dtype must not be narrowed (the 910A contract keeps FP32 front/time/final
    parameters; those are precision islands, not merge slack).
    """

    oracle = Oracle(alias=alias)
    expected = up.expected_raw_targets(require_adaln=alias == ALIAS_8)
    contributions: dict[str, list[dict]] = {}
    dtype_policy: dict[str, str] = {}
    unproven: list[str] = []

    for name in artifact_facts:
        split = _split(name)
        if split is None or split[1] != "A":
            continue
        raw = split[0]
        if raw not in expected:
            continue
        target = up.native_target(raw, alpha=ADALN_ALPHA if raw in up.ADALN_RAW_TARGETS else main_alpha)
        base = base_facts.get(target.weight)
        if base is None:
            oracle.fail("base_weight_missing", f"{raw} -> {target.weight} not in base")
            continue
        base_dtype, base_shape = base
        # A single raw target can map to several row ranges (fused qkv segment,
        # fused gate/up halves); each must fit inside the base rows.
        for start, stop in target.row_ranges:
            if stop > base_shape[0]:
                oracle.fail(
                    "row_range_out_of_bounds",
                    f"{raw} -> {target.weight} rows {start}:{stop} exceed {base_shape[0]}",
                )
        expected_rows = {3 * up.ATTENTION_INNER_SIZE: "qkv", 2 * up.FFN_HIDDEN_SIZE: "fc1"}
        if base_shape[0] in expected_rows and not target.row_ranges and len(target.row_ranges) == 0:
            oracle.fail(
                "fused_target_needs_rows",
                f"{raw} maps to fused {target.weight}{base_shape} without row ranges",
            )
        dtype_policy[target.weight] = base_dtype
        if base_dtype not in up.MERGED_TARGET_DTYPES:
            oracle.fail(
                "merged_target_dtype_unexpected",
                f"{target.weight} is {base_dtype}; merged targets are compute-dtype "
                f"({', '.join(up.MERGED_TARGET_DTYPES)}), never an FP32 island. "
                "FP32 islands are enumerated in MINIMAX_H3_FP32_PARAM_NAMES.",
            )
        contributions.setdefault(target.weight, []).append(
            {
                "raw_target": raw,
                "rank": target.rank,
                "alpha": target.alpha,
                "scaling": target.alpha / target.rank,
                "b_needs_gate_swap": target.b_needs_gate_swap,
                "row_ranges": list(target.row_ranges),
                "adapter_dims": list(target.dims),
            }
        )

    fused_qkv = sum(1 for w in contributions if w.endswith(".qkv_proj.weight"))
    fused_fc1 = sum(1 for w in contributions if w.endswith(".mlp.fc1.weight"))
    oracle.facts["plan"] = {
        "target_weights": len(contributions),
        "fused_qkv_weights": fused_qkv,
        "fused_fc1_weights": fused_fc1,
        "dtype_policy": {
            "preserve_base_dtype": True,
            "observed_dtypes": {
                dtype: sum(1 for d in dtype_policy.values() if d == dtype)
                for dtype in sorted(set(dtype_policy.values()))
            },
            # Measured, never assumed: how many merged targets the base header
            # declares as FP32.  Should be 0, because the enumerated FP32 islands
            # are patch/time/final projections that no adapter target touches.
            "fp32_declared_by_header": sum(1 for d in dtype_policy.values() if d == "F32"),
            "fp32_island_names_enumerated": len(up.FP32_PARAM_NAMES),
            "fp32_islands_source": up.FP32_ISLANDS_SOURCE,
            "adapter_targets_overlapping_fp32_islands": sorted(
                w for w in dtype_policy
                if w.rsplit(".", 1)[0] in {n.rsplit(".", 1)[0] for n in up.FP32_PARAM_NAMES}
            ),
        },
        "contributions_sample": {
            k: contributions[k] for k in sorted(contributions)[:3]
        },
    }
    # qkv row order is the vLLM convention, not something upstream states; the
    # gate/up swap IS proven by upstream code, so only qkv is left unproven.
    # The grouped QKV layout is proven from the round-124 source, and fc1
    # gate-first from the same load_weights, so neither is an open mapping risk.
    assert up.QKV_GROUPED_LAYOUT_PROVEN and up.FC1_SAFE_MERGE_PROVEN
    oracle.note(
        "native_grouped_layout_proven",
        f"{fused_qkv} fused qkv weight(s) use per-head grouped rows "
        f"({up.NUM_ATTENTION_HEADS} heads x {up.ATTENTION_HEAD_DIM} dim, stride "
        f"{up.QKV_GROUP_STRIDE}) per {up.QKV_LAYOUT_SOURCE}; fc1 is gate-first",
    )
    oracle.facts["qkv_native_layout"] = {
        "grouped_per_head": up.QKV_GROUPED_LAYOUT_PROVEN,
        "num_attention_heads": up.NUM_ATTENTION_HEADS,
        "attention_head_dim": up.ATTENTION_HEAD_DIM,
        "group_stride": up.QKV_GROUP_STRIDE,
        "source": up.QKV_LAYOUT_SOURCE,
        "row_ranges_per_projection": up.NUM_ATTENTION_HEADS,
        "fc1_gate_first": up.FC1_GATE_FIRST,
        "permutation_sha256": hashlib.sha256(
            json.dumps(up.grouped_row_permutation()).encode()
        ).hexdigest(),
    }
    # Adaptation is still not authorised: the mapping is proven from source, but
    # no hardware equivalence test has been run and the precision islands have
    # not been verified against the real base header.
    unproven.append(
        "no hardware equivalence test: the 8-step offline-composed output has not been "
        "compared against the runtime-adapter output"
    )
    oracle.facts["unproven"] = unproven
    for item in unproven:
        oracle.fail("adaptation_gate", item, exit_code=3)
    if not contributions:
        oracle.fail("empty_plan", "no adapter target maps onto the base")
    return oracle


def _decode_bf16_word(word: int) -> float:
    """Decode one BF16 bit pattern to a Python float using only the stdlib."""

    return struct.unpack("<f", struct.pack("<I", (word & 0xFFFF) << 16))[0]


def read_alpha_values(path: Path, facts: dict[str, tuple[str, tuple[int, ...]]]) -> dict[str, float]:
    """Read every ``.alpha`` scalar straight from the file, independently of torch.

    The verified artifact stores 363 rank-0 BF16 alphas; each is two bytes, so
    this is a handful of seeks and a struct unpack -- no tensor library, no
    full-file load.
    """

    from safetensors_header import _data_start, read_header  # noqa: PLC0415

    _, entries = read_header(path)
    start = _data_start(path)
    values: dict[str, float] = {}
    with path.open("rb") as handle:
        for name, entry in entries.items():
            if not name.endswith(".alpha"):
                continue
            dtype, shape = facts.get(name, (entry.dtype, entry.shape))
            if shape != () and shape != (1,):
                continue
            if entry.nbytes not in (2, 4):
                continue
            handle.seek(start + entry.begin)
            raw = handle.read(entry.nbytes)
            if entry.nbytes == 2:
                values[name[: -len(".alpha")]] = _decode_bf16_word(int.from_bytes(raw, "little"))
            else:
                values[name[: -len(".alpha")]] = struct.unpack("<f", raw)[0]
    return values


def verify_artifact_sha(alias: str, artifact: Path) -> tuple[list[dict], int]:
    """Run the existing artifact guard first: a wrong file must never reach the oracle."""

    import inspect_artifact as guard  # noqa: PLC0415

    verification = guard.inspect_artifact(alias, artifact)
    return [
        {"code": f"guard:{f.code}", "ok": f.ok, "detail": f.detail}
        for f in verification.findings
    ], verification.exit_code


def _facts_from_file(path: Path) -> tuple[dict, dict[str, str]]:
    metadata, entries = read_header(path)
    return {name: (entry.dtype, entry.shape) for name, entry in entries.items()}, metadata


def read_base_facts(path: Path) -> dict:
    """Read a whole indexed trunk without materializing any source tensors."""
    if not path.is_dir():
        return _facts_from_file(path)[0]
    candidates = [path / name for name in (
        "model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json",
    ) if (path / name).is_file()]
    if len(candidates) != 1:
        raise ValueError("expected exactly one transformer safetensors shard index")
    index = json.loads(candidates[0].read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("invalid or empty weight_map")
    result = {}
    for name in sorted(set(weight_map.values())):
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("unexpected shard filename in index")
        shard = path / name
        if shard.is_symlink():
            raise ValueError("indexed shard cannot be a symlink")
        facts, _ = _facts_from_file(shard)
        if any(key in result or weight_map.get(key) != name for key in facts):
            raise ValueError(f"indexed shard contains duplicate or unexpected tensor: {name}")
        result.update(facts)
    if set(result) != set(weight_map):
        raise ValueError("indexed tensor census differs from header entries")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alias", required=True, choices=sorted(EXPECTED_FILENAMES))
    parser.add_argument("--artifact", type=Path, help="real adapter file (header read only)")
    parser.add_argument("--base", type=Path,
                        help="base transformer shard or directory containing all indexed shards (read only)")
    parser.add_argument("--facts", type=Path, help="JSON {name: [dtype, shape]} for synthetic runs")
    parser.add_argument("--json", type=Path, help="write the report here")
    parser.add_argument("--accept-rank1-alpha", action="store_true",
                        help="accept the optional [1] alpha contract instead of the verified rank-0 []")
    args = parser.parse_args(argv)

    if args.facts:
        payload = json.loads(args.facts.read_text())
        artifact_facts = {k: (v[0], tuple(v[1])) for k, v in payload["artifact"].items()}
        metadata = payload.get("metadata", {})
        filename = payload.get("filename", EXPECTED_FILENAMES[args.alias])
        base_facts = {k: (v[0], tuple(v[1])) for k, v in payload.get("base", {}).items()}
    else:
        if args.artifact is None:
            parser.error("give --artifact or --facts")
        guard_findings, guard_code = verify_artifact_sha(args.alias, args.artifact)
        artifact_facts, metadata = _facts_from_file(args.artifact) if guard_code == 0 else ({}, {})
        filename = args.artifact.name
        base_facts = read_base_facts(args.base) if args.base is not None and guard_code == 0 else {}

    alpha_values = None
    if not args.facts and args.artifact is not None and guard_code == 0:
        alpha_values = read_alpha_values(args.artifact, artifact_facts)
    if not args.facts and guard_code != 0:
        report = Oracle(alias=args.alias)
    else:
        report = check_artifact(args.alias, artifact_facts, metadata=metadata, filename=filename,
                                accept_legacy_vector_alpha=args.accept_rank1_alpha,
                                alpha_values=alpha_values)
    if not args.facts and args.artifact is not None:
        report.findings = guard_findings + report.findings
        report.facts["artifact_guard_exit_code"] = guard_code
        report.facts["artifact_sha256_prechecked"] = True
        if guard_code != 0:
            report.fail("artifact_guard_failed",
                        f"artifact guard exit {guard_code}; refusing to oracle an unverified file")
    if base_facts:
        plan = compose_plan(args.alias, artifact_facts, base_facts, main_alpha=EXPECTED_ALPHAS[args.alias])
        report.facts["compose_plan"] = plan.facts.get("plan")
        report.facts["compose_unproven"] = plan.facts.get("unproven", [])
        # The grouped-layout receipt travels with the report so a reviewer can
        # see the proven row layout and its permutation digest directly.
        report.facts["qkv_native_layout"] = plan.facts.get("qkv_native_layout")
        report.findings.extend(plan.findings)
        report.exit_code = max(report.exit_code, plan.exit_code)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report.as_dict(), indent=2, sort_keys=True) + "\n")
    print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())