#!/usr/bin/env python3
"""Offline readiness check for Issue #17 numeric gate 2 (8-rank single step).

This script never imports torch/torch_npu, never opens a device, and never
modifies a file.  It only reads repository sources and previously committed
receipts/JSON, then prints a JSON readiness report and exits non-zero while any
blocking mismatch remains.

What "ready" would mean here: the two kernels currently mounted only in the
single-card diagnostic path (C168/C167) can be mounted in the production 8-rank
single-step comparison path with the same model, topology and shapes.  Today
they cannot, and the printed mismatches are the concrete blockers.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]


def text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8", errors="replace")


def has(rel: str, needle: str) -> bool:
    p = ROOT / rel
    return p.is_file() and needle in p.read_text(encoding="utf-8", errors="replace")


def main() -> int:
    checks: list[dict] = []
    mismatches: list[str] = []

    def check(name: str, ok: bool, detail: str, blocking: bool = True) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail,
                       "blocking": bool(blocking)})
        if blocking and not ok:
            mismatches.append(f"{name}: {detail}")

    # ------------------------------------------------------------------
    # 1. Production entry point and topology
    # ------------------------------------------------------------------
    serve = "artifacts/deploy/serve_h3.sh"
    service = "artifacts/deploy/h3_service.py"
    check("production_entry_present",
          has(serve, "h3_service.py") and has(service, "class EngineHolder"),
          f"{serve} launches {service}; EngineHolder builds Omni")
    svc = text(service)
    check("production_tp2_usp4",
          "tensor_parallel_size=2" in svc and "ulysses_degree=4" in svc
          and "text_encoder_tp_size=8" in svc,
          "h3_service._engine_kwargs pins DiT TP2 + USP4 + encoder TP8 "
          "(h3_service.py:195-213)")
    check("production_attention_dispatch",
          has("artifacts/diagnostics/round123/h3_910a_attn.py",
              "out = _fa.flash_attention_910a(query, key, value, n_pad=_n_pad)")
          and has("artifacts/diagnostics/round126/native_sources/fa910a.py",
                  "def flash_attention_910a(q, k, v, scale=None, stream=None, n_pad=0)"),
          "h3_910a_attn.py:413-414 calls fa910a.flash_attention_910a; the "
          "deployed wrapper builds/selects per-(B,H,N,D) kernels in fa910a.py")
    check("production_fa_swappable",
          has("artifacts/deploy/h3_optimizations.py",
              "deployed.flash_attention_910a = trim_mod.flash_attention_910a")
          and has("artifacts/deploy/h3_perf_switches.py",
                  "deployed.flash_attention_910a = trim_mod.flash_attention_910a"),
          "production already swaps the module-level FA callable in-process "
          "(h3_optimizations.py:138, h3_perf_switches.py:45)")

    # ------------------------------------------------------------------
    # 2. The 8-rank single-step comparison harness
    # ------------------------------------------------------------------
    harness = "artifacts/diagnostics/round126/benchmark_actual_attention126.py"
    htext = text(harness) if (ROOT / harness).is_file() else ""
    check("gate2_harness_present", bool(htext), harness)
    check("gate2_harness_8_ranks",
          "init_distributed_environment(world_size=8" in htext,
          "harness initialises an 8-rank HCCL world (line 135)")
    check("gate2_harness_rank_max",
          "torch.distributed.all_reduce(elapsed_tensor,op=torch.distributed.ReduceOp.MAX)" in htext,
          "rank-max step time via all_reduce(MAX) (lines 387-389)")
    check("gate2_harness_numeric_compare",
          "relative_RMS_vs_R124_NPU_baseline" in htext
          and "NPU_prediction_step" in htext,
          "rank0 compares against pinned R124 NPU predictions (lines 398-405)")
    check("gate2_mount_pattern",
          has("artifacts/diagnostics/round247/deployed/run_trim247.py",
              "deployed.flash_attention_910a = trim_mod.flash_attention_910a"),
          "R247 mounted an FA implementation into the 8-rank harness by "
          "replacing the module-level callable before importing the benchmark")

    # ------------------------------------------------------------------
    # 3. Diagnostic FA v6 identity and shape
    # ------------------------------------------------------------------
    adm = json.loads(text("artifacts/deploy/variants/convrot/e2e/c168-admission.json"))
    fa = adm["fa_next_v6"]
    c168 = text("artifacts/deploy/variants/convrot/e2e/c168_worker.py")
    v6src = text("artifacts/deploy/variants/convrot/fa_next/fa_next_v6_kernel.py")
    check("fa_v6_object_pin",
          fa["object_sha256"] == "9e92a5cfb449a8e831e255db228c953c55e75700c58873672e47fb269ce38e42"
          and fa["symbol"] == "fa_next_v6_br128_bc256__kernel0"
          and fa["block_dim"] == 32,
          "object 9e92a5cf..., symbol fa_next_v6_br128_bc256__kernel0, blockDim 32 "
          "(c168-admission.json)")
    check("fa_v6_built_for_diagnostic_shape",
          "b, h, n, d = 1, 56, 12992, 128" in c168,
          "build descriptor is hard-coded to (B=1,H=56,N=12992,D=128) "
          "(c168_worker.py:854)")
    check("fa_v6_tail_mask_is_two_columns",
          "scores[n1 - 1, row, 14].set_as" in v6src
          and "N=12992, live L=12990" in v6src,
          "the only masking is a static last-two-column mask for N=12992/live=12990 "
          "(fa_next_v6_kernel.py:126-131,178-181)")
    check("fa_v6_core_budget_32",
          "instance.core_num = min(instance.core_num, 32)" in c168,
          "diagnostic build clamps to 32 cores (c168_worker.py:869); production "
          "FA runs 30-core kernels (R223/R250)")

    # ------------------------------------------------------------------
    # 4. Production geometry (from committed receipts/results)
    # ------------------------------------------------------------------
    r223 = text("artifacts/diagnostics/round223/RESULTS.md")
    check("production_geometry_recorded",
          "attention 每 rank token 数 N | 41792（kernel N 43776）" in r223
          and "GEMM 每 rank token M | 10448" in r223
          and "out_proj | 5376×10752 / 5376×14336 / 7168×5376 / 3584×5376" in r223,
          "R223: per-rank attention N=41792 (kernel 43776, key limit 41769), "
          "per-rank GEMM M=10448; local out_proj K=3584")
    check("production_fa_kernel_name",
          "b1_h7_n43776_d128_br128_bc304_c30_k41769_v3__kernel0"
          in text("artifacts/diagnostics/round126/actual_FA_profile126_rank0.json"),
          "R126 launch receipt records B=1,H=7,N=43776,D=128, blockDim=30, "
          "key limit 41769")
    check("production_projection_is_fp16",
          has("artifacts/deploy/h3_optimizations.py",
              "cls = T._MiniMaxH3HalfInputFP32OutputLinearMethod")
          and has("artifacts/deploy/h3_optimizations.py",
                  "UnquantizedLinearMethod as _UQ"),
          "production projection wrappers are the FP16 guard "
          "(h3_optimizations.py:56-86) and UnquantizedLinearMethod (88-125); "
          "there is no INT8 activation/quantisation step")

    # ------------------------------------------------------------------
    # 5. Activation kernel identity/shape
    # ------------------------------------------------------------------
    act = "artifacts/deploy/variants/convrot/e2e/c167_activation.py"
    atext = text(act)
    check("activation_k_only_3_k_values",
          "K_VALUES = (5376, 7168, 14336)" in atext,
          "emitter admits only K in {5376,7168,14336} (c167_activation.py:65)")
    check("activation_k_only_m1024_built",
          "C167_BUILD_SHAPES = ((1024, 5376), (1024, 7168), (1024, 14336))" in atext,
          "only M=1024 objects are built/pinned (c167_activation.py:383-429)")
    kernels = adm["activation_tik"]["kernels"]
    check("activation_k_pins_match",
          len(kernels) == 3 and all(k["m"] == 1024 for k in kernels)
          and {k["k"] for k in kernels} == {5376, 7168, 14336}
          and all(k["block_dim"] == 24 for k in kernels),
          "three M=1024, blockDim=24 kernels with pinned object sha256 "
          "(c168-admission.json)")
    check("activation_k_no_production_mount",
          not any("ResidentProjection" in p.read_text(encoding="utf-8", errors="replace")
                  or "activation_lane" in p.read_text(encoding="utf-8", errors="replace")
                  for p in (ROOT / "artifacts/deploy").rglob("*.py")
                  if "variants/convrot" not in p.as_posix()),
          "grep of artifacts/deploy outside convrot finds no ResidentProjection "
          "or activation_lane; the production path has no INT8 quant mount point")

    # ------------------------------------------------------------------
    # Concrete mismatch table (all currently blocking)
    # ------------------------------------------------------------------
    mismatches.extend([
        "FA shape: diagnostic B=1,H=56,N=12992,live=12990, only 2 invalid columns "
        "vs production B=1,H=7,N=41792 (kernel 43776, valid keys 41769, n_pad=23)",
        "FA core/tile: diagnostic blockDim=32, Br=128/Bc=256 vs production "
        "blockDim=30, Br=128/Bc=304 (or 384), runtime core budget 30",
        "FA dispatch: diagnostic p.fused.raw_call (c168_worker.py:960+) vs "
        "production fa910a.flash_attention_910a (h3_910a_attn.py:413-414)",
        "FA gate-1 scope: v6-vs-v4 bit-identity was measured only on synthetic "
        "operands at the diagnostic shape; it does not transfer to the production shape/model",
        "Activation mount: diagnostic block_projections.ResidentProjection.__call__ "
        "(c168_worker.py:728-786) has no production counterpart; production projections "
        "are FP16 torch.mm wrappers",
        "Activation shape: production per-rank GEMM M=10448 and local out_proj K=3584; "
        "built kernels are M=1024 and K in {5376,7168,14336}",
        "Model/artifact: C168 runs the ConvRot INT8 single-card model "
        "(model_hash e889202c..., e2e/c168-admission.json); the 8-rank harness runs "
        "the FP16 FL2VA checkpoint at /home/mseco/models/MiniMax-H3/FL2VA/transformer "
        "(run_trim247.py:47), so a kernel-only A/B would compare different models",
    ])

    blocking = [m for m in mismatches if m]
    report = {
        "schema": "h3.gate2.readiness/v1",
        "scope": "offline static check only; no device, no production change",
        "ready_for_gate2_mount": not blocking,
        "checks": checks,
        "blocking_mismatches": blocking,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not blocking else 1


if __name__ == "__main__":
    raise SystemExit(main())
