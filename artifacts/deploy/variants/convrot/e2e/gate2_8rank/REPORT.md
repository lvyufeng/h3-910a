# Issue #17 numeric gate 2 — 8-rank single-step full-model comparison

**Status: feasibility and preparation only.** No device was touched, no lease was
taken, no production code was modified, and no kernel was mounted anywhere outside
this new directory. This report is the deliverable requested for the two kernels
that currently exist only in the single-card diagnostic path:

* `fa_next` v6 — TIK FlashAttention-style kernel, Br=128/Bc=256, FP32 scoring,
  single FP16 P, one PV MMAD, static mask on the last two columns, K/V
  double-buffer prefetch; object sha256
  `9e92a5cfb449a8e831e255db228c953c55e75700c58873672e47fb269ce38e42`,
  symbol `fa_next_v6_br128_bc256__kernel0`, blockDim 32.
* fused activation + quantisation TIK kernel —
  `h3_ck_actpack_v3_m1024_k{5376,7168,14336}_r8_b24`, blockDim 24, replaced
  `activation_lane._activation_math` plus the `q.view(M,K//32,32).transpose(0,1).contiguous()`
  pack.

All paths below are repo-root-relative unless stated otherwise. Companion files:
`gate2_plan.json` (machine-readable step list) and `check_readiness.py` (offline
static checker; exits non-zero while a blocking mismatch remains).

---

## 1. Production entry point and the 8-rank single-step comparison path

### 1.1 Production entry point

The production service is launched by `artifacts/deploy/serve_h3.sh`. It sets the
R126-aligned runtime flags, then execs the gateway
(`artifacts/deploy/serve_h3.sh:93-98`):

```
exec "$PY" -u "$HERE/h3_service.py" --model ... --output-root ... --host ... --port ...
```

Relevant production settings:

* `VLLM_OMNI_910A_FLASH_ATTN=1` (`serve_h3.sh:58`), FP16 sequence/text settings
  (`serve_h3.sh:59-63`), FA tile caps `H3_FA_BR_CAP=128`,
  `H3_FA_BC_CAP=384`, `H3_FA_TRIM_Q_LIMIT=41792` (`serve_h3.sh:82-86`).
* The engine configuration is fixed in `h3_service.py:195-213`: `num_gpus=8`,
  **`tensor_parallel_size=2`**, `ulysses_degree=4`, `ring_degree=1`,
  `text_encoder_tp_size=8`, `dtype="half"`, layerwise offload, VAE tiling with
  `vae_patch_parallel_size=8`, `diffusion_attention_backend="TORCH_SDPA"`.
  This is the TP2+USP4 eight-device graph the contract requires.
* Production speedups are installed per worker at startup, not by editing the
  shared runtime: `h3_service_bootstrap` wraps `integration_hooks126.install`,
  which calls `h3_optimizations.install()` and `h3_production_hooks.install()`
  (`artifacts/deploy/h3_service_bootstrap.py:45-70`). `h3_optimizations` swaps
  the FA callable with `deployed.flash_attention_910a = trim_mod.flash_attention_910a`
  (`artifacts/deploy/h3_optimizations.py:126-140`) and replaces the FP16
  projection/guard methods (`h3_optimizations.py:56-125`). The same FA swap is
  available as a switchable perf combo in `h3_perf_switches.py:41-47`.

The production attention dispatch is therefore:

```
H3910AAttentionImpl.forward_npu
  -> fa910a.flash_attention_910a(query, key, value, n_pad=...)
```

* the call site is `artifacts/diagnostics/round123/h3_910a_attn.py:413-414`
  (the deployed copy; `h3_910a_attn.py` is also present under
  `artifacts/diagnostics/round52/source/`):
  `from . import fa910a as _fa; out = _fa.flash_attention_910a(query, key, value, n_pad=_n_pad)`;
* the wrapper (`artifacts/diagnostics/round126/native_sources/fa910a.py:305-416`)
  validates FP16/rank-4/NPU inputs, plans the kernel sequence length and masking
  (`_kernel_sequence_length` at 105-123, `_pad_qkv` at 287-303,
  `_install_key_sequence_limit` at 125-181), builds/caches a kernel **per
  `(B,H,N,D)` shape, tile and runtime core budget** (`_build` at 190-282,
  `_kernel_cache_key` at 183-188), takes the runtime core budget from ACL (30 on
  this host), converts to NZ layout and scales Q inside the wrapper
  (`_flash_attention_core` at 339-407), and launches at
  `fa910a.py:398-400`.

The production projections are the FP16 wrappers, not any INT8 resident
projection: `_MiniMaxH3HalfInputFP32OutputLinearMethod`
(`artifacts/diagnostics/round128/original_sources/transformer.py:495-522`) and
`UnquantizedLinearMethod` (`h3_optimizations.py:88-125`). There is no activation
rotation, INT8 quantisation or packed-operand step in this path.

### 1.2 The 8-rank single-step comparison path

The existing 8-rank single-step full-model comparison is the R126 warm rank-max
harness, `artifacts/diagnostics/round126/benchmark_actual_attention126.py` (the
equivalent `benchmark_dit126.py` is in the same directory). It was reused by
R247 for an FA change: `run_trim247.py` pre-loads the replacement, then calls
`benchmark_actual_attention126.main()` with `--tp 2 --usp 4 --offload native
--audit-sequence strict --steps 0 --warmup 1 --repeats 1`
(`artifacts/diagnostics/round247/deployed/run_trim247.py:43-53`). The R247
launcher shows the process shape (`artifacts/diagnostics/round247/deployed/run_pair247.sh:20-21`):

```
/home/mseco/vllm910a/bin/torch_npu_run --standalone --nproc-per-node 8 <driver.py>
```

What the harness needs:

* **Devices / ranks / world size:** all 8 devices; `world_size=8`, one process per
  rank, `RANK`/`LOCAL_RANK` from the launcher
  (`benchmark_actual_attention126.py:50-53,135-136`).
* **Topology:** TP2 + USP4 fixed by `--tp 2 --usp 4`; the harness asserts
  `tp * usp == 8`, initialises `hccl`, and records `tp_actual`, `tp_group_ranks`
  and `local_heads` (`benchmark_actual_attention126.py:135-152`). With TP2,
  `local_heads == 28` after QKV sharding; the Ulysses all-to-all then trades
  sequence for heads, so each rank attends the full sequence with
  `heads/world_size` local heads (`transformer.py:455-462`). Production receipts
  confirm `local_heads=28` for TP2/USP4 (`round126/actual_FA_profile126_rank0.json`).
* **Weights / fixtures:** the FP16 FL2VA checkpoint on the host
  (`/home/mseco/models/MiniMax-H3/FL2VA/transformer`, `run_trim247.py:47`), the
  pinned R124 baseline directory `/tmp/h3_align12401` and its
  `NPU_sigma_checks124c` predictions (`benchmark_actual_attention126.py:19-20,398`),
  the bundle manifest/`same_initial_sampling123.pt`, and the runtime modules
  `h3_replay123`, the FP32 guards and `matrix_safety126`
  (`benchmark_actual_attention126.py:57-68,226-227`). It must be launched on an
  explicitly claimed, authorized 8-device allocation (the R126/R247 work ran on
  ts-217); the receipt does not itself take a lease.
* **Fresh output dir per label:** the harness refuses to overwrite a rank receipt
  (`benchmark_actual_attention126.py:52-54`), so every case/label needs its own
  pre-created directory.

How it measures and reports:

* **Per-rank and rank-max timing:** each rank synchronizes, measures one
  `model(**fk)` forward, and writes `local_elapsed_s`; a
  `torch.distributed.all_reduce(elapsed_tensor, MAX)` produces
  `rank_max_elapsed_s` (`benchmark_actual_attention126.py:381-391`). Rank 0
  writes `warm_step_median_s`, per-sigma and per-case medians
  (`benchmark_actual_attention126.py:423-429`). Each rank writes its own
  `<out>/candidate_rank{rank}.json` (`:77,96-97`).
* **Numeric comparison:** rank 0 loads the pinned baseline prediction
  `NPU_prediction_step{step}.pt`, compares the candidate's target rows and audio
  to it, and records `bit_identical`, `differing_elements`,
  `relative_RMS_vs_R124_NPU_baseline`, `max_abs_difference`, `finite`
  (`benchmark_actual_attention126.py:105-119,398-405`). The harness docstring is
  explicit: bit-identical is the only automatic pass; any measurable deviation
  is recorded and stops the candidate for user review (`:2-8`).
* **Safety:** strict `MatrixSafetyAudit126` runs every step and records the 155
  matrix checks (`benchmark_actual_attention126.py:226-227,391`); the repo
  contract requires all 155 strict Half checks per step (`AGENTS.md:39`).
* **Scope of "single step":** one full DiT forward replaying a pinned sigma
  snapshot. The harness supports selected steps `{0,10,25,40,48}`
  (`benchmark_actual_attention126.py:20-21,48-50`). It is not a clip and not a
  49-step run.

Recorded production geometry for that graph (used in the obstacle analysis):

| quantity | value | source |
|---|---|---|
| attention per-rank tokens | N = 41792, kernel N = 43776, `n_pad=23`, valid keys = 41769 | `round223/RESULTS.md:13`, `round126/actual_FA_profile126_rank0.json:808-822` |
| attention kernel | `b1_h7_n43776_d128_br128_bc304_c30_k41769_v3__kernel0`, blockDim 30 | `round126/actual_FA_profile126_rank0.json` (same receipt), `round250/RESULTS.md:14` |
| GEMM rows per rank | M = 10448 | `round223/RESULTS.md:15` |
| local projections | qkv 5376×10752, fc1 5376×14336, fc2 7168×5376, out_proj 3584×5376 | `round223/RESULTS.md:16` |

---

## 2. What mounting the two kernels would require, and the obstacles

### 2.1 `fa_next` v6

**How it is mounted today (single-card diagnostic only).** The C168 worker builds
the v6 object inside its private run root with a hard-coded shape descriptor
`b, h, n, d = 1, 56, 12992, 128` (`c168_worker.py:854`), clamps core count to 32
(`c168_worker.py:869`), verifies object sha256 `9e92a5cf...`, metadata sha256
`5f46a1de...`, exported symbol, blockDim 32 and ABI fields
(`c168_worker.py:884-901`), seals the object and registers it through
`lib.fa910a_register` with the symbol read from metadata
(`c168_worker.py:911-928`). It then intercepts the lean runtime's raw attention
call in `wrap_raw_call` (`c168_worker.py:960-1000`) and sends the same operands
through the v6 handle/symbol, keeping a fallback (`FA_NEXT_FALLBACK=1`). The
same file's `install_activation_tik` does the analogous build/verify/seal/register
for the activation kernels (`c168_worker.py:771-786`; builder/registration in
`c167_activation.py:432-530`).

**Obstacles to using it in the 8-rank production comparison:**

1. **Shape and masking are baked into the kernel.** v6 is built for
   B=1, H=56, N=12992 with live=12990 and only the last two columns invalid; the
   only masking is the static `scores[n1 - 1, row, 14/15]` tail
   (`fa_next_v6_kernel.py:126-131,178-181`; header at `:5-6,301,322`). The
   production graph needs B=1, **H=7**, **N=41792** (kernel 43776), **valid keys
   41769**, `n_pad=23`, and the production key-prefix masking
   (`fa910a.py:125-181,305-337`). This is not a parameter change: the static
   two-column tail and the 25-pair full-tile loop assume `n_full=50` and a
   192-wide tail for N=12992 (`fa_next_v6_kernel.py:340-380`). A new kernel
   source variant and a new build are required.
2. **Core budget and tile geometry differ.** The diagnostic object has
   `blockDim=32` and uses Br=128/Bc=256 (`c168-admission.json`,
   `fa_next_v6_kernel.py:5`). The production kernel runs with 30 cores and
   Br=128/Bc=304 (or 384 depending on the registered cap) and enforces
   `blockDim <= runtime core budget` (`fa910a.py:190-282`); the current caps in
   `serve_h3.sh:84-85` are 128/384. A production-shaped rebuild must use the
   30-core budget. New object sha, new metadata, and a new gate-1 measurement.
3. **Different dispatcher and host wrapper.** The diagnostic path calls
   `p.fused.raw_call(op, handle, sym, s, k, v)` and expects the diagnostic
   operand contract (pre-scaled Q/K/V, NZ, LSE); the production path goes through
   `fa910a.flash_attention_910a(q, k, v, scale, stream, n_pad)` which owns
   validation, sequence planning, key-limit masking, NZ conversion, Q scaling
   and per-shape build/cache (`fa910a.py:305-416`). A production mount needs an
   adapter implementing that API (or a new registered attention backend) and a
   worker-local swap following the existing `h3_perf_switches.py:41-47` /
   `h3_optimizations.py:126-140` pattern. The one favorable point: the launch ABI
   is the same five-pointer `fa910a_launch` shape
   (`q,k,v,o,lse` + stream; `fa910a.py:45-49,398-400`), so the adapter can
   launch a v6 object without changing the bridge.
4. **Registration/build in eight workers.** Production spawns a worker per
   rank; each rank must build or reuse the verified object, verify its
   object/metadata digests and exported symbol, seal it and register it. The
   diagnostic build is ~16 s (`c168_readback_20270101/tolerance-report.json`,
   `fa_next.build_s`), so the first-call build must be kept out of the warm
   timing and reported as cold scope, while keeping the baseline cache
   untouched (`AGENTS.md:41`).
5. **Gate-1 evidence does not transfer.** The only recorded v6 result is
   bit-identity against v4 **on synthetic operands at the diagnostic shape**
   (`c168-admission.json`: `observation`), and C168's own comparison is
   tolerance-based against the pinned C140 single-card ConvRot reference. None
   of that compares v6 to the production FA kernel at the production shape.
   If the production shape is adopted, gate 1 must be redone there; otherwise a
   numeric delta observed in gate 2 would be unattributable.
6. **Different model/artifact.** The 8-rank harness runs the FP16 FL2VA
   checkpoint (`run_trim247.py:47`), while C168 runs the ConvRot INT8 DiT with
   `model_hash=e889202c...`
   (`c168-admission.json`; weights path in `real_qkv_inputs.py:19`). A
   production gate-2 A/B therefore cannot reuse C168's single-card references as
   its baseline; it must compare against the same-session control and the pinned
   R124 FP16 predictions.

### 2.2 Fused activation + quantisation kernel

**How it is mounted today.** C167/C168 patch
`block_projections.ResidentProjection.__call__` to replace the activation math
and packed-operand view with one TIK launch per 1024-row tile
(`c168_worker.py:685-786`). The mounted kernels are exactly three M=1024
objects, K∈{5376,7168,14336}, blockDim 24
(`c167_activation.py:383-429`, `c168-admission.json`). The emitter supports any
M multiple of 8 but only K in the fixed set (`c167_activation.py:43,65,276-277`).

**Obstacles:**

1. **There is no production mount point.** The replacement target is the
   ConvRot INT8 `ResidentProjection`. The production FP16 path has neither
   `block_projections.ResidentProjection` nor `activation_lane._activation_math`
   (grep of `artifacts/deploy` outside `variants/convrot` finds neither; see
   `check_readiness.py`). Its projections are the FP16 `torch.mm` wrappers
   (`transformer.py:495-522`, `h3_optimizations.py:56-125`). There is **no
   activation rotation, INT8 quantisation or packed `[K/32,M,32]` operand** to
   replace. Mounting this kernel in the production graph would mean adding the
   whole ConvRot INT8 projection path (a different model and a different
   arithmetic contract), not substituting one kernel.
2. **Production local shapes do not match the built kernels.** Per-rank GEMM
   rows are M=10448 (`round223/RESULTS.md:15`), not 1024; and the local
   projection K values include `out_proj` K=3584 (`round223/RESULTS.md:16`),
   which is outside the emitter's admitted K set {5376,7168,14336}. Even inside
   the ConvRot path, new `(M,K)` variants and their UB proofs/objects would be
   needed (the kernel's UB strategy is per-K, `c167_activation.py:236-263`).
3. **Different model and baseline.** A candidate that mounts this kernel computes
   the ConvRot INT8 model (`model_hash=e889202c...`), while the production
   comparison computes the FP16 model. Comparing them against a single "R124
   FP16" reference would mix the kernel's delta with the entire quantisation
   delta and is not an attributable gate.
4. **Diagnostic stream/sync semantics.** The diagnostic call does a full
   `torch.npu.synchronize()` before the launch and a raw sync after it
   (`c168_worker.py:712-725`) and allocates outputs per tile. That is
   diagnostic-timing code; the production stream/guard contract would have to be
   re-established and re-verified.

**Consequence:** gate 2, as defined (8-rank single-step full-model comparison),
is immediately actionable only for `fa_next` v6, and only after it is rebuilt for
the production shape. For the activation kernel, gate 2 cannot be run against
the production FP16 graph without a separate user decision to bring the ConvRot
INT8 model/path into an 8-rank TP2+USP4 comparison (or to accept a different,
non-production comparison, which the contract does not count as production).

---

## 3. Gate 2 plan

The machine-readable form is `gate2_plan.json`; the steps are:

| step | what it measures | device | pass criteria | authorization |
|---|---|---|---|---|
| **G0** offline readiness and freeze | pins, static shape/topology table, gate-1 applicability, control/candidate manifest | none | `check_readiness.py` output recorded; blocking mismatches resolved or explicitly accepted; selected steps, warmup/repeats, tile caps, reference and tolerance pre-registered | none |
| **G1** production-shape micro-benchmark (conditional) | rebuilt v6 vs production FA on identical production-shape operands, including key-limit masking, NZ, LSE and tail-poison coverage | 1 card | finite; relRMS/max\|diff\|/LSE within pre-approved tolerance; object/metadata/symbol/blockDim recorded; launch counts verified | **yes** (device + any kernel source change) |
| **G2** 8-rank control | baseline single step on all eight devices; TP/USP group identity; 155 strict checks; pinned R124 comparison; cold vs warm timing | 8 devices | 8/8 rank receipts; strict audit passes; finite; rank-max and per-rank timings recorded; kernel symbol/blockDim/launch count recorded | **yes** (8-device lease) |
| **G3** candidate A: `fa_next` v6 | candidate-vs-control single-step deltas; kernel hit evidence; warm rank-max and cold first-call cost; trim/tile/guard interaction | 8 devices | 8/8 receipts; strict checks; candidate kernel proven to run on every rank; deltas within pre-approved tolerance; otherwise stop/restore/report and ask the user | **yes** |
| **G4** candidate B: fused activation | only if the user puts a ConvRot INT8 8-rank path in scope: a fully attributed A/B against a pre-agreed reference | 8 devices if authorized | if in scope: same evidence standard as G3 plus attribution of the INT8 path; if out of scope: recorded as not applicable to gate 2 | **yes**, and a scope decision first |
| **G5** combined A+B | interaction of both kernels on one 8-rank single step | 8 devices | same safety/finiteness; combined deltas within pre-approved tolerance; both kernels proven to run | **yes** |
| **G6** restore/cleanup/decision | restored control timing, repository/cache integrity, lease/process cleanup, per-item user decision | none | control restored within repeat spread; no pinned file changed; clean receipt; decision recorded; no production admission implied | none |

**Cold vs warm scope.** Cold = fresh output directory and fresh kernel cache, so
the first forward includes the one-time build/compile and first-call setup; it is
reported on its own and never folded into the warm number (the diagnostic v6
build was ~16 s, `c168_readback_20270101/tolerance-report.json`). Warm = after
the harness's explicit warmup on the same process and shape, with no rebuild;
gate 2 should use at least `--warmup 2 --repeats 3` rather than R247's
`--warmup 1 --repeats 1`. (The harness currently only records
`elapsed_s_after_explicit_warmup`; cold timing needs a separate driver/run that
records the first call before the warmup loop.)

**Rank-max scope.** Every rank records its own synchronized local elapsed and
the harness forms the step time with `all_reduce(MAX)`
(`benchmark_actual_attention126.py:387-389`). Report per-rank values, the
rank-max for each repeat, the rank-max median/min/max, and peak memory; a
rank-max number is the comparison number, never an average over ranks. Do not
substitute this single-step rank-max timing for whole-clip or 49-step timing,
and do not compare different scopes as if they were the same.

**Reference and tolerance.** The harness's only automatic pass is bit-identical
output. Anything else must be reported and requires the user's item-by-item
decision (`benchmark_actual_attention126.py:2-8`, `AGENTS.md:42`). The native
self-repeat band is not an automatic tolerance (`AGENTS.md:42-43`). The C168
tolerance policy (`tolerance-report.json`: model-numeric relRMS max 0.05,
kernel-delta relRMS max 0.002, LSE relRMS max 1e-6) is a previous, model-specific
decision for the single-card ConvRot run; it must not be silently imported as
the production gate-2 tolerance.

---

## 4. What needs the user's authorization, and the first decision

Nothing in this preparation ran on a device or changed production. The following
need explicit authorization before they happen:

* any device use: G1 (one card) and G2/G3/G5 (all eight devices plus a live,
  explicitly claimed lease and the associated host/time budget);
* any production adapter or production-path change needed to mount `fa_next`
  v6, and any new kernel source/build for the production shape;
* the pre-registered reference and numeric tolerance for G3 (and G4/G5 if they
  proceed);
* any use of the ConvRot INT8 model/path in an 8-rank comparison (G4).

**First decision the user has to make:** what is the *subject* of gate 2?

1. **Production FP16 TP2+USP4 model only** (the contract's production graph).
   Then only `fa_next` v6 has a mount path (after the G1 rebuild/adapter work);
   the fused activation/quantisation kernel has no production mount point and
   must be declared outside gate 2 / kept in the single-card diagnostic path, or
   given its own separately authorized INT8 path.
2. **Authorize bringing the ConvRot INT8 model/path into an 8-rank TP2+USP4
   comparison** so the activation kernel can be exercised. This is a
   model/artifact/arithmetic change, not a kernel substitution, and needs a
   reference and tolerance that account for it.
3. **Run an 8-rank diagnostic with TP off / DP8 on the single-card ConvRot model.**
   This is diagnosis, not the production comparison the contract asks for; it
   cannot be recorded as gate-2 production evidence.

Only after that decision can the reference, the tolerance and the exact
candidate manifest be frozen (G0) and the device steps be scheduled.
