# HyperFlow H3 Flash FL2VA 14B — isolated 6-evaluation FP16 candidate (port skeleton)

Prospective alias **`hyperflow-h3-flash-fl2va-6`** (not registered in any gateway).
Source-only, GPU-free port skeleton + contract tests for the pinned HyperFlow release.
No weights, no media, no service wiring, never run on an accelerator.

## What exists here

| File | Role |
| --- | --- |
| [`hyperflow_fl2va_contract.py`](hyperflow_fl2va_contract.py) | Architecture contract, pinned dual-time sampler, FP16/FP32 dtype policy, staging inventory gate, rank-local TP8 plan, CLI. Standard library only. |
| [`test_hyperflow_fl2va_contract.py`](test_hyperflow_fl2va_contract.py) | 43 paired numeric/reference tests for the contract and sampler. No torch, no checkpoint. |
| [`hyperflow_exec.py`](hyperflow_exec.py) | **Executable dense forward**: dual-time conditioning, per-(pair, modality) AdaLN, factored/SwiGLU blocks, 3-axis RoPE, attention, packed layout, precision lanes, runtime hook, `--selfcheck`. Standard library only. |
| [`test_hyperflow_exec.py`](test_hyperflow_exec.py) | 48 independent execution tests with hand-computed expectations. |

```bash
cd artifacts/deploy/variants/hyperflow
python3 -m unittest -v test_hyperflow_fl2va_contract.py   # 43 contract/sampler tests
python3 -m unittest -v test_hyperflow_exec.py             # 48 execution tests
python3 hyperflow_fl2va_contract.py --plan                # pinned schedule + TP8 plan
python3 hyperflow_fl2va_contract.py --verify-inventory inv.json   # staging gate
python3 hyperflow_exec.py --selfcheck                     # runs a dense forward, prints checks
python3 hyperflow_exec.py --plan                          # hook plan for the pinned release
```

Latest local run: **91 tests OK** (43 + 48) and `--selfcheck` with all 8 invariants true, ~0.13 s.

## Pinned provenance

Weights: `VideoRebirthAI/hyperflow-h3-flash` @ `6834923e1a9ca4d15a2349a622b6677bea1404cb`,
partition `fl2va_bf16` (unquantised; `fl2va_int8_convrot` / `fl2va_gguf` are **not** used).
`config.json`: `_class_name HyperFlowH3FlashTransformer3DModel`, hidden 5376, layers 50,
heads 56×128, ffn 14336, in 24, audio in 32, text 5120, freq 256, time-embed hidden 5376,
**time_embed_dim 16**, **hyperflow_gate 0.25**, **dropped_blocks [6,21,22]**,
`lowrank_ranks` (102 entries, transcribed verbatim).

**Sampler oracle** (this is the correction that matters):
`Video-Rebirth/hyperflow-h3-flash` @ `dc67ea77de7795a570a41f98dc97e48f66a5828b`,
`src/hyperflow_h3_flash/schedule.py` and `src/hyperflow_h3_flash/blocks.py`.

## The sampler is pinned, not reconstructed

`schedule.SIGMA_GRIDS` publishes the raw unshifted grids; `blocks.py` applies
`shift_sigmas(grid, VIDEO_SHIFT=12.0)` and `shift_sigmas(grid, AUDIO_SHIFT=3.0)`:

```
4: (1.0, 0.681872, 0.205019, 0.036496, 0.0)
6: (1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0)
8: (1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0)
```

Only these three grids exist; `sigma_grid(12)` raises. `shift_sigmas` is
`shift*s/(1+(shift-1)*s)` evaluated in **float32**, matching the tensors upstream samples with.

**Dual-time rule** (`schedule.py`: *“HyperFlow H3 Flash also gives every row the endpoint
``r`` its step aims at, ``r_i = 1 - sigma_{i+1}``”*; `blocks.py`:
`video_r, audio_r = 1.0 - video_sigmas[1:], 1.0 - audio_sigmas[1:]`). On the
`t = 1 - sigma` axis (`t = 1` is clean), so `r_i == t_{i+1}` exactly, and the last
endpoint is `1.0`. The module refuses any plan where a generated row's `r == t`.

Measured by `--plan` (2026-11-30):

```
raw_grid=[1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0]
video_sigmas=[1.0, 0.982656, 0.914643, 0.674756, 0.385224, 0.159055, 0.0]
audio_sigmas=[1.0, 0.934055, 0.728177, 0.341522, 0.135436, 0.04515, 0.0]
eval 0: video(t=0.000000, r=0.017344) audio(t=0.000000, r=0.065945)
eval 5: video(t=0.840945, r=1.000000) audio(t=0.954850, r=1.000000)
```

Per-row plan mirrors `schedule.build_row_time_pairs` (pure-Python port, tested):
generated video rows step `(video_t, video_r)`; text rows never reach an output head and
follow video; generated audio rows step `(audio_t, audio_r)`; keyframe / image / video
reference rows are held at `max(video_t, keyframe_noise_aug)` with `r == t`; reference
audio rows are never noised (`t == r == 1.0`); pairs are uniqued **as pairs** (sorted), so
step 0 keeps video and audio separate although both sit at `t = 0`.

## Contract facts enforced

* **Architecture**: `adaln_out_features == 3 modalities × 6 vectors × 5376 == 96768` with a
  compressed **16**-wide AdaLN input; 47 executed blocks; `dropped_blocks` must ship **no**
  weights; low-rank modules must ship `.down.weight`/`.up.weight` — a dense export, a base-H3
  export (no `endpoint_time_embedder`) or a quantised repack is refused.
* **Low-rank storage vs runtime**: the release is stored at the **unpadded** ranks written in
  `config.json` (e.g. 670), while the runtime pads to multiples of **`RANK_MULTIPLE = 64`**
  (`pad_lowrank_ranks`, e.g. 670 → 704). The inventory guard expects the checkpoint's
  unpadded shapes and reports the runtime shape; a padded-shape inventory is refused, so this
  cannot be confused with an already-padded export.
* **FP16 candidate, upstream FP32 islands preserved.** Policy copied from
  `transformer.py::_keep_in_fp32_modules` — base H3's `["proj_in", "audio_proj_in",
  "time_embedder", "proj_out", "audio_proj_out", "rope"]` plus `"endpoint_time_embedder"`
  and `"wscale"`, matched as **substrings**. Everything else, including the AdaLN
  projections and `norm_out`, is 16-bit and becomes FP16. Both directions fail closed: a
  down-cast island and an invented FP32 island both stop staging.
* **Rank-local, no runtime CPU weight offload**: `cpu_weight_offload` is hard-coded `False`
  and asserted. TP axes follow the upstream plan: colwise for q/k/v and packed-colwise for
  the SwiGLU input, rowwise for attention out / FFN down / low-rank down, and
  `adaln_proj.linear` is `rowwise_split_input` over its `time_embed_dim` (16 → 2 at TP8),
  *not* colwise over 96768.
* `FF_CHUNK_TOKENS = 16384` is activation chunking (bounds the SwiGLU activation), not weight
  offload; it is compatible with the no-offload rule.

Measured TP8 plan: `229 tensors/rank`, `2,922,778,880 B/rank (2.72 GiB)`, `21.78 GiB` total,
balanced across 8. **Scope:** transformer-block linear + low-rank weights only — norms, token
refiner, patch/audio projections, time/endpoint embedders and the final islands are not
partitioned yet, so this is a floor, not the checkpoint size (the release is ~27.4 GB BF16).
Do not quote it as “fits 8×32 GB with headroom”.

## Executable dense forward (not just a plan)

[`hyperflow_exec.py`](hyperflow_exec.py) computes a transformer forward in pure Python, so the
execution path is testable on this Mac (which has **no torch/numpy**). It is a **reference
executor**, not a runtime: single process, single batch, no autograd.

Implemented from the pinned source, line for line:

* **dual-time conditioning** — `temb(t, r) = emb_t(t) + gate * (emb_r(r) - emb_t(t))`, with the
  sinusoid `time_proj` shared and two separate FP32 MLPs (`time_embedding`, transformer.py);
* **per-(pair, modality) AdaLN** — one `linear(16 -> 6*hidden*3)` over `silu(temb)`, flattened
  as `view(-1, 6*hidden)` so one pair owns three modality rows in the pinned
  `[t0_mod0, t0_mod1, t0_mod2, t1_mod0, ...]` order, addressed by
  `timestep_indices * 3 + token_tags`; six outputs in
  `shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp` order;
* **the final AdaLN** — `shift, scale = linear(silu(temb)).chunk(2)` (shift half first)
  applied per row by `timestep_indices`, then the two per-modality heads;
* **factored linears** — `up(down(x))`, stored at the config's unpadded ranks, zero-padded to
  `RANK_MULTIPLE = 64` at load; both facts are asserted, including that padding is an exact
  no-op;
* **SwiGLU** — `proj -> chunk -> value * silu(gate)` (first half is the value), then the down
  projection; **RMSNorm**, **per-head q/k norm**, **3-axis RoPE** with the pass-through tail
  (`rotary_dim = 2*3*16 = 96` of 128), and full non-causal self-attention over the packed
  sequence; **dropped blocks are identities**; `ff` chunking is an exact optimisation.

**Precision lanes are pinned, not assumed** (`PrecisionLanes`): FP16 GEMM operands with FP32
accumulation, FP32 RMS/softmax/residual/SwiGLU-point arithmetic, and the upstream FP32 islands
(`proj_in`, `audio_proj_in`, `time_embedder`, `proj_out`, `audio_proj_out`, `rope`,
`endpoint_time_embedder`, `wscale`) untouched. A test proves the F16 lanes actually change the
result versus exact arithmetic, and the hand-computed tests run in exact lanes.

`--selfcheck` output (tiny synthetic model, deterministic):

```
dual_time_checksum   f839f159cfb39c23e4fc3de6b687a62f42debf61871bf7f7c74712365a9d0179
single_time_checksum dfde662c2d547d9311d387d9fda2af1ca9256fdc0fb9829a5bf0d946ffbc7a61
checks: deterministic, endpoint_changes_output, factored_equals_dense, padded_rank_exact,
        dropped_block_identity, ff_chunk_exact, hook_installs, pinned_plan_consistent  -> all true
pinned: adaln_rows 96768, rotary_dim 96, factored_modules 102, dropped_blocks [6, 21, 22]
```

### Actionable runtime hook

`apply_hooks(tree, cfg, chunk_tokens=16384)` walks a **duck-typed** module tree (diffusers
modules, an Ascend port's own classes, or the fake tree used in tests) and validates what a
real load must satisfy before any compute:

* `endpoint_time_embedder` must exist — a base-H3 single-time tree is refused;
* every one of the 102 factored modules must expose `.down.weight`/`.up.weight`; a **dense**
  weight in its place is refused (that is a converted export, not the release);
* each dropped block must hold **no** weight/bias;
* `transformer_blocks.0.adaln_proj.linear.weight` must be exactly
  `(6*hidden*3, time_embed_dim) = (96768, 16)`.

It returns a report (`applied_factored`, `dropped_blocks`, `ff_chunk_tokens`, `adaln_table`,
`precision_lanes`) and raises `HookError` on drift. `--plan` prints the pinned hook plan.

## Staging gate usage

Dump `{name: {"shape": [...], "dtype": "..."}}` from the staged shard **headers** and run
`--verify-inventory`; it enforces everything above on the real files and prints a shape
digest. Operator-supplied on purpose: I read the pinned config, transformer source, schedule
and blocks, but **did not obtain the per-tensor dtype/shape inventory of the real shards** —
HF returned HTTP 429 on every shard-header attempt, so no inventory claim is made here.

## Corrections after lead review (v1 → v2)

| v1 (wrong) | v2 (pinned source) |
| --- | --- |
| 6-step ladder reconstructed from shift 12/3 as a shifted uniform ladder | `schedule.SIGMA_GRIDS` raw knots, then `shift_sigmas` per modality |
| accepted 12 evaluations | only 4 / 6 / 8 exist |
| low-rank pad multiple 8 | `RANK_MULTIPLE = 64`; release stored unpadded |
| invented FP32 regex list including `norm_out` | upstream `_keep_in_fp32_modules` substrings + `endpoint_time_embedder`, `wscale` |
| AdaLN TP split over output rows (colwise) | `rowwise_split_input` over `time_embed_dim` |
| no per-row pinning | `build_row_time_pairs` pin rules + pair-wise uniqueness |

## Remaining adaptation (honest gaps)

1. **This is a reference executor, not a runtime.** Single process, single batch, plain
   Python lists, no autograd, no `torch`/`numpy` on this machine. It cannot load or run the
   13.7B checkpoint here; it runs small synthetic models, and only *shape-checks* the pinned
   full-size plan.
2. **No kernels.** Upstream runs sdpa/FA3 on CUDA and INT8 ConvRot/fp8 variants; none of that
   is ported to Ascend. This executor is dense attention in Python, so no upstream latency or
   quality number transfers.
3. **No TP execution.** The contract's rank-local TP8 plan is still a *plan*; the executor is
   single-process and makes **no TP4 fit claim**. Do not quote the 21.78 GiB floor as a
   memory guarantee.
4. **No text encoder / VAEs / pipeline loop.** Conditioning tensors are inputs here, exactly as
   the transformer expects; the Qwen3-VL encoder, video/audio VAEs, reference conditioning and
   the 4/6/8-step loop around the model are not implemented.
5. **`t` bit-for-bit**: upstream reads the timestep back from the scheduler after installing the
   shifted sigmas; a real port must keep that op order. The executor consumes the contract's
   schedule values directly.
6. **`keyframe_noise_aug`** is a runtime component value; the row-pair planner takes it as a
   parameter and no number is pinned here.
7. **Dependencies**: text encoder, VAEs and token refiner come from base
   `MiniMaxAI/MiniMax-H3`; its revision still needs reconciling with the release's pin.
8. **No NPU work.** No host, lease or job; no weights or media on this Mac. TP8/TP4/dual-4
   hardware stages remain unstarted, and the real-weight staging gate stays operator-supplied
   (HF returned 429 for the shard headers, so no inventory claim is made).

## Execution provenance

* Weights: `VideoRebirthAI/hyperflow-h3-flash` @ `6834923e1a9ca4d15a2349a622b6677bea1404cb`
* Sampler/math: `Video-Rebirth/hyperflow-h3-flash` @
  `dc67ea77de7795a570a41f98dc97e48f66a5828b` (`schedule.py`, `blocks.py`, `transformer.py`,
  `src/hyperflow_h3_flash/transformer.py::time_embedding`), plus diffusers
  `transformer_minimax_h3.py` and `models/activations.py` (SwiGLU half order) and
  `models/attention.py::FeedForward` (net layout).

## Constraints honoured

Writes confined to `artifacts/deploy/variants/hyperflow/`. No NPU, lease, launch, weight or
media transfer, GitHub write, commit, or edit to active services; approvals are disabled in
this session and none was requested. One earlier attempt to redirect output to `/dev/stdout`
was refused by the sandbox and wrote nothing.