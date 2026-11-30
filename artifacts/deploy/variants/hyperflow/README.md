# HyperFlow H3 Flash FL2VA 14B — isolated 6-evaluation FP16 candidate (port skeleton)

Prospective alias **`hyperflow-h3-flash-fl2va-6`** (not registered in any gateway).
Source-only, GPU-free port skeleton + contract tests for the pinned HyperFlow release.
No weights, no media, no service wiring, never run on an accelerator.

## What exists here

| File | Role |
| --- | --- |
| [`hyperflow_fl2va_contract.py`](hyperflow_fl2va_contract.py) | Architecture contract, pinned dual-time sampler, FP16/FP32 dtype policy, staging inventory gate, rank-local TP8 plan, CLI. Standard library only. |
| [`test_hyperflow_fl2va_contract.py`](test_hyperflow_fl2va_contract.py) | 43 paired numeric/reference tests over synthetic data. No torch, no checkpoint. |

```bash
cd artifacts/deploy/variants/hyperflow
python3 -m unittest -v test_hyperflow_fl2va_contract.py   # 43 tests, ~0.4 s
python3 hyperflow_fl2va_contract.py --plan                # pinned schedule + TP8 plan
python3 hyperflow_fl2va_contract.py --verify-inventory inv.json   # staging gate
```

Latest local run: **43 tests OK**.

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

1. **No pipeline or service.** Nothing here loads a checkpoint, builds a module tree or serves
   HTTP; the dual-time loop runs against synthetic model callables only.
2. **No kernels.** Upstream targets CUDA (sdpa/FA3, INT8 ConvRot, fp8); none ported to Ascend,
   and this candidate assumes dense attention. Do not claim upstream latencies.
3. **`t` bit-for-bit**: upstream reads `timestep` back from the scheduler after installing the
   shifted sigmas, and builds `r` as `1 - sigma[1:]`. A real port must do the same rather than
   recompute `t` in a different op order; the module documents this, but only the runtime can
   guarantee it.
4. **`keyframe_noise_aug` is a runtime component value** (`components.keyframe_noise_aug`);
   its numeric value is not pinned here — `plan_steps` takes it as a parameter.
5. **Dependencies**: text encoder, video VAE, audio VAE and the token refiner come from base
   `MiniMaxAI/MiniMax-H3`; two base revisions must be reconciled before a real run.
6. **No NPU work.** No host, lease or job; no weights or media on this Mac; TP8/TP4/dual-4
   hardware stages remain unstarted.

## Constraints honoured

Writes confined to `artifacts/deploy/variants/hyperflow/`. No NPU, lease, launch, weight or
media transfer, GitHub write, commit, or edit to active services; approvals are disabled in
this session and none was requested. One earlier attempt to redirect output to `/dev/stdout`
was refused by the sandbox and wrote nothing.