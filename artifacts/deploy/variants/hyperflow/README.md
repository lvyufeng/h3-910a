# HyperFlow H3 Flash FL2VA 14B — isolated 6-evaluation FP16 candidate (port skeleton)

Prospective alias **`hyperflow-h3-flash-fl2va-6`** (not registered in any gateway).
The packed six-step trajectory now has a CPU-only source regression. The historical
[910A one-card forward](../../../../docs/h3-910a-variant-r321.md#hyperflow-14b完整-dit单卡仅窄合成输入),
[TP2 component comparison](../../../../docs/h3-910a-variant-r323.md), and
[partial CPU run with release weights](../../../../docs/h3-910a-variant-r324.md#其他候选推进)
are separate scopes. None is full, qualified A/V generation or an installed service.
The release weights and media are not included here.

## What exists here

| File | Role |
| --- | --- |
| [`hyperflow_fl2va_contract.py`](hyperflow_fl2va_contract.py) | Architecture contract, pinned dual-time sampler, FP16/FP32 dtype policy, staging inventory gate, rank-local TP8 plan, CLI. Standard library only. |
| [`test_hyperflow_fl2va_contract.py`](test_hyperflow_fl2va_contract.py) | 43 paired numeric/reference tests for the contract and sampler. No torch, no checkpoint. |
| [`hyperflow_exec.py`](hyperflow_exec.py) | **Executable dense forward**: dual-time conditioning, per-(pair, modality) AdaLN, factored/SwiGLU blocks, 3-axis RoPE, attention, packed layout, precision lanes, runtime hook, `--selfcheck`. Standard library only. |
| [`test_hyperflow_exec.py`](test_hyperflow_exec.py) | 48 independent execution tests with hand-computed expectations. |
| [`hyperflow_torch_model.py`](hyperflow_torch_model.py) | **Deployable Torch model**: real `nn.Module` graph whose names match the checkpoint keys, injectable attention, exact FF chunking, residency check. |
| [`hyperflow_torch.py`](hyperflow_torch.py) | Torch façade: checkpoint inventory audit, attention policy, base-revision policy, split-clock bridge, `--self-test` / `--audit` / `--plan`. |
| [`hyperflow_cpu_trajectory.py`](hyperflow_cpu_trajectory.py) | CPU-only six-step η=0 integration with packed FP32 media, BF16 prompt and an explicit velocity fixture; never runs RNG, encoders, or VAEs. |
| [`test_hyperflow_cpu_trajectory.py`](test_hyperflow_cpu_trajectory.py) | Executes pinned public sampler and scheduler definitions against the CPU trajectory; compares both streams and the packed inputs, bit for bit. |
| [`numpy_oracle.py`](numpy_oracle.py) | Complementary vectorized NumPy mirror used to cross-check the executor here and Torch on the host. |
| [`test_hyperflow_torch.py`](test_hyperflow_torch.py) | 46 tests: 29 run anywhere (numpy), 17 auto-skip until torch is present. |
| [`run_real_forward.py`](run_real_forward.py) | Real-checkpoint 14B loader + one-forward probe with injected TIK FA, budget/SHA/pins guards, JSON evidence. |
| [`test_run_real_forward.py`](test_run_real_forward.py) | 19 torch-free tests: estimates, receipt parsing, padded-rank geometry, budget fail-closed, FA signature, alignment guards. |

```bash
cd artifacts/deploy/variants/hyperflow
python3 -m unittest -v test_hyperflow_fl2va_contract.py   # 43 contract/sampler tests
python3 -m unittest -v test_hyperflow_exec.py             # 48 execution tests
python3 hyperflow_fl2va_contract.py --plan                # pinned schedule + TP8 plan
python3 hyperflow_fl2va_contract.py --verify-inventory inv.json   # staging gate
python3 hyperflow_exec.py --selfcheck                     # runs a dense forward, prints checks
python3 hyperflow_exec.py --plan                          # hook plan for the pinned release
```

Deps interpreter (numpy 2.3.5, no torch here):
```bash
P=/Users/lvyufeng/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/bin/python3
$P -m unittest -v test_hyperflow_torch.py        # 29 pass, 17 torch-gated skips
$P hyperflow_torch.py --plan                     # 708-tensor inventory contract
$P hyperflow_torch.py --audit inventory.json     # staging gate (--mini for the mini spec)
```

Original bring-up: **156 tests** (17 torch-gated skips) plus `--selfcheck` 8/8 and a
708-tensor audit (`ok=True`, both heads, 102 factored modules, 16 FP32 islands).
NumPy-oracle vs pure-Python executor parity: video 2.24e-8, audio 9.45e-9.
The current CPU trajectory regression is described below.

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

## CPU trajectory: exact six-step η=0 update

[`run_cpu_packed_trajectory`](hyperflow_cpu_trajectory.py) covers the selected default six-step
T2VA/FL2VA path **after** packing. It takes one unpadded document: FP32 video and audio states,
BF16 prompt, FP64 positions, and already augmented keyframe rows, if present. The fixture gets
one batched dual-time call per step. The two schedulers update only generated rows, discard
condition velocity outputs, and never draw noise. Neither the caller's input tensors nor the
condition prefix are modified. Ref2VA, padded/multi-document inputs and non-CPU tensors are
out of scope. The contract's pure-Python `sample_dual_time` remains an algebra example, not
an FP32 arithmetic oracle.

The [publisher's blocks](https://github.com/Video-Rebirth/hyperflow-h3-flash/blob/dc67ea77de7795a570a41f98dc97e48f66a5828b/src/hyperflow_h3_flash/blocks.py)
install already shifted sigmas and reuse the official update. In [Diffusers v0.40.0](https://github.com/huggingface/diffusers/tree/d035dcd7cc7c88e0a154609b62887d50bba9fdc2),
`x0 = x + (1 - t) * velocity.float()` uses the FP32 scheduler timestep; the blend uses a
separate ratio `stored_sigma_next / stored_sigma`. Substituting stored sigma for `1 - t` in
`x0` changes FP32 words (e.g. final video coefficient `0x3e22df67` vs `0x3e22df68`).
The test executes selected definitions from the [checked public source snapshots](upstream_sampler/PROVENANCE.json)
with only the pipeline plumbing stubbed. It compares every tensor supplied to the fixture and
both streams' intermediate and final states, with and without anchors. It also drives a randomly initialized
miniature local graph for ABI coverage, not model parity. No Diffusers install is needed.

```bash
python -B -m unittest discover -s artifacts/deploy/variants/hyperflow -p 'test_*.py'
```

CPU Torch 2.10.0: 259 passed, 1 skipped (`safetensors` unavailable); 6 of those passes
are the new trajectory/source tests. Device padding, scheduler handoff on 910A, FP16/HCCL
comparisons, text and visual production, and both decoders remain unverified end to end.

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

## Torch runtime (deployable path)

`hyperflow_torch_model.py` is the real model: an `nn.Module` graph whose parameter names are the
release's checkpoint keys (`time_embedder.linear_1.weight`,
`endpoint_time_embedder.linear_2.weight`, `transformer_blocks.7.attn.to_q.down.weight`,
`ff.net.0.proj.weight`, `attn.to_out.0.weight`, ..., both output heads), so the intended path is
`load_state_dict_strict()` — a strict load that first prints the missing/unexpected key diff. `hyperflow_torch.py`
keeps torch **lazy** (it imports on machines without torch and holds the checkpoint contract),
and `numpy_oracle.py` is only a parity reference.

Implemented exactly as pinned:

* dual-time conditioning and the per-(pair, modality) AdaLN with row layout
  `[t0_mod0, t0_mod1, t0_mod2, t1_mod0, ...]` addressed by `timestep_indices*3+token_tags`;
* final AdaLN `chunk(2)` shift/scale, per-modality heads;
* `LowRankLinear` (`up(down(x))`) at the config's unpadded rank with runtime zero-pad to 64;
* SwiGLU `value*silu(gate)` with the `diffusers` `net = [SwiGLU, Dropout, Linear]` layout;
* 3-axis RoPE (96 rotated / 32 passed through at the release's 128 head dim), per-head q/k
  RMSNorm, full non-causal self-attention over one packed sequence, dropped blocks as identities;
* token refiner, patch/audio projections, both output heads.

**Attention is a policy, not a default.** `resolve_attention_backend` raises when nothing is
passed, raises on unknown names, and only returns generic SDPA when the caller passes
`proven=True` (it is *not* the Ascend flash-attention kernel). On 910A an external Ascend
attention kernel must be injected as a callable; there is no CPU fallback, and no path silently
chooses a backend.

**Checkpoint inventory audit** (`--audit`, or `audit_state_dict`): reconstructs the full release
contract (708 tensors for `fl2va_bf16`), verifies shapes, both heads, the endpoint embedder, the
102 factor pairs (and rejects a dense weight where factors belong), dropped blocks 6/21/22
weight-free, FP32 islands float32, body 16-bit. On this Mac the audit runs against safetensors
header JSON; on the host it runs against real tensors.

**Base revision is not assumed.** The upstream release does **not** pin one:
`pipeline.py:39` is `BASE_MODEL = "MiniMaxAI/MiniMax-H3"` and `cli.py` exposes `--base-model`
with no revision. So `require_base_revision()` refuses to guess, and
`extract_snapshot_revision(path)` recovers the commit from a staged Hugging Face snapshot path
(`.../snapshots/<sha>/...`) so the run is recorded. Do not silently reuse a previously seen
commit.

**Split clocks** (`SplitClock.pinned`) come from the tested contract: video and audio each get
their own shifted sigma ladder and the pairs are `(t, r)` endpoints; `torch_batch()` assembles
the tensor arguments for one step, so the model never re-derives the schedule.

**Residency**: `assert_resident(device)` fails if any weight is off-device, meta, or carries an
offload hook, and reports `cpu_weight_offload: False`. FF chunking (`ff_chunk_tokens=16384`) is
activation chunking, exact and not weight offload.

### Fixes from the first real Torch CPU run

Reported failure: `setUpClass TorchModelTests` at `token_refiner(text_embeds)` with a rank-2
`[L, D]` text tensor, while attention expects `[B, S, D]`. Fixed, and the review around it
found three more issues that would have hit run #2:

1. **rank-2 packed inputs** — a single packed request written `[L, D]` is now accepted: the
   forward unbatches/rebatches internally and returns the same rank it was given; mixed ranks
   are rejected. (`test_rank2_and_rank3_inputs_agree`)
2. **factored `attn.to_out.0` in an `nn.ModuleList`** — the swap used attribute access, which
   cannot reach a list entry; it now indexes the list. Covered by
   `test_factoring_attn_to_out_in_a_modulelist`.
3. **release key names** — the two time embedders were nested under a `conditioning.` module,
   so a strict load of the pinned shards would have failed on every conditioning key. They are
   now direct attributes (`time_embedder`, `endpoint_time_embedder`) exactly like upstream
   `transformer.py`, and the inventory contract was updated to match. Covered by
   `test_state_dict_keys_are_the_release_keys`.
4. **per-step batch semantics** — the mini batch now comes from `plan_steps(...)[step]`
   (unique `(t, r)` pairs + row indices), matching `FlashLoopDenoiser`, instead of six video
   pairs with mismatched indices.
5. **index hygiene** — `timestep_indices`/`token_tags`/row indices are coerced to `long` and
   range-checked before `index_copy`/`index_select`, so a wrong pair table raises a clear
   `ValueError` instead of a CUDA/NPU index error.

Refiner parity is now tested directly: `test_refiner_matches_numpy_oracle` compares the Torch
token refiner with the NumPy oracle on identical weights and text (atol 2e-5), and a local
scalar test proves the oracle refiner reduces to its final RMSNorm when its attention/FF
weights are zero.

### Host launch recipe (run by the lead on a torch host)

```bash
# 0) staging (lead): torch>=2.6 host, weights at 6834923e / fl2va_bf16, base MiniMax-H3 snapshot
export HF_HOME=/staging/hf
REV=$(python3 -c "import hyperflow_torch as h;print(h.extract_snapshot_revision('$HF_HOME/hub/models--MiniMaxAI--MiniMax-H3/snapshots/<sha>'))")
python3 hyperflow_torch.py --plan --base-revision "$REV"

# 1) inventory gate against the real safetensors headers (dump {name:{shape,dtype}} first)
python3 hyperflow_torch.py --audit /staging/fl2va_bf16_inventory.json     # must print ok=True

# 2) mini-model smoke on torch (math attention; proves the graph/heads, not a deploy claim)
python3 hyperflow_torch.py --self-test                                   # prints checks + TORCH SELF-TEST OK

# 2b) strict checkpoint load (miss/unexpected keys reported, never truncated)
python3 -c "import hyperflow_torch as h; print(h.load_state_dict_strict.__doc__)"

# 3) full layer tests incl. torch-vs-numpy parity, refiner parity, rank-2/3 parity
python3 -m unittest -v test_hyperflow_torch.py                           # 46 tests, 0 skips
```

`--self-test` builds the mini spec, runs the pinned 6-step `(t, r)` batch, checks determinism,
that a missing endpoint is refused, factored==dense with padded ranks, and no-offload residency.
It reports `torch` version, weights/sampler pins and its own unverified list.

## Real-checkpoint runner (ts-58 probe)

[`run_real_forward.py`](run_real_forward.py) is the strict one-device probe: audit the real
safetensors headers, stream the six real shards tensor by tensor (meta build, host-side cast,
one H2D copy per tensor — no device double-copy, no offload), then run **one full transformer
forward** on a tiny synthetic packed sequence. No pipeline, no HCCL, no TP. Fail-closed exit
codes: 2 args/env, 3 torch, 4 attention, 5 budget, 6 checkpoint, 7 TP, 8 forward.

```bash
# lead, on ts-58 (strictly NPU 0)
export H3_FA215_LIB=... H3_FA215_KERNEL_DIR=... H3_FA215_PKG=...
python3 run_real_forward.py \
  --weights-dir /home/h3-variants-437-extra-stage/hyperflow \
  --pins-file /home/h3-variants-437-extra-stage/verified-pins.json --require-pins \
  --attention-file /path/to/fa910a_private.py --attention-name flash_attention_910a \
  --text-rows 64 --video-rows 62 --audio-rows 2 \
  --device npu:0 --budget-mib 32768 --out /tmp/hyperflow_forward.json

# off-host numbers only (torch-free, reads no weights):
python3 run_real_forward.py --weights-dir <dir> --dry-run --budget-mib 32768
```

**Estimates** (verified torch-free here): 708 tensors, **26,162 MiB** weights (692 FP16 body +
16 FP32 islands preserved), device transient 64 MiB + activation bound 60 MiB at 128 rows →
**26,798 MiB required**, 5,970 MiB headroom on a 32 GiB budget; smaller budgets exit 5.

**What the run enforces**

* **Headers before allocation** (`audit_headers`): all 708 keys, exact shapes and dtype
  histogram from `safetensors.get_slice` must match the contract, else exit 6.
* **Pins, exact receipt format** `{id: [part, filename, bytes, sha]}`: the eight release objects
  (6 shards + config + index) are matched by filename and verified with **full** SHA256 equality;
  `--require-pins` makes a missing entry fatal. The FA private source is pinned to the full
  `f4252782f5e0…` hash when loaded via `--attention-file`.
* **Padded lowrank**: `LowRankLinear.pad_rank` pads the runtime rank to 64, so the checkpoint's
  `(rank, in)`/`(out, rank)` tensors are copied into the zeroed `(padded, in)`/`(out, padded)`
  parameters (`padded_rank_plan`); a shape difference that is not that exact padding is exit 6.
* **FP32 audit**: every FP32 island (time/endpoint embedders, in/out projections, rope) is
  checked to be `torch.float32` on device after load (exit 6 otherwise) and listed by name.
* **NPU discipline**: `torch.npu.set_device(0)`, HF32 explicitly disabled
  (`torch.npu.conv/matmul.allow_hf32 = False`, reported), no distributed/HCCL import, non-zero
  NPU index refused.
* **TIK FA exact contract**: `flash_attention_910a(q, k, v, scale=None, stream=None, n_pad=0)`,
  B,H,N,D FP16 NPU, `N`/`D` multiples of 16; `scale=None` gives the kernel's own `1/sqrt(D)`
  scaling. Wrong signature/dtype/device/alignment is exit 4, never a fallback.
* **Probe geometry matches the preflighted kernels**: 64 text + 62 video + 2 audio = 128 packed
  rows → refiner (1,56,64,128) and blocks (1,56,128,128), so a warm kernel dir means no cold
  compile (cold builds measured 57.5 s / 23.1 s).
* **Measured memory timeline**: device allocated/reserved/peak after materialize, after load,
  before/after forward; host peak RSS; plus the measured-free gate before allocation
  (exit 5 if the card reports less than weights + 256 MiB).

Body tensors are BFloat16 in the release and are cast to **FP16** for the kernel (FP32 islands
kept); that is recorded as an attributable numeric change, not a quality claim. The run says
nothing about longer sequences, TP or the pipeline.

The [R321 receipt](../../../../docs/h3-910a-variant-r321.md) reports the all-47-block
one-card forward on 128 synthetic rows, with repeat differences. This is not a full request.

## TP2 three-projection diagnostic: strict receipt, not a deployment gate

[#23 R6 registration](https://github.com/lvyufeng/h3-910a/issues/23#issuecomment-7346678101) ·
[canary](hyperflow_tp_npu_canary.py) · [CPU regressions](test_hyperflow_tp_npu_canary.py).
On baseline `6c3987f`, a synthetic split output differed and had no reduce receipt, while a
low-rank output included NaN and its dense-padding and sharded controls differed. With clean
replica and reconstruction flags, the verdict was nevertheless `passed=true`. An empty path
and reconstruction census could also pass; an extra broadcast was ignored. FP16 `+0`/`-0`
(words `0x0000`/`0x8000`) compared equal, and a false self-check report still exited 0.

- **Keep the receipt fix only.** The device gate checks finite original-dtype words, including
  signed zero, on each local dense TP1 repeat and the cross-rank replica pair. AdaLN split is
  compared with its own TP1 output; Q checks unpadded TP1 → dense padded and dense padded → TP2
  separately. Q shard reconstruction, the preserved original prefixes and positive-zero tails
  are word checks. Each path requires its expected shape/dtype and collective counts/payloads;
  operand broadcasts and reconstruction gathers have separate accounting. Stored-value FP64
  output is informational, not a rounded-weight oracle or a tolerance. There is no change to
  the projection arithmetic, checkpoint selection, service or dtype policy.
- **A local gate is not the launcher verdict.** After completed diagnostics, a separate live
  INT32 status gather (one 4-byte contribution per rank) shares gate codes; either red gate
  returns 9 on both ranks when the census succeeds. A failed census retains local path evidence
  with a nonzero process code and no peer verdict. The 600-second process-group timeout is
  explicit; the INT32 transport/timeout behavior has not been exercised on 910A. Use a **fresh
  output basename**: the canary never reads another rank's file, and `rank1_participated` reports
  the live census, not whether the peer wrote JSON or completed teardown. Read both rank files
  and the actual launcher exit. Timings are per-rank diagnostic wall time with dense controls
  and TP1 repeats; host audits, reconstruction and the exit census are outside that timer. Do
  not substitute them for historical R323 timings, cold/warm inference or rank-max data.
- **CPU evidence only.** `--self-check` uses synthetic FP64 tensors of the real projection
  shapes; changed summation order may produce different words under split or padding. It tests
  wiring, not exact sharded FP64 arithmetic or HCCL. Strict negative tests use tiny same-dtype
  fixtures and cover a signed-zero mismatch, one-ULP changes, non-finite equal words, padding
  drift, missing/extra or short-payload collective evidence, and restoration of a clean synthetic
  verdict; the rank census tests use CPU mocks. Full HyperFlow suite: **277 passed, 1 existing
  skip** (baseline 259/1), including **52/52** in the canary file, with single-thread NumPy 2.3.5
  and CPU Torch 2.10.0. No hardware, actual weights, HBM, kernel/collective timing, or media was
  measured in R6. The historical [R323 device receipt](../../../../docs/h3-910a-variant-r323.md#其他路线的真卡证据与边界)
  remains red: split 110,237/774,144, sharded Q 32,438/57,344 and replica 2/43,008 differing
  values. R323 used separate `mm` and bias-add; do not conflate it with R321's single-device
  text linear/fused-bias repeat. Rechecking physical 910A ownership/topology, on-host pins and
  full TP remains separate from this offline diagnostic.

## Staging gate usage

Dump `{name: {"shape": [...], "dtype": "..."}}` from the staged shard **headers** and run
`--verify-inventory`; it enforces the release contract and prints a shape digest. The CPU
trajectory needs no staged shards. For the inventory actually loaded on 910A, see the separate
[R321 receipt](../../../../docs/h3-910a-variant-r321.md); any new run must recheck its on-host file pins.

## Corrections after lead review (v1 → v2)

| v1 (wrong) | v2 (pinned source) |
| --- | --- |
| 6-step ladder reconstructed from shift 12/3 as a shifted uniform ladder | `schedule.SIGMA_GRIDS` raw knots, then `shift_sigmas` per modality |
| accepted 12 evaluations | only 4 / 6 / 8 exist |
| low-rank pad multiple 8 | `RANK_MULTIPLE = 64`; release stored unpadded |
| invented FP32 regex list including `norm_out` | upstream `_keep_in_fp32_modules` substrings + `endpoint_time_embedder`, `wscale` |
| AdaLN TP split over output rows (colwise) | `rowwise_split_input` over `time_embed_dim` |
| no per-row pinning | `build_row_time_pairs` pin rules + pair-wise uniqueness |

## Remaining adoption gates

1. **Actual requests:** the six-step CPU loop starts with already packed media and a
   prompt. It does not encode the prompt or keyframes, run either VAE, accept Ref2VA,
   emit media, or establish parity for four- or eight-step trajectories. Pin the base
   components by revision before integrating them; the publisher does not pin one.
2. **A device bridge:** reconstruct `t` from the live schedulers installed with
   already shifted sigmas. Validate device padding, input producers, and target-only
   writes; the CPU fixture itself must not be installed as a 910A scheduler.
3. **Numerics before promotion:** the R321 repeat differences and R323 HCCL projection
   differences are still open. Preserve all FP32 islands and measure on the exact
   candidate's true 910A TP configuration. The small CPU `math` backend and the
   rank-local plans establish neither full TP execution nor a device memory guarantee.
4. **Deployment:** require an approved live lease and a private runtime, complete A/V
   generation with both decoders, repeat/quality review and full acceptance. Do not use
   the one-card synthetic forward or this CPU fixture as a latency or deployment result.

## Execution provenance

* Weights: `VideoRebirthAI/hyperflow-h3-flash` @ `6834923e1a9ca4d15a2349a622b6677bea1404cb`
* Sampler/math: `Video-Rebirth/hyperflow-h3-flash` @
  `dc67ea77de7795a570a41f98dc97e48f66a5828b` (`schedule.py`, `blocks.py`, `transformer.py`,
  `src/hyperflow_h3_flash/transformer.py::time_embedding`), plus diffusers
  `transformer_minimax_h3.py` and `models/activations.py` (SwiGLU half order) and
  `models/attention.py::FeedForward` (net layout).

## Scope of the CPU trajectory probe

No accelerator claim or job, installed runtime changes, checkpoint reads or weight/media
transfers are needed for these tests. See the [conditioned CPU receipt](../../../../docs/h3-910a-conditioned-cpu-trajectories.md)
for Issue tracking, the numerical discriminator, and the distinction from previous device runs.