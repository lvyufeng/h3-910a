# Pika H3 Flex — original six-step `renoise` variant (910A)

**Status: isolated arithmetic + real tensor runtime + bridge, static and local
tests green. Not launched, not approved, no NPU touched.**

`approved: false`, `status: wiring_only`, `runtime_wired_for: fl2va`. No weights
were downloaded, no device was touched, no inference ran, and no production file
changed.

Scope: `artifacts/deploy/variants/pika/` only.

| File | Role |
|---|---|
| [pika_contract.py](<pika_contract.py>) | pins + validates both partitions |
| [pika_scheduler.py](<pika_scheduler.py>) | the exact `renoise` arithmetic (backend-agnostic) |
| [pika_tensor_runtime.py](<pika_tensor_runtime.py>) | **real tensor backends** + noise construction |
| [pika_bridge.py](<pika_bridge.py>) | **wrapper/bridge**: velocity→x0, conditioning timesteps, precision |
| [pika_geometry.py](<pika_geometry.py>) | port of upstream `geometry.py` (all shape formulas) |
| [pika_packing.py](<pika_packing.py>) | port of upstream `packing.py` **and** diffusers `build_packed_sequence` / `build_row_timesteps` |
| [pika_model_runtime.py](<pika_model_runtime.py>) | **deployable packed-row runtime**: real transformer, six-step loop |
| [pika_runtime_adapter.py](<pika_runtime_adapter.py>) | 910A adapter + gates |
| [verify_variant.py](<verify_variant.py>) → [verification.json](<verification.json>) | reproducible receipt |
| [manifests/](<manifests/>) | verbatim upstream snapshots |
| [tests/](<tests/>) | 210 tests |

Prospective IDs (unpublished): `pika-h3-flex-fl2va-6`, `pika-h3-flex-ref2va-6`.

---

## 1. Pinned partitions

The pair is **not one numeric mode**; treating it as one applies the wrong
conditioning precision.

| | FL2VA | Ref2VA |
|---|---|---|
| Alias | `pika-h3-flex-fl2va-6` | `pika-h3-flex-ref2va-6` |
| Tasks | `t2va`,`i2va`,`l2va`,`fl2va` | `ref2va` |
| `release_id` | `pika-flex-fl2va-v1` | `pika-flex-ref2va-v1` |
| Trunk | `transformer` | `transformer_ref` |
| `numerics_policy` | **`bf16_conditioning_v1`** | **`fp32_conditioning_v1`** |
| Adapter | `fl2va/adapter.safetensors` | `ref2va/adapter.safetensors` |
| SHA-256 | `8ed6115d…b9327` | `eef684ba…d61b5` |

Shared: rank/alpha 128 FP32 LoRA; targets `to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2`;
base `MiniMaxAI/MiniMax-H3` @ `42ed227e…`.

The manifest `sha256` is the **adapter weights** hash, not a manifest self-hash;
`release.json` supplies the path that disambiguates it. Tests assert the two
differ so the misreading cannot creep in.

### Staging evidence (declared, not re-verified here)

Reported by the root agent on 2026-11-30 and recorded in
`DECLARED_STAGING_EVIDENCE`:

- **FL2VA base tree: 81/81 objects and byte lengths identical** between the
  locally staged `0919fb68…` and the required `42ed227e…`. So the FL2VA base is
  available without a re-download, and gate **G2 is resolved for FL2VA**.
- **Ref2VA base identity was explicitly NOT claimed.** G2 stays open for it.
- Both adapter LFS and manifest object IDs matched `ca45d99f…` (HF tree, what the
  snapshots here are pinned to) and `0ddf55ad…` (the revision `release.json`
  tells CLI users to pass).

This directory cannot verify any of that: it has no filesystem access to the
host holding the checkpoints. It is recorded as declared evidence, and the gate
map says exactly which half of G2 moved.

## 2. The scheduler, exactly

Knots `[1000, 750, 500, 250, 100, 40, 0]` → **K = 6 evaluations**; terminal `0`
is a re-noising target only and is **never fed to the model**.

`σ' = s·σ/(1+(s−1)σ)`, video `s=12`, audio `s=3`:

| knot | 1000 | 750 | 500 | 250 | 100 | 40 | 0 |
|---|---|---|---|---|---|---|---|
| video σ' | 1.0 | 0.972973 | 0.923077 | 0.8 | 0.571429 | 0.333333 | 0 |
| audio σ' | 1.0 | 0.9 | 0.75 | 0.5 | 0.25 | 0.111111 | 0 |

Exact rationals (checked in tests against hand-derived fractions, not the
module's own formula): video `36/37, 12/13, 4/5, 4/7, 1/3`; audio `9/10, 3/4, 1/2, 1/4, 1/9`.

Per step:

```
pred_v, pred_a = generator(x_v, cond, sigma_v[i], x_a, sigma_a[i])
eps_v = randn_like(pred_v)                                  # FRESH noise
x_v = (1 - sigma_v[i+1]) * pred_v + sigma_v[i+1] * eps_v     # FP32, then one cast
```

The **sixth** call at `σ_v[5] = 0.333333` returns the clean `x0` prediction, which
*is* the sample; it is not re-noised to 0.

### Three findings worth stating explicitly

**(a) The released latent stream is FP32, not BF16/FP16.** The transformer is
BF16, but: initial latents are FP32 noise; the wrapper returns
`x0_rows = x_t + σ·v` in FP32 and then casts to `noisy_image_or_video.dtype`,
which is FP32; `add_noise` casts to the prediction's dtype; and the ladder ends
with `.float()`. Running this ladder with FP16 latents is a **deviation to
declare**, not an optimisation to slip in. `RELEASED_LATENT_DTYPE = "float32"`.

**(b) `t` is clean time, so `t = 0.999` for anchors is nearly CLEAN, marginally
noised** — not nearly noise. `x = t·x0 + (1−t)·eps`. And
`condition_video_t = max(t_video, 0.999)` means the anchor's AdaLN timestep is
floored at "very clean" even when the target is still noisy. Getting the weight
order backwards is the classic anchor bug; it is asserted both ways.

**(c) The generator kwarg named `timestep` carries `sigma`.** The wrapper
subtracts internally (`t = 1 − σ`). The DiT itself is then fed *clean times* via
per-role `role_timesteps`. Passing `1−σ` into the generator slot double-subtracts.

Noise identity: initial video then audio from **one** generator seeded with the
request seed; re-noising from a **separate** generator seeded `seed + 1`, drawn
video then audio per step; reference augmentation uses `seed + 7919`; tensors are
FP32; version tag `pika-flex-noise-v1`.

## 3. Real tensor runtime

`pika_tensor_runtime.py` provides two backends behind one small protocol:

- **`TorchBackend`** — production/staging path (torch + torch_npu).
- **`NumpyBackend`** — real N-d array backend used for local tests: genuine
  float32/float16 arithmetic, real dtype casts, real broadcast errors.

**RNG equality across libraries is not claimed.** torch and NumPy use different
bit generators, so a NumPy run cannot reproduce a torch noise stream. What is
pinned and tested is the *stream topology*: which seed feeds which role, draw
order, draw count, and that FP32 noise is drawn before any cast. Byte-level
verification still requires a torch run on staging.

`sample_fl2va()` runs the six evaluations and reports backend, seed, call count,
draw count, dtypes, and the noise version.

## 4. Bridge / wrapper

`pika_bridge.PikaH3Bridge` adapts an injected H3 DiT forward to the released
`x0` contract:

- `x0 = x_t + σ·v` in FP32, cast once (the transformer predicts `v = x0 − eps`).
- Per-role clean times: text/target inherit their modality's clean time;
  keyframe/visual-reference rows get `max(t_video, 0.999)`; audio references are
  clean at `1.0`.
- Anchor noise at `t = 0.999` drawn **once per request** and cached, so every
  step sees the same noised anchor; `reset_anchor_cache()` for a new request.
- Conditioning precision applied per policy; deviation from the release recorded.
- Frozen branches (v2a/a2v) passed through without x0 conversion.

**Row order lives in `pika_packing`, not the bridge.** The standalone bridge still
requires `role_indices`/`rows_to_external` from its caller and **fails closed**
without them; the deployable path below supplies both from the real port, so no
hand-written row order ever enters a run.

### Precision islands

| Path | Release | This stack | Status |
|---|---|---|---|
| FL2VA conditioning latents | BF16 | — | **deviation** unless run BF16 |
| Ref2VA conditioning latents | FP32 | — | matches FP32 stream |
| Sampler latents | FP32 | FP32 | matches (finding (a)) |
| Transformer compute | BF16 master | FP16 matrices + FP32 residual/norm | **open gate G1** |
| LoRA files | FP32, rank 128 | — | merge dtype undecided |
| `prompt_embeds` | prompt dtype | — | caller-set |

`resolve_precision()` returns `matches_release` plus a human-readable
`deviation`; with `strict=True` a mismatch is an error rather than a note.

## 5. Deployable packed runtime (task-108)

`pika_model_runtime.py` is the entry point. It builds the authoritative packed
document and drives the **real** transformer; there is no stand-in model or
fabricated generator on this path.

```python
from pika_model_runtime import run_fl2va

result = run_fl2va(
    model,                             # real H3 DiT; forward returns (v_video_rows, v_audio_rows)
    text_token_tags=tags,              # (L,) ints, tag 1 = text
    prompt_embeds=prompt_embeds,       # [1, L, 5120] from Qwen3-VL layer 50
    num_frames=124,                    # snapped up to 17n+5
    seed=0,
    height=768, width=1344,            # both or neither (multiples of 32)
    keyframe_anchors=("first",),       # FL2VA; () for t2va
    keyframe_latents=[latents],        # [B, 1, 24, Hl, Wl] or [24, 1, Hl, Wl]
)
result.video   # [1, 37, 24, 48, 84] external FP32 latents
result.audio   # [1, 207, 64]        external FP32 latents
result.summary()  # rows, geometry, calls, draws
```

**Model input contract** (exactly what the transformer receives each step):

```
hidden_states          [1, rows, 96]        text + condition + audio + video rows
audio_hidden_states    [1, 2T,  32]
encoder_hidden_states  [1, L, 5120]
timestep               [K]          unique clean times
timestep_indices       [rows]       per-row index into timestep
position_ids           [rows, 3]    float64 (t, h, w)
token_tags             [rows]       video 0, text 1, audio 2
video_indices          [rows_v]     condition rows first, then target video
audio_indices          [rows_a]
```

Packed layout is `[text | keyframe condition | target audio | target video]`, with
row<->external converters taken from upstream, not reinvented. The rotary grid is
**bit-exact** against an independent NumPy reproduction of the upstream formula,
including the benchmark case (2043 text, 37 latent frames, 48×84, 207 audio
latents, first/last anchors) — 0.0 max difference, not "within tolerance".

### FL2VA and Ref2VA are different scopes, not two flags

| | FL2VA (wired here) | Ref2VA (documented, not wired) |
|---|---|---|
| Trunk | `transformer` | `transformer_ref` (**different weights**) |
| Conditioning | `bf16_conditioning_v1` | `fp32_conditioning_v1` |
| Extra rows | keyframes only | reference video/audio rows, `reference_video_rows`/`reference_audio_rows` |
| Layout builder | `build_packed_sequence` | `build_ref2va_packed_sequence` |
| Base identity | **81/81 objects verified** (declared) | **not claimed — G2 open** |

Ref2VA needs a second layout builder and a different trunk. It is deliberately
absent rather than approximated, and `run_fl2va` rejects the Ref2VA partition.

### What the wrapper refuses

- frozen v2a/a2v branches (their own layout is not ported);
- a keyframe/anchor count mismatch;
- keyframe latents that are not a single latent frame;
- a packed condition-row count that disagrees with the layout budget;
- non-finite velocity (stops instead of continuing);
- audio with a non-64 external width.

## 6. Native vLLM-Omni binding (task-114)

The native ``MiniMaxH3DiTModel.forward`` has an **exhaustive 18-keyword contract**
that rejects anything else with ``TypeError``. It is not the diffusers wrapper
shape, so the runtime translates rather than renames:

| native kwarg | shape | filled from |
|---|---|---|
| `x` / `audio_x` | `[1, S, 96]` / `[1, S, 32]` | rows **scattered** at `img_pos` / `audio_pos` |
| `img_position_ids` | `[1, S, 3]` | packed rotary grid |
| `unique_timesteps` / `inverse_indices` | `[K]` / `[S]` | row-timestep reduction |
| `update_mask` | `[num_video_rows]` | `False` marks condition rows |
| `img_pos_for_infer_output_info` | `dict(position_ids)` | output is gathered here, then masked |
| `packed_seq_params` | `cu_seqlens_q=[0,S]`, `num_requests=1` | one document |
| `refiner_packed_seq_params` | `cu_seqlens_q=[0,text_len,text_len]` | text refiner padding |

`rope_table` and `update_audio_mask` are optional and deliberately omitted so the
native path builds them itself.

**Two ingestion paths, on purpose.** `pika_packing` reproduces the layout from the
*diffusers* builder, but the native row emitter lives in `packed_sequence.py`,
which is **not** among the pinned sources. So `plan_from_native_packed()` accepts
the native emitter's dict directly and `compare_ported_and_native_plan()` diffs
the two instead of assuming they agree. If the orders differ, bind the native dict.

### The adapter cannot go through the native loader — four gates

`load_minimax_h3_native_lora` is hard-wired to one artifact:

| gate | native requires | Pika FL2VA adapter |
|---|---|---|
| filename | `minimax_h3_t2va_flashgen_4step_v1.0_768p_bf16.safetensors` | `fl2va/adapter.safetensors` |
| `lora_rank` | 64 | **128** |
| `lora_alpha` | 64 | **128** |
| base_schedule | 4 intervals | **6** |

Plus the native loader rejects `ref2va` outright. This is a policy/loader limit,
not a shape impossibility, so it is reported rather than worked around.

### What *is* implementable, and implemented

The name/packing translation is real, not a sketch:

- `to_out.0 → attn.out_proj`, `ff.net.0.proj → mlp.fc1`, `ff.net.2 → mlp.fc2` are
  direct copies;
- `to_q`/`to_k`/`to_v` bind to one grouped `attn.qkv_proj`, which stores
  `[q|k|v]` **per query group** (56 groups × 3 × 128 = 21504 rows). So the three
  B matrices must be interleaved at 128-row granularity — a plain concatenation
  silently loads wrong weights. Implemented and round-trip tested.
- The grouped projection has **one** LoRA A while diffusers has three. Merging is
  only valid if they are numerically identical, so `verify_qkv_a_shared()` refuses
  instead of averaging or picking one.

## 7. What is verified locally

`python3 -m unittest discover -s tests` → **210 tests pass** (92 skip on a
torch/NumPy-free interpreter rather than passing vacuously). Two interpreters
are involved because this Mac has no torch:

- logic/contract/scheduler/adapter tests: stdlib only;
- tensor and bridge tests: NumPy backend from the bundled runtime
  (`dependencies/python`, NumPy 2.3.5).

Covered, among others: both partitions validate and reject mutations; exact
ladders vs rationals; six calls / ten draws / terminal-not-renoised; `sigma` vs
clean-time separation; anchor weight order both ways; anchor caching; row-plan
assembly rejecting missing/duplicate/out-of-range rows; `x0 = x_t + σv` sign and
dtype; frozen branches; 4-D latents rejected as a packed/external mix-up; FL2VA/
Ref2VA partition refusal; NumPy's missing `bfloat16` surfacing as an explicit
error rather than a silent float32 stand-in; torch backend absence surfaced
explicitly; `--cpu-offload` and CUDA TF32 flags refused.

**Not verified**: pixels, audio, speed, memory, NPU behaviour, and any torch
execution of `pika_model_runtime` (torch is absent on this host).

## 8. Gates

| Gate | Status | Issue |
|---|---|---|
| **G1 precision** | open | BF16/FP32 conditioning vs our FP16 matrices; rank-128 FP32 LoRA merge dtype undecided. Needs a measured comparison + explicit decision. |
| **G2 base revision** | **resolved for FL2VA**, open for Ref2VA | FL2VA base tree is 81/81 object-identical (declared staging evidence). Ref2VA identity not claimed. |
| **G3 sharding** | open | Upstream is single-GPU, no TP/USP; our baseline is TP2+USP4 over two HCCS islands with `batch_size=1` documents. |
| **G4 environment** | open | Upstream torch 2.13+cu129 / transformers 5.15 / peft 0.20 / private diffusers commit vs torch 2.10 + torch_npu. Re-express, do not install. |
| **G5 adapter hash** | open | Hashes are the publisher's declared values; no local file hashed (no weights here). Compare on staging before loading. |

CUDA-only `allow_tf32` knobs have no NPU equivalent and are refused rather than
copied; the intent is already covered by the stack's HF32/TF32 prohibition.

## 9. Actually available here vs staging

`runtime.availability_report()`:

```
torch  : unavailable (No module named 'torch')
numpy  : 2.3.5
can_execute_here: false
```

So this host can validate arithmetic, packing and wiring but **cannot produce a
sample**; the deployable runtime's torch path is unexecuted here and must first
run on staging.
A real sample additionally requires the torch backend, the adapters, the base
trunk, the Qwen encoder, and VAE decode — all listed in `MISSING`.

## 10. Remaining work

1. Run the tensor runtime on staging with `TorchBackend` to confirm the noise
   stream byte-level against the release (NumPy cannot).
2. Hash both adapters on staging against the pinned values (G5).
3. Decide the LoRA merge dtype into the FP16 trunk, then measure per-stage
   against an independent reference before any quality claim (G1).
4. ~~Port packing.py row order~~ — **done** (`pika_packing.py`, bit-exact grid).
   Remaining: run `pika_model_runtime.run_fl2va` on staging against the release
   to confirm the end-to-end sample, which needs torch + the real trunk.
5. Design and prove the TP2+USP4 plan for the packed audio+video document (G3).
6. Confirm Ref2VA base identity separately before claiming the Ref2VA partition.
7. Only then: FL2VA/T2VA single-image smoke (6 clips), then multi-reference
   Ref2VA; throughput work last.