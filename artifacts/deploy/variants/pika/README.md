# Pika H3 Flex — original six-step `renoise` variant (910A)

**Status:** the isolated **T2VA request on the FL2VA base** has historical 910A
A/V evidence in [R324](../../../../docs/h3-910a-variant-r324.md), not production
approval or conditioned FL2VA device validation. Separate CPU-only fixtures
exercise first/last FL2VA and single-image Ref2VA in the publisher's external
space and through the source-pinned public Omni branch. These are synthetic
callbacks, not DiT or NPU execution; Ref2VA remains **unwired in the service**.

Scope: `artifacts/deploy/variants/pika/` only.

| File | Role |
|---|---|
| [pika_contract.py](<pika_contract.py>) | pins + validates both partitions |
| [pika_scheduler.py](<pika_scheduler.py>) | the exact `renoise` arithmetic (backend-agnostic) |
| [pika_tensor_runtime.py](<pika_tensor_runtime.py>) | **real tensor backends** + noise construction |
| [pika_bridge.py](<pika_bridge.py>) | **wrapper/bridge**: velocity→x0, conditioning timesteps, precision |
| [pika_geometry.py](<pika_geometry.py>) | port of upstream `geometry.py` (all shape formulas) |
| [pika_packing.py](<pika_packing.py>) | port of upstream `packing.py` **and** diffusers `build_packed_sequence` / `build_row_timesteps` |
| [pika_model_runtime.py](<pika_model_runtime.py>) | reusable FL2VA-family packed-row generator; legacy conditioning preparation is not a publisher oracle |
| [pika_fl2va_cpu.py](<pika_fl2va_cpu.py>) | CPU-only first/last FL2VA BF16 pre-cast and FP32 blend; six synthetic callbacks |
| [pika_fl2va_native_cpu.py](<pika_fl2va_native_cpu.py>) | same conditioning through the source-pinned public Omni branch and Pika native re-noise |
| [pika_ref2va_cpu.py](<pika_ref2va_cpu.py>) | CPU-only single-image Ref2VA conditioning and six-call synthetic trajectory |
| [pika_ref2va_native_cpu.py](<pika_ref2va_native_cpu.py>) | same Ref2VA trajectory through the public block packer and CPU branch, not a native sampler |
| [pika_omni_cpu_sources.py](<pika_omni_cpu_sources.py>) | shared whole-file SHA-256 and allowlisted public definition loader |
| [pika_runtime_adapter.py](<pika_runtime_adapter.py>) | 910A adapter + gates |
| [verify_variant.py](<verify_variant.py>) → [verification.json](<verification.json>) | original offline wiring receipt, not new deployment evidence |
| [manifests/](<manifests/>) | verbatim upstream snapshots |
| [tests/](<tests/>) | offline unit and tensor regressions |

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
- Ref2VA identity was **not** claimed by this initial report. Later
  [R324](../../../../docs/h3-910a-variant-r324.md#pika-回执) records the staged
  official Ref2VA tree (81/81) and verified adapter SHA; that is not proof of
  which trunk and adapter a private worker has actually loaded.
- Both adapter LFS and manifest object IDs matched `ca45d99f…` (HF tree, what the
  snapshots here are pinned to) and `0ddf55ad…` (the revision `release.json`
  tells CLI users to pass).

This directory cannot verify any of that: it has no filesystem access to the
host holding the checkpoints. It is recorded as declared evidence, and the gate
map says exactly which half of G2 moved.

## 2. The scheduler, exactly

Knots `[1000, 750, 500, 250, 100, 40, 0]` → **K = 6 evaluations**; terminal `0`
is a ladder boundary, **never evaluated or re-noised to**.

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
| FL2VA conditioning latents | encoder FP32 → policy BF16 → FP32 blend/packed rows | first/last CPU fixture only | device precision and producer open |
| Ref2VA conditioning latents | FP32 → FP32 blend/packed rows | single-image CPU fixture only | device producer open |
| Sampler latents | FP32 | FP32 | matches (finding (a)) |
| Transformer compute | BF16 master | FP16 matrices + FP32 residual/norm | **open gate G1** |
| LoRA files | FP32, rank 128 | — | merge dtype undecided |
| `prompt_embeds` | prompt dtype | — | caller-set |

`resolve_precision()` returns `matches_release` plus a human-readable
`deviation`; with `strict=True` a mismatch is an error rather than a note.

## 5. Packed-row generator and CPU probes

`pika_model_runtime.PikaPackedGenerator` is shared with the first/last CPU
probe below. The historical `run_fl2va` helper accepts a caller-supplied
transformer; it is **not** the publisher conditioning reference. Its legacy
preparation uses one stream for anchors and initial AV, and narrows the mixed
anchors back to the input dtype. The probe bypasses that preparation, and the
private Omni runner is not changed.

**Publisher callback input in the first/last CPU probe:**

```
hidden_states          [1, C + V, 96]  FP32: keyframes then target video
audio_hidden_states    [1, 2T, 32]     FP32: target stereo, channel-major
encoder_hidden_states  [1, L, 5120]   BF16 prompt (including vision rows)
timestep               [K]            sorted unique FP32 clean times
timestep_indices       [rows]         int64 indices into timestep
position_ids           [rows, 3]      float64 (t, h, w)
token_tags             [rows]         video 0, text 1, audio 2
video_indices          [C + V]        condition rows first, then target video
audio_indices          [2T]
text_indices           [L]
return_dict            False
```

Packed layout is `[text | keyframe condition | target audio | target video]`, with
row<->external converters taken from upstream, not reinvented. The rotary grid is
**bit-exact** against an independent NumPy reproduction of the upstream formula,
including the benchmark case (2043 text, 37 latent frames, 48×84, 207 audio
latents, first/last anchors) — 0.0 max difference, not "within tolerance".

### FL2VA and Ref2VA are different scopes, not two flags

| | FL2VA family | Ref2VA (offline only) |
|---|---|---|
| Publisher assets | `transformer` | `transformer_ref` (**different weights**) |
| Media conditioning | `bf16_conditioning_v1` | `fp32_conditioning_v1` |
| Extra rows | keyframes | reference image/video/audio rows, in request order |
| Layout | `build_packed_sequence` | Diffusers `build_ref2va_packed_sequence`; representative single image checked on CPU |

`run_fl2va` and the current private Omni hook still refuse Ref2VA. The asset name
`transformer_ref` is not an ABI requirement for a Python attribute: the
historical combined loader used `transformers_ref`, whereas its dedicated
Ref2VA load used `transformer`. Neither is evidence of what a current private
worker actually loaded.

### First/last FL2VA CPU boundary

[`run_cpu_first_last_fl2va`](pika_fl2va_cpu.py) accepts exactly two ordered
`{"anchor": "first"|"last", "latents": ...}` entries, each a finite, already
encoded CPU FP32 `[1,1,24,H,W]` tensor on the target grid. The BF16 prompt is
separate. This boundary starts **after** the publisher's normalized
[image encoder output](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/conditioning.py#L335-L343);
it does not fit images, encode media, or assert legal pixel/duration inputs.

- The [conditioning policy](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/numerics.py#L45-L71)
  rounds each latent to BF16 first. The [wrapper](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/wrapper.py#L80-L94)
  widens it before `0.999*x + (1-0.999)*eps`, then patchifies the FP32 result
  without a post-blend BF16 cast. First and last consume consecutive FP32 draws
  on `seed+7919` in the external latent shape, not the packed row shape. Both
  noised anchors are fixed across all six callbacks.
- [Evaluation](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/evaluation.py#L112-L142)
  has separate target streams: video then audio initialization on `seed`, and
  ten fresh target draws (video then audio after each of the first five calls)
  on `seed+1`. The callback returns velocity including both video anchor
  predictions; those prefix rows are discarded before the FP32 `x0` update.
- [CPU tests](<tests/test_pika_fl2va_cpu.py>) compare every packed input and both
  terminal latents bit-for-bit for the selected fixture against independent
  Torch/NumPy formulas, including FP64 positions, target-only masks and
  vision-tagged prompt rows. A separate layout check at `(F,H,W)=(2,46,254)`
  found 3,048/35,076 FP64 words differing from the old `area ** 0.5` expression
  (max absolute difference `1.7763568394002505e-15`). The probe opts into
  `math.sqrt`, which matches the pinned NumPy square root on this fixture;
  existing packing callers retain their original path. The tests also rule
  out malformed/reordered keys, cached rows, fake/non-CPU tensors and other
  tasks. They do not establish native device RNG/TP parity, adapter binding,
  encoded image correctness, decoding or A/V quality.

### Single-image Ref2VA CPU boundary

[`prepare_cpu_image_anchor`](pika_ref2va_cpu.py) accepts a finite **already
encoded** CPU FP32 `[1,1,24,H,W]` image. It draws FP32 noise once in that
external shape on a separate `seed+7919` stream, blends `0.999*x0 + (1-0.999)*eps`,
and then patchifies to `[1, H/2*W/2, 96]`. The tests independently reproduce
the [publisher RNG scope](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/evaluation.py#L24-L46)
and [wrapper blend](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/wrapper.py#L80-L94) on CPU; there is no injected anchor/noise shortcut. The source-level
FP32 media policy is separate from the publisher's default BF16 prompt.

[`run_cpu_single_image_ref2va`](pika_ref2va_cpu.py) is an **explicitly synthetic
velocity callback**, not a DiT executor. It checks `[text | image | target
stereo audio | target video]` against the pinned [Diffusers layout](https://github.com/huggingface/diffusers/blob/3a2f35d4efa4c059c8bfb3bc0d6c906264895c81/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py),
including FP64 positions and vision tags in the text prefix. The six callbacks
receive the same image prefix, pinned at clean time `0.999`. Its predicted
rows are discarded; target video/audio alone are sampled. CPU Torch/NumPy
oracles compare representative cases bitwise for each step's inputs, FP32
re-noising, terminal target latents, and stream counts: **one augmentation,
two initial draws, ten fresh target draws**. This is same-CPU evidence,
not CPU/CUDA/NPU RNG parity.

The probe rejects FL2VA, keyframes, multiple/mixed references, pre-noised rows,
and non-CPU tensors. It does not resize pixels, produce Qwen/VAE tensors, bind
weights, or check the private/native ABI. A live single-image attempt still
needs pinned private sources, actual distinct Ref2VA assets and live bindings,
real publisher-equivalent image preprocessing/FP32 latent and prompt boundaries,
and on-device layout, precision and A/V evidence. The historical producer is
not a drop-in replacement for Pika preprocessing or augmentation.

### Single-image Ref2VA on public Omni, CPU only

[Registered experiment #24](https://github.com/lvyufeng/h3-910a/issues/24#issuecomment-7345003374)
**keeps** the CPU packing/branch proof, not a Ref2VA service change.
[`run_cpu_native_single_image_ref2va`](<pika_ref2va_native_cpu.py>) executes
SHA-256-verified definitions of the public [Ref2VA block packer](https://github.com/vllm-project/vllm-omni/blob/8656334235dcd1c034dc61443fbcf6e3c4550ce3/vllm_omni/diffusion/models/minimax_h3/packed_sequence.py#L341-L741)
and [denoise branch](https://github.com/vllm-project/vllm-omni/blob/8656334235dcd1c034dc61443fbcf6e3c4550ce3/vllm_omni/diffusion/models/minimax_h3/denoise_loop.py#L61-L370).
The loader checks all three exact source files (packer, branch, layout types),
then compiles only the selected definitions from those bytes. It does not import
Omni or discover a runtime. The image stays FP32 before/after the blend, separate
from the BF16 prompt. The fixed anchor consumes one FP32 external-shape draw on
`S+7919`; the *existing Ref2VA CPU trajectory* draws video then audio on `S`, and
video then audio on `S+1` at each of its first five transitions. The public
branch pins the supplied image at step 0 and scatters FP32 video/audio at all
six steps. This path never uses FL2VA keyframes, Pika's gated native loop or
Omni's default condition noise or sampler.

- The main fixture uses an image on latent `(H,W)=(4,6)`, a distinct target
  `(F,H,W)=(7,4,8)`, 3 presentation rows (one vision tag) and 3 stereo audio
  latents: **71 used / 128 or 192 allocated rows**. `[0, used, seq]` separates
  the padding document. Roles, masks, FP64 positions, FP32 scatters, text tags,
  FP32 per-row video/audio clocks and terminal latents match the independent
  reference and unpadded CPU fixture word for word in the tested case. Text
  and padding use the video clock; the padding carries tag `-1`, zero positions
  and zero scatter values. The fixed image is a prefix segment, not a video
  span. Video updates only target rows; audio is all target.
- With both image and target on the rare `(46,254)` latent grid and target
  `F=2`, there are **8,772 used / 8,832 allocated rows**. In the test environment
  the legacy `area ** 0.5` disagrees with `np.sqrt` on **2,286/26,316 FP64 words**
  (762 image and 1,524 target video; max absolute `1.7763568394002505e-15`).
  Only the new single-image CPU proof opts into `math.sqrt`; its valid prefix
  matches NumPy and the public packer exactly (**0/26,316** differing words).
  Old CPU layout defaults and other reference modes are unchanged. The probe
  fails before RNG on exact layout disagreement; no tolerance was introduced.
- The synthetic callback returns compact image+target video and target-only
  audio velocities. The existing publisher-style CPU update discards the
  predicted image prefix (even if NaN) before checking the target `x0`.
  Non-finite target predictions still fail. This does not characterize the
  private/native loop's finite checks or output gather.

[Eight new cases](<tests/test_pika_ref2va_native_cpu.py>) cover the handoff,
source drift, same-count wrong masks, a one-bit coordinate change and malformed
inputs. Single-thread CPU Torch 2.10.0 + NumPy 2.3.5, with a 120 s limit per
suite: Ref2VA CPU tests **15/15** (1.096 s); full Pika **441 passed / 13
existing skips** (8.467 s; `f5ceef6` baseline **433/13**, 7.493 s). These are
single-run suite times, not cold/warm inference or a performance comparison.
No actual private producer, Ref2VA trunk/LoRA binding, model forward, HCCL,
device timings/memory, VAE or media was tested; the Ref2VA
runtime gate remains closed. Project #10 still lacks `read:project`. No remote
fields, production state or 910A resources were modified by this probe.

### What the wrapper refuses

- frozen v2a/a2v branches (their own layout is not ported);
- a keyframe/anchor count mismatch;
- keyframe latents that are not a single latent frame;
- a packed condition-row count that disagrees with the layout budget;
- non-finite velocity (stops instead of continuing);
- audio with a non-64 external width.

## 6. Native vLLM-Omni row contracts

### Historical task-114 adapter

The earlier ``MiniMaxH3DiTModel.forward`` snapshot has an **18-keyword contract**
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

**Historical unpadded adapter.** The task-114 `plan_from_native_packed()` and
`compare_ported_and_native_plan()` target the earlier compact row plan. They
are not the padded public Omni interface and are not used by the proof below.

### First/last FL2VA on public Omni, CPU only

[`run_cpu_native_first_last_fl2va`](<pika_fl2va_native_cpu.py>) drives the
published Omni [packer](https://github.com/vllm-project/vllm-omni/blob/8656334235dcd1c034dc61443fbcf6e3c4550ce3/vllm_omni/diffusion/models/minimax_h3/packed_sequence.py#L149-L288)
and [branch](https://github.com/vllm-project/vllm-omni/blob/8656334235dcd1c034dc61443fbcf6e3c4550ce3/vllm_omni/diffusion/models/minimax_h3/denoise_loop.py#L61-L370).
It checks the full SHA-256 of the local packer, denoise and video-layout
source snapshots before executing selected definitions; no Omni installation
or model import is needed. The fixture accepts only ordered, encoded first/last
latents, and supplies no caller-provided layout, branch or noise. It rejects
non-prefix video masks, audio condition masks and mixed/reference schemas.

- The public ABI scatters FP32 video/audio into separate padded buffers.
  The valid prefix has the publisher's roles and FP64 positions, including
  the vision-tagged **text** rows. Padding is tagged `-1`, has zero positions
  and zero scatter values, and inherits the video clean time. The document
  boundary is `[0, used_len, seq_len]`, not the older two-element plan.
- The probe supplies **Pika's** BF16-before-FP32 fixed anchors and uses
  [Pika's existing native `renoise`](<pika_native_denoise.py>), not Omni's
  stock [conditioning-noise](https://github.com/vllm-project/vllm-omni/blob/8656334235dcd1c034dc61443fbcf6e3c4550ce3/vllm_omni/diffusion/models/minimax_h3/condition_noise.py#L46-L68)
  or Euler sampler. Stock unguided augmentation resets the same seed for
  each condition and draws a longer channel-first tensor; that is not Pika's
  consecutive `seed+7919` external-shape draws.
- [Regression tests](<tests/test_pika_fl2va_native_cpu.py>) compare all six
  native forward inputs and ten target re-noise draws against the independent
  CPU oracle and publisher-style external path. Both terminal target latents
  match bit-for-bit on the tested fixtures. The native loop deliberately
  rejects non-finite velocities **before** slicing off the anchor prefix;
  the publisher wrapper discards that prefix first. The equivalence applies
  to finite full-row velocities, not to that failure case.

This is a source-pinned public CPU handoff, not a claim about the actual private
worker, weighted DiT, real producer/decoder, or 910A. The existing T2VA request
hook and Ref2VA refusal are unchanged.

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

Run the offline suite from the repository root with a CPU Python that has
Torch and NumPy installed:

```bash
python -B -m unittest discover -s artifacts/deploy/variants/pika/tests -p 'test_*.py'
```

The source-contract tests also run without Torch, but tensor oracles are then
skipped. Private-runtime fixture tests can skip when their exact external files
are absent; a skip is not live support.

Covered, among others: both partitions validate and reject mutations; exact
ladders vs rationals; six calls / ten draws / terminal-not-renoised; `sigma` vs
clean-time separation; anchor weight order both ways; anchor caching; row-plan
assembly rejecting missing/duplicate/out-of-range rows; `x0 = x_t + σv` sign and
dtype; frozen branches; 4-D latents rejected as a packed/external mix-up; FL2VA/
Ref2VA partition refusal; NumPy's missing `bfloat16` surfacing as an explicit
error rather than a silent float32 stand-in; torch backend absence surfaced
explicitly; `--cpu-offload` and CUDA TF32 flags refused.

**Not verified by these local tests:** true Ref2VA producer/DiT execution,
pixels, decoded audio, accelerator behavior, quality, HBM, or latency.

## 8. Gates

| Gate | Status | Issue |
|---|---|---|
| **G1 precision** | open | BF16/FP32 conditioning vs our FP16 matrices; rank-128 FP32 LoRA merge dtype undecided. Needs a measured comparison + explicit decision. |
| **G2 base revision** | verified staging records; actual private Ref2VA load open | Historical FL2VA and Ref2VA trees are recorded separately. Pin the actual resident Ref2VA trunk before claiming support. |
| **G3 sharding** | open | Upstream is single-GPU, no TP/USP; our baseline is TP2+USP4 over two HCCS islands with `batch_size=1` documents. |
| **G4 environment** | open | Upstream torch 2.13+cu129 / transformers 5.15 / peft 0.20 / private diffusers commit vs torch 2.10 + torch_npu. Re-express, do not install. |
| **G5 adapter hash** | open | Hashes are the publisher's declared values; no local file hashed (no weights here). Compare on staging before loading. |

CUDA-only `allow_tf32` knobs have no NPU equivalent and are refused rather than
copied; the intent is already covered by the stack's HF32/TF32 prohibition.

## 9. Next live checks

1. Verify the exact private producer, distinct Ref2VA resident trunk and all
   live adapter targets before binding a single-image request. Compare the
   preprocessed image, encoded media shape/dtype and reference/target roles to
   the publisher; do not substitute native staging rows or noise.
2. With an authorized 910A lease, verify separately the actual device RNG,
   FP32 reference augmentation and persistence through six real forwards,
   target-only re-noising, TP rank participation, and dual VAE A/V output.
3. Preserve the numeric gate and compare repeatability/quality before
   announcing native support. Conditioned FL2VA and multimodal Ref2VA are
   separate validations; throughput work follows these checks.