# Two-tier H3 serving + OpenDirector wiring

Two servers, one model tier each:

| Tier | Host | Hardware | Service | Port | OpenDirector connection |
|---|---|---|---|---|---|
| **FastH3** (fast draft) | ts-87 (910A) | 8×32 GB 910A, CANN 9.2 | vLLM-Omni, FastH3 FP16, PDD-8 | `18091` | `minimax-h3-fasth3` (adapter `fasth3`) |
| **MiniMax-H3** (HQ) | ts-217 (910B, "A 机") | 8×32 GB 910B, CANN 9.2 | native vLLM-Omni, non-student checkpoint; validated explicit 49-step FL2VA execution | `9198` | `minimax-h3` (adapter `minimax_h3`) |

OpenDirector (desktop or browser mode) uses two `od_gateway.py` shims. They
provide the `GET /v1/omni/capabilities` declaration and adapt video submission
fields; video jobs and results are served by the configured backend.

## A 机 (ts-217): full MiniMax-H3

**Checkpoint matters**: only `~/models/MiniMax-H3-native-fp16-audit53` is the
native (non-distilled) model. `~/models/MiniMax-H3`, `MiniMax-H3-fp16` and
`MiniMax-H3-4step` carry `_minimax_h3.base_schedule=[1.0,0.7,0.4,0.15,0.0]` and
pin the 4-step distilled schedule — a 49-step request against them fails with
`this MiniMax H3 checkpoint pins a distilled sigma schedule; num_inference_steps
must be 4 or omitted, got 49`.

```bash
cd ~/h3-910a
MODEL=/home/mseco/models/MiniMax-H3-native-fp16-audit53 LORA="" HSDP=1 \
OFFLOAD_CONFIG='{"mode":"layer","components":["text_encoder"],"layer_options":{"text_encoder":{"weight_transfer":"rank-local"}}}' \
setsid nohup bash runtime/omni-serve-910a.sh > /tmp/a_start6.log 2>&1 < /dev/null &
# wait for: "Application startup complete", then :9198 is listening
```

Config rationale (all measured on this box, 2026-11-29):

- **`HSDP=1`** shards the DiT across 8 ranks (~24 GB/card resident).
- **Only the text encoder is layerwise-offloaded** (`components: ["text_encoder"]`,
  `weight_transfer: rank-local`). Do **not** put `dit` in the DLO config:
  with `LORA=""` the transformer offload hooks segfault
  (`at::native::direct_copy_kernel` in `LayerWiseOffloadBackend.restore_tensor_storage`).
  With the 4-step LoRA loaded the same path starts cleanly, so the crash is
  specific to the full-model (no-adapter) + transformer-DLO combination.
- **`DLO_MODE=rank-local` alone is not enough**: the default AllGather DLO is
  rejected with `Distributed layerwise offload with AllGather is incompatible
  with HSDP`.
- The **four-step default belongs to the distilled checkpoint**, not the
  current native deployment. The native fallback is **50 DiT evaluations**
  when the request omits `num_inference_steps` (observed in the desktop T2VA
  job on 2026-11-30). This OpenDirector adapter does not send a step count.
  For the project's separate **49-evaluation** reference, pass top-level
  `num_inference_steps=49` explicitly. Successful sampling, MP4 encoding,
  and a 49-step smoke test do not certify prompt adherence.

Measured on ts-217 (864×480, 4 s requested, 107 frames, 24 fps):

- First request on the previous distilled checkpoint: **2398.9 s**; warm
  four-step request on that checkpoint: **71.5 s**. These are comparisons
  within the prior deployment only, not timings of the current native model.
- Native checkpoint, explicit 49-step image-conditioned smoke: **631.7 s**
  server inference (`stage_gen 630.5 s`). These totals include more than DiT
  and cannot be used as measured per-step DiT timing or as an R126 comparison.
- Native checkpoint, desktop T2VA, default 50 steps: **372.6 s** server
  inference. The prompt reached the backend unchanged and the served MP4
  matched the imported file byte-for-byte, but the clip did not follow the
  prompt. **T2VA transport works; semantic quality has not passed acceptance.**

## B 机 (ts-87): FastH3

```bash
# on ts-87
nohup /data/h3fast/tools/serve_fasth3_single.sh > /data/h3fast/serve.log 2>&1 &
# :18091, tailnet 100.98.76.27
```

Measured warm: 256p ref2va 43.5 s; 480p (832×480) ref2va 206.2 s, denoise 10.23 s/step.

## Mac gateways + OpenDirector

```bash
PY=/Applications/OpenDirector.app/Contents/Resources/runtime/python/cpython-3.12.16-macos-aarch64-none/bin/python3
cd ~/Projects/h3-910a
nohup "$PY" artifacts/deploy/fasth3/od_gateway.py \
  --backend http://100.98.76.27:18091 --listen 127.0.0.1:18092 --model minimax-h3-fasth3 &
nohup "$PY" artifacts/deploy/fasth3/od_gateway.py --mode h3 \
  --backend http://100.122.62.11:9198 --listen 127.0.0.1:18094 --model minimax-h3 &
```

OpenDirector model connections (stored in the OpenDirector profile):

| modelId | adapter | url | config id |
|---|---|---|---|
| `minimax-h3-fasth3` | `fasth3` | `http://127.0.0.1:18092/v1` | `bd337b8e-c44b-4f5a-bee4-51ab8a9ffa3f` |
| `minimax-h3` | `minimax_h3` | `http://127.0.0.1:18094/v1` | `419962df-a93d-49e5-92da-e7f840013e30` |

Availability (`POST /api/model-configs/availability`, header
`X-OpenDirector-Request: 1`):

- FastH3 shim (`--mode fasth3`, default): `image_to_video` available;
  `text_to_video`/`video_to_video` unsupported (ref2va service).
- native-H3 shim (**`--mode h3`**): `image_to_video` **and** `text_to_video`
  available; `video_to_video` unsupported (the native checkpoint advertises
  tasks `t2va`/`fl2va` only).

The H3 shim must be started with `--mode h3`, otherwise text-to-video is
declared unsupported even though the service supports it. Text-to-video
requests to the native service must carry an explicit `aspect_ratio`
(e.g. `16:9`); without it the service rejects with
`t2va requires an explicit aspect_ratio`. The `vllm-omni-h3` adapter can omit
it when sending `size`; the shim supplies the top-level missing parameter.

### T2VA content checks

`available` and `completed` only attest API and media delivery, not prompt
adherence. When a desktop result is off-prompt, compare the saved input
snapshot, backend job prompt, task and actual sampler progress. Compare the
server-side and imported MP4 hashes before concluding there is a playback or
result-selection problem. For a controlled follow-up, keep seed, dimensions,
frame count, scheduler and runtime fixed, change only the subject between
otherwise identical prompts, and compare token IDs, encoder output and
first-step DiT output on the server. Inspect the generated frames before
signing off on content quality. Do not silently rewrite the user's prompt or
change model/runtime precision to make this check pass.

The 2026-11-30 read-only audit found that the live `:9198` server does **not**
run the [R124/R126 alignment launcher](serve_h3.sh). All eight worker exec
environments omit `VLLM_OMNI_910A_TE_DTYPE`. In the deployed encoder, its own
constructor therefore initializes Qwen in BF16 regardless of the server's
`--dtype half`; the HSDP loader moves the encoder without a dtype conversion.
The encoder also returns `hidden.to(torch.bfloat16)` unconditionally, so
setting the constructor flag alone would still round the FP16 activations
through BF16 before the pipeline broadcasts FP16 embeddings. The accepted
[R124 encoder](../diagnostics/round124/NPU_encoder_FP16_executed124.py#L1483-L1492)
returns the input-embedding dtype instead. This is a verified deployment
mismatch, **not yet a causal explanation** for the wrong subject.

On ts-217, an equal-length subject substitution produced five tokens in both
cases, differing at just one position. The two original vocabulary rows were
finite and distinct. A CPU-only replay of the deployed packing and key mask
for 864×480 / 107 frames kept all five text keys; it excluded only the 55
padding rows (13,321 valid keys out of 13,376).

During the approved 2026-11-30 window, the isolated
[FP16 encoder candidate](h3_encoder_fp16_candidate.py) matched R124 byte for
byte. The [live TP8 probe](probe_h3_t2va_conditioning.py) measured a 1.187–1.188%
relative L2 difference for the one-token subject substitution, versus
0.00436–0.00482% for repeated inputs. Each call's eight encoder outputs and
FP16 broadcasts were bit-identical across ranks. Cold first call was 101.0 s;
subsequent calls took 0.255–0.295 s rank-max, including sync and broadcast, at
7.03 GiB peak allocated. This tested the standalone encoder, not production
end-to-end latency. Reapplying only the old BF16 return cast offline changed
about 80% of FP16 words in these live T2VA activations (~0.279% relative L2).
That does not reproduce the original BF16 encoder or identify the cause of the
wrong final subject on its own.

The first [DiT prefix diagnostic](h3_t2va_dit_prefix_probe.py) timed out at
480 s before reporting any boundary. A traced follow-up completed on all eight
ranks: changing only the subject produced ~39.3% relative L2 at the token
refiner and ~0.106% on 102 sampled video rows after block 0 (same-subject
repeat ~0.023% there). Pre-block video rows and noise were bit-identical.
This demonstrates video rows respond to text in the matched R124 prefix;
there is still no full 49-step T2VA content regression. The repair remains a
candidate, not a production release. See the [first maintenance record](H3_T2VA_CONDITIONING_20261130.md)
and the [traced prefix result](H3_T2VA_DIT_PREFIX_20261130.md) for timing,
uncertainty, and recovery. Do not change precision, sampler, or TP layout to
bypass the [TP2 residency limit](../diagnostics/round125/README.md#L41-L54).

A 机 tailnet address: `100.122.62.11`; B 机: `100.98.76.27`.

## Operational gotchas

- **Stale workers**: a crashed vLLM-Omni run leaves `vLLM-OmniDiff` /
  `vLLM-Omni::Diff` processes holding 12–14 GB per NPU and breaking the next
  run (OOM at first step). Clean with
  `pkill -9 -f '[v]LLM-Omni'; pkill -9 -f '[v]llm-omni';
   pkill -9 -f '[m]ultiprocessing.spawn'; pkill -9 -f '[m]ultiprocessing.forkserver'`
  (the bracket avoids killing the invoking shell) and confirm with
  `npu-smi info`.
- **Do not use the ComfyUI stack on ts-217 for this**: that env currently fails
  GE single-op builds for basic ops (`NanToNum`/`Slice`/`AsStrided`,
  `BuildSingleOpModel failed 500002`), independent of CANN 9.0/9.2 and
  torch_npu post2/post7.
- ts-217 ↔ Mac tailnet throughput is low (a few tens of KB/s at times); an
  8.6 MB MP4 can take several minutes to download. Generation itself is local
  to the server.