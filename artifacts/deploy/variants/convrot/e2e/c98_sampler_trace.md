# C98: exact isolated FL2VA sampler evidence, not a measured result

**Disposition: source-only candidate + offline fixtures.** No target, GitHub, download,
worker submission, scheduler on ts-58, CUDA run, model load or CPU model GEMM took place.
The tables and NFE for the **isolated RTX 4090 request are still missing**. No clip,
parity, kernel count, latency, or authorization follows from this collector.

## Evidence available locally

- [ts-133 December 7 baseline](../ts133_baseline_20261207.json#L22-L68) identifies the
  Comfy-Org pruned INT8 ConvRot FL2VA release `4b53a35191437de05370da548e59aeabe2a5a09a`,
  **20,970,379,616 B**, full original-host SHA-256
  `e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a`, and SGLang `0.5.23`,
  comfy-kitchen `0.2.42`, torch `2.14.1+cu130`. The installed loop, denoising stage and
  task-profile SHA values agree with [the retained SGL pins](sgl_schedule.py#L33-L41)
  for `297e54fd105e974cdf401e5b4d20253a22c16f90`. The timestep-preparation and
  time-request hashes are public source pins; this older installed receipt did not
  report those two. Also check the pinned DiT source, originally only public
  source evidence ([provider notes](fc2_provider_contract.md#L28-L40)). Comfy-Org
  is the weight publisher, **not the sampler runtime**. The counter 50 in the old
  log is explicitly not an isolated model invocation or kernel trace.
- [December 9 aggregate receipt](../ts133_benchmark_20261209.json#L26-L53) and
  [latencies](../ts133_benchmark_20261209.json#L80-L109) report 24 clips in three waves
  of eight, 1,139.486 s / **75.82 clips/h** and **410.059 s submit P95** on a bounded
  workload with two keyframes, 800×448, 107f, 24 fps, 50 requested steps. Those
  are not isolated serial and do not include both tables, matching source/asset
  evidence or effective coupled forwards. Do not retrofit those into the old run.
- [SGL schedule mirror](sgl_schedule.py#L75-L97) predicts regular 50 requests → 51
  boundaries. Its calculated digest is not an observation, even if it agrees
  with an eventual capture. The source snapshots recorded via SHA and line anchors
  are not the same as locally vendored SGL source bodies. The collector therefore
  fails closed on a changed or opaque live ABI instead of applying a guessed patch.
- [C66](c66_joint_prefix.py#L42-L55) is held independently by the C65 primary FA
  rejection; it uses a [diagnostic predicted schedule](c66_joint_prefix.py#L142-L154)
  and a two-interval prefix. Do not change/override those guards. Even an exact
  CUDA clock capture does not bridge the C67 precision/input identities, the C65
  gate, device/time budget, VAE/mux, or matched throughput/quality.

## Future one-shot capture after explicit lease and review

1. Confirm ts-133 is online **and genuinely available** under a fresh named owned
   lease and separately approved case/budget. Prepare a fresh owner-only runtime
   root, clean scoped environment, one physical GPU with private PID/session,
   cache and distinct loopback endpoint/ports, no other compute processes or
   live workers contaminating the isolation window. No stop/restart/hook on
   the eight service workers; if isolation needs that, defer. Pin and attest
   the real installed Python sources, dependency versions/flags, checklist and
   already-present assets (`/data/h3-int8/transformer.safetensors` SHA and size,
   actual text encoder/VAEs/processor/configs). No shared tree writes, downloads,
   checkpoint/activation relay or auto-deploy. The code contains no launcher.
2. Freeze one FL2VA first+last request (e.g. seed 1200 **with independently verified
   image bytes**, not just a matching seed). Hash UTF-8 prompt and actual ingress
   *file bytes before image transforms*, in first/last order; bind width,
   height, actual frame count, fps, task, requested steps, both resolved shifts
   and image/audio augmentation. [`request_sha256`](c98_sampler_trace.py#L59-L69)
   canonicalizes that resolved identity. Use primary profile shifts 12.0/3.0,
   augmentation .999/1.0, with no edits, rollout, PDD, LoRA, external CFG, cache,
   forecast/skip, graph capture/replay or compiled denoiser. Check effective flags
   in the worker, not only the launch CLI. Use the historical recipe where it is
   unchanged (FA, 10 permanent DiT blocks, encoder/VAE offload+prefetch=1).
   If plain eager requires a flag change, record it as instrumented provenance,
   not a same-config clean benchmark. If the profile differs, report it and stop
   instead of forcing it to match. Preserve full/disjoint receipt scopes.
3. The hook point is the worker dispatch around **one complete native invocation**,
   only after bring-up and outside warmup. Identify the main stage alias referenced
   by the pinned `...minimax_h3.stages.denoising` and its corresponding native
   `...minimax_h3.denoise_loop`. Verify that `forward_kwargs` and the DiT
   `unique_timesteps` keyword/return ABI match the pinned implementation in the
   actual stage. Put the following context **inside the owning worker process
   on its request thread**, not at HTTP gateway/launcher level. `admitted` must
   verify the lease, matching boot/worker/device and external hard deadline;
   `resolved` must read the actual dispatched batch and admitted consumed input
   byte witnesses. Pre-freeze identity pins; do not mint expected hashes from the
   resulting observation. Entering sets one module alias in the private process;
   leaving restores it and temporary class/nn.Module hooks even on failure. The
   `run_native_worker_request` line is an integration placeholder for the site's
   existing reviewed dispatch entry, **not** a provided launcher or invented API.

   ```python
   from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import denoise_loop as native
   from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import denoising as stage
   from c98_sampler_trace import trace_one_request, validate_trace

   with trace_one_request(stage, native, torch=torch, authorized=admitted,
                          observed_request=resolved, expected_request_sha256=request_pin,
                          install_receipt_sha256=install_pin, execution_receipt_sha256=attempt_pin,
                          asset_sha256=verified_dit_sha) as trace:
       result = run_native_worker_request(already_admitted_batch)  # site's original dispatch, exactly once
   observed_schedule, gate_fields = validate_trace(
       trace, request_sha=request_pin, install_receipt_sha256=install_pin,
       execution_receipt_sha256=attempt_pin)
   # Persist only bounded trace JSON to a new owner-only receipt, not tensor/media bytes.
   ```

4. Preflight the actual private worker import/path/identity and record an external
   wall/cleanup deadline and actual host RAM/HBM allowance before starting. Budget
   separately for checkpoint verification, cold startup, the request and cleanup;
   neither aggregate timing nor historical boot durations are a hard budget. If
   the alias/full-loop mode is not used, ABI differs, any hook is unobservable, or
   the attempt fails, **no native trace/NFE**. Do not relax guards or retry a lost
   acknowledgement. Reconcile the original job and write separate failure/cleanup
   evidence (only approved scoped process/ports/IPC, then lease release).

## What the collector will (and will not) describe

[Capture mechanics](c98_sampler_trace.py#L154-L275) snapshot both **consumed** sigma
lists as canonical little-endian FP32 (including the terminal boundary), read the
actual positive-branch Python times as binary64 (with anchor-role times distinct
from target times), preserve the small actual DiT `unique_timesteps` FP32 vector
per forward, then verify/order/read back after the loop. A detached clone is at
most 16 bytes/step; no activations are read and no D2H synchronization occurs in
callbacks. The scalar sign convention and actual model table are cross-checked,
not substituted for those readbacks. The pinned branch plus its role arguments
binds video and audio to their corresponding clock words even when both share a
clock. The pinned default positive updater is native rectified-flow x0 / deterministic
Euler-eta0 on two streams, not a Comfy, PDD, Turbo or Diffusers claim.

One effective **coupled** model evaluation means both video/audio tensors returned
from one actual forward through all 50 ordered block hooks and the final-layer hook,
AND an original native update completed for that interval. No progress-only count,
no double count for separate streams; the original runner and callback are forwarded
once, and the original loop's returned tensors are unchanged. At completion the
body drain detects asynchronous CUDA failure. The code does **not** measure kernel
launches/INT8 provider hits, VAE, terminal media, artifact retrieval or quality.
`effective_nfe` for a future worker is populated only after complete audited return,
not set equal to the requested 50. Fixtures may vary actual intervals independently
of that request value and must never be submitted as application evidence.

[Reconciliation](c98_sampler_trace.py#L310-L346) checks strings/ABI scope, both full
clock/sigma representations and counts, and emits existing
[one-lane schedule fields](one_lane_acceptance.py#L42-L49) only, not a scored row.
For cross-side fields hash **raw** little-endian FP32 step time or sigma arrays,
not hex text (terminal zero only in sigma lists). The forward sequence digest
prefix is `h3.c98.coupled-target-sequence/v1` + NUL, then per returned coupled
forward `<Iff` = zero-based index, actual FP32 video target t, actual FP32 audio
target t. Independently reconcile request/lease/install/worker logs; SHA is not
authentication. Only the `legacy_schedule` subobject from a separately admitted
real CUDA capture could satisfy [the existing target replay parser](lane_sampler.py#L99-L106),
subject to its demanded exact interval count, independent input hashes, actual
target execution and remaining admission gates. An instrumented run is never a
clean latency/throughput sample; full-AV measurements still need a separate
reviewed run/trace and all acceptance evidence.

## Distinct optional host-scheduler probes, not SGL CUDA evidence

- R126 native vLLM-Omni on 910A is already a distinct instrumented run:
  [runtime hooks](../../../../diagnostics/round126/integration_hooks126.py#L100-L118)
  recorded actual model tensors' unique clocks and all 155 strict Half checks
  per forward; both 50-boundary lists were
  [bit-verified](../../../../diagnostics/round126/integration_hooks126.py#L150-L159).
  The accepted original TP path had **49 actual forwards**, not proof about the
  4090 FL2VA ConvRot request. Do not run R126 again to fill C98.
- Native vLLM-Omni attempt C31 on ts-58 is a separate [TP8/USP1 failed request](c31_close_20261210.json#L6-L15),
  ending in an unsupported VAE encode `reflection_pad3d`, without a completed
  native schedule+model capture. C49 archive pins are not proof that an
  installed SGL full-loop worker is available in the authorized staging tree.
- ts-58 has archived [Diffusers 0.42.0 import evidence](e2e_bringup_receipt_20261209.json#L13-L29)
  only, not scheduler instantiation in that attempt. The retained
  [0.40.0 scheduler source](../../hyperflow/upstream_sampler/scheduling_minimax_h3.py#L124-L169)
  uses `set_timesteps(num_inference_steps=N)` with N **sigma boundaries**, not
  SGLang's N+1 mirror; use that version only as source evidence. If explicitly
  authorized later in the already pinned private 0.42.0 runtime, verify the **actual
  installed scheduler Python source SHA** independently (not provided in this
  receipt), import only that scheduler and CPU torch, and pass those to
  [`read_diffusers_scheduler_setup`](c98_sampler_trace.py#L400-L432). It calls the
  installed original scheduler twice with `device='cpu'`, reads both sigma/time
  tensors without loading weights, and emits a distinct *setup-only* identity and
  `effective_nfe: null`. It does not stand in for SGL or execute an NPU model.
  No staged authoritative SGL schedule runner is available in this local checkout;
  if it later exists in permitted staging, a native callable readback is still
  scheduler setup on that host, never isolated 4090 NFE.

## Offline validation

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest -v \
  artifacts.deploy.variants.convrot.e2e.test_c98_sampler_trace \
  artifacts.deploy.variants.convrot.e2e.test_one_lane_acceptance
```

Fixtures validate source-byte and callable gates, exact coupled scalar words,
original output/call count, deferred readback, restoration on failures, and
rejection of wrong clocks/requests, skipped/reordered blocks, cache skips,
partial loops, duplicate calls, changed pins, prediction and tampered hashes.
No torch/SGL/CUDA/Ascend installation is needed for the offline fixture tests.
