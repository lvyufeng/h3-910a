# C108 — local original C31 setup before any denoiser call

**Source and fixture tests only.** No target/GitHub, no hardware work and no resubmission.
This does not change C104's HOLD or qualify a 4090 comparison.

## What actually matches

- The failed original [C31 request](native_serve_progress_20261210.json#L21-L57) used the
  **red fox** prompt, seed **20261210**, 800×448, 107f/24 Hz, first/last images,
  50 requested steps, shifts 12/3, native vLLM-Omni R437 TP8/USP1. The
  [original close receipt](c31_close_20261210.json#L6-L15) binds the client ledger
  `4ab7307186e5cd7032a8d0bbb41e4bd44d5ca0b8c54d5863045f37741640b4af` and shows failure in
  native VAE encode `reflection_pad3d`, not a measured schedule/model run. Never
  replay that HTTP job. Reconcile actual original PNG bytes against the two
  [retained staging hashes](conditioning.py#L22-L28) and the private ingress ledger
  independently. Merely seeing the file names or reusing the seed is insufficient.
- C94's text is made using the [seascape prompt](conditioning.py#L213-L241);
  its [callback](c91_stable_refiner.py#L111-L135) hands out **post-refiner** expanded
  BF16 words `[734,5376]`. Neither the prompt nor this interface matches the
  native branch, which takes raw pre-refiner Qwen `[L,5120]` and tags. Do not
  pass this output as native `text_embeddings` or refine it twice.
- [C102](c102_deterministic_pair.py#L118-L128) can hand off its corrected native-wrapper
  `[350,96]`×2 FP32 **clean, pre-augmentation** rows in-process, first then last.
  Independently reverify original C102 receipt `ff512403e20b00502f657f1993d8aeaa5202cb31709fa7c0c7026adf80ef38b9`
  and pair `8e23bca8258e78a3c1788f0e6bf1514f699b6d0f3e18594691caf326f7ecff9f` before any
  reuse; matching image bytes, order, canvas, normalization/patchification and the
  actual 910A front ABI must be proven. It is a *corrected* producer, not the
  original C31 VAE result. [C100](one_card_corrected_dit_round49_20261210.md#L3-L15)
  returned two whole hybrid DiT evaluations on a fixed **synthetic** fixture,
  not a model return on C31's actual request. No C94+C102+C100 stacking here.

## First next-lease task: execute the two native setup functions, CPU metadata only

1. Confirm the actual C31/R437 copy (no checkout/overlay replacement): review
   `pipeline_minimax_h3.py` `f4be02f3…`, `time_request.py` `c2056979…`,
   `denoise_loop.py` `9009d843…` in [the archived source pins](../../community/larry_native_denoise.py#L25-L34).
   The reconstructed pipeline `99262a6f…` is only an intermediate, not a
   substitute for the final [R437 pipeline source](../../community/test_larry_packed_cpu_handoff.py#L87-L93).
   For `packed_tokens.py`, use the independently archived candidate
   `20994e723054071e34acc41398e9d1636c226802e49894ac9162f5a808feb06f` (R51/R122;
   [R122 actual patchifier](../../../../diagnostics/round122/source_support122/packed_tokens.py#L23-L41)).
   Verify that the staged R437 file and function match before using it. If any
   differ, stop and review the exact staged sources, do not set a pin from the
   same run's readback. This is not SGL's `5441c9…` dependency.
2. In a separately approved owner-private worker/root on ts-58, with a wall
   deadline, local-only CPU torch `2.10.0+cpu`, no `torch_npu`, model, weights or
   server, import just the staged vLLM-Omni `time_request` and `packed_tokens`
   modules after reviewing their import closure. Freeze the canonical request
   digest from the independently reconciled ingress (resolved request fields,
   UTF-8 prompt SHA, pin-checked actual input files, original client ledger SHA,
   and semantic anchors `[0,-1]`). An external `authorized()` validates the live
   case/lease, host, paths and deadline; strings/env are not permission.
3. Call [`observe_host_setup`](c108_native_request.py#L213-L242), passing `torch`,
   `observed_request`, `request_pin`, `packed_tokens_pin` as above and `authorized`.
   It runs the original `minimax_h3_time_shift_sigmas` callable twice on an explicit
   CPU default device and the **exact extracted `_initial_noise` body** once, using
   the verified real patchifier. Neither imports nor calls the pipeline class. It
   records both full exact FP32 sigma boundary byte tables and counts plus actual
   original raw-video, patchified-video and audio RNG tensor SHA/shape/dtype.
   If the no-model source ABI fails, report the exact failure; don't reconstruct
   or inject values. Do not predetermine 50 versus 51 boundaries. The prior native
   R126 and SGL mirrors are different provenance. For this setup-only record,
   request dispatch, first model clocks and NFE are **not observed**.

## Later, if the real conditioned C31 front is admitted

[`observe_private_request`](c108_native_request.py#L412-L451) is a source candidate,
not a tested R437 integration or a launcher. Only attach within a fresh dedicated
request thread with the actual loaded `MiniMaxH3Pipeline` and original dispatch
batch. Before any lease/run, independently confirm the full byte-pinned R437
methods (`forward`, `_prepare_request_inputs`, `_resolve_sigma_positions`, `_build_denoise_inputs`,
`_initial_noise`, `diffuse`), original `minimax_h3_prepare_denoise_rows` 4-return ABI,
branch `forward_kwargs`, real local Qwen/VAE input path, request helper/asset digests
and resolved first/last role map. Keep encoder/weights/math policy fixed with no
LoRA/PDD, edits, reference-audio or rollout. Host-only setup does not require these
model assets. The stop probe itself requires a verified **standalone single-device
native prep** instance, no HCCL; the archived C31 was TP8, and single-card readiness
and memory budget for that full native pipeline have **not** been shown. Do not start
or reconfigure TP to run this helper. A true all-rank version would need a separate
review and pre-DiT stop at the same boundary on every rank.

The observer runs original request preparation, `_initial_noise`, scheduler,
`_build_denoise_inputs` (including original augmented visual rows), original
preparation in the denoise loop (including actual anchor inser­tion), and the real
first `forward_kwargs`. It records word hashes, actual first video/audio/anchor
role clocks, exact first `unique_timesteps` and the inverse-map hash. It deliberately
aborts before returning kwargs to DiT (a model pre-hook also refuses any accidental
forward). It does not calculate later model clocks, apply Euler updates, or publish
model NFE. Only bounded scalar tables/hashes/shape metadata leave the worker.

**No joined model call yet.** The later genuine one-forward option requires real
C31 red-fox **raw** Qwen and native visual ABI/precision, a proven replacement or
working VAE path after the original `reflection_pad3d` failure, exact verified
request words and local shape/role mapping. Then use the same in-process prepared
inputs, original schedule/packing, and a separately budgeted native FP16 one-call
boundary; if attempting the C100 INT8 diagnostic backend, compare its row/time/
refiner contracts first and label it a distinct diagnostic, never a stock native
continuation. No raw-tensor bridge, file relay, C104 bypass, decoded clip or speed
claim is authorized here.

Offline: `python3 -B -m unittest artifacts.deploy.variants.convrot.e2e.test_c108_native_request` (stdlib fixtures, no model/source installs).
