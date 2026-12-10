# Single Ascend 910A: verified full-length hybrid DiT and real keyframe diagnostics

## Main result — two full returns, not two generated clips

On ts-58 physical card 0, [C100](ts58_c100_20261210.json) ran **two complete 50-block DiT forwards** at 12,990 valid keys / 12,992 allocated rows, with the pinned 20,970,379,616-byte ConvRot INT8 weights (`e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a`). The seed, front embeddings, positions and clocks are the fixed **synthetic full-geometry** C51 fixture, not a sampled request. Each pass executed 2,600 verified INT8 projection launches, 45 returning original C79 attentions, a quarantined negative C79 control at index 45, and five dense two-term global attentions. We verified the original prefix, all layer outputs, both FP32 heads, all tail attention words, and the first-failing row coordinates; [the independent receipt check](round49_evidence.py) does not use the model runner. No sampler, decoded bytes, clip rate, or CUDA comparison is implied.

| Per pass | First | Repeat |
|---|---:|---:|
| All 50 blocks + heads, **including numerical audits** | 351.762 s | 348.835 s |
| Last 5 audited blocks (sum of layer spans) | 209.90 s | 208.92 s |
| True W8A8 launches | 2,600 | 2,600 |
| Streamed layer refills / staging bytes | 40 / 15,494,369,280 | 40 / 15,494,369,280 |
| Peak allocator reservation (B) | 9,596,567,552 | 9,596,567,552 |

Times exclude initial model/fixture preparation and include full-word hashing, repeated original control at index 45, independent row references and both heads. These are not service latency or a before/after speed ratio. Each corrected tail layer used 28,392 wide matrix calls; each pass used 141,960 over those five layers. The unoptimized tail thus accounts for about 60% of the audited pass. Source/lease/get/reset costs cannot be recovered from these times by simply subtracting or multiplying component wall times. Whole diagnostic including setup/cleanup: 790.814 s.

### What changed at the known failing layer

On **identical** Q/K/V after replaying the first 45 real blocks, the old attention again produced precisely the [C92 rejection](ts58_c92_20261210.json); this output was never consumed. The replacement processes every query, each of the 56 heads, and all 12,990 valid keys. Both independent references passed at each tail layer under the unchanged absolute-plus-relative component and per-row RMSE bounds.

| Anchor index, channel | Reproduced old absolute error | Corrected absolute error | Existing allowed error |
|---|---:|---:|---:|
| 6, 117 | 0.00432813 | 0.00002063 | 0.00209496 |
| 23, 107 | 0.00367913 | 0.00001702 | 0.00367106 |

During each pass, 166,400 components were sampled against a full-key reference (26×128 per block); the final five layers were additionally checked against a second reduction for another 16,640 comparisons. Repeat video head `[11200,96]` SHA `297d783d0375c0e9fd8dd69dca28147a253ee0e4601a10f9219955f7519ff2c4`; audio head `[356,32]` SHA `51cedb616e99ca76ddc7b6d960ad09f0a90ce8bd0751d2d48baa7bf48cb01516`. These heads are **velocity outputs**, not RGB or PCM. The legacy C97/C99 gates depend on a positive original C92, and remain closed; this C100 success establishes a new lineage. Independent on-host SHA of C100 receipt/gate: `cd5aff5c661ca312a422f7373b36773b128af9aaa910d8c632aad3efbb1dea7d` / `e5283770b4dd621334f84f280ee0be7ff209ca815ad90287764e6ff7db4c5d03`.

## Real first/last image encoder: reproducible pair now qualified

[C102 original](ts58_c102_20261210.json) ran the source-pinned native image wrapper, same two 800×448 images and original video VAE checkpoint, two times per image. The previous [C96](ts58_c96_20261210.json) had differed at 58 first-image and 51 last-image FP32 words on repeat. C102 reduced each signed limb pair in K-chunks of at most 256, with a fixed cross-chunk FP32 sum. The original activation/weight cancellation, range and small negative controls passed. The four encodes each executed 272 real conv calls across 34 sites, checked 102 complete receptive-field samples, and agreed with independent samples to within **1.90735e-6** absolute (same maximum on each encode). The two output tensors were distinct from each other, and each of the **33,600 FP32 words per image** repeated with zero changes. All **279 traced boundaries per encode** (including conv/RNG/sampling/normalization) matched their respective repeat. Genuine in-process pair digest: `8e23bca8258e78a3c1788f0e6bf1514f699b6d0f3e18594691caf326f7ecff9f`. No rows were exported or passed to a sampler in this standalone experiment.

Audited seconds per image: first **104.634/104.905**, last **104.513/104.670**. The full diagnostic used 107,244 limb-pair contractions split into 2,568,588 wide products. This is a correctness baseline, **not a speedup** over the numerically rejected C96 variant. Peak reservation 2,438,987,776 bytes. One readback SSH timed out; a read-only retry independently confirmed the original C102 receipt/gate `ff512403e20b00502f657f1993d8aeaa5202cb31709fa7c0c7026adf80ef38b9` / `0be54298f8f9879a599313882c5fcb92d222783a77a40272651802411a658aa1`. No model work was replayed.

## What is still needed for a real request

The [original native C31 request](native_serve_progress_20261210.json#L21-L35) used a red-fox prompt and seed 20261210; the [conditioning fixture](conditioning.py#L28) uses a seascape prompt. Reusing the PNG bytes does not make these the same request. A valid join must bind the actual incoming prompt/seed/images, observe the native noise, both sigma tables and the actual role clocks entering the model, and feed the matching text and anchor tensors without substituting C51 synthetic activations. A scheduler-setup call alone has no effective NFE. The isolated 4090 baseline still needs the corresponding independent trace and actual retrieved audio/video bytes. No scale-out before that single-worker comparison.

## Optimization attempts that did not qualify

- **[C105 fused tail build rejected](ts58_c105_build_rejection_20261210.json)**. The target compiler rejected the generated FP32 subtraction operands at `h_sub(d,scores[g,:,:],w)` with “src0 and dst tensor should be the same step”. There was a real attempt and an original compiler log; the builder exited before writing a worker receipt. Read-only reconciliation found no object in the private cache and no surviving job. No fused kernel ran, no numerical comparison, no speed ratio, and no C107 enrollment. C100's passing dense implementation is unaffected. A distinct successor must fix the operand layout, then pass the same two independent references and all-word/poison controls.
- **[C106 native FP32 audio checks rejected](ts58_c106_20261210.json)**. All 13 pinned audio assets verified, but the first ungrouped native Conv1d activation witness raised a runtime error that named Conv2D and warned about asynchronous reporting. None of 16 controls passed. Treat later scalar readbacks after that error as **not isolated diagnoses of numerical narrowing**. No decoder weights were loaded, no PCM was produced, no audio decode timing or quality comparison. Math modes restored. Gate SHA `8daf5c3a3786a60e4ed22f99ee1f5ee94881867e6d68d46fbec10feb88ae407d`.
- C103 (video decoder beyond the first site) was not submitted in the remaining time. No video tile, generated clip or worker service performance measured this round. ts-133 remained offline on the round's live arbiter probe, and no isolated 4090 worker was used. The accepted TP service and shared software were untouched. All four private job scopes were checked empty, no NPU process remained, and the lease was released (zero leases).
