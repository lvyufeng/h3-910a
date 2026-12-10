# Single 910A: full synchronized block and guarded attention

## Complete resident block, not extrapolated from a kernel

[C86 original device receipt](ts58_c86_20261210.json). The checkpoint is the pinned 20,970,379,616-byte ConvRot INT8 model, device 0 on ts-58, no TP, collectives or off-host model stage. The upstream **synthetic** C51 fixture has the production tensor shape: 12,990 valid rows, two padded rows, 56 heads, head width 128. The Q/K/V are computed by the original block-0 weights. It is not the true conditioned input to a sampled clip.

On one warmed worker, each complete resident block executed 52 real raw INT8 projection launches and one C79 attention. One warm-up took 1.633606 s. The next three completed in **1.624274, 1.625645, 1.625576 s**. Fresh Q/K/V, the full live attention fingerprint, 26 all-key reference rows, and the final live and padded block outputs were verified outside the synchronized clock. No transient weights were refilled, and the warm-up plus all three repeats had identical final block words. Maximum reserved memory in this leg was 8,688,500,736 bytes. The 221 total INT8 calls in the diagnostic comprise an initial 13-tile QKV-only capture plus four complete 52-call block executions; there were 16 FA launches across the entire experiment.

| Portion of the **same** median complete call | Wall time |
|---|---:|
| Scale and validate Q/K/V and bound the score range | 482.275 ms |
| Pack Q/K/V and initialize output buffers | 1.638 ms |
| Native C79 launch and fences | 183.216 ms |
| Unpack output and fence | 0.667 ms |
| Rest of the block, including all projections | 957.780 ms |
| **Complete block** | **1,625.576 ms** |

Separately, the standalone A/B/A attention-wrapper medians on identical immutable Q/K/V were 1.429327 s (rejected C75), **0.666605 s (C79)**, and 1.426080 s (restored C75). C79 used 46.6% of the starting wrapper time, or **2.14×** the wrapper speed, while eliminating the old accuracy failures on these samples. No C75 result entered the model block. There is no old complete-block A/B ratio from this test. The 183 ms raw launch time excludes the dominant domain check and the rest of the layer. No full-clip throughput or 4090 comparison is implied.

## Removing the largest measured wrapper overhead

**[C93: keep the fast guard for private block-0 use](ts58_c93_20261210.json).** Same resident block, 12,990 valid rows, exact same C79 attention object and INT8 projections throughout. Only the input check changed: one private device kernel reads the original and scaled Half Q, all K and V, including both padded keys. It compares magnitude bit patterns directly; only finite valid K participates in the score bound. No cached checks or changes to attention arithmetic. There was one warm-up plus three measurements in each leg, including restoring the original code on the same finite fixture.

| Synchronized warm medians | Original | Fast | Restored original |
|---|---:|---:|---:|
| Complete resident block | 1.638441 s | **1.140510 s** | 1.619964 s |
| Scale + input checks in the corresponding median block | 482.023 ms | **2.513 ms** | 481.553 ms |
| Raw attention kernel in the same median block | 183.178 ms | 183.174 ms | 183.154 ms |
| Attention wrapper, measured separately | 669.886 ms | **188.402 ms** | 672.683 ms |

That is a **30.4% reduction in complete-block time (1.44×)** against the same-run original, or 1.42× against the restored control. The three fast complete calls took 1.157404 / 1.131406 / 1.140510 s. Peak reserved memory was 8,451,522,560 bytes in each of the three block legs. All 12 complete blocks, warm-ups included, matched C86 live and padded output fingerprints; all reconciled counts were 24 attention calls, 637 INT8 calls (13 initial + 12×52) and 25 guard launches. This does not establish a whole-model speedup.

The first private build in [C90](ts58_c90_20261210.json) stopped its comparison on a signaling NaN and obtained no timing. In C93, 15 independently stored physical Half fixtures and the original tensor-view fixture gave 16/16 exact guard verdicts with zero observed injection/scan discrepancies. Four nonfinite-Q probes were incorrectly admitted by the legacy check on **scaled Q** (two signaling-NaN injections, one negative quiet NaN, one infinity). Direct readback in the signaling-NaN case confirmed the original stored `0x7c01` and a finite scaled word. The new guard rejected all four before attention; no invalid example was passed into model arithmetic. For genuine finite block-0 Q/K/V both guards agreed on 1825.4765625.

## Short stack and conditioning

- [C85: two complete short-stack walks](ts58_c85_20261210.json). Passed the independently enclosed 1,001-key diagnostic on all **50 layers, twice**. Each pass made 200 original INT8 launches and transferred 15,494,369,280 bytes for 40 streamed layers. The two device FP32 references crossed their old mutual comparison threshold five and six times, respectively (two sites at zero-based layer 32 in each pass). Across all surveyed rows, each reference was within 0.991% of the allowed component error budget from the rigorous interval; all three comparisons of the candidate passed without increasing tolerance. Masked-tail poisoning left all words unchanged; the rerun matched the complete BF16 result. Per-pass times **70.348/61.280 s** are **audited short fixtures**, including validation—not timings of a full-length model step. Of these, 23.866 s total were spent on independent sampled-row checks (645,379,200 bytes of target-local validation traffic across both walks). No host arithmetic fed model outputs.
- [C87: repeat rejected](ts58_c87_20261210.json). Joining the verified genuine Qwen hidden to the C84 projection and the two C78 attention sites reached a full first refinement in 13.612 s including weight reads and audits. The second pass reproduced the full condition projection exactly. The very next projection—block-0 Q/K/V—returned a different output **on identical input bytes**, before the first attention. No verified conditioning result was handed downstream. The C87 attempt took 235.795 s including the encoder; the process math modes were restored. The original single-matrix condition fix alone is insufficient.
- [C94: joined conditioning repeat now passes](ts58_c94_20261210.json). One genuine 27-vision/50-text-block Qwen execution supplied the same 734 hidden rows to two full refinements. Each refinement verified the condition projection (37 full-K dots), all eight other projections (24 predetermined full-K dots each), and both 734-key attention oracles with clean/duplicate/padded-tail checks on their actual inputs. The two refinements took **15.428 / 15.007 s including weight reads and audits**. All **89,442,304 BF16 words** across the eight projection outputs, and all **3,945,984 final BF16 words**, matched. This is a conditioning component result only: the encoder was not timed as two independent end-to-end requests, nor was the stock CUDA BF16 encoder output matched. First the standalone C91 CLI failed before attempting the model ([original log](ts58_c91_native_20261210.log)); there is no invented C91 receipt. C94 used the identical numerical source and a new entrypoint. Its first SSH connection failed before uploading anything; the directory was verified absent before the one actual execution. No sampling followed.

## Full-length limit

[C89](ts58_c89_20261210.json) admitted the C85 short-stack original and unchanged C79 object, then ran 45 connected blocks at the target length. On blocks 0–44 all 149,760 sampled components met their per-layer tolerance, with 2,340 confirmed native INT8 projection launches. The next block (index 45) completed its QKV preparation but stopped **before** attention because the global bound `128 × max(abs(scaled Q)) × max(abs(live K))` exceeded 16,384. Its actual dot products were not shown to exceed the limit; the rejected global estimate was not recorded numerically. The completed prefix took 132.758 s with checks, not a generation step time. No full return, heads or second walk. [C92](c92_certified_domain.py) is an unexecuted successor that retains 16,384 and the original kernel but bounds each head and channel using the triangle inequality; it must prove the same 45-layer prefix under a new lease.

**Scope and closeout.** The live arbiter reported ts-133 offline (SSH timeout); no isolated 4090 worker ran. Neither qualified clips/hour nor submission-to-retrieved-audiovisual P95 was measured. No production, TP or concurrency setting changed. Original C93/C94 receipt and gate digests were independently read back on ts-58. Device 0 showed zero HBM and no running process; no private worker remained. The lease was released and the arbiter returned zero remaining leases.
