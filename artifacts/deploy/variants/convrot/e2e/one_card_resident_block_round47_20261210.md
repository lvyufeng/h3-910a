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

## Short stack and conditioning

- [C85: two complete short-stack walks](ts58_c85_20261210.json). Passed the independently enclosed 1,001-key diagnostic on all **50 layers, twice**. Each pass made 200 original INT8 launches and transferred 15,494,369,280 bytes for 40 streamed layers. The two device FP32 references crossed their old mutual comparison threshold five and six times, respectively (two sites at zero-based layer 32 in each pass). Across all surveyed rows, each reference was within 0.991% of the allowed component error budget from the rigorous interval; all three comparisons of the candidate passed without increasing tolerance. Masked-tail poisoning left all words unchanged; the rerun matched the complete BF16 result. Per-pass times **70.348/61.280 s** are **audited short fixtures**, including validation—not timings of a full-length model step. Of these, 23.866 s total were spent on independent sampled-row checks (645,379,200 bytes of target-local validation traffic across both walks). No host arithmetic fed model outputs.
- [C87: repeat rejected](ts58_c87_20261210.json). Joining the verified genuine Qwen hidden to the C84 projection and the two C78 attention sites reached a full first refinement in 13.612 s including weight reads and audits. The second pass reproduced the full condition projection exactly. The very next projection—block-0 Q/K/V—returned a different output **on identical input bytes**, before the first attention. No verified conditioning result was handed downstream. The C87 attempt took 235.795 s including the encoder; the process math modes were restored. The original single-matrix condition fix alone is insufficient.
