# Single 910A: holding attention scores in FP32

## Scope and controls

The target is one physical Ascend910A device 0 on ts-58 and the same ConvRot INT8 `.safetensors` payload (`e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a`). No new scheduler or AV throughput measurement is implied by a component test. All target executions use separate private worker processes in sequence under `#30:e2e20261210c76`, without a production service change, weight relay, or shared SDK modification. The fleet arbiter reported ts-133 OFFLINE (SSH connection timed out) on an informational live probe: no CUDA lease, job, or isolated throughput measurement was taken. The old eight-worker result is not a substitute.

## What explains the remaining fast-kernel errors?

[C76: original evidence](ts58_c76_20261210.json) reproduced C75's clean / poisoned / clean-repeat outputs for the original and reciprocal-corrected objects before testing explanations. The latter remained **10/2,304** components beyond the original tolerance; the original kernel had 1,031. The independent fixed-tree FP32 reference repeated exactly at all 18 preselected head/query combinations, using all 12,990 valid keys each. The largest difference from a second, conventional FP32 reduction was 3.34e-6. No outputs of these rejected kernels went downstream.

| Arithmetic hypothesis, evaluated on the same real block-0 projection inputs | Components over tolerance | Overlap with the 10 measured failures | FP16 words identical to the corrected raw kernel |
|---|---:|---:|---:|
| FP32 until final FP16 cast | 0 | 0 | 1,775 / 2,304 |
| Round QK scores to FP16 before subtracting the row maximum | 10 | 10 | 2,193 / 2,304 |
| Online 224-key tiles with FP16 scores, centering and exponential | 10 | 10 | 2,280 / 2,304 |

The third hypothesis reproduced the actual values at **all ten failing coordinates bit-for-bit**, across heads 0/1 and query positions 0/111. That is strong evidence to keep the cube score wide until after centering, not an observation of undocumented internal hardware instructions. Neither error gates nor model inputs were changed to fit a result.

## Decoder and token refiner

- **[C77, actual video decoder first attention](ts58_c77_20261210.json): reject the original D64 path for real data.** The full CANN environment digest was verified against live bytes rather than the historical malformed 62-character assertion. All six synthetic cases passed on each of two scratch allocations. The 18 original video VAE source/artifact objects were verified, original weights loaded, and only the first decoder prefix ran on a fixed synthetic 7-token latent. It produced actual post-rotary Q/K/V `[1,1797,32,64]`. Comparing 12 real query/head rows over all 1,797 keys, the output max absolute error **0.0050216** exceeded **0.001953125**, despite max row relative RMSE of 0.0549%. The first clean leg stopped the audit: no poison/restore output under this real fixture, no subsequent layer, audio or decoded video. The private pin was restored.
- **[C78, two real token-refiner attention sites](ts58_c78_20261210.json): both sampled checks pass, integrated refiner still held.** The true Qwen hidden state reproduced the original 734×5120 words. On its own actual Q/K/V from each refiner layer the wide candidate passed both independent full-734-key references: **0/1,664 violations** at each layer. Clean/clean-repeat/poison produced identical full live FP16 words per layer. Each call took roughly 1.0 s including its coefficient guards. The first complete refiner pass reached its output but the subsequent check found that the *input condition projection*, before either attention, differed from the historical C67 digest. No second complete pass ran and no integrated conditioning approval was issued. A fresh numerical validation of that projection is required; replacing the expected checksum is not validation.
