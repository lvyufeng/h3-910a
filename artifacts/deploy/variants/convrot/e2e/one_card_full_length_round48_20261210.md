# Single 910A: full-length attention error versus range; decoder split probability

Device: ts-58 physical 0; original ConvRot INT8 `e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a`. Experiments ran sequentially in private processes. ts-133 was offline on a fresh arbiter probe, so no isolated 4090 observation or baseline comparison. The TP service, shared SDK and model weights were not changed.

## DiT: the old bound was loose; the mathematical error is real

[C92 original](ts58_c92_20261210.json) replayed all preceding 45 layers on the same target-length synthetic C51 input and original weights (52 actual INT8 projection launches per completed layer). On the same input to block index 45, the old global test `128·max|Q_scaled|·max|K_live|` was **75,777**. Independently bounding each head across channels gave **1,372.520** even with the FP32 rounding allowance. All 56 heads passed the original 16,384 cap; only 57,344 bytes of extrema were examined on the target host. This is a bound, not a measured maximum dot product.

With the guard now satisfied, that layer's original C79 raw attention genuinely ran. Of the 3,328 sampled components checked against the full 12,990-key reference, **two exceeded the unchanged component tolerance**, even though no value was nonfinite and row-relative RMSE peaked at only 0.03432%. Maximum absolute error over the sample was 0.0427475. The output was not returned to the model. Thus 45 **completed** layers and one rejected attention call, not 46 completed layers. Zero full forwards, heads or sampler NFEs were obtained; the 232.94 s attempt includes setup and audits, not a denoising-step benchmark. Neither the C97 warm full-forward experiment nor its C99 cache comparison became eligible. A distinct [C100 candidate](c100_tail_precision.py) retains the exact prefix and computes **all** of the final five layers' attention outputs with two probability limbs; it does not patch individual sampled values. Its controller refused admission before contacting the host when the lease no longer covered the full run plus safety margin.

## Decoder: the previously failing first site now passes

[C95 original](ts58_c95_20261210.json). Used a fixed synthetic latent through the **original decoder prefix**, then compared the same genuine Q/K/V of shape `[1,1797,32,64]`; not an end-to-end video. C77's old raw implementation again exceeded the `2^-9` absolute limit (0.0050201). The new path keeps all valid keys, splits each exponential into two scaled Half terms, and forms wide PV products in chunks of at most 256 keys with a fixed cross-chunk sum. It did not use a cached output or compile a new kernel.

- On the synthetic but Half-reachable device witness, one-term P had absolute error **0.00227847**. Two terms reached the nearest-Half result on the problematic component (error 0.00002017).
- On the actual decoder input, clean, clean duplicate, changed padding, and restored runs **each passed both independent FP32 references** (768 components, worst absolute error 0.0017910 versus 0.001953125). All **3,680,256 live Half output words** and **57,504 live FP32 log-normalizer words** matched across the four runs. Their guarded attention calls took 1.0230 / 1.0058 / 1.0421 / 1.0030 s; validation and data layout scopes differ from bare TIK timings. The diagnostic stopped before the first output was returned to the subsequent decoder block. No completed decode or quality/clip-rate claim.

## Decoder speed: larger query tiles, same accuracy contract

[C101 original](ts58_c101_20261210.json) compared a 1,024-query tile and chunk-major packing against the qualified C95 256-query tile. On real Q/K/V from the same decoder prefix, the candidate made 64 QK and 512 PV Cube calls rather than 256 and 2,048, respectively; each query still attended to all 1,797 valid keys. The two references, 768 sampled components, and full O/LSE word repeat and padding checks passed before timing. Peak reservation was 423,624,704 bytes. No new device object was built.

| Trial | C95 before | C101 | C95 restored | Ratio of mean flanks to C101 |
|---|---:|---:|---:|---:|
| 1 | 0.9901 s | 0.2770 s | 0.9855 s | 3.566× |
| 2 | 0.9926 s | 0.2787 s | 1.0508 s | 3.666× |
| 3 | 1.0907 s | 0.3062 s | 1.0943 s | 3.568× |

The **median paired speedup was 3.57×**; the median candidate wall was **0.2787 s**. Both paths include conversion from source layout, Q scaling, guards, attention arithmetic, returning the original contiguous Half layout and synchronization. Independent scoring is outside both timers. This is the first video-decoder attention on this fixture, not the whole decoder, DiT, or clip. Future layers require their own numerical admission; no result was passed to later decoder layers in this test.

## Encoder: real keyframe pair remains held

[C96 original](ts58_c96_20261210.json). The pinned two source images were encoded twice each at 800×448. The original Conv3d cancellation witness again narrowed to zero. The replacement produced exact activation and weight cancellations of `2^-12`, a wide result of 131,072 and a small negative `-2^-32`. All four real encodes completed, 34 distinct convolution sites and 272 invocations per encode. Three complete receptive-field samples per site (102 per encode) met the independent device FP32 checks; the largest recorded absolute error was `5.73e-6` or less. The corrected encodes took approximately 28.3 s per image and reserved at most 2,434,793,472 bytes. However, on repeat **58/33,600 FP32 words of the first image and 51/33,600 of the last image differed**. The worker restored runtime modes and did not publish either anchor to the sampler. The differences are not proof of a particular kernel or RNG cause. No NFE or final AV was produced.

**Next checks and release.** C100 needs a fresh lease with its full budget to run all five corrected tail layers twice. [C102](c102_deterministic_pair.py) is source-only: it splits convolution K into at most 256 terms per partial and traces each original input/output, posterior sampling, and normalization; only identical complete anchor rows may be published. The separate [4090 schedule observer](c98_sampler_trace.md) has offline fixtures but no captured isolated CUDA schedule. Do not infer effective NFE from the requested step count. On-host closeout showed no private worker processes, no NPU processes and 0 MiB HBM use on device 0. The original C101 receipt/gate hashes were read back, C100's staging directory was confirmed absent, and the fleet arbiter confirmed release with no outstanding leases.
