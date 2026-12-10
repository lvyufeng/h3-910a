# Round 54 — matched A/B/A of the host weight-pack cache on one 910A

**Keep the cache as a private single-worker diagnostic. It is not a service result and not a 4090 comparison.** Eight complete 50-layer forwards ran on ts-58 physical 0 with the same 20,970,379,616-byte ConvRot INT8 checkpoint, the same fixed C113 full-shape input and the same 45 C79 + 5 C109 attention routing. Only the host-side policy for reading and packing the 40 streamed layers changed between legs. All eight walks returned bit-identical video/audio heads, live and all-row residual digests and range-certificate traces.

[Original C118 bytes](ts58_c118_20261210.json) · [independent offline checks](test_round54_cache_receipt.py) · [preregistration](https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7590473291) · [runner source](c118_fused_pack_cache.py).

## Measured effect

| Leg (order) | Complete checked forward (s) | Host read+pack (s) | Host RSS peak (GiB) |
|---|---:|---:|---:|
| warm-up, uncached | 136.091 | 32.202 | 2.76 |
| baseline 1, uncached | 133.337 | 30.126 | 2.76 |
| baseline 2, uncached | 133.501 | 29.908 | 2.78 |
| prime, cold cache fill | 176.841 | 0.053 | 16.92 |
| hot 1, cache hit | 112.764 | 0.052 | 16.99 |
| hot 2, cache hit | 111.944 | 0.053 | 16.99 |
| restored 1, uncached | 133.229 | 29.956 | 16.99 |
| restored 2, uncached | 134.106 | 29.914 | 16.99 |

Median uncached baseline **133.419 s**, median hot **112.354 s**, median restored **133.668 s**. The hot median is **21.064 s (15.79 %) below baseline** and **21.313 s (15.95 %) below restored**; both hot samples are below every one of the five uncached controls, and the warm-up and prime legs are excluded. The first cold fill cost **43.422 s** above the faster uncached median, so three further hot forwards are needed to recover it. Whole attempt: 1,163.509 s.

The saving is host time only. A hot walk still copied 15,414,067,200 packed bytes into a fresh writable buffer and transferred **15,494,369,280 bytes** to the device, exactly the uncached amount; the copy plus transfer took 10.984 s and 10.919 s. Device peak reserved memory was 8,935,964,672 B and peak allocated 7,438,104,576 B in every leg. The cost is host memory: about **14.2 GiB** of extra resident payload per worker, measured 2.76 GiB → 16.99 GiB process RSS. The cache was closed and released before the restored legs; host headroom before and after was 783.9 GB against a 32 GiB reserve.

## What this does and does not establish

- Identical: 2,600 real INT8 launches, 45 C79 + 5 C109 attention calls, 40 streamed-layer refills, per-walk H2D bytes, all output digests, all range certificates.
- It does establish that on this fixed input a full single-card forward is about **101 s of device work plus about 30 s of avoidable host packing**, and that the packing can be removed for 11 s of copy/transfer plus 14.2 GiB of host RAM.
- It does **not** establish a per-request latency, P95, clips/hour, quality result or any ratio to the RTX 4090. The input is the synthetic C113 fixture, not a real prompt. `per_request_P95_available` is false in the original receipt, and no clip, audio or mux was produced.
- The saving has not been measured on real successive request states. Whether the 21 s carries over to a genuine 50-step request is the next question, not a conclusion here.

The live `ts-133` probe timed out again, so there is still no isolated single-worker 4090 number to compare against. Original receipt SHA `e9d7ed9a5980eb105043d051788fcf7cd406ab7009b3d916b14c02682795a354`; process math modes restored, card 0 idle at exit, lease released and fleet lease count zero.
