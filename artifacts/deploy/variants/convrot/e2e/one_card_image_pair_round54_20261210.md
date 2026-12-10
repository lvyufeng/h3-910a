# Round 54 — one real encode per keyframe, checked against full C102

**Keep the single-pass image conditioning for the fixed seascape pair. It is not a service result.** On ts-58 physical 0 the same two original PNGs were encoded once each by the original FP32 video VAE. The model was then offloaded and independently reloaded, and the complete original C102 path ran again. Both returned pairs are bit-identical and all 34 corrected convolution sites agree with both full-control legs.

[Original C122 bytes](ts58_c122_20261210.json) · [independent offline checks](test_round54_pair_receipt.py) · [preregistration](https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7593666297) · [runner source](c122_lean_conditioning.py).

## Measured

| Arm (same request, same device) | Whole arm (s) | Real encodes | Per-role encode (s) |
|---|---:|---:|---|
| Single-pass, model cold | 287.670 | 2 | first 98.555, last 97.228 |
| Full C102 after offload and reload | 470.133 | 4 | 100.470 / 101.351 / 103.921 / 106.944 |

The difference is **182.463 s (38.8 %)**. It is the two removed repeated legs, not a faster encode: every one of the six individual encodes took between 97.2 s and 106.9 s. Inside the single-pass arm, weight hashing took 10.144 s, CPU load 42.789 s, device staging 0.042 s, offload 0.107 s and the two audited encodes 195.783 s; the remaining 38.804 s is unseparated setup, witness and audit work. The full C102 control may have benefited from warm OS file pages and warmed kernels, so the measured gap is a conservative floor, not an upper bound. Whole attempt: 782.485 s. The original C102 run took 536.805 s overall.

## Numerical identity

First image rows SHA `515e862ff77e0cb97648355f81e337a67e936f9b267a1c34c018ad13120da550`, last image rows SHA `4abfe3bd9304a11617f6e067bf056865b5c08f07358398c23360156d330c8ef5`, ordered pair SHA `8e23bca8258e78a3c1788f0e6bf1514f699b6d0f3e18594691caf326f7ecff9f`. **0 of 33,600 FP32 words differ** per role against the freshly computed full-control output, and each role matches both of that control's legs. Each role used exactly one corrected encode: 272 real convolution calls over 34 sites, 102 real FP32 samples, 26,808 split-K limb pairs, split-K limit 256, maximum per-site absolute error 1.9073486328125e-6. Peak reserved HBM was 2,478,833,664 B. No instance override, RNG fork or math mode was left changed.

## Scope

This covers only the two keyframe encodes of one fixed request. It does **not** measure text encoding, the refiner, condition-noise augmentation, the DiT, the sampler, audio, mux, a request latency, P95, clips/hour or quality. No tensors were saved or reused between requests; the next request must hash and load the weights again. Any later consumer has to pin this positive receipt and gate independently; this run does not admit it into the production path.

Original receipt SHA `3b446162bf1f0255bebe1bf4527c44e67d3fb81bab1af7f27a2e63653aae2dfd`; original gate SHA `4685e61e4d59e81d16d16862fc83303f1c889d303cc52e65d0abb6d6a27531a2`. No private process remained, card 0 reported no compute process, and the lease was released with fleet lease count zero. The live `ts-133` probe still times out, so no single-worker 4090 comparison exists.
