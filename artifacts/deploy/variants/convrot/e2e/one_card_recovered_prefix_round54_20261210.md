# Round 54 — original second update recovered on one 910A

**Keep the two-step real-request diagnostic; do not promote it to a generation or service result.** The native R437 branch now produced two distinct, complete original video/audio velocity pairs and consumed both in order. Two updates in one request are not two completed clips, two timing samples, or the effective NFE of a full generation. No terminal AV has been retrieved. The unchanged paired single-worker acceptance still requires matched actual schedules, quality and at least 40 measured qualified deliveries per side.

[Original C121 bytes](ts58_c121_20261210.json) · [independent offline checks](test_round54_prefix_receipt.py) · [original negative C119](ts58_c119_20261210.json) · [preregistration](https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7592384358) · [on-device result](https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-7593937999).

## What was actually repaired

Seascape request `868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1`, seed 20261210, 800×448 / 107 frames @ 24 fps, same two original images, 734 text rows and 700 fixed image anchors. Same 20,970,379,616-byte ConvRot INT8 checkpoint, SHA `e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a`. Actual first step/targets and next step's first 37 residuals reproduced C119. On the same zero-based block 37 input (`3f7d63ecbe4c755aac03da3aad4fc207ae3001cf6abb4fcea05eca2605ff30b4`), the previously rejected C79 was separately evaluated and quarantined. **Both** independent all-key references rejected exactly **head 47, query 1790, channel 77** (all zero-based; the first video-target row in this request). They used `0.002 + 0.005 × |reference|` for each component. The maximum absolute error over all sampled words had a different coordinate and was not used to identify the failure.

| Same coordinate | FP32 reference | C79 output / signed error | C109 output / signed error | Original tolerance |
|---|---:|---:|---:|---:|
| Fixed tree | −0.018532753 | −0.020904541 / −0.002371788 | −0.018524170 / +0.000008583 | 0.002092664 |
| Independent vector | −0.018511739 | −0.020904541 / −0.002392802 | −0.018524170 / −0.000012431 | 0.002092559 |

Blocks 37–49 consumed the C109 signed dual-limb probability kernel, not the negative control. At each, the fresh conservative QK range check, both all-key output references (3,328 components each), and sampled log-normalizers passed. Replacing only the two padded K/V rows produced identical whole O and LSE hashes at all 13 sites. This is not an all-component FP32 comparison or a CUDA quality decision. There were 2,600 actual INT8 launches per model evaluation, 5,200 total. On evaluation 1 there were 37 consumed C79 calls, 13 consumed C109 calls, one extra rejected C79 control and 13 extra C109 mask checks. Streamed H2D on that evaluation was 15,494,369,280 bytes; the separately materialized 10 resident layers are not included in that count. Maximum reserved HBM reported for each evaluation was 9,351,200,768 bytes; this is not a service peak including both VAEs.

## Native second update

Returned velocity SHA-256: video `6965356006825b3b12225f9cc6bdbe08ef42b36005d968c264f2f33116cb3059`, audio `4bc04017f07e700bf472dba1186f3a27563970737169b5fd1fe5aa002949180a`. Actual coefficients `sigma_current − sigma_next` were 0.00176239013671875 for video and 0.00694197416305542 for audio. The signed FP32 delta for every target component was checked: 1,075,193 / 1,075,200 video and 11,392 / 11,392 audio components changed; maximum absolute difference from the separate signed calculation was 4.76837158203125e−7 in each modality. Updated targets were repacked into the real native branch, with video SHA `c0d5f3ce88f5b406197fd85bb02d4462c7bb90dc1a1acb1c2cc3eb367ec982e0`, audio SHA `e6f40453a3dfab1c8f4f14ccbbab39e6c5899b630b266acc959848f570f39b6c` and subsequent model role times 0.003460228443145752, 0.013698697090148926, float32(0.999). No third evaluation was run in C121.

| C121 instrumented phase | s |
|---|---:|
| Original conditioning, including producer audits | 635.839 |
| First full model evaluation incl. dense tail / audits | 371.044 |
| First native update, repack and target digests | 0.074 |
| Second full model evaluation incl. correction / audits | 217.750 |
| Second native update, repack and target digests | 0.075 |
| Whole attempt, including all other setup and cleanup | 1,287.203 |

The two evaluation times are **not an A/B speedup**: inputs, backends and qualification work differ. C121 did not retain the layer store across evaluations and did not reuse image activations between requests. Its original gate SHA is `49dd0a0c13023056621d04796140c4b7f7faf0e66d713b8c7272bccf0cc93cd1`; original receipt SHA `dab4b857c3ab4b51d42bf10ad5a92441b1c9c2ceb62fcbe7086127bed19ea44b`. Card 0 reported no compute processes and 0 MiB HBM after exit, no private C121 PID remained, and the lease was released. Live `ts-133` probe timed out; historic eight-worker 4090 rates remain excluded. Production TP stayed unchanged.
