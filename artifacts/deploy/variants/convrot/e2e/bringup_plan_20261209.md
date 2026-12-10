# MiniMax-H3 FL2VA on 910A: historical bring-up plan (2026-12-09)

**Superseded status, 2026-12-10.** Keep the historical estimates below for provenance only. They are not 4090 parity measurements. The exact deployment DiT is the 20.97 GB ConvRot artifact, not the native 62 GB sharded DiT. No 16 GB process limit has been established. The decode number is for its stated latent/output shape, not a verified 107-frame AV clip. Use the [single-card baseline](single_card_c35_20261210.md), [real block-0 diagnostic](ts58_c39_diagnostic_20261210.json), and [fenced QKV benchmark](ts58_c41_diagnostic_20261210.json) for measured scope. The next acceptance gate is **one physical card against one physical card on matched, complete AV requests**; do not extrapolate a block measurement to claim it.

Decision (user, 2026-12-09): take route **B** — get the encoder -> DiT -> VAE path
running end to end on one 910A card / 8 lanes first, record the measured
performance (currently projected at 0.56x latency, 0.62x throughput of the 4090
eight-lane baseline) and only then invest in kernel optimisation.

## What is already proven on ts-58 (card 0)

| Piece | State |
| --- | --- |
| diffusers MiniMax-H3 classes | import OK with the `_lzma` stub first on PYTHONPATH (torch 2.10.0+cpu, diffusers 0.42.0); transformer model, modular pipeline, scheduler all resolve |
| video VAE decode | warm full clip **10.02 s** through the accepted TBE FA; cold compile 96.3 s once per process |
| DiT element costs | TBE FA 62.2 ms/layer, INT8 GEMM 58.2 ms/layer, vector 109 ms/layer (naive torch epilogues) |
| layer assembly | 237 ms/layer, i.e. clip core 593 s, 0.56x of the 4090 baseline |

## Constraints that shape the runner

- **16 GB per-process limit per card** against a 62 GB transformer and a 63 GB
  text encoder: every large component has to be streamed from host memory, layer
  by layer, exactly like the 4090 recipe's 10-resident/40-streamed split.
- **No SDPA on 910A**: the transformer attention must be routed through the
  accepted TBE FA (same substitution already verified for the VAE), and any
  `NanToNum`/format-cast path needs the same treatment.
- **Weights are already on the host**: `/home/h3-variants-437-fl2va-source/FL2VA`
  holds transformer (13 shards, 62 GB), text_encoder (63 GB), video_vae (10.4 GB),
  audio_vae (578 MB), processor and tokenizer. No relaying or downloading needed.
- **Same inputs as the 4090 reference** are required for a quality comparison:
  the two keyframe PNGs used by the ts-133 benchmark and the fixed request
  (107 frames, 800x448, 50 steps, seed) travel as inputs, never as weights.

## Implementation order

1. **Load and stage on host.** Instantiate the modular pipeline components from
   the local FL2VA directory with `local_files_only=True`, keep them in bf16 on
   CPU, and record per-component byte sizes and load time.
2. **Streaming DiT runner.** One block at a time: copy the block's weights to
   `npu:0`, run its forward with `torch.autocast` equivalent settings, free the
   copy; keep 10 resident blocks hot as the 4090 recipe does. Verify the first
   block's output against a CPU reference for one small token tile before
   running 50 blocks.
3. **Attention substitution.** Patch the transformer attention to the accepted
   TBE FA and confirm one block runs with finite output at production token
   count (11378).
4. **Encoder path.** The 63 GB text encoder streams the same way; time one
   prompt+keyframe encode and check the embeddings match the reference tensor
   (same input, same seed).
5. **Full clip.** 50 steps x 50 blocks, then VAE decode (already measured), then
   audio VAE; write the clip and a JSON receipt with per-stage times.
6. **Quality comparison.** Run the identical request on ts-133 and compare
   encoded PSNR/SSIM plus audio, reporting failures/OOM honestly.

## Exit criteria for this route

- one full A/V clip produced on ts-58 from the shipped FL2VA weights;
- per-stage timings recorded (encoder / DiT / VAE / audio) and total clip time;
- quality comparison against the same request on ts-133 with numbers, not
  impressions;
- known performance gap stated as measured (currently 0.56x), with the kernel
  optimisation backlog carried as the next route.
