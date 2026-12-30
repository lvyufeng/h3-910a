# C166 report: elementwise candidate for `long_block._once` (offline-prepared)

Phase: prepare only; no device was touched.  Target: qkv_elem 0.152 s +
finish_elem 0.084 s = 0.236 s per block (C165 median, 13 spans, tile 1024,
m=12992, live=12990).

## What was implemented

New files only (no pinned/inherited file modified):

* `elem_fusion/ops.py` - bit-exact elementwise primitives.
* `elem_fusion/driver.py` - `make_once` / `install` / `restore`, a drop-in
  replacement for `long_block._once` (same signature, projections, AdaLN
  construction, segment map, gather digests, poison, global-attention call and
  return value).
* `elem_fusion/offline_check.py` - no-torch bit-level check of the BF16 RNE
  formulations.
* `c166_probe.py` / `c166_probe.sh` - standalone device A/B probe and launcher.
* `c166_once.py` - source-only mount helper for a future registered C166
  worker (`c166_once.install(long_block, ...)`); it is not a launcher and does
  not import torch.
* `elem_fusion/README.md` - fuller notes.

The candidate changes:

1. **BF16 RNE**: default `bf16_rne_expanded` is the bitwise-free, shift-free
   formulation already used by `activation_aicore._bf16_rne` on the 910A
   (signed int16 high halfword -> FP32 parity -> add `0x7fff` -> stack with a
   zero low halfword).  It is bit-identical to the pinned
   `activation_lane._bf16_rne` used by `long_block._once`, but avoids the
   separate `bits-bits` zero, low-halfword copy and unsigned stack.  The repo
   records int32 shifts/bitwise-and hitting AI_CPU, so the faster-looking
   integer identity and native BF16 cast are **experimental variants**, not the
   default.  The probe times and bit-checks `aicore_stack`, `aicore_nozero`,
   `aicore_nocast`, `aicore_remainder`, `integer_identity`, `native_cast`.
2. **`shifted` / `gated`**: per-segment multiply/add writes into one
   preallocated tile buffer; no `torch.cat` list of segment tensors.  Operand
   order is preserved (multiply then add; `gated` computes `mod*other` then
   `v + prod`).
3. **AdaLN**: `1. + mod` is precomputed once per block instead of once per
   segment per tile.
4. **Bank copies**: cast the contiguous `[rows, heads, D]` tile to FP16 before
   the transpose; the cast is elementwise so FP16 words are unchanged.
5. **`attention_local` / `swiglu_act`**: same expressions, only the default
   BF16 RNE swapped in.

## Bit-exactness evidence (offline)

```
python elem_fusion/offline_check.py
```

emulates every 16-bit high halfword x 8 low halfwords plus 200k random 32-bit
patterns: 724,288 patterns, 0 parity mismatches, 0 reference-cross mismatches,
0 integer-identity mismatches.  The device probe repeats the comparison in raw
int32/int16 words on every real-shape piece and every one of the 13 spans,
including full Q/K/V banks; any mismatch makes it exit 1 and reports the
differing-word count and max abs.

## Expected saving

The safe default removes the `cat` kernel/traffic from 52 shifted/gated calls
per block, removes segment temporaries, precomputes `1.+mod`, and shaves one
kernel per BF16 RNE call.  The decisive number will be the probe's 13-span
elementwise-only A/B; the receipt extrapolates its ratio onto the C165 0.236 s
elementwise term and reports `projection.projected_block_s` /
`projected_block_percent_saved`.  If an experimental BF16 variant is bit-exact
on the probe and faster, it can be promoted with
`c166_once.install(long_block, bf=elem_fusion.ops.<variant>)` after a full
pipeline check; the default is deliberately conservative.

## Exact command (ts-58, physical card 0)

From the worktree root (or use the absolute path to the launcher):

```
bash artifacts/deploy/variants/convrot/e2e/c166_probe.sh \
    --json c166_probe_receipt.json
```

The launcher sources `/usr/local/Ascend/cann-9.2.0/set_env.sh`, sets
`ASCEND_RT_VISIBLE_DEVICES=0`, the agreed `PYTHONPATH` (`$PWD`, `$PWD/..`, the
copied runtime and its `omni/site/compiler/fa`), and runs the pinned venv with
`python -B`.  The probe itself disables HF32 for matmul/conv and sets
`torch.npu.set_compile_mode(jit_compile=False)`, and asserts a single
Ascend910A at physical 0.  Optional: `--segments-json` with the real segment
map.

## Artifacts written by the probe

* JSON receipt (default `./c166_probe_receipt.json`, or `--json PATH`):
  environment, shapes, segments, source hashes, input digest, per-piece
  bit-exactness, per-span pipeline checks, bank-copy variants, BF16 pattern
  checks, per-piece and 13-span sequence timings, BF16 variant timings,
  projection and recommendation.
* Nothing else; it does not write weights or run the e2e worker chain.

## Not verified without the device

* Which BF16 RNE variant is fastest (and whether native cast/integer identity
  are bit-exact on the 910A backend).
* Bit-exactness/performance of `torch.mul(..., out=view)`/`add(..., out=view)`
  on NPU views (probe checks both).
* Whether `cast_then_transpose` beats `transpose_then_cast` (probe times;
  elementwise cast makes it bit-identical).
* The driver glue (`elem_fusion.driver`) itself was not executed here; the
  probe exercises the same ops module.  A registered C166 worker would need
  the lead's admission/guard registration; `c166_once.py` is the mount point.
* Any end-to-end block/model timing.
