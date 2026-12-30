# C166 elementwise candidate (offline-prepared)

Target: the ELEMENTWISE term inside `long_block._once` (measured C165:
qkv_elem 0.152 s + finish_elem 0.084 s = 0.236 s of a 1.55 s block; 13 spans,
tile 1024, m=12992, live=12990, H=5376, HEADS=56, D=128, F=14336).

No pinned or inherited file is modified.  The candidate is new files under
`elem_fusion/` plus `c166_probe.py`, `c166_probe.sh`, `c166_once.py`, and it is
mounted at runtime by rebinding `long_block._once` (same mechanism as C165's
`_wrap_once`).

## What changed

1. **BF16 RNE (`bf16_rne_expanded`)** replaces the pinned
   `activation_lane._bf16_rne` call used everywhere in `_once`.
   The default is the bitwise-free, shift-free formulation already used by
   `activation_aicore._bf16_rne` on this card (signed int16 high halfword ->
   FP32 parity -> add `0x7fff` -> stack with zero low halfword).
   `activation_lane._bf16_rne` first builds a separate low-halfword `zero`
   tensor, a `bits-bits` subtraction and an `unsigned` stack; the default drops
   those kernels.  The repo records int32 shifts / bitwise-and hitting AI_CPU
   on 910A, so the integer identity `(bits + 0x7fff + ((bits>>16)&1)) &
   -65536` is available but **not** the default; the probe times it and the
   other variants (`aicore_nozero`, `aicore_nocast`, `aicore_remainder`,
   `native_cast`).
2. **`shifted` / `gated`** write each segment directly into one preallocated
   per-tile buffer with `mul(..., out=...)` + `add_` / `add(..., out=...)`
   instead of building a Python list of segment tensors and calling
   `torch.cat`.  This removes the `cat` copy (one full read+write of the tile
   per call, 52 calls per block) and the list/temp churn.  Element-wise order is
   preserved: `shifted` does multiply then add; `gated` computes
   `prod = mod*other` then `v + prod`.
3. **`1. + mod` is precomputed once per block** (`make_one_plus`), instead of
   being recomputed once per segment per tile (18 x H values, ~96k elements).
4. **Bank copies** cast the contiguous `[rows, heads, D]` tile to FP16 before
   the transpose (`v.to(float16).transpose(0,1)` instead of
   `v.transpose(0,1).to(float16)`).  The cast is elementwise so the FP16 words
   are identical; the conversion now reads/writes contiguous memory.
5. **`attention_local` and `swiglu_act`** keep the exact expressions and only
   swap in the new BF16 RNE.  The `torch.exp`, division, `rsqrt`, reductions and
   all multiply/add orders are untouched.

## Bit-exactness

Required: bit-identical outputs to the current path (int32/int16 word compare,
no tolerance).  The probe compares every piece on every one of the 13 spans and
the full qkv/finish elementwise chains, and compares full Q/K/V bank contents.

Offline evidence (no torch, no device):

    python elem_fusion/offline_check.py

checks every 16-bit high halfword x 8 low halfwords plus 200k random 32-bit
patterns.  Result: 724,288 patterns, 0 parity / reference / integer-identity
mismatches.  The default and the experimental integer identity produce the same
expanded FP32 words as both pinned reference formulations.

Device evidence is produced by `c166_probe.py`; any non-zero differing-word
count is reported with counts and makes the probe exit 1.  Experimental
variants (native BF16 cast, integer identity, nozero bank copy) are reported
separately and never selected automatically.

## Expected saving

The probe measures, on the real shapes:

* per-piece A/B medians for the BF16 RNE variants, `rms`, `shifted` (single and
  multi-segment), `rotate`, `gated`, `swiglu`, `attention_local`, `bank_copy`;
* a 13-span **elementwise-only** qkv sequence and finish sequence (no
  projections, no attention kernel), A/B interleaved;
* the `1. + mod` precompute cost.

The receipt extrapolates the measured sequence ratio onto the C165 0.236 s
elementwise term and reports `projected_block_s` / `projected_block_percent_saved`.
The default candidate's safe wins are the `cat` removal, fewer segment
temporaries, the `1. + mod` precompute, and fewer kernels per BF16 RNE call.
The probe also reports `recommendation.fastest_bit_exact_on_patterns`: if
`native_cast` (or `integer_identity`, or `nozero`) is bit-exact on the real
shapes and faster, the driver can be switched with
`c166_once.install(long_block, bf=ops.<variant>)`; the default is intentionally
the conservative, bitwise-free/no-cast formulation.  The probe's numbers, not
these expectations, are what to use.

## How to run (ts-58, physical card 0)

From the worktree root on the device host (or use the absolute path to the
launcher):

    bash artifacts/deploy/variants/convrot/e2e/c166_probe.sh \
        --json c166_probe_receipt.json

`c166_probe.sh` sources `/usr/local/Ascend/cann-9.2.0/set_env.sh`, sets
`ASCEND_RT_VISIBLE_DEVICES=0`, the agreed `PYTHONPATH` (`$PWD`, `$PWD/..`, the
copied runtime and its `omni/site/compiler/fa`), and runs the pinned venv with
`python -B`.  The Python probe itself disables HF32 for matmul/conv and sets
`torch.npu.set_compile_mode(jit_compile=False)` and asserts the device is a
single Ascend910A at physical 0.

Default receipt path is `./c166_probe_receipt.json` in the current directory.
The probe prints the chosen path and a short JSON summary; exit code 0 means all
required bit-exact checks passed, 1 means a mismatch (receipt still written).

If the real segment map is available, pass it as a JSON list of
`[begin,end,time_row,modality]`:

    bash .../c166_probe.sh --segments-json /path/to/segments.json \
        --json c166_probe_receipt.json

The default map covers the real layout (text 734, cond 700, audio 356,
video 11200, pad 2) and deliberately splits cond/audio so multi-segment tiles
are exercised.

## Files

* `elem_fusion/ops.py` - bit-exact primitives and the BF16 RNE variants.
* `elem_fusion/driver.py` - `make_once(long_block, phase=None, bank_mode=...)`
  / `install` / `restore`, the drop-in `_once` replacement.
* `elem_fusion/offline_check.py` - no-torch bit-level check.
* `elem_fusion/__init__.py` - exports.
* `c166_probe.py` / `c166_probe.sh` - standalone device probe and launcher.
* `c166_once.py` - source-only mount helper for a future registered C166 worker
  (not a launcher; never run it as a worker by itself).

## Not verified without the device

* Whether the default AI-Core-friendly RNE is actually faster than the pinned
  `activation_lane._bf16_rne` on this card, and which variant wins.
* Whether the integer-identity / native-cast variants are bit-equal on the
  910A backend (the probe checks this; the default does not depend on them).
* Whether `torch.mul(..., out=view)` / `torch.add(..., out=view)` on NPU views
  behave exactly like the allocating forms (the probe checks bit equality).
* Whether `cast_then_transpose` is faster than `transpose_then_cast` on NPU
  (the probe times it; bit equality is by elementwise cast).
* Any end-to-end block or model timing: this phase does not run `_once`, the
  projections, attention, or the e2e worker chain.  Integrated worker
  registration/admission (new `c166_cases.py` / `c166_guard.py` / admission)
  is intentionally left to the lead's device schedule.
