# Fused CK activation TIK kernel: v3 report

Status: **v3 compiled and ran on ts-58 card 0. All nine logical shapes are
bit-exact and all three padded-tail checks pass. M=1024 candidate medians are
0.836 / 1.141 / 2.107 ms for K=5376/7168/14336, i.e. 4.43x / 4.13x / 4.78x
faster than the baseline and well below the break-even 3.94 / 4.73 / 10.19 ms.**
Receipt: `evidence/activation_tik_receipt_20261230_v3.json` (schema
`h3.act_tik.probe/v3`, `exit_code=0`, `all_exact=true`).

## 1. Short history

* **v1** (commit `7e506c4`): all 9 kernels built; bit-exact on the six shapes
  that were compared (64xK and 1024xK; q/scale mismatches 0, C160 digest match).
  The three 12992xK shapes were hidden by a probe bug (`_validate_operands`
  rejected row-slice views with a nonzero storage offset), not by a kernel
  mismatch.  M=1024 timings were only 1.04-1.13x better than baseline because
  the low-byte extraction was a K-iteration scalar loop (~12.7 ns per row-word
  from the fitted timing model).
* **v2** (commit `28f08dc`/`0619dcd`): tried to vectorise the pack with
  `vconv s322u8` plus a uint16 `(w|0x8080)-(w&0x8080)` flip, and fixed the
  multi-tile probe.  **It did not build**: Ascend910A rejects
  `int32 -> uint8` with `round_mode 'none'` at TIK emission time:
  `Error: current chip: Ascend910 AiCore doesn't support src int32 dst uint8
  round_mode 'none' for Instruction vconv`.  The verification also showed
  `vsub uint16` is unsupported on this chip.  The fallback did not trigger
  because TIK's validation helper raises `SystemExit` (not `Exception`), so the
  `except Exception` around the build attempt missed it.
* **v3** (this revision): uses only `vconv` forms that query supported on
  Ascend910A/dav-c100 (below), fixes the fallback to catch `BaseException`
  and preserve the printed error text, and runs the complete nine-shape probe.

## 2. What Ascend910A actually supports for `vconv`

Queried on ts-58 with the same environment as the probe:
`plat.set_current_compile_soc_info('Ascend910A')` then
`plat.intrinsic_check_support('Intrinsic_vconv', dtype_str)` for every
`src2dst`/round-mode combination.  The supported list is:

```
f322f16 f322f16o
f322s32r f322s32a f322s32f f322s32c f322s32z
f162f32
f162s32r f162s32a f162s32f f162s32c f162s32z
f162s8 f162s8a f162s8f f162s8c f162s8z
f162u8 f162u8a f162u8f f162u8c f162u8z
s322f32 s322f16 s82f16 u82f16
```

Not supported (relevant negatives): `s322u8`, `s322s8`, `s322s16`, `s162s8`,
`f322s8`, `f322u8`, `f162s8r` (the explicit RN-even spelling), and the uint16
arithmetic ops `vsub`/`vadd`/`vand`/`vor` (only `vand`/`vor`/`vnot` on uint16
are supported; `vsub` uint16 is not).

Two facts drive the v3 design:

1. The **FP32->S32 RNE** conversion (`f322s32r`) is supported and is the same
   step v1 already used for the exact final rounding.
2. A narrowing `f16 -> s8` exists (`f162s8`), but its explicit RN-even variant
   does not.  That is harmless if the inputs are already exact integers in
   `[-128,127]`: every rounding mode and saturation behaviour give the same
   byte.

`f16 -> s8` processes **128 elements per repeat** (source 8 blocks, dst 4
blocks); the 32-bit-involved conversions process 64 elements per repeat.  The
stride arguments used are:

| conversion | mask / elements per repeat | dst rep blocks | src rep blocks |
|---|---|---|---|
| `f322s32r` | 64 / 64 | 8 | 8 |
| `s322f32` | 64 / 64 | 8 | 8 |
| `f322f16` | 64 / 64 | 4 | 8 |
| `f162s8` | 128 / 128 | 4 | 8 |

A minimal kernel containing exactly these four conversions was emitted and
compiled on ts-58 before changing the emitter (`BUILD_OK`).

## 3. v3 vector pack and fallback

After the existing clamp to `[-128,127]` and `vconv('round', ints, c, ...)`
(`f322s32r`, unchanged), `_vector_pack` does:

```
s32 -> f32 (b)       exact for every int32 in [-128,127]
f32 -> f16 (lo f16)  exact for every integer in [-128,127]
f16 -> s8  (q)       exact for every integer in [-128,127]
```

The three new conversions are exact for the first step's output, so the byte is
identical to the old scalar low-byte gather.  The final narrowing's round mode
is irrelevant, and `f162s8` (no suffix) is used.  There is no scalar per-byte
loop, no bit flip, no extra constant buffer, and no uint16 arithmetic.  Explicit
UB bytes stay at the v1 values: 156,960 / 119,328 / 148,000 for K=5376/7168/14336
(≤ 180 KiB).  Kernel names carry `_v3`; caches from v1/v2 are untouched.

`build_activation_tik.py` now:

* always attempts `vec` first, then `scalar` (the platform query is recorded as
  `pack_preferred` but is not treated as final);
* catches `BaseException` (re-raising `KeyboardInterrupt`) around both emission
  and `BuildCCE`, so TIK's `SystemExit` validation errors degrade to the scalar
  emitter instead of aborting the probe;
* captures both Python stdout/stderr and fds 1/2 for the attempt, recording
  `error` (exception type + text) and `output_tail` (the actual printed
  `Error: current chip ...` line) in `pack_failed_attempts` and the sidecar, so
  the compiler/emission text survives into the receipt.

The fallback is covered by a CPU unit test that raises a real `SystemExit`
after printing an error line, and was also exercised on ts-58 with a tiny
emission: a caught TIK `SystemExit` is followed by a successful build of a new
`tik.Tik` in the same process.

## 4. Results on ts-58 (card 0, `--reps 7`)

Build: six v3 kernels, all `pack_mode=vec`, `pack_preferred=vec`,
`pack_failed_attempts=[]`, 2.8-3.2 s each.  `VCONV.f322f16` and
`VCONV.f162s8` are present in the disassembly (e.g.
`.../h3_ck_actpack_v3_m1024_k5376_r8_b24/disasm.txt`), alongside
`VCONV.f322s32r` and `VCONV.s322f32`.

### 4.1 All nine shapes: bit-exactness

`q_mism` = int8 byte mismatches; `s_mism` = int32 scale-word mismatches;
`c160` = baseline q/scale digests match the independent C160 baseline map.

| shape | exact | q bytes compared | q_mism | scale words | s_mism | c160 |
|---|---:|---:|---:|---:|---:|---:|
| 64x5376 | true | 344,064 | 0 | 64 | 0 | true |
| 64x7168 | true | 458,752 | 0 | 64 | 0 | true |
| 64x14336 | true | 917,504 | 0 | 64 | 0 | true |
| 1024x5376 | true | 5,505,024 | 0 | 1,024 | 0 | true |
| 1024x7168 | true | 7,340,032 | 0 | 1,024 | 0 | true |
| 1024x14336 | true | 14,680,064 | 0 | 1,024 | 0 | true |
| 12992x5376 | true | 71,565,312 | 0 | 13,312 | 0 | true |
| 12992x7168 | true | 95,420,416 | 0 | 13,312 | 0 | true |
| 12992x14336 | true | 190,840,832 | 0 | 13,312 | 0 | true |

For each 12992 shape the probe compared 13 x 1024-row blocks (the last block is
the 704 live rows zero-padded to 1024); all 13,312 rows including the 320
padded rows are covered by the counters and digests.  `input_unchanged` and
`aux_unchanged` are true for every shape; `production_admitted` remains false
(integration decision is the lead's).

### 4.2 Zero-tail checks

For every K, the padded block `(start=12288, live_rows=704, pad_rows=320)` has
`full_pad_exact=true`, `live_rows_exact=true`, `pad_rows_q_all_zero=true`,
`pad_rows_scale_bits_all_floor=true`, and additionally the best-effort
unpadded 704-row call matches both the padded baseline's live rows and the
candidate's live rows (`unpadded_tail_matches_padded_baseline=true`,
`unpadded_tail_matches_candidate_live=true`).

### 4.3 Timings (median per call unless noted; same harness as v1)

| shape | baseline activation_math | v3 candidate (vec) | speedup | break-even |
|---|---:|---:|---:|---:|
| **1024x5376** | **3.703 ms** | **0.836 ms** | **4.43x** | 3.94 ms |
| **1024x7168** | **4.714 ms** | **1.141 ms** | **4.13x** | 4.73 ms |
| **1024x14336** | **10.065 ms** | **2.107 ms** | **4.78x** | 10.19 ms |
| 64x5376 | 3.443 ms | 0.269 ms | 12.81x | - |
| 64x7168 | 3.420 ms | 0.325 ms | 10.54x | - |
| 64x14336 | 3.386 ms | 0.475 ms | 7.13x | - |

For the 12992 shapes the 13-block total median is:

| shape | baseline total | candidate total | speedup |
|---|---:|---:|---:|
| 12992x5376 | 3.667 ms x 13 = 47.67 ms | 10.551 ms | 4.52x |
| 12992x7168 | 4.710 ms x 13 = 61.23 ms | 14.447 ms | 4.24x |
| 12992x14336 | 10.209 ms x 13 = 132.72 ms | 27.130 ms | 4.89x |

The candidate's per-tile M=1024 medians are at or slightly below the 1024xK
entry (0.812 / 1.111 / 2.087 ms), so the 13 x 1024 production tiling cost is
essentially the per-tile median times 13.  The v1 linear model's per-row-word
cost is gone; the remaining candidate time is vector rotation/quantisation plus
the unchanged per-launch fixed cost.

## 5. Verification and artifacts

* CPU tests: 13 tests OK (`python3 -m unittest -q test_activation_tik`),
  covering the v3 structural trace (10 `vconv`, 6 `vand`, 0 `vor`, 64 `vsub`),
  exact conversion chain, pack-mode query, scalar fallback trace, build
  fallback with `SystemExit` and captured error output, probe tiling/padding,
  and C160 maps.
* Build report: `pack_mode=vec` for all six kernels; no failed attempts.
* Receipt: `evidence/activation_tik_receipt_20261230_v3.json`; also on ts-58 at
  `/home/h3-convrot-i8-c166probe/tik_fusion_out/activation_tik_receipt.json`.
  The previous v1 receipt is preserved on ts-58 as
  `activation_tik_receipt_v1.json` and in `evidence/activation_tik_receipt_20261230.json`.
* Source hashes in the receipt match the committed v3 files:
  `activation_tik.py bfc47190...`, `build_activation_tik.py eea2672a...`,
  `probe_activation_tik.py 576236b0...`.

## 6. Not verified / limits

* Only ts-58 card 0 was measured, with the same harness and production-like
  13 x 1024 tiling as v1; no end-to-end projection/GEMM timing was run.
* `production_admitted` is intentionally left false; promoting the candidate is
  the lead's call.
* The timing includes the existing per-tile predecessor fence, output
  allocation and synchronisation, as in v1.  The M=1024 timings are 4.1-4.8x
  below baseline and comfortably below the break-even numbers, but this is a
  single-host measurement without an error-bar study across repeated runs.
* The C160 digests validate the baseline vs candidate q/scale; the C160 baseline
  itself is an independent pinned map, not a re-run of the original C160
  production binary.
