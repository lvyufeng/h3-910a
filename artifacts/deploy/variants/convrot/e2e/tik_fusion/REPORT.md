# Fused CK activation TIK kernel: v2 report

Status: **v2 source, vectorised pack, probe fix and tests are ready; the v2
kernels have NOT been compiled or run on ts-58 yet.**  The v1 device results
(lead's run) are summarised below; this revision fixes the probe bug that hid
the three 12992 shapes and replaces the scalar byte gather that dominated the
M=1024 timings.  Everything is still confined to
`artifacts/deploy/variants/convrot/e2e/tik_fusion/`.

## 0. What v1 measured on ts-58 (lead's receipt)

* All 9 v1 kernels built and registered (bridge `libfa910a.so` sha
  `bd50d700...`, registered 9).
* **Bit-exactness held on the six shapes that were compared:**
  `64x{5376,7168,14336}` and `1024x{5376,7168,14336}` all reported
  `exact=true`, `q_byte_mismatches=0`, `scale_word_mismatches=0`,
  `c160_baseline_match=true`.  So the FP32 rotation, absmax/scale, RNE,
  explicit `vdiv`, clamp and `vconv('round')` chain reproduced the current
  path exactly where it ran.
* The three `12992xK` shapes were **not compared**: `probe_activation_tik.py:373`
  raised `ValueError: bad operand torch.Size([1024, 5376]) ...` in
  `candidate_call`.  Cause: `_validate_operands` required
  `storage_offset() == 0`; a row slice `x[1024:2048]` of the larger input is
  contiguous and 32-byte aligned but has a nonzero storage offset.  The raw
  launch uses `data_ptr()`, which already includes the offset, and production
  `ResidentProjection` passes exactly such slices.  **Probe bug, not a kernel
  mismatch.**
* Timing (median per call, one 1024-row tile):

  | shape | baseline activation_math | v1 candidate | speedup |
  |---|---|---|---|
  | 1024x5376 | 3.756 ms | 3.413 ms | 1.10x |
  | 1024x7168 | 4.750 ms | 4.565 ms | 1.04x |
  | 1024x14336 | 10.107 ms | 8.957 ms | 1.13x |
  | 64x5376 | 3.566 ms | 0.699 ms | 5.10x |
  | 64x7168 | 3.358 ms | 0.887 ms | 3.79x |
  | 64x14336 | 3.354 ms | 1.611 ms | 2.08x |

  The baseline is nearly flat in M (host/launch-bound), while v1 scaled with
  rows per core.  A two-parameter model fits all six points within ~40 us:
  `T ~= 150 us + 12.7 ns * rows_per_core * K`.  At M=1024, 24 blocks and 128
  packets mean the busiest cores run 6 packets = 48 rows, so the variable term
  is ~3.28 ms (K=5376) and ~8.74 ms (K=14336) of the measured ~3.41/8.96 ms.
  The K scalar byte moves per row are the dominant part of that 12.7 ns/word.

## 1. What v2 changes

### 1.1 Vectorised low-byte pack (replaces the K scalar moves/row)

For each chunk after `vconv('round')` produces `int32` values in
`[-128,127]` in `a` (`ints`):

1. `vadd` int32 with a broadcast `128` -> values in `[0,255]`;
2. low-level `vconv` `int32 -> uint8` (one repeat = 64 elements:
   8 source blocks -> 2 destination blocks; same stride pattern as the proven
   `f32->f16` cast); because the values are in `[0,255]`, truncating and
   saturating narrowing give the same byte, so the hardware's saturation
   choice does not matter;
3. flip bit 7 of every byte so the two's-complement byte is the original
   signed value: on `uint16` words, `(w | 0x8080) - (w & 0x8080)` equals
   `w ^ 0x8080` (proved for all 65,536 words in the CPU test); this uses only
   `vor`, `vand`, `vsub` on uint16, all of which are in the 910A vector ISA
   (`vor`/`vand` are already exercised in production and in
   `diagnostics/round105/float_row_bits105.py`).

The old scalar loop (`q[kk] = byte[4*kk]`) remains as an explicit fallback.
All new operations are on PIPE_V in source order, so they share the same
in-order pipeline and need no cross-pipe synchronisation; the existing
PIPE_V -> MTE3 sync around the packed `data_move` is unchanged.

The kernel name is bumped to `h3_ck_actpack_v2_m{M}_k{K}_r8_b{blocks}` so the
v1 objects in the staged root cannot be reused.  UB grows by 512 bytes (two
64-word int32 constants), still below 180 KiB explicit: 157,472 / 119,840 /
148,512 bytes for K=5376/7168/14336.

`pack_mode_for(plat)` records the platform query's preference (`Intrinsic_vconv`
`s322u8` plus `vand`/`vor`/`vsub` for `uint16`), but `build_activation_tik.py`
always **attempts** the vector pack first because the query can be
conservative.  If the compiler rejects the emitted source, the build driver
records the error and retries with the scalar emitter.  The build record and
`build_report.json` carry `pack_mode` (`vec`/`scalar`), `pack_preferred`, and
`pack_failed_attempts`, so a compiler rejection is preserved in the receipt
rather than silently hidden.

### 1.2 Probe fixes and production-matched tail

* `_validate_operands` no longer requires `storage_offset() == 0`; it still
  checks dtype, shape, contiguity, 32-byte alignment and non-overlap.
* `tiles_for(m)` mirrors `block_projections.ResidentProjection`: a shape no
  larger than one tile runs at its own height; for M=12992 the plan is
  **13 x 1024-row blocks** and the last block is the 704 live rows
  **zero-padded to 1024** with `torch.nn.functional.pad`, exactly as
  production does.  All 1024 rows (including the padded rows) are compared
  byte/word-exact.
* `zero_tail_checks[K]` now records the padded block's `start`, `live_rows=704`,
  `pad_rows=320`, `full_pad_exact`, `live_rows_exact`, padded-row zero/floor
  checks (old `pad_rows_704_1024_*` key names are kept as aliases), plus a
  best-effort unpadded 704-row baseline comparison
  (`unpadded_tail_matches_*`).  The production gate is the padded block and
  the padded-row checks; the unpadded comparison is diagnostic.
* Logical-shape `q`/`scale` digests cover live rows only; `packed` digests
  cover all 13 blocks including the padded rows that the GEMM consumes.
  `tiles` keeps the v1 `[start, rows]` shape and a new `tile_plan` carries the
  live/pad split.
* `REQUIRED_TILE_M` is now `(64, 1024)`; the separate M=704 kernel is no
  longer needed because the production tail runs on the M=1024 kernel.  Six
  kernels per run instead of nine.  The live 704-row tail is still verified
  against an unpadded baseline call.

### 1.3 Contract/ABI

The five-GM-buffer ABI, kernel symbol/parameter order, FP32 rotation plan,
absmax/scale/RNE/`vdiv`/clamp/`vconv('round')` chain, DMA burst shapes and
`blocks = min(24, M//8)` are unchanged from v1.  The pinned C02/C160 behaviour
is therefore unchanged; only the int32-to-int8 byte path is new.

## 2. Verified offline (CPU only)

`python3 -m unittest -q test_activation_tik` on the worktree host (stdlib only):
**12 tests, OK, ~6.2 s**.

Carried over from v1: chunked plan vs scalar CK rotation word-exact for all
three K; full chain; C02 pinned digests (`q=471c...`, scale `1078...`,
packed `90d4...`, zero row `0x0da24260`); BF16 RNE ties; UB/chunk arithmetic;
target rejection.

New for v2:

* **Vector pack bit formula:** for every `v in [-128,127]`,
  `w = (v+128)&0xff` then `((w|0x80)-(w&0x80))&0xff == v&0xff`; and for every
  one of the 65,536 16-bit words, `((w|0x8080)-(w&0x8080))&0xffff == w^0x8080`.
* **Structural trace (all probe shapes):** default/vector build has 8 `vconv`
  calls (the extra one is the narrowing, checked to have repeat `chunk//64`
  and strides `(1,1,2,8)`), 7 `vand`, 1 `vor`, 1 extra `vsub`; 5 `for_range`
  loops (the scalar chunk loop is gone); explicit UB equals
  `explicit_ub_bytes(k)` (including the two new constants).
* **Scalar fallback trace:** `pack_mode='scalar'` restores the 6th loop, 7
  `vconv`, 6 `vand`, 0 `vor`, and 512 fewer UB bytes.
* **Pack-mode selection:** a fake platform that reports `s322u8` unsupported
  selects `scalar` when the caller does not force a mode; the build driver
  still tries `vec` first and records a simulated compiler rejection before
  building the scalar fallback (`test_build_fallback_records_compiler_rejection`).
* **Probe helpers:** `tiles_for(12992)` is 12 full tiles plus
  `(12288, 704, 1024, 320)`; `tiles_for(64)`/`(1024)` are unpadded; required
  shapes are `(64,1024) x K`; C160 maps still cover all nine logical shapes.

The original v1 structural tests were also run against the real device by the
lead's v1 run (the v1 kernel built and produced bit-exact output on six
shapes), which independently validates the ABI/DMA/rotation plan and the
`vconv('round')`/RNE/`vdiv` chain the v2 pack builds on.

## 3. ISA / flush-to-zero / narrowing review (v2 additions)

* `vadd` int32 +128 and `vconv s322u8`: integer ops, no FP flags.  The bias
  makes the result range `[0,255]`, so whether the narrowing instruction
  saturates or truncates is irrelevant; no rounding mode is involved.
* `vor`/`vand`/`vsub` uint16: integer bitwise/subtract ops.  As shown above,
  `(w|M)-(w&M) = w^M` and the subtrahend never exceeds the minuend, so it is
  independent of whether the subtraction is wrapping or saturating.
* The FP32 chain before the int32 conversion is unchanged from v1, which was
  bit-exact on the six shapes that ran.
* Still not certified without the v2 run: that the compiler accepts
  `vconv s322u8` and the three uint16 ops (fallback covers a compiler
  rejection), and that the narrowing/flip behave as specified on hardware.
  The full nine-shape probe will show any mismatch per row and per coordinate.

## 4. Expected v2 performance (prediction, not measured)

The v1 model attributes ~12.7 ns per row-word to the scalar-gather version.
Removing the K scalar moves should leave the vector rotation/quantisation
work, estimated at roughly 1-2 ns per row-word (the H4 plan does ~20 FP32
vector ops per element across 64 lanes plus transposes and the RNE chain).
With the measured ~150 us fixed term:

| shape | v1 baseline | v1 candidate | v2 prediction (rough) | implied speedup |
|---|---|---|---|---|
| 1024x5376 | 3.756 ms | 3.413 ms | ~0.4-0.9 ms | ~4-9x |
| 1024x7168 | 4.750 ms | 4.565 ms | ~0.5-1.1 ms | ~4-9x |
| 1024x14336 | 10.107 ms | 8.957 ms | ~1.0-2.0 ms | ~5-10x |
| 64x5376 | 3.566 ms | 0.699 ms | ~0.15-0.25 ms | ~14-23x |
| 64x14336 | 3.354 ms | 1.611 ms | ~0.25-0.45 ms | ~7-13x |

These are projections from the v1 model and vector-op counts, not promises.
Two outcomes would invalidate them: (a) `pack_mode` comes back `scalar` (the
platform rejected `s322u8` or a uint16 op), in which case timings should be
close to v1 and the compiler/query reason is in the receipt; (b) the vector
rotation/RNE work is much slower than estimated.  In either case the receipt's
`build.*.pack_mode` and `build.*.pack_failed_attempts` distinguish the cause.

## 5. Exact command on ts-58

Refresh the staged `tik_fusion/` from this commit (the v1 cache is not reused
because the kernel name now contains `_v2`; the same `--root` is fine):

```bash
# optional CPU-only prebuild, no torch/NPU:
/path/to/e2e/tik_fusion/run_probe.sh --build-only \
    --root /home/h3-convrot-i8-c166probe/tik_fusion_out

# bit-exactness + interleaved A/B timing on physical card 0:
/path/to/e2e/tik_fusion/run_probe.sh \
    --root /home/h3-convrot-i8-c166probe/tik_fusion_out --reps 7
```

(That is the same invocation as v1 from the staged e2e root:
`bash tik_fusion/run_probe.sh --root /home/h3-convrot-i8-c166probe/tik_fusion_out --reps 7`.)
The wrapper still sets `ASCEND_RT_VISIBLE_DEVICES=0`, CANN 9.2.0, the pinned
`PYTHONPATH` and `/home/h3-variants-21-cpython-20261130/venv/bin/python -B`.
The receipt is `<root>/activation_tik_receipt.json`; the build report is
`<root>/build_report.json`; v2 objects/disasm are under
`<root>/cache/h3_ck_actpack_v2_m*/`.

The v1 receipt in `evidence/activation_tik_receipt_20261230.json` recorded
~3.0-3.3 s per kernel, so the six v2 kernels should build in roughly 20 s
(only the first run; later runs reuse the v2 cache).

All nine logical shapes are now expected to be compared; exit code 0 only when
all nine are exact and all three padded-tail checks pass.  `build.*.pack_mode`
reports `vec` or `scalar` per kernel; `build.*.pack_preferred` is the platform
query's view; `build.*.pack_failed_attempts` is empty on a clean vector build
or contains the compiler rejection if the scalar fallback was used.

## 6. Artifact paths

| path | purpose |
|---|---|
| `activation_tik.py` | v2 emitter: vector pack + scalar fallback, `pack_mode_for`, `kernel_name` |
| `build_activation_tik.py` | compile driver with vector-then-scalar build attempts and `pack_info.json` sidecar |
| `probe_activation_tik.py` | fixed validation, production 13x1024 padded tiling, nine-shape compare + timing |
| `run_probe.sh` | one-command wrapper (unchanged) |
| `test_activation_tik.py` | 12 stdlib-only CPU tests |
| `REPORT.md` | this document |

## 7. Not verified / failed attempts (v2)

* **v2 has not been compiled or run.**  The worktree host still has no TIK
  (`import tbe` fails), and the card is held by the lead.  The v2 emitter's
  new instructions are therefore not yet compiler-validated; the build
  fallback exists precisely for a compiler rejection.
* **v1 failure already recorded:** the three 12992 shapes failed in the probe
  (`_validate_operands` storage_offset check), now fixed; not a kernel
  mismatch.  The v1 scalar pack was the performance bottleneck, now replaced.
* **Open hardware questions for the v2 run:** acceptance and exact semantics of
  `vconv s322u8`; acceptance of `vor`/`vand`/`vsub` on uint16 with the given
  strides; compiler temporary allocation against the 180 KiB explicit UB
  budget; and, as always, the `vconv('round')`/`vdiv`/FTZ behaviour of the
  unchanged FP32 chain (v1 already matched on six shapes, so the main new risk
  is the narrowing/flip).
