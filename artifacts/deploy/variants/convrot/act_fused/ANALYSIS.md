# ConvRot activation lane: cost model, fusion plan, and admission plan

Scope: read-only analysis + proposal. No device work, no lease, no weight
access, no change to existing files. All measured numbers below are quoted
from the lead/`ts58_c149_20261210.json`; everything else is marked as an
estimate. Deliverables in this directory:

- `fused_activation.py` — bit-faithful torch-chain rewrite (drop-in candidate).
- `test_bitwise_pure_python.py` — CPU-only bit proof (run, 951,575 words pass).
- `probe_npu_bitwise_ab.py` — single-card bitwise + A/B timing probe (source only, NOT run).
- `ANALYSIS.md` — this document.

## 0. Measured baseline (quoted, not re-measured)

Per block, four INT8 projections, 13 launches each (M=1024 tile, 12 full + 1
live tail 704, padded to 1024), total 52 activation calls:

| key | K | activation_math_s | word_store_s | input_transpose_s | projection total_s |
|---|---|---|---|---|---|
| qkv | 5376 | 0.130188 | 0.043799 | 0.003353 | 0.222178 |
| out | 7168 | 0.074650 | 0.009601 | 0.002824 | 0.104565 |
| fc1 | 5376 | 0.059008 | 0.059622 | 0.002363 | 0.182431 |
| fc2 | 14336 | 0.158012 | 0.009545 | 0.003845 | 0.193985 |
| total | | **0.421858** | **0.122567** | **0.012385** | **0.703159** |

Other projection steps quoted: kernel_launch_sync 0.082472, dequant 0.028538,
output_transpose 0.026392, concat 0.008946. Block ≈ 2.03 s.

Note the same-shape spread: qkv (K=5376) 10.0 ms/call vs fc1 (K=5376)
4.54 ms/call — 2.2x at identical math and shape. So per-call timings carry
large run/allocation/cache noise and only same-run interleaved A/B is
decidable.

## 1. Per-operator cost of `_activation_math`

Let E = M·K = 1024·K elements per call (input FP32, 4 B/elem). Byte figures are
read+write traffic of the eager kernels, excluding view/reshape (free).

### 1.1 `_rotate(x)` — 4 stages, stride 1,4,16,64 (60 kernels, 276E bytes)

Each stage on x [M,K], N = M·K/(4s), s = stride:
1. `reshape(-1,4,s).transpose(0,1).contiguous()` -> [4,N,s]: 1 copy, 8E B.
2. `a,b,c,d` slices (E/4 each), `ab=a+b` (1 elemwise on E/4), then 10 more
   add/sub leaves: `(ab+c)-d`, `(ab-c)+d`, `((a-b)+c)+d`, `((b-a)+c)+d`
   — 11 ops × 3·(E/4)·4 = 33E B, 11 kernels, association left-to-right.
3. `torch.stack(4 leaves)` -> [4,N,s]: 8E B, 1 kernel.
4. `*0.5` on E: 12E B, 1 kernel.
5. `.transpose(0,1).contiguous()` -> [N,4,s]: 8E B, 1 kernel.
Stage total 69E B / 15 kernels; four stages 276E B / 60 kernels. Live
temporaries at peak: lanes (E) + 4 leaves (E) + stack (E) ≈ 3E = 66 MB at
K=5376, 172 MB at K=14336.

### 1.2 abs / amax / scale — 3 kernels, 16E bytes

`abs` 12E; `amax(dim=1)` reads E (4E) and writes M; both clamps are M-sized.
Note clamp literal `0x1.fep+127` = BF16 max (0x7f7f0000).

### 1.3 `_bf16_rne` — 3 calls; 14 kernels and 130E bytes each

Per call (`_parts` + `_bf16_rne`):
`bits view`(0) · `bits-bits` 12E · hi slice-copy 6E · zero slice-copy 6E ·
`stack(hi,zero)` 8E · `to(float32)` 8E · `*0.5` 12E · `floor` 8E ·
`(half-floor)` 12E · `*2.0` 12E · `to(int32)` 8E · `bits+0x7fff` 12E ·
`add_(odd)` 12E · result hi slice-copy 6E · final `stack(zero,high)` 8E
= 130E B.

Called on `rotated` (E), on `scales` (M; ~0.02% traffic but 14 kernels), and
on `ratio` (E): two full-size calls = 260E B / 28 kernels, i.e. 44% of total
activation traffic and 25% of kernels.

### 1.4 div and final int conversion — 6 kernels, 37E bytes

`ratio = bf16(rotated)/bf16(scales).reshape(-1,1)` 8E (explicit vdiv);
`round` 8E; `clamp` 8E; `to(int32)` 8E; then
`integers.contiguous().view(int8).reshape(-1,4)[:,0].contiguous()` is a
non-unit-stride gather: read 4E bytes, write E (5E), then reshape view.

### 1.5 Total and why 0.422 s/block is so expensive

Per call: **~112 eager kernels and ~589E bytes of HBM traffic** (vs the
irreducible 5E for read-x + write-q + scales: ~118x amplification).

| K | E (M=1024) | traffic/call | measured s/call |
|---|---|---|---|
| 5376 | 5.505M | 3.24 GB | 4.5–10.0 ms (fc1/qkv) |
| 7168 | 7.340M | 4.32 GB | 5.74 ms |
| 14336 | 14.68M | 8.65 GB | 12.15 ms |

Across 52 calls: total elements 429.5M, traffic ≈ 253 GB, kernels ≈ 5,800.
Calibration checks: 253 GB / 0.422 s ≈ 600 GB/s including launch overhead;
at ~20 µs per launch, 5,800 launches ≈ 0.12 s, leaving ~0.30 s for traffic →
~840 GB/s effective elementwise bandwidth. Independent cross-check from
word_store: 122E × 811M output elements = 99 GB in 0.123 s ≈ 800 GB/s. So
**effective elementwise bandwidth ≈ 0.8 TB/s and launch cost ≈ 20 µs/kernel**
predict 4.9–7.6 ms/call at K=5376 against 4.54–10.0 ms measured. The cost is
structural: (a) three BF16 RNE calls that each round-trip full-size tensors
through memory 14 times, (b) rotate materializing two layout copies per stage
plus a 4-way stack, (c) the byte-lane `_parts` representation rebuilding FP32
from two int16 halves with strided gathers, (d) ~112 launches per tile.

## 2. Optimization ranking

### A. No numeric change (same operands, order, rounding)

A1. **Use the 910a int32 bit formula for `_bf16_rne`** (and optionally
word_store): `odd=(w&0x10000).ne(0); rounded=(w+0x7fff+odd)&-0x10000`.
Provably bit-identical on the finite domain (see §3.1; 951,575 words checked;
only NaN payloads/tiny-mantissa Inf differ). 14 → 6 kernels (finite-only,
where-branch dropped as provably identity), 130E → 48E per full call
(76E if `torch.where` retained). Also `_bf16_rne` no longer materializes
int16 lanes + stack. Estimate: 260E → 96E, ~24 fewer kernels; **~0.12–0.15 s/block**.
word_store similarly 122E → ~75E: **~0.03–0.04 s/block**.
Risk: must confirm on device that int32 bitwise/where stays resident (no AICPU
fallback) under the resident loop; 910a was device-validated only at M=16.

A2. **Rotate stage rewrite**: `torch.stack((t0,t1,t2,t3), dim=1)` directly
produces [N,4,s] (same index map as stack+transpose(0,1).contiguous), then
`mul_(0.5)` in place. Removes 4 transpose copies (32E, 4 kernels) and 4
allocations. Estimate **~0.02 s/block**, part of the A total below.

A3. **`integers.to(torch.int8)`** instead of int32 + byte-lane gather: values
are integral in [-128,127] after round+clamp; the low signed byte equals the
int8 value (checked). Saves ~2 kernels / ~12E; **<5 ms/block**.

A4. **Merge the 13 tiles into fewer, larger activation calls**: rows are
independent (rotate groups of 4·stride never cross a 256-group; amax is per
row), so `_activation_math` on [12992,K] equals 13 calls on tiles. Removes
12×112 kernels (~0.10–0.12 s of launch time) and improves occupancy. Blockers:
peak memory ≈ 3–5E bytes (0.84–2.2 GB at K=14336 for the merge; tile-wise
staging currently budgets per-1024 workspace), and it changes
`ResidentProjection` plumbing (per-tile padding/layout, `stations` path,
output slicing). A modest group-of-4 merge (M=4096) captures ~75% of the
launch win at ~1/4 of the workspace. Estimate **0.06–0.10 s/block** if the
interface is opened. No numeric change (bit-identical per row).

Combined A (A1+A2+A3, keeping current 13-call interface): traffic 589E → ~385E
(−35%), kernels 112 → ~80; estimate **0.421 → ~0.27 s** and word_store
0.123 → ~0.08 s: **~−0.19 s/block** (range 0.15–0.22).

### B. Would change numerics (needs user decision per AGENTS.md)

B1. Drop one of the three BF16 roundtrips (e.g. `_bf16_rne(ratio)`) or do the
final `round` directly on `ratio`: up to ~0.08–0.10 s/block, changes q near
inexact binaries.
B2. Replace `vdiv` by reciprocal multiply (`ratio * bf16(127/absmax)`): saves
~8E and the slow vdiv, changes rounding.
B3. Rotate reassociation (two-butterfly FWHT, matrix-multiply H4, FP16/BF16
rotate): changes rounding or violates the no-BF16-roundtrip contract.
B4. Quantize before rotate / fewer stages / LUT: semantic change.
B5. BF16-rounded scales or int16 scales: changes scale contract.
None of B is proposed; all are listed so the ranking is explicit.

### C. Fusion (no numeric change, biggest win)

C1. **TIK fused activation kernel**. Already drafted in the repo at
`e2e/tik_activation_fused.py` (+ `e2e/tik_qkv_epilogue.py`,
`e2e/fused_activation_contract.md`), source-only, never built/measured.
It keeps the whole row in UB: load FP32 row (4E) → 16×16 halfword transposes
and explicit left-associated FP32 H4 add/sub with one ×0.5 → FP32 absmax over
positive uint32 words with BF16-max clamp → scale = clamp(absmax·(1/127),
f32(1e-30)) → `_round_bf16` (same finite RNE bit formula) on numerator,
denominator and quotient → explicit `vdiv` → clamp to integral endpoints →
`vconv('round')` → byte extract → store packed [K/32,M,32] int8 + scales[M].
Traffic drops 589E → ~5E (~118x), 112 kernels → 1 launch per tile. Estimate
**0.421 → 0.05–0.12 s/block** if the scalar byte-extraction loop
(`for k in range(K): q[k].set_as(byte[4*k])`) is not the limiter; that loop
is the main performance unknown. Limitations: emitter admits only
M∈{16,1024}, K=5376 (qkv+fc1 = 0.189 s of activation_math); K=7168/14336 need
rework because the current UB tables (a,b,c full-K FP32 + lo/hi) exceed
192 KiB at K=14336 — feasible by keeping one rotated row (K FP32 = 57 KB) plus
per-256-group scratch, but that is a new emitter + new proof. Also no M=12992.

C2. **TIK fused epilogue** for `word_store` (dequant+row/col scale+BF16 RNE
store in UB; `tik_qkv_epilogue.py` already targets n=21504): 0.123 → ~0.02–0.04 s,
but needs generalization to the other N values and the same build/numeric
admission.

C3. Fold activation into the preceding residual/norm op: out of scope.

## 3. Fusion arithmetic-order argument and bit-equivalence proof

### 3.1 Torch-chain rewrite (`fused_activation.py`)

- `_rotate`: same stage order (1,4,16,64), same operands `a,b,c,d`, same
  left-associated expressions `((ab+c)-d)`, `((ab-c)+d)`, `((a-b)+c)+d`,
  `((b-a)+c)+d`, same single `×0.5` per stage. Only `stack` axis and in-place
  mul change; the index map `out[n,i,j]=leaf_i[n,j]` is identical (verified).
- `_bf16_rne`: lane's `_parts` computes `hi` (unsigned high halfword),
  `half=hi*0.5`, `odd=(half-floor(half))*2 = bit16(w)`,
  `rounded=w+0x7fff+odd`, then takes the high 16 bits. The 910a formula
  computes the same bits directly in int32. Finite-domain equality is checked
  exhaustively over all 65,536 high halfwords × 10 boundary low values and
  300,000 random words: identical; only non-finite words differ (lane rounds
  the NaN payload, 910a preserves it), and the contract admits finite only.
  `finite_only=True` removes `torch.where`, identity on finite values.
- final: after round+clamp the int32 lies in [-128,127]; the low signed byte
  equals `.to(torch.int8)` (checked). `amax`, scale literal, division and
  `clamp(min=1e-30)` unchanged.

Admission still requires the NPU differential test (CPU proof only shows the
algebra); `probe_npu_bitwise_ab.py` does that.

### 3.2 TIK kernel (per `fused_activation_contract.md`)

Exact match requirement: unsigned halfword-plane 16×16 transposes move FP32
bits without converting; vertical H4 at strides 1/4 in transposed orientation
gives original 1/4, then back and repeat 16/64 — matching `_rotate`; separate
FP32 add/sub, never FMA/reassociation; single ×0.5 per stage; `absmax` over
positive IEEE words with clamp `0x7f7f0000` (= `0x1.fep+127`); floor literal
`0x0da24260` (= float32(1e-30)); RNE with `vand 0x10000` parity, `+0x7fff`,
mask; explicit `vdiv` on BF16-rounded operands; clamp to integral endpoints
(commutes with final RNE); `vconv('round')`; low-byte extraction. No
reciprocal estimate, no FMA, no FP16 arithmetic, no graph compiler.

### 3.3 Bit-equivalence test matrix

Shapes: K ∈ {5376, 7168, 14336} × M ∈ {64, 1024, 12992}. 12992 is exercised
as 12 full 1024 tiles + one 704-row live tile exactly as `ResidentProjection`
pads it. Inputs: deterministic finite random + edge rows (zeros, ±0,
subnormals, BF16 half-way ties both signs, near BF16 max, symmetric members,
±127 boundary). Compare `q` as int8 bytes (require `torch.equal`) and `scales`
as int32 bit patterns (require `torch.equal`, catches −0.0). Repeats twice to
exclude nondeterminism. For TIK: also decode packed [K/32,M,32] to [M,K] and
compare against `_activation_math`; check zero-padded rows give q=0 and
floor scale; sentinel-filled outputs; IA trace for no AICPU; verify UB size,
blockDim, 5-pointer ABI and object/meta hashes before launch.

## 4. Risks and blockers

1. TIK build/registration: only a source emitter exists, no object/launcher;
   needs an authorized private target compile (fresh lease/root) and ISA
   review. vdiv rounding, vconv ties-to-even, FTZ, and UB allocation must be
   certified; scalar byte loop may dominate runtime.
2. UB capacity: K=14336 does not fit current full-row emitter; needs
   per-256-group two-pass rework and a new arithmetic-order proof.
3. AICPU/fallback: torch_npu may route int32 bitwise/where or small ops to
   AICPU; must be excluded by trace/A-B, especially for the A1 swap.
4. Numeric-domain edge: the 910A reduction reportedly saturates Inf/NaN
   silently; all transforms assume finite inputs. Keep `check_finite` as an
   untimed gate; `finite_only=True` is valid only behind that gate.
5. Interface: `ResidentProjection.__call__` expects q [M,K] int8 then
   `view(M,K//32,32).transpose(0,1).contiguous()`; TIK emits packed
   [K//32,M,32] directly (would remove input_transpose 0.012 s but changes
   return contract and `stations=True` layout). Tail padding to 1024 zero
   rows and `out[:live]` slicing must be preserved. Merging tiles changes
   peak memory and the `_TenPlusOne` reserve accounting in `layer_staging.py`.
6. `_activation_math` does not assert autocast/JIT off internally (only the
   public entry does); the resident path via `ResidentProjection` calls it
   directly. Any new entry must keep `_runtime_guard` invariants (autocast
   off, jit off, HF32 off) and fence torch stream before raw TIK launch.

## 5. Single-card verification plan (one probe)

1. Run `python3 -B act_fused/test_bitwise_pure_python.py` (done, passes).
2. Under a fresh named lease for one owned card, stage `probe_npu_bitwise_ab.py`
   with the e2e sources in one private 0700 run root; single process, no
   other work on the card. Note: owned pool only; I have not scanned or claimed.
   Avoid the card's CI window; the lead should pick the host through
   `ts_scan`/`ts_claim` in the same window and release right after.
3. Probe step 1: runtime guards (single Ascend910A physical 0, autocast off,
   JIT off, HF32 off, `must_keep_origin_dtype`).
4. Probe step 2: bitwise old-vs-new on the full shape matrix; any mismatch
   exits 1 without timing.
5. Probe step 3: interleaved A/B timing, same input, host submit+sync,
   median/min/max per shape and per 13-tile projection; timing separated from
   D2H/hashes. Only after exactness pass, repeat the same harness with a
   built TIK object for K=5376.
6. Admission: compare same-scope projection timings (activation + transpose +
   GEMM + epilogue + store), report medians/ranges, memory peak, task trace; no
   whole-block claim without re-timing the block; any numeric change is
   restored and escalated.

## 6. Expected benefit tiers (estimates; baseline 2.03 s/block, 2500 blocks)

| tier | what is adopted | block s | saving/block | 2500 blocks | projection 0.703 s → |
|---|---|---|---|---|---|
| Optimistic | TIK activation (all K) + TIK epilogue | 1.53 | 0.50 s (24.6%) | 5075→3825 s (84.6→63.8 min) | ~0.20 s |
| Realistic | A (torch rewrite) first, then TIK K=5376 + generalize | 1.70 | 0.33 s (16.3%) | 5075→4250 s (70.8 min) | ~0.37 s |
| Pessimistic | only A accepted; TIK blocked | 1.85 | 0.18 s (8.9%) | 5075→4625 s (77.1 min) | ~0.52 s |

(2500 blocks = 2500 × 2.03 = 5075 s = 84.6 min; projection-only 2500 × 0.703
= 1757.5 s = 29.3 min. All values in this section are projections, not
measurements.)
