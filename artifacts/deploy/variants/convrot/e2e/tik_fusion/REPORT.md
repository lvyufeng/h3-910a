# Fused CK activation TIK kernel: phase-1 report

Status: **source + build script + probe prepared; nothing compiled or run on ts-58 in
this phase** (the lead owns device time). New files only, all under
`artifacts/deploy/variants/convrot/e2e/tik_fusion/`.

## 1. What the kernel does

`activation_tik.py::emit_kernel(tik, plat, m, k)` emits one TIK kernel that replaces
`activation_lane._activation_math(torch, x)` **and** the following
`q.view(M, K//32, 32).transpose(0, 1).contiguous()` packing step for a dense FP32 tile
`[M, K]`. It produces the five-GM-buffer ABI from `fused_activation_contract.md`:

| slot | name | dtype / shape | notes |
|---|---|---|---|
| 0 | `act_input_gm` | FP32 `[M, K]` | read only |
| 1 | `act_aux0_gm` | INT8 `[32]` | unused placeholder |
| 2 | `act_aux1_gm` | INT8 `[32]` | unused placeholder |
| 3 | `act_packed_gm` | INT8 `[K//32, M, 32]` | byte `((k//32)*M+m)*32+(k%32)` |
| 4 | `act_scales_gm` | FP32 `[M]` | **unrounded** row scale bits |

Per row, in order:

1. rotate in 256-wide groups with the CK H4 stages `1,4,16,64`: `uint16` bit-lane
   16x16 transposes (`vnchwconv`), explicit FP32 `vadd`/`vsub` for the four
   left-associated CK expressions, one `vmuls 0.5` per stage (no FMA, no
   reassociation, no FP16/BF16 arithmetic);
2. `vabs`/`vmax` over the rotated row as positive IEEE words, clamp `0x7f7f0000`,
   multiply by FP32 `1/127`, floor `0x0da24260`; store the raw scale word;
3. BF16 RN-even via the finite integer bit formula of
   `../tik_qkv_epilogue.py::_round_bf16` on numerator, denominator and quotient;
4. explicit FP32 `vdiv` on the BF16-rounded operands, clamp to `[-128,127]`
   (commutes with the final RNE at the integral endpoints), `vconv('round')`,
   scalar low-byte gather, and one packed DMA per row (`burst_len=1`,
   `dst_stride=M-1` in 32-byte units).

**Shape admission:** `K in {5376, 7168, 14336}` (all multiples of 256) and any
`M > 0` with `M % 8 == 0`. Each core owns whole 8-row packets (so the 32-byte
scale DMA never straddles a packet). `blocks = min(24, M//8)`; `M=64 -> 8`
blocks, `M=704/1024 -> 24` blocks.

**Why the UB layout changed from the carry-in emitter.** The carry-in
`../tik_activation_fused.py` held three full-row FP32 temporaries plus full-K
tables: ~135 KiB at K=5376, ~180 KiB at K=7168, **~359 KiB at K=14336** (over
the 192 KiB 910A UB). This emitter keeps the rotated row once (`4*K` bytes) and
uses a fixed chunk of whole 256-groups for the H4/quantisation working set. The
chunk is the largest divisor of `K/256` such that the explicit UB stays under
180 KiB:

| K | groups/chunk | chunk | chunks/row | explicit UB/core | UB headroom vs 192 KiB |
|---|---|---|---|---|---|
| 5376 | 21 | 5376 | 1 | 156,960 B | 39,648 B |
| 7168 | 14 | 3584 | 2 | 119,328 B | 77,280 B |
| 14336 | 14 | 3584 | 4 | 148,000 B | 48,608 B |

The per-256-group instruction plan is identical to the carry-in emitter; only the
loop structure/offset arithmetic is new. `chunk_groups_for()` and
`explicit_ub_bytes()` expose the numbers above; the structural test checks the
declared UB sum equals them exactly.

## 2. Contract points verified offline

`python3 -m unittest -v test_activation_tik` on the worktree host (stdlib only):
**9 tests, OK, ~6.7 s**.

* **Rotation plan, words exact:** the interpreter in `test_activation_tik.py`
  drives the emitter's actual `_transpose`/`_h4` functions chunk by chunk and
  compares every FP32 word against an independent scalar implementation of the
  CK H4 (`f32` rounding after every op) for K = 5376, 7168, 14336. Inputs include
  `±2^24`, `±1`, `-0.0`, `+0.0`, a value at the last feature, and random
  exponents. All words match.
* **Full chain:** chunked plan + absmax/scale/RNE/div/round matches the scalar
  reference on all three K values.
* **C02 pinned fixture:** the chunked plan reproduces the frozen digests:
  * `activation_i8 = 471c4237…7f0f38`
  * `activation_row_scale = 1078e15f…a5bb`
  * packed `[K/32,16,32] = 90d455fa…59e17`
  * zero row -> 5376 zero bytes and scale word `0x0da24260`.
* **RNE bit formula:** crafted BF16 tie cases (`0x3F807FFF`, `0x3F808000`,
  `0x3F808001`, `0x3F818000`, negatives, `±0`, subnormal ties) match ties-to-even.
* **Emitter structure (all nine probe kernels, M=64/704/1024 x K):**
  * GM tensors in exact contract order/names/shapes/dtypes;
  * explicit UB sum equals the table above and is ≤ 180 KiB;
  * `vnchwconv` x12 (2 transposes x 6 calls), `vdiv` x1, `vconv` x7
    (3 RNE x 2 + final round), `vand` x6;
  * x DMA `nburst=1, burst=chunk/8`; packed DMA `nburst=chunk/32, burst=1,
    dst_stride=M-1`; scale DMA `1 x 32 B`;
  * chunk loops run `0..n_chunks-1`; `vdiv` repeat is `chunk/64`.
* **Probe helpers:** metadata gate accepts the expected 5-parameter ABI and
  rejects wrong `blockDim`/`kernelName`/`sha256`/parameter count; tile lists for
  M=64/1024/12992 and the C160 baseline digest map cover the nine shapes.

## 3. ISA and flush-to-zero review

### What the emitted source asks the compiler for

| source construct | role | rounding/flush sensitivity |
|---|---|---|
| `vnchwconv` on uint16 views | bit-lane 16x16 transpose; moves FP32 bits without converting | none (integer bit movement) |
| `vadd(16, ...)` / `vsub(16, ...)` | CK H4 expressions, left-associated, separate ops | FP32 add/sub; FTZ/DAZ if the vector unit flushes subnormals |
| `vmuls(..., 0.5, ...)` | one scale per H4 stage | exact exponent shift except subnormal/zero underflow (FTZ) |
| `vmuls(..., 1.0, ...)` | copy chunk to/from the stored rotated row | exact for finite; preserves `-0.0` in IEEE (FTZ-neutral) |
| `vabs` + `vmax` | absmax over positive IEEE words | `-0.0` needs sign clearing; `vmax` on subnormals is FTZ-sensitive (max is order-independent on finite values) |
| `vmuls(..., 1/127, ...)` | scale multiply on one scalar lane | FP32 multiply, FTZ-sensitive only near the floor |
| `vand`/`vconv` in `_round_bf16` | BF16 RN-even integer bit formula | integer, exact; 0/65536 -> 0/1 conversion is exact |
| `vdiv` | BF16-rounded numerator / BF16-rounded denominator | hardware FP32 division rounding is **not** certified by this phase |
| `vmin`/`vmax` with 127/-128 | clamp before final conversion | exact |
| `vconv('round', f32 -> s32)` | final ties-to-even integer conversion | hardware mode is **not** certified by this phase |
| scalar `q[k] = byte[4*k]` | low signed byte extraction | exact |

No FMA, no reassociation, no FP16 arithmetic, no reciprocal estimate, and no
implicit graph quantizer appear in the emitted source. The final clamp is applied
to the FP32 quotient before `vconv('round')`; at `±128`/`127` this commutes with
rounding to nearest-even, as in the carry-in emitter.

### What simply cannot be certified without the device

1. **FTZ/DAZ** of `vadd`/`vsub`/`vmul`/`vdiv`/`vabs`/`vmax` on the 910A vector
   unit. The current path runs on the same AI Core, but through different eager
   kernels; identical flush behaviour is expected, not assumed. The probe
   localises any difference.
2. **`vconv('round')` tie direction** and **`vdiv` rounding**. The source uses
   explicit `vdiv` and round-mode conversion; whether the 910A implements both
   as IEEE RN-even is the central hardware question.
3. **`vabs` on `-0.0`**: expected to clear the sign bit; the probe includes an
   all-`-0.0` row, so a sign-preserving implementation would show up as a huge
   absmax/scale error on row 1.

### Numbers for the witnesses already in the probe input

The probe reuses C160's input generator so the baseline digests can be
cross-checked against `c160_activation_bitwise_ab_20261228.json` (diagnostic,
not a gate). Rows 0..7 of each shape (tile 0 only for `M=12992`) are:

| row | content | what it probes |
|---|---|---|
| 0 | `+0.0` | zero row -> all-zero q, floor scale |
| 1 | `-0.0` | `vabs` sign clearing |
| 2 | `+1e-38` | subnormal input (FTZ/DAZ) |
| 3 | `-1e-38` | subnormal input (FTZ/DAZ) |
| 4 | `bf16max * 0.5` | absmax clamp path |
| 5 | `linspace(-1,1,K)` | general spread |
| 6 | `0x3F808000` | BF16 RN-even tie |
| 7 | `-0x3F808000` | negative BF16 RN-even tie |

Per shape that is `2K` subnormal input words (rows 2,3) and `2K` BF16-tie words
(rows 6,7); across the nine shapes, `6 * (5376+7168+14336) = 161,280` subnormal
words and `161,280` tie words. The probe records `mismatch_by_row` (first 16 bad
rows) and `first_q_mismatches`/`first_scale_mismatches` (first 8 coordinates),
so an FTZ or tie discrepancy is immediately attributable to a row class.

Limits of that coverage, stated plainly:

* The C160 generator does not deliberately construct a final quotient that is
  exactly an integer half (e.g. ratio `127.5` before rounding). Ties-to-even of
  `vconv('round')` would therefore only be certified on whatever the random and
  edge rows happen to hit. The offline test proves the RNE *bit formula* used
  for BF16, not the hardware `vconv` mode. A dedicated adversarial shape can be
  added if the lead wants that witness before adoption.
* The probe's `zero_tail_checks` covers the production padding path: 704 real
  rows + 320 exact FP32 zero rows, run through the `M=1024` kernel and compared
  against the baseline, with an explicit check that the padded rows give q=0 and
  scale word `0x0da24260`.

## 4. Expected saving (estimates only — not measured)

Quoted from C149 (`ts58_c149_20261210.json`), per block:
`activation_math_s = 0.421858 s` (qkv 0.130188, out 0.074650, fc1 0.059008,
fc2 0.158012) and `input_transpose_s = 0.012385 s`; the projection total is
0.703159 s of a ~2.03 s block. C160's isolated 1024-row baseline medians on
ts-58 were **3.942 ms** (K=5376), **4.729 ms** (K=7168), **10.185 ms** (K=14336).

The fused kernel replaces ~112 eager kernels and ~589E bytes of HBM traffic per
call with one launch and ~5E bytes (read x, write packed q and scales). The
break-even targets against C160's baseline are therefore 3.94 / 4.73 / 10.19 ms
per 1024-row tile. If the kernel lands in the **0.5–2 ms/tile** range the
addressable 0.434 s/block drops to roughly **0.05–0.2 s/block**, i.e. an
estimated **0.25–0.35 s/block saving** (12–17% of the 2.03 s block) including
the removed input transpose. That is a projection, not a promise: the scalar
byte-extraction loop (`K` scalar moves per row; ~229k per core per 1024x5376
tile at 24 cores) is the main performance unknown and could push the tile above
the break-even point. C160 already showed that fewer bytes alone does not mean
faster on this card; the point of the probe is to measure it.

## 5. Exact command to run on ts-58

Stage the e2e sources (`activation_lane.py`, `activation910a.py`) and this
`tik_fusion/` directory into a private root, then from that private root:

```bash
# CPU-only prebuild (no torch, no NPU; can be done before the card slot):
/path/to/e2e/tik_fusion/run_probe.sh --build-only \
    --root /home/<private>/tik_fusion_out

# Bit-exactness + A/B timing on physical card 0:
/path/to/e2e/tik_fusion/run_probe.sh \
    --root /home/<private>/tik_fusion_out --reps 7
```

`run_probe.sh` exports `ASCEND_RT_VISIBLE_DEVICES=0` (override with
`H3_ACT_TIK_DEVICE`), sources `/usr/local/Ascend/cann-9.2.0/set_env.sh`, sets
`PYTHONPATH=/home/h3-variants-437-copied-runtime/{omni,site,compiler,fa}:/usr/local/Ascend/cann-9.2.0/python/site-packages`,
and runs `/home/h3-variants-21-cpython-20261130/venv/bin/python -B`.

Equivalent explicit form if you prefer not to use the wrapper:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export PYTHONPATH=/home/h3-variants-437-copied-runtime/omni:/home/h3-variants-437-copied-runtime/site:/usr/local/Ascend/cann-9.2.0/python/site-packages:/home/h3-variants-437-copied-runtime/compiler:/home/h3-variants-437-copied-runtime/fa
/home/h3-variants-21-cpython-20261130/venv/bin/python -B \
    /path/to/e2e/tik_fusion/probe_activation_tik.py \
    --root /home/<private>/tik_fusion_out --reps 7
```

The probe refuses to run unless exactly one `Ascend910A` is visible, HF32 is
off, JIT compile is off and autocast is off. It exits 0 only when all nine
shapes are byte/word exact and the padded-tail checks pass. The receipt path is
printed on stderr and written to `<root>/activation_tik_receipt.json`.

Useful options: `--skip-build` (require cached objects), `--rebuild`,
`--no-timing`, `--no-disasm`, `--e2e-dir DIR`, `--json PATH`, `--warmup N`.

## 6. Artifact paths

| path | purpose |
|---|---|
| `activation_tik.py` | fused TIK emitter (K=5376/7168/14336, any M%8==0) |
| `build_activation_tik.py` | ts-58 compile driver; `.o`/`.json`/disasm under `<root>/cache/<name>/`, report `<root>/build_report.json` |
| `probe_activation_tik.py` | nine-shape bit-compare + interleaved A/B timing + JSON receipt |
| `run_probe.sh` | one-command wrapper with the pinned environment |
| `test_activation_tik.py` | stdlib-only arithmetic/structural tests (9 tests) |
| `REPORT.md` | this document |

Outputs created on ts-58: `<root>/cache/<name>/{<name>.o,<name>.json,disasm.txt}`,
`<root>/build_report.json`, `<root>/activation_tik_receipt.json`.

## 7. What was not verified in this phase / failed attempts

* **No TIK compile was possible on the worktree host.** The host has no CANN/TIK
  (`import tbe` fails) and this phase explicitly forbids touching the device.
  Attempt: `python3 build_activation_tik.py --out /tmp/tikfusion_work/out --m 16
  --k 5376 --no-disasm` -> `ModuleNotFoundError: No module named 'tbe'`. No
  object, metadata, disassembly, or ISA histogram exists yet; those are produced
  by the first `--build-only`/probe run on ts-58.
* **Not verified without the device:** TIK acceptance of the emitted source
  (including vector-op destinations at TIK-loop-variable offsets, `vabs`
  support, and the 5-parameter metadata schema), actual UB allocation with
  compiler temporaries, `vconv('round')` RNE, `vdiv` rounding, FTZ/DAZ, bridge
  registration/launch, all device numerics and all timings.
* **Build-time expectation:** one kernel body is comparable in size to the
  carry-in emitter; K=7168 and K=14336 have 2 and 4 chunk-loop iterations in the
  source (the chunk loop is a TIK loop, not unrolled), so the nine-kernel build
  is expected to be minutes, not seconds. `--build-only` caches objects so the
  timed probe run does not pay compile time.
