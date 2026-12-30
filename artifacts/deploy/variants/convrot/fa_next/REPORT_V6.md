# FA-next v6 — K/V double-buffer prefetch (prepared, not yet run on device)

## Scope

- Worktree: `/home/lvyufeng/Project/h3-910a/.agents/worktrees/dsh-f6ba9715-28a0`
- Directory: `artifacts/deploy/variants/convrot/fa_next/` (new files only)
- Baseline: pinned fa_next v4 object
  `/home/h3-convrot-i8-e2e20261210c161/fa_cache/fa_next_br128_bc256/fa_next_br128_bc256.o`
  (`fa_next_br128_bc256__kernel0`, sha256
  `89fe2b6bebfe3b25ab3f890d846da3748d2d4d7a5a2a14b9b1f3a0cdf501e8d7`).
  `fa_next_kernel.py`, `build_fa_next.py`, `probe_ab.py` and the committed v4
  object were **not modified**.  The probe may recreate a missing private-root
  copy (copy or rebuild) and verifies the pinned digest.
- Candidate: new source `fa_next_v6_kernel.py`, new build script
  `build_fa_next_v6.py`, new probe `probe_v6.py`; build key
  `fa_next_v6_br128_bc256`, object under
  `<root>/fa_cache/fa_next_v6_br128_bc256/`.
- Device phase has **not** been run: this file records preparation and the
  expected result, not a measurement.

## Operand sources after the capture loss

The C161 `qkv_capture.pt` lived in the private root (not in git) and that root
was deleted during cleanup.  `probe_v6.py` now accepts any of three operand
sources and records the one it used in `receipt["operand_source"]["kind"]`:

| kind | how selected |
|---|---|
| `fresh_capture` | no override and `qkv_capture.pt` exists at the default root |
| `supplied_file` | `--capture-path FILE` (or legacy `--qkv FILE`) |
| `synthetic` | `--synthetic` |

The pinned v4 object is also gone from ts-58.  `probe_v6.py` therefore resolves
it in this order and verifies sha256
`89fe2b6bebfe3b25ab3f890d846da3748d2d4d7a5a2a14b9b1f3a0cdf501e8d7` in every
case: (1) existing `<root>/fa_cache/fa_next_br128_bc256/`, (2) the committed
`build_artifacts/fa_next_br128_bc256.o`, (3) a fresh rebuild through
`build_fa_next.py --key fa_next_br128_bc256 --variant v4 --br 128 --bc 256`
after checking the pinned source and builder digests.  `--force-v4-rebuild`
forces route (3).  The probe creates the private root if it is missing.

### Synthetic distribution

`--synthetic` generates deterministic FP16 operands of the real shape
`[1, 56, 12992, 128]` with `live = 12990`; KV rows `12990:12992` are zeroed
padding.  Q and K use a zero-mean Gaussian with a per-head lognormal scale
`exp(N(0, 0.163^2))`, then are globally rescaled so that the synthetic block
matches the surviving captured-block audit (C140 readback `walk-0.json` layer
0, whose output live/all-rows hashes are the same as the C161 capture
receipt):

- `max|Q * 1/sqrt(128)| = 1.087890625`
- `max|K[:live]| = 13.1875`

The 0.163 head-scale sigma was calibrated offline so the CPU reference
attention LSE over the 26 pinned anchors matches the captured anchor LSE mean
(14.39585).  In the local CPU check (torch 2.9.1) with the default seed 161
the synthetic anchor LSE is mean 14.39584, std 2.162 (captured 2.081), min
11.267 / max 18.051 (captured 11.667 / 19.630); the device receipt always
records the actually realized statistics.  V was not part of the Q/K domain
audit, so no captured V
extrema exist; V is generated as a standard normal and rescaled so the same
26-anchor CPU reference has O RMS `1.2939234884664081`, the captured anchor
O RMS from `reports/ab_report_v4.json`.  This yields `V_live_max` about 25.
All targets and observed values are written to the receipt.

The synthetic operands preserve the real shape, dtype, live/padding layout and
the captured block's global Q/K extrema and anchor LSE/O magnitude.  They do
*not* reproduce the exact per-token/per-channel values.  Timing is expected to
be data-independent because the instruction stream and copies are shape-driven,
and the Bc=192 tail tile and static last-two-column mask are exercised by every
run because they depend on N/live/Br/Bc, not on values.  The only value-dependent
risk is a rare numeric edge case (for example FP16 subnormal/overflow behaviour)
that changes a vector instruction's result; the poison test and the 26-anchor
statistics are the guards used here.  A bit-identity pass on synthetic operands
does not substitute for a pass on the original unseen capture values.

## What changed

The v4 arithmetic is copied verbatim into `fa_next_v6_kernel.py` (v4 branches
are hardcoded, the `FA_NEXT_VARIANT` switch is ignored).  The only change is
*when* GM->L1 K/V copies are issued.

v4 per KV tile:

```
load K_j -> L1 K
QK(Qi, K_j)
load V_j -> L1 V          # overlaps softmax below
softmax -> P_l1
PV(P_l1, V_j) -> Oi update
```

v6 keeps two L1 buffers for K and two for V for full tiles and a dedicated
pair for the tail tile.  The full-tile loop is unrolled by two (one TIK loop
iteration = two tiles):

```
prologue:  load K0/V0 -> A
pair p:    load K(2p+1)/V(2p+1) -> B        # issued before tile 2p starts
           compute tile 2p from A
           if 2p+2 < n_full: load K(2p+2)/V(2p+2) -> A
           else:             load Ktail/Vtail -> T
           compute tile 2p+1 from B
after loop: compute tail tile from T
```

For N=12992, Bc=256, `n_full = 50`, `pairs = 25`; the loop runs 25 times and
each iteration processes two full tiles.  The `if/else` prefetch is symbolic
only for the last iteration, so the static kernel body has three arithmetic
tile sites (loop A, loop B, tail) instead of one in v4.  Tiling (Br=128,
Bc=256, last Br=64, last Bc=192), NZ layout, PIPE order inside a tile, tail
mask, pivot, `exp`, `P` cast and every MMAD/vector operand shape are unchanged.

### L1 layout

For the Br=128 version (bytes):

| buffer | shape (FP16) | bytes |
|---|---|---:|
| `K_a`, `K_b` (V/K double buffer) | `8 x 256 x 16` each | 65,536 each |
| `V_a`, `V_b` | `256 x 128` each | 65,536 each |
| `K_t` (tail) | `8 x 192 x 16` | 49,152 |
| `V_t` (tail) | `192 x 128` | 49,152 |
| `P_full` (shared by all full tiles) | `16 x 128 x 16` | 65,536 |
| `P_tail` | `12 x 128 x 16` | 49,152 |
| `Qi` | `8 x 128 x 16` | 32,768 |
| `Oi` (FP32) | `8 x 128 x 16` | 65,536 |

Total for one Br=128 Q-block version is about 573 KiB, under the 1 MiB L1 on
910A.  L1 is not the tight resource; UB is.

### UB layout and the first-build failure

The first v6 build on ts-58 failed in TIK's UB allocator:

```
Tensor c161v6_S applies buffer size(131072B) more than available buffer size(90368B)
```

The L1 K/V double buffers are not the cause; they do not consume UB.  The
first version hoisted four UB buffers to Q-block scope, so all of them were
live when `S` was allocated:

| buffer | bytes |
|---|---:|
| tool bookkeeping (`core_idx_to_batch_info` + `core_idx_to_tr_info`) | 14,592 |
| `P_ub_full` (FP16) | 65,536 |
| `P_ub_tail` (FP16) | 49,152 |
| `Oi_ub` (FP32, one chunk) | 32,768 |
| `oscale` (FP32) | 8,192 |
| `li`, `mi`, `update_scale` | 1,536 |
| **used before `S`** | **171,776** |

`262,144 - 171,776 = 90,368`, exactly the compiler's available size.

The revised layout keeps only one large UB buffer at Q-block scope:

- one `P_ub` (FP16, 65,536 B, full-tile size) shared by all full-tile sites
  and the tail site; the tail writes into `P_ub[:tail_size]`;
- `li`, `mi`, `update_scale` (3 x 512 B) remain at Q-block scope;
- `Oi_ub` and `oscale` are allocated inside `_output_update`, where `S` is
  already dead, so TIK can overlap them with `S`'s 131,072 B;
- inside `_softmax_fill`, `mx` (8,192 B) is reused for the shift broadcast and
  then for the exp row-sum plane, and `piv` (512 B) is reused for the row-sum
  result.  This removes separate `bcast`, `fold` and `lm` buffers.

New worst-case UB during the `S` / softmax phase:

| item | bytes |
|---|---:|
| tool bookkeeping | 14,592 |
| `li`, `mi`, `update_scale` | 1,536 |
| `P_ub` | 65,536 |
| `S` (full tile) | 131,072 |
| softmax scratch: `mx`, `mh`, `ph`, `piv` and the broadcast temporaries | 31,488 |
| **total** | **244,224** |

That leaves 17,920 B of headroom.  The broadcast hi/lo halves already share
one `up`/`out` UB pair.  The tail `S` is 98,304 B and the last Q block uses
`q_blk_h=64`, so this full-tile case is the peak.  Note that V
double-buffering is retained: dropping it would not reduce the UB peak and
would only remove the V prefetch.

## Expected saving and why

v4 msprof (`reports/fa_next_v4_op_summary.csv`): duration ~109.33 ms,
vec_ratio 0.704, mac_ratio 0.174, mte1 0.153, mte2 0.105, mte3 0.088.  The
kernel is vector-bound.

- v4 issues K at the top of each tile and waits for it before QK; V is issued
  after QK and therefore overlaps the long vector softmax.  The exposed load
  cost is the K wait (plus any V remainder), not the whole MTE2 time.
- Per launch, MTE2 is ~10.5% of 109.3 ms ≈ 11.5 ms for both K and V over 51
  tiles; K is roughly half of that (~5.7 ms).  The previous tile's output
  update can already hide part of the next K copy, so the removable portion is
  less than 5.7 ms.
- Expected v6 result: **~2–5 ms saving (roughly 2–5%)**, i.e. median around
  0.104–0.107 s against v4's 0.109437 s.  A gain inside measurement noise is
  also possible if TIK's automatic sync still serializes the MTE2 wait before
  QK.  The kernel should remain vector-bound, so `vec_ratio` may stay near
  0.70 (or rise if total time shrinks).

## Exact command to run (after device go-ahead)

Stage the `fa_next` directory (the two new v6 files, `probe_v6.py`, and the
pinned `fa_next_kernel.py` / `build_fa_next.py`; `build_artifacts/` is
optional but lets the probe avoid a v4 rebuild) on ts-58.  `build_fa_next_v6.py`
defaults its source directory to its own location and its root to
`/home/h3-convrot-i8-e2e20261210c161`; the probe creates the root if it is
missing.

```bash
cd /path/to/staged/fa_next
source /usr/local/Ascend/cann-9.2.0/set_env.sh
rt=/home/h3-variants-437-copied-runtime
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH="$rt/omni:$rt/site:/usr/local/Ascend/cann-9.2.0/python/site-packages:$rt/compiler:$rt/fa"
PYTHONDONTWRITEBYTECODE=1 \
  /home/h3-variants-21-cpython-20261130/venv/bin/python probe_v6.py \
  --synthetic --warmup 3 --steps 20 --out "$PWD/reports/ab_report_v6.json"
```

If the original capture is later recovered, replace `--synthetic` with
`--capture-path /path/to/qkv_capture.pt`.  The probe runs
`build_fa_next_v6.py`, ensures/verifies v4, registers both objects through
`libfa910a.so`, turns HF32 and JIT off exactly as `probe_ab.py` does, runs 3
warm-ups and 20 interleaved (AB/BA) launch+sync steps, and compares O and LSE
word by word.  Build only:

```bash
/home/h3-variants-21-cpython-20261130/venv/bin/python build_fa_next_v6.py
```

## Artifact paths

- Source: `artifacts/deploy/variants/convrot/fa_next/fa_next_v6_kernel.py`
- Build script: `artifacts/deploy/variants/convrot/fa_next/build_fa_next_v6.py`
- Probe: `artifacts/deploy/variants/convrot/fa_next/probe_v6.py`
- After build on ts-58:
  - `/home/h3-convrot-i8-e2e20261210c161/fa_cache/fa_next_v6_br128_bc256/fa_next_v6_br128_bc256.o`
  - `.../fa_next_v6_br128_bc256.json` and `.cce`
  - `/home/h3-convrot-i8-e2e20261210c161/build_fa_next_v6_br128_bc256.json`
- Probe receipt (default): `reports/ab_report_v6.json` next to `probe_v6.py`
  (or the `--out` path).

## Not verified without the device

- No compilation was performed in this phase, so the v6 object digest, CCE
  and blockDim are not known yet.
- The probe's bit-identical claim, timings (median/min/max), O/LSE word
  differences, relative RMS, max abs, finiteness and tail-poison results are
  all pending device execution.
- TIK auto-sync / event allocation for the ping-pong loop (two outstanding
  MTE2 K/V copies, plus the conditional prefetch into A vs tail) is not
  compiler-verified here.
- The first v6 build failed in the UB allocator (see above).  The revised UB
  layout (one shared `P_ub`, per-site `Oi_ub`/`oscale`, reused `mx`/`piv`) has
  not been compiled yet; the arithmetic above is the pre-build check.
- msprof vec/cube ratios for v6 were not measured; v4's recorded reference is
  vec_ratio 0.704 / mac_ratio 0.174.
- The lead's ts-58 build attempt confirmed the `V4_REBUILD` path resolved the
  baseline object; the v6 build then failed in UB allocation as recorded
  above.
- The synthetic generator was exercised on CPU (torch 2.9.1) and its statistics
  are recorded above; it has not been run through the device probe.
- No model weights, no end-to-end or clip timing, and no runtime integration
  were touched.

## Design rejections in this phase (not compiler failures)

- **Dynamic buffer indexing** (one 2x L1 tensor indexed by `kv_blk_idx % 2`)
  would keep the static tile-site count equal to v4, but passing a
  symbolically-indexed L1 slice into the high-level `t.matmul` is not
  demonstrated in the available TIK artifacts, so it was not risked without a
  compile environment.
- **Five static tile sites** (interior pair + static last pair + tail) was the
  first v6 layout; it was rejected before commit because the v4 CCE shows
  nested-scope UB buffers are not reused across sites, which would overflow
  256 KiB UB.  The committed layout uses a symbolic tail-prefetch branch and
  three sites.
