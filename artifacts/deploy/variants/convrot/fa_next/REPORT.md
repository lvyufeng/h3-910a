# FA-next (TIK) — A/B on captured MiniMax-H3 Q/K/V (new files only, not integrated)

## Scope

- Worktree branch: `dsh-f6ba9715-28a0`
- Directory: `artifacts/deploy/variants/convrot/fa_next/` (all files below are new)
- Device: `ts-58`, Ascend910A physical card 0 only, CANN 9.2, `torch_npu 2.10.0.post7`
- Baseline: current C109 object
  `/home/h3-convrot-i8-e2e20261210c109/fa_cache/b1_h56_n12992_d128_br64_bc112_c32_k12990_v3_dual109/b1_h56_n12992_d128_br64_bc112_c32_k12990_v3_dual109.o`
  (`b1_h56_n12992_d128_br64_bc112_c32_k12990_v3_dual109__kernel0`, sha256
  `a8c3af6faa401b6b241be3a77595c8df8cd11f6a1e00a802c2d67ae305799b69`, blockDim 32)
- Candidate: `fa_next_br128_bc256` (`fa_next_br128_bc256__kernel0`, sha256
  `89fe2b6bebfe3b25ab3f890d846da3748d2d4d7a5a2a14b9b1f3a0cdf501e8d7`, blockDim 32),
  built by `build_fa_next.py` from new source `fa_next_kernel.py`.
- Shape: batch 1, heads 56, N 12992, D 128, live KV 12990 (last two columns invalid).
- No runtime integration, no model weights, no clips, no pinned file modified.

## Capture evidence (c161)

`c161_capture.py` ran the real c150 block worker on ts-58 card 0 and saved the exact
unscaled model Q/K/V before the first attention call:

- `qkv_capture.pt`: 558,762,181 bytes, sha256
  `b466f02c89ee311c465ee96a808fd4dfe696a7115b3fd63465cd47086d961e16`
- Q/K/V tensor sha256 (verified again from the saved file):
  - Q `3e6218d172becdc098f3ccbec2f079ef5a55cfbfde35777371cee27565ba955d`
  - K `ca231a9c6347bb9a4ffbe0a0efac92bf10df007ee6d095fd4627d2861796db5b`
  - V `99d0aad74f76f2b7e4df6f529630d6dfae7f5b7d512d585e8f093356c8d9a63b`
- One real block: completion hashes `91d9668ad1ab832e755fff51c02e8ec1f4933d7a8d2fffdeba6b1d9774314451`
  (live) and `ef7d90218b6f535205a70e746e25f08e0b4de41e840dd56e4786b286699490a5`
  (all rows), producer 631.66 s, wall 732.34 s.
- The c161 worker then failed its post-capture gate: `ValueError: store resources not
  released` (`store_closed=false`, `completed=false`). That is a teardown check of
  the capture harness, not a Q/K/V content failure: the saved file was reloaded and
  all three tensor hashes match the receipt. The gate is recorded here and left
  unresolved; the capture is marked diagnostic/non-production in the receipt.
  (`qkv_capture.pt` stays on ts-58 in the private root; it is ~560 MB and was not
  committed.)

## Timings (launch + synchronize, same stream, same buffers, warmup 3)

20 interleaved steps, AB/BA order. Scope is isolated launch+sync wall time on one
kernel; it is **not** a whole-block or whole-step timing.

| kernel | median (s/block) | min | max | burst median (s/block) |
|---|---:|---:|---:|---:|
| C109 baseline | 0.496545 | 0.496456 | 0.496612 | 0.496395 |
| fa_next (v4) | 0.109437 | 0.109359 | 0.109484 | 0.109340 |

- Sync speedup: **4.537x** (77.96 % less time), burst speedup 4.540x.
- Full per-step arrays are in `reports/ab_report_v4.json`.
- Burst = 20 launches queued, one synchronize, 3 repetitions, divided by 20.

## Numeric results (against the current kernel and pinned references)

Output O (FP16 `[1,56,12992,128]`), LSE (FP32 `[1,56,12992]`), 26 pinned anchors.

| check | baseline C109 | fa_next |
|---|---|---:|
| all finite O/LSE | yes | yes |
| anchor max abs vs tree reference | 0.001941 | 0.002786 |
| anchor max row RRMSE vs tree | 2.347e-4 | 3.443e-4 |
| anchor violations (abs 2e-3, rel 5e-3) | 0 | 0 |
| anchor max abs vs vector reference | 0.001942 | 0.002788 |
| LSE anchor max abs vs reference | 9.54e-7 | 9.54e-7 |
| LSE anchor violations | 0 | 0 |
| poison K[L:]=64, V[L:]=127 word diffs (O/LSE) | 0 / 0 | 0 / 0 |

Direct delta vs baseline over all 93,126,656 FP16 words:
- relative RMS = `sqrt(sum((new-base)^2)/sum(base^2))` = **1.6606e-4**
- max abs = **0.015625**
- word differences = 10,745,995 (11.539 %)
- candidate RMS / baseline RMS = 0.9999998
- LSE vs baseline: max abs 1.907e-6, relative RMS 3.049e-8

The kernels are not bitwise identical; the difference is consistent with one FP16
P limb, a one-pass pivot with a +2.0 margin, and different online-rescale order.
No numeric tolerance is declared here; that decision belongs to the user.

## Profile (msprof `PipeUtilization`, 5 launches, identical values)

| kernel | duration us | vec_ratio | mac_ratio | scalar_ratio | mte1/mte2/mte3 ratio |
|---|---:|---:|---:|---:|---|
| fa_next v4 | 109,333 | 0.704 | 0.174 | 0.046 | 0.153 / 0.105 / 0.088 |

The kernel is still vector-bound (vec is 70 % busy); cube MAC is 17.4 %. There is
no K/V double-buffer prefetch: K is loaded before QK, V after QK. K/V ping-pong was
not implemented in this probe; the fast timing is from a larger tile, one P limb,
a one-pass pivot and the L0C broadcast. Further work would need the prefetch to
overlap loads with cube.

## Variant / failure log (all on ts-58, card 0)

| attempt | change | result | why |
|---|---|---|---|
| c161 capture #1 | missing `H3_C96_RECEIPT_SHA256` | fail at 62 s, 0 files | env guard `unverified C96 reject`; fixed `runpy.sh` and relaunched |
| c161 capture #2 | full real block | Q/K/V saved, **gate failed** | `store resources not released` after block; hashes verified |
| v1 | Br128/Bc256, 2-stage pivot, scalar FP32 broadcast | 0.140102 s (3.544x), relRMS 1.4437e-4 | initial correct kernel |
| v2 | V load moved after QK | 0.141039 s (3.521x), same numerics | no gain; compiler schedule overlap did not help |
| v3 | one-pass pivot `+2.0` margin | 0.124973 s (3.973x), relRMS 1.6606e-4 | removed second max pass |
| v4 (shipped) | FP32 shift broadcast via 2 FP16 L0C broadcasts + `vec_trans` | **0.109437 s (4.537x)**, relRMS 1.6606e-4 | scalar broadcast was a PIPE_V/S stall; diag `nobcast` was 111.95 ms |
| v5 | specialized `kv_blk_idx == 0` exp branch | 0.109337 s (unchanged) | compiler already schedules it; not kept |
| TIK `vbcb` FP16 | compile probe | rejected | `Instruction vbcb` does not support fp16 on Ascend910A |
| TIK FP32 `broadcast_ub_to_l0c` | compile probe | rejected | `vec_trans not support dst float32 src float32`; FP16 path tested bit-exact |
| diagnostic noexp / nocast / nomax / nobcast | msprof only, not valid outputs | 114.4 / 119.4 / 115.5 / 112.0 ms | used to locate the scalar broadcast cost as the win in v4 |

## Files in this directory

- `fa_next_kernel.py` — the new TIK kernel source (subclass of `FlashAttentionFwd`)
- `build_fa_next.py` — builds into `<root>/fa_cache/<key>/` and writes a build report;
  `--variant v4` is the shipped selection (default is v4)
- `probe_ab.py` — A/B timing, numerics, anchors, poison test; outputs JSON
- `c161_cases.py`, `c161_guard.py`, `c161-admission.json`, `c161_capture.py` — the
  c161 capture harness manifest/worker used to produce the Q/K/V
- `build_artifacts/fa_next_br128_bc256.{o,json,cce}` — the built object, metadata and
  generated CCE (object sha `89fe2b6b…`, 25,112 bytes)
- `reports/ab_report_v4.json` — final A/B record; `reports/ab_report_v{1,2,3}.json`
  are the earlier variants
- `reports/fa_next_v4_op_summary.csv` — msprof op summary for the final kernel
  (`fa_next_v3_op_summary.csv` for v3)
- `reports/c161_capture_receipt.json` — capture receipt; the capture log exists
  on ts-58 and is ignored by `.gitignore: *.log`

## Recommendation and open items

- **Keep as a probe candidate, not integrated.** It is 4.54x faster than C109 on the
  captured block's Q/K/V and passes all numeric checks (all finite, anchors within
 0.00279 abs / 3.45e-4 row RRMSE, LSE 9.5e-7, poison word-identical).
- Integration would require (a) user approval of the numeric delta vs C109
  (relRMS 1.66e-4, max abs 1.6e-2, not bitwise), (b) a runtime ABI/launch hook in
  `fa910a.py` / `flash_attention_fwd.py`, (c) a full 49-step and clip A/B, (d)
  resolving the c161 `store_closed` teardown gate and re-running the capture through
  the unmodified worker if a production receipt is needed.
- Not done: K/V ping-pong prefetch; no 49-step or end-to-end timing was measured.
  v5's 0.109337 s and v4's 0.109437 s are within noise; v4 is the shipped object.
