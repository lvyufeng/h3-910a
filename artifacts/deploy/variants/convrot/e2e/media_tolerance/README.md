# C169 media-tolerance measurement — proposal only (Awaiting)

Status: **Awaiting** (not Keep). Thresholds are a proposal for the user; until the user
decides, C169 records evidence with `binding=false` and
`disposition=AWAITING_USER_MEDIA_TOLERANCE_DECISION`.

This directory is the offline companion to the C169 case. It changes no pinned or
inherited file and does not touch the device.

## Why C169 exists

C142, C163 and C168 all completed the 50-step model path and the native AV decode,
then stopped at the same pinned gate in `c141_lean_runtime.py`:

```python
need(r['media'] == ref['media'], 'C140 media mismatch')   # line 635
...
need(r['clip']['bytes'] == C140_CLIP_BYTES
     and r['clip']['sha256'] == C140_CLIP, 'C140 clip mismatch')   # lines 640-641
```

That gate is a strict bitwise equality against the pinned C140 media. Two recorded
findings show bitwise clip equality is not a property of the reference hardware:

* **C146** (`ts58_c146_20261210.json`): two pure 910A video VAE decodes of the same
  synthetic latent differed on **107/107** frames, `max_abs=250` (full uint8 range),
  `mean_abs=4.284`. Video pixel `max_abs` therefore saturates and is not a useful low gate.
* **C147** (`c147_4090_20261227/clip_compare.json`): the 4090 reference path served the
  same request twice; video was bit-identical, but audio PCM differed with
  `max_abs=0.008973320946097374`, `mean_abs=8.045735739869997e-05`.

The existing failed receipts also show that the media metadata was already stable:
C142/C163/C168 kept every container/codec/geometry field equal to C140; only
`bytes`/`bytes_sha256` differed (C163/C168 additionally show
`rms_millidbfs_per_channel` differing by about `0.02 dB`). Those receipts did not keep
the clip bytes, so a fresh 50-step + decode run is needed to measure the actual delta.

## What C169 measures

The produced clip (`r['media']`, file `<run root>/clip.mp4`) and the pinned C140 clip
(`ref['media']`, file `<C140 root>/clip.mp4`) are decoded with PyAV and compared.
Every measurement is stored in the receipt under `media_tolerance` and in the private
file `<run root>/media-tolerance.json`:

* **Video** — per frame: 8-bit RGB maximum absolute difference, MSE, PSNR
  (`10*log10(255^2/MSE)`, `null` for identical frames), mean absolute difference,
  differing value count; aggregate: differing-frame count, first differing frame,
  worst/mean PSNR, overall max-abs and differing values.
* **Audio** — PCM maximum absolute difference, relative RMS
  `sqrt(sum((produced-ref)^2)/sum(ref^2))` over all channels/samples in float64,
  mean absolute difference, differing sample count, per-channel max-abs/relative RMS.
* **Container/codec metadata** — exact equality of `container`, `video_codec`,
  `audio_codec`, `width`, `height`, `frames`, `fps_num`, `fps_den`, `audio_hz`,
  `channels`, `audio_samples`, `video_end`, `audio_end`, `decode_errors`.
* **Digests** — both media objects: file bytes, `bytes_sha256`, canonical media-dict
  digest, decoded video-array digest, decoded PCM digest and per-frame digests.

### Structural hard gates (still fail the run)

C169 only stops treating *bit differences* as fatal. Any of the following still raises
and produces `completed=false`:

* missing/unreadable produced or C140 clip, or a file digest/size that does not match
  its media dict or the pinned C140 reference;
* any container/codec/geometry metadata inequality, wrong duration, wrong frame count,
  wrong frame rate or sample rate, wrong channel layout;
* decode errors, corrupt frames, blank/static video, incomplete audio;
* decoded frame/PCM shape mismatch, non-finite decoded audio, or any decode exception.

The C168 numeric tolerance (`TOL`: model numeric relative RMS ≤ 5e-2, fa_next twin
relative RMS ≤ 2e-3 and LSE relative RMS ≤ 1e-6, structural equality required) is
unchanged.

## How the override is installed

No pinned file is edited. Inside `c169_worker.main()` the worker:

1. keeps the C168 runtime substitutions (tolerance comparisons, `_TolerantRef`, fused
   activation TIK, `fa_next` v6);
2. saves `runtime.need` as `_MEDIA_ORIGINAL_NEED` and installs a narrow wrapper
   `_media_need` on the `c141_lean_runtime` module, active for the rest of the process;
3. handles only the exact three gate messages — `C140 media mismatch`,
   `C140 clip mismatch`, `incomplete decode evidence`. Every other `need` call is
   delegated to the original implementation;
4. on the first media gate, reads both clips with `read_generated` (owner-private,
   bounded), verifies the C140 constants, decodes and measures both, records the result
   on the receipt, then either allows the gate (structural OK) or re-raises through the
   original `need` with the exact structural error.

## Threshold proposal (non-binding, for the user)

`c169_media.py` computes a proposal after the measurement using a rule fixed before the
run. A proposal is **not evaluated** by C169 and never produces Keep:

| quantity | proposed value | basis |
|---|---|---|
| audio PCM `max_abs` | `ceil(max(0.008973320946097374, 1.25 * measured), 1e-6)` | lower bound is the C147 reference-path repeat; measured value from C169 |
| audio PCM relative RMS | `ceil(1.25 * measured, 1e-6)` | C147 records absolute values only, so no reference-hardware floor exists |
| video worst-frame PSNR | `floor(worst_measured - 3.0 dB, 0.1)` if any frame differs | C146 shows identical-latent pure decodes differ on 107/107 frames, so no PSNR floor is derived from C146 |
| video frame `max_abs` | none (recorded only) | C146 observed 250 = full uint8 range |
| video differing frames | none (recorded only) | user decision |

The exact observed values and the computed candidates are written to the receipt, so
the user can accept, tighten or reject them with the actual C169 numbers in hand.

## Questions the user must answer before any threshold becomes binding

1. Audio `max_abs`: accept C147's `8.973e-3` as a lower bound, and what headroom over
   the C169 measured value?
2. Video PSNR: what floor, worst-frame or mean, and how many differing frames are
   allowed (C146 pure decode differed on 107/107, max 250)?
3. Audio relative RMS: what threshold, overall or per-channel?
4. Should thresholds be fixed against C140 or re-derived per run?
5. Confirm C169 is accepted as measurement/proposal only (`Awaiting`, never Keep).

## Exact launch command (controller side, only after the lead's go-ahead and lease)

```bash
cd /home/lvyufeng/Project/h3-910a/.agents/worktrees/dsh-f6ba9715-28a0/artifacts/deploy/variants/convrot/e2e
PYTHONPATH="$PWD:$PWD/.." python3 -B -S lean_launch.py c169
```

`lean_launch.py` is one-shot: it refuses if the receipt already exists or the issue #30
pre-registration comment (`8295947947`) / board state / ts-58 dormant lease does not
match. It never creates a lease by itself.

## Artifact paths

* local receipt (written by the launcher): `artifacts/deploy/variants/convrot/e2e/ts58_c169_20261210.json`
* device run root: `/home/h3-convrot-i8-e2e20261210c169/`
* device receipt: `/home/h3-convrot-i8-e2e20261210c169/receipt.json`
* device full media report: `/home/h3-convrot-i8-e2e20261210c169/media-tolerance.json`
* device tolerance report: `/home/h3-convrot-i8-e2e20261210c169/tolerance-report.json`
* produced clip: `/home/h3-convrot-i8-e2e20261210c169/clip.mp4`
* pinned C140 clip (read only): `/home/h3-convrot-i8-e2e20261210c140/clip.mp4`

## Local check (no device, no PyAV/NumPy required)

```bash
cd /home/lvyufeng/Project/h3-910a/.agents/worktrees/dsh-f6ba9715-28a0/artifacts/deploy/variants/convrot/e2e
PYTHONPATH="$PWD:$PWD/.." python3 -B -S media_tolerance/test_c169_media_local.py
```
