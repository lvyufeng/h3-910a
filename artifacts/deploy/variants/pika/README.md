# Pika H3 Flex — original six-step `renoise` variant (910A)

**Status: isolated implementation and static verification only.**

Not launched, not approved, not measured. No weights were downloaded, no device
was touched, no inference ran, and nothing here changed a production file. The
adapter's own preflight therefore reports `status: wiring_only` with **5 open
gates** and `approved: false`.

Scope is this directory only: `artifacts/deploy/variants/pika/`.

- [pika_contract.py](<pika_contract.py>) — pins and validates both partitions
- [pika_scheduler.py](<pika_scheduler.py>) — the exact `renoise` arithmetic
- [pika_runtime_adapter.py](<pika_runtime_adapter.py>) — private 910A adapter + gates
- [verify_variant.py](<verify_variant.py>) → [verification.json](<verification.json>)
- [manifests/](<manifests/>) — verbatim upstream snapshots
- [tests/](<tests/>) — 76 stdlib-only tests

Prospective variant IDs (not published): `pika-h3-flex-fl2va-6`,
`pika-h3-flex-ref2va-6`.

---

## 1. Pinned partitions

Both partitions are validated independently because **the pair is not one numeric
mode**. Treating it as one would silently apply the wrong conditioning precision.

| | FL2VA partition | Ref2VA partition |
|---|---|---|
| Alias (prospective) | `pika-h3-flex-fl2va-6` | `pika-h3-flex-ref2va-6` |
| Tasks | `t2va`, `i2va`, `l2va`, `fl2va` | `ref2va` |
| `release_id` | `pika-flex-fl2va-v1` | `pika-flex-ref2va-v1` |
| Trunk | `transformer` | `transformer_ref` |
| `numerics_policy` | **`bf16_conditioning_v1`** | **`fp32_conditioning_v1`** |
| Adapter file | `fl2va/adapter.safetensors` | `ref2va/adapter.safetensors` |
| Adapter SHA-256 | `8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327` | `eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5` |
| LoRA | rank 128 / alpha 128, FP32 files | rank 128 / alpha 128, FP32 files |

Shared: target modules `to_q, to_k, to_v, to_out.0, ff.net.0.proj, ff.net.2`;
base `MiniMaxAI/MiniMax-H3` @ `42ed227ee7df40d41602854ae760620d6eb651fe`.

**The `sha256` field identifies `adapter.safetensors`, not `manifest.json`.** The
manifests declare it without a path; `release.json` supplies the path, which is
what disambiguates it. This directory's tests assert the two are different
values so the misreading cannot creep in.

### Revision check (metadata only)

1. **Adapter repo revision.** HF revision `ca45d99f…` and the CLI-declared
   `0ddf55ad…` give identical Git/LFS IDs and sizes for the two adapter files
   and two partition manifests. This does not compare the whole repositories,
   and G5 still requires hashing the stored adapter payload on a server.
2. **Base revision.** The adapters pin base `42ed227e…`. The
   [variant roadmap](<../../../../docs/h3-910a-variant-roadmap.md>) also cites
   `12253298…` for general provenance; the earlier cached reference used
   `0919fb68…`. FL2VA tree metadata and existing cached file lengths match
   for 81/81 objects between `42ed227e…` and `0919fb68…`; this does not prove
   Ref2VA or a particular device checkpoint. G2 still checks the actual base.

## 2. The scheduler, exactly

Transcribed from the pinned upstream sources (`core/schedules.py`,
`core/sampling.py`, `core/wrapper.py`, `core/evaluation.py`), all listed in
`SOURCE`.

Base knots (LTX convention, ×1000): `[1000, 750, 500, 250, 100, 40, 0]` →
**K = 6 generator evaluations**, 7 knots, terminal `0` is a **re-noising target
only and is never fed to the model**.

Shift `σ' = s·σ / (1 + (s−1)·σ)` with video `s = 12`, audio `s = 3`:

| knot | 1000 | 750 | 500 | 250 | 100 | 40 | 0 |
|---|---|---|---|---|---|---|---|
| video σ' | 1.0 | 0.972973 | 0.923077 | 0.8 | 0.571429 | 0.333333 | 0 |
| audio σ' | 1.0 | 0.9 | 0.75 | 0.5 | 0.25 | 0.111111 | 0 |

(Exact rationals: video `36/37, 12/13, 4/5, 4/7, 1/3`; audio `9/10, 3/4, 1/2, 1/4, 1/9`.
The tests check against these hand-derived fractions, not against the module's
own formula.)

The six evaluations run at the first six rows. Per step:

```
pred_v, pred_a = generator(x_v, cond, sigma_v[i], x_a, sigma_a[i])
eps_v = randn_like(pred_v)                       # FRESH noise, every step
eps_a = randn_like(pred_a)                       # FRESH noise, every step
x_v = (1 - sigma_v[i+1]) * pred_v + sigma_v[i+1] * eps_v    # fp32 then cast
x_a = (1 - sigma_a[i+1]) * pred_a + sigma_a[i+1] * eps_a
```

and the **sixth** call at `sigma_v[5] = 0.333333` returns the clean `x0`
prediction, which *is* the sample — it is not re-noised to 0.

Three details that are easy to get wrong, so they are asserted by tests:

- **`renoise` ≠ Euler.** Fresh noise on every transition is the defining
  property. The publisher states "Generic six-step Euler sampling is not
  equivalent". There are 10 fresh draws (2 per re-noising step); Euler draws 0.
  A negative test proves the two paths produce different states from identical
  generators.
- **The generator's `timestep` arg carries `sigma`, not clean time.** The wrapper
  subtracts internally (`t = 1 − σ`). Passing `1 − σ` there double-subtracts.
- **`x0 = x_t + σ·v`**, because the transformer predicts velocity `v = x0 − eps`.

Noise identity: initial video then audio from one generator seeded with the
request seed; re-noising from a separate generator seeded `seed + 1`; tensors are
FP32; version tag `pika-flex-noise-v1`.

## 3. What is actually verified

`python3 -m unittest discover -s tests` → **76 tests pass**, standard library
only (this host has no Torch/NPU). `python3 verify_variant.py` writes
[verification.json](<verification.json>) with file hashes and the preflight.

Covered: both partitions validate and reject mutations (policy swap, trunk swap,
base-revision substitution, rank/alpha change, SHA change, target-module change,
release/manifest disagreement); task→partition routing; the exact ladders against
independent rationals; `add_noise` at σ=0/1/½ and the `(1−σ)` orientation; six
calls, ten draws, terminal-not-renoised; `sigma`-in-`timestep`-slot; renoise ≠
Euler; Turbo substitution refused at 1/2/4/8/29/49 steps and across partitions;
preflight never approved; `--cpu-offload` and CUDA TF32 flags refused.

**Not verified**, by construction: anything about pixels, audio, speed, memory,
or NPU behaviour.

## 4. Open gates (all of them block a launch)

| Gate | Issue |
|---|---|
| **G1 precision** | Released trunk is BF16 master with BF16 resident LoRA compute; FL2VA conditions in BF16 and Ref2VA in FP32. Our DiT is FP16 matrices with FP32 residual/norm. Merging a rank-128 FP32 LoRA into an FP16 base is a *different numeric path* and needs a measured comparison plus an explicit decision — not an assumed tolerance. |
| **G2 base revision** | `42ed227e…` differs from the revisions used elsewhere in this repo. Verify what is cached on the host; do not substitute. |
| **G3 sharding** | The released package is single-GPU per request with no TP/USP. Our baseline is TP2+USP4 over two HCCS islands, and the packed audio+video document assumes `batch_size=1`. A sharding plan must be designed and proven with real shards. |
| **G4 environment** | Upstream pins torch 2.13.0+cu129, transformers 5.15.0, peft 0.20.0 and a private diffusers commit, and applies `tools/apply_diffusers_patches.py`. Our host is torch 2.10 + torch_npu on a different transformers. The arithmetic must be re-expressed, not installed. |
| **G5 adapter hash** | The hashes above are the *publisher's declared* values. No local file has been hashed because no weights are present here. Compare on the staging host before loading. |

Two upstream settings are CUDA-only and have **no NPU equivalent**:
`torch.backends.cuda.matmul.allow_tf32 = False` and
`torch.backends.cudnn.allow_tf32 = True`. The adapter refuses them rather than
copying them; the intent (no reduced-precision matmul) is already carried by the
stack's existing HF32/TF32 prohibition.

## 5. Constraints this variant must keep

From the repository contract, enforced in code rather than in prose:

- **No runtime CPU weight offload.** The upstream `--cpu-offload` path is
  rejected by `assert_no_runtime_offload`.
- **No BF16 round-trip, no clipping, no skip-step, no approximate activation
  cache, no sparse attention, no distillation/LoRA substitution.**
- **No weights or media staged via this Mac**; no shared installs.
- **Six evaluations of the original pair only.** The separate Pika *Turbo LoRA*
  is a fused derivative with different sampling and must never be reported as
  this variant.

## 6. Precise remaining work

1. Confirm which H3 base revision is on the designated host; stage
   `42ed227e…` if absent (G2).
2. Hash `fl2va/adapter.safetensors` and `ref2va/adapter.safetensors` on that
   host against the pinned values (G5).
3. Decide and record the LoRA-merge dtype into the FP16 trunk, then measure
   per-stage against an independently computed reference before any quality
   claim (G1).
4. Design the TP2+USP4 plan for the packed document and prove it on real shards
   (G3).
5. Re-express the upstream CUDA-side arithmetic on this stack; do not install
   the CUDA package on shared hosts (G4).
6. Only then: FL2VA/T2VA first, single image, then multi-reference Ref2VA —
   with a 6-clip smoke test per task before any throughput work.
