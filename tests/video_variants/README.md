# `tests/video_variants/` — offline variant evaluation harness

Shared, **stdlib-only, offline** tooling to compare MiniMax‑H3 variants
(original 49‑eval baseline, distilled/LoRA arms such as lightx2v Turbo 8‑step
v1.2, 6‑step renoise arms, …) on fixed inputs, fixed cards and fixed durations.

It exists so that two different claims can be made honestly:

1. **Throughput / latency** — jobs completed and *qualified* per hour and per
   card‑hour, p50/p95 latency, `cold` / `warm_uncached` / `warm_ref_hit` states
   separated, latency vs service vs queue separated, and same‑card concurrency
   (1/2/4) claimed **only** when measured start/finish intervals actually
   overlapped.
2. **Quality** — a randomised, blind A/B over evidence IDs, where media stays on
   the server and reviewers see only opaque tokens until the sheet is complete.

## What this package never does

- no sockets, no HTTP, no model download, no host lease, no GitHub write;
- no process launch: the planner emits a JSON plan for an operator, it does not
  execute it (`"executes": false` is in the plan payload);
- no media, weights or activations: receipts carry SHA‑256 digests, frame/sample
  counts and scalars only; media payload keys are actively rejected by the
  schema validator;
- no `torch`/`numpy`/`requests` imports (a test enforces this).

## Layout

| module | role |
|---|---|
| `schema.py` | `h3.video_variant.receipt/v1` validation, derived timings, canonical hashing |
| `aggregate.py` | dedupe/repeated‑POST detection, buckets, percentiles, overlap proof, throughput |
| `gates.py` | pre‑registered verdicts: `PASS` / `FAIL` / `INSUFFICIENT_EVIDENCE` / `CONFOUNDED` |
| `blind_review.py` | blind packet + separate key, score ingestion, Krippendorff α, win rate + bootstrap CI |
| `plan.py` | bounded run matrix (variants × 480/768p × 5/10 s × C1/2/4 × cold/warm_uncached/warm_ref_hit) with budget refusal |
| `provenance.py` | local read-only artifact hashing + no-offload proof record validation (the live-receipt bridge) |
| `deploy_receipt.py` | strict first-local complete A/V deploy receipt (declared-unsigned host-only contract; never E2E) |
| `fixtures.py` | deterministic synthetic receipts for tests and `cli demo` |
| `cli.py` | `python -m tests.video_variants.cli …` |

Run the tests:

```bash
python -m unittest discover -s tests/video_variants -t . -p 'test_*.py' -v
```

167 tests, ~0.5 s, no host/GPU/NPU/network required.

## 1. Receipt contract (`h3.video_variant.receipt/v1`)

One JSON object per submitted request. The operator/root emits these from the
real run; this package only consumes them.

Required (abridged; see `schema.py` for the authoritative list):

```jsonc
{
  "schema": "h3.video_variant.receipt/v1",
  "evidence_id": "ev-…",              // unique per POST
  "request_id": "req-…",              // unique per served request (repeated POST detected)
  "variant": {"id": "minimax-h3-turbo-fl2va-8-v12", "kind": "distilled_lora",
              "artifact_sha256": "<64 hex>"},
  "runtime": {"host_alias": "…", "card_model": "910A", "card_count": 8,
              "precision": "fp16", "sources_sha256": {"pipeline": "<64 hex>"}},
  "workload": {"resolution": {"width": 1344, "height": 768, "label": "768p"},
               "requested_seconds": 5.0, "frames": 124, "steps": 8,
               "concurrency": 1, "seed": 1234},
  "input_fingerprint": {"prompt_sha256": "<64 hex>", "image_sha256": ["<64 hex>"]},
  "state": {"warm_state": "warm_ref_hit"},  // cold | warm_uncached | warm_ref_hit; legacy "cached" = ambiguous
  "timing": {"submitted_unix": 0.0, "started_unix": 0.0, "finished_unix": 180.0,
             "queue_wait_s": 0.0, "latency_s": 180.0, "wall_s": 180.0,
             "stage_s": {"encode": 10.0, "dit": 140.0, "decode": 30.0},
             "dit_step_rank_max_s": [3.9, 3.95, …]},
  "outcome": {"status": "completed", "qualified": true,
              "qualification": {"checks": {"finite": true}, "failures": []}},
  "media": {"frames_sha256": "<64 hex>", "frame_count": 124,
            "audio_sha256": "<64 hex>", "audio_samples": 165600},
  "purpose": "throughput",            // throughput | quality | repeatability
  "provenance": {"source": "synthetic"},        // live | synthetic | replay; absent = unknown
  "attempt": {"index": 1, "kind": "primary",    // primary | retry | duplicate_post
              "logical_id": "req-…", "retry_of_evidence_id": null}
}
```

Validation is fail-closed and reports **all** problems at once. Derived values
(`wall_s`, `latency_s`, `service_s`, `queue_wait_s`) are recomputed from
timestamps; a receipt whose supplied values disagree by more than 50 ms is
rejected. Stage times may not exceed the observed service time.

## 2. Aggregation rules (the part that prevents fake numbers)

- **Only completed + qualified + `purpose == "throughput"` samples are counted**
  as served work. Queued, failed and unqualified samples never contribute.
- **Deduping**: duplicate `evidence_id`, shared `request_id` (a repeated POST) and
  byte-identical rows are dropped to one row and reported in `warnings`.
- **Thermal / reference-cache state is part of the bucket key.** Three explicit
  states are recognised:
  `cold` = fresh engine (diagnostic only, never steady‑state throughput),
  `warm_uncached` = warm engine with **no** reference‑cache reuse,
  `warm_ref_hit` = warm engine with reference‑cache hits (repeat‑input regime).
  The legacy value `cached` is preserved for reading old receipts but is
  **ambiguous** (it cannot say whether the reference cache was hit), so it is
  marked `warm_state_known: false`, `comparison_eligible: false`, is blocked with
  `warm_state_ambiguous`, and is never paired against the explicit states.
- **Concurrency is proven, not declared.** `observed_max_overlap` is the maximum
  number of simultaneously open `[started, finished)` intervals in the bucket.
  If `C=4` was served serially, the bucket is blocked with
  `queued/serialized: observed overlap 1 < requested 4`, and no concurrency-scaled
  throughput is reported.
- **Jobs vs attempts.** A logical request (grouped by `attempt.logical_id`) counts
  as a completed/qualified job at most once. Retries and duplicate POSTs still
  consume card time and appear in `counts.attempts` / `attempts_per_hour`, but they
  cannot inflate `qualified_per_hour`. Duplicate attempts (same logical id and
  index) are dropped and reported.
- **p95 is withheld** below `--min-p95-samples` (default **40**, the roadmap
  convention for a usable tail) instead of being invented from five points.
  p50/mean still print, with an explicit `insufficient_samples` reason.
- **One configuration per bucket.** Different step counts, precision, artifact
  hash or card count inside one bucket mark it `inconsistent_fields` and block it.
- A declared `--window-s` can be supplied when the campaign window is known;
  otherwise the observed submit→finish span is used and labelled as derived.

```bash
python -m tests.video_variants.cli aggregate --receipts runs/*.json --format table
python -m tests.video_variants.cli aggregate --receipts runs/*.json --window-s 3600 --out agg.json
```

## 3. Provenance bridge: synthetic vs live (`provenance.py`, `schema.py`)

Every receipt carries `provenance.source`:

| source | meaning | may reach PASS / live comparison? |
|---|---|---|
| `live` | claimed host + complete no-offload proof | **yes** (only this one) |
| `synthetic` | fixtures/mocks (`tests/video_variants/fixtures.py`) | no — descriptive only |
| `replay` | replayed/recorded-run stand-in | no |
| *absent* | `unknown` | no |

A `live` receipt is rejected at schema validation unless all of these are present:
`runtime.host_source` (`claimed_owned` / `dormant_opt_in` / `ci_opt_in`),
`runtime.lease_id`, `runtime.device_residency.mode = "fully_resident"`
(any offload mode is an error for live), `runtime.no_cpu_offload`
(`verified: true`, a known `method`, and `evidence_sha256`), plus
`provenance.attestation_sha256`. Missing provenance is normalised to
`unknown`. Synthetic fixtures therefore cannot pass merely because their numbers
look complete, and media hashes are never treated as proof: only the provenance
class decides eligibility.

`provenance.py` provides the bridge for future real receipts:

* `sha256_file()` / `artifact_manifest()` — streamed, read-only, stdlib-only hashing
  of local artifacts (no download/upload, `max_bytes` guard);
* `build_no_offload_proof()` — record the read-only observations (per-device
  memory, host RSS/swap, probe command + output hash, lease, host source);
* `validate_no_offload_proof()` — structural validation + canonical evidence hash;
  any `observed_offload_bytes != 0` invalidates the proof;
* `proof_for_receipt()` — the `runtime.no_cpu_offload` block for a receipt, so a
  "verified" flag cannot be written without the supporting record.

Tests use `fixtures.contract_live_receipt()`: a structurally live receipt whose
hashes are explicitly stub values ("contract-stub-not-a-measurement") to exercise
the positive path. It is a contract fixture, **not** evidence of a real run.

## 4. Strict first-local A/V deploy receipt (`deploy_receipt.py`)

Records that the *first local complete* deploy produced a complete audiovisual
output for one explicitly expected shape, without laundering an unsigned
host-only file check into trust.

**Trust model (enforced, not advisory):**

* `verification.scope` must be `"host_only"` and `verified_on_host` must be true
  for an acceptable result. `verification.host_alias` must equal `host.host_alias`.
  These are declarations that the hashes were produced on the candidate host
  by the stated command, not a signature or independent verification; the
  checker does not open the host's files or rerun the probe;
* `trust.declared` must be `true`; `trust.signed = true` and
  `trust.independent_verification = true` are **rejected at validation**, because
  neither can be verified offline and this harness will not fabricate trust;
* the embedded `provenance`/`host` blocks must pass the same live chain as normal
  receipts (claimed host, lease, `fully_resident`, no-offload evidence,
  attestation), so the deploy receipt cannot substitute a weaker chain;
* every checker result carries
  `trust = {level: declared_unsigned_host_file_verified, signed: false,
  independent_verification: false, e2e_promotable: false}`. `acceptable: true`
  means "complete, consistent local deploy record" — it is **not** E2E
  acceptance.

**Expected shape** (all strictly compared with the actual deploy):
`model{id, type, revision, artifact_sha256}`, `task`
(`T2VA`/`FL2VA`/`REF2VA`/`I2VA`), `steps` + `nfe` (must be equal — the declared
NFE), `mode{resolution, requested_seconds}` with only
`480p`/`768p` × `5 s`/`10 s` accepted (dimensions pinned to 832×480 / 1344×768),
`audio{sample_rate_hz, channels, samples, duration_s}`,
`video{frame_count, width, height, fps, duration_s}` and `outputs`
(a `muxed_av` MP4 is mandatory; separate `video`/`audio` intermediates are
declared explicitly). Durations must agree with `samples/rate` and
`frames/fps`; output probes must agree with the expected shape exactly.

**MP4 stream evidence** (host-only, no media relay): the muxed deliverable must
be an `mp4` container with exactly one video stream (codec name, width, height,
frame count, fps, video duration) and exactly one **stereo** (2-channel) audio
stream (codec name, sample rate, samples per channel, audio duration). The
muxed output's own `probe` must carry both sets of counts/rates and the longer
of the two track extents as its normalized `duration_s`, not a copy of an
intermediate file's probe. The two tracks' durations are checked separately;
only duration metadata uses the existing 1 ms consistency tolerance. Counts,
dimensions and FPS are exact. Any declared separate audio/video output still
needs its own expected-shape probe; it can never stand in for the final MP4.

`verification.ffprobe.parsed.streams` carries normalized host probe fields,
not raw unparsed ffprobe stdout. Both tracks must agree with the recorded MP4
tracks on codec, counts, rates and their own durations. Include measured decoded
samples per channel in the normalized audio fields; packet count or the
requested length is not a sample census. Retain the command and output SHA on
the host. Payload keys (`bytes_base64`, `data`, `frames`, …) are rejected in
output records: only hashes, sizes, parsed streams and counts travel.

**Declared topology, no replay, no offload, retention:** `deploy` must declare
`card_model` in `{"910A","910B"}` (unnumbered 910B only after the operator verifies
that it is 910A-generation; suffixed SKUs are rejected), `npu_device_count = 8`,
the two physical HCCS islands `[[0,1,2,3],[4,5,6,7]]` (order immaterial),
`replay: false`, `runtime_offload: "none"`, `precision: "fp16"`, and an explicit
non-legacy warm state (`warm_uncached`/`warm_ref_hit`). The `host` record's card
model, count and precision must agree. This checks declarations, not lease
validity, real topology or physical TP groups. `retention` must keep every
output path until at least one hour after the deploy and declare it not deleted.

**No replacement / no partial:**

* output kinds must equal the expected set exactly (missing muxed clip or audio
  → partial; unexpected extra output → fail);
* every output path must appear in `verification.file_hashes` with the same
  SHA-256, and output hashes must be distinct (one file cannot fill two roles);
* `actual.complete`/`actual.partial`/`actual.replaced` must declare a complete,
  non-partial, non-replaced deploy and must agree with the measured outputs.

```bash
python -m tests.video_variants.cli deploy-check --receipt deploy.json \
    [--spec expected_shape.json]        # exit 0 acceptable / 3 blocked / 2 invalid
```

`--spec` is the external expected-shape manifest: `model{...}`, `task`, `steps`,
`nfe`, `mode`, `audio`, `video`, `outputs` are compared with the receipt's own
declared expectation, so a receipt cannot quietly change the target. Negative
coverage in tests includes missing clips, missing stereo audio, non-mp4 mux,
topology/offload/replay violations, ffprobe mismatches, retention violations and
payload smuggling.

`fixtures.contract_deploy_receipt()` is a complete synthetic stub (paths under
`/host/contract-stub`, deterministic stub hashes, command labelled as a stub) used
only to exercise the positive path. It is a shape fixture, never evidence.

## 5. Gates (`gates.py`)

Verdicts: `PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`, `CONFOUNDED`.
`INSUFFICIENT_EVIDENCE` is **not** a pass, and `CONFOUNDED` invalidates the cell.

- `quality_gate` — paired non-inferiority against a pre-registered margin, decided
  three ways from the **95 % bootstrap CI of the paired difference**:
  `PASS` when the CI lower bound is at or above `-tolerance`; `FAIL` when the CI
  upper bound is below `-tolerance` (clearly worse); `INSUFFICIENT_EVIDENCE` when
  the CI crosses the margin. A gate can never pass without an actual CI:
  `min_items` is floored at **2**, non-finite pairs are excluded and counted, and
  malformed bounds (`NaN`/`inf`/negative tolerance, `alpha` outside `(0,1)`) raise
  `GateSpecError`. The sign test is reported for context but does not override the
  margin.
- `throughput_gate` — `qualified_per_card_hour ≥ bound`, optional `p95 ≤ bound`;
  refuses to evaluate serialized, cold, legacy-ambiguous or too-small buckets.
- Any gate over a bucket whose `provenance_eligible` is false returns
  `INELIGIBLE` (not `INSUFFICIENT`): synthetic/replay/unknown evidence is a hard
  block, and `evaluate_suite` short-circuits before arithmetic when the receipt
  set is not entirely live.
- `concurrency_gate` — requested vs observed overlap.
- `INELIGIBLE` is a fifth verdict reserved for provenance failures (synthetic,
  replay, unknown or mixed receipt sets). It is never upgraded by sample size.
- `speedup_gate` — paired **explicit warm-state** cell only (default
  `warm_ref_hit`); refuses mismatched cells (card, resolution, duration,
  concurrency, purpose) as `CONFOUNDED` and legacy `cached` as `INSUFFICIENT`.
- `input_identity_check` — all arms in one comparison cell must share prompt,
  images and seed. Step count is intentionally **not** part of this identity: it
  is the variable under test.

Spec template (`gates --spec spec.json`):

```jsonc
{
  "baseline_variant": "minimax-h3-original",
  "candidates": ["minimax-h3-turbo-fl2va-8-v12"],
  "cells": [{"resolution": "768p", "requested_seconds": 5, "concurrency": 1,
              "warm_state": "warm_ref_hit"}],
  "throughput": {"min_qualified_per_card_hour": 1.0, "max_p95_latency_s": null},
  "speedup": {"metric": "latency_s.p50", "min_speedup": 4.0},
  "quality": {"metric": "vbench_total", "direction": "higher_better",
               "tolerance": 1.0, "min_items": 20, "items": [
                 {"vbench_total": {"baseline": 70.0, "candidate": 69.6}}
               ]}
}
```

Exit codes: `0` promote, `3` blocked (gates did not all pass), `2` usage/schema.

## 6. Blind quality review (`blind_review.py`)

The operator generates each arm's media on the server, computes its SHA‑256 and
passes only `{evidence_id, variant, media_sha256, input_fingerprint}` here. The
harness returns a **packet** (opaque token → media hash; no variant, no evidence
id) and a **separate key** (token → variant/evidence id).

- `blind make` refuses to write a packet without an explicit `--key-out`, and the
  key is never embedded in the packet (`variants_hidden: true`).
- Every item must share the same fixed input fingerprint, otherwise the A/B is
  rejected as not like-for-like.
- `blind score` refuses to report while any packet item is unscored, and exposes
  the reveal table only with `--reveal` **after** full coverage.
- Report contains per-item decoded votes, win rate over decided pairs, bootstrap
  95 % CI, exact sign test, mean ratings per variant, and Krippendorff's
  α (ordinal) when ≥ 2 reviewers overlap. Treat α < 0.4 as "sheet not reliable".

```bash
python -m tests.video_variants.cli blind make --items items.json --seed 7 \
    --packet-out packet.json --key-out key.json --sheet-out sheet.csv
python -m tests.video_variants.cli blind score --packet packet.json \
    --key key.json --scores scores.json --reveal --out report.json
```

Sheet rows: `item_id, token_A, token_B, preference(A|B|tie), rating_A(1-5),
rating_B(1-5), reviewer, comment`.

## 7. Bounded run planner (`plan.py`)

Expands and **bounds** the matrix before anyone touches a card:
`variants × cards × {480p,768p} × {5s,10s} × C{1,2,4} ×
{cold, warm_uncached, warm_ref_hit}`. Legacy `cached` is rejected as a plan
state: it cannot distinguish the two warm regimes, which is exactly what the
comparison needs.

- `budget.max_runs`, `budget.max_card_hours`, `budget.max_wall_hours` are hard
  refusals, not warnings.
- Cold runs are capped at one sample per variant/card/resolution/duration and
  only at C=1; cold is diagnostic, not throughput. The two warm regimes are
  planned separately so their timings are never averaged.
- Per‑request duration must come from an explicit operator anchor
  (`estimates.per_request_s`); the planner refuses to guess. Concurrency latency
  uses a declared `concurrency_efficiency` table — no invented speedup.
- The acceptance template ships with `null` bounds to be filled **before** the
  run; moving them afterwards invalidates the comparison.
- `examples/matrix.json` is a committed **structural** example with every timing
  anchor set to `null`. `cli plan` on it fails with
  `missing per_request_s estimate` — the intended behaviour: no fabricated
  measurement can enter a plan.

```bash
python -m tests.video_variants.cli plan --matrix matrix.json --markdown --out plan.json
# the committed example is expected to be refused until anchors are measured:
python -m tests.video_variants.cli plan --matrix tests/video_variants/examples/matrix.json
```

## 8. Interface with root / lead (division of labour)

This package is the shared measurement layer only. Root still owns:

1. **Host planning & leases** — which 910A/910B host, when, with what opt-in;
   receipt `runtime.host_alias` / `card_model` / `card_count` are supplied there.
2. **Client/runtime integration** — actually submitting the request, measuring
   `submitted_unix` / `started_unix` / `finished_unix`, stage timings and
   `dit_step_rank_max_s`, and writing one receipt per POST to a directory. The
   runtime must record **`warm_uncached` vs `warm_ref_hit` explicitly**; a
   generic "cached" receipt is preserved but cannot be used in a comparison.
3. **Provenance bridge** — for a real run, the runtime hashes its artifacts with
   `provenance.sha256_file()/artifact_manifest()`, records a read-only residency
   proof with `build_no_offload_proof()` + `validate_no_offload_proof()`, writes
   `proof_for_receipt()` into `runtime.no_cpu_offload`, and sets
   `provenance.source = "live"` + `attestation_sha256`. Anything else (fixtures,
   replays, missing provenance) stays descriptive and cannot pass.
4. **First-local A/V deploy record** — run the first complete A/V deploy, hash
   the outputs on the host (`verification.file_hashes`), declare the expected
   shape and emit a deploy receipt; `cli deploy-check` reports strict
   completeness/consistency. This is a declared-unsigned deploy record, not E2E
   evidence.
5. **Media handling** — keeps media on the server, computes frame/audio hashes,
   and returns only hashes/counts plus evidence IDs. Media bytes must never be
   relayed through this harness.
6. **Quality metric extraction** — VBench/VBench‑2.0 scores, audio FAD, A/V sync
   etc. are computed elsewhere and fed in as `quality.items` pairs (one entry per
   fixed-input item) and as `per_item.metrics` for the blind report.

Suggested wiring:

```
root: run matrix (plan.py output) -> receipts/*.json + media hashes
  -> this harness: aggregate -> gates -> (quality items) -> blind make/score
  -> root: attach aggregate/gates/blind report to the GitHub Issue as evidence
```

## 9. Known limitations

- This is a measurement harness, not a statistics package: it reports exact sign
  tests and a percentile bootstrap CI, not a full mixed‑effects model. Reviewer
  effects across many raters are out of scope.
- Quality gates are only as meaningful as the pre-registered margin and item set;
  the harness will happily evaluate a badly chosen metric.
- `SUPPORTED_SECONDS` / `SUPPORTED_CONCURRENCY` are deliberately narrow
  (5/10 s, 1/2/4). Extend the constants *and* the planner together, not one side.
- p95 needs 40 samples per bucket (roadmap convention). If an experiment cannot
  afford 40 repeats, report p50/mean and say the tail is unqualified — do not
  lower the floor silently.
- Receipts are trusted for `qualified` flags only in the sense that gate logic
  refuses unexplained unqualified completions; the qualification criteria
  themselves remain the operator's contract.