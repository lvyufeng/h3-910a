# Private runtime overlay — mixed-rank Turbo LoRA (v1.0 4-step / v1.2 8-step)

**Candidate overlay, not an accepted deployment.** It teaches the deployed private
clone (vLLM 0.30.0 / Omni 0.30.0+npu) to *dynamically* activate the LightX2V Turbo
adapters by request. Nothing here launches a server, loads weights from the network,
or touches an NPU. Validation is done by the staging owner.

## Why an overlay instead of the composer

Runtime LoRA adds the low-rank term to each **activation**; the offline composer
materialises `f32(W) + scale·f32(B)@f32(A)` and stores F16 weights. The two are
different arithmetic paths: measured on 8×910A, the native Q block differs in
109484/229376 words at max `2⁻⁹` (= 2 F16 ulp). Only dynamic activation reproduces
the reference runtime arithmetic, so the overlay is the candidate; the composer
stays as a loading/audit path.

## Grounded in code, not in a validator

All semantics are transcribed from **public commit `8656334235`**. The overlay was
checked against the owner's source-only audit copy:

* `new/lora.py` SHA-256 `77cadbd7790a486b381753da69716750084553646fc4606d48b14396672be170`
  = the announced public SHA (verified);
* every deployed file matches its literal digest (`manifest.AUDIT_DIGESTS`);
* **one conflict is surfaced, not hidden**: the owner quoted pipeline prefix
  `b4e071b…`, but `pipeline_old.py` digests to `f4be02f3…`. The report marks it
  `quoted_prefix_conflicts`; do not call that copy "verified" for the pipeline.

`python3 -m runtime_overlay.delta_report` prints the capability delta with file/line
evidence:

| capability | deployed (old) | public (new) | overlay |
|---|---|---|---|
| v1.0 4-step / 5 sigma, shift 6-3, alpha 128 | yes | yes | reuses |
| v1.2 8-step / 9 sigma, shift **12**-3 | **no** (768p always 6.0) | yes | wraps `parse_turbo_filename` |
| 312 rank-128 pairs, fc1 gate/up packing | yes | yes | reuses deployed `_pack_h3_turbo_fc1` |
| 51 rank-16 AdaLN pairs, per-pair alpha 16 | **no** | yes | replaces loader |
| mixed rank (128 main / 16 AdaLN) | **no** | yes | per-layer override |
| `require_adaln` / `.alpha` tensors / `_TurboTensors` | **no** | yes | in `convert.py` |

## Mixed rank: what the code proves and what it does not

`lora_model_old.py` builds every layer with
`LoRALayerWeights.from_config(module_name, peft_helper)` (rank = global PEFT `r`)
and `LoRAModel(..., peft_helper.r, loras)` keeps one global rank. A rank-16 AdaLN
pair therefore **must** be overridden after construction; the overlay sets
`rank=16, lora_alpha=16, scaling=1.0` per AdaLN module and leaves the global rank
128. Tensor consistency (`rank == A.shape[0] == B.shape[1]`) then holds by
construction — but **kernel/buffer acceptance is not provable from these files**,
so it is an on-host assertion, not a claim:

1. every `weights.rank == lora_a.shape[0] == lora_b.shape[1]`;
2. `set(ranks) == {128, 16}` and `lora_model.rank == 128`;
3. after the LoRA manager packs buffers, AdaLN A/B are zero-padded to max rank,
   not rejected;
4. one 8-step forward runs finite and the pipeline's sigma points equal
   `minimax_h3_time_shift_sigmas(8, 12)`.

The clone's own native path asserts one uniform metadata rank, so its shipped tests
never exercise mixed rank. `delta_report` lists these checks instead of asserting
"supported".

## Pipeline call-site binding (easy to miss)

`pipeline_old.py:122` does `from .lora import TurboSpec, load_minimax_h3_turbo_lora`.
Patching only the lora module would leave the pipeline calling the **old function**
(its global is a bound copy). `install(lora_module, pipeline=pipeline_module)`
replaces both bindings and `uninstall()` restores both; the proof tests this
explicitly.

## Commands

```bash
cd artifacts/deploy/variants/lightx2v

# 1) CPU proof — no torch, no vLLM, no weights (what is verified here)
python3 -m runtime_overlay.proof            # 224 checks, exit 0

# 2) literal-SHA + capability delta against the audit copy (read-only)
python3 -m runtime_overlay.delta_report \
  --audit-dir /private/tmp/h3-overlay-321-source.8CR79RRC \
  --json /tmp/overlay_delta.json

# 3) on staging: capability matrix of the installed runtime
python3 -m runtime_overlay.probe --json /tmp/overlay_probe.json   # 0 ready / 2 blocked / 3 off-host

# 4) on staging: real artifact CPU smoke (real safe_open + real manager, no device)
python3 -m runtime_overlay.smoke_cpu \
  --artifact /path/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors \
  --json /tmp/overlay_smoke.json
```

Install in-process (server side, before serving requests):

```python
from runtime_overlay import overlay
import vllm_omni.diffusion.models.minimax_h3.lora as lora
import vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 as pipeline

overlay.install(lora, pipeline=pipeline)   # raises CapabilityError, lists missing symbols
try:
    ...                                    # serve requests: adapter activates per lora_int_id
finally:
    overlay.uninstall()
```

## Files

| file | role |
|---|---|
| `mapping.py` | pinned constants, filename→contract, raw→native mapper, target sets |
| `convert.py` | artifact validation → manager tensors + alpha/adaln facts (ops-agnostic) |
| `overlay.py` | install/uninstall; replaces loader, wraps parser, rebinds pipeline |
| `probe.py` | on-host capability matrix, fail-closed |
| `manifest.py` | literal SHA-256 pins + audit verification; prefix-only is never "verified" |
| `delta_report.py` | old-vs-new capability delta with code evidence + mixed-rank grounding |
| `smoke_cpu.py` | staging CPU smoke over the real artifact and manager |
| `proof.py` | CPU proof (meta tensors + stub module + numeric fc1 swap) |

## Known gaps / handoff

* Device path (NPU, Punica) unproven: requires the on-host checks above.
* `lora_model_old.from_lora_tensors` calls `parse_fine_tuned_lora_name` with the
  `WeightsMapper`; whether the deployed vLLM strips the `.default` adapter segment
  must be confirmed by the staging smoke (the overlay's names already drop it).
* `base_schedule` must stay unpinned; the request guard rejects omitted
  steps/shift because upstream defaults to 50 steps.
* No production/runtime access, no remote writes, no launches; scope is
  `artifacts/deploy/variants/lightx2v/` only.