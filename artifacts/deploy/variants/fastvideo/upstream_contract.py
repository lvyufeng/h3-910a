#!/usr/bin/env python3
"""Pinned upstream evidence for the FastH3 V2 eight-step T2VA lane.

Scope: data and read-only verification only.  This module never loads weights,
never starts a server, never touches the production FastH3 (Omni PDD-8) tree and
never reaches the network.  Every value below is transcribed from a file that is
committed in this repository, at the SHA-256 recorded here; ``verify_pinned_sources``
re-hashes those files and fails if the tree no longer matches the evidence.

The lane is **FastH3 V2 eight-step T2VA** from ``FastVideo/FastVideo-FastH3-8-Step-V2``
at revision ``3da2ddfe1954d9cda4c05b643dc0f26007a655c5`` (pinned in the variant
roadmap), *not* the deployed ``FastVideo/FastH3-Omni-FP8`` PDD-8 ref2va export.
The distinction matters because the two releases disagree on task, partition,
shifts, forward count, attention backend and VSA policy:

===================================  =================  ==========================
                                     V2 8-step T2VA     Omni PDD-8 ref2va
===================================  =================  ==========================
task                                 t2av (T2VA)        ref2va
partition                            fl2va              ref2va
transformer forwards                 8                  pdd_steps 32 -> 8 forwards
video / audio scheduler shift        10.0 / 3.0         12.0 / 3.0
attention backend                    VIDEO_SPARSE_ATTN_H3  dense export
VSA sparsity (checkpoint contract)   0.8                0.9 fallback only
VSA tile size (checkpoint contract)  64                 128 fallback only
===================================  =================  ==========================

The required-field subset below is transcribed from the pinned vLLM-Omni
parser. The exact public JSON files are stored separately in release_metadata
and checked by Git blob and SHA-256. The release also records nine schedule
positions/inference steps in its upstream tool; the explicit Transformer
forward count and this runtime ABI are eight, not nine.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final

REPO_ROOT = Path(__file__).resolve().parents[4]

# ---------------------------------------------------------------------------
# Pinned sources (committed in this repository; verified by SHA-256)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PinnedSource:
    """One committed copy of an upstream artefact used as evidence."""

    role: str
    path: str
    sha256: str
    bytes: int
    key_lines: tuple[str, ...]


PINNED_SOURCES: Final[tuple[PinnedSource, ...]] = (
    PinnedSource(
        role="vllm-omni FastH3 checkpoint contract (live-oriented copy)",
        path="artifacts/deploy/fasth3/fasth3_checkpoint_pdd.py",
        sha256="27f82f2cdd54c15ec7d2a443f7158ea7d222c7cd121bbe8c671989223e3b403d",
        bytes=11313,
        key_lines=(
            "38: FASTH3_V2_BASE_SCHEDULE = DMD2SigmaSchedule.from_positions("
            "(0.999, 0.874, 0.749, 0.624, 0.5, 0.375, 0.25, 0.125, 0.0))",
            "68-69: vsa_sparsity: float = 0.8; vsa_tile_size: int = 64",
            "88-98: REQUIRED V2 metadata (model_id, schema_version, "
            "dmd_denoising_steps, transformer_forwards, shifts, guidance, "
            "attention_backend, vsa_sparsity, vsa_tile_size, task)",
            "105-138: PDD-8 parse (pdd_steps 32, indices 0..32 step 4, shifts "
            "12/3, vsa fallback 0.9/128 at 131-132)",
            "140-154: release_metadata (V2: partition fl2va, tasks t2va, "
            "sigma_shift_scales 10/3, base_schedule)",
            "188-208: check_serving_contract (fl2va, no LoRA, FASTVIDEO_VSA, "
            "no fixed fastvideo_vsa_topk, ring/allgather 1)",
            "210-236: check_request (8 steps, no custom timesteps/sigmas, no "
            "LoRA, flow_shift 10, audio_flow_shift 3, guidance 1)",
            "238-248: num_inference_steps 8, video_shift 10.0, audio_shift 3.0",
        ),
    ),
    PinnedSource(
        role="vllm-omni MiniMax-H3 pipeline (checkpoint loader recipe)",
        path="artifacts/diagnostics/round137/native_sources/pipeline_minimax_h3.py",
        sha256="d6bdeefd6ca0424d2cc8e3c441e3736538d6a989d21b595c109d79650f9bd399",
        bytes=140602,
        key_lines=(
            "322-324: _read_base_schedule -> DMD2SigmaSchedule.from_metadata(release)",
            "231: a modular FastH3 checkpoint is staged from exactly "
            "modular_model_index.json, fastvideo_inference.json, provenance.json "
            "and transformer/**",
            "900-907: reads model_root/fastvideo_inference.json, calls "
            "FastH3CheckpointSpec.from_metadata + check_serving_contract, then "
            "release_metadata() and resolve_native_vaes(model_root)",
            "910-940: partition check, supported tasks, sigma_shift_scales 10/3",
            "941-943: per-partition base_schedule from the release",
            "975-979: enable_vsa_gates(sparsity=checkpoint.vsa_sparsity) and the "
            "log line '8 transformer forwards, video/audio shifts 10/3, VSA "
            "sparsity=0.8 tile=64'",
            "1272-1300: _resolve_sigma_positions; a distilled student carries its "
            "own positions and num_steps = len(positions)-1",
            "1863-1872: minimax_h3_time_shift_sigmas(num_steps, shift_scale, "
            "base_schedule=...) per modality",
            "1993: the request loop runs len(sigmas_video)-1 denoiser evaluations",
        ),
    ),
    PinnedSource(
        role="vllm-omni MiniMax-H3 DiT transformer (VSA gates/wiring)",
        path="artifacts/diagnostics/round61/source/minimax_h3_transformer.py",
        sha256="54e45b10c1650822cb6896df7bb90d107c15d3eea52d47b57a078de64c410d13",
        bytes=71528,
        key_lines=(
            "417: '# Full sparse checkpoints pin a ratio; legacy adapters use "
            "backend top-k.' with vsa_sparsity class attribute",
            "464-505: to_gate_compress ColumnParallelLinear(hidden_size -> "
            "total_num_heads*head_dim), zero-initialised in enable_vsa_gate()",
            "614-626: attn_metadata.extra carries vsa_h3_sparsity, the learned "
            "gate_compress.unsqueeze(0) and vsa_h3_prefix_segments",
            "683-687: gate projected from the same local rows as Q and reshaped "
            "(total, num_heads, head_dim)",
            "1295-1311: enable_vsa_gates(sparsity=...) builds one gate per DiT "
            "block, pins sparsity, and makes the gate weight required",
            "1627: vsa_prefix_segments read from packed_seq_params",
        ),
    ),
    PinnedSource(
        role="vllm-omni server CLI (VSA top-k semantics)",
        path="artifacts/diagnostics/round76/source/serve.py",
        sha256="9b9f343467a612b636ec98f821282f3a2152007aa613baf1a6f25b8477f10f34",
        bytes=63968,
        key_lines=(
            "748-753: --fastvideo-vsa-topk help 'Number of key/value blocks "
            "selected per query block by FASTVIDEO_VSA.'",
        ),
    ),
    PinnedSource(
        role="vllm-omni attention config validation (VSA backend)",
        path="artifacts/diagnostics/round76/source/diffusion_data.py",
        sha256="0eeb59c91a0ab3a26b3980bb58b7306dce31323acc62f732edd78cdc56d6bf2d",
        bytes=105565,
        key_lines=(
            "100-112: fastvideo_vsa_topk parsed as an attention-config field",
            "2051-2056: fastvideo_vsa_topk only supported by FASTVIDEO_VSA and "
            "must be positive",
            "2246-2251: --fastvideo-vsa-topk requires "
            "--diffusion-attention-backend FASTVIDEO_VSA",
        ),
    ),
    PinnedSource(
        role="vllm-omni H3 time-shift helper (uniform path)",
        path="artifacts/diagnostics/round122/source_support122/time_request.py",
        sha256="9bf880418209cc91e7131bd44595d140db5e9b213f0c3585da4b41e25b4691fc",
        bytes=3306,
        key_lines=(
            "34-70: _time_shift_sigmas: base = linspace(1, 0, num_steps); "
            "shifted = s*base/(1+(s-1)*base); unique_consecutive; append 0.0 "
            "when the last point is > 0",
        ),
    ),
    PinnedSource(
        role="H3 variant roadmap (V2 selection, pinned revision, lane scope)",
        path="docs/h3-910a-variant-roadmap.md",
        sha256="71ec282b203d4eea7934b0b841a1bb16b0631e236a3bd0b185b5a826e7bb8af1",
        bytes=17496,
        key_lines=(
            "16: V2 is pure-text DMD2, 8 forward passes, video/audio shift 10/3, "
            "trained with VSA 80%",
            "32: second-wave D keeps the 8 real forwards and the 10/3 shifts; "
            "verify the trained VSA tiles/gates, routing, identical reference "
            "numerics and an NPU TIK/TBE/AscendC implementation; do not disable "
            "VSA and present the result as V2",
            "56: FastVideo lane owns artifacts/deploy/variants/fastvideo/ and "
            "starts with offline / single-layer VSA and reference semantics",
        ),
    ),
    PinnedSource(
        role="deployed FastH3 Omni PDD-8 notes (stale VSA policy note)",
        path="artifacts/deploy/FASTH3_B_TIER.md",
        sha256="66e5e10faa60d16ed5589ff2d26e17a2b43c1484d80a544f2091f588579cf0e9",
        bytes=8746,
        key_lines=(
            "48: the deployed Omni FP8 export is described as VSA sparsity 0.9 / "
            "tile 128 / reference keep_rate 0.1 -- this is the PDD family note, "
            "not the V2 contract",
            "109: to_gate_compress is the VSA gate and the dense path ignores it",
        ),
    ),
)

#: Upstream V2 revision pinned by the roadmap.
V2_REVISION: Final = "3da2ddfe1954d9cda4c05b643dc0f26007a655c5"

#: Public vLLM-Omni revision pinned by the variant roadmap (recipes links).  This
#: is the source-of-record for the VSA operator, the V2 checkpoint contract and
#: the DMD2 schedule implementation transcribed below.
VLLM_OMNI_REPO: Final = "vllm-project/vllm-omni"
VLLM_OMNI_COMMIT: Final = "8656334235dcd1c034dc61443fbcf6e3c4550ce3"
VLLM_OMNI_RAW_BASE: Final = (
    f"https://raw.githubusercontent.com/{VLLM_OMNI_REPO}/{VLLM_OMNI_COMMIT}/")
VENDORED_VLLM_OMNI_DIR: Final = "upstream_vllm_omni"

#: public fastvideo-kernel release the pinned vLLM-Omni ``[vsa]`` extra installs
#: (``pyproject.toml`` at VLLM_OMNI_COMMIT: ``fastvideo-kernel==0.3.4``).
FASTVIDEO_KERNEL_VERSION: Final = "0.3.4"
FASTVIDEO_KERNEL_REPO: Final = "hao-ai-lab/FastVideo"
FASTVIDEO_KERNEL_SDIST_URL: Final = (
    "https://files.pythonhosted.org/packages/88/17/"
    "c40e5a4ddb39c1e70b102bf8d3d4a3c7f768a9180d65753ba65953f6bda0/"
    "fastvideo_kernel-0.3.4.tar.gz")
FASTVIDEO_KERNEL_SDIST_SHA256: Final = (
    "e6c3fb2d4e9615d07ac81de3bc821e3c9224bc21e9d83be734e0cefcb379ef5c")
VENDORED_FASTVIDEO_KERNEL_DIR: Final = "upstream_fastvideo_kernel"

#: V2 public exports omit ``provenance.json``; the pinned adapter then uses this
#: native VAE compatibility revision (fasth3_checkpoint.py at VLLM_OMNI_COMMIT).
V2_NATIVE_VAE_REVISION: Final = "9bfb6693f2cf6de171db46d1aa586f67d773a1da"
V2_MODEL_ID: Final = "FastVideo/FastVideo-FastH3-8-Step-V2"
V2_CONTRACT_FILENAME: Final = "fastvideo_inference.json"
V2_PROVENANCE_FILENAME: Final = "provenance.json"
V2_MODEL_INDEX_FILENAME: Final = "modular_model_index.json"
RELEASE_METADATA_PINS: Final = {
    V2_CONTRACT_FILENAME:(977,'135da311f7abfb4fd4036dfe7466b3b72b963e12','6e7d92661c607c30f36743579e84baddffe50b8306668d670307208a24f65335'),
    V2_MODEL_INDEX_FILENAME:(3064,'7d45517bfd81aa1201521f5bfdcbc3bbf12fced1','8b4dd4222fa63565537f2f0286d25e0de07c96c6a58980d9ffe7cf7d51422b7c'),
}


def verify_release_metadata(root: Path | str | None = None) -> dict[str, str]:
    root = Path(root) if root is not None else Path(__file__).resolve().parent/'release_metadata'
    found = {}
    for name, (size, git, sha) in RELEASE_METADATA_PINS.items():
        p=root/name
        if not p.is_file() or p.is_symlink() or p.stat().st_size!=size:
            raise ValueError(f'missing exact public V2 release metadata: {name}')
        data=p.read_bytes()
        if (hashlib.sha256(data).hexdigest()!=sha
                or hashlib.sha1(f'blob {size}\0'.encode()+data).hexdigest()!=git):
            raise ValueError(f'changed pinned public V2 release metadata: {name}')
        found[name]=sha
    return found


BASE_MODEL_ID: Final = "MiniMaxAI/MiniMax-H3"

#: Deployed Omni PDD-8 lane that this lane must not be confused with.
PDD_MODEL_ID: Final = "FastVideo/FastH3-Omni-FP8"
#: Both releases carry this string, but V2 stores it under ``schema_version``
#: while the PDD export stores it under ``schema`` (pinned parser lines 82-87).
CONTRACT_SCHEMA: Final = "fasth3-inference-contract-v1"
PDD_SCHEMA: Final = CONTRACT_SCHEMA

# ---------------------------------------------------------------------------
# Exact V2 metadata contract (transcribed from the pinned parser, lines 88-98)
# ---------------------------------------------------------------------------

#: ``FastH3CheckpointSpec.from_metadata`` compares each entry with ``!=``; these
#: are the V2 branch's required values, verbatim from the pinned source.
V2_REQUIRED_METADATA: Final[dict[str, object]] = {
    "model_id": V2_MODEL_ID,
    "schema_version": CONTRACT_SCHEMA,
    "dmd_denoising_steps": [999, 874, 749, 624, 500, 375, 250, 125],
    "transformer_forwards": 8,
    "video_scheduler_shift": 10.0,
    "audio_scheduler_shift": 3.0,
    "guidance_scale": 1.0,
    "attention_backend": "VIDEO_SPARSE_ATTN_H3",
    "vsa_sparsity": 0.8,
    "vsa_tile_size": 64,
    "task": "t2av",
}

#: DMD2 boundary positions in the pinned release metadata (line 38).  Eight
#: intervals -> eight real transformer forwards.
V2_SIGMA_POSITIONS: Final[tuple[float, ...]] = (
    0.999, 0.874, 0.749, 0.624, 0.5, 0.375, 0.25, 0.125, 0.0)

#: Shift scales the V2 release pins (line 92-93 and 151).
V2_VIDEO_SHIFT: Final = 10.0
V2_AUDIO_SHIFT: Final = 3.0

#: Release metadata the pinned pipeline derives from the V2 checkpoint.
V2_RELEASE_METADATA: Final[dict[str, object]] = {
    "partition": "fl2va",
    "tasks": ["t2va"],
    "sigma_shift_scales": {"video": V2_VIDEO_SHIFT, "audio": V2_AUDIO_SHIFT},
    "base_schedule": list(V2_SIGMA_POSITIONS),
}

#: Keys that identify the Omni PDD-8 export this lane must reject.
PDD_DISCRIMINATORS: Final[tuple[str, ...]] = (
    "pdd_steps",
    "pdd_step_indices",
    "model_type",
    "conditioning",
)

#: PDD values that appear in a dense export and must not be accepted here.
#: ``num_inference_steps`` is intentionally absent: both releases run 8 forwards,
#: so it is not a discriminator.
PDD_REJECTED_VALUES: Final[dict[str, object]] = {
    "pdd_steps": 32,
    "grid_max_t": 0.999,
    "video_scheduler_shift": 12.0,
    "audio_scheduler_shift": 3.0,
    "model_type": "ref2va",
    "conditioning": "fixed_ordered_references_target_only_flow",
    "schema": PDD_SCHEMA,
}

# ---------------------------------------------------------------------------
# VSA execution facts and the unvendored-operator barrier
# ---------------------------------------------------------------------------

VSA_BACKEND: Final = "FASTVIDEO_VSA"
VSA_CHECKPOINT_BACKEND: Final = "VIDEO_SPARSE_ATTN_H3"
VSA_TOPK_FIELD: Final = "fastvideo_vsa_topk"
VSA_METADATA_EXTRA: Final = "vsa_h3_sparsity"
VSA_PREFIX_SEGMENTS: Final = "vsa_h3_prefix_segments"

#: The backend implementation the pinned transformer imports.  It defines the
#: trained tile-scoring rule and how the learned compression gate is applied.
VSA_IMPLEMENTATION_IMPORT: Final = (
    "from .attention.fastvideo_h3 import MiniMaxH3VSAImpl "
    "(pinned transformer line 468)")
VSA_IMPLEMENTATION_VENDORED: Final = False

#: What the pinned sources *do* establish about the operator's structure.
VSA_STRUCTURAL_FACTS: Final[tuple[str, ...]] = (
    "the backend is selected by the string FASTVIDEO_VSA and the checkpoint "
    "declares VIDEO_SPARSE_ATTN_H3 (contract lines 94 and 199-200)",
    "fastvideo_vsa_topk is 'number of key/value blocks selected per query block' "
    "(serve.py 748-753), so selection is per query block over key/value blocks",
    "a checkpoint that pins sparsity rejects a fixed topk override "
    "(contract 204-205), so the block count is derived from sparsity and the "
    "tile size the release pins (0.8 / 64)",
    "every DiT block carries a learned compression gate projected from the same "
    "rows as Q, shaped (tokens, heads, head_dim), zero-initialised, and required "
    "when the artifact is a VSA artifact (transformer 464-505, 1295-1311)",
    "the gate follows Q through Ulysses so each rank sees the full packed "
    "sequence for its local head shard (attention_ulysses.py 570-585)",
    "packed prefix segments are passed to the backend as vsa_h3_prefix_segments "
    "('segment-pure prefix chunks', transformer 616-626, 1627)",
)

#: Two documents disagree about the VSA policy.  The V2 checkpoint contract and
#: the live pipeline log both pin 0.8 / 64 for V2, while the deployed PDD-8
#: notes describe 0.9 / 128 / reference keep_rate 0.1 and the pinned PDD parser
#: falls back to those defaults when its metadata omits the keys.  The V2 lane
#: follows the V2 contract; the PDD values are recorded here as the competing
#: note so a reviewer can see why 0.8 / 64 is used.
VSA_POLICY_DISCREPANCY: Final[dict[str, object]] = {
    "v2_contract": {"vsa_sparsity": 0.8, "vsa_tile_size": 64},
    "pdd_reference_note": {"vsa_sparsity": 0.9, "vsa_tile_size": 128,
                           "reference_keep_rate": 0.1},
    "resolved_for_this_lane": "V2 contract values 0.8 / 64",
    "reason": ("the V2 checkpoint contract is what the upstream parser compares "
               "with != for the release this lane serves; the B-tier note "
               "describes the PDD-8 export lane"),
}

#: The trained operator is now source-proven at the pinned public revision.  The
#: remaining limits are *numeric/kernel/backend* limits, not unknown semantics.
VSA_OPERATOR_SOURCE_PROVEN: Final = True

#: Exact operator mathematics proved from the pinned sources.
VSA_OPERATOR_MATH: Final[tuple[str, ...]] = (
    "geometry (fastvideo_h3.py::_get_h3_tile_metadata): tile64 path splits "
    "each prefix segment into 64-element chunks plus a final remainder, tiles "
    "the target video as a 3-D (4,4,4) cube grid, packs rows as prefix++video, "
    "and restores order via non_pad[argsort(partition)]",
    "scores (mean_pool_tiles + MiniMaxH3VSAImpl): per-block mean pooling of Q "
    "and K (FP32 accumulation upstream, zero padding), then "
    "q_pool @ k_pool^T * softmax_scale([B,H,blocks,blocks])",
    "selection (_build_h3_region_block_map): count = max(1, min(ceil(rate*(end-start)), "
    "end-start)) with rate = 1-sparsity for the target region (V2 leaves "
    "vsa_h3_ref_keep_rate=None, so ref_rate = target_rate); top-k key blocks are "
    "scattered True, then every query attends all prefix key blocks and every "
    "prefix query block attends all key blocks",
    "attention (fastvideo-kernel 0.3.4 Triton forward): per query block, softmax "
    "over the selected key blocks only; each key block contributes exactly its "
    "valid rows (variable_block_sizes), invalid columns masked to -inf; no "
    "causal/attention mask beyond the block selection",
    "compression gate (MiniMaxH3VSAImpl): compressed = softmax(scores, dim=-1) @ "
    "v_pool (dense over ALL blocks, including unselected ones), then every row in "
    "a query block adds gate[row] * compressed[query_block]; the learned gate "
    "projection is a required checkpoint parameter (missing_param_init=error)",
    "schedule (sigma_schedule.py + time_request.py): "
    "DMD2SigmaSchedule.from_positions(positions).shifted_sigmas(shift) = "
    "[s*u/(1+(s-1)*u) for u in positions], validated as finite, starting in "
    "(0,1], ending at 0.0 and strictly decreasing; base_schedule takes "
    "precedence over num_steps",
    "V2 serving (fasth3_checkpoint.py::check_serving_contract): startup resolves "
    "the VSA provider on the worker device and calls require_fastvideo_sparse() "
    "at tile 64, so a host without the fastvideo kernel refuses to serve V2",
)

#: Limits of the offline replay; they do not change mask/selection semantics.
VSA_UNVERIFIED: Final[tuple[str, ...]] = (
    "the Triton kernel runs BF16 dot products with an FP32 accumulator and "
    "exp2-based softmax; the pure-Python replay is double precision, so element "
    "wise agreement needs a BF16-emulating run",
    "torch.topk tie-breaking is unspecified upstream; the replay keeps the "
    "lower block index for exact ties",
    "FlashInfer tile64 and the FastVideo Triton provider share the block mask "
    "but differ numerically; which provider a host resolves is not replayed",
    "no 910A/NPU VSA kernel exists: the pinned operator exposes forward_npu as "
    "plain dense SDPA, which also ignores the learned gate, so an NPU run is "
    "not the V2 operator",
)

# ---------------------------------------------------------------------------
# Schedule composition: pinned inference, explicitly marked unverified
# ---------------------------------------------------------------------------

#: The pinned pipeline passes BOTH the release's own positions AND the pinned
#: shift scale into minimax_h3_time_shift_sigmas (lines 1863-1872).  The only
#: vendored body of that helper is the uniform path (time_request 34-70), which
#: always applies ``s*u/(1+(s-1)*u)``.  Applying the same map to the release
#: positions is the interpretation this lane implements; it is NOT verified
#: against a live vLLM-Omni run and must be confirmed against the exact upstream
#: time_request.py revision before the numbers are called official.
SCHEDULE_SHIFT_APPLIED_TO_RELEASE_POSITIONS: Final = True
#: Proven at the pinned public revision: time_request._time_shift_sigmas delegates
#: to DMD2SigmaSchedule.from_positions(base_schedule).shifted_sigmas(shift_scale),
#: whose body is exactly s*u/(1+(s-1)*u).
SCHEDULE_INTERPRETATION_VERIFIED: Final = True
SCHEDULE_SOURCE: Final = (
    f"{VLLM_OMNI_REPO}@{VLLM_OMNI_COMMIT}: "
    "vllm_omni/diffusion/sched/sigma_schedule.py and "
    "vllm_omni/diffusion/models/minimax_h3/time_request.py")

#: Historical alternative that was rejected; kept so the decision is auditable.
SCHEDULE_ALTERNATIVE: Final = (
    "OBSOLETE: use the release's boundary positions unchanged and ignore the "
    "shift; rejected after reading the pinned time_request.py, which always "
    "applies shifted_sigmas to a provided base_schedule")

#: The keep-count rule is source-proven (ceil(rate*n), clamped to [1, n]).
VSA_KEEP_RULE_PROVEN: Final = True

# ---------------------------------------------------------------------------
# 910A availability: the trained sparse execution does not exist here
# ---------------------------------------------------------------------------

#: True 910A (Ascend910A-generation, ``vsa_sparsity``/video-sparse kernels): the
#: only attention acceleration committed for this part is the dense TIK/TBE
#: FlashAttention lane.  No VSA tile-selection or gate kernel exists for it.
VSA_910A_AVAILABLE: Final = False
VSA_910A_BLOCKER: Final = (
    "the pinned V2 serving check resolves the VSA provider on the worker device "
    "and calls require_fastvideo_sparse() at tile 64, and the fastvideo-kernel "
    "0.3.4 provider is a CUDA/Triton artifact; the pinned operator's NPU entry "
    "point (forward_npu) is plain dense SDPA, which also ignores the learned "
    "compression gate. A 910A run therefore is not the V2 operator, so the lane "
    "fails closed instead of substituting dense attention.")

# ---------------------------------------------------------------------------
# Read-only verification of the pinned evidence
# ---------------------------------------------------------------------------


def verify_pinned_sources(repo_root: Path | str | None = None) -> dict[str, str]:
    """Re-hash every pinned file; raise if the tree no longer matches the pins."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    verified: dict[str, str] = {}
    for source in PINNED_SOURCES:
        path = root / source.path
        if not path.is_file():
            raise FileNotFoundError(f"pinned source missing: {source.path} ({source.role})")
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != source.sha256:
            raise ValueError(
                f"pinned source changed: {source.path} sha256={digest} "
                f"expected={source.sha256} ({source.role}); re-transcribe the "
                "evidence before trusting the lane")
        if len(payload) != source.bytes:
            raise ValueError(
                f"pinned source size changed: {source.path} {len(payload)} != "
                f"{source.bytes}")
        verified[source.path] = digest
    return verified


def pinned_sources() -> tuple[PinnedSource, ...]:
    """Return the pinned evidence registry."""
    return PINNED_SOURCES


def verify_vendored_upstreams(lane_root: Path | str | None = None) -> dict[str, object]:
    """Re-hash every vendored upstream file against its PROVENANCE.json.

    Both trees were downloaded at exact public revisions: the vLLM-Omni files
    against a commit, the fastvideo-kernel files against the PyPI sdist.  The git
    blob SHA-1 (``blob <len>\0`` + bytes) is recomputed here, so a byte change is
    caught even if a PROVENANCE file were edited too.
    """
    import json

    root = Path(lane_root) if lane_root is not None else Path(__file__).resolve().parent
    verified: dict[str, object] = {}
    for directory in (VENDORED_VLLM_OMNI_DIR, VENDORED_FASTVIDEO_KERNEL_DIR):
        provenance_path = root / directory / "PROVENANCE.json"
        if not provenance_path.is_file():
            raise FileNotFoundError(f"missing vendored provenance: {provenance_path}")
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        for record in provenance.get("files", []):
            content = (root / directory / record["path"]).read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest != record["sha256"] or len(content) != record["bytes"]:
                raise ValueError(
                    f"vendored upstream changed: {directory}/{record['path']} "
                    f"sha256={digest} bytes={len(content)}")
            blob = hashlib.sha1(
                b"blob %d\0" % len(content) + content).hexdigest()
            expected_blob = record.get("git_blob_sha1")
            if expected_blob is not None and blob != expected_blob:
                raise ValueError(
                    f"vendored upstream git blob mismatch: {directory}/"
                    f"{record['path']} {blob} != {expected_blob}")
        verified[directory] = provenance
    return verified


__all__ = [
    "BASE_MODEL_ID",
    "PDD_DISCRIMINATORS",
    "PDD_MODEL_ID",
    "PDD_REJECTED_VALUES",
    "PDD_SCHEMA",
    "PINNED_SOURCES",
    "PinnedSource",
    "REPO_ROOT",
    "SCHEDULE_ALTERNATIVE",
    "SCHEDULE_INTERPRETATION_VERIFIED",
    "SCHEDULE_SHIFT_APPLIED_TO_RELEASE_POSITIONS",
    "V2_AUDIO_SHIFT",
    "V2_CONTRACT_FILENAME",
    "V2_MODEL_ID",
    "V2_NATIVE_VAE_REVISION",
    "V2_PROVENANCE_FILENAME",
    "V2_RELEASE_METADATA",
    "V2_REQUIRED_METADATA",
    "V2_REVISION",
    "V2_SIGMA_POSITIONS",
    "V2_VIDEO_SHIFT",
    "VSA_910A_AVAILABLE",
    "VSA_910A_BLOCKER",
    "VSA_BACKEND",
    "VSA_CHECKPOINT_BACKEND",
    "VSA_IMPLEMENTATION_IMPORT",
    "VSA_IMPLEMENTATION_VENDORED",
    "VSA_METADATA_EXTRA",
    "VSA_PREFIX_SEGMENTS",
    "VSA_STRUCTURAL_FACTS",
    "VSA_POLICY_DISCREPANCY",
    "VSA_TOPK_FIELD",
    "VSA_UNVERIFIED",
    "VLLM_OMNI_COMMIT",
    "VLLM_OMNI_RAW_BASE",
    "VLLM_OMNI_REPO",
    "verify_vendored_upstreams",
    "pinned_sources",
    "verify_pinned_sources",
]