"""Pinned, independently named community H3 candidates (not enabled services).

Only JSON metadata was fetched to the development machine. Whole-file LFS SHA
checks happen on the explicitly designated Linux preparation server. Headers are
facts about the selected artifacts, not guesses based on their filenames.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources"
BASE_REPO = "MiniMaxAI/MiniMax-H3"
BASE_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"
COMFY_REVISION = "14b05228cef127ce529bc0c08660770d4af3e9a8"
LARRY_NODE_REVISION = "4274783a23afcfdbea3b4876cb79effd6c510785"
PREFIX = "model.diffusion_model."
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4}
ARCH = {
    "hidden_size": 5376, "num_layers": 50, "token_refiner_num_layers": 2,
    "num_attention_heads": 56, "attention_head_dim": 128, "ffn_hidden_size": 14336,
    "latents_dim": 24, "audio_latents_dim": 32, "patch_size": [1, 2, 2],
    "text_dim": 5120, "timestep_input_dim": 256, "time_embed_hidden_size": 5376,
    "time_embed_dim": 2688, "adaln_out_features": 96768,
    "final_adaln_out_features": 10752, "rope_inv_freq_len": 16,
    "norm_eps": 1e-5, "qk_norm_eps": 1e-5, "final_norm_eps": 1e-5,
}


@dataclass(frozen=True)
class Release:
    alias: str
    repository: str
    revision: str
    filename: str
    sha256: str
    size: int
    header_file: str
    header_sha256: str
    partition: str
    tasks: tuple[str, ...]
    operation: str

    def as_dict(self):
        return asdict(self)


SINGULARITY = Release(
    "minimax-h3-singularity-v2-ref2va",
    "WarmBloodAban/Minimax-h3_Singularity",
    "1259cf16cd0b655ba691a32fb46a409142762972",
    "Minimax-h3_Singularity_ref2va_v2_bf16.safetensors",
    "38a30cbf0f29fe143a9a8f3508136b8d437b7b8f71ec93a74fed8bea3333c739",
    66280498488, "singularity_v2_bf16.header.json",
    "9b58929baad4d58af1134805b7416fcbac46cc8c0decd87dcf93f74512840e4a",
    "Ref2VA", ("ref2va",), "full-checkpoint",
)
LARRY = Release(
    "minimax-h3-larry-v4-600-ema-fl2va",
    "larryvrh/MiniMax-H3-Turbo-Lora",
    "43a74557ac3f6539db8e0f2a959d03feb7a81480",
    "minimax_h3_turbo_v4_step600_ema.safetensors",
    "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3",
    779849816, "larry_v4_600_ema.header.json",
    "f1b978c0e206055e214980ee5273eaafb6839b0c2ce417287a094254c23fcb4d",
    "FL2VA", ("t2va", "fl2va"), "offline-merge",
)
RELEASES = {r.alias: r for r in (SINGULARITY, LARRY)}


def release(alias):
    try:
        return RELEASES[alias]
    except KeyError as exc:
        raise ValueError(f"Unknown independent community alias: {alias}") from exc


def pinned_header(which: Release):
    data = (SOURCES / which.header_file).read_bytes()
    if hashlib.sha256(data).hexdigest() != which.header_sha256:
        raise ValueError("Bundled artifact header does not match its source pin")
    return json.loads(data)


def specs(header):
    return {k: (v["dtype"], tuple(v["shape"])) for k, v in header.items() if k != "__metadata__"}


def validate_header(header, which: Release):
    expected = pinned_header(which)
    if header != expected:
        # Includes metadata, offsets, complete keyset, dtypes and shapes.
        raise ValueError(f"{which.alias}: header differs from the exact pinned artifact")
    return specs(header)


def native_specs():
    """535 native-shaped keys, from the actual unpruned Singularity header."""
    result = {}
    for name, entry in pinned_header(SINGULARITY).items():
        if name == "__metadata__":
            continue
        if not name.startswith(PREFIX):
            raise ValueError(f"Unexpected checkpoint prefix: {name}")
        result[name[len(PREFIX):]] = (entry["dtype"], tuple(entry["shape"]))
    if len(result) != 535:
        raise ValueError("Expected the exact 50-block, 2-refiner unpruned trunk")
    return result


def adapter_pairs():
    entries = specs(pinned_header(LARRY))
    result = {}
    for name, (dtype, shape) in entries.items():
        if not name.endswith(".lora_A.weight"):
            continue
        module = name[:-len(".lora_A.weight")]
        bname = module + ".lora_B.weight"
        bdtype, bshape = entries[bname]
        if dtype != bdtype or dtype != "BF16" or len(shape) != 2 or len(bshape) != 2 or shape[0] != bshape[1]:
            raise ValueError(f"Invalid pinned LoRA pair: {module}")
        base_shape = native_specs()[module + ".weight"][1]
        if base_shape != (bshape[0], shape[1]):
            raise ValueError(f"LoRA pair disagrees with the base shape: {module}")
        result[module + ".weight"] = {"a": name, "b": bname, "rank": shape[0],
                                     "alpha": shape[0], "scale": 1.0}
    if len(result) != 259 or len(entries) != len(result) * 2:
        raise ValueError("Expected exactly 259 paired native-layout LoRA modules")
    return result


def topology_plan(alias, steps=None):
    selected = release(alias)
    if selected is LARRY:
        steps = 6 if steps is None else steps
        if type(steps) is not int or not 4 <= steps <= 8:
            raise ValueError("Larry v4 source recommends 4..8 evaluations, default 6")
    elif steps is not None:
        raise ValueError("Singularity is not a few-step model: supply the native Ref2VA schedule at runtime, not a Turbo default")
    return {
        "release": selected.as_dict(), "base_repository": BASE_REPO,
        "base_revision": BASE_REVISION, "architecture": ARCH,
        "transformer_tensors": 535, "fp32_tensors_preserved": 13,
        "output_non_island_dtype": "F16", "fp16_conversion_is_numeric_candidate": True,
        "source_qkv_layout": "contiguous [Q_all,K_all,V_all]" if selected is SINGULARITY else "native grouped base; contiguous Comfy LoRA B",
        "destination_checkpoint_qkv_layout": "per-head [Q_h,K_h,V_h] (native loader regroups to contiguous runtime)",
        "fc1_layout": "gate first; no Diffusers swap",
        "lora_pairs": len(adapter_pairs()) if selected is LARRY else 0,
        "adaln_lora_pairs": 51 if selected is LARRY else 0,
        "rank64_pairs": 208 if selected is LARRY else 0,
        "rank16_pairs": 51 if selected is LARRY else 0,
        "sampler": "pinned Larry standalone dual-clock Euler" if selected is LARRY else "native Ref2VA; no acceleration LoRA attached",
        "evaluations": steps, "video_shift": 12.0, "audio_shift": 3.0,
        "strength": 1.0 if selected is LARRY else None,
        "merge_not_activation_bypass_equivalence": selected is LARRY,
        "parallel_plan": {"world_size": 8, "dit_tp": 2, "dit_usp": 4, "encoder_tp": 8,
                          "hccs_islands": [[0, 1, 2, 3], [4, 5, 6, 7]],
                          "physical_groups_measured": False},
        "runtime_cpu_weight_offload": False, "service_enabled": False, "npu_validated": False,
        "remaining_gates": [
            "Verify full LFS SHA and all base shard hashes on designated Linux staging host",
            "Run explicit 910A FP16 conversion precision / range checks; no BF16 or clipping fallback",
            "Bind native TP-aware loader and prove actual TP/USP/encoder shards, physical groups and no CPU offload",
            "Bind correct velocity contract; prove audio clock is applied exactly once and expected actual evaluations",
            "Validate task-specific conditioning, complete decoded stereo audio/video and blind quality",
            "Measure cold/warm rank-max latency, HBM and 5s/10s throughput before service registration",
        ],
    }
