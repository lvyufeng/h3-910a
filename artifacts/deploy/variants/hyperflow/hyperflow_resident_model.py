#!/usr/bin/env python3
"""Resident HyperFlow bridge: actual loader -> actual module tree -> paired-time forward.

This is not another shard plan. It consumes the verified plan from ``hyperflow_tp`` and the
actual model classes from ``hyperflow_torch_model`` and answers one question: can a *retained
subgraph* of the real release be materialised from the real pinned safetensors shards and run
through the **existing forward ABI** with the contract's paired ``(t, r)`` times?

* ``build_retained_subgraph`` builds the real graph on ``meta`` (zero memory), keeps the input
  and audio projections, context embedder + token refiner, both time embedders, the chosen
  transformer blocks, ``norm_out`` and both heads, then materialises only those. ``LowRankLinear``
  replacement comes from the model's own ``apply_lowrank_factors`` and the tested
  ``padded_rank_plan`` helper bridges checkpoint rank 743 to runtime rank 768 -- nothing here
  re-derives shard geometry.
* ``load_retained_weights`` streams only the retained tensors from the real pinned shards: body
  tensors take the requested BF16/FP16 dtype, the 16 FP32 islands stay ``float32``, padded-rank
  copies and the dtype census are checked; no CPU runtime offload.
* ``run_paired_forward`` drives the retained subgraph with the contract's per-step ``(t, r)``
  row plan, video + audio rows and 3-axis positions, and returns both heads.

Guards: exact ABI signature check, retained-name coverage against the real contract, shard/pin
resolution (full, or quick with the skipped shards recorded), header shape audit, padded-rank
exactness, dtype census, budget, and per-rank binding reports for 1/2/4 ranks (advancing toward
the full 47-block TP run without pretending it is done). Single process only: R323's two-rank
HCCL differences are not re-tested and no tolerance is assumed or implied.

Operator handoff: ``--plan-report`` needs no files; ``--audit`` needs the real checkpoint + pins;
``--run`` additionally needs torch and executes the retained forward on CPU; ``--self-check``
runs the mini-spec parity check where torch exists::

    python3 hyperflow_resident_model.py --plan-report --blocks 1,2 --world-sizes 1,2,4
    python3 hyperflow_resident_model.py --audit --weights-dir DIR --pins-file PINS.json \
        --blocks 1,2 --pins-mode quick
    python3 hyperflow_resident_model.py --run --weights-dir DIR --pins-file PINS.json \
        --blocks 1,2 --device cpu --body-dtype bfloat16 --tokens 4 --steps 6 --step 0 \
        --budget-mib 8192 --out /tmp/resident_forward.json
    python3 hyperflow_resident_model.py --self-check
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from hyperflow_fl2va_contract import ADALN_MODALITY_NUM, PINNED_ARCH, plan_steps
from hyperflow_torch import expected_state_dict, load_model_module, require_torch
from hyperflow_tp import REPLICATE, build_plan
from run_real_forward import (
    locate_checkpoint,
    load_pins_file,
    padded_rank_plan,
    sha256_file,
)

MIB = 1024 * 1024
EXIT_ARGS = 2
EXIT_TORCH = 3
EXIT_WEIGHTS = 6
EXIT_BUDGET = 5
EXIT_ARITHMETIC = 8

# Exact current forward ABI of HyperFlowTransformer3DModel.forward (keyword-reachable order).
EXPECTED_FORWARD_ABI: tuple[str, ...] = (
    "self", "hidden_states", "audio_hidden_states", "encoder_hidden_states", "timestep",
    "timestep_indices", "token_tags", "position_ids", "video_indices", "audio_indices",
    "text_indices", "endpoint_timestep", "return_dict",
)
RETAINED_PREFIXES: tuple[str, ...] = (
    "proj_in.", "audio_proj_in.", "context_embedder.", "token_refiner.",
    "time_embedder.", "endpoint_time_embedder.", "norm_out.", "proj_out.",
    "audio_proj_out.",
)


class ResidentError(RuntimeError):
    def __init__(self, code: int, stage: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.message = message
        self.details = details


# ---------------------------------------------------------------------------
# Torch-free: retained tensor inventory, dtype policy, shards, paired times
# ---------------------------------------------------------------------------
def kept_blocks(spec=PINNED_ARCH) -> list[int]:
    """The 47 retained blocks of the release (50 layers minus the three dropped ones)."""
    dropped = set(spec.dropped_blocks)
    return [index for index in range(spec.num_layers) if index not in dropped]


def retained_tensor_names(spec, block_indices: Sequence[int]) -> tuple[str, ...]:
    """Exact checkpoint names needed by the retained subgraph (fixed prefixes + chosen blocks)."""
    expected = expected_state_dict(spec)
    blocks = {int(index) for index in block_indices}
    if not blocks:
        raise ResidentError(EXIT_ARGS, "retained", "at least one block must be retained")
    names: list[str] = []
    for name in expected:
        if name.startswith(RETAINED_PREFIXES):
            names.append(name)
            continue
        if name.startswith("transformer_blocks."):
            index = int(name.split(".")[1])
            if index in blocks:
                names.append(name)
    missing = sorted(f"transformer_blocks.{index}" for index in blocks
                     if not any(name.startswith(f"transformer_blocks.{index}.") for name in names))
    if missing:
        raise ResidentError(EXIT_WEIGHTS, "retained", f"retained blocks absent: {missing}")
    return tuple(sorted(names))


def retained_inventory(spec, block_indices: Sequence[int], *, body_dtype: str) -> dict[str, Any]:
    """Names + dtype policy + bytes for the retained subgraph (checkpoint layout)."""
    expected = expected_state_dict(spec)
    names = retained_tensor_names(spec, block_indices)
    census: dict[str, int] = {}
    stored_bytes = 0
    fp32_islands = 0
    for name in names:
        contract = expected[name]
        dtype = "float32" if contract.role == "FP32" else body_dtype
        census[dtype] = census.get(dtype, 0) + 1
        fp32_islands += dtype == "float32"
        stored_bytes += int(np.prod(contract.shape)) * (4 if dtype == "float32" else 2)
        del contract
    return {"names": names, "tensors": len(names), "dtype_census": census,
            "fp32_islands": fp32_islands, "body_dtype": body_dtype,
            "bytes": stored_bytes, "mib": stored_bytes // MIB,
            "blocks": sorted(int(index) for index in block_indices)}


def retained_shard_binding(plan, names: Sequence[str], *, world_sizes: Sequence[int]) -> dict[str, Any]:
    """Connect the verified shard plan to the retained names (no second plan)."""
    assignment = {entry.name: entry for entry in plan.entries}
    unknown = [name for name in names if name not in assignment]
    if unknown:
        raise ResidentError(EXIT_WEIGHTS, "binding",
                            f"retained tensors not covered by the verified plan: {unknown[:8]}")
    per_size: dict[str, Any] = {}
    for size in world_sizes:
        if size != plan.world_size:
            raise ResidentError(EXIT_ARGS, "binding",
                                f"plan is TP{plan.world_size}, requested TP{size}")
        local_bytes = 0
        sharded = replicated = 0
        examples = []
        for name in names:
            entry = assignment[name]
            local_bytes += entry.rank_bytes
            if entry.policy == REPLICATE:
                replicated += 1
            else:
                sharded += 1
                if len(examples) < 4:
                    examples.append({"name": name, "policy": entry.policy,
                                     "local": list(entry.runtime_local_shape)})
        per_size[str(size)] = {
            "tensors": len(names), "sharded": sharded, "replicated": replicated,
            "bytes_per_rank": local_bytes, "mib_per_rank": local_bytes // MIB,
            "sharded_examples": examples,
        }
    return {"world_sizes": list(world_sizes), "per_size": per_size,
            "note": "runtime shapes include the rank-64 padded low-rank geometry"}


def dtype_policy(names: Sequence[str], *, body_dtype: str, spec=PINNED_ARCH) -> dict[str, Any]:
    """Exact per-tensor dtype policy for loading (FP32 islands preserved)."""
    expected = expected_state_dict(spec)
    census: dict[str, int] = {}
    islands: list[str] = []
    for name in names:
        if name not in expected:
            raise ResidentError(EXIT_WEIGHTS, "dtype", f"{name} not in the contract")
        dtype = "float32" if expected[name].role == "FP32" else body_dtype
        census[dtype] = census.get(dtype, 0) + 1
        if dtype == "float32":
            islands.append(name)
    return {"census": census, "fp32_islands": islands, "body_dtype": body_dtype}


def paired_time_batch(spec, *, text_rows: int, video_rows: int, audio_rows: int,
                      evaluations: int = 6, step: int = 0) -> dict[str, Any]:
    """Packed rows + the contract's paired ``(t, r)`` plan for one evaluation step."""
    if evaluations not in (4, 6, 8):
        raise ResidentError(EXIT_ARGS, "times", f"evaluations must be 4, 6 or 8; got {evaluations}")
    step = int(step)
    if not 0 <= step < int(evaluations):
        raise ResidentError(EXIT_ARGS, "times",
                            f"step {step} outside 0..{int(evaluations) - 1}")
    text_rows = int(text_rows)
    video_rows = int(video_rows)
    audio_rows = int(audio_rows)
    if min(text_rows, video_rows, audio_rows) < 0:
        raise ResidentError(EXIT_ARGS, "times", "row counts must be non-negative")
    text_indices = list(range(text_rows))
    video_indices = list(range(text_rows, text_rows + video_rows))
    audio_indices = list(range(text_rows + video_rows, text_rows + video_rows + audio_rows))
    sequence_length = text_rows + video_rows + audio_rows
    if sequence_length == 0:
        raise ResidentError(EXIT_ARGS, "times", "packed sequence is empty")
    plan = plan_steps(evaluations=evaluations, video_indices=video_indices,
                      audio_indices=audio_indices, num_text_tokens=text_rows)[step]
    token_tags = [0] * text_rows + [1] * video_rows + [2] * audio_rows
    if any(tag >= ADALN_MODALITY_NUM for tag in token_tags):
        raise ResidentError(EXIT_ARITHMETIC, "times", "token tag outside the modality table")
    position_ids = [[0, row // 8, row % 8] for row in range(sequence_length)]
    return {
        "sequence_length": sequence_length,
        "text_indices": np.asarray(text_indices, dtype=np.int64),
        "video_indices": np.asarray(video_indices, dtype=np.int64),
        "audio_indices": np.asarray(audio_indices, dtype=np.int64),
        "token_tags": np.asarray(token_tags, dtype=np.int64),
        "position_ids": np.asarray(position_ids, dtype=np.int64),
        "timestep": np.asarray(plan.unique_t, dtype=np.float32),
        "endpoint_timestep": np.asarray(plan.unique_r, dtype=np.float32),
        "timestep_indices": np.asarray(plan.row_indices, dtype=np.int64),
        "video_patch_dim": int(getattr(spec, "video_patch_dim", None) or (
            spec.in_channels * int(np.prod(spec.patch_size)))),
        "audio_in_channels": int(spec.audio_in_channels),
        "text_dim": int(spec.text_dim),
        "video_rows": video_rows, "audio_rows": audio_rows, "text_rows": text_rows,
        "evaluations": evaluations, "step": step, "rows": (text_rows, video_rows, audio_rows),
        "pairs": len(plan.unique_t),
    }


def resolve_needed_shards(checkpoint, names: Sequence[str]) -> dict[str, Any]:
    with open(checkpoint.index_path, "r", encoding="utf-8") as handle:
        weight_map = (json.load(handle) or {}).get("weight_map") or {}
    missing = [name for name in names if name not in weight_map]
    if missing:
        raise ResidentError(EXIT_WEIGHTS, "checkpoint",
                            f"retained tensors missing from the index: {missing[:8]}")
    shards = sorted({weight_map[name] for name in names})
    paths = [os.path.join(checkpoint.root, shard) for shard in shards]
    absent = [path for path in paths if not os.path.isfile(path)]
    if absent:
        raise ResidentError(EXIT_WEIGHTS, "checkpoint", f"shard files missing: {absent}")
    return {"shards": shards, "paths": paths,
            "bytes": sum(os.path.getsize(path) for path in paths)}


def verify_files(checkpoint, needed: Mapping[str, Any], pins: Mapping[str, str], *,
                 pins_mode: str = "quick") -> dict[str, Any]:
    """Config+index hashes always; shard hashes in ``full`` mode (skips recorded explicitly)."""
    files = [checkpoint.config_path, checkpoint.index_path]
    if pins_mode == "full":
        files.extend(needed["paths"])
    results, ok, verified_bytes = [], True, 0
    for path in files:
        name = os.path.basename(path)
        expected = pins.get(name)
        if expected is None:
            results.append({"file": name, "verified": None, "reason": "no pin entry"})
            ok = False
            continue
        actual = sha256_file(path)
        matches = actual == expected
        ok = ok and matches
        verified_bytes += os.path.getsize(path)
        results.append({"file": name, "verified": matches, "bytes": os.path.getsize(path)})
    report = {"ok": ok, "pins_mode": pins_mode, "files": results,
              "verified_bytes": verified_bytes,
              "shard_hashes_verified": pins_mode == "full",
              "shard_hashes_skipped": ([] if pins_mode == "full"
                                       else [os.path.basename(p) for p in needed["paths"]])}
    if not ok:
        raise ResidentError(EXIT_WEIGHTS, "pins", "pinned SHA verification failed",
                            verification=report)
    return report


def header_audit(checkpoint, needed: Mapping[str, Any], names: Sequence[str],
                 spec) -> dict[str, Any]:
    """Header-only audit (no weights read): every retained tensor exists with its contract shape."""
    try:
        from safetensors import safe_open
    except Exception as exc:  # noqa: BLE001
        raise ResidentError(EXIT_ARGS, "headers", f"safetensors required for --audit: {exc}") from exc
    expected = expected_state_dict(spec)
    observed: dict[str, dict[str, Any]] = {}
    for path in needed["paths"]:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in names:
                    slice_ = handle.get_slice(name)
                    observed[name] = {"shape": list(slice_.get_shape()),
                                      "dtype": str(slice_.get_dtype())}
    problems = []
    for name in names:
        contract = expected[name]
        if name not in observed:
            problems.append({"name": name, "problem": "missing"})
        elif tuple(observed[name]["shape"]) != tuple(contract.shape):
            problems.append({"name": name, "problem": "shape mismatch",
                             "expected": list(contract.shape),
                             "actual": observed[name]["shape"]})
    histogram: dict[str, int] = {}
    for item in observed.values():
        histogram[str(item["dtype"])] = histogram.get(str(item["dtype"]), 0) + 1
    report = {"ok": not problems, "tensors": len(names), "found": len(observed),
              "stored_dtype_histogram": histogram, "problems": problems}
    if problems:
        raise ResidentError(EXIT_WEIGHTS, "headers", "header audit failed", audit=report)
    return report


# ---------------------------------------------------------------------------
# Torch-only: subgraph build (meta -> retained), streaming load, paired forward
# ---------------------------------------------------------------------------
def validate_forward_abi() -> dict[str, Any]:
    """The bridge must target the *existing* forward ABI; drift is fatal."""
    import inspect

    torch = require_torch()
    del torch
    mm = load_model_module()
    signature = inspect.signature(mm.HyperFlowTransformer3DModel.forward)
    actual = tuple(signature.parameters)
    report = {"actual": list(actual), "expected": list(EXPECTED_FORWARD_ABI),
              "ok": actual == EXPECTED_FORWARD_ABI}
    if not report["ok"]:
        raise ResidentError(EXIT_ARITHMETIC, "abi",
                            "HyperFlowTransformer3DModel.forward changed; bridge must be updated",
                            abi=report)
    block_signature = inspect.signature(mm.TransformerBlock.forward)
    report["block_actual"] = list(block_signature.parameters)
    report["block_expected"] = ["self", "hidden_states", "temb", "adaln_indices", "rotary_emb"]
    report["block_ok"] = tuple(block_signature.parameters) == tuple(report["block_expected"])
    if not report["block_ok"]:
        raise ResidentError(EXIT_ARITHMETIC, "abi",
                            "TransformerBlock.forward changed; bridge must be updated",
                            abi=report)
    return report


def build_retained_subgraph(spec, block_indices: Sequence[int], *, device: str = "cpu",
                            dtype=None, with_text: bool = True):
    """Build the real modules on ``meta``, retain the subgraph, materialise on ``device``.

    ``to_empty`` allocates parameter storage without initialising it; every retained parameter
    is then filled from the real shards by ``load_retained_weights``. The only buffer is the
    non-persistent RoPE ``inv_freq``, rebuilt from the module class itself.
    """
    torch = require_torch()
    mm = load_model_module()
    if spec is PINNED_ARCH:
        spec = mm.HyperFlowArchSpec.from_pinned()
    blocks = sorted(int(index) for index in block_indices)
    if not with_text:
        raise ResidentError(EXIT_ARGS, "build",
                            "retained subgraph requires the text path for the exact forward ABI")
    with torch.device("meta"):
        full = mm.build_model(spec, attention_backend_name="math", device="meta")
    retained_spec = {
        "proj_in": full.proj_in, "audio_proj_in": full.audio_proj_in,
        "time_proj": getattr(full, "time_proj", None),
        "time_embedder": full.time_embedder,
        "endpoint_time_embedder": full.endpoint_time_embedder,
        "rope": full.rope,
        "norm_out": full.norm_out, "proj_out": full.proj_out,
        "audio_proj_out": full.audio_proj_out,
        "context_embedder": full.context_embedder if with_text else None,
        "token_refiner": full.token_refiner if with_text else None,
        "blocks": [full.transformer_blocks[index] for index in blocks],
        "block_indices": blocks,
        "has_text": bool(with_text),
    }
    del full

    class RetainedSubgraph(torch.nn.Module):
        """Subgraph of the real model; forward mirrors the retained tail of the full ABI."""

        def __init__(self, modules: dict[str, Any]) -> None:
            super().__init__()
            self.proj_in = modules["proj_in"]
            self.audio_proj_in = modules["audio_proj_in"]
            self.time_embedder = modules["time_embedder"]
            self.endpoint_time_embedder = modules["endpoint_time_embedder"]
            if modules.get("time_proj") is not None:
                self.time_proj = modules["time_proj"]
            self.norm_out = modules["norm_out"]
            self.proj_out = modules["proj_out"]
            self.audio_proj_out = modules["audio_proj_out"]
            self.context_embedder = modules["context_embedder"]
            self.token_refiner = modules["token_refiner"]
            # Keep the checkpoint's original block indices, including gaps for
            # dropped/not-selected blocks. Compact ModuleList reindexes kept
            # block 2 as block 1 and makes release names unresolvable.
            self.transformer_blocks = torch.nn.ModuleDict({str(i): block for i,block in zip(modules['block_indices'],modules['blocks'],strict=True)})
            self.rope = modules["rope"]
            self.block_indices = modules["block_indices"]
            self.has_text = modules["has_text"]

        def time_embedding(self, timestep, endpoint_timestep):
            dtype = self.time_embedder.linear_1.weight.dtype
            current = self.time_embedder(getattr(self, "time_proj", torch.nn.Identity())(
                timestep).to(dtype))
            endpoint = self.endpoint_time_embedder(getattr(
                self, "time_proj", torch.nn.Identity())(endpoint_timestep).to(dtype))
            gate = getattr(self, "hyperflow_gate", 0.25)
            return current + gate * (endpoint - current)

        def forward(self, hidden_states, audio_hidden_states, encoder_hidden_states,
                    timestep, timestep_indices, token_tags, position_ids, video_indices,
                    audio_indices, text_indices, endpoint_timestep=None, return_dict=False):
            if endpoint_timestep is None:
                raise ValueError(
                    "HyperFlow H3 Flash needs `endpoint_timestep`, the endpoint r of every "
                    "(t, r) pair: it is a few-step model and has no single-time mode."
                )
            unbatched = any(t.dim() == 2 for t in
                            (hidden_states, audio_hidden_states, encoder_hidden_states))
            for name, value in (("hidden_states", hidden_states),
                                ("audio_hidden_states", audio_hidden_states),
                                ("encoder_hidden_states", encoder_hidden_states)):
                if value.dim() not in (2, 3):
                    raise ValueError(f"{name} must be (L, D) or (B, L, D), got {tuple(value.shape)}")
            if unbatched:
                hidden_states = (hidden_states.unsqueeze(0) if hidden_states.dim() == 2
                                  else hidden_states)
                audio_hidden_states = (audio_hidden_states.unsqueeze(0)
                                       if audio_hidden_states.dim() == 2 else audio_hidden_states)
                encoder_hidden_states = (encoder_hidden_states.unsqueeze(0)
                                         if encoder_hidden_states.dim() == 2
                                         else encoder_hidden_states)
            batch = hidden_states.shape[0]
            sequence_length = position_ids.shape[0]
            rotary = self.rope(position_ids)
            video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
            audio_embeds = self.audio_proj_in(
                audio_hidden_states.to(self.audio_proj_in.weight.dtype))
            if self.has_text and self.context_embedder is not None:
                text_embeds = self.context_embedder(
                    encoder_hidden_states.to(self.context_embedder.weight.dtype))
                text_embeds = self.token_refiner(text_embeds)
            else:
                text_embeds = video_embeds.new_zeros((batch, 0, video_embeds.shape[-1]))
            packed = text_embeds.new_zeros((batch, sequence_length, text_embeds.shape[-1]))
            if text_embeds.shape[1]:
                packed = packed.index_copy(1, text_indices, text_embeds)
            packed = packed.index_copy(1, video_indices, video_embeds.to(packed.dtype))
            packed = packed.index_copy(1, audio_indices, audio_embeds.to(packed.dtype))
            temb = self.time_embedding(timestep, endpoint_timestep)
            adaln_indices = timestep_indices * ADALN_MODALITY_NUM + token_tags
            for block in self.transformer_blocks.values():
                packed = block(packed, temb, adaln_indices, rotary)
            packed = self.norm_out(packed, temb, timestep_indices).to(
                self.proj_out.weight.dtype)
            video_output = self.proj_out(packed).index_select(1, video_indices)
            audio_output = self.audio_proj_out(packed).index_select(1, audio_indices)
            if unbatched:
                video_output = video_output.squeeze(0)
                audio_output = audio_output.squeeze(0)
            if return_dict:
                return {"sample": video_output, "audio_sample": audio_output}
            return video_output, audio_output

    subgraph = RetainedSubgraph(retained_spec)
    subgraph.hyperflow_gate = float(getattr(spec, "hyperflow_gate", 0.25))
    subgraph = subgraph.to_empty(device=torch.device(device))
    # re-materialise the non-persistent rope buffer (to_empty allocates it uninitialised)
    subgraph.rope = mm.RotaryPosEmbed(spec.rope_freq_dim, spec.rope_theta).to(
        torch.device(device))
    subgraph.eval().requires_grad_(False)
    return subgraph


@dataclass
class LoadReport:
    loaded: int
    expected: int
    dtype_census: dict[str, int]
    padded_lowrank: int
    bytes_on_device: int
    seconds: float
    cpu_offload: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {"loaded": self.loaded, "expected": self.expected,
                "dtype_census": self.dtype_census,
                "padded_lowrank": self.padded_lowrank,
                "bytes_on_device": self.bytes_on_device,
                "mib_on_device": self.bytes_on_device // MIB,
                "seconds": self.seconds, "cpu_weight_offload": self.cpu_offload}


def apply_dtype_policy(subgraph, names: Sequence[str], *, body_dtype: str,
                       spec=PINNED_ARCH) -> dict[str, Any]:
    """Reallocate each retained parameter to its planned dtype (FP32 islands stay FP32)."""
    torch = require_torch()
    policy = dtype_policy(names, body_dtype=body_dtype, spec=spec)
    targets = {"float16": torch.float16, "bfloat16": torch.bfloat16,
               "float32": torch.float32}
    with torch.no_grad():
        for name, parameter in list(subgraph.named_parameters()):
            planned = "float32" if name in policy["fp32_islands"] else body_dtype
            wanted = targets[planned]
            if parameter.dtype != wanted:
                staged = torch.empty_like(parameter, dtype=wanted)
                staged.copy_(parameter.data.to(wanted))
                parameter.data = staged
    actual: dict[str, int] = {}
    for name, parameter in subgraph.named_parameters():
        key = str(parameter.dtype).replace("torch.", "")
        actual[key] = actual.get(key, 0) + 1
    if actual != policy["census"]:
        raise ResidentError(EXIT_WEIGHTS, "dtype",
                            f"materialised dtype census {actual} != planned {policy['census']}")
    return {"census": actual, "fp32_islands": len(policy["fp32_islands"]),
            "body_dtype": body_dtype}


def expected_shape(name: str, spec=PINNED_ARCH) -> tuple[int, ...]:
    """Checkpoint shape of a retained tensor (contract role/shape, no file I/O)."""
    contract = expected_state_dict(spec)[name]
    return tuple(contract.shape)


def load_retained_weights(subgraph, checkpoint, pins: Mapping[str, str], *, names: Sequence[str],
                          body_dtype: str, device: str = "cpu", pins_mode: str = "quick",
                          spec=PINNED_ARCH) -> dict[str, Any]:
    """Stream only the retained tensors into the actual modules (padded rank handled)."""
    torch = require_torch()
    try:
        from safetensors import safe_open
    except Exception as exc:  # noqa: BLE001
        raise ResidentError(EXIT_ARGS, "loader", f"safetensors required: {exc}") from exc
    policy = dtype_policy(names, body_dtype=body_dtype, spec=spec)
    needed = resolve_needed_shards(checkpoint, names)
    pins_report = verify_files(checkpoint, needed, pins, pins_mode=pins_mode)
    with open(checkpoint.index_path, "r", encoding="utf-8") as handle:
        weight_map = (json.load(handle) or {}).get("weight_map") or {}
    by_shard: dict[str, list[str]] = {}
    for name in names:
        by_shard.setdefault(weight_map[name], []).append(name)
    device_obj = torch.device(device)
    dtypes = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    census: dict[str, int] = {}
    padded_count = 0
    started = time.perf_counter()
    for path in needed["paths"]:
        shard = os.path.basename(path)
        shard_names = by_shard.get(shard, [])
        if not shard_names:
            continue
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in sorted(shard_names):
                tensor = handle.get_tensor(name)
                planned = "float32" if name in policy["fp32_islands"] else body_dtype
                target_dtype = dtypes[planned]
                parameter = subgraph.get_parameter(name)
                if tuple(parameter.shape) == tuple(tensor.shape):
                    parameter.copy_(tensor.to(target_dtype))
                else:
                    geometry = padded_rank_plan(name, tensor.shape, parameter.shape)
                    if geometry is None:
                        raise ResidentError(
                            EXIT_WEIGHTS, "loader",
                            f"{name}: checkpoint {tuple(tensor.shape)} vs module "
                            f"{tuple(parameter.shape)} and no valid rank padding")
                    with torch.no_grad():
                        parameter.zero_()
                        staged = tensor.to(target_dtype)
                        if geometry["kind"] == "down":
                            parameter[: geometry["rank"]].copy_(staged)
                        else:
                            parameter[:, : geometry["rank"]].copy_(staged)
                    padded_count += 1
                del tensor
                census[planned] = census.get(planned, 0) + 1
        gc.collect()
    loaded = sum(1 for _ in subgraph.named_parameters())
    expected = len(names)
    if loaded != expected:
        raise ResidentError(EXIT_WEIGHTS, "loader",
                            f"module tree has {loaded} parameters but {expected} retained "
                            "checkpoint tensors")
    expected_padded = sum(
        1 for name in names
        if padded_rank_plan(name, expected_shape(name, spec),
                            tuple(subgraph.get_parameter(name).shape)) is not None)
    if padded_count != expected_padded:
        raise ResidentError(EXIT_WEIGHTS, "loader",
                            f"padded lowrank copies {padded_count} != expected {expected_padded}")
    if census != policy["census"]:
        raise ResidentError(EXIT_WEIGHTS, "loader",
                            f"dtype census {census} != policy {policy['census']}")
    offload = any(parameter.device.type == "cpu" for parameter in subgraph.parameters()) \
        if device != "cpu" else False
    if offload:
        raise ResidentError(EXIT_WEIGHTS, "loader", "retained weights left on CPU (offload)")
    report = LoadReport(loaded=loaded, expected=expected, dtype_census=census,
                        padded_lowrank=padded_count,
                        bytes_on_device=sum(p.numel() * p.element_size()
                                            for p in subgraph.parameters()),
                        seconds=round(time.perf_counter() - started, 2))
    return {"loader": report.as_dict(), "pins": pins_report, "shards": needed["shards"],
            "policy": {"body_dtype": body_dtype,
                       "fp32_islands": len(policy["fp32_islands"])}}


def make_torch_batch(torch, batch: Mapping[str, Any], *, tokens: int, device: str,
                     seed: int = 20261201) -> dict[str, Any]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    video = torch.randn(int(batch["video_rows"]), batch["video_patch_dim"],
                        generator=generator, dtype=torch.float32)
    audio = torch.randn(int(batch["audio_rows"]), batch["audio_in_channels"],
                        generator=generator, dtype=torch.float32)
    encoder = torch.randn(int(batch["text_rows"]), batch["text_dim"],
                          generator=generator, dtype=torch.float32) * 0.02
    target = torch.device(device)
    return {
        "hidden_states": video.to(target),
        "audio_hidden_states": audio.to(target),
        "encoder_hidden_states": encoder.to(target),
        "timestep": torch.as_tensor(batch["timestep"]).to(target),
        "endpoint_timestep": torch.as_tensor(batch["endpoint_timestep"]).to(target),
        "timestep_indices": torch.as_tensor(batch["timestep_indices"]).to(target),
        "token_tags": torch.as_tensor(batch["token_tags"]).to(target),
        "position_ids": torch.as_tensor(batch["position_ids"]).to(target),
        "video_indices": torch.as_tensor(batch["video_indices"]).to(target),
        "audio_indices": torch.as_tensor(batch["audio_indices"]).to(target),
        "text_indices": torch.as_tensor(batch["text_indices"]).to(target),
    }


def run_paired_forward(subgraph, batch: Mapping[str, Any], *, device: str = "cpu"
                       ) -> dict[str, Any]:
    torch = require_torch()
    tensors = make_torch_batch(torch, batch, tokens=int(batch["video_indices"].size),
                               device=device)
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        video, audio = subgraph(**tensors)
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()
    return {
        "wall_seconds": round(time.perf_counter() - started, 3),
        "video_shape": list(video.shape), "audio_shape": list(audio.shape),
        "video_dtype": str(video.dtype), "audio_dtype": str(audio.dtype),
        "video_finite": bool(torch.isfinite(video).all()),
        "audio_finite": bool(torch.isfinite(audio).all()),
        "abs_sum": float(video.float().abs().sum().item()
                         + audio.float().abs().sum().item()),
        "seq_len": int(batch["sequence_length"]), "pairs": int(batch["pairs"]),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_blocks(text: str, spec=PINNED_ARCH) -> list[int]:
    if text.strip() == "all":
        return kept_blocks(spec)
    try:
        blocks = sorted({int(part) for part in text.split(",") if part.strip()})
    except ValueError as exc:
        raise ResidentError(EXIT_ARGS, "args", f"--blocks must be comma-separated ints: {exc}") from exc
    if not blocks:
        raise ResidentError(EXIT_ARGS, "args", "--blocks is empty")
    return blocks


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights-dir")
    parser.add_argument("--pins-file")
    parser.add_argument("--blocks", default="1,2")
    parser.add_argument("--world-sizes", default="1,2,4")
    parser.add_argument("--pins-mode", default="quick", choices=("quick", "full"))
    parser.add_argument("--body-dtype", default="bfloat16", choices=("bfloat16", "float16"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--text-rows", type=int, default=2)
    parser.add_argument("--audio-rows", type=int, default=1)
    parser.add_argument("--steps", type=int, default=6, choices=(4, 6, 8))
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--budget-mib", type=int, default=8192)
    parser.add_argument("--out")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--plan-report", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--self-check", action="store_true")
    return parser.parse_args(argv)


def _emit(report: Mapping[str, Any], out: str | None) -> None:
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if out:
        with open(out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")


def _torch_free_report(args) -> dict[str, Any]:
    spec = PINNED_ARCH
    blocks = parse_blocks(args.blocks)
    names = retained_tensor_names(spec, blocks)
    inventory = retained_inventory(spec, blocks, body_dtype=args.body_dtype)
    world_sizes = [int(part) for part in args.world_sizes.split(",") if part.strip()]
    bindings = {}
    for size in world_sizes:
        try:
            bindings[str(size)] = retained_shard_binding(build_plan(size), names,
                                                         world_sizes=[size])
        except ResidentError as failure:
            bindings[str(size)] = {"error": failure.message}
    return {"mode": "plan-report", "blocks": blocks, "inventory": inventory,
            "bindings": bindings,
            "note": "consumes the verified hyperflow_tp plan; this file adds no new plan"}


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report: dict[str, Any] = {"blocks": args.blocks, "ok": False}
    try:
        if args.self_check:
            torch_free = _torch_free_report(args)
            if not hasattr(__import__("hyperflow_torch"), "torch_available") or not \
                    __import__("hyperflow_torch").torch_available():
                report.update({"mode": "self-check (torch-free part only)",
                               "plan_report": torch_free, "ok": True,
                               "note": "install torch to run the ABI/subgraph parity check"})
                _emit(report, args.out)
                return 0
            require_torch()
            abi = validate_forward_abi()
            mm = load_model_module()
            spec = mm.mini_spec()
            full = mm.build_model(spec, attention_backend_name="math", device="cpu")
            mm.random_init_(full, seed=7)
            blocks = list(range(spec.num_layers))
            subgraph = build_retained_subgraph(spec, blocks, device="cpu", dtype=None)
            subgraph.load_state_dict({key: value for key, value in full.state_dict().items()
                                       if key in set(subgraph.state_dict())}, strict=True)
            batch = paired_time_batch(spec, text_rows=2, video_rows=2, audio_rows=1,
                                      evaluations=6, step=0)
            full_batch = make_torch_batch(require_torch(), batch, tokens=2, device="cpu")
            with require_torch().no_grad():
                expected = full(**full_batch)
                got = subgraph(**full_batch)
            parity = {"video_equal": bool(require_torch().equal(expected[0], got[0])),
                      "audio_equal": bool(require_torch().equal(expected[1], got[1]))}
            report.update({"mode": "self-check", "abi": abi, "parity": parity,
                           "ok": parity["video_equal"] and parity["audio_equal"],
                           "plan_report": torch_free})
            _emit(report, args.out)
            return 0 if report["ok"] else EXIT_ARITHMETIC

        if args.plan_report:
            report.update(_torch_free_report(args))
            report["mode"] = "plan-report"
            if args.weights_dir and args.pins_file:
                checkpoint = locate_checkpoint(args.weights_dir)
                names = retained_tensor_names(PINNED_ARCH, parse_blocks(args.blocks))
                needed = resolve_needed_shards(checkpoint, names)
                pins = load_pins_file(args.pins_file)
                report["pins"] = verify_files(checkpoint, needed, pins,
                                              pins_mode=args.pins_mode)
                report["headers"] = header_audit(checkpoint, needed, names, PINNED_ARCH)
            else:
                report["verification"] = "skipped: pass --weights-dir and --pins-file to verify"
            report["ok"] = True
            _emit(report, args.out)
            return 0

        if not args.weights_dir:
            raise ResidentError(EXIT_ARGS, "args", "--weights-dir is required")
        try:
            checkpoint = locate_checkpoint(args.weights_dir)
        except Exception as exc:  # noqa: BLE001 - map checkpoint discovery to the weights guard
            raise ResidentError(EXIT_WEIGHTS, "checkpoint", str(exc)) from exc
        blocks = parse_blocks(args.blocks)
        names = retained_tensor_names(PINNED_ARCH, blocks)
        inventory = retained_inventory(PINNED_ARCH, blocks, body_dtype=args.body_dtype)
        needed = resolve_needed_shards(checkpoint, names)
        pins = load_pins_file(args.pins_file) if args.pins_file else {}
        if not pins:
            raise ResidentError(EXIT_WEIGHTS, "pins", "--pins-file is required and must be non-empty")
        report["checkpoint"] = {"root": checkpoint.root,
                                "shards": [os.path.basename(p) for p in needed["paths"]],
                                "shard_bytes": needed["bytes"]}

        report["pins"] = verify_files(checkpoint, needed, pins, pins_mode=args.pins_mode)
        report["headers"] = header_audit(checkpoint, needed, names, PINNED_ARCH)
        report["inventory"] = inventory
        required = inventory["mib"] + 256
        if required > args.budget_mib:
            raise ResidentError(EXIT_BUDGET, "budget",
                                f"retained subgraph needs {required} MiB > {args.budget_mib}")
        report["budget"] = {"required_mib": required, "budget_mib": args.budget_mib}

        if args.audit:
            report.update({"mode": "audit", "ok": True,
                           "note": "headers/pins/inventory only; no weights loaded"})
            _emit(report, args.out)
            return 0

        # --run: actual retained load + paired-time forward
        torch = require_torch()
        if args.device.startswith("npu"):
            try:
                import torch_npu  # noqa: F401
            except Exception as exc:  # noqa: BLE001
                raise ResidentError(EXIT_TORCH, "runtime", f"torch_npu unavailable: {exc}") from exc
            torch.npu.set_device(int(args.device.split(":")[1]) if ":" in args.device else 0)
        subgraph = build_retained_subgraph(PINNED_ARCH, blocks, device=args.device,
                                            dtype=None)
        report["dtype_materialization"] = apply_dtype_policy(
            subgraph, names, body_dtype=args.body_dtype, spec=PINNED_ARCH)
        load = load_retained_weights(subgraph, checkpoint, pins, names=names,
                                     body_dtype=args.body_dtype, device=args.device,
                                     pins_mode=args.pins_mode, spec=PINNED_ARCH)
        batch = paired_time_batch(PINNED_ARCH, text_rows=args.text_rows,
                                  video_rows=max(1, args.tokens),
                                  audio_rows=max(1, args.audio_rows),
                                  evaluations=args.steps, step=args.step)
        if not batch["text_indices"].size:
            # no text rows: drop the text path tensors to zero-length consistently
            batch["text_indices"] = np.asarray([], dtype=np.int64)
        forward = run_paired_forward(subgraph, batch, device=args.device)
        report.update({"mode": "run", "load": load, "batch": {
            "seq_len": batch["sequence_length"], "pairs": batch["pairs"],
            "rows": batch["rows"], "step": batch["step"], "steps": batch["evaluations"]},
            "forward": forward, "ok": True,
            "r323_scope": "single-process forward: the R323 two-rank HCCL differences "
                          "(final replica cross-rank mismatch 2/43008 elements, max abs "
                          "0.00390625; the earlier partial reading was 1/43008, "
                          "0.001953125) are NOT re-tested here and this output is not "
                          "rank-equivalence evidence",
            "note": "retained subgraph of the real release; paired (t, r) times; "
                    "not a full 47-block transformer and no tolerance is implied"})
        _emit(report, args.out)
        return 0

    except ResidentError as failure:
        report.update({"ok": False, "stage": failure.stage, "exit_code": failure.code,
                       "error": {"code": failure.code, "stage": failure.stage,
                                 "message": failure.message, **failure.details}})
        _emit(report, args.out)
        return failure.code
    except Exception as exc:  # noqa: BLE001 - structured failure
        report.update({"ok": False, "exit_code": EXIT_ARITHMETIC,
                       "error": {"code": EXIT_ARITHMETIC, "type": type(exc).__name__,
                                 "message": repr(exc)}})
        _emit(report, args.out)
        return EXIT_ARITHMETIC


if __name__ == "__main__":
    sys.exit(main())