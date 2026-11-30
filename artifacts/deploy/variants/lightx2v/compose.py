#!/usr/bin/env python3
"""Executable, streaming CPU composer: fold a verified Turbo adapter into a new trunk.

Design constraints this file is built around (from staging feedback):

* **66 GB base on staging host** -- nothing may hold a whole shard or a whole
  fused weight in memory.  Base rows and adapter factors are read in bounded row
  blocks; a merged tensor is streamed to disk block by block.
* **No write without verification** -- the pinned-SHA artifact guard runs before
  any output path is touched, the shard index must exist and every planned target
  must be found in exactly one shard, and the receipt is written into the staging
  tree *before* the atomic publish, so a published trunk is always complete.
* **No silent precision loss** -- base dtypes are validated (compute dtype for
  merged/converted weights, F32 for the enumerated precision islands), and every
  downcast is checked for non-finite results.  A BF16 magnitude above the F16
  range is reported and refuses, rather than becoming ``inf`` in the trunk.
* **Inputs are read-only** -- source shards are opened ``rb`` only, no copy or
  chmod, output/zip/staging paths are refused inside the source tree, and the
  source bytes are unchanged on disk after a run.
* **No inherited launcher** -- the tool emits *settings only*; the serving
  entrypoint is the staging owner's ``runtime/serve_h3_variant.sh``, never the
  legacy profile.

Arithmetic per merged row block::

    W_out_f16 = f16( f32(W) + (alpha / rank) * f32(B_eff) @ f32(A) )

where ``B_eff`` already carries the fc1 (value, gate) -> (gate, value) swap, and
each row of the block is written to its proven native destination (per-head
grouped qkv slots, or 1:1).  This is a **different arithmetic path** from runtime
LoRA (which never materialises weights); see ``precision_audit.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import inspect_artifact as guard  # noqa: E402
import oracle  # noqa: E402
import schedule as sched  # noqa: E402
import upstream_contract as up  # noqa: E402
import variant_contract  # noqa: E402
from safetensors_header import DTYPE_SIZES, TensorEntry, read_header  # noqa: E402

INDEX_NAME = "model.safetensors.index.json"
STAGING_SUFFIX = ".partial"
ROW_BLOCK = 64
F16_MAX = 65504.0
COMPUTE_DTYPES = ("BF16", "F16")


# --------------------------------------------------------------------------
# low-level read helpers (bounded memory, read-only)
# --------------------------------------------------------------------------
def _data_start(path: Path) -> int:
    import struct

    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
    return 8 + length


def read_rows_raw(path: Path, entry: TensorEntry, start: int, count: int) -> bytes:
    """Read ``count`` rows of a 2-D tensor payload, or its whole buffer if 1-D."""

    if len(entry.shape) != 2:
        start, count = 0, 1
    row_bytes = entry.nbytes // max(1, entry.shape[0] if len(entry.shape) == 2 else 1)
    with path.open("rb") as handle:
        handle.seek(_data_start(path) + entry.begin + start * row_bytes)
        payload = handle.read(count * row_bytes)
    if len(payload) != count * row_bytes:
        raise ValueError(f"{path}: truncated read of {entry.name} at row {start}")
    return payload


def decode_raw(raw: bytes, dtype: str, shape: tuple[int, ...]):
    import numpy as np

    if dtype == "BF16":
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    table = {"F16": np.float16, "F32": np.float32, "F64": np.float64}
    if dtype not in table:
        raise ValueError(f"unsupported dtype {dtype} in a base shard")
    return np.frombuffer(raw, dtype=table[dtype]).astype(np.float32).reshape(shape)


def encode_f16_block(array) -> bytes:
    import numpy as np

    as_f16 = np.ascontiguousarray(array, dtype=np.float16)
    if not np.all(np.isfinite(as_f16)):
        raise ValueError("downcast produced a non-finite value; refusing to write inf into the trunk")
    return as_f16.astype("<f2").tobytes()


# --------------------------------------------------------------------------
# adapter factors (small: rank x dim / dim x rank)
# --------------------------------------------------------------------------
@dataclass
class Factor:
    """One adapter projection prepared for merging."""

    raw: str
    a: object                      # f32 [rank, in]
    b_eff: object                  # f32 [out, rank], fc1 swap already applied
    scale: float
    native_rows: object            # int64 [out] -> destination row in the native weight


def _load_factor(lora: Path, entries: dict[str, TensorEntry], raw: str, *,
                 rank: int, alpha: float, dest_rows, swap_halves: bool) -> Factor:
    import numpy as np

    a_entry = entries[f"{raw}{up.LORA_A_SUFFIX}"]
    b_entry = entries[f"{raw}{up.LORA_B_SUFFIX}"]
    a = decode_raw(read_rows_raw(lora, a_entry, 0, a_entry.shape[0]), a_entry.dtype, tuple(a_entry.shape))
    b = decode_raw(read_rows_raw(lora, b_entry, 0, b_entry.shape[0]), b_entry.dtype, tuple(b_entry.shape))
    if a.shape[0] != rank:
        raise RuntimeError(f"{raw}: adapter rank {a.shape[0]} != contract rank {rank}")
    if b.shape[1] != rank:
        raise RuntimeError(f"{raw}: B rank {b.shape[1]} != contract rank {rank}")
    if swap_halves:
        # fc1 only: Diffusers stores (value, gate); native is gate-first.  The
        # swap is NOT applied to the segmented qkv targets.
        if b.shape[0] % 2:
            raise RuntimeError(f"{raw}: cannot split {b.shape[0]} rows into gate/up halves")
        half = b.shape[0] // 2
        value, gate = b[:half], b[half:]
        b = np.concatenate([gate, value], axis=0)
    return Factor(raw=raw, a=a, b_eff=b, scale=float(alpha) / float(rank),
                  native_rows=np.asarray(dest_rows, dtype=np.int64))


# --------------------------------------------------------------------------
# streaming shard writer
# --------------------------------------------------------------------------
class ShardWriter:
    """Write a safetensors shard, streaming each tensor payload block by block."""

    def __init__(self, target: Path, entries: dict[str, tuple[str, tuple[int, ...]]],
                 metadata: dict[str, str] | None = None) -> None:
        import struct

        header: dict = {}
        if metadata:
            header["__metadata__"] = dict(metadata)
        offset = 0
        self.offsets: dict[str, tuple[int, int]] = {}
        for name, (dtype, shape) in entries.items():
            size = DTYPE_SIZES[dtype]
            for dim in shape:
                size *= dim
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
            self.offsets[name] = (offset, offset + size)
            offset += size
        blob = json.dumps(header, separators=(",", ":")).encode()
        target.parent.mkdir(parents=True, exist_ok=True)
        self.handle = target.open("wb")
        self.handle.write(struct.pack("<Q", len(blob)))
        self.handle.write(blob)

    def write_blocks(self, name: str, blocks) -> None:
        for block in blocks:
            self.handle.write(block)

    def close(self) -> None:
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------
@dataclass
class Contribution:
    raw: str
    rank: int
    alpha: float
    native_rows: tuple[int, ...]
    swapped_b: bool


@dataclass
class Target:
    weight: str
    contributions: list[Contribution] = field(default_factory=list)


@dataclass
class ComposeReport:
    alias: str
    model: str
    lora: str
    out: str
    applied: bool = False
    backend: str = ""
    shards_written: int = 0
    tensors_written: int = 0
    merged_weights: int = 0
    converted_weights: int = 0
    fp32_islands_copied: int = 0
    peak_row_block: int = 0
    schedule: dict = field(default_factory=dict)
    footer: dict = field(default_factory=dict)
    zip_path: str | None = None

    def as_dict(self) -> dict:
        return {
            "alias": self.alias,
            "source_model": self.model,
            "source_lora": self.lora,
            "out": self.out,
            "applied": self.applied,
            "backend": self.backend,
            "shards_written": self.shards_written,
            "tensors_written": self.tensors_written,
            "merged_weights": self.merged_weights,
            "converted_weights": self.converted_weights,
            "fp32_islands_copied": self.fp32_islands_copied,
            "peak_row_block": self.peak_row_block,
            "schedule": self.schedule,
            "zip": self.zip_path,
            "footer": self.footer,
            "candidate_not_deployment": True,
        }


def partition_name(spec) -> str:
    return "FL2VA"


def _row_ranges_to_rows(ranges) -> tuple[int, ...] | None:
    if not ranges:
        return None
    return tuple(row for start, stop in ranges for row in range(start, stop))


def build_targets(alias: str, alphas: dict[str, float], *,
                  heads: int = up.NUM_ATTENTION_HEADS,
                  head_dim: int = up.ATTENTION_HEAD_DIM,
                  ffn_hidden: int = up.FFN_HIDDEN_SIZE,
                  hidden: int = up.HIDDEN_SIZE,
                  main_rank: int = up.TURBO_RANK,
                  adaln_rank: int = up.ADALN_RANK) -> dict[str, Target]:
    """Group the published adapter pairs into the native weights they modify.

    Row destinations are proven, not inferred: q/k/v scatter into the per-head
    grouped slots, the fc1 halves follow the gate-first native order, and the 1:1
    targets (out_proj / fc2 / AdaLN) cover every row of their native weight.
    """

    spec = variant_contract.get(alias)
    expected = up.expected_raw_targets(require_adaln=spec.adaln.present)
    targets: dict[str, Target] = {}
    for raw in sorted(expected):
        is_adaln = raw in up.ADALN_RAW_TARGETS
        alpha = alphas.get(raw)
        if alpha is None:
            raise ValueError(f"{raw}: adapter stores no per-pair alpha")
        want = up.ADALN_ALPHA if is_adaln else float(spec.alpha)
        if abs(alpha - want) > 1e-6:
            raise ValueError(f"{raw}: alpha {alpha:g} != expected {want:g}")
        native = up.native_target(raw, alpha=alpha, heads=heads, head_dim=head_dim, ffn_hidden=ffn_hidden)
        rows = _row_ranges_to_rows(native.row_ranges)
        if rows is None:
            rows = _one_to_one_rows(raw, hidden=hidden)
        targets.setdefault(native.weight, Target(weight=native.weight)).contributions.append(
            Contribution(
                raw=raw,
                rank=adaln_rank if is_adaln else main_rank,
                alpha=alpha,
                native_rows=rows,
                swapped_b=bool(native.b_needs_gate_swap),
            )
        )
    return targets


def _one_to_one_rows(raw: str, *, hidden: int) -> tuple[int, ...]:
    """Destination rows for a whole-matrix target (no grouping)."""

    if raw.endswith("attn.to_out.0") or raw.endswith("ff.net.2"):
        return tuple(range(hidden))
    if raw in up.ADALN_RAW_TARGETS:
        suffix = "norm_out.linear" if raw == up.ADALN_NORM_TARGET else "adaln_proj.linear"
        return tuple(range(up.ADALN_TARGET_DIMS[suffix][1]))
    raise ValueError(f"no destination rows defined for {raw}")


def compose(*, alias, model, lora, out, backend_kind="auto", apply=False,
            zip_path=None, verify_adapter=True, layout=None, expected_sha256=None) -> ComposeReport:
    import numpy as np

    spec = variant_contract.get(alias)
    report = ComposeReport(alias=alias, model=str(model), lora=str(lora), out=str(out))

    # 0. Fail fast on inputs, then verify the artifact against its pinned digest.
    if not lora.is_file():
        raise FileNotFoundError(f"adapter not found: {lora}")
    variant_dir = model / partition_name(spec)
    transformer_dir = variant_dir / "transformer"
    if not transformer_dir.is_dir():
        raise FileNotFoundError(f"model transformer not found: {transformer_dir}")
    if verify_adapter:
        verification = guard.inspect_artifact(alias, lora, expected_sha256=expected_sha256)
        report.footer["artifact_guard_exit_code"] = verification.exit_code
        if verification.exit_code != 0:
            raise RuntimeError(
                "artifact guard failed; refusing to compose: "
                + "; ".join(f.detail for f in verification.findings if not f.ok)[:400]
            )

    index_path = transformer_dir / INDEX_NAME
    if not index_path.is_file():
        raise FileNotFoundError(f"expected HF shard index at {index_path}")

    # 1. Path safety: never write into the source tree, never overwrite.
    model_resolved, out_resolved = model.resolve(), out.resolve()
    if out_resolved == model_resolved or model_resolved in out_resolved.parents:
        raise RuntimeError(f"refusing to write inside the source model tree: {out}")
    if out.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {out}")
    staging = out.with_name(out.name + STAGING_SUFFIX)
    if staging.exists():
        raise FileExistsError(f"stale staging directory exists: {staging}")
    if zip_path is not None:
        zip_path = Path(zip_path)
        _check_zip_target(zip_path, model_resolved, out_resolved)

    # 2. Index integrity: every planned target must live in exactly one shard.
    index = json.loads(index_path.read_text())
    weight_map = index.get("weight_map") or {}
    if not isinstance(weight_map, dict) or not weight_map or any(
        not isinstance(s, str) or Path(s).name != s or not s.endswith('.safetensors')
        for s in weight_map.values()
    ):
        raise ValueError('invalid or nonlocal transformer shard index')
    shards = sorted(set(weight_map.values()))
    missing_shards = [s for s in shards if not (transformer_dir / s).is_file() or (transformer_dir / s).is_symlink()]
    if missing_shards:
        raise FileNotFoundError(f"shard index references missing shards: {missing_shards[:3]}")

    metadata, lora_entries = read_header(lora)
    alphas = oracle.read_alpha_values(lora, {})
    if verify_adapter:
        checked = oracle.check_artifact(alias, {k: (v.dtype, v.shape) for k, v in lora_entries.items()},
                                        metadata=metadata, filename=lora.name, alpha_values=alphas)
        if not checked.passed:
            raise ValueError(f'locked adapter inventory refused: {checked.findings}')
    if not spec.adaln.present and not alphas and metadata.get('alpha') == str(spec.alpha):
        # The exact 4-step v1.0 Diffusers file has 624 BF16 factors, no
        # scalar tensors. Its publisher header declares one shared alpha=128.
        alphas = dict.fromkeys(up.expected_raw_targets(require_adaln=False), float(spec.alpha))
        report.footer['alpha_source'] = 'shared pinned 4-step file metadata'
    else:
        report.footer['alpha_source'] = 'per-pair scalar tensors'
    layout = dict(layout or {})
    targets = build_targets(alias, alphas, **layout)
    located = _locate_targets(targets, shards, transformer_dir, weight_map)
    report.footer["shards_indexed"] = len(shards)
    report.footer["targets_found"] = len(located)

    source_bytes = sum((transformer_dir / shard).stat().st_size for shard in shards)
    _check_disk_headroom(out, int(source_bytes * 1.05) + (64 << 20))

    backend = make_backend(backend_kind)
    report.backend = 'numpy-row-blocks'
    report.footer['requested_reference_backend'] = backend.name
    factors = _prepare_factors(targets, lora, lora_entries, layout)
    report.schedule = sched.flavor_schedule(alias).as_dict()

    if not apply:
        report.footer.update({
            "dry_run": True,
            "would_write_shards": len(shards),
            "would_merge_weights": len(targets),
            "row_block": ROW_BLOCK,
            "targets_sample": sorted(targets)[:6],
        })
        return report

    # 3. Compose into staging; receipt lands inside staging before publish.
    staging_variant = staging / partition_name(spec)
    (staging_variant / "transformer").mkdir(parents=True)
    metadata = read_header(transformer_dir / shards[0])[0]
    for shard in shards:
        base_path = transformer_dir / shard
        _, base_entries = read_header(base_path)
        out_entries: dict[str, tuple[str, tuple[int, ...]]] = {}
        plans: dict[str, object] = {}
        for name, entry in base_entries.items():
            if name in targets:
                out_entries[name] = ("F16", entry.shape)
                plans[name] = ("merge", targets[name], entry)
                report.merged_weights += 1
            elif name in up.FP32_PARAM_NAMES or name == "rope.inv_freq":
                if entry.dtype != "F32":
                    raise RuntimeError(
                        f"precision island {name} is {entry.dtype}, expected F32; refusing to narrow it"
                    )
                out_entries[name] = ("F32", entry.shape)
                plans[name] = ("copy", entry)
                report.fp32_islands_copied += 1
            else:
                if entry.dtype not in COMPUTE_DTYPES:
                    raise RuntimeError(f"{name} has dtype {entry.dtype}; expected {COMPUTE_DTYPES}")
                out_entries[name] = ("F16", entry.shape)
                plans[name] = ("convert", entry)
                report.converted_weights += 1
        writer = ShardWriter(staging_variant / "transformer" / shard, out_entries, metadata)
        try:
            for name, plan in plans.items():
                if plan[0] == "merge":
                    writer.write_blocks(name, _merge_blocks(
                        base_path, plan[2], plan[1], factors, report, np))
                elif plan[0] == "copy":
                    writer.write_blocks(name, _copy_blocks(base_path, plan[1]))
                else:
                    writer.write_blocks(name, _convert_blocks(base_path, plan[1]))
                report.tensors_written += 1
        finally:
            writer.close()
        report.shards_written += 1

    (staging_variant / "transformer" / INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n")
    for extra in sorted(transformer_dir.iterdir()):
        if extra.name == INDEX_NAME or extra.suffix == ".safetensors":
            continue
        (staging_variant / "transformer" / extra.name).write_bytes(extra.read_bytes())

    partition_index_path = variant_dir / "model_index.json"
    if partition_index_path.is_file():
        partition = json.loads(partition_index_path.read_text())
        (staging_variant / "model_index.json").write_text(
            json.dumps(sched.flavor_schedule(alias).model_index_patch(partition), indent=2) + "\n"
        )
    for entry in sorted(variant_dir.iterdir()):
        if entry.name in ("transformer", "model_index.json"):
            continue
        (staging_variant / entry.name).symlink_to(entry)
    for entry in sorted(model.iterdir()):
        if entry.name == partition_name(spec):
            continue
        (staging / entry.name).symlink_to(entry)

    report.applied = True
    report.footer.update({
        "dtype_policy": "F16 compute matrices, enumerated FP32 islands copied verbatim",
        "bf16_to_f16_conversion": True,
        "runtime_cpu_weight_offload": False,
        "source_modified": False,
        "receipt_written_before_publish": True,
        "serving_entrypoint": "runtime/serve_h3_variant.sh (staging owner; not invoked here)",
    })
    # Receipt first, then atomic publish: a visible trunk is always complete.
    (staging / "compose_receipt.json").write_text(
        json.dumps(report.as_dict(), indent=2, sort_keys=True) + "\n"
    )
    os.replace(staging, out)
    if zip_path is not None:
        report.zip_path = str(_archive(out, zip_path))
    return report


# --------------------------------------------------------------------------
# streaming per-tensor writers
# --------------------------------------------------------------------------
def _merge_blocks(base_path: Path, entry: TensorEntry, target: Target, factors, report, np):
    rows = entry.shape[0]
    report.peak_row_block = max(report.peak_row_block, min(ROW_BLOCK, rows))
    # native row -> (contribution index, adapter row)
    owner = np.full(rows, -1, dtype=np.int64)
    adapter_row = np.full(rows, -1, dtype=np.int64)
    for ci, contribution in enumerate(target.contributions):
        dest = factors[contribution.raw].native_rows
        if dest.shape[0] != factors[contribution.raw].b_eff.shape[0]:
            raise RuntimeError(f"{contribution.raw}: {dest.shape[0]} rows mapped for a {factors[contribution.raw].b_eff.shape[0]}-row factor")
        if np.any(dest < 0) or np.any(dest >= rows):
            raise RuntimeError(f"{contribution.raw}: destination row outside {entry.shape}")
        if np.any(owner[dest] != -1):
            raise RuntimeError(f"{contribution.raw}: overlapping destination rows in {target.weight}")
        owner[dest] = ci
        adapter_row[dest] = np.arange(dest.shape[0])
    if np.any(owner < 0):
        raise RuntimeError(f"{target.weight}: {int((owner < 0).sum())} rows have no contribution")
    for start in range(0, rows, ROW_BLOCK):
        stop = min(start + ROW_BLOCK, rows)
        base_block = decode_raw(read_rows_raw(base_path, entry, start, stop - start),
                                entry.dtype, (stop - start, entry.shape[1]))
        acc = base_block
        for ci, contribution in enumerate(target.contributions):
            factor = factors[contribution.raw]
            mask = owner[start:stop] == ci
            if not mask.any():
                continue
            pick = adapter_row[start:stop][mask]
            delta = factor.b_eff[pick] @ factor.a            # [n, in] float32
            acc[mask] = acc[mask] + np.float32(factor.scale) * delta
        if not np.all(np.isfinite(acc)):
            raise ValueError(f"{target.weight} rows {start}:{stop} produced non-finite values")
        yield encode_f16_block(acc)


def _copy_blocks(base_path: Path, entry: TensorEntry):
    """Copy an FP32 island verbatim, block by block."""

    row_bytes = entry.nbytes // max(1, entry.shape[0] if len(entry.shape) == 2 else 1)
    total = entry.shape[0] if len(entry.shape) == 2 else 1
    for start in range(0, total, ROW_BLOCK):
        count = min(ROW_BLOCK, total - start)
        yield read_rows_raw(base_path, entry, start, count)


def _convert_blocks(base_path: Path, entry: TensorEntry):
    total = entry.shape[0] if len(entry.shape) == 2 else 1
    for start in range(0, total, ROW_BLOCK):
        count = min(ROW_BLOCK, total - start)
        block = decode_raw(read_rows_raw(base_path, entry, start, count), entry.dtype,
                          (count, entry.shape[1]) if len(entry.shape) == 2 else entry.shape)
        if not np_all_finite(block):
            raise ValueError(f"{entry.name} rows {start}:{start + count} are not finite")
        yield encode_f16_block(block)


def np_all_finite(array) -> bool:
    import numpy as np

    return bool(np.all(np.isfinite(array)))


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _locate_targets(targets, shards, transformer_dir: Path, weight_map: dict) -> dict:
    located: dict[str, str] = {}
    found_entries: dict[str, TensorEntry] = {}
    for shard in shards:
        _, entries = read_header(transformer_dir / shard)
        for name, entry in entries.items():
            if name in found_entries or weight_map.get(name) != shard:
                raise RuntimeError(f'{name} is duplicated or assigned to the wrong shard: {shard}')
            found_entries[name] = entry
            if name in targets:
                located[name] = shard
                if entry.dtype not in COMPUTE_DTYPES or len(entry.shape) != 2:
                    raise RuntimeError(f'{name}: expected a 2-D BF16/F16 merged tensor, got {entry.dtype} {entry.shape}')
    if set(found_entries) != set(weight_map):
        raise RuntimeError('transformer headers do not cover the entire indexed tensor census')
    missing = sorted(set(targets) - set(located))
    if missing:
        raise FileNotFoundError(f"planned target weights absent from every shard: {missing[:5]}")
    for name, shard in located.items():
        if name in weight_map and weight_map[name] != shard:
            raise RuntimeError(f"{name} is indexed to {weight_map[name]} but found in {shard}")
    return {name: found_entries[name] for name in targets}


def _prepare_factors(targets, lora: Path, entries: dict[str, TensorEntry], layout: dict) -> dict:
    factors: dict = {}
    for target in targets.values():
        for contribution in target.contributions:
            if contribution.raw in factors:
                continue
            factors[contribution.raw] = _load_factor(
                lora, entries, contribution.raw,
                rank=contribution.rank, alpha=contribution.alpha,
                dest_rows=contribution.native_rows,
                swap_halves=contribution.swapped_b,
            )
    return factors


def _check_zip_target(zip_path: Path, model_resolved: Path, out_resolved: Path) -> None:
    resolved = zip_path.resolve()
    if resolved == model_resolved or model_resolved in resolved.parents:
        raise RuntimeError(f"refusing to write a zip inside the source model tree: {zip_path}")
    if resolved == out_resolved or out_resolved in resolved.parents:
        raise RuntimeError(f"zip must not live inside the output trunk: {zip_path}")
    if zip_path.exists():
        raise FileExistsError(f"refusing to overwrite existing zip: {zip_path}")


def _check_disk_headroom(out: Path, needed: int, reserve: int = 8 * 1024**3) -> None:
    import shutil

    probe = out.parent
    probe.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(probe).free
    if free < needed + reserve:
        raise RuntimeError(
            f"not enough free space under {probe}: need ~{(needed + reserve) / 1024**3:.1f} GiB "
            f"(output + reserve), have {free / 1024**3:.1f} GiB"
        )


def _archive(tree: Path, zip_path: Path) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_name(zip_path.name + ".partial")
    with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in sorted(tree.rglob("*")):
            if path.is_symlink():
                archive.writestr(str(path.relative_to(tree)) + ".symlink", os.readlink(path))
            elif path.is_file():
                archive.write(path, str(path.relative_to(tree)))
    os.replace(tmp, zip_path)
    return zip_path


# --------------------------------------------------------------------------
# backends (kept for the equality test; the composer streams with numpy)
# --------------------------------------------------------------------------
class NumpyBackend:
    name = "numpy"

    def __init__(self) -> None:
        import numpy

        self.np = numpy

    def merge_weight(self, base, contributions):
        np = self.np
        out = np.asarray(base, dtype=np.float32).copy()
        for a, b, scale, gate_swap, rows in contributions:
            delta = np.asarray(b, dtype=np.float32) @ np.asarray(a, dtype=np.float32)
            if gate_swap:
                half = delta.shape[0] // 2
                value, gate = delta[:half], delta[half:]
                delta = np.concatenate([gate, value], axis=0)
            if rows is None:
                if delta.shape != out.shape:
                    raise ValueError(f"delta {delta.shape} != weight {out.shape}")
                out = out + np.float32(scale) * delta
            else:
                index = np.asarray(rows, dtype=np.int64)
                if index.shape[0] != delta.shape[0]:
                    raise ValueError(
                        f"{index.shape[0]} destination rows for a {delta.shape[0]}-row delta"
                    )
                out[index] = out[index] + np.float32(scale) * delta
        return out


class TorchBackend(NumpyBackend):
    name = "torch"

    def __init__(self) -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - exercised only with torch
            raise ImportError("torch is not installed; the composer falls back to numpy") from exc
        super().__init__()
        self.torch = torch

    def merge_weight(self, base, contributions):
        np, torch = self.np, self.torch
        out = torch.as_tensor(np.asarray(base, dtype=np.float32)).clone()
        with torch.no_grad():
            for a, b, scale, gate_swap, rows in contributions:
                delta = torch.as_tensor(np.asarray(b, dtype=np.float32)) @ torch.as_tensor(
                    np.asarray(a, dtype=np.float32)
                )
                if gate_swap:
                    half = delta.shape[0] // 2
                    value, gate = delta[:half], delta[half:]
                    delta = torch.cat([gate, value], dim=0)
                if rows is None:
                    if tuple(delta.shape) != tuple(out.shape):
                        raise ValueError(f"delta {tuple(delta.shape)} != weight {tuple(out.shape)}")
                    out = out + float(scale) * delta
                else:
                    index = torch.as_tensor(np.asarray(rows, dtype=np.int64))
                    if index.shape[0] != delta.shape[0]:
                        raise ValueError(
                            f"{index.shape[0]} destination rows for a {delta.shape[0]}-row delta"
                        )
                    out[index] = out[index] + float(scale) * delta
        return out


def make_backend(kind: str = "auto"):
    if kind == "numpy":
        return NumpyBackend()
    if kind == "torch":
        return TorchBackend()
    try:
        return TorchBackend()
    except ImportError:
        return NumpyBackend()


def settings(alias: str, model_dir: str, *, port: int) -> dict:
    """Settings only -- no inherited launcher is ever printed."""

    spec = variant_contract.get(alias)
    flavor = sched.flavor_schedule(alias)
    return {
        "VARIANT_ID": alias,
        "MODEL": model_dir,
        "PARTITION": partition_name(spec),
        "HOST": "127.0.0.1",
        "PORT": str(port),
        "DTYPE": "half",
        "TASK_TYPE": "fl2va",
        "DLO": "0",
        "OFFLOAD_CONFIG": "",
        "LORA": "",
        "NUM_INFERENCE_STEPS": str(flavor.num_steps),
        "VIDEO_SHIFT": str(flavor.video_shift),
        "AUDIO_SHIFT": str(flavor.audio_shift),
        "SERVING_ENTRYPOINT": "runtime/serve_h3_variant.sh (owner: staging; not provided by this tool)",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alias", required=True, choices=sorted(variant_contract.VARIANTS))
    parser.add_argument("--model", type=Path, required=True, help="source trunk root (read-only)")
    parser.add_argument("--lora", type=Path, required=True, help="verified adapter .safetensors")
    parser.add_argument("--out", type=Path, required=True, help="new trunk directory to create")
    parser.add_argument("--apply", action="store_true", help="write the trunk (default is a dry run)")
    parser.add_argument("--zip", type=Path, help="also archive the published trunk")
    parser.add_argument("--backend", default="auto", choices=("auto", "torch", "numpy"))
    parser.add_argument("--json", type=Path, help="write the report here")
    args = parser.parse_args(argv)

    try:
        report = compose(
            alias=args.alias, model=args.model, lora=args.lora, out=args.out,
            backend_kind=args.backend, apply=args.apply, zip_path=args.zip,
        )
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as exc:
        payload = {"alias": args.alias, "applied": False,
                   "error": f"{type(exc).__name__}: {exc}", "candidate_not_deployment": True}
        text = json.dumps(payload, indent=2, sort_keys=True)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(text + "\n")
        print(text)
        return 2
    text = json.dumps(report.as_dict(), indent=2, sort_keys=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())