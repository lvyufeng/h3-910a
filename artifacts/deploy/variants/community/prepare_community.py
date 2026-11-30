#!/usr/bin/env python3
"""Prepare new native H3 shards on a designated Linux server, never a runtime.

Singularity: exact pinned full Comfy checkpoint -> native prefix/layout + F16.
Larry: exact pinned native LoRA -> FP32 offline W+B@A -> F16 native shards.
Source files are read-only; runtime CPU weight offload is not implemented.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import struct

from community_contract import (ARCH, BASE_REVISION, LARRY, PREFIX, RELEASES,
                                SINGULARITY, SOURCES, adapter_pairs, native_specs,
                                pinned_header, release, topology_plan, validate_header)

MAX_HEADER = 2 * 1024**2
INDEX = "model.safetensors.index.json"


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Tensor:
    path: Path
    data_start: int
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int


def container(path):
    path = Path(path)
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated safetensors prefix")
        size = struct.unpack("<Q", prefix)[0]
        if not 0 < size <= MAX_HEADER:
            raise ValueError("Unexpected safetensors header size")
        raw = handle.read(size)
        if len(raw) != size:
            raise ValueError("Truncated safetensors header")
    header = json.loads(raw, object_pairs_hook=unique_object)
    tensors = {}
    cursor = 0
    rows = [(key, entry) for key, entry in header.items() if key != "__metadata__"]
    for name, entry in sorted(rows, key=lambda item: item[1]["data_offsets"][0]):
        dtype, shape = entry["dtype"], tuple(entry["shape"])
        if dtype not in ("BF16", "F16", "F32") or any(type(x) is not int or x <= 0 for x in shape):
            raise ValueError(f"Unexpected dtype/shape: {name}")
        begin, end = entry["data_offsets"]
        if type(begin) is not int or type(end) is not int or begin != cursor or end - begin != math.prod(shape) * (4 if dtype == "F32" else 2):
            raise ValueError(f"Overlapping/gapped/invalid tensor offsets: {name}")
        tensors[name] = Tensor(path, 8 + size, dtype, shape, begin, end)
        cursor = end
    if not tensors or 8 + size + cursor != path.stat().st_size:
        raise ValueError("Container length differs from declared exact tensor span")
    return header, tensors


def whole_file_pin(path, *, size, digest):
    if not Path(path).is_file() or Path(path).stat().st_size != size or sha256(path) != digest:
        raise ValueError(f"Full size/SHA-256 pin failed: {path}")


def slice_bytes(entry, first=0, stop=None):
    rows = entry.shape[0] if entry.shape else 1
    stop = rows if stop is None else stop
    if not 0 <= first <= stop <= rows:
        raise ValueError("Tensor slice out of range")
    row_bytes = (entry.end - entry.begin) // rows
    with entry.path.open("rb") as handle:
        handle.seek(entry.data_start + entry.begin + first * row_bytes)
        raw = handle.read((stop - first) * row_bytes)
    if len(raw) != (stop - first) * row_bytes:
        raise ValueError("Truncated tensor payload")
    return raw


def row_permutation(rows, *, heads=56, head_dim=128):
    """Native grouped destination row -> source contiguous QKV row."""
    if rows != heads * head_dim * 3:
        raise ValueError("Unexpected QKV projection shape")
    return tuple(stream * heads * head_dim + head * head_dim + lane
                 for head in range(heads) for stream in range(3) for lane in range(head_dim))


def read_rows(entry, indices):
    """Read arbitrary ordered rows as contiguous runs, without full weight RAM."""
    indices = list(indices)
    if not indices:
        return b""
    result = []
    start = previous = indices[0]
    for index in indices[1:]:
        if index != previous + 1:
            result.append(slice_bytes(entry, start, previous + 1))
            start = index
        previous = index
    result.append(slice_bytes(entry, start, previous + 1))
    return b"".join(result)


def decode(raw, dtype, shape):
    import numpy as np
    if dtype == "BF16":
        value = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    else:
        value = np.frombuffer(raw, dtype="<f4" if dtype == "F32" else "<f2").astype(np.float32)
    return value.reshape(shape)


def encode_f16(value):
    import numpy as np
    if not np.isfinite(value).all() or (np.abs(value) > 65504).any():
        raise ValueError("Nonfinite/FP16-overflow source or merge; no clipping is allowed")
    return np.ascontiguousarray(value, dtype="<f2").tobytes()


def merge_chunk(base, a, b):
    """Pinned low-VRAM algebra; NOT equality to activation-space LoRA."""
    import numpy as np
    return np.asarray(base, dtype=np.float32) + np.asarray(b, dtype=np.float32) @ np.asarray(a, dtype=np.float32)


def transformed_chunks(name, source, *, source_contiguous_qkv, pair=None,
                       adapter=None, rows_per_chunk=256, heads=56, head_dim=128):
    rows = source.shape[0]
    qkv = name.endswith(".attn.qkv_proj.weight")
    permutation = row_permutation(rows, heads=heads, head_dim=head_dim) if qkv else None
    # F32 islands are byte-identical, not decoded/re-encoded.
    if source.dtype == "F32":
        if pair is not None:
            raise ValueError("Pinned Larry adapter may not modify FP32 islands")
        for start in range(0, rows, rows_per_chunk):
            yield slice_bytes(source, start, min(start + rows_per_chunk, rows))
        return
    a = None
    if pair is not None:
        a_entry = adapter[pair["a"]]
        a = decode(slice_bytes(a_entry), a_entry.dtype, a_entry.shape)
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        native_rows = range(start, stop)
        source_rows = permutation[start:stop] if source_contiguous_qkv and qkv else native_rows
        shape = (stop - start, *source.shape[1:])
        weight = decode(read_rows(source, source_rows), source.dtype, shape)
        if pair is not None:
            b_entry = adapter[pair["b"]]
            # Comfy LoRA B is contiguous [Q_all,K_all,V_all], official base is grouped.
            b_rows = permutation[start:stop] if qkv else native_rows
            b = decode(read_rows(b_entry, b_rows), b_entry.dtype, (stop - start, pair["rank"]))
            weight = merge_chunk(weight, a, b)
        yield encode_f16(weight)


def write_shard(path, entries, payload):
    header = {"__metadata__": {"format": "pt"}}
    cursor = 0
    for name, source in entries.items():
        dtype = "F32" if source.dtype == "F32" else "F16"
        end = cursor + math.prod(source.shape) * (4 if dtype == "F32" else 2)
        header[name] = {"dtype": dtype, "shape": list(source.shape), "data_offsets": [cursor, end]}
        cursor = end
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((-len(raw)) % 8)
    digest = hashlib.sha256()
    with path.open("xb") as handle:
        def write(blob):
            handle.write(blob)
            digest.update(blob)
        write(struct.pack("<Q", len(raw)))
        write(raw)
        for name, source in entries.items():
            count = 0
            for chunk in payload(name, source):
                count += len(chunk)
                write(chunk)
            expected = math.prod(source.shape) * (4 if source.dtype == "F32" else 2)
            if count != expected:
                raise ValueError(f"Wrong generated byte count for {name}: {count} != {expected}")
        handle.flush()
        os.fsync(handle.fileno())
    container(path)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def pinned_json(name):
    records = json.loads((SOURCES / "base_code_receipts.json").read_text())
    record = next(row for row in records if row["file"] == name)
    data = (SOURCES / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError("Bundled base metadata digest mismatch")
    return json.loads(data)


def validate_base(model, selected):
    partition = model / selected.partition
    for name, local in ((f"{selected.partition}_model_index.json", partition / "model_index.json"),
                        (f"{selected.partition}_transformer_config.json", partition / "transformer/config.json")):
        if json.loads(local.read_text()) != pinned_json(name):
            raise ValueError(f"Base config differs from pinned upstream: {local}")
    return partition


def load_official_base(partition):
    index = json.loads((partition / "transformer" / INDEX).read_text(), object_pairs_hook=unique_object)
    if index != pinned_json("FL2VA_transformer_model.safetensors.index.json"):
        raise ValueError("Base shard index is not the pinned original FL2VA checkpoint")
    locked = json.loads((SOURCES / "base_fl2va_shards.json").read_text())
    if locked["revision"] != BASE_REVISION:
        raise ValueError("Base LFS pin revision mismatch")
    tensors = {}
    for shard in sorted(set(index["weight_map"].values())):
        if not re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", shard):
            raise ValueError("Unexpected shard path")
        path = partition / "transformer" / shard
        pin = locked["shards"][shard]
        whole_file_pin(path, size=pin["bytes"], digest=pin["sha256"])
        _, entries = container(path)
        for name, entry in entries.items():
            if name in tensors or index["weight_map"].get(name) != shard:
                raise ValueError("Duplicate or unindexed base tensor")
            tensors[name] = entry
    if {k: (v.dtype, v.shape) for k, v in tensors.items()} != native_specs():
        raise ValueError("Base does not match the exact unpruned native topology")
    return tensors, index


def prepare(*, alias, artifact, base_model, out, expect_host, apply=False, steps=None):
    selected = release(alias)
    plan = topology_plan(alias, steps)
    # Header facts and pins-only plan can run on any machine; no tensor IO.
    if not apply:
        return {**plan, "applied": False, "mode": "pins-only-plan", "output": str(out)}
    if os.uname().sysname != "Linux" or socket.gethostname() != expect_host:
        raise ValueError("Apply requires the explicitly designated Linux preparation server")
    out, base_model, artifact = Path(out), Path(base_model), Path(artifact)
    if not out.is_absolute() or out.resolve() != out or not out.parent.is_dir():
        raise ValueError("Output requires an existing canonical absolute parent")
    for src in (base_model.resolve(), artifact.resolve()):
        if out == src or src in out.parents or out in src.parents:
            raise ValueError("Output and source trees must be disjoint")
    staging = out.with_name(out.name + ".partial")
    claim = out.with_name(out.name + ".prepare.claim")
    if out.exists() or out.is_symlink() or staging.exists() or staging.is_symlink():
        raise FileExistsError("Refuse existing output or partial output; choose a new run ID")
    partition = validate_base(base_model, selected)
    whole_file_pin(artifact, size=selected.size, digest=selected.sha256)
    header, artifact_tensors = container(artifact)
    validate_header(header, selected)
    if selected is SINGULARITY:
        tensors = {name[len(PREFIX):]: value for name, value in artifact_tensors.items()}
        index = pinned_json("Ref2VA_transformer_model.safetensors.index.json")
    else:
        tensors, index = load_official_base(partition)
    if set(tensors) != set(index["weight_map"]):
        raise ValueError("Pinned destination index and source keyset disagree")
    expected_bytes = sum(math.prod(x.shape) * (4 if x.dtype == "F32" else 2) for x in tensors.values())
    if shutil.disk_usage(out.parent).free < expected_bytes + 2 * 1024**3:
        raise ValueError("Insufficient space for a new trunk plus 2 GiB reserve")
    # Check optional numerical dependency before creating a persistent output claim.
    import numpy  # noqa: F401
    with claim.open("x") as handle:
        json.dump({"alias": alias, "host": expect_host, "pid": os.getpid()}, handle)
    staging.mkdir(mode=0o700)
    report = {**plan, "applied": False, "source_modified": False, "artifact_full_sha_verified": True,
              "base_full_shards_verified": selected is LARRY, "shards": {}, "output": str(out)}
    try:
        target = staging / selected.partition / "transformer"
        target.mkdir(parents=True)
        pairs = adapter_pairs() if selected is LARRY else {}
        for shard in sorted(set(index["weight_map"].values())):
            entries = {name: tensors[name] for name in sorted(tensors) if index["weight_map"][name] == shard}
            report["shards"][shard] = write_shard(target / shard, entries,
                lambda name, src: transformed_chunks(name, src,
                    source_contiguous_qkv=selected is SINGULARITY,
                    pair=pairs.get(name), adapter=artifact_tensors))
        index["metadata"] = {**index.get("metadata", {}), "total_size": expected_bytes}
        (target / INDEX).write_text(json.dumps(index, indent=2) + "\n")
        (target / "config.json").write_text(json.dumps(pinned_json(f"{selected.partition}_transformer_config.json"), indent=2) + "\n")
        model_index = pinned_json(f"{selected.partition}_model_index.json")
        (target.parent / "model_index.json").write_text(json.dumps(model_index, indent=2) + "\n")
        # Native readers can reuse original preprocessing/encoder/VAE assets. The
        # transformer is physically new; these links do not mutate their targets.
        for child in sorted(partition.iterdir()):
            if child.name not in ("transformer", "model_index.json", "prepare_receipt.json"):
                (target.parent / child.name).symlink_to(child.resolve())
        # Do not link an unrelated root file over our independently generated
        # preparation receipt (or over a root-level HF loader descriptor).
        for child in sorted(base_model.iterdir()):
            if child.is_dir() and child.name != selected.partition:
                (staging / child.name).symlink_to(child.resolve())
        report.update(applied=True, completed=True,
                      arithmetic="F16(F32(W)+F32(B)@F32(A)), alpha/rank=1" if selected is LARRY else "Comfy prefix/contiguous-QKV to native grouped-QKV; BF16 to F16; F32 copied byte-identically")
        (staging / "prepare_receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        if out.exists() or out.is_symlink():
            raise FileExistsError("Output appeared before publication")
        os.rename(staging, out)
        return report
    except BaseException as exc:
        report.update(applied=False, completed=False, failure={"type": type(exc).__name__, "message": str(exc)},
                      recovery="Private partial and persistent claim retained; inspect and choose a new run ID. Source files unchanged.")
        if staging.is_dir():
            (staging / "prepare_failure.json").write_text(json.dumps(report, indent=2) + "\n")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alias", choices=RELEASES, required=True)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--expect-host")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.apply and any(value is None for value in (args.artifact, args.base_model, args.out, args.expect_host)):
        parser.error("--apply requires --artifact, --base-model, --out and --expect-host")
    print(json.dumps(prepare(alias=args.alias, artifact=args.artifact, base_model=args.base_model,
                             out=args.out, expect_host=args.expect_host, apply=args.apply, steps=args.steps), indent=2))


if __name__ == "__main__":
    main()
