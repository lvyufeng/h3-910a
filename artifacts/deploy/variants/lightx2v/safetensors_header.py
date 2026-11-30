#!/usr/bin/env python3
"""Dependency-light safetensors *header* reader plus streaming digests.

Why not ``safetensors``/``torch``: the guard must run on the reference server
before any model is loaded, must not fault 60+ GB into memory, and must stay
usable on a laptop that has neither package.  The container format is simple
and stable: ``u64 little-endian header length`` + JSON header + raw buffer.
This module reads only the header (a few hundred KiB) plus optional bounded
windows of the buffer.

Nothing here mutates a file, and nothing here decides policy; policy lives in
``inspect_artifact.py`` and ``variant_contract.py``.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

# safetensors dtype -> element size in bytes.
DTYPE_SIZES: Mapping[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

#: Cap on the JSON header we are willing to parse.  Real H3 headers are well
#: under 1 MiB; a larger one means the file is not what we were told it is.
MAX_HEADER_BYTES = 64 * 1024 * 1024


class SafetensorsFormatError(ValueError):
    """The file is not a well formed safetensors container."""


@dataclass(frozen=True)
class TensorEntry:
    name: str
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.begin

    @property
    def element_size(self) -> int:
        return DTYPE_SIZES[self.dtype]


def read_header(path: str | Path) -> tuple[dict[str, str], dict[str, TensorEntry]]:
    """Return ``(metadata, entries)`` from the header only."""

    file_path = Path(path)
    with file_path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise SafetensorsFormatError(f"{file_path}: shorter than the 8-byte length prefix")
        (length,) = struct.unpack("<Q", prefix)
        if length == 0 or length > MAX_HEADER_BYTES:
            raise SafetensorsFormatError(f"{file_path}: implausible header length {length}")
        raw = handle.read(length)
        if len(raw) != length:
            raise SafetensorsFormatError(f"{file_path}: truncated header")
        file_size = file_path.stat().st_size
    try:
        header = json.loads(raw)
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive
        raise SafetensorsFormatError(f"{file_path}: header is not JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise SafetensorsFormatError(f"{file_path}: header is not an object")

    metadata = header.pop("__metadata__", {}) or {}
    if not isinstance(metadata, dict):
        raise SafetensorsFormatError(f"{file_path}: __metadata__ is not an object")
    entries: dict[str, TensorEntry] = {}
    for name, spec in header.items():
        try:
            dtype = spec["dtype"]
            shape = tuple(int(v) for v in spec["shape"])
            begin, end = (int(v) for v in spec["data_offsets"])
        except (KeyError, TypeError, ValueError) as exc:
            raise SafetensorsFormatError(f"{file_path}: bad entry {name!r}: {exc}") from exc
        if dtype not in DTYPE_SIZES:
            raise SafetensorsFormatError(f"{file_path}: {name!r} has unsupported dtype {dtype!r}")
        if begin < 0 or end < begin:
            raise SafetensorsFormatError(f"{file_path}: {name!r} has bad offsets {begin}..{end}")
        expected = DTYPE_SIZES[dtype]
        for dim in shape:
            expected *= dim
        if expected != end - begin:
            raise SafetensorsFormatError(
                f"{file_path}: {name!r} declares {shape} {dtype} = {expected} B "
                f"but offsets span {end - begin} B"
            )
        entries[name] = TensorEntry(name, dtype, shape, begin, end)
    if entries:
        data_start = 8 + length
        buffer_bytes = max(entry.end for entry in entries.values())
        if data_start + buffer_bytes > file_size:
            raise SafetensorsFormatError(
                f"{file_path}: header addresses {data_start + buffer_bytes} B but file is {file_size} B"
            )
    return {str(k): str(v) for k, v in metadata.items()}, entries


def stream_sha256(path: str | Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """SHA-256 of the whole file with bounded memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_rows(
    path: str | Path,
    entry: TensorEntry,
    *,
    rows_per_chunk: int = 256,
) -> Iterator[Any]:
    """Yield the tensor as ``numpy`` row blocks, decoding BF16 when needed.

    ``numpy`` is imported lazily so header-only callers keep working without it.
    A 2-D tensor is chunked on the first axis; anything else is yielded whole
    (all LoRA factors are 2-D).  The caller must not retain every block.
    """

    import numpy as np  # noqa: PLC0415 - optional dependency by design

    data_start = _data_start(path)
    rows = entry.shape[0] if len(entry.shape) == 2 else 1
    per_row = entry.nbytes // rows
    step = max(1, min(rows_per_chunk, rows))
    with Path(path).open("rb") as handle:
        for start in range(0, rows, step):
            count = min(step, rows - start)
            handle.seek(data_start + entry.begin + start * per_row)
            block = handle.read(count * per_row)
            if len(block) != count * per_row:
                raise SafetensorsFormatError(f"{path}: truncated data for {entry.name!r}")
            array = np.frombuffer(block, dtype=np.uint8)
            yield _decode(array, entry.dtype).reshape((count, *entry.shape[1:]) if len(entry.shape) == 2 else entry.shape)


def read_tensor(path: str | Path, entry: TensorEntry) -> Any:
    """Read one whole tensor as ``numpy`` (use only for small tensors)."""

    import numpy as np  # noqa: PLC0415

    data_start = _data_start(path)
    with Path(path).open("rb") as handle:
        handle.seek(data_start + entry.begin)
        block = handle.read(entry.nbytes)
    if len(block) != entry.nbytes:
        raise SafetensorsFormatError(f"{path}: truncated data for {entry.name!r}")
    return _decode(np.frombuffer(block, dtype=np.uint8), entry.dtype).reshape(entry.shape)


def _data_start(path: str | Path) -> int:
    with Path(path).open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
    return 8 + length


def _decode(raw: Any, dtype: str) -> Any:
    import numpy as np  # noqa: PLC0415

    if dtype == "BF16":
        # BF16 is the top 16 bits of an FP32: widen, then reinterpret.
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    table = {
        "F16": np.float16,
        "F32": np.float32,
        "F64": np.float64,
        "I8": np.int8,
        "U8": np.uint8,
        "I16": np.int16,
        "U16": np.uint16,
        "I32": np.int32,
        "U32": np.uint32,
        "I64": np.int64,
        "U64": np.uint64,
        "BOOL": np.bool_,
    }
    if dtype not in table:
        raise SafetensorsFormatError(f"no numpy mapping for dtype {dtype!r}")
    return raw.view(table[dtype])


def encode_fp16(array: Any) -> bytes:
    """Encode a float array as little-endian FP16 bytes."""

    import numpy as np  # noqa: PLC0415

    return np.ascontiguousarray(array, dtype=np.float16).astype("<f2").tobytes()


def write_safetensors(path: str | Path, tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]],
                      metadata: Mapping[str, str] | None = None) -> None:
    """Write a container from already-encoded little-endian buffers.

    Kept deliberately small: it exists so the test suite can build synthetic
    fixtures without ``torch``/``safetensors`` installed.  Values are
    ``name -> (dtype, shape, raw little-endian bytes)``.
    """

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    offset = 0
    for name, (dtype, shape, payload) in tensors.items():
        expected = DTYPE_SIZES[dtype]
        for dim in shape:
            expected *= dim
        if expected != len(payload):
            raise SafetensorsFormatError(
                f"{name}: {shape} {dtype} needs {expected} B, got {len(payload)} B"
            )
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(payload)]}
        offset += len(payload)
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        handle.write(struct.pack("<Q", len(blob)))
        handle.write(blob)
        for _, _, payload in tensors.values():
            handle.write(payload)


__all__ = [
    "DTYPE_SIZES",
    "MAX_HEADER_BYTES",
    "SafetensorsFormatError",
    "TensorEntry",
    "encode_fp16",
    "iter_rows",
    "read_header",
    "read_tensor",
    "stream_sha256",
    "write_safetensors",
]