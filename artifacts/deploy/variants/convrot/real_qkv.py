"""Real-weight audit and reference for one DiT QKV projection.

String/offset parsing and the activation path are pure stdlib. The exact I32
reference uses NumPy integer arithmetic on the host as a *reference only*: the
deployment path stays on the device kernel, and no float GEMM is used to
replace the INT8 projection. Nothing here loads a model, imports torch, or
launches a kernel.

Conventions reused from quant_oracle: the regular group Hadamard in CK's
Kronecker order (group 256), whole-row symmetric I8 quantization with
ties-to-even, and the diagnostic scale floor. Those are the same synthetic
conventions already regression-tested, now applied to a full-width row.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct

M, K, N = 16, 5376, 21504
GROUP, NN = 256, 16
PANEL, PANELS = 64, N // 64
PANEL_BYTES, X_BYTES = PANEL * K, M * K
MAX_HEADER = 100 * 1024 * 1024
DTYPE_BYTES = {"I8": 1, "U8": 1, "F16": 2, "BF16": 2, "F32": 4, "I32": 4, "I64": 8}


class AuditError(RuntimeError):
    """Only constant codes are exported."""


def ensure(ok, code):
    if not ok:
        raise AuditError(code)


def parse_header(raw, file_size):
    """Return (header_dict, data_offset) from the bounded safetensors prefix."""
    ensure(len(raw) >= 8, "header_truncated")
    (length,) = struct.unpack_from("<Q", raw, 0)
    ensure(0 < length <= MAX_HEADER and 8 + length <= file_size, "header_length_invalid")
    ensure(len(raw) >= 8 + length, "header_truncated")
    try:
        header = json.loads(raw[8:8 + length].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditError("header_json_invalid") from exc
    ensure(type(header) is dict and header, "header_shape_invalid")
    return header, 8 + length


def tensor_table(header, data_offset, file_size):
    """Validate every tensor's dtype/shape/byte range; never trust the header."""
    ensure("__metadata__" not in header or type(header["__metadata__"]) is dict, "metadata_shape")
    table = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        ensure(type(meta) is dict and set(meta) == {"dtype", "shape", "data_offsets"}, "tensor_meta_shape")
        dtype, shape, offsets = meta["dtype"], meta["shape"], meta["data_offsets"]
        ensure(dtype in DTYPE_BYTES and type(shape) is list and shape and
               all(type(d) is int and d > 0 for d in shape), "tensor_dtype_or_shape")
        ensure(type(offsets) is list and len(offsets) == 2 and all(type(o) is int for o in offsets)
               and 0 <= offsets[0] <= offsets[1], "tensor_offsets")
        elements = math.prod(shape)
        ensure(elements * DTYPE_BYTES[dtype] == offsets[1] - offsets[0], "tensor_extent_mismatch")
        ensure(data_offset + offsets[1] <= file_size, "tensor_out_of_bounds")
        table[name] = {"dtype": dtype, "shape": list(shape),
                       "begin": data_offset + offsets[0], "end": data_offset + offsets[1]}
    ensure(table, "tensor_table_empty")
    return table


BLOCK = __import__("re").compile(r"(?:^|\.)(?:blocks?|layers?)\.(\d+)\.")


def locate_qkv(table, block=0):
    """Find the I8 [N,K] qkv projection of one block and its F32 output scale.

    The real file stores one such tensor per DiT block, so selection is by the
    explicit block index in the name, never by file order.
    """
    ensure(type(block) is int and block >= 0, "block_index_invalid")
    weights = [(name, meta) for name, meta in table.items()
               if meta["dtype"] == "I8" and meta["shape"] == [N, K] and "qkv" in name.lower()]
    selected = [(name, meta) for name, meta in weights
                if (match := BLOCK.search(name)) is not None and int(match[1]) == block]
    ensure(len(selected) == 1, "qkv_weight_not_unique")
    weights = selected
    wname, wmeta = weights[0]
    prefix = wname.rsplit(".", 1)[0] if "." in wname else ""
    scales = [(name, meta) for name, meta in table.items()
              if meta["dtype"] == "F32" and math.prod(meta["shape"]) == N
              and "scale" in name.lower() and (not prefix or name.startswith(prefix))]
    ensure(len(scales) == 1, "qkv_scale_not_unique")
    return (wname, wmeta), scales[0]


def read_range(fd, meta):
    size = meta["end"] - meta["begin"]
    chunks, got = [], 0
    while got < size:
        chunk = os.pread(fd, min(1 << 20, size - got), meta["begin"] + got)
        ensure(chunk, "short_read")
        chunks.append(chunk); got += len(chunk)
    data = b"".join(chunks)
    ensure(len(data) == size, "short_read")
    return data


def group_hadamard(group=GROUP):
    """H = R4 (x4) / sqrt(group), the same Kronecker order as quant_oracle."""
    ensure(group in (16, 256), "group_size_unsupported")
    r4 = ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1))
    signs = ((1,),)
    while len(signs) < group:
        signs = tuple(tuple(a * b for a in row for b in r4_row) for row in signs for r4_row in r4)
    norm = 1.0 / math.isqrt(group)
    return tuple(tuple(norm * sign for sign in row) for row in signs)


def build_activation(seed=20261208):
    """Deterministic finite rows -> grouped Hadamard -> whole-row I8 quantizer.

    Returns (rows_m_k_i8, row_scales). The rotation uses neumaier-free math.fsum
    on exact dyadic rows; quantization uses ties-to-even on value/scale and the
    same scale floor as quant_oracle. This is the reference activation for the
    integer projection, not a deployed quantizer for real model activations.
    """
    h = group_hadamard()
    rows = []
    for m in range(M):
        row = [math.sin(0.001 * ((m + 1) * (i + 3)) + 0.37 * seed % 1.0) for i in range(K)]
        rotated = []
        for start in range(0, K, GROUP):
            group = row[start:start + GROUP]
            for column in zip(*h):
                rotated.append(math.fsum(value * sign for value, sign in zip(group, column)))
        scale = max(max(map(abs, rotated)) / 127.0, 2.0 ** -20)
        quantized = bytes(max(-127, min(127, round(value / scale))) & 0xFF for value in rotated)
        rows.append(quantized)
    return b"".join(rows)


def reference_i32(x_mk, w_nk):
    """Exact signed-I8 dot products in int32 using NumPy integer matmul.

    The worst-case accumulator |dot| <= K*127*128 < 2**31, so int32 cannot wrap;
    this is asserted, not assumed. Panelwise to bound host memory.
    """
    bound = K * 127 * 128
    ensure(bound < 2 ** 31, "accumulator_bound_unsafe")
    try:
        import numpy as np
    except ImportError as exc:
        raise AuditError("numpy_required_for_reference") from exc
    x = np.frombuffer(x_mk, dtype=np.int8).reshape(M, K).astype(np.int32)
    w = np.frombuffer(w_nk, dtype=np.int8).reshape(N, K)
    out = np.empty((M, N), dtype=np.int32)
    for panel in range(PANELS):
        tile = w[panel * PANEL:(panel + 1) * PANEL].astype(np.int32)
        out[:, panel * PANEL:(panel + 1) * PANEL] = x @ tile.T
    ensure(out.dtype == np.int32 and out.shape == (M, N) and
           bound == K * 127 * 128, "reference_shape")
    return out


def blocked_mn(mn):
    """Logical [M,N] int32 -> the device's [N/16, M, 16] order, as bytes."""
    out = bytearray(M * N * 4)
    for n0 in range(N // NN):
        for m in range(M):
            words = mn[m, n0 * NN:(n0 + 1) * NN]
            struct.pack_into("<16i", out, ((n0 * M + m) * NN) * 4, *(int(v) for v in words))
    return bytes(out)


def unblocked_mn(raw):
    """Device order -> logical [M,N] bytes, plus the two signed witnesses."""
    import numpy as np
    ensure(type(raw) is bytes and len(raw) == M * N * 4, "blocked_readback_size")
    blocked = np.frombuffer(raw, dtype=np.int32).reshape(N // NN, M, NN)
    mn = np.transpose(blocked, (1, 0, 2)).reshape(M, N)
    return mn, (int(mn[0, 0]), int(mn[0, N - 1]))


def compare(raw, expected_mn):
    mn, witnesses = unblocked_mn(raw)
    diff = int((mn != expected_mn).sum())
    max_abs = int(np.abs(mn.astype(np.int64) - expected_mn.astype(np.int64)).max()) if diff else 0
    return {"words": M * N, "mismatching_i32_words": diff, "max_abs_i32_difference": max_abs,
            "got_i32_mn_sha256": hashlib.sha256(mn.astype("<i4").tobytes()).hexdigest(),
            "expected_i32_mn_sha256": hashlib.sha256(expected_mn.astype("<i4").tobytes()).hexdigest(),
            "witness_first": witnesses[0], "witness_last": witnesses[1],
            "exact_accumulator_match": diff == 0}


def audit(weights_path, block=0):
    """Read-only: header, tensor identity, activation and expected accumulator."""
    st = os.stat(weights_path, follow_symlinks=False)
    ensure(os.path.isfile(weights_path) and st.st_size > 0, "weights_not_regular")
    fd = os.open(weights_path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        ensure(os.fstat(fd).st_size == st.st_size, "weights_changed")
        prefix = os.pread(fd, min(MAX_HEADER + 8, st.st_size), 0)
        header, data_offset = parse_header(prefix, st.st_size)
        table = tensor_table(header, data_offset, st.st_size)
        (wname, wmeta), (sname, smeta) = locate_qkv(table, block)
        w_bytes = read_range(fd, wmeta)
        scale_bytes = read_range(fd, smeta)
        ensure(len(scale_bytes) == N * 4, "scale_size")
        ensure(os.fstat(fd).st_size == st.st_size, "weights_changed")
    finally:
        os.close(fd)
    x_mk = build_activation()
    expected = reference_i32(x_mk, w_bytes)
    blocked = blocked_mn(expected)
    return {
        "schema": "h3.convrot.real_qkv_audit/v1", "block": block,
        "weights_path": weights_path, "weights_bytes": st.st_size,
        "header_bytes": data_offset - 8, "header_sha256": hashlib.sha256(
            prefix[8:data_offset]).hexdigest(),
        "qkv_weight": {"name": wname, "dtype": wmeta["dtype"], "shape": wmeta["shape"],
                       "bytes": len(w_bytes), "sha256": hashlib.sha256(w_bytes).hexdigest()},
        "qkv_scale": {"name": sname, "dtype": smeta["dtype"], "shape": smeta["shape"],
                      "bytes": len(scale_bytes), "sha256": hashlib.sha256(scale_bytes).hexdigest()},
        "activation_sha256": hashlib.sha256(x_mk).hexdigest(),
        "expected_i32_mn_sha256": hashlib.sha256(expected.astype("<i4").tobytes()).hexdigest(),
        "blocked_bytes": len(blocked),
        "witness_first_last": [int(expected[0, 0]), int(expected[0, N - 1])],
        "worst_abs_accumulator": int(abs(expected).max()),
    }


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights")
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps({"activation_sha256": hashlib.sha256(build_activation()).hexdigest(),
                          "group_sha256": hashlib.sha256(
                              json.dumps(group_hadamard()).encode()).hexdigest()}, sort_keys=True))
        return 0
    ensure(args.weights, "usage")
    print(json.dumps(audit(args.weights, args.block), sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv[1:]))