"""Source-only TIK I8×I8→I32 micro candidate; no SDK import or BuildCCE.

The two fixed shapes use the saved 910-series TIK C0/CUBE layout. The
emitter accepts a separately reviewed SDK handle; importing this module and
`--describe` use only the standard library. An emitted graph is not a built
or executed kernel. Never use this probe as an H3 projection or as a fallback.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import struct

if __package__:
    from .quant_oracle import make_gemm_fixture
else:
    from quant_oracle import make_gemm_fixture

M, N = 16, 32
K_VALUES = (256, 2048)
S8_C0, ACC_C0 = 32, 16
C_BYTES = M * N * 4
ACC_WITNESS = 33_032_065  # 2048*127**2 - 127; not representable as FP32.


def _check_k(k: int) -> None:
    if type(k) is not int or k not in K_VALUES:
        raise ValueError("this diagnostic permits only K=256 or K=2048")


def pack_i8_blocked(rows, k: int, count: int) -> bytes:
    """Pack X[M,K] or saved W[N,K] as [K/32, M or N, 32].

    W is already N,K: this is layout packing, not a second rotation, scale
    application, or conversion to a floating-point tensor. A logical matmul
    sees W transposed. `b` below is in TIK's blocked B layout, not dense K,N.
    """
    _check_k(k)
    if type(count) is not int or count not in (M, N):
        raise ValueError("invalid matrix height")
    if len(rows) != count or any(len(row) != k for row in rows):
        raise ValueError("invalid logical input shape")
    if any(type(x) is not int or not -128 <= x <= 127 for row in rows for x in row):
        raise ValueError("expected signed INT8 input")
    return bytes(
        x & 0xFF
        for begin in range(0, k, S8_C0)
        for row in rows
        for x in row[begin : begin + S8_C0]
    )


def decode_acc_n1_m_n0(raw: bytes) -> tuple[int, ...]:
    """Decode exact little-endian signed I32 words into logical row-major M,N."""
    if type(raw) is not bytes or len(raw) != C_BYTES:
        raise ValueError("expected exactly 2048 bytes of blocked INT32 output")
    data = struct.unpack(f"<{M * N}i", raw)
    return tuple(
        data[(n // ACC_C0 * M + m) * ACC_C0 + (n % ACC_C0)]
        for m in range(M)
        for n in range(N)
    )


def make_tile_fixture(k: int) -> dict:
    """No model weights, dynamic quantization, scale, or float epilogue."""
    _check_k(k)
    base = make_gemm_fixture()
    m0, k0, n0 = base["shape"]
    if (m0, k0, n0) != (8, 256, N):
        raise ValueError("unexpected independent GEMM fixture shape")
    a = tuple(row * (k // k0) for row in base["x_i8"])
    a += ((0,) * k,) * (M - m0)
    b = tuple(row * (k // k0) for row in base["weight_nk_i8"])
    if k == 2048:
        # Exactness above 2^24 despite a nonuniform, aligned K dimension.
        a = a[:8] + ((127,) * k, (-127,) * k) + a[10:]
        b = b[:16] + ((127,) * (k - 1) + (126,),) + b[17:]
    logical_acc = tuple(sum(x * y for x, y in zip(ar, br)) for ar in a for br in b)
    if k == 256 and logical_acc[: m0 * N] != tuple(v for row in base["acc_i32"] for v in row):
        raise ValueError("small tile must preserve the independent fixture")
    if k == 2048 and (logical_acc[8 * N + 16], logical_acc[9 * N + 16]) != (ACC_WITNESS, -ACC_WITNESS):
        raise ValueError("missing signed odd accumulators above 2**24")
    return {
        "scope": "synthetic integer accumulator, not a model or native parity",
        "shape_mkn": (M, k, N),
        "a_k1_m_k0": pack_i8_blocked(a, k, M),
        "b_k1_n_k0": pack_i8_blocked(b, k, N),
        "expected_i32_mn": struct.pack(f"<{M * N}i", *logical_acc),
    }


def compare_acc(fixture: dict, got_n1_m_n0: bytes) -> dict:
    """Return exact integer comparison only. This cannot attest kernel dispatch."""
    shape = fixture["shape_mkn"]
    if type(shape) is not tuple or len(shape) != 3 or shape[0] != M or shape[2] != N:
        raise ValueError("unexpected accumulator reference geometry")
    k = shape[1]
    _check_k(k)
    expected_raw = fixture["expected_i32_mn"]
    if type(expected_raw) is not bytes or len(expected_raw) != C_BYTES:
        raise ValueError("invalid logical INT32 reference")
    expected = struct.unpack(f"<{M * N}i", expected_raw)
    got = decode_acc_n1_m_n0(got_n1_m_n0)
    got_raw = struct.pack(f"<{M * N}i", *got)
    mismatches = sum(x != y for x, y in zip(got, expected))
    verdict = {
        "words": M * N,
        "mismatching_i32_words": mismatches,
        "max_abs_i32_difference": max(abs(x - y) for x, y in zip(got, expected)),
        "got_i32_mn_sha256": sha256(got_raw).hexdigest(),
        "expected_i32_mn_sha256": sha256(expected_raw).hexdigest(),
        "exact_accumulator_match": mismatches == 0,
    }
    if k == 2048:
        verdict["signed_witness_match"] = (got[8 * N + 16], got[9 * N + 16]) == (ACC_WITNESS, -ACC_WITNESS)
    return verdict


def emit_kernel(tik, k: int):
    """Return (tik_instance, kernel_name, inputs, outputs); does not build.

    Follow the archived two-stage L0C→UB→GM writeback, not direct GM fixpipe.
    R82 exercised that route with FP32 accumulators on a same-generation
    device. INT32 transfer and true 910A compilation are unverified here.
    A/B start at their L1 allocations (512 B alignment); C starts at its
    L0C allocation (1024 B alignment). The candidate has the historical
    five-GM argument order: two I8 operands, two unused compatibility
    buffers, and the I32 output. A future launcher must verify that the
    resulting ABI retains this order before it can reuse that bridge.
    The target is chosen by the real pre-staged environment, never by
    overriding it from this module.
    """
    _check_k(k)
    if tik.scope_cbuf_out != "local.L0C":
        raise ValueError("unexpected SDK L0C scope")
    name = f"h3_convrot_i8_m{M}_k{k}_n{N}"
    t = tik.Tik(disable_debug=True)
    ashape, bshape, cshape = (k // S8_C0, M, S8_C0), (k // S8_C0, N, S8_C0), (N // ACC_C0, M, ACC_C0)
    a = t.Tensor("int8", ashape, name="x_gm", scope=tik.scope_gm)
    b = t.Tensor("int8", bshape, name="w_gm", scope=tik.scope_gm)
    aux0 = t.Tensor("int8", (32,), name="abi_aux0_gm", scope=tik.scope_gm)
    aux1 = t.Tensor("int8", (32,), name="abi_aux1_gm", scope=tik.scope_gm)
    c = t.Tensor("int32", cshape, name="y_gm", scope=tik.scope_gm)
    with t.for_range(0, 1, block_num=1):
        a_l1 = t.Tensor("int8", ashape, name="x_l1", scope=tik.scope_cbuf)
        b_l1 = t.Tensor("int8", bshape, name="w_l1", scope=tik.scope_cbuf)
        c_l0 = t.Tensor("int32", cshape, name="y_l0c", scope=tik.scope_cbuf_out)
        c_ub = t.Tensor("int32", cshape, name="y_ub", scope=tik.scope_ubuf)
        t.data_move(a_l1, a, 0, 1, M * k // 32, 0, 0)
        t.data_move(b_l1, b, 0, 1, N * k // 32, 0, 0)
        t.matmul(c_l0, a_l1, b_l1, M, k, N, init_l1out=True)
        t.tensor_mov(c_ub, c_l0, "m", 1, C_BYTES // 1024, 0, 0)
        t.data_move(c, c_ub, 0, 1, C_BYTES // 32, 0, 0)
    return t, name, (a, b, aux0, aux1), (c,)


def describe() -> dict:
    variants = []
    for k in K_VALUES:
        fixture = make_tile_fixture(k)
        variants.append({
            "shape_mkn": fixture["shape_mkn"],
            "k0": S8_C0,
            "n0": ACC_C0,
            "payload_sha256": {key: sha256(value).hexdigest() for key, value in fixture.items() if type(value) is bytes},
        })
    return {
        "emitter_only": True,
        "compiled_or_executed": False,
        "no_model_or_device_needed": True,
        "native_kernel_dispatch_verified": False,
        "precision_accepted": False,
        "operands": "signed INT8",
        "output": "signed INT32, no scale or bias",
        "witness_i32": [ACC_WITNESS, -ACC_WITNESS],
        "variants": variants,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(describe(), sort_keys=True))
