"""Fixed H3 QKV integer core for one 16-row slab; source only, no SDK import.

X is *already* rotated and quantized (one activation scale per original row).
W is the serialized signed [21504,5376] matrix, repacked panel by panel without
changing a byte's value. Neither the rotation/quantizer nor scales, bias or the
output conversion belong to this accumulator. There is no CPU inference path,
compiler, registration or launch entry point in this module.
"""
from __future__ import annotations

import struct

M, K, N = 16, 5376, 21504
PANEL, BLOCKS = 64, 24
C0, N0 = 32, 16
PANELS, K1 = N // PANEL, K // C0
STEPS = PANELS // BLOCKS
X_BYTES, PANEL_BYTES = M * K, PANEL * K
C_PANEL_BYTES = M * PANEL * 4
KERNEL = "h3_convrot_qkv_i8_m16_k5376_n21504_b24"
DIT_SHA256 = "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"


def _raw(data, size):
    v = memoryview(data)
    if (v.ndim != 1 or not v.c_contiguous or v.itemsize != 1 or
            v.format not in ("B", "b", "c") or v.nbytes != size):
        raise ValueError(f"expected one contiguous {size}-byte buffer")
    return v.cast("B")


def _panel_index(panel):
    if type(panel) is not int or not 0 <= panel < PANELS:
        raise ValueError("QKV panel out of range")
    return panel


def _pack_k1_rows_k0(data, rows):
    """Pure layout permutation, dense row-major signed bytes -> [K1,rows,32]."""
    src = _raw(data, rows * K)
    out = bytearray(rows * K)
    for k1 in range(K1):
        plane = k1 * rows * C0
        for row in range(rows):
            start = row * K + k1 * C0
            dest = plane + row * C0
            out[dest:dest + C0] = src[start:start + C0]
    return out


def pack_activation_i8(data):
    """Physical activation operand, after the independently audited quantizer."""
    return _pack_k1_rows_k0(data, M)


def pack_weight_panel_i8(data):
    """Pack exactly 64 successive rows of saved W; no cast/rotation/transpose GEMM."""
    return _pack_k1_rows_k0(data, PANEL)


def iter_weight_panels(dense_nk):
    """Consume a read-only byte view of the entire verified W; yield (GM offset, panel).

    A caller on the asset host can mmap the tensor payload and stream the panels
    into a shared read-only staging artifact. Never send original or repacked W
    through the controller. File identity/pins and output integrity are the
    caller's responsibility. Only one new panel need be retained at a time.
    """
    view = _raw(dense_nk, N * K)
    if not view.readonly:
        raise ValueError("expected a read-only view of the pinned weight tensor")
    for panel in range(PANELS):
        start = panel * PANEL_BYTES
        yield start, pack_weight_panel_i8(view[start:start + PANEL_BYTES])


def read_i32_panel(data):
    """Read one contiguous four-N1 I32 panel in logical [16,64] order, for audits."""
    v = _raw(data, C_PANEL_BYTES)
    return tuple(struct.unpack_from("<i", v, (((n // N0) * M + m) * N0 + n % N0) * 4)[0]
                 for m in range(M) for n in range(PANEL))


def panel_offsets(panel):
    """Byte lanes of a single nonoverlapping W and output tile in GM."""
    p = _panel_index(panel)
    return p * PANEL_BYTES, p * C_PANEL_BYTES


def describe():
    return {
        "schema": "h3.convrot.qkv_i8_slab/v1", "dit_sha256_not_loaded": DIT_SHA256,
        "kernel_name": KERNEL, "shape_mkn": [M, K, N], "weight_shape_nk": [N, K],
        "gm_shapes": {"x": [K1, M, C0], "w": [PANELS, K1, PANEL, C0],
                      "aux0": [32], "aux1": [32], "y": [N // N0, M, N0]},
        "block_dim": BLOCKS, "panels_per_block": STEPS, "output_panels": PANELS,
        "columns_per_panel": PANEL, "k_per_matmul": K, "output_i32_words": M * N,
        "worst_abs_accumulator_bound": K * 128 * 128,
        "intended_host_launches_per_slab": 1,
        "explicit_bytes_per_block": {"l1_x": X_BYTES, "l1_w": PANEL_BYTES,
                                    "l0c_i32": C_PANEL_BYTES, "ub_i32": C_PANEL_BYTES},
        "gm_payload_bytes": {"x": X_BYTES, "w": N * K, "aux0": 32, "aux1": 32, "y": M * N * 4},
        "intended_gm_to_l1_bytes": {"x": BLOCKS * X_BYTES, "w": K * N},
        "compiled_or_launched": False, "weights_loaded": False,
        "full_projection_validated": False, "performance_measured": False,
    }


def emit_kernel(tik):
    """Return one TIK graph, its name and the four input / one output GM tensors.

    blockDim=24 is a scheduling *choice*: future admission must confirm actual
    core count >=24 and SDK memory budgets. Each block owns 14 disjoint output
    panels. TIK may internally tile K into MMAD operations but cannot return a
    partial to the host. Explicit local tensors are not a compiled memory map.
    """
    if tik.scope_cbuf_out != "local.L0C":
        raise ValueError("unexpected SDK L0C scope")
    t = tik.Tik(disable_debug=True)
    x = t.Tensor("int8", (K1, M, C0), name="x_gm", scope=tik.scope_gm)
    w = t.Tensor("int8", (PANELS, K1, PANEL, C0), name="w_gm", scope=tik.scope_gm)
    aux0 = t.Tensor("int8", (32,), name="abi_aux0_gm", scope=tik.scope_gm)
    aux1 = t.Tensor("int8", (32,), name="abi_aux1_gm", scope=tik.scope_gm)
    y = t.Tensor("int32", (N // N0, M, N0), name="y_gm", scope=tik.scope_gm)
    with t.for_range(0, BLOCKS, block_num=BLOCKS) as core:
        a = t.Tensor("int8", (K1, M, C0), name="x_l1", scope=tik.scope_cbuf)
        b = t.Tensor("int8", (K1, PANEL, C0), name="w_l1", scope=tik.scope_cbuf)
        c = t.Tensor("int32", (PANEL // N0, M, N0), name="y_l0c", scope=tik.scope_cbuf_out)
        ub = t.Tensor("int32", (PANEL // N0, M, N0), name="y_ub", scope=tik.scope_ubuf)
        t.data_move(a, x, 0, 1, X_BYTES // 32, 0, 0)
        with t.for_range(0, STEPS) as step:
            panel = step * BLOCKS + core
            with t.new_stmt_scope(disable_sync=False):
                t.data_move(b, w[panel, 0, 0, 0], 0, 1, PANEL_BYTES // 32, 0, 0)
                t.matmul(c, a, b, M, K, PANEL, init_l1out=True)
                t.tensor_mov(ub, c, "m", 1, C_PANEL_BYTES // 1024, 0, 0)
                t.data_move(y[panel * (PANEL // N0), 0, 0], ub, 0, 1, C_PANEL_BYTES // 32, 0, 0)
    return t, KERNEL, (x, w, aux0, aux1), (y,)
