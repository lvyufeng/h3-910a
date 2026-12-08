"""K-chunked variant of the production emitter: the activation slab is cut along K.

The base emitter keeps every one of its M rows times all K columns in L1, which
only fits because the verified kernel used M=16. At production token tiles the
slab grows linearly with M, so this variant keeps one K slice of the activation
and of the weight panel per step and accumulates the matmul across slices. Byte
budgets are checked against the largest local footprint that has actually
compiled and run (the B05 kernel: 430,080 bytes).

Source only. Importing needs no TIK, no CANN, no device and no file IO; the
graph is recorded through a caller-supplied TIK handle. Status: NOT compiled,
NOT device-validated, performance NOT measured, weights never loaded.
"""
from __future__ import annotations

if __package__:
    from . import production_i8_core as core
else:
    import production_i8_core as core

C0 = core.C0
PANEL = core.PANEL
N0 = core.N0
AUX_BYTES = core.AUX_BYTES
SCHEMA = 'h3.convrot.production_i8_chunked/v1'
# Largest local-tensor footprint that has actually compiled and run (B05).
PROVEN_L1_BYTES = 430_080


def _validate(M, K, k_chunk):
    if type(k_chunk) is not int or k_chunk <= 0:
        raise ValueError("k_chunk must be a positive int")
    if k_chunk % C0:
        raise ValueError("k_chunk must be a multiple of the K chunk granularity")
    if K % k_chunk:
        raise ValueError("k_chunk must divide K")
    if M % 4:
        raise ValueError("token tile must be a multiple of 4 for the archived writeback")


def emit_chunked_kernel(tik, M, K, N, BLOCKS, k_chunk, kernel_name,
                        l1_budget=None):
    """Record the K-chunked variant: the activation slab is cut along K.

    The verified kernel holds every one of its M rows times all K columns in L1,
    which only fits at M=16. Here each step keeps one ``k_chunk`` slice of the
    activation and of the weight panel, accumulates the matmul across chunks
    (``init_l1out`` true on the first chunk, false afterwards), and writes the
    output panel once. Bytes are checked against the largest local footprint that
    has actually compiled and run; nothing is built, launched or timed.

    Status: NOT compiled, NOT device-validated, performance NOT measured.
    """
    geometry = core.derive(M, K, N, BLOCKS)
    if type(kernel_name) is not str or not kernel_name:
        raise ValueError("kernel_name must be a non-empty str")
    _validate(M, K, k_chunk)
    if tik.scope_cbuf_out != "local.L0C":
        raise ValueError("unexpected SDK L0C scope")
    if l1_budget is None:
        l1_budget = PROVEN_L1_BYTES
    k1, panels, steps = geometry["K1"], geometry["PANELS"], geometry["STEPS"]
    chunks = K // k_chunk
    kc1 = k_chunk // C0
    a_bytes = M * k_chunk
    b_bytes = PANEL * k_chunk
    output_panel_bytes = M * PANEL * 4
    l1_bytes = a_bytes + b_bytes
    if l1_bytes > l1_budget:
        raise ValueError(f"chunk local bytes {l1_bytes} exceed the proven budget {l1_budget}")
    t = tik.Tik(disable_debug=True)
    x = t.Tensor("int8", (k1, M, C0), name="x_gm", scope=tik.scope_gm)
    w = t.Tensor("int8", (panels, k1, PANEL, C0), name="w_gm", scope=tik.scope_gm)
    aux0 = t.Tensor("int8", (AUX_BYTES,), name="abi_aux0_gm", scope=tik.scope_gm)
    aux1 = t.Tensor("int8", (AUX_BYTES,), name="abi_aux1_gm", scope=tik.scope_gm)
    y = t.Tensor("int32", (N // N0, M, N0), name="y_gm", scope=tik.scope_gm)
    with t.for_range(0, BLOCKS, block_num=BLOCKS) as block:
        a = t.Tensor("int8", (kc1, M, C0), name="x_l1", scope=tik.scope_cbuf)
        b = t.Tensor("int8", (kc1, PANEL, C0), name="w_l1", scope=tik.scope_cbuf)
        c = t.Tensor("int32", (PANEL // N0, M, N0), name="y_l0c", scope=tik.scope_cbuf_out)
        ub = t.Tensor("int32", (PANEL // N0, M, N0), name="y_ub", scope=tik.scope_ubuf)
        with t.for_range(0, steps) as step:
            panel = step * BLOCKS + block
            with t.new_stmt_scope(disable_sync=False):
                for kc in range(chunks):
                    t.data_move(a, x[kc * kc1, 0, 0], 0, 1, a_bytes // 32, 0, 0)
                    t.data_move(b, w[panel, kc * kc1, 0, 0], 0, 1, b_bytes // 32, 0, 0)
                    t.matmul(c, a, b, M, k_chunk, PANEL, init_l1out=(kc == 0))
                t.tensor_mov(ub, c, "m", 1, output_panel_bytes // 1024, 0, 0)
                t.data_move(y[panel * (PANEL // N0), 0, 0], ub, 0, 1,
                            output_panel_bytes // 32, 0, 0)
    return t, kernel_name, (x, w, aux0, aux1), (y,)


def describe_chunked(M, K, N, BLOCKS, k_chunk, l1_budget=None):
    """Serialisable description of a chunked tile; nothing measured."""
    geometry = core.derive(M, K, N, BLOCKS)
    if type(k_chunk) is not int or k_chunk <= 0 or K % k_chunk or k_chunk % C0:
        raise ValueError("invalid k_chunk")
    if M % 4:
        raise ValueError("token tile must be a multiple of 4 for the archived writeback")
    if l1_budget is None:
        l1_budget = PROVEN_L1_BYTES
    chunks = K // k_chunk
    a_bytes = M * k_chunk
    b_bytes = PANEL * k_chunk
    return {
        "schema": SCHEMA,
        "kernel_name": f"{core.kernel_name_for(M, K, N, BLOCKS)}_kc{k_chunk}",
        "shape_mkn": [M, K, N],
        "weight_shape_nk": [N, K],
        "block_dim": BLOCKS,
        "k_chunk": k_chunk,
        "k_chunks": chunks,
        "k_per_matmul": k_chunk,
        "total_k": K,
        "l1_activation_bytes": a_bytes,
        "l1_weight_bytes": b_bytes,
        "l1_total_bytes": a_bytes + b_bytes,
        "l1_budget_bytes": l1_budget,
        "within_proven_budget": a_bytes + b_bytes <= l1_budget,
        "weight_reads_per_core": geometry["STEPS"],
        "act_reads_per_core": geometry["STEPS"] * chunks,
        "output_i32_words": geometry["output_i32_words"],
        "not_compiled": True,
        "device_validated": False,
        "performance_measured": False,
        "weights_loaded": False,
    }


def describe_chunked(M, K, N, BLOCKS, k_chunk, l1_budget=None):
    """Serialisable description of a chunked tile; nothing measured."""
    geometry = core.derive(M, K, N, BLOCKS)
    _validate(M, K, k_chunk)
    if l1_budget is None:
        l1_budget = PROVEN_L1_BYTES
    chunks = K // k_chunk
    a_bytes = M * k_chunk
    b_bytes = PANEL * k_chunk
    return {
        "schema": SCHEMA,
        "kernel_name": f"{core.kernel_name_for(M, K, N, BLOCKS)}_kc{k_chunk}",
        "shape_mkn": [M, K, N],
        "weight_shape_nk": [N, K],
        "block_dim": BLOCKS,
        "k_chunk": k_chunk,
        "k_chunks": chunks,
        "k_per_matmul": k_chunk,
        "total_k": K,
        "l1_activation_bytes": a_bytes,
        "l1_weight_bytes": b_bytes,
        "l1_total_bytes": a_bytes + b_bytes,
        "l1_budget_bytes": l1_budget,
        "within_proven_budget": a_bytes + b_bytes <= l1_budget,
        "weight_reads_per_core": geometry["STEPS"],
        "act_reads_per_core": geometry["STEPS"] * chunks,
        "output_i32_words": geometry["output_i32_words"],
        "not_compiled": True,
        "device_validated": False,
        "performance_measured": False,
        "weights_loaded": False,
    }
