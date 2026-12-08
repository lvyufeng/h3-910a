"""Parameterised source-only TIK I8xI8->I32 emitter for the four production projections.

Shapes follow the official MiniMax-AI/MiniMax-H3 FL2VA transformer configuration:
hidden 5376, 56 heads x 128 head_dim = 7168, FFN 14336, 50 layers. The QKV
projection is 3 x 7168 = 21504 wide, the fused gate+up projection is
2 x 14336 = 28672 wide, and the attention output / MLP down projections consume
7168 / 14336 rows. Those four (K, N) pairs sum to exactly the audited per-block
INT8 payload of 385_351_680 elements, and 385_351_680 x 50 copies equals the
audited 19_267_584_000 elements. The totals are audit inputs; the per-shape
split is an arithmetic derivation, not a measurement. The reconciled local record
of these shapes and totals is production_kernel_plan.py.

Tile constants are inherited unchanged from the numerically verified fixed-shape
B05 emitter qkv_i8_slab.py: 64-column panels, 32-deep K chunks, 16-wide output
tiles. The per-shape block split is the largest divisor of N//PANEL that is at
most MAX_BLOCKS, so every core owns the same number of panels and the emitted
loop needs no data-dependent branch and no partial panel.

Status markers: NOT compiled; NOT device-validated; performance NOT measured.
Importing this module needs no TIK, no CANN, no device and no filesystem access;
emit_kernel() only records a graph through a caller-supplied TIK handle. Explicit
local-tensor bytes scale with the token tile M, so the M=16 on-chip budget that
B05 exercised does not carry over: core count and L1/L0C/UB admission remain open
for every production tile, and nothing here asserts that a tile fits.
"""
from __future__ import annotations

PANEL, C0, N0 = 64, 32, 16
MAX_BLOCKS = 24
HIDDEN = 5376
COPIES_PER_KIND = 50
AUDITED_I8_ELEMENTS = 19_267_584_000
AUDITED_BLOCK_ELEMENTS = 385_351_680
AUX_BYTES = 32
SCHEMA = "h3.convrot.production_i8_core/v1"

# K and N per projection kind from the official FL2VA transformer configuration,
# reconciled exactly against the audited INT8 payload, plus the chosen split of
# PANELS = N // PANEL over the maximum allowed cores.
SHAPES = {
    "qkv": {"K": 5376, "N": 21504, "BLOCKS": 24},       # 3 x 7168
    "out": {"K": 7168, "N": 5376, "BLOCKS": 21},        # 7168 -> hidden
    "mlp_up": {"K": 5376, "N": 28672, "BLOCKS": 16},    # 2 x 14336 gate+up fused
    "mlp_down": {"K": 14336, "N": 5376, "BLOCKS": 21},  # 14336 -> hidden
}
KINDS = tuple(SHAPES)


def _positive(name, value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _panels(N):
    _positive("N", N)
    if N % PANEL:
        raise ValueError(f"N must be a multiple of PANEL={PANEL}")
    return N // PANEL


def choose_blocks(N):
    """Return (blocks, steps) for output width N: largest panel-count divisor <= 24.

    PANELS = N // PANEL panels are owned by exactly BLOCKS cores, each running
    STEPS = PANELS // BLOCKS in-block steps, so no core ever idles or takes an
    extra partial step.
    """
    panels = _panels(N)
    blocks = min(MAX_BLOCKS, panels)
    while panels % blocks:
        blocks -= 1
    return blocks, panels // blocks


def derive(M, K, N, BLOCKS):
    """Exact geometry and byte counts for one token tile and one block split.

    Shapes are the packed GM tensors used by the verified fixed-shape kernel:
    x = [K/C0, M, C0], w = [N/PANEL, K/C0, PANEL, C0], y = [N/N0, M, N0].
    Every value is integer arithmetic; none is a measured quantity.
    """
    _positive("M", M)
    _positive("K", K)
    _positive("N", N)
    _positive("BLOCKS", BLOCKS)
    if K % C0:
        raise ValueError(f"K must be a multiple of C0={C0}")
    panels = _panels(N)
    if panels % BLOCKS:
        raise ValueError(f"BLOCKS={BLOCKS} must divide PANELS={panels}")
    k1 = K // C0
    steps = panels // BLOCKS
    x_bytes = M * K
    panel_bytes = PANEL * K
    output_panel_bytes = M * PANEL * 4
    return {
        "M": M,
        "K": K,
        "N": N,
        "BLOCKS": BLOCKS,
        "PANEL": PANEL,
        "C0": C0,
        "N0": N0,
        "K1": k1,
        "PANELS": panels,
        "STEPS": steps,
        "x_gm_shape": (k1, M, C0),
        "w_gm_shape": (panels, k1, PANEL, C0),
        "y_gm_shape": (N // N0, M, N0),
        "x_l1_shape": (k1, M, C0),
        "w_l1_shape": (k1, PANEL, C0),
        "y_l0c_shape": (PANEL // N0, M, N0),
        "y_ub_shape": (PANEL // N0, M, N0),
        "x_bytes": x_bytes,
        "w_bytes": N * K,
        "y_bytes": M * N * 4,
        "panel_bytes": panel_bytes,
        "output_panel_bytes": output_panel_bytes,
        "aux_bytes": AUX_BYTES,
        "output_i32_words": M * N,
        "worst_abs_accumulator_bound": K * 128 * 128,
    }


def panel_schedule(PANELS, BLOCKS):
    """Deterministic owner map [(core, step, panel)] covering range(PANELS) once.

    Panel p is emitted by core p % BLOCKS at step p // BLOCKS, i.e. the emitter's
    expression panel = step * BLOCKS + core. Step-major order is frozen here.
    """
    _positive("PANELS", PANELS)
    _positive("BLOCKS", BLOCKS)
    if PANELS % BLOCKS:
        raise ValueError(f"BLOCKS={BLOCKS} must divide PANELS={PANELS}")
    steps = PANELS // BLOCKS
    return [(core, step, step * BLOCKS + core)
            for step in range(steps) for core in range(BLOCKS)]


def kernel_name_for(M, K, N, BLOCKS):
    """Canonical kernel name for one tile and split; a name, not an artifact."""
    derive(M, K, N, BLOCKS)  # validates the same geometry the emitter requires
    return f"h3_convrot_i8_m{M}_k{K}_n{N}_b{BLOCKS}"


def emit_kernel(tik, M, K, N, BLOCKS, kernel_name):
    """Record one TIK graph for the given tile; nothing is built, run or timed.

    Argument order, op order and tile semantics are inherited unchanged from the
    verified fixed-shape emitter: five GM tensors (x_gm, w_gm, abi_aux0_gm,
    abi_aux1_gm, y_gm), one X load per core, then per step one 64-column panel
    load, one full-K matmul with init_l1out=True, the L0C->UB tensor_mov and the
    UB->GM writeback. Only extents are parameterised; no branch, partial panel
    or changed data-move rank is introduced.

    The caller owns compilation, ABI/admission checks and any launch. This
    function performs no compilation and no device access; its only effect is
    on the caller-supplied TIK recorder. Status: NOT compiled, NOT
    device-validated, performance NOT measured.
    """
    geometry = derive(M, K, N, BLOCKS)
    if type(kernel_name) is not str or not kernel_name:
        raise ValueError("kernel_name must be a non-empty str")
    if geometry["output_panel_bytes"] % 1024:
        raise ValueError("token tile must give whole-KiB output panels for the archived "
                         "writeback (M must be a multiple of 4)")
    if tik.scope_cbuf_out != "local.L0C":
        raise ValueError("unexpected SDK L0C scope")
    k1, panels, steps = geometry["K1"], geometry["PANELS"], geometry["STEPS"]
    x_bytes = geometry["x_bytes"]
    panel_bytes = geometry["panel_bytes"]
    output_panel_bytes = geometry["output_panel_bytes"]
    t = tik.Tik(disable_debug=True)
    x = t.Tensor("int8", (k1, M, C0), name="x_gm", scope=tik.scope_gm)
    w = t.Tensor("int8", (panels, k1, PANEL, C0), name="w_gm", scope=tik.scope_gm)
    aux0 = t.Tensor("int8", (AUX_BYTES,), name="abi_aux0_gm", scope=tik.scope_gm)
    aux1 = t.Tensor("int8", (AUX_BYTES,), name="abi_aux1_gm", scope=tik.scope_gm)
    y = t.Tensor("int32", (N // N0, M, N0), name="y_gm", scope=tik.scope_gm)
    with t.for_range(0, BLOCKS, block_num=BLOCKS) as core:
        a = t.Tensor("int8", (k1, M, C0), name="x_l1", scope=tik.scope_cbuf)
        b = t.Tensor("int8", (k1, PANEL, C0), name="w_l1", scope=tik.scope_cbuf)
        c = t.Tensor("int32", (PANEL // N0, M, N0), name="y_l0c", scope=tik.scope_cbuf_out)
        ub = t.Tensor("int32", (PANEL // N0, M, N0), name="y_ub", scope=tik.scope_ubuf)
        t.data_move(a, x, 0, 1, x_bytes // 32, 0, 0)
        with t.for_range(0, steps) as step:
            panel = step * BLOCKS + core
            with t.new_stmt_scope(disable_sync=False):
                t.data_move(b, w[panel, 0, 0, 0], 0, 1, panel_bytes // 32, 0, 0)
                t.matmul(c, a, b, M, K, PANEL, init_l1out=True)
                t.tensor_mov(ub, c, "m", 1, output_panel_bytes // 1024, 0, 0)
                t.data_move(y[panel * (PANEL // N0), 0, 0], ub, 0, 1,
                            output_panel_bytes // 32, 0, 0)
    return t, kernel_name, (x, w, aux0, aux1), (y,)


def describe(M, K, N, BLOCKS):
    """Serialisable, source-only description of one emitted tile. Nothing measured."""
    geometry = derive(M, K, N, BLOCKS)
    steps = geometry["STEPS"]
    return {
        "schema": SCHEMA,
        "kernel_name": kernel_name_for(M, K, N, BLOCKS),
        "shape_mkn": [M, K, N],
        "weight_shape_nk": [N, K],
        "gm_shapes": {
            "x": list(geometry["x_gm_shape"]),
            "w": list(geometry["w_gm_shape"]),
            "aux0": [AUX_BYTES],
            "aux1": [AUX_BYTES],
            "y": list(geometry["y_gm_shape"]),
        },
        "local_shapes": {
            "x_l1": list(geometry["x_l1_shape"]),
            "w_l1": list(geometry["w_l1_shape"]),
            "y_l0c": list(geometry["y_l0c_shape"]),
            "y_ub": list(geometry["y_ub_shape"]),
        },
        "panel": PANEL,
        "columns_per_panel": PANEL,
        "k_chunk": C0,
        "output_tile": N0,
        "k_per_matmul": K,
        "k1": geometry["K1"],
        "output_panels": geometry["PANELS"],
        "block_dim": BLOCKS,
        "panels_per_block": steps,
        "weight_l1_reads_per_core": steps,
        "output_i32_words": geometry["output_i32_words"],
        "gm_payload_bytes": {
            "x": geometry["x_bytes"],
            "w": geometry["w_bytes"],
            "aux0": AUX_BYTES,
            "aux1": AUX_BYTES,
            "y": geometry["y_bytes"],
        },
        "explicit_bytes_per_block": {
            "l1_x": geometry["x_bytes"],
            "l1_w": geometry["panel_bytes"],
            "l0c_i32": geometry["output_panel_bytes"],
            "ub_i32": geometry["output_panel_bytes"],
        },
        "worst_abs_accumulator_bound": geometry["worst_abs_accumulator_bound"],
        "not_compiled": True,
        "device_validated": False,
        "performance_measured": False,
        "weights_loaded": False,
    }


def production_descriptions(M):
    """All four production projections' descriptions at one token tile."""
    return {kind: describe(M, spec["K"], spec["N"], spec["BLOCKS"])
            for kind, spec in SHAPES.items()}


def emit_production_kernel(tik, kind, M):
    """emit_kernel entry point for one named production projection and tile."""
    if kind not in SHAPES:
        raise ValueError(f"unknown production kind {kind!r}; expected one of {KINDS}")
    spec = SHAPES[kind]
    name = kernel_name_for(M, spec["K"], spec["N"], spec["BLOCKS"])
    return emit_kernel(tik, M, spec["K"], spec["N"], spec["BLOCKS"], name)


def _frozen_table_check():
    """Fail at import if the audited shape table or its block split drifts."""
    block_elements = sum(spec["K"] * spec["N"] for spec in SHAPES.values())
    assert block_elements == AUDITED_BLOCK_ELEMENTS, block_elements
    assert block_elements * COPIES_PER_KIND == AUDITED_I8_ELEMENTS, block_elements
    expected = {"qkv": (24, 14), "out": (21, 4), "mlp_up": (16, 28), "mlp_down": (21, 4)}
    frozen = {}
    for kind, spec in SHAPES.items():
        blocks, steps = choose_blocks(spec["N"])
        assert blocks == spec["BLOCKS"], (kind, blocks, spec["BLOCKS"])
        assert (blocks, steps) == expected[kind], (kind, blocks, steps)
        frozen[kind] = {"blocks": blocks, "steps": steps}
    return frozen


FROZEN_BLOCKS_STEPS = _frozen_table_check()