"""Fused TIK emitter for the CK activation rotation + INT8 quantisation chain.

Source only: importing this module never imports ``tbe``/``torch``, compiles,
      loads or launches anything.  The caller supplies the pinned SDK handles
      (``tik`` module, ``tbe.common.platform``) and owns build/launch.

Scope
-----
Replaces, for one dense FP32 activation tile ``[M, K]``:

    rotated = _rotate(x)                                     # H4 strides 1,4,16,64
    absmax  = |rotated|.amax(dim=1).clamp(max=BF16_MAX)
    scale   = (absmax * (1/127)).clamp(min=f32(1e-30))
    ratio   = bf16_rne(rotated) / bf16_rne(scale)
    q       = bf16_rne(ratio).round().clamp(-128,127).to(int8)

and additionally emits the NC1HWC0-style packed operand directly:

    act_packed_gm[((k//32)*M + m)*32 + (k%32)] = q[m, k]

Contract points (see ../fused_activation_contract.md):
  * five non-aliasing contiguous GM buffers, order
    (act_input_gm, act_aux0_gm, act_aux1_gm, act_packed_gm, act_scales_gm);
  * unscaled/rounded row scale is stored as raw FP32 bits in act_scales_gm;
  * FP32 add/sub only, left-associated CK H4, one *0.5 per stage, no FMA,
    no reassociation, no FP16 arithmetic;
  * absmax over positive IEEE words, clamp 0x7f7f0000, scale multiply by
    float32(1/127), floor 0x0da24260;
  * BF16 RN-even is the same finite bit formula as
    ../tik_qkv_epilogue.py::_round_bf16 (SHA pinned in the contract);
  * explicit FP32 vdiv on BF16-rounded operands, clamp to [-128,127] before
    vconv('round') (integral endpoints commute with final RNE);
  * low signed byte extraction is vectorised: int32 -> uint8 after a +128
    bias (so truncating and saturating narrowing both give the same byte),
    then a 16-bit-lane xor with 0x8080 written as (w|M)-(w&M).  The scalar
    loop remains as a build/emit fallback and is recorded per kernel.

Shape admission
---------------
K in {5376, 7168, 14336} (all multiples of 256) and any M > 0 with M % 8 == 0.
Each core owns whole 8-row packets and their 32-byte scale output.

UB strategy
-----------
The original carry-in emitter held three full-row FP32 temporaries plus full-K
tables, which needs ~359 KiB at K=14336 and does not fit the 192 KiB 910A UB.
Here the rotated row is kept once (4*K bytes) and the H4/quantisation working
set is a fixed *chunk* of whole 256-wide groups.  Rotation and absmax are
computed chunk by chunk; the second pass re-reads the stored rotated row,
rounds/divides/clamps/packs one chunk at a time.  The chunk is the largest
divisor of K/256 that keeps the explicit UB use under 180 KiB.  The arithmetic
per 256-group is byte-for-byte the same plan as the carry-in emitter.

Version 2 replaces the K scalar byte moves per row with vector narrowing and a
16-bit bit-flip (see `_vector_pack`).  The kernel name carries `_v2` so caches
from the scalar-pack version are never reused by accident.
"""
from __future__ import annotations

K_VALUES = (5376, 7168, 14336)
GROUP = 256
ROWS = 8                      # 8 floats == one 32-byte scale DMA packet
MAX_UB_BYTES = 180 * 1024     # self-imposed explicit-UB ceiling (target has 192 KiB)
BF16_MAX_WORD = 0x7F7F0000    # float32(0x1.fep+127)
SCALE_FLOOR_WORD = 0x0DA24260  # float32(1e-30)
INV127 = 1.0 / 127.0
NAME_VERSION = 'v2'
PACK_VEC = 'vec'
PACK_SCALAR = 'scalar'


def pack_mode_for(plat):
    """Return the platform query's preferred pack strategy (for reporting).

    The vector path needs int32->uint8 narrowing and uint16 bitwise/subtract
    vector ops.  If any check is false (or raises), this returns PACK_SCALAR;
    the build driver still *attempts* PACK_VEC first because the platform
    query can be conservative, and only falls back when the compiler rejects
    the emitted source.  The chosen path is recorded per kernel.
    """
    try:
        checks = (('vconv', 's322u8'), ('vand', 'uint16'),
                  ('vor', 'uint16'), ('vsub', 'uint16'))
        return PACK_VEC if all(
            plat.intrinsic_check_support('Intrinsic_' + op, dt)
            for op, dt in checks) else PACK_SCALAR
    except Exception:  # noqa: BLE001 - a missing query means "not supported"
        return PACK_SCALAR


def kernel_name(m, k):
    blocks = min(24, m // 8)
    return 'h3_ck_actpack_%s_m%d_k%d_r8_b%d' % (NAME_VERSION, m, k, blocks)


def _round_bf16(t, src, parity, pf, bias, mask, clear, width):
    """Finite FP32 -> BF16 RN-even in place, bit formula of the pinned helper.

    Same instruction sequence as ../tik_qkv_epilogue.py::_round_bf16.
    `src` is a float32 buffer of `width` words; parity/pf are width-word
    scratch, bias/mask/clear are the 64-word constants built by `_table`.
    """
    r = width // 64
    u = src.reinterpret_cast_to('uint16')
    s = src.reinterpret_cast_to('int32')
    t.vand(128, parity.reinterpret_cast_to('uint16'), u,
           mask.reinterpret_cast_to('uint16'), r, 1, 1, 1, 8, 8, 0)
    t.vconv(64, 'none', pf, parity, r, 1, 1, 8, 8)
    t.vmuls(64, pf, pf, 1.0 / 65536.0, r, 1, 1, 8, 8)
    t.vconv(64, 'round', parity, pf, r, 1, 1, 8, 8)
    t.vadd(64, s, s, bias, r, 1, 1, 1, 8, 8, 0)
    t.vadd(64, s, s, parity, r, 1, 1, 1, 8, 8, 8)
    t.vand(128, u, u, clear.reinterpret_cast_to('uint16'), r, 1, 1, 1, 8, 8, 0)


def _transpose(t, dst, src, low, high, groups):
    """Transpose `groups` independent 16x16 FP32 groups as uint16 bit lanes.

    First transpose each 16x16 halfword stripe into two [col,row] planes,
    transpose each plane in place of (disposable) src, then zip via one last
    transpose.  No FP16 arithmetic; `groups` is the number of 256-word groups
    in the (chunk-sized) src/dst buffers.
    """
    v = src.reinterpret_cast_to('uint16')
    out = dst.reinterpret_cast_to('uint16')
    for h in (0, 1):
        split = [p[(8 * h + j) * 16] for j in range(8) for p in (low, high)]
        t.vnchwconv(False, False, split,
                    [v[i * 32 + h * 16] for i in range(16)], groups, 16, 32)
    for component, plane in enumerate((low, high)):
        t.vnchwconv(False, False, [v[i * 32 + component * 16] for i in range(16)],
                    [plane[i * 16] for i in range(16)], groups, 32, 16)
    for h in (0, 1):
        t.vnchwconv(False, False, [out[i * 32 + h * 16] for i in range(16)],
                    [v[(8 * h + j) * 32 + c * 16]
                     for j in range(8) for c in (0, 1)], groups, 32, 32)


def _h4(t, dst, src, pair, stride, groups, chunk):
    """Vertical H4 over `groups` 16x16 groups.  All addresses 32-byte aligned.

    `stride` is in 16-word rows of the (possibly transposed) 16x16 group:
    stride 1/4 after the first transpose implement original strides 1/4, and
    stride 1/4 after transposing back implement original strides 16/64.
    Separate FP32 add/sub, left-associated, then one FP32 multiply by 0.5.
    """
    args = groups, 1, 1, 1, 32, 32, 32
    for start in range(0, 16, 4 * stride):
        for i in range(start, start + stride):
            offset = [16 * (i + j * stride) for j in range(4)]
            a, b, c, d = [src[k] for k in offset]
            u, v, w, z = [dst[k] for k in offset]
            t.vadd(16, pair, a, b, *args)
            t.vadd(16, u, pair, c, *args); t.vsub(16, u, u, d, *args)
            t.vsub(16, v, pair, c, *args); t.vadd(16, v, v, d, *args)
            t.vsub(16, w, a, b, *args); t.vadd(16, w, w, c, *args); t.vadd(16, w, w, d, *args)
            t.vsub(16, z, b, a, *args); t.vadd(16, z, z, c, *args); t.vadd(16, z, z, d, *args)
    t.vmuls(64, dst, dst, 0.5, chunk // 64, 1, 1, 8, 8)


def _table(t, float_ub, int_ub, name, chunk):
    a = float_ub(chunk, name + 'a'); b = float_ub(chunk, name + 'b'); c = float_ub(chunk, name + 'c')
    parity, pf = int_ub(chunk, name + 'parity'), float_ub(chunk, name + 'pf')
    mask, bias, clear = [int_ub(64, name + s) for s in ('mask', 'bias', 'clear')]
    for buf, val in ((mask, 65536), (bias, 32767), (clear, -65536)):
        t.vector_dup(64, buf, val, 1, 1, 8)
    return a, b, c, (parity, pf, bias, mask, clear)


def _accumulate_absmax(t, data, work, maximum, groups, chunk):
    """Fold |data| (chunk words) into the running positive-word scalar max.

    `work` is a chunk-sized scratch buffer.  Per-group elementwise max is
    order independent on the admitted finite domain, so chunking the fold is
    exact even though the carry-in emitter folded the full row at once.
    """
    t.vabs(64, work, data, chunk // 64, 1, 1, 8, 8)
    for g in range(1, groups):
        t.vmax(64, work, work, work[g * 256], 4, 1, 1, 1, 8, 8, 8)
    for n in (128, 64, 32, 16, 8):
        t.vmax(min(64, n), work, work, work[n], max(1, n // 64), 1, 1, 1, 8, 8, 8)
    w = work.reinterpret_cast_to('uint32')
    for i in range(8):
        mag = t.Scalar('uint32'); mag.set_as(w[i])
        with t.if_scope(mag > maximum):
            maximum.set_as(mag)


def _finish_scale(t, maximum, denom, rs, idx):
    """Clamp max, multiply by 1/127, floor, store raw bits, broadcast scale.

    `denom` is the 64-word FP32 buffer that then holds 64 copies of the
    unrounded scale (ready for BF16 rounding as the vdiv denominator).
    """
    with t.if_scope(maximum > BF16_MAX_WORD):
        maximum.set_as(BF16_MAX_WORD)
    w = denom.reinterpret_cast_to('uint32')
    w[0].set_as(maximum)
    t.vmuls(1, denom, denom, INV127, 1, 1, 1, 8, 8)
    scale = t.Scalar('uint32'); scale.set_as(w[0])
    with t.if_scope(scale < SCALE_FLOOR_WORD):
        scale.set_as(SCALE_FLOOR_WORD)
    rs.reinterpret_cast_to('uint32')[idx].set_as(scale)
    w[0].set_as(scale)
    val = t.Scalar('float32'); val.set_as(denom[0])
    t.vector_dup(64, denom, val, 1, 1, 8)


def _vector_pack(t, ints, q16, lo, hi, bias128, m80, chunk):
    """Vector low-byte gather: int32[chunk] -> int8[chunk].

    `ints` holds values in [-128, 127].  Add 128 in int32, narrow to uint8
    (the result is in [0, 255], so truncating and saturating narrowing agree),
    then flip bit 7 of every byte.  On uint16 words the flip is
    (w | 0x8080) - (w & 0x8080), which equals w ^ 0x8080; the subtraction
    never borrows across the two bytes (bit 7 can only be set in the minuend
    when it is also set in the subtrahend).  `q16` is the chunk's byte storage
    viewed as uint16 words (so the uint16 view is a narrowing cast from a
    larger element type, never an int8->uint16 widening cast); `lo`/`hi` are
    free uint16 chunk buffers in pass 2; `bias128` and `m80` are 64-word int32
    constants.
    """
    t.vadd(64, ints, ints, bias128, chunk // 64, 1, 1, 1, 8, 8, 0)
    # Low-level vconv narrowing: 64 int32 per repeat -> 64 uint8 = 2 blocks,
    # source is 8 blocks; same argument pattern as the proven f32->f16 cast.
    t.vconv(64, 'none', q16.reinterpret_cast_to('uint8'), ints,
            chunk // 64, 1, 1, 2, 8)
    m80u = m80.reinterpret_cast_to('uint16')
    r16 = chunk // 256
    t.vor(128, lo, q16, m80u, r16, 1, 1, 1, 8, 8, 0)
    t.vand(128, hi, q16, m80u, r16, 1, 1, 1, 8, 8, 0)
    t.vsub(128, q16, lo, hi, r16, 1, 1, 1, 8, 8, 8)


def chunk_groups_for(k, budget=MAX_UB_BYTES):
    """Largest divisor g of K/256 whose explicit UB fits the budget."""
    if type(k) is not int or k not in K_VALUES:
        raise ValueError('K not admitted: %r' % (k,))
    groups = k // GROUP
    best = None
    for g in range(1, groups + 1):
        if groups % g:
            continue
        chunk = g * GROUP
        # 25*chunk (a,b,c,parity,pf,lo,hi,q) + 4*K (rotated row)
        # + 1568 constants (scalar table plus the two vector-pack words)
        if 25 * chunk + 4 * k + 1568 <= budget:
            best = g
    if best is None:
        raise ValueError('no chunk fits UB budget')
    return best


def explicit_ub_bytes(k, m=None):
    """Upper bound of explicitly allocated UB bytes per active core."""
    cg = chunk_groups_for(k)
    chunk = cg * GROUP
    return 25 * chunk + 4 * k + 1568


def emit_kernel(tik, plat, m, k, pack_mode=None):
    """Return (tik_instance, name, inputs, outputs); does not build.

    inputs  = (act_input_gm, act_aux0_gm, act_aux1_gm)
    outputs = (act_packed_gm, act_scales_gm)

    `pack_mode` is PACK_VEC or PACK_SCALAR; None chooses the first supported
    mode for `plat`.  Callers may pass PACK_SCALAR explicitly to build the
    fallback, e.g. after a compiler rejection.
    """
    if type(m) is not int or m <= 0 or m % ROWS:
        raise ValueError('M must be a positive multiple of 8: %r' % (m,))
    if type(k) is not int or k not in K_VALUES:
        raise ValueError('K not admitted: %r' % (k,))
    if (plat.get_soc_spec('FULL_SOC_VERSION'),
            plat.get_soc_spec('Compiler_arch')) != ('Ascend910A', 'dav-c100'):
        raise ValueError('wrong target (need Ascend910A/dav-c100)')
    blocks = min(24, m // ROWS)
    if int(plat.get_soc_spec('UB_SIZE')) < 192 * 1024 or int(plat.get_soc_spec('CORE_NUM')) < blocks:
        raise ValueError('insufficient target resources')
    if pack_mode is None:
        pack_mode = pack_mode_for(plat)
    if pack_mode not in (PACK_VEC, PACK_SCALAR):
        raise ValueError('unknown pack_mode: %r' % (pack_mode,))
    for op, dtype in [('vdiv', 'float32'), ('vmax', 'float32'), ('vnchwconv', 'uint16'),
                      ('vconv', 'f322s32r'), ('vconv', 's322f32')]:
        if not plat.intrinsic_check_support('Intrinsic_' + op, dtype):
            raise ValueError('unsupported ' + op + ':' + dtype)
    # The vector pack's extra intrinsics are deliberately left to the compiler:
    # the platform query can be conservative, and build_activation_tik retries
    # with PACK_SCALAR and records the compiler error if this path is rejected.

    cg = chunk_groups_for(k)
    chunk = cg * GROUP
    n_chunks = k // chunk
    assert n_chunks * chunk == k

    t = tik.Tik(disable_debug=True)

    def gm(dt, s, name):
        return t.Tensor(dt, s, name=name, scope=tik.scope_gm)

    def ub(dt, n, name):
        return t.Tensor(dt, (n,), name=name, scope=tik.scope_ubuf)

    x = gm('float32', (m, k), 'act_input_gm')
    aux0 = gm('int8', (32,), 'act_aux0_gm')
    aux1 = gm('int8', (32,), 'act_aux1_gm')
    packed = gm('int8', (k // 32, m, 32), 'act_packed_gm')
    scales = gm('float32', (m,), 'act_scales_gm')
    name = kernel_name(m, k)
    with t.for_range(0, blocks, block_num=blocks) as core:
        a, b, c, rne = _table(t, lambda n, s: ub('float32', n, s),
                              lambda n, s: ub('int32', n, s), 'act_', chunk)
        lo, hi = [ub('uint16', chunk, 'act_halfwords_' + s) for s in ('lo', 'hi')]
        # Chunk byte storage as uint16 words: the vector pack needs a uint16
        # view and the DMA needs int8[chunk]; both are narrowing casts from
        # this buffer (the proven reinterpret direction on this SDK).
        q = ub('uint16', chunk // 2, 'act_bytes')
        rot = ub('float32', k, 'act_rot')
        rs = ub('float32', ROWS, 'act_row_scales')
        denom = ub('float32', 64, 'act_denom')
        if pack_mode == PACK_VEC:
            bias128 = ub('int32', 64, 'act_bias128')
            m80 = ub('int32', 64, 'act_flip80')
            t.vector_dup(64, bias128, 128, 1, 1, 8)
            t.vector_dup(64, m80, -2139062144, 1, 1, 8)  # 0x80808080
        with t.for_range(0, (m // ROWS + blocks - 1) // blocks) as step:
            packet = step * blocks + core
            with t.if_scope(packet < m // ROWS):
                with t.for_range(0, ROWS) as j:
                    row = packet * ROWS + j
                    maximum = t.Scalar('uint32')
                    maximum.set_as(0)
                    # Pass 1: rotate each chunk, fold |rotated| into max, keep rotated row.
                    with t.for_range(0, n_chunks) as ci:
                        off = ci * chunk
                        t.data_move(a, x[row, off], 0, 1, chunk // 8, 0, 0)
                        _transpose(t, b, a, lo, hi, cg)
                        _h4(t, a, b, c, 1, cg, chunk); _h4(t, b, a, c, 4, cg, chunk)
                        _transpose(t, a, b, lo, hi, cg)
                        _h4(t, b, a, c, 1, cg, chunk); _h4(t, a, b, c, 4, cg, chunk)
                        _accumulate_absmax(t, a, b, maximum, cg, chunk)
                        t.vmuls(64, rot[off], a, 1.0, chunk // 64, 1, 1, 8, 8)
                    _finish_scale(t, maximum, denom, rs, j)
                    _round_bf16(t, denom, *rne, 64)
                    # Pass 2: requantise each stored chunk and pack its bytes.
                    with t.for_range(0, n_chunks) as ci:
                        off = ci * chunk
                        t.vmuls(64, a, rot[off], 1.0, chunk // 64, 1, 1, 8, 8)
                        _round_bf16(t, a, *rne, chunk)          # rounded numerator
                        t.vdiv(64, c, a, denom, chunk // 64, 1, 1, 1, 8, 8, 0)
                        _round_bf16(t, c, *rne, chunk)          # rounded quotient
                        t.vector_dup(64, b, 127.0, 1, 1, 8)
                        t.vmin(64, c, c, b, chunk // 64, 1, 1, 1, 8, 8, 0)
                        t.vector_dup(64, b, -128.0, 1, 1, 8)
                        t.vmax(64, c, c, b, chunk // 64, 1, 1, 1, 8, 8, 0)
                        ints = a.reinterpret_cast_to('int32')
                        t.vconv(64, 'round', ints, c, chunk // 64, 1, 1, 8, 8)
                        if pack_mode == PACK_VEC:
                            _vector_pack(t, ints, q, lo, hi, bias128, m80, chunk)
                        else:
                            # Scalar low-byte gather fallback.
                            byte = ints.reinterpret_cast_to('int8')
                            q8 = q.reinterpret_cast_to('int8')
                            with t.for_range(0, chunk) as kk:
                                q8[kk].set_as(byte[4 * kk])
                        t.data_move(packed[ci * (chunk // 32), row, 0],
                                    q.reinterpret_cast_to('int8'),
                                    0, chunk // 32, 1, 0, m - 1)
                t.data_move(scales[packet * ROWS], rs, 0, 1, 1, 0, 0)
    return t, name, (x, aux0, aux1), (packed, scales)
