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
  * low signed byte extraction is vectorised through conversion forms the
    910A actually supports: f32 -> s32 ('round', the existing RNE step),
    s32 -> f32, f32 -> f16 and f16 -> s8.  The last three are exact for the
    integer values produced by the first, so the result is the same int8
    byte as the old scalar low-byte gather independent of the final
    narrowing's rounding mode.  The scalar loop remains as a build/emit
    fallback and is recorded per kernel.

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

Version 3 replaces the K scalar byte moves per row with the supported 910A
conversion chain in `_vector_pack`.  Version 2's int32->uint8 narrowing and
uint16 subtract are not accepted by this chip (`f162s8r` is also unsupported),
so v3 only uses conversion strings that query True on Ascend910A/dav-c100.
The kernel name carries `_v3` so no older cache can be reused.
"""
from __future__ import annotations

K_VALUES = (5376, 7168, 14336)
GROUP = 256
ROWS = 8                      # 8 floats == one 32-byte scale DMA packet
MAX_UB_BYTES = 180 * 1024     # self-imposed explicit-UB ceiling (target has 192 KiB)
BF16_MAX_WORD = 0x7F7F0000    # float32(0x1.fep+127)
SCALE_FLOOR_WORD = 0x0DA24260  # float32(1e-30)
INV127 = 1.0 / 127.0
NAME_VERSION = 'v3'
PACK_VEC = 'vec'
PACK_SCALAR = 'scalar'


def pack_mode_for(plat):
    """Return the platform query's preferred pack strategy (for reporting).

    The vector path uses only conversion forms verified supported on
    910A/dav-c100: f322s32r, s322f32, f322f16 and f162s8.  If any check is
    false (or raises), this returns PACK_SCALAR; the build driver still
    *attempts* PACK_VEC first and falls back if emission or compilation
    fails.  The chosen path is recorded per kernel.
    """
    try:
        checks = (('vconv', 'f322s32r'), ('vconv', 's322f32'),
                  ('vconv', 'f322f16'), ('vconv', 'f162s8'))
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


def _vector_pack(t, ints, q, b, lo, chunk):
    """Low-byte pack using only conversion forms supported on 910A.

    `ints` is `a.reinterpret_cast_to('int32')` holding values in [-128, 127]
    (the clamped quotient after `vconv(..., 'round', ...)` whose RNE step is
    unchanged).  The chain is:

        s32 -> f32 (b)          exact for every int32 in [-128, 127]
        f32 -> f16 (lo as f16)  exact for every integer in [-128, 127]
        f16 -> s8  (q)          exact for every integer in [-128, 127]

    The last conversion is `f162s8` (the `f162s8r` spelling is not supported
    on 910A).  Its rounding mode cannot change the result because the inputs
    are already exact integers in the int8 range; saturation cannot trigger
    either.  `b` is the free float32 chunk scratch; `lo` is the free uint16
    chunk scratch viewed as float16.  f16->s8 handles 128 elements per repeat
    (8 src blocks -> 4 dst blocks), unlike the 32-bit->16-bit forms that do
    64 per repeat.
    """
    t.vconv(64, 'none', b, ints, chunk // 64, 1, 1, 8, 8)
    half = lo.reinterpret_cast_to('float16')
    t.vconv(64, 'none', half, b, chunk // 64, 1, 1, 4, 8)
    t.vconv(128, 'none', q, half, chunk // 128, 1, 1, 4, 8)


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
        # + 1056 constants (mask/bias/clear, row scales, denom)
        if 25 * chunk + 4 * k + 1056 <= budget:
            best = g
    if best is None:
        raise ValueError('no chunk fits UB budget')
    return best


def explicit_ub_bytes(k, m=None):
    """Upper bound of explicitly allocated UB bytes per active core."""
    cg = chunk_groups_for(k)
    chunk = cg * GROUP
    return 25 * chunk + 4 * k + 1056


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
        q = ub('int8', chunk, 'act_bytes')
        rot = ub('float32', k, 'act_rot')
        rs = ub('float32', ROWS, 'act_row_scales')
        denom = ub('float32', 64, 'act_denom')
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
                            _vector_pack(t, ints, q, b, lo, chunk)
                        else:
                            # Scalar low-byte gather fallback.
                            byte = ints.reinterpret_cast_to('int8')
                            with t.for_range(0, chunk) as kk:
                                q[kk].set_as(byte[4 * kk])
                        t.data_move(packed[ci * (chunk // 32), row, 0],
                                    q,
                                    0, chunk // 32, 1, 0, m - 1)
                t.data_move(scales[packet * ROWS], rs, 0, 1, 1, 0, 0)
    return t, name, (x, aux0, aux1), (packed, scales)


# ---------------------------------------------------------------------------
# C167 build and registration helpers (added for the four-step lean A/B).
# The emitter above is the v3 source that produced the pinned probe objects;
# it is kept byte-for-byte identical so the built objects keep the probed
# sha256 values.  Nothing in this section is used by the probe.
# ---------------------------------------------------------------------------
import hashlib as _hashlib
import json as _json
import os as _os
import shutil as _shutil
import time as _time
from pathlib import Path as _Path

C167_BUILD_SHAPES = ((1024, 5376), (1024, 7168), (1024, 14336))
C167_EXPECTED = {
    (1024, 5376): {
        'name': 'h3_ck_actpack_v3_m1024_k5376_r8_b24',
        'symbol': 'h3_ck_actpack_v3_m1024_k5376_r8_b24__kernel0',
        'block_dim': 24, 'pack_mode': 'vec',
        'object_sha256': '15c3efbf0351edc6b4db14671b5867ec8f40a217487c378e616124de08c90f3d',
        'metadata_sha256': 'e6f2d704c2b6a561da1dae99a8dc176b954caa901c2df836df940d7611905e40',
    },
    (1024, 7168): {
        'name': 'h3_ck_actpack_v3_m1024_k7168_r8_b24',
        'symbol': 'h3_ck_actpack_v3_m1024_k7168_r8_b24__kernel0',
        'block_dim': 24, 'pack_mode': 'vec',
        'object_sha256': '7bc07fece561b9788e8622853e2059667c721429d0fe3328b1eb4449476ebb24',
        'metadata_sha256': '709ee32d9e7ef9b91f57a3156a95596906fcae10e352c3525aa0ddffb5539cec',
    },
    (1024, 14336): {
        'name': 'h3_ck_actpack_v3_m1024_k14336_r8_b24',
        'symbol': 'h3_ck_actpack_v3_m1024_k14336_r8_b24__kernel0',
        'block_dim': 24, 'pack_mode': 'vec',
        'object_sha256': '1c3b5086b7310f201bcf0d30af182fbcf7fb85d2c6feebc39319dd3d8271f567',
        'metadata_sha256': '6d1de119a06a2b245231538293e1cd38f642dbde4d5847ad27bf038330399258',
    },
}


def _c167_sha(raw):
    return _hashlib.sha256(raw).hexdigest()


def _c167_meta_check(obj, meta, name, blocks):
    """Fail-closed identity/ABI check copied from the probe's builder."""
    if type(meta) is not dict:
        raise RuntimeError('invalid kernel metadata')
    expected = (name, '.o', name + '__kernel0', 'AiCore', blocks,
                'RT_DEV_BINARY_MAGIC_ELF', 0, _c167_sha(obj))
    keys = ('binFileName', 'binFileSuffix', 'kernelName', 'coreType',
            'blockDim', 'magic', 'opParaSize', 'sha256')
    got = tuple(meta.get(k) for k in keys)
    if got != expected:
        raise RuntimeError('metadata/object identity mismatch: %r != %r' % (got, expected))
    if not isinstance(meta.get('parameters'), list) or len(meta['parameters']) != 5:
        raise RuntimeError('expected 5 GM parameters, got %r' % (meta.get('parameters'),))
    ws = meta.get('workspace')
    if ws is not None and (type(ws) is not dict or ws.get('num') != 0 or ws.get('size')):
        raise RuntimeError('unexpected workspace metadata: %r' % (ws,))
    return expected[2]


def build_kernels(root, *, quiet=True):
    """Compile the three M=1024 v3 activation kernels inside the private root.

    The emitter is the same v3 source the probe used; the compiled objects and
    metadata are checked against the object/sha256 pairs recorded in the
    accepted probe receipt.  The cache root is ``<root>/activation_tik``.
    """
    root = _Path(root)
    out = root / 'activation_tik'
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    import tbe.common.platform as plat
    from tbe import tik
    plat.set_current_compile_soc_info('Ascend910A')
    if (plat.get_soc_spec('FULL_SOC_VERSION'), plat.get_soc_spec('Compiler_arch')) != ('Ascend910A', 'dav-c100'):
        raise RuntimeError('wrong compile target for activation_tik')
    preferred = pack_mode_for(plat)
    records = {}
    for (m, k) in C167_BUILD_SHAPES:
        exp = C167_EXPECTED[(m, k)]
        name = kernel_name(m, k)
        if name != exp['name']:
            raise RuntimeError('kernel name mismatch: %s' % name)
        work = out / 'build' / name
        if work.exists():
            _shutil.rmtree(work)
        work.mkdir(mode=0o700, parents=True)
        prev = _os.getcwd()
        t0 = _time.monotonic()
        try:
            _os.chdir(work)
            inst, emitted, inputs, outputs = emit_kernel(tik, plat, m, k, pack_mode='vec')
            if emitted != name:
                raise RuntimeError('emitter name mismatch: %s' % emitted)
            inst.BuildCCE(kernel_name=emitted, inputs=list(inputs), outputs=list(outputs),
                          config={'save_temp_cce_file': True, 'dump_cce_code': False})
        finally:
            _os.chdir(prev)
        dt = _time.monotonic() - t0
        src_o = work / 'kernel_meta' / (name + '.o')
        src_j = work / 'kernel_meta' / (name + '.json')
        if not src_o.is_file() or not src_j.is_file():
            raise RuntimeError('activation_tik build produced no object: %s' % name)
        obj = src_o.read_bytes()
        meta_raw = src_j.read_bytes()
        meta = _json.loads(meta_raw.decode('utf-8'))
        symbol = _c167_meta_check(obj, meta, name, exp['block_dim'])
        obj_sha = _c167_sha(obj)
        meta_sha = _c167_sha(meta_raw)
        if obj_sha != exp['object_sha256']:
            raise RuntimeError('activation_tik object digest mismatch for %s: %s != %s'
                               % (name, obj_sha, exp['object_sha256']))
        if meta_sha != exp['metadata_sha256']:
            raise RuntimeError('activation_tik metadata digest mismatch for %s: %s != %s'
                               % (name, meta_sha, exp['metadata_sha256']))
        dest = out / 'cache' / name
        if dest.exists():
            _shutil.rmtree(dest)
        dest.mkdir(mode=0o700, parents=True)
        obj_p, meta_p = dest / (name + '.o'), dest / (name + '.json')
        _shutil.copy2(src_o, obj_p)
        _shutil.copy2(src_j, meta_p)
        rec = dict(m=m, k=k, name=name, symbol=symbol, block_dim=exp['block_dim'],
                   pack_mode='vec', preferred_pack_mode=preferred,
                   object=str(obj_p), object_sha256=obj_sha,
                   metadata=str(meta_p), metadata_sha256=meta_sha,
                   build_s=round(dt, 3), source='c167_activation.py', variant='v3')
        records[name] = rec
        if not quiet:
            print('ACT_BUILT %s in %.2fs obj=%s' % (name, dt, obj_sha[:12]), flush=True)
    (out / 'build_report.json').write_text(
        _json.dumps({'schema': 'h3.act_tik.c167_build/v1',
                     'preferred_pack_mode': preferred,
                     'kernels': records}, indent=2, sort_keys=True) + '\n')
    return records


def register_kernels(records, root, lib, read_generated, sealed_kernel_object):
    """Read, digest-check, seal and register each built object; return handles."""
    root = _Path(root)
    handles = {}
    for name, rec in records.items():
        m, k = rec['m'], rec['k']
        exp = C167_EXPECTED[(m, k)]
        obj = _Path(rec['object'])
        raw = read_generated(obj, 8 << 20, root=root)
        sha = _c167_sha(raw)
        if sha != rec['object_sha256'] or sha != exp['object_sha256']:
            raise RuntimeError('activation_tik object bytes changed: %s' % name)
        with sealed_kernel_object(raw) as (_fd, path):
            handle = lib.fa910a_register(_os.fsencode(path), rec['symbol'].encode('ascii'))
        if not handle:
            raise RuntimeError('activation_tik registration failed: %s' % name)
        handles[(m, k)] = handle
    return handles
