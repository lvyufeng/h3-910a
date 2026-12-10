"""Source-only CK activation pack emitter. No SDK import, compile, cache or launch.

emit_kernel(tik, plat, m) -> (tik_instance, name, inputs, outputs). Finite
FP32 admission and hardware proof obligations: fused_activation_contract.md.
"""
if __package__:
    from .tik_qkv_epilogue import _round_bf16
else:
    from tik_qkv_epilogue import _round_bf16

K, GROUP = 5376, 256
GROUPS = K // GROUP
ROWS = 8                               # indivisible 32-byte scale DMA


def _transpose(t, dst, src, low, high):
    """Transpose all 21 independent 16x16 FP32 groups as uint16 bit lanes.

    First transpose each 16x16 halfword stripe into two [col,row] planes.
    Transpose each plane in place of (disposable) src, then zip via one last
    transpose with alternating plane source addresses. No FP16 arithmetic.
    """
    v = src.reinterpret_cast_to('uint16')
    out = dst.reinterpret_cast_to('uint16')
    for h in (0, 1):
        split = [p[(8*h+j)*16] for j in range(8) for p in (low, high)]
        t.vnchwconv(False, False, split, [v[i*32+h*16] for i in range(16)], GROUPS, 16, 32)
    for component, plane in enumerate((low, high)):
        t.vnchwconv(False, False, [v[i*32+component*16] for i in range(16)],
                    [plane[i*16] for i in range(16)], GROUPS, 32, 16)
    for h in (0, 1):
        # [8 row ids x low/high components, 16 col ids] -> [16 col ids,16 words]
        t.vnchwconv(False, False, [out[i*32+h*16] for i in range(16)],
                    [v[(8*h+j)*32+c*16] for j in range(8) for c in (0, 1)], GROUPS, 32, 32)


def _h4(t, dst, src, pair, stride):
    """Vertical H4 over each 16x16 group. All addresses aligned to 32 bytes.

    Independent 16-lane vectors at each row address, repeated across groups.
    Pair scratch holds only row-0 + row-1. No reassociation or half cast.
    """
    args = GROUPS, 1, 1, 1, 32, 32, 32
    for start in range(0, 16, 4*stride):
        for i in range(start, start+stride):
            offset = [16*(i+j*stride) for j in range(4)]
            a, b, c, d = [src[k] for k in offset]
            u, v, w, z = [dst[k] for k in offset]
            t.vadd(16, pair, a, b, *args)
            t.vadd(16, u, pair, c, *args); t.vsub(16, u, u, d, *args)
            t.vsub(16, v, pair, c, *args); t.vadd(16, v, v, d, *args)
            t.vsub(16, w, a, b, *args); t.vadd(16, w, w, c, *args); t.vadd(16, w, w, d, *args)
            t.vsub(16, z, b, a, *args); t.vadd(16, z, z, c, *args); t.vadd(16, z, z, d, *args)
    t.vmuls(64, dst, dst, 0.5, K//64, 1, 1, 8, 8)


def _table(t, float_ub, int_ub, name):
    a = float_ub(K, name+'a'); b = float_ub(K, name+'b'); c = float_ub(K, name+'c')
    parity, pf = int_ub(K, name+'parity'), float_ub(K, name+'pf')
    mask, bias, clear = [int_ub(64, name+s) for s in ('mask', 'bias', 'clear')]
    for buf, val in ((mask,65536), (bias,32767), (clear,-65536)):
        t.vector_dup(64, buf, val, 1, 1, 8)
    return a, b, c, (parity, pf, bias, mask, clear)


def _scale(t, work, data, lane_scales, idx):
    """FP32 absmax. 21 groups -> one 256-wide maximum -> 8 lanes -> scalar.

    Never request unsupported FP32 vcmax. Fold into the earlier, disjoint
    subset of work, using explicit vector max; final 8 lanes use positive
    IEEE uint32 comparison (admitted finite domain only).
    """
    t.vabs(64, work, data, K//64, 1, 1, 8, 8)
    with t.for_range(1,GROUPS) as g:
        t.vmax(64, work, work, work[g*256], 4, 1,1,1,8,8,8)
    for n in (128, 64, 32, 16, 8):
        t.vmax(min(64,n), work, work, work[n], max(1,n//64), 1,1,1,8,8,8)
    w = work.reinterpret_cast_to('uint32')
    maximum = t.Scalar('uint32'); maximum.set_as(w[0])
    for i in range(1,8):
        mag = t.Scalar('uint32'); mag.set_as(w[i])
        with t.if_scope(mag > maximum): maximum.set_as(mag)
    with t.if_scope(maximum > 0x7f7f0000): maximum.set_as(0x7f7f0000)
    w[0].set_as(maximum)
    t.vmuls(1, work, work, 1.0/127.0, 1,1,1,8,8)
    scale = t.Scalar('uint32'); scale.set_as(w[0])
    with t.if_scope(scale < 0x0da24260): scale.set_as(0x0da24260)  # f32(1e-30)
    lane_scales.reinterpret_cast_to('uint32')[idx].set_as(scale)
    w[0].set_as(scale)
    val = t.Scalar('float32'); val.set_as(work[0])
    t.vector_dup(64,work,val,1,1,8)


def emit_kernel(tik, plat, m):
    if type(m) is not int or m not in (16,1024): raise ValueError('shape not admitted')
    if (plat.get_soc_spec('FULL_SOC_VERSION'),plat.get_soc_spec('Compiler_arch')) != ('Ascend910A','dav-c100'):
        raise ValueError('wrong target')
    blocks = min(24,m//ROWS)
    if int(plat.get_soc_spec('UB_SIZE')) < 192*1024 or int(plat.get_soc_spec('CORE_NUM')) < blocks:
        raise ValueError('insufficient target resources')
    for op, dtype in [('vdiv','float32'), ('vmax','float32'), ('vnchwconv','uint16'),
                      ('vconv','f322s32r'), ('vconv','s322f32')]:
        if not plat.intrinsic_check_support('Intrinsic_'+op, dtype):
            raise ValueError('unsupported '+op+':'+dtype)
    t = tik.Tik(disable_debug=True)
    def gm(dt,s,name): return t.Tensor(dt,s,name=name,scope=tik.scope_gm)
    def ub(dt,n,name): return t.Tensor(dt,(n,),name=name,scope=tik.scope_ubuf)
    x = gm('float32',(m,K),'act_input_gm'); aux0 = gm('int8',(32,),'act_aux0_gm'); aux1 = gm('int8',(32,),'act_aux1_gm')
    packed = gm('int8',(K//32,m,32),'act_packed_gm'); scales = gm('float32',(m,),'act_scales_gm')
    name = f'h3_ck_actpack_m{m}_k{K}_r8_b{blocks}'
    with t.for_range(0,blocks,block_num=blocks) as core:
        a,b,c,rne = _table(t, lambda n,s: ub('float32',n,s),lambda n,s: ub('int32',n,s),'act_')
        lo,hi = [ub('uint16',K,'act_halfwords_'+s) for s in ('lo','hi')]
        q = ub('int8',K,'act_bytes'); rs = ub('float32',ROWS,'act_row_scales')
        with t.for_range(0, (m//ROWS+blocks-1)//blocks) as step:
            packet = step*blocks+core
            with t.if_scope(packet < m//ROWS):
                with t.for_range(0,ROWS) as j:
                    row = packet*ROWS+j
                    t.data_move(a,x[row,0],0,1,K//8,0,0)
                    _transpose(t,b,a,lo,hi)
                    _h4(t,a,b,c,1); _h4(t,b,a,c,4)       # original strides 1,4
                    _transpose(t,a,b,lo,hi)
                    _h4(t,b,a,c,1); _h4(t,a,b,c,4)       # original strides 16,64
                    _scale(t,b,a,rs,j)                    # unrounded scale stored in rs
                    _round_bf16(t,b,*rne,64)              # denominator: 64 equal copies
                    _round_bf16(t,a,*rne,K)               # rounded numerator
                    t.vdiv(64,c,a,b,K//64,1,1,1,8,8,0)   # no reciprocal/multiply rewrite
                    _round_bf16(t,c,*rne,K)
                    # vconv 'round' must implement RN-even on target. Clamping
                    # before integer RNE commutes at the two integral endpoints.
                    t.vector_dup(64,b,127.,1,1,8); t.vmin(64,c,c,b,K//64,1,1,1,8,8,0)
                    t.vector_dup(64,b,-128.,1,1,8); t.vmax(64,c,c,b,K//64,1,1,1,8,8,0)
                    ints = a.reinterpret_cast_to('int32'); t.vconv(64,'round',ints,c,K//64,1,1,8,8)
                    # Correctness-first byte lane gather in private UB. No
                    # fp16->int8 narrowing or unaligned one-byte GM writes.
                    byte = ints.reinterpret_cast_to('int8')
                    with t.for_range(0,K) as k: q[k].set_as(byte[4*k])
                    t.data_move(packed[0,row,0],q,0,K//32,1,0,m-1)
                t.data_move(scales[packet*ROWS],rs,0,1,1,0,0)
    return t, name, (x,aux0,aux1), (packed,scales)
