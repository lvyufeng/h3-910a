"""C88 D64 specialization of the observed C79 TIK score path.

This is build source, not a compiled object or performance evidence. The only
build entry takes a verified, exclusive C88 worker. C79's FP32 QK and output
normalizer patches and its two-offset reciprocal correction are byte-pinned.
C88 changes tile geometry and the exact tail; no other dtype path is selected.
"""
from __future__ import annotations

import ctypes
import hashlib
import importlib
import inspect
import os
import time
import types
from pathlib import Path

if __package__:
    from . import c79_tik_softmax as c79
else:
    import c79_tik_softmax as c79

H, N, D, LIVE = 32, 1920, 64, 1797
BR, BC, CORES, NZ = 64, 128, 32, 16
TR, TC = N // BR, N // BC
LAST, LAST_VALID = divmod(LIVE, BC)
SCORE_LIMIT = 16384.
STEM = 'b1_h32_n1920_d64_br64_bc128_c32_k1797_v3_center88'
SYMBOL = STEM + '__kernel0'
PRIVATE_ROOT = Path('/home/h3-convrot-i8-e2e20261210c88')
C79_SOFTMAX = '39399eadc6148c450ec14e6409ddf884322b1163599a4bf2410accd0366f81b5'
C79_PATCHED_FWD = '2290f2295097911c0c8637711067ab5611836395ee567be6e5f6834152f495f7'
C75_PATCHED_REC = 'a4983160d493465f3f04e539bbc8606b0230dbf8bb932231b79ad162a428a435'
PACKAGE = 'flash_attention.ops.flash_attention'
PINS = {
    'attention.py': 'a6a48982f80a4232c6769e5e6abb649b52a01cc2e0915d80c27c23000fee9e37',
    'constants.py': 'f8953b908582c405075f23e69f21be654f67be5e962bbef9c7571355deadc89a',
    'flash_attention_fwd.py': 'd01586c89520cca63cdd724f3ad6492291f46ae3ef7bf8606552b9bf80212252',
    'tik_ops_utils.py': '6aa8949d19d5527ae105578ca098eff9784c96af6c63d7c5f552c49c4e413900',
    'tiling_strategy/strategy.py': 'c1887db5208b694274859575192a9266933d63cda6be7792814b1150fcb142f9',
}
ABI = ('q_scaled_fp16_nz', 'k_fp16_nz', 'v_fp16_nz', 'o_fp16_nz', 'lse_fp32_bhn')


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def plan():
    need((TR, TC, LAST, LAST_VALID, N-LIVE) == (30, 15, 14, 5, 123)
         and N % BR == N % BC == D % NZ == 0, 'unregistered D64 tile plan')
    return dict(physical_shape=[1,H,N,D], Br=BR, Bc=BC, Tr=TR, Tc=TC, cores=CORES, true_keys=LIVE,
                last_key_tile=LAST, valid_in_last_tile=LAST_VALID, invalid_in_last_tile=BC-LAST_VALID,
                partial_nz_group_invalid=NZ-LAST_VALID, whole_invalid_nz_groups=BC//NZ-1,
                qk_tile_fp32_bytes=BR*BC*4, pv_tile_half_bytes=BR*BC*2, score_abs_limit=SCORE_LIMIT)


def reciprocal_source(src):
    """Exactly the observed C75/C79 FP32 reciprocal-tail source transform."""
    need(sha(src) == PINS['tik_ops_utils.py'], 'unrecognized reciprocal source')
    start = src.index(b'    def calc_vec_rec(')
    end = src.index(b'\n    def ', start+10)
    method = src[start:end]
    key = b'[repeat_times * mask_len:]'
    need(method.count(key) == 2 and all(method.count(n+key) == 1 for n in (b'vec_rec_ub', b'vec_ub')),
         'unexpected reciprocal offset sites')
    out = src[:start]+method.replace(key, b'[repeat_times * (256 // DTYPE_SIZE[dtype]):]')+src[end:]
    need(sha(out) == C75_PATCHED_REC, 'reciprocal output no longer matches C79')
    return out


def mask_tail(t, scores, tile, fill):
    """Only full key tile 14: [0:5] stay live, [5:128] overwritten.

    The 11-lane partial group uses explicit scalar positions (no Half mask
    reuse on FP32). Seven entire 16-column groups are contiguous in NZ. Use
    a 64-FP32-element full repeat for those flat groups with no unaligned base.
    """
    with t.if_scope(tile == LAST):
        with t.for_range(0, BR) as row:
            for col in range(LAST_VALID, NZ):
                scores[0, row, col].set_as(fill)
        flat = scores.reshape((BC*BR,))
        first = BR*NZ
        t.vector_dup(64, flat[first], fill, (BC*BR-first)//64, 1, 8)


def wide_softmax(self, scores, li, mi, ki, drop_offset):
    """FP32 QK, centering, exp/running mass/rescale; Half P for wide Cube PV."""
    from flash_attention.ops.flash_attention.constants import FP16, FP32, L1, UB
    t = self.tik_instance
    n1, m, n0 = map(int, scores.shape)
    need((n1,m,n0) == (BC//NZ,BR,NZ) and scores.dtype == li.dtype == mi.dtype == FP32
         and (self.Br,self.Bc,self.last_Br,self.last_Bc,self.Tr,self.Tc) == (BR,BC,BR,BC,TR,TC)
         and not (self.has_attn_mask or self.has_drop_mask or self.has_alibi_mask) and drop_offset is None,
         'C88 expected only full FP32 score tiles and compiled prefix mask')
    update = t.Tensor(FP32, (m,), scope=UB, name='c88_running_rescale')
    p = t.Tensor(FP16, (n1,m,n0), scope=L1, name='c88_p_l1')
    mask_tail(t, scores, ki, -65504.)
    with t.new_stmt_scope(disable_sync=False):
        tmp = t.Tensor(FP16, (n1,m,n0), scope=UB, name='c88_shift_only')
        fold = t.Tensor(FP16, (m,n0), scope=UB, name='c88_shift_lanes')
        half_m = t.Tensor(FP16, (m,), scope=UB, name='c88_shift_half')
        wide_m = t.Tensor(FP32, (m,), scope=UB, name='c88_shift_wide')
        t.h_cast(tmp.reshape((n1*m*n0,)), scores.reshape((n1*m*n0,)), 'none')
        self.cont_data_mv_1_bust(dst=fold,src=tmp,burst=m)
        flat = tmp.reshape((n1*m*n0,))
        fv = fold.reshape((m*n0,))
        for z in range(1,n1):
            t.vec_max(128,fv,fv,flat[z*m*n0],m*n0//128,8,8,8)
        t.h_reduce_max(half_m,fold,1)
        t.h_cast(wide_m,half_m,'none')
        with t.if_scope(ki == 0):
            self.cont_data_mv_1_bust(dst=mi,src=wide_m,burst=m//8)
        with t.else_scope():
            self.cont_data_mv_1_bust(dst=update,src=mi,burst=m//8)
            t.h_max(mi,mi,wide_m)
            t.h_sub(update,update,mi)
            t.h_exp(update,update)
    with t.new_stmt_scope(disable_sync=False):
        bm = t.Tensor(FP32, (m,n0), scope=UB, name='c88_shift_broadcast')
        sc = t.Scalar(FP32, name='c88_shift_scalar')
        with t.for_range(0,m) as row:
            sc.set_as(mi[row])
            t.h_duplicate(bm[row,:],sc)
        flat = scores.reshape((n1*m*n0,))
        spread = bm.reshape((m*n0,))
        for z in range(n1):
            t.vec_sub(64,flat[z*m*n0],flat[z*m*n0],spread,m*n0//64,8,8,8)
        t.h_exp(flat,flat)
    # Exact zero before both mass and PV, independent of finite padding K/V.
    mask_tail(t, scores, ki, 0.)
    with t.new_stmt_scope(disable_sync=False):
        fold = t.Tensor(FP32, (m,n0),scope=UB,name='c88_mass_lanes')
        lm = t.Tensor(FP32, (m,),scope=UB,name='c88_local_mass')
        self.cont_data_mv_1_bust(dst=fold,src=scores,burst=m*2)
        fv = fold.reshape((m*n0,))
        flat = scores.reshape((n1*m*n0,))
        for z in range(1,n1):
            t.vec_add(64,fv,fv,flat[z*m*n0],m*n0//64,8,8,8)
        t.h_reduce_sum(lm,fold,1)
        with t.if_scope(ki == 0):
            self.cont_data_mv_1_bust(dst=li,src=lm,burst=m//8)
        with t.else_scope():
            t.h_mul(li,li,update)
            t.h_add(li,li,lm)
    with t.new_stmt_scope(disable_sync=False):
        ph = t.Tensor(FP16, (n1*m*n0,), scope=UB, name='c88_pv_operand')
        t.h_cast(ph,scores.reshape((n1*m*n0,)),'none')
        self.cont_data_mv_1_bust(dst=p,src=ph,burst=n1*m*n0//16)
    return p,li,mi,update


def _private_module(c, name, code, root):
    p = root / (name+'.py')
    c.write_new(p, code)
    mod = types.ModuleType(PACKAGE+'.'+name)
    mod.__file__, mod.__package__ = str(p), PACKAGE
    exec(compile(code, str(p), 'exec', dont_inherit=True), mod.__dict__)
    return mod


def _meta_identity(obj, meta):
    need(type(meta) is dict, 'wrong C88 compiler metadata type')
    keys = ('binFileName','binFileSuffix','kernelName','coreType','blockDim','magic','opParaSize','sha256')
    need(tuple(meta.get(k) for k in keys) == (STEM,'.o',SYMBOL,'AiCore',CORES,'RT_DEV_BINARY_MAGIC_ELF',0,sha(obj))
         and type(meta['blockDim']) is int and type(meta['opParaSize']) is int, 'C88 compiler metadata/entry differs')
    params = meta.get('parameters')
    need(type(params) is list and len(params) == 5 and params[:3] == [None]*3, 'wrong five-GM TIK parameter count')
    for p in params[3:]:
        need(p is None or (type(p) is dict and set(p) == {'dtype','init_value'}
             and p['dtype'] in ('float16','float32') and type(p['init_value']) in (int,float) and p['init_value'] == 0.),
             'unexpected TIK output metadata')
    ws = meta.get('workspace')
    need(ws is None or (type(ws) is dict and ws.get('num') == 0 and not ws.get('size')), 'unexpected TIK GM workspace')


def build(c, lib, root, auth, json_parse, report):
    """One private target build; never a shared template or cached binary."""
    sys = os.uname()
    need((sys.sysname, sys.machine, sys.nodename) == ('Linux', 'aarch64', 'ascend58')
         and os.environ.get('ASCEND_RT_VISIBLE_DEVICES') == '0' and auth() is True
         and root == PRIVATE_ROOT == Path.cwd() and c.private_dir(root),
         'requires the admitted private C88 build worker')
    core = ctypes.c_int64(0)
    query = lib.aclrtGetDeviceInfo
    query.argtypes = [ctypes.c_uint32,ctypes.c_int,ctypes.POINTER(ctypes.c_int64)]
    query.restype = ctypes.c_int
    need(query(0,101,ctypes.byref(core)) == 0 and core.value == CORES, 'unexpected live 910A core budget')
    report.update(geometry=plan(), build_cce_returned=False, runtime_cores=core.value)
    home = (c.RUNTIME / 'fa/flash_attention/ops/flash_attention').resolve(strict=True)
    mods, sources = {}, {}
    for name, digest in PINS.items():
        p = home/name
        src = c.read_small(p,128<<10)
        need(sha(src) == digest, 'C79/C58 installed source drift: '+name)
        m = importlib.import_module(PACKAGE+'.'+name[:-3].replace('/','.'))
        need(Path(m.__file__).resolve(strict=True) == p, 'installed compiler module origin differs: '+name)
        mods[name], sources[name] = m, src
    pfcode = c79.changed_forward(sources['flash_attention_fwd.py'])
    rec = reciprocal_source(sources['tik_ops_utils.py'])
    need(sha(pfcode) == C79_PATCHED_FWD and Path(inspect.getsourcefile(c79.changed_forward)).resolve() == root/'c79_tik_softmax.py'
         and sha(c.read_small(root/'c79_tik_softmax.py',128<<10,private=True)) == C79_SOFTMAX,
         'unrecognized frozen C79 QK patch')
    work = root/'private_build'
    work.mkdir(mode=0o700,exist_ok=False)
    pf = _private_module(c,'c88_qk_fwd',pfcode,work)
    pu = _private_module(c,'c88_reciprocal',rec,work)
    fwd = mods['flash_attention_fwd.py'].FlashAttentionFwd
    att = mods['attention.py']
    utils = mods['tik_ops_utils.py'].TikOpsUtils
    const = mods['constants.py']
    need(fwd.__base__ is att.FlashAttention and pf.FlashAttentionFwd.__base__ is att.FlashAttention
         and att.TikOpsUtils is utils, 'incorrect C79 base or utils binding')
    tiling = mods['tiling_strategy/strategy.py'].TilingStrategy.from_strategy_name('sparse')
    p = Path(inspect.getsourcefile(tiling)).resolve(strict=True)
    need(p.is_relative_to(home/'tiling_strategy'), 'tiling class outside admitted package')
    tiling_sha = sha(c.read_small(p,128<<10))
    shape = (1,H,D//NZ,N//NZ,NZ,NZ)
    def desc():
        return dict(shape=list(shape),ori_shape=[1,H,N,D],dtype='float16',format='NZ')
    events = {'softmax': [], 'reciprocal': [], 'abi': []}
    env = {k:os.environ.get(k) for k in ('FA_BR','FA_BC')}
    def score(self, z, li, mi, tile, off):
        events['softmax'].append([list(map(int,z.shape)),str(z.dtype),str(mi.dtype)])
        return wide_softmax(self,z,li,mi,tile,off)
    def corrected(self, v, n):
        events['reciprocal'].append([str(v.dtype),int(n)])
        need(str(v.dtype) == 'float32' and int(n) == BR, 'bad C88 reciprocal operand')
        return pu.TikOpsUtils.calc_vec_rec(self,v,n)
    t0 = time.monotonic_ns()
    try:
        need(auth() is True, 'expired before native C88 build')
        os.chdir(work)
        os.environ.update(FA_BR=str(BR),FA_BC=str(BC))
        i = fwd(q=desc(),k=desc(),v=desc(),attn_mask=None,dropout_mask=None,alibi_mask=None,
                kernel_name=STEM,tiling_stgy=tiling,disable_debug=True)
        need(type(i) is fwd and type(i.tik_ops_utils) is utils and i.core_num >= CORES
             and (i.B,i.head_num,i.Nq,i.N,i.actual_d,i.d) == (H,H,N,N,D,D)
             and min(i.prev_block_num,i.next_block_num) >= max(TR,TC), 'unexpected mask/local-window/SoC ABI')
        i.core_num = CORES
        for name in ('output_norm_and_write','compute_in_each_q_block','compute_in_each_kv_block'):
            setattr(i,name,types.MethodType(getattr(pf.FlashAttentionFwd,name),i))
        i.softmax_compute = types.MethodType(score,i)
        i.tik_ops_utils.calc_vec_rec = types.MethodType(corrected,i.tik_ops_utils)
        stock_init = i.init
        def checked_init():
            stock_init()
            need((i.Br,i.Bc,i.Tr,i.Tc,i.last_Br,i.last_Bc) == (BR,BC,TR,TC,BR,BC), 'effective C88 tiling changed')
            ins, outs = i.collect_inputs(), i.collect_outputs()
            expected = [i.Q_gm,i.K_gm,i.V_gm,i.O_gm,i.l_gm]
            need(len(ins) == 3 and len(outs) == 2 and all(x is y for x,y in zip(ins+outs,expected,strict=True))
                 and all(str(x.dtype) == const.FP16 and tuple(map(int,x.shape)) == shape for x in expected[:4])
                 and str(expected[4].dtype) == const.FP32 and tuple(map(int,expected[4].shape)) == (1,H,N),
                 'actual builder Q/K/V/O/L packet differs')
            events['abi'].append(list(ABI))
        i.init = checked_init
        i.compute_process()
        report['build_cce_returned'] = True
    finally:
        os.chdir(root)
        for k,v in env.items():
            if v is None:
                os.environ.pop(k,None)
            else:
                os.environ[k] = v
        report.update(build_wall_s=(time.monotonic_ns()-t0)/1e9, builder_events=events,
                      private_build_bindings_restored=Path.cwd() == root and all(os.environ.get(k)==v for k,v in env.items()))
    need(auth() is True and report['private_build_bindings_restored'] and events['abi'] == [list(ABI)]
         and events['softmax'] and all(x==[[BC//NZ,BR,NZ],'float32','float32'] for x in events['softmax'])
         and events['reciprocal'] and all(x==['float32',BR] for x in events['reciprocal']), 'missing actual C88 mixed-precision sites')
    need(all(sha(c.read_small(home/name,128<<10)) == digest for name,digest in PINS.items())
         and sha(c.read_small(p,128<<10)) == tiling_sha, 'installed compiler source changed mid-build')
    op = work/'kernel_meta'/(STEM+'.o')
    meta_path = op.with_suffix('.json')
    obj = c.read_generated(op,2<<20,root=root)
    raw = c.read_generated(meta_path,128<<10,root=root)
    _meta_identity(obj,json_parse(raw))
    span = c.device_kernel_span(obj,SYMBOL)
    proof = dict(object_sha256=sha(obj),metadata_sha256=sha(raw),symbol=SYMBOL,block_dim=CORES,
                 object_path=op.relative_to(root).as_posix(),metadata_path=meta_path.relative_to(root).as_posix(),
                 object_bytes=len(obj),elf_entry_bytes=span.size,geometry=plan(),compiled_key_limit=LIVE,
                 abi=list(ABI),private_forward_sha256=sha(pfcode),private_rec_sha256=sha(rec),
                 installed_source_sha256=PINS,tiling_class_source_sha256=tiling_sha)
    report['unadmitted_object'] = proof
    return obj,proof
