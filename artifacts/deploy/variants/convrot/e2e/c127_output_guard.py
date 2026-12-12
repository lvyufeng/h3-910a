"""C127: isolated Half O checker for a future, separately admitted ts-58 trial.

No CLI, model setup, on-host registration, compilation, or production selection.
Only for the already pinned C113 full-shaped fused fixture.  The caller owns
registration/lease, sealed objects, original runtime and fixture validation,
provider trace, clock budget, store closure, and A/B/R reporting.  Never attach
to C123 or C124. Nothing in the P194D receipt authorizes this path.
"""
from hashlib import sha256
from pathlib import Path
import struct
import sys
from types import FunctionType

if __package__:
    from . import c113_full_fused_dit as p
else:
    import c113_full_fused_dit as p

need, core, ls = p.need, p.core, p.ls
H, N, D, GROUP = 56, 12992, 128, 7
SHAPE = (1, H, N, D)
WORDS = H*N*D
PHASES = ('qualify', 'A1', 'A2', 'B1', 'B2', 'R1', 'R2')
CONTROL = 'ab986756385a13b7e247688141d33ff952985c02af10047297b7c8c248bb8b10'
SOURCES = {
    'c113_full_fused_dit.py':'d2ebb00c9d13e3f532bcdcc6d1d134aed6236fda7a0657f74cb5d5c7b79682e2',
    'c107_confirmed_dit.py':'10a213e06f75ad41ebd8797fa670babecc2489080c2cbc45a62d8a1a6c22bea0',
    'c64_fenced_decode_fa.py':'f69574299b24642d69f7867f55278cb0d48e9580eddcec15d09d9ee1a55f3d20',
    'c92_certified_domain.py':'32304e345bd66a10005dd476bf7f06f6356e56b4293c2c03dd5709a065051bdc',
    'c105_fused_tail.py':'9f3c3ef0069ac6cc5b8e55f5232c9a351f3345f0b0f3f037bb0bf9ed505be2ba',
    'c109_tail_layout.py':'059fbb44347c68754c2e7f7827c5e04de4d1b287a1b0886dfb5fa6544cda8048',
}


def _sources(control):
    root = Path(__file__).resolve().parent
    for module in (p, p.plan107, core.raw.f64, p.base, p.site, p.site.old):
        path = Path(module.__file__).resolve()
        need(path.parent == root and sha256(path.read_bytes()).hexdigest() == SOURCES[path.name],
             'original guard/dispatch source changed')
    need(p.raw_call is p.plan107.raw_call and p.domain is p.plan107.domain and
         p.lean.__globals__['domain'] is p.domain and core.raw.G.shape == SHAPE and
         core.raw.G.live == 12990 and p.base.LIMIT_QK == 16384 and
         core.h(p.prev.encode(control)) == CONTROL, 'not the audited C113 positive control')


def _magnitude(words):
    # The input is a signed *view*, never a numerical Half -> integer cast.
    # All int16 values and their half-integer translates are exact in FP32.
    # Finite Half: [-32768,-1025] U [0,31743].  Both signs fold onto the same
    # admissible interval.  A MAX alone would miss negative NaN and -Inf.
    return (words.float() + 512.5).abs()


def _decision(values):
    need(len(values) == 2*(H//GROUP) and all(type(x) is float and 0.5 <= x <= 33279.5
         and x % 1 == 0.5 for x in values), 'missing or corrupt output extrema')
    pairs = tuple(zip(values[::2], values[1::2], strict=True))
    need(all(lo <= hi for lo,hi in pairs), 'inverted extrema')
    return all(512.5 <= lo and hi <= 32255.5 for lo,hi in pairs)


def _signed(t, out):
    x = out.view(t.int16)
    need(x.dtype == t.int16 and x.shape == out.shape and x.is_contiguous() and
         x.device == out.device and x.data_ptr() == out.data_ptr() and x.storage_offset() == 0,
         'not a raw word alias')
    return x


def _scan(t, npu, out):
    ls._pointer_ok(out, npu, SHAPE, t.float16)
    need(type(out) is t.Tensor and out.layout == t.strided and out.is_inference() and
         out.untyped_storage().data_ptr() == out.data_ptr() and
         out.untyped_storage().nbytes() >= WORDS*2 and out.numel() == WORDS and H % GROUP == 0,
         'uncertain Half output storage')
    signed = _signed(t, out)
    slabs = signed.view(H//GROUP, GROUP*N, D).unbind(0)
    need(len(slabs) == H//GROUP, 'missing output slab')
    pairs = []
    for i,slab in enumerate(slabs):
        need(slab.dtype == t.int16 and slab.device == out.device and slab.is_contiguous() and
             tuple(slab.shape) == (GROUP*N,D) and slab.data_ptr() == signed.data_ptr()+i*GROUP*N*D*2,
             'noncontiguous or substituted output slab')
        y = _magnitude(slab)
        need(y.device == out.device and y.dtype == t.float32 and tuple(y.shape) == (GROUP*N,D),
             'invalid FP32 word transform')
        pairs.extend((y.amin(), y.amax()))
        del y
    extrema = t.stack(pairs)
    need(extrema.device == out.device and extrema.dtype == t.float32 and
         tuple(extrema.shape) == (16,), 'bad reduction output')
    return _decision(extrema.detach().cpu().tolist())


def _witness(t, npu):
    # Untimed, synthetic only. Match actual raw storage before and after the
    # scan, and compare all native isfinite flags to the IEEE exponent field.
    raw = bytearray(2*65536)
    for i in range(65536):
        struct.pack_into('<H', raw, 2*i, i)
    x = t.frombuffer(raw, dtype=t.int16).to('npu:0').view(512,D).view(t.float16)
    ls._pointer_ok(x, npu, (512,D), t.float16)
    signed = _signed(t, x)
    need(signed.cpu().contiguous().numpy().tobytes() == raw, 'physical witness changed')
    mag = _magnitude(signed)
    flags = x.isfinite()
    need(mag.device == flags.device == x.device and mag.dtype == t.float32 and
         flags.dtype == t.bool and mag.shape == flags.shape == x.shape, 'witness placement')
    values = mag.cpu().contiguous().numpy().tobytes()
    bits = flags.cpu().contiguous().numpy().tobytes()
    need(len(values) == 4*65536 and len(bits) == 65536 and
         signed.cpu().contiguous().numpy().tobytes() == raw, 'incomplete or altered probe')
    for i, (y,) in enumerate(struct.iter_unpack('<f',values)):
        ok = (i & 0x7c00) != 0x7c00
        need(y == abs(struct.unpack_from('<h',raw,2*i)[0]+512.5) and
             (512.5 <= y <= 32255.5) == ok and bits[i] == int(ok), 'word check failed')
    return {'words':65536, 'transform_sha256':sha256(values).hexdigest(),
            'native_sha256':sha256(bits).hexdigest()}


def _injections(t, npu, check):
    """Exercise the actual full reduction, independently of all-word Cast.

    Synthetic private scratch only. Every injection is a *single* bad word,
    so an implementation that scans just the first slab cannot pass.
    """
    check()
    ls._memory(t,640<<20,p.ref.RESERVE,p.ref.LIMIT)
    out = t.empty(WORDS,device='npu:0',dtype=t.float16).zero_().view(SHAPE)
    signed = _signed(t,out).view(-1)
    size = GROUP*N*D
    points = ((0,0x7c00),(size+1,0xfc00),(3*size-1,0x7c01),
              (3*size+64*D+1,0xfc01),(4*size+size//2,0x7e00),
              (6*size-2,0xfe00),(7*size-2*D,0x7fff),(WORDS-1,0xffff))
    def write(index,word):
        raw = bytearray(struct.pack('<H',word))
        dst = signed[index:index+1]
        need(dst.data_ptr()==out.data_ptr()+2*index, 'incorrect injection slot')
        dst.copy_(t.frombuffer(raw,dtype=t.int16).to('npu:0'),non_blocking=False)
        t.npu.synchronize()
        need(dst.cpu().contiguous().numpy().tobytes()==raw, 'injection readback mismatch')
    def require(verdict):
        native = bool(out.isfinite().all())
        candidate = _scan(t,npu,out)
        need(native is verdict and candidate is verdict, 'full-shape witness disagreement')
    require(True)
    for i,(index,word) in enumerate(points):
        check()
        need(index//size == i, 'missing slab injection')
        write(index,word)
        require(False)
        write(index,0)
        require(True)
    check()
    need(t.npu.max_memory_reserved(0) <= p.ref.LIMIT, 'witness HBM cap')
    return dict(offsets_and_codes=list(points),rejected=len(points),finite=1+len(points))


def _checked_result(t, npu, out, lse, *, dual):
    # Called on the materialized ND result, never on a sampled projection,
    # raw NZ, or stale scratch. No in-place edits or earlier-call certificates.
    need(tuple(lse.shape) == (1,H,N) and lse.dtype == t.float32 and
         lse.device == out.device, 'LSE ABI')
    if dual:
        need(bool(out.isfinite().all()), 'native nonfinite O')
    need(_scan(t,npu,out), 'raw words: nonfinite O')
    need(bool(lse.isfinite().all()), 'nonfinite FP32 LSE')
    return out


def _candidate(op,npu,handle,sym,scaled,k,v,*,dual):
    # Same C107 packing, NaN initialization, two fences and full unpack. Only
    # the final O check is different. Keep FP32 LSE on its original path.
    import ctypes
    t, ng, f64 = op.t, op.t.npu, core.raw.f64
    need(op.guard() is True and ng.current_device() == 0 and
         int(ng.current_stream().npu_stream) == op.stream != 0, 'expired/changed stream')
    for n,x in zip(('q','k','v'), (scaled,k,v), strict=True):
        f64.copy_to_nz(x,op.buf[n],core.raw.G)
    op.buf['o'].fill_(float('nan'))
    op.buf['l'].fill_(float('nan'))
    trace = {}
    args = (handle,sym.encode(),32,*(op.buf[n].data_ptr() for n in f64.BODY))
    f64.FenceBridge(op.lib,ng.synchronize,args,op.stream,before=True,after=True,
                    trace=trace).fa910a_launch(*args,ctypes.c_void_p(op.stream))
    ng.synchronize()
    need(trace == dict(pre_torch_fence=True, pre_raw_stream_sync_rc=0, launch_rc=0,
                       post_raw_stream_sync_rc=0), 'raw launch/fence failed')
    out = f64.torch_unpack(op.buf['o'],core.raw.G)
    need(out.data_ptr() != op.buf['o'].data_ptr(), 'unpacked O aliases raw scratch')
    return _checked_result(t,npu,out,op.buf['l'],dual=dual)


def _qualify(t, result, lse, i, trusted):
    """Recheck the signed-off C113 station hashes once, before timed calls."""
    sample = t.stack([result[0,h,row] for h,row in core.ANCHORS]).detach().cpu().contiguous().numpy()
    need(len(core.ANCHORS) == 26 and core.h(sample) == trusted['sample_sha256'],
         'qualification: C113 sampled words changed')
    if i == 0:
        live = sha256()
        for h in range(H):
            live.update(result[0,h,:p.L].detach().cpu().contiguous().numpy())
        need(live.hexdigest() == trusted['layer0_full_live_fa_sha256'], 'first full live O changed')
    if i >= 45:
        actual = p.site.old.whole_stats(t,result,lse)
        need(actual == (trusted['all_o_sha256'],trusted['all_lse_sha256']),
             'qualification: C109 whole O or LSE changed')


def _local_walk(raw):
    # Preserve the unmodified C113 loop including fresh C107.domain, output
    # head/residual equality, projection checks and its original clock boundary.
    fn = p.lean
    return FunctionType(fn.__code__, {**fn.__globals__, 'raw_call':raw},
                        fn.__name__, fn.__defaults__, fn.__closure__)


def _audit(w, control, counts, candidate):
    need(tuple(counts) == (45,5,50 if candidate else 0) and
         (w['raw_c79'],w['raw_c109'],w['int8'],w['dense_mm']) == (45,5,2600,0),
         'missing or substituted work')
    need(len(w['layers']) == 50 and all(row['index'] == i and
         row['domain'] == control['layers'][i]['domain'] and row['domain']['certified'] is True
         and row['domain']['cube_upper'] <= 16384 for i,row in enumerate(w['layers'])),
         'input certificate changed')
    need(w['wall_ns'] > 0 and w['wall_ns'] == sum(w[k] for k in
         ('embed_and_metadata_ns','backbone_ns','output_heads_ns')), 'wrong timing boundary')
    need(w['video'] == control['video'] and w['audio'] == control['audio'] and
         w['final_live_sha256'] == control['layers'][-1]['output_sha256'] and
         w['final_all_sha256'] == control['layers'][-1]['all_rows_sha256'], 'output mismatch')


class Trial:
    """Non-launching adapter for an externally admitted C113 fixture and store.

    One session, one process, new guards on every call. A failed/expired trial
    has no continuation; the caller must unwind and close the original store.
    """
    def __init__(self,t,npu,store,op,control,*,authorize):
        self.auth, self.t, self.npu, self.st, self.op = authorize, t, npu, store, op
        self.failed = False
        self.phase = 0
        self.control = control
        ls._authorize(authorize)
        need(type(store) is ls._Store and type(op) is core._Primary and
             op.guard is authorize is op.auth is store._authorize and
             t is store._torch is op.t is sys.modules.get('torch') and
             npu is store._npu is sys.modules.get('torch_npu') and
             type(store._fenced.lib) is core._INT8Dispatch and store._fenced.lib.lib is op.lib and
             op.handle and op.fused and op.handle != op.fused and not store._verify and
             (store._limit,store._workspace) == (p.ref.LIMIT,p.ref.RESERVE), 'not a C113 store')
        _sources(control)
        self._guard()
        core.raw.f64.gm_operands(t,npu,op.buf,core.raw.G)
        ls._memory(t,256<<20,p.ref.RESERVE,p.ref.LIMIT)
        self.witness = _witness(t,npu)
        self.witness['full_shape'] = _injections(t,npu,self._guard)
        self._guard()

    def _guard(self):
        need(not self.failed, 'failed output trial')
        ls._authorize(self.auth)
        self.st._thread_guard()
        ls.bp._runtime_guard(self.t)
        need(self.t.is_inference_mode_enabled() and not self.st._plan.closed and not self.st._plan.failed and
             int(self.t.npu.current_stream().npu_stream) == self.op.stream != 0, 'lost stream or store')

    def walk(self, label, io, plan, inputs, metadata, clocks):
        try:
            self._guard()
            need(self.phase < len(PHASES) and label == PHASES[self.phase], 'out-of-order trial')
            dual = label == 'qualify'
            candidate = dual or label.startswith('B')
            t, op, st = self.t, self.op, self.st
            disp = st._fenced.lib
            counts = [0,0,0]
            w = {}
            def raw(owner,handle,sym,scaled,k,v):
                self._guard()
                i = counts[0]+counts[1]
                expected = (op.handle,core.SYMBOL) if i<45 else (op.fused,p.site.SYM)
                need(owner is op and i < 50 and (handle,sym) == expected and len(w['layers']) == i+1
                     and w['layers'][i]['domain'] == self.control['layers'][i]['domain']
                     and w['layers'][i]['domain']['certified'] is True, 'wrong sealed dispatch')
                if candidate:
                    result = _candidate(op,self.npu,handle,sym,scaled,k,v,dual=dual)
                    if dual:
                        _qualify(t,result,op.buf['l'],i,self.control['layers'][i])
                    counts[2] += 1
                else:
                    result = p.raw_call(op,handle,sym,scaled,k,v)
                self._guard()
                counts[int(i>=45)] += 1
                return result
            _sources(self.control)
            before = st.stats['h2d_bytes']
            fills = st.stats['fills'][:]
            t.npu.reset_peak_memory_stats(0)
            _local_walk(raw)(t,st,io,disp,plan,inputs,metadata,clocks,op,w,self.control,dense=False)
            self._guard()
            _audit(w,self.control,counts,candidate)
            need(st.stats['h2d_bytes']-before == p.H2D and
                 [x-y for x,y in zip(st.stats['fills'],fills,strict=True)] == [0]*10+[1]*40 and
                 t.npu.max_memory_reserved(0) <= p.ref.LIMIT, 'staging or HBM drift')
            w.update(phase=label, guard_scans=counts[2], native_checks=50 if dual or not candidate else 0,
                     fp32_lse_checks=50, h2d_bytes=st.stats['h2d_bytes']-before,
                     peak_reserved=t.npu.max_memory_reserved(0),peak_allocated=t.npu.max_memory_allocated(0),
                     domain_sha256=core.h(p.prev.encode([r['domain'] for r in w.pop('layers')])))
            self.phase += 1
            return w
        except BaseException:
            self.failed = True
            raise
