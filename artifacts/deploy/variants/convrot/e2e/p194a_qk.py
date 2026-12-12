"""P194A: synthetic one-head QK diagnostic for ascend194 only. No H3 weights.

Physical head geometry, deterministic exact dyadic fixtures. A/B/A compares
*diagnostic extrema collection*, not model latency. Both arms actually execute
FP16 x FP16 -> FP32 on the NPU; the host never computes a matrix product.
"""
import ctypes as C
from contextlib import ExitStack
import datetime as dt
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time

RUN = 'p194a20261212'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
SDK = Path('/usr/local/Ascend/cann-9.2.0')
PY = '/usr/local/python/python375/bin/python3'
PINS = {'set_env.sh':'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12',
        'lib64/libascendcl.so':'1c06b9c4a8910cfb585eab4ed0066bc09e28a0cf273dfcb15458f7cc49a78cea',
        'lib64/libopapi.so':'5b263fe858a84e4319017df51f19f0ee61468bcd8d52fe547aa7bb2e0cd6e870',
        'lib64/libnnopbase.so':'ab8145a5f6a7c3aa4f1e274263f206dcf4a8737e2266908112bea49d2b3a4534'}
BOOT = Path('/proc/sys/kernel/random/boot_id')
N, LIVE, D, TILE = 12992, 12990, 128, 1024
MATRIX_BYTES = N * LIVE * 4
Q, K = Fraction(1267,64), 376
TAIL = Fraction(120,1024)
EXPECTED = float(Q*K + TAIL)
P, I, U, L, S = C.c_void_p, C.c_int, C.c_uint32, C.c_uint64, C.c_int64
PTR = C.POINTER
sha = lambda raw: hashlib.sha256(raw).hexdigest()
now = time.monotonic


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def proof():
    # For these fixtures only: one nonzero hot channel (mod 3) per row,
    # 120 signed tails, remaining channels zero. All partial absolute sums
    # are bounded by sqrt(max||Q||^2 * max||K||^2). Compare SQUARED,
    # without sqrt rounding. Add a min-normal Half for every zero channel.
    floor2 = Fraction(1, 1 << 28)
    extra = TAIL + (D - 121)*floor2
    cs2 = (Q*Q + extra) * (K*K + extra)
    cap = 16384*(1-Fraction(272, 1<<23)) - Fraction(272, 1<<126)
    l1 = 3*Q*K + TAIL + (D - 123)*floor2
    need(EXPECTED**2 <= cs2 <= cap*cap and l1 > cap, 'unexpected fixture envelope')
    return dict(l1_raw=float(l1), cs_squared_exact=str(cs2), cap_exact=str(cap),
                cs_pass=True, l1_pass=False, expected_abs=EXPECTED, limit=16384)


def guard():
    raw = Path('gate.json').read_bytes()
    g = json.loads(raw)
    need(ROOT == Path.cwd() == Path(__file__).resolve().parent and ROOT.stat().st_mode & 0o777 == 0o700
         and ROOT.stat().st_uid == os.geteuid() and socket.gethostname() == 'ascend194', 'wrong root or host')
    need(sys.executable == PY and sha(Path(PY).read_bytes()) == 'ae085525539e6bd49ffa0be9bb670091f3ae8ccd21549ec6f129ad28a4aab95c', 'python changed')
    need(g['run_id'] == RUN and g['source'] == sha(Path(__file__).read_bytes()) and g['project_ok'] is True
         and g['comment'].isdigit() and g['comment'] != '7647117367', 'unregistered source')
    l = g['lease']
    need((l['host'],l['pool'],l['note']) == ('ts-194','dormant','#30:'+RUN), 'wrong lease')
    a,b,t = [dt.datetime.fromisoformat(x) for x in (l['claimed_at'], l['expires_at'], g['verified_at'])]
    anchor = g['boot_s']
    age = time.clock_gettime(time.CLOCK_BOOTTIME) - anchor
    need(0 <= age < 30 and b-a == dt.timedelta(minutes=40) and a <= t and (b-t).total_seconds()-age > 450, 'stale handoff')
    def check():
        need(BOOT.read_text().strip() == g['boot_id'] and 0 <= time.clock_gettime(time.CLOCK_BOOTTIME)-anchor < 295
             and os.environ.get('ASCEND_RT_VISIBLE_DEVICES') == '0' and 'LD_PRELOAD' not in os.environ
             and Path('gate.json').read_bytes() == raw, 'authorization expired')
    check()
    for name,h in PINS.items():
        need(sha((SDK/name).read_bytes()) == h, 'SDK pin '+name)
    info = subprocess.check_output(['npu-smi','info'],timeout=15).decode()
    need('910PremiumA' in info and info.count('No running processes found in NPU') == 8, 'card not idle')
    check()
    return check, g


class Device:
    def __init__(self, stack, report, check):
        self.r, self.stack, self.check = report, stack, check
        self.rt = C.CDLL(str(SDK/'lib64/libascendcl.so'), mode=C.RTLD_GLOBAL)
        self.op = C.CDLL(str(SDK/'lib64/libopapi.so'), mode=C.RTLD_GLOBAL)
        self.stream, self.workspace = P(), P()
        self.workspace_size = 128 << 20
        self.fn = {}
        def reg(lib, name, ret, *args):
            f = getattr(lib, name); f.argtypes = args; f.restype = ret; self.fn[name] = f
        reg(self.rt, 'aclInit', I, C.c_char_p)
        reg(self.rt, 'aclFinalize', I)
        reg(self.rt, 'aclrtGetSocName', C.c_char_p)
        reg(self.rt, 'aclrtGetDeviceCount', I, PTR(U))
        reg(self.rt, 'aclrtSetDevice', I, I)
        reg(self.rt, 'aclrtGetDevice', I, PTR(I))
        reg(self.rt, 'aclrtCreateStream', I, PTR(P))
        reg(self.rt, 'aclrtDestroyStream', I, P)
        reg(self.rt, 'aclrtSynchronizeStream', I, P)
        reg(self.rt, 'aclrtMalloc', I, PTR(P), C.c_size_t, I)
        reg(self.rt, 'aclrtFree', I, P)
        reg(self.rt, 'aclrtMemcpy', I, P, C.c_size_t, P, C.c_size_t, I)
        reg(self.op, 'aclCreateTensor', P, PTR(S), L, I, PTR(S), S, I, PTR(S), L, P)
        reg(self.op, 'aclDestroyTensor', I, P)
        for name, args in [('Mm',(P,P,P,C.c_int8)),('Max',(P,P)),('Min',(P,P))]:
            reg(self.op, 'aclnn'+name+'GetWorkspaceSize', I, *(args+(PTR(L),PTR(P))))
            reg(self.op, 'aclnn'+name, I, P, L, P, P)
        check()
        self.call('aclInit',None); stack.callback(self.close,'aclFinalize')
        count = U(); self.call('aclrtGetDeviceCount',C.byref(count)); report['visible'] = count.value
        need(count.value == 1, 'not isolated')
        self.call('aclrtSetDevice',0)
        dev = I(-1); self.call('aclrtGetDevice',C.byref(dev)); need(dev.value == 0,'card binding')
        report['soc'] = self.fn['aclrtGetSocName']().decode()
        need(report['soc'] == 'Ascend910PremiumA','wrong SoC')
        self.call('aclrtCreateStream', C.byref(self.stream)); stack.callback(self.close,'aclrtDestroyStream',self.stream)
        self.workspace = self.alloc(self.workspace_size)

    def close(self, name, *args):
        code = self.fn[name](*args)
        if code:
            self.r['cleanup_errors'].append([name,code])

    def call(self, name, *args):
        code = self.fn[name](*args)
        if code:
            raise RuntimeError(name + ' status=' + str(code))

    def alloc(self, n):
        p = P(); self.r['alloc_bytes'] += n
        need(self.r['alloc_bytes'] <= 512<<20,'allocation cap')
        self.call('aclrtMalloc', C.byref(p), n, 2); self.stack.callback(self.close, 'aclrtFree',p)
        return p

    def tensor(self, shape, dtype, ptr):
        dims = (S*len(shape))(*shape); strides = (S*len(shape))(*((shape[1],1) if shape else ()))
        h = self.fn['aclCreateTensor'](dims,len(shape),dtype,strides,0,2,dims,len(shape),ptr)
        need(h,'null tensor'); self.stack.callback(self.close,'aclDestroyTensor',h)
        return h

    def copy(self, buf, x, host_to_device):
        n = x.nbytes; need(x.flags.c_contiguous,'unaligned copy')
        a,b = (buf,x.ctypes.data) if host_to_device else (x.ctypes.data,buf)
        self.call('aclrtMemcpy',a,n,b,n,1 if host_to_device else 2)
        self.r['h2d' if host_to_device else 'd2h'] += n

    def execute(self, name, *args):
        space = L(); ex = P()
        self.call('aclnn'+name+'GetWorkspaceSize',*args,C.byref(space),C.byref(ex))
        need(ex.value and space.value <= self.workspace_size,'workspace cap or null plan')
        self.r['workspace_max'] = max(space.value,self.r['workspace_max'])
        self.call('aclnn'+name,self.workspace,space,ex,self.stream)
        self.r['submits'][name] += 1

    def fence(self):
        self.call('aclrtSynchronizeStream',self.stream); self.r['fences'] += 1


def fixture(np, n, mag):
    x = np.zeros((n,D),dtype=np.float16)
    i = np.arange(n); x[i,i%3] = float(mag); x[:,4:124] = 1./32
    x[(i//3)%2==1] *= -1
    return x


def measure(np, dev, r):
    r['phase'] = 'wide_witness'
    # Range and precision witnesses are stand-alone matmuls, never attention inputs.
    a,b = np.zeros((16,D),np.float16), np.zeros((D,16),np.float16)
    a[:8] = 100; b[:,:8] = 10; a[8:,0] = b[0,8:] = 1; a[8:,1] = b[1,8:] = 2**-6
    out = np.empty((16,16),np.float32)
    pa,pb,po = [dev.alloc(x.nbytes) for x in (a,b,out)]
    dev.copy(pa,a,True); dev.copy(pb,b,True)
    x,y,z = [dev.tensor(arr.shape,t,p) for arr,t,p in ((a,1,pa),(b,1,pb),(out,0,po))]
    dev.check(); t = now(); dev.execute('Mm',x,y,z,0); dev.fence(); r['cold_sync_s'] = now()-t
    dev.copy(po,out,False)
    r['witness'] = [float(out[0,0]),float(out[8,8])]
    need((out[:8,:8]==128000).all() and (out[8:,8:]==1.+2**-12).all() and
         (out[:8,8:]==101.5625).all() and (out[8:,:8]==10.15625).all(),'wide witness failed')
    r['phase'] = 'fixture'
    r['proof'] = proof()
    q = fixture(np,N,Q); k = fixture(np,N,K); k[LIVE:] = 65504
    kt = np.ascontiguousarray(k[:LIVE].T)
    r['input_sha256'] = [sha(v.tobytes()) for v in (q,kt)]
    need(r['input_sha256'] == ['2f48b4ec86b2d02a6af628782b9ea162ad0a96c997034440e4706f6f1dafacf7',
                              '4b77591abfa1598244981aa93d2f61d04026687fe5ee33b80f1aef4fbf1f079f'], 'fixture bytes')
    pq,pk = dev.alloc(q.nbytes), dev.alloc(kt.nbytes)
    dev.copy(pq,q,True); dev.copy(pk,kt,True)
    k_handle = dev.tensor(kt.shape,1,pk)
    score = dev.alloc(TILE*LIVE*4); hi,lo = dev.alloc(64),dev.alloc(64)
    mx = dev.tensor((),0,hi); mn = dev.tensor((),0,lo)
    blocks = []
    for i in range(0,N,TILE):
        n = min(N-i,TILE)
        blocks.append((n,dev.tensor((n,D),1,P(pq.value+2*i*D)),dev.tensor((n,LIVE),0,score)))
    buf = np.empty((TILE,LIVE),np.float32); high = np.empty(1,np.float32); low = np.empty(1,np.float32)
    signatures = []
    for tag in ('warm_A','warm_B','A1','A2','B1','B2','R1','R2'):
        dev.check(); r['phase'] = tag
        reduced = tag[0]=='B' or tag=='warm_B'
        extrema = []; count = r['d2h']; begin = now()
        for n,query,scores in blocks:
            dev.execute('Mm',query,k_handle,scores,0)
            if reduced:
                dev.execute('Max',scores,mx); dev.execute('Min',scores,mn); dev.fence()
                dev.copy(hi,high,False); dev.copy(lo,low,False)
                pair = float(low[0]),float(high[0])
            else:
                dev.fence(); arr = buf[:n]; dev.copy(score,arr,False)
                pair = float(arr.min()),float(arr.max())
            extrema.append(pair)
        elapsed = now()-begin
        r['legs'][tag] = dict(wall_s=elapsed,d2h_bytes=r['d2h']-count,tiles=len(blocks),
                              min=min(v[0] for v in extrema),max=max(v[1] for v in extrema),
                              extrema_sha256=sha(json.dumps(extrema).encode()))
        need(r['d2h']-count == (8*len(blocks) if reduced else MATRIX_BYTES), 'copy accounting')
        need(all(pair == (-EXPECTED,EXPECTED) for pair in extrema),'extremum drift')
        signatures.append(extrema)
    need(all(s == signatures[0] for s in signatures),'restore mismatch')
    need(r['submits'] == {'Mm':105,'Max':39,'Min':39},'submit counts')
    r['median_s'] = {k:statistics.median([r['legs'][k+i]['wall_s'] for i in '12']) for k in 'ABR'}
    r['pairs_per_pass'] = N*LIVE; r['phase'] = 'measured'


def main():
    check, g = guard()
    r = dict(run_id=RUN,host='ts-194',card=0,scope='synthetic one head, QK extrema only, no H3 model',
             source=g['source'],start_comment=g['comment'],gate_sha256=sha(Path('gate.json').read_bytes()),
             completed=False,full_clip=False,model_loaded=False,int8_launches=0,collectives=0,
             production_admitted=False,cuda_compared=False,phase='packages',submits=dict(Mm=0,Max=0,Min=0),
             h2d=0,d2h=0,workspace_max=0,fences=0,alloc_bytes=0,legs={},cleanup_errors=[],
             shape=[N,D,LIVE],sdk_pins=PINS,device_count_expected=1,python=sys.version.split()[0])
    start = now()
    try:
        import numpy as np
        r['numpy'] = np.__version__
        need(np.__version__=='1.21.6','numpy pin')
        r['phase'] = 'runtime'
        with ExitStack() as stack:
            dev = Device(stack,r,check); r['setup_s'] = now()-start
            measure(np,dev,r); check()
        need(not r['cleanup_errors'],'cleanup error')
        r['completed'] = True
    except Exception as exc:
        r.update(error_type=type(exc).__name__,error=str(exc)[:240])
    r['wall_s'] = now()-start
    with open('receipt.json','x') as f:
        json.dump(r,f,sort_keys=True,allow_nan=False,indent=2); f.write('\n')
    return 0 if r['completed'] else 1


if __name__ == '__main__':
    sys.exit(main())
