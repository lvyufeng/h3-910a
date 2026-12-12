"""P194D: full-shape, single-card synthetic output checks only. Never FA/model.

Each slab contains seven complete heads, including the two padded queries.
A and R: IsFinite(Half) -> All. B: reinterpret Half as int16, then FP32
Cast -> Adds(512.5) -> Abs -> Min and Max. Nothing consumes an unchecked word.
"""
from contextlib import ExitStack
import ctypes as C
from datetime import datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
from statistics import median
import subprocess
import sys
import time

RUN = 'p194d20261213'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
SOURCES = {'p194a_qk.py':'651ce8ab60467fe2bf17aa40f215d2d32e6a12f4762a49c1a0b8248959119a4d'}
FIXTURES = '6107345ad0fbdf5c2276f60857190a4877c82db1b22f40791c1d657fedb197e6'
PY = '/usr/local/python/python375/bin/python3'
BOOT = Path('/proc/sys/kernel/random/boot_id')
H, N, D, GROUP = 56, 12992, 128, 7
COUNT = H//GROUP
SIZE = N*D*GROUP
# One deliberately bad raw word at a time. Include both signs, NaN types,
# slab starts/ends and the penultimate and final rows of the last head.
PATCHES = ((0,0x7c00),(SIZE+1,0xfc00),(3*SIZE-1,0x7c01),
           (3*SIZE+64*D+1,0xfc01),(4*SIZE+SIZE//2,0x7e00),
           (6*SIZE-2,0xfe00),(7*SIZE-2*D,0x7fff),(8*SIZE-1,0xffff))
TAGS = ['warm_'+a for a in 'ABR']+[a+str(i) for a in 'ABR' for i in range(7)]
now = time.monotonic


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(buf):
    return sha256(buf).hexdigest()


def admission():
    need(Path.cwd()==ROOT==Path(__file__).resolve().parent and ROOT.stat().st_uid==os.geteuid()
         and ROOT.stat().st_mode & 0o777 == 0o700 and socket.gethostname()=='ascend194', 'scope')
    need(sys.executable==PY and sys.byteorder=='little' and digest(Path(PY).read_bytes())==
         'ae085525539e6bd49ffa0be9bb670091f3ae8ccd21549ec6f129ad28a4aab95c', 'runtime')
    raw=Path('gate.json').read_bytes()
    g=json.loads(raw)
    files=dict(SOURCES, **{'p194d_probe.py':digest(Path(__file__).read_bytes())})
    need(g['run_id']==RUN and g['sources']==files and g['project_ok'] is True and g['fixtures']==FIXTURES
         and len(g['comment'])==10 and g['comment'].isdigit() and Path('started').read_text()==RUN,'gate')
    for name,pin in files.items():
        f=ROOT/name
        need(f.resolve()==f and f.stat().st_mode & 0o777 == 0o600 and digest(f.read_bytes())==pin,'source: '+name)
    rec=g['lease']
    a,b,s=[datetime.fromisoformat(x) for x in (rec['claimed_at'],rec['expires_at'],g['verified_at'])]
    need((rec['host'],rec['pool'],rec['note'])==('ts-194','dormant','#30:'+RUN) and b-a==timedelta(minutes=40)
         and a<=s<b-timedelta(seconds=490) and all(t.utcoffset()==timedelta(0) for t in (a,b,s)), 'lease')
    def check():
        age=time.clock_gettime(time.CLOCK_BOOTTIME)-g['boot_s']
        need(BOOT.read_text().strip()==g['boot_id'] and 0<=age<295 and 'LD_PRELOAD' not in os.environ
             and os.environ.get('ASCEND_RT_VISIBLE_DEVICES')=='0' and Path('gate.json').read_bytes()==raw,
             'expired or changed scope')
    check()
    info=subprocess.check_output(['npu-smi','info'],timeout=12).decode()
    need(info.count('910PremiumA')==8 and info.count('No running processes found in NPU')==8,'occupied')
    need(time.clock_gettime(time.CLOCK_BOOTTIME)-g['boot_s']<30,'stale controller handoff')
    return check,g,digest(raw)


def bind(dev,base):
    P,I,L,S=base.P,base.I,base.L,base.S
    def reg(name,ret,*args):
        fn=getattr(dev.op,name);fn.restype=ret;fn.argtypes=args;dev.fn[name]=fn
    reg('aclCreateIntArray',P,C.POINTER(S),L)
    reg('aclDestroyIntArray',I,P)
    reg('aclCreateScalar',P,P,I)
    reg('aclDestroyScalar',I,P)
    for name,signature in (('Cast',(P,I,P)),('Adds',(P,P,P,P)),('Abs',(P,P)),
                           ('IsFinite',(P,P)),('All',(P,P,C.c_bool,P))):
        reg('aclnn'+name+'GetWorkspaceSize',I,*signature,C.POINTER(L),C.POINTER(P))
        reg('aclnn'+name,I,P,L,P,P)
    dims=dev.fn['aclCreateIntArray']((S*2)(0,1),2)
    need(dims,'axes');dev.stack.callback(dev.close,'aclDestroyIntArray',dims)
    scalars=[]
    for v in (512.5,1.):
        host=C.c_float(v)
        h=dev.fn['aclCreateScalar'](C.byref(host),0)
        need(h,'scalar');dev.stack.callback(dev.close,'aclDestroyScalar',h)
        scalars.append((host,h))
    return dims,scalars


def decision(arm,values):
    need(arm in ('A','B','R') and len(values)==COUNT,'coverage')
    if arm=='B':
        need(all(len(pair)==2 and 0.5<=pair[0]<=pair[1]<=33279.5 and
                 all(v%1==.5 for v in pair) for pair in values),'bad signed extrema')
        return all(512.5<=lo and hi<=32255.5 for lo,hi in values)
    need(all(type(v) is int and v in (0,1) for v in values),'invalid BOOL')
    return all(values)


def finite(np,i):
    # Slab 0 has every finite code. Each other slab has distinct min/max.
    r=np.arange(i,31744-i,dtype='<u2')
    return np.resize(np.concatenate((r,r+np.uint16(32768))),SIZE)


def run(np,dev,base,r):
    need(COUNT*SIZE==H*N*D==93126656 and SIZE%128==0,'geometry')
    dims,scalars=bind(dev,base)
    bank=dev.alloc(2*SIZE*COUNT)
    flags=dev.alloc(SIZE)
    x,y=dev.alloc(4*SIZE),dev.alloc(4*SIZE)
    # Each result starts on a separate 32-byte boundary. Read back all
    # results in one contiguous transfer, including the unused padding.
    output=dev.alloc(64*COUNT)
    def at(ptr,offset):return C.c_void_p(ptr.value+offset)
    def buffers(words,ptr):
        shape=(words//D,D)
        return (dev.tensor(shape,1,ptr),dev.tensor(shape,6,ptr),dev.tensor(shape,12,flags),
                dev.tensor(shape,0,x),dev.tensor(shape,0,y))
    def magnitude(s):
        _,signed,_,u,v=s
        dev.execute('Cast',signed,0,u)
        dev.execute('Adds',u,scalars[0][1],scalars[1][1],v)
        dev.execute('Abs',v,u)
    def readback(ptr,n,dtype):
        z=np.empty(n,dtype=dtype);dev.copy(ptr,z,False);return z
    r['phase']='codes'
    words=np.arange(65536,dtype='<u2')
    dev.copy(bank,words,True)
    tiny=buffers(65536,bank)
    start=now();magnitude(tiny);dev.fence();r['first_transform_s']=now()-start
    mag=readback(x,len(words),'<f4')
    ref=np.abs(words.view('<i2').astype(np.float64)+512.5)
    oracle=(words & 0x7c00)!=0x7c00
    now_ok=(mag>=512.5)&(mag<=32255.5)
    need(np.array_equal(mag,ref) and np.array_equal(now_ok,oracle),'B exhaustive mismatch')
    r['codes']=dict(input=digest(words),mag=digest(mag),finite=int(now_ok.sum()),
                    refused=int((~now_ok).sum()),candidate_differences=int(np.count_nonzero(now_ok!=oracle)))
    start=now();dev.execute('IsFinite',tiny[0],tiny[2]);dev.fence();r['first_native_s']=now()-start
    mask=readback(flags,len(words),'u1')
    need(bool((mask<=1).all()),'unrecognized native boolean')
    r['codes'].update(native_mask=digest(mask),native_differences=int(np.count_nonzero(mask!=oracle)))
    need(np.array_equal(readback(bank,len(words),'<u2'),words),'exhaustive input mutation')
    dev.check();r['phase']='populate'
    slabs=[];outs=[];pins=[];gold=[];original=[]
    for i,(offset,_) in enumerate(PATCHES):
        loc=at(bank,2*i*SIZE);data=finite(np,i)
        need(offset//SIZE==i and len(data)==SIZE,'fixture extent')
        original.append(int(data[offset%SIZE]));pins.append(digest(data))
        dev.copy(loc,data,True)
        need(np.array_equal(readback(loc,SIZE,'<u2'),data),'initial upload')
        gold.append([512.5+i,32255.5-i]);slabs.append(buffers(SIZE,loc))
        outs.append((dev.tensor((),12,at(output,64*i)),dev.tensor((),0,at(output,64*i)),
                     dev.tensor((),0,at(output,64*i+32))))
        del data
    r.update(slabs=pins,original=original,patches=list(PATCHES))
    need(digest(json.dumps([pins,original,PATCHES],separators=(',',':')).encode())==FIXTURES,'input drift')
    # Clear scalar slots to an impossible pattern before every pass, outside
    # its clock. A stale value must not qualify an overwritten result.
    sentinel=np.full(64*COUNT,0xff,dtype='u1');host=np.empty_like(sentinel)
    def one(tag,bad=None):
        dev.check();arm=tag.split('_')[-1][0]
        dev.copy(output,sentinel,True);dev.fence()
        t0=now()
        for i,(src,(ok,lo,hi)) in enumerate(zip(slabs,outs)):
            if arm=='B':
                magnitude(src)
                dev.execute('Min',src[3],lo);dev.execute('Max',src[3],hi)
            else:
                dev.execute('IsFinite',src[0],src[2]);dev.execute('All',src[2],dims,False,ok)
        dev.fence();dev.copy(output,host,False)
        vals=(host.view('<f4').reshape(COUNT,16)[:,::8].tolist() if arm=='B' else host[::64].tolist())
        ok=decision(arm,vals);dt=now()-t0
        item=dict(tag=tag,arm=arm,values=vals,passed=ok,wall_s=dt,bad=bad)
        r['legs'].append(item)
        if arm=='B':
            want=[list(p) for p in gold]
            if bad is not None:
                w=PATCHES[bad][1];v=abs((w if w<32768 else w-65536)+512.5)
                want[bad]=[min(v,want[bad][0]),max(v,want[bad][1])]
            need(vals==want and ok==(bad is None),'candidate wrong decision or reduction')
        elif vals!=[int(i!=bad) for i in range(COUNT)]:
            r['native_misses'].append([tag,bad])
        dev.check()
    def patch(offset,word):
        ptr=at(bank,2*offset);z=np.array([word],dtype='<u2');dev.copy(ptr,z,True)
        need(int(readback(ptr,1,'<u2')[0])==word,'physical patch')
    for i,(offset,w) in enumerate(PATCHES):
        r['phase']='reject_%d'%i;patch(offset,w)
        for a in 'ABR':one(a,i)
        patch(offset,original[i])
    r['phase']='restore_finite'
    for i,pin in enumerate(pins):
        need(digest(readback(at(bank,2*i*SIZE),SIZE,'<u2'))==pin,'not restored')
    r['phase']='benchmark'
    for tag in TAGS:one(tag)
    r['after']=[digest(readback(at(bank,2*i*SIZE),SIZE,'<u2')) for i in range(COUNT)]
    need(r['after']==pins,'postclock input drift')
    r['qualified']=not r['native_misses'] and not r['codes']['native_differences']
    if r['qualified']:
        r['median_s']={a:median([x['wall_s'] for x in r['legs'][-21:] if x['arm']==a]) for a in 'ABR'}


def main():
    check,g,gate=admission()
    import p194a_qk as base
    r=dict(run_id=RUN,host='ts-194',card=0,gate_sha256=gate,comment=g['comment'],fixtures=FIXTURES,
           sources=g['sources'],sdk_pins=base.PINS,completed=False,phase='sdk',legs=[],native_misses=[],
           cleanup_errors=[],alloc_bytes=0,workspace_max=0,h2d=0,d2h=0,fences=0,
           submits=dict.fromkeys(('IsFinite','All','Cast','Adds','Abs','Max','Min'),0),
           model_loaded=False,int8_launches=0,fa_calls=0,collectives=0,cuda_compared=False,
           production_admitted=False,completed_clips=0)
    start=now()
    try:
        for name,h in base.PINS.items():need(digest((base.SDK/name).read_bytes())==h,'SDK drift')
        import numpy as np
        need(np.__version__=='1.21.6','wrong NumPy')
        with ExitStack() as stack:
            dev=base.Device(stack,r,check);r['setup_s']=now()-start
            run(np,dev,base,r);check()
        need(not r['cleanup_errors'],'cleanup error')
        r.update(completed=True,phase='measured' if r['qualified'] else 'native_disagreement')
    except Exception as exc:
        r.update(error_type=type(exc).__name__,error=str(exc)[:280])
    r['wall_s']=now()-start
    with open('receipt.json','x') as f:
        json.dump(r,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return int(not r['completed'])


if __name__=='__main__':
    sys.exit(main())
