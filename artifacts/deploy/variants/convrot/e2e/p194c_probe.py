"""One private Ascend910PremiumA synthetic diagnostic: DMA and QK range proofs.

Nothing is a projection, FA invocation, model, activation, or service timing.
"""
from contextlib import ExitStack
import ctypes as C
from datetime import datetime, timedelta
from hashlib import sha256, shake_256
import json
import os
from pathlib import Path
import socket
from statistics import median
import struct
import subprocess
import sys
import time

RUN = 'p194c20261213'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
PY = '/usr/local/python/python375/bin/python3'
BOOT = Path('/proc/sys/kernel/random/boot_id')
FIXTURES = 'f654fedd682bc89f8f8140185a9662bf719fd590f29e93943770dafbc6bfcae8'
SOURCES = {
    'p194a_qk.py': '651ce8ab60467fe2bf17aa40f215d2d32e6a12f4762a49c1a0b8248959119a4d',
    'p194b_bounds.py': '653e732daa8d1d4a1cc78ad4ee107148132fab85b222f08f66f59184524539aa',
    'c124_abs_envelope.py': 'aff8fed7bf61ca47ec2ee2d9d68c602d81068c68ce9434b8834fd136870bdd3b',
    'p194c_groups.py': '6159e71f818448ee2a15d267c55cf754a3881f53afb76cf341ca1326d8ca3de2',
    'p194c_direct.py': 'c660674428a07b81ebb126b354a53c6c2597c9e1100a2401c8f2af2707ead4cc',
}
SIZES = tuple(n*k for n,k in ((21504,5376),(5376,7168),(28672,5376),(5376,14336)))
CASES = ('split','transpose','cross','span','mixed','safe_last','poison','margin_last','over_last','cancel_last')
now = time.monotonic


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(buf):
    return sha256(buf).hexdigest()


def admission():
    need(Path.cwd()==ROOT==Path(__file__).resolve().parent and ROOT.stat().st_uid==os.geteuid()
         and ROOT.stat().st_mode & 0o777 == 0o700 and socket.gethostname()=='ascend194', 'scope')
    need(sys.executable==PY and digest(Path(PY).read_bytes())=='ae085525539e6bd49ffa0be9bb670091f3ae8ccd21549ec6f129ad28a4aab95c','runtime')
    raw=Path('gate.json').read_bytes()
    g=json.loads(raw)
    files=dict(SOURCES, **{'p194c_probe.py':digest(Path(__file__).read_bytes())})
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
    need(info.count('910PremiumA')==8 and info.count('No running processes found in NPU')==8,'wrong/occupied host')
    need(time.clock_gettime(time.CLOCK_BOOTTIME)-g['boot_s']<30,'stale controller handoff')
    return check,g,digest(raw)


def synthetic_bytes(kind, size):
    need(size==SIZES[kind] and size%65536==0, 'fixture size')
    block=shake_256(('p194c-fixture:%d' % kind).encode()).digest(65528)
    return b''.join(struct.pack('<II',kind,i)+block for i in range(size//65536))


def inputs(np,base,prior,name):
    if name not in ('span','mixed'):
        return prior.inputs(np,base,name)
    x,y=prior.inputs(np,base,'cross')
    period={'span':812,'mixed':16}[name]
    return x[(np.arange(base.N)//period)%2].copy(),y


def codes(x,y,live):
    return [digest(z.tobytes()) for z in (x,y[:live].T,y[live:])]


def med(samples):
    return {k:median([s['wall_s'] for s in samples if s['arm']==k]) for k in 'ABR'}


def dma(np,dev,report,direct,blobs,pins):
    """Same synchronous ACL call and stream fences, varying only the source path."""
    slot=dev.alloc(max(SIZES))
    checkbuf=np.empty(max(SIZES),dtype=np.uint8)
    count=report['dma']=dict(before=pins,sizes=list(SIZES),verified={},checked_bytes=0,h2d_count=0,
                             temp_bytes=0,direct_bytes=0,samples=[])
    def one(payload,arm):
        n=len(payload)
        if arm=='B':
            direct.copy_immutable(dev.fn['aclrtMemcpy'],slot.value,n,payload)
        else:
            scratch=bytearray(payload)
            src=C.addressof(C.c_uint8.from_buffer(scratch))
            dev.call('aclrtMemcpy',slot,n,src,n,1)
        dev.fence()
    def run(arm,verify):
        dev.check()
        report['phase']='qualification_'+arm if verify else 'copy_'+arm
        ticks=[]
        start=now()
        for i,payload in enumerate(blobs):
            before=now()
            one(payload,arm)
            ticks.append(now()-before)
            n=len(payload)
            report['h2d']+=n
            count['h2d_count']+=1
            count['direct_bytes' if arm=='B' else 'temp_bytes']+=n
            if verify:
                view=checkbuf[:n]
                dev.copy(slot,view,False)
                h=digest(view)
                need(h==pins[i] and view.data==memoryview(payload),'device bytes differ')
                count['verified'].setdefault(arm,[]).append(h)
                count['checked_bytes']+=n
        if not verify:
            count['samples'].append(dict(arm=arm,bytes=sum(SIZES),temp_bytes=0 if arm=='B' else sum(SIZES),
                                         parts_s=ticks,wall_s=now()-start))
        dev.check()
    # Read back each of all four independent full extents on all three paths
    # before recording timing. SHA and byte comparisons are not in hot timing.
    start=now()
    for arm in 'ABR':
        run(arm,True)
    count['qualification_s']=now()-start
    for arm in 'ABR':
        for _ in range(7):
            run(arm,False)
    count['after']=[digest(x) for x in blobs]
    need(count['after']==pins and count['checked_bytes']==3*sum(SIZES),'copy drift')
    count['median_s']=med(count['samples'])


def panel_view(dev,base,ptr,shape):
    # Dense 3D view of the same query bytes used by the two full controls.
    m,n,d=shape
    need(m*n==base.N and d==base.D, 'group extent')
    dims=(base.S*3)(m,n,d)
    strides=(base.S*3)(n*d,d,1)
    h=dev.fn['aclCreateTensor'](dims,3,1,strides,0,2,dims,3,ptr)
    need(h,'3D tensor')
    dev.stack.callback(dev.close,'aclDestroyTensor',h)
    return h


def ranges(np,dev,base,prior,alg,report,ids):
    n,d,l=base.N,base.D,base.LIVE
    axis0,axis1,repq,repk=prior.bind(dev,base)
    def alloc(h,w,dtype=1):
        ptr=dev.alloc(h*w*(2 if dtype==1 else 4))
        return ptr,dev.tensor((h,w),dtype,ptr)
    pq,q=alloc(n,d); pk,kt=alloc(d,l)
    pa,a=alloc(n,d); _,bt=alloc(d,l)
    _,cq=alloc(1,d); _,ck=alloc(d,1)
    _,rq=alloc(16,d); _,rk=alloc(d,16)
    _,boundq=alloc(n,16,0); _,boundk=alloc(16,l,0)
    po=dev.alloc(base.TILE*l*4); ps=dev.alloc(64); maximum=dev.tensor((),0,ps)
    scalar=np.empty(1,np.float32)
    slabs={(i,j):(dev.tensor((j-i,d),1,C.c_void_p(pa.value+2*i*d)),dev.tensor((j-i,l),0,po))
           for i,j in alg.env.TILES}
    views={}
    for mode in ('stripe','span'):
        shape,axis=alg.grouping(mode)
        views[mode]=panel_view(dev,base,pa,shape),(axis0,axis1)[axis]
    def largest(x,y,z):
        dev.execute('Mm',x,y,z,0); dev.execute('Max',z,maximum)
        dev.fence(); dev.copy(ps,scalar,False)
        return float(scalar[0])
    def full(i,j):
        qa,out=slabs[i,j]
        return largest(qa,bt,out)
    def one(side):
        if side=='q':
            dev.execute('Amax',bt,axis1,True,ck); dev.execute('Repeat',ck,repk,rk)
            return largest(a,rk,boundq)
        if side=='k':
            dev.execute('Amax',a,axis0,True,cq); dev.execute('Repeat',cq,repq,rq)
        else:
            view,axis=views[side]
            dev.execute('Amax',view,axis,False,rq)
        return largest(rq,bt,boundk)
    for name,expected in zip(CASES,ids):
        dev.check(); report['phase']=name
        x,y=inputs(np,base,prior,name)
        yt=np.ascontiguousarray(y[:l].T)
        need(codes(x,y,l)==expected and np.isfinite(x).all() and np.isfinite(y).all(),'input drift')
        qm,km=float(np.abs(x).max()),float(np.abs(yt).max())
        case=report['cases'][name]=dict(sha256=expected,qmax=qm,kmax=km,legs=[])
        dev.copy(pq,x,True); dev.copy(pk,yt,True)
        bench=name in CASES[:1]+CASES[2:5]
        tags=['warm_A','warm_B']+[k+str(i) for k in 'ABR' for i in range(5)] if bench else list('ABR')
        for tag in tags:
            dev.check(); arm=tag.split('_')[-1][0]
            report['leg']=tag
            reads=report['d2h']; mm=report['submits']['Mm']
            start=now()
            dev.execute('Abs',q,a); dev.execute('Abs',kt,bt)
            result=(alg.refine if arm=='B' else alg.env.refine)(qm,km,one,full,dev.check)
            wall=now()-start
            vals=[v[1] for v in result['reductions']]
            entry=dict(tag=tag,arm=arm,wall_s=wall,values=vals,method=result['method'],passed=result['passed'],
                       upper=result['upper'],read_bytes=report['d2h']-reads,mm=report['submits']['Mm']-mm)
            case['legs'].append(entry)
            need(entry['mm']==len(vals) and entry['read_bytes']==4*len(vals) and
                 result['passed'] is (name not in prior.NEGATIVES),'reduction count or decision')
            expect={'span':'span','mixed':'pairs','cross':'stripe','transpose':'stripe'}
            if arm=='B':
                method=expect.get(name,prior.ROUTE.get(name))
            else:
                method=prior.ROUTE.get(name,'pairs')
            m=prior.MAG.get(name,12800.)
            need(result['method']==method and vals[-1]==m, 'unexpected route or extremum')
        if bench:
            case['median_s']=med(case['legs'][2:])


def main():
    check,g,gate=admission()
    import p194a_qk as base
    import p194b_bounds as prior
    import p194c_direct as direct
    import p194c_groups as alg
    r=dict(run_id=RUN,scope='synthetic immutable H2D + single-head diagnostic only',host='ts-194',card=0,
           model_loaded=False,fa_calls=0,int8_launches=0,collectives=0,completed_clips=0,production_admitted=False,
           cuda_compared=False,completed=False,phase='init',sources=g['sources'],fixtures=g['fixtures'],
           gate_sha256=gate,comment=g['comment'],submits=dict.fromkeys(('Mm','Max','Min','Abs','Amax','Repeat'),0),
           cleanup_errors=[],alloc_bytes=0,workspace_max=0,h2d=0,d2h=0,fences=0,cases={},sdk_pins=base.PINS)
    start=now()
    try:
        for name,h in base.PINS.items():need(digest((base.SDK/name).read_bytes())==h,'SDK drift')
        import numpy as np
        need(np.__version__=='1.21.6' and sys.implementation.name=='cpython', 'runtime drift')
        blobs=[synthetic_bytes(i,n) for i,n in enumerate(SIZES)]
        pins=[digest(b) for b in blobs]
        ids=[codes(*inputs(np,base,prior,name),base.LIVE) for name in CASES]
        need(digest(json.dumps([pins,ids],separators=(',',':')).encode())==FIXTURES,'synthetic input digest')
        check()
        with ExitStack() as stack:
            dev=base.Device(stack,r,check);r['setup_s']=now()-start
            r['phase']='wide_witness';prior.witness(np,dev,r)
            r['phase']='dma';dma(np,dev,r,direct,blobs,pins);del blobs
            r['phase']='groups';ranges(np,dev,base,prior,alg,r,ids);check()
        need(not r['cleanup_errors'], 'cleanup error')
        r.update(completed=True,phase='measured')
    except Exception as e:
        r.update(error_type=type(e).__name__,error=str(e)[:256])
    r['wall_s']=now()-start
    with open('receipt.json','x') as f:
        json.dump(r,f,sort_keys=True,separators=(',',':'),allow_nan=False); f.write('\n')
    return int(not r['completed'])


if __name__=='__main__':
    sys.exit(main())
