"""P194B. Synthetic one-head stress cases only. No FA or model outputs."""
from contextlib import ExitStack
import ctypes as C
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import socket
from statistics import median
import subprocess
import sys
import time

RUN = 'p194b20261212'
ROOT = Path('/home/h3-convrot-i8-' + RUN)
BOOT = Path('/proc/sys/kernel/random/boot_id')
PY = '/usr/local/python/python375/bin/python3'
SOURCES = {'p194a_qk.py':'651ce8ab60467fe2bf17aa40f215d2d32e6a12f4762a49c1a0b8248959119a4d',
           'c124_abs_envelope.py':'aff8fed7bf61ca47ec2ee2d9d68c602d81068c68ce9434b8834fd136870bdd3b'}
CASES = ('split', 'transpose', 'cross', 'safe_last', 'margin_last', 'over_last', 'cancel_last', 'poison')
# Analytic |Q| |K|^T slab maximum: all but the first three have one live pair.
MAG = dict(split=7443.7421875, transpose=7443.7421875, cross=12800., safe_last=16376.,
           margin_last=16383.5, over_last=16512., cancel_last=38400., poison=16376.)
ROUTE = dict(split='q',transpose='k',cross='pairs',safe_last='q',margin_last='pairs',
             over_last='pairs',cancel_last='pairs',poison='q')
NEGATIVES = ('over_last','margin_last','cancel_last')


def need(cond,msg):
    if not cond:
        raise ValueError(msg)


def digest(data):
    return sha256(data).hexdigest()


def admission():
    need(Path.cwd()==ROOT==Path(__file__).resolve().parent and socket.gethostname()=='ascend194'
         and ROOT.stat().st_uid==os.geteuid() and ROOT.stat().st_mode & 0o777 == 0o700, 'scope')
    need(sys.executable==PY and digest(Path(PY).read_bytes())=='ae085525539e6bd49ffa0be9bb670091f3ae8ccd21549ec6f129ad28a4aab95c','runtime')
    raw = Path('gate.json').read_bytes(); g = json.loads(raw)
    files = dict(SOURCES, **{'p194b_bounds.py':digest(Path(__file__).read_bytes())})
    need(g['sources']==files and g['project_ok'] is True and g['run_id']==RUN and
         g['comment'].isdigit() and len(g['comment'])==10 and Path('started').read_text()==RUN, 'binding')
    for name,h in files.items():
        p = ROOT/name
        need(p.resolve()==p and p.stat().st_mode & 0o777 == 0o600 and digest(p.read_bytes())==h, 'source: '+name)
    rec=g['lease']; start,end,stamp=[datetime.fromisoformat(v) for v in (rec['claimed_at'],rec['expires_at'],g['verified_at'])]
    need((rec['host'],rec['note'],rec['pool'])==('ts-194','#30:'+RUN,'dormant') and
         end-start==timedelta(minutes=40) and start<=stamp<end-timedelta(seconds=490) and
         all(x.utcoffset()==timedelta(0) for x in (start,end,stamp)), 'lease')
    def check():
        elapsed = time.clock_gettime(time.CLOCK_BOOTTIME)-g['boot_s']
        need(BOOT.read_text().strip()==g['boot_id'] and 0<=elapsed<295 and
             os.environ.get('ASCEND_RT_VISIBLE_DEVICES')=='0' and 'LD_PRELOAD' not in os.environ and
             Path('gate.json').read_bytes()==raw, 'expired or changed handoff')
    check()
    info=subprocess.check_output(['npu-smi','info'],timeout=12).decode()
    need(info.count('910PremiumA')==8 and info.count('No running processes found in NPU')==8,'wrong/occupied host')
    need(time.clock_gettime(time.CLOCK_BOOTTIME)-g['boot_s']<30,'old handoff')
    return check, g, digest(raw)


def inputs(np,base,name):
    n,d=base.N,base.D
    if name in ('split','transpose'):
        q=base.fixture(np,n,base.Q); k=base.fixture(np,n,base.K)
        if name=='transpose':
            q[:,:3]=float(base.Q)
            q[(np.arange(n)//3)%2==1,:3]*=-1
    else:
        q=np.zeros((n,d),np.float16); k=np.zeros_like(q)
        if name=='cross':
            q[::2,:2]=32; q[1::2,2:4]=-32
            k[::2,:4:2]=400; k[1::2,1:4:2]=-400
        elif name=='cancel_last':
            q[-1,:2]=192; k[base.LIVE-1,:2]=[100,-100]
        elif name=='over_last':
            q[-1,0]=128; k[base.LIVE-1,0]=129
        else:
            q[-1,0]=127.9375; k[base.LIVE-1,0]=128
            if name=='margin_last':
                q[-1,1]=7.5; k[base.LIVE-1,1]=1
    k[base.LIVE:]=65504 if name=='poison' else 0
    return q,k


def bind(dev, base):
    P,I,L,S=base.P,base.I,base.L,base.S
    def reg(name,ret,*args):
        fn=getattr(dev.op,name); fn.restype=ret; fn.argtypes=args; dev.fn[name]=fn
    reg('aclCreateIntArray',P,C.POINTER(S),L)
    reg('aclDestroyIntArray',I,P)
    for op,sig in [('Abs',(P,P)),('Amax',(P,P,C.c_bool,P)),('Repeat',(P,P,P))]:
        reg('aclnn'+op+'GetWorkspaceSize',I,*(sig+(C.POINTER(L),C.POINTER(P))))
        reg('aclnn'+op,I,P,L,P,P)
    def ints(*values):
        obj=dev.fn['aclCreateIntArray']((S*len(values))(*values),len(values))
        need(obj,'int array'); dev.stack.callback(dev.close,'aclDestroyIntArray',obj)
        return obj
    return ints(0),ints(1),ints(16,1),ints(1,16)


def witness(np,dev,r):
    a=np.zeros((16,128),np.float16); b=np.zeros((128,16),np.float16)
    a[:8]=100; b[:,:8]=10; a[8:,0]=b[0,8:]=1; a[8:,1]=b[1,8:]=2**-6
    z=np.empty((16,16),np.float32)
    pa,pb,pz=[dev.alloc(v.nbytes) for v in (a,b,z)]
    dev.copy(pa,a,True); dev.copy(pb,b,True)
    x,y,o=[dev.tensor(v.shape,t,p) for v,t,p in ((a,1,pa),(b,1,pb),(z,0,pz))]
    t=time.monotonic(); dev.execute('Mm',x,y,o,0); dev.fence(); r['cold_s']=time.monotonic()-t
    dev.copy(pz,z,False)
    need((z[:8,:8]==128000).all() and (z[8:,8:]==1.+2**-12).all() and
         (z[:8,8:]==101.5625).all() and (z[8:,:8]==10.15625).all(),'wide witness')
    r['witness_words']=z.size


def exercise(np, dev, base, alg, r):
    n,d,l,tile = base.N,base.D,base.LIVE,base.TILE
    axis0,axis1,repq,repk=bind(dev,base)
    def alloc(m,h,dtype=1):
        p=dev.alloc(m*h*(2 if dtype==1 else 4))
        return p,dev.tensor((m,h),dtype,p)
    pq,q=alloc(n,d); pk,kt=alloc(d,l); pa,a=alloc(n,d); _,bt=alloc(d,l)
    _,cq=alloc(1,d); _,ck=alloc(d,1); _,rq=alloc(16,d); _,rk=alloc(d,16)
    _,boundq=alloc(n,16,0); _,boundk=alloc(16,l,0)
    po=dev.alloc(tile*l*4); ps=dev.alloc(64); maximum=dev.tensor((),0,ps)
    scalar=np.empty(1,np.float32)
    slabs={}
    for i,j in alg.TILES:
        shape=(j-i,d)
        slabs[i,j]=(dev.tensor(shape,1,C.c_void_p(pa.value+2*i*d)),
                    dev.tensor(shape,1,C.c_void_p(pq.value+2*i*d)),dev.tensor((j-i,l),0,po))
    def largest(x,y,z):
        dev.execute('Mm',x,y,z,0); dev.execute('Max',z,maximum); dev.fence()
        dev.copy(ps,scalar,False)
        return float(scalar[0])
    def full(i,j):
        qa,_,out=slabs[i,j]
        return largest(qa,bt,out)
    def one(side):
        if side=='q':
            dev.execute('Amax',bt,axis1,True,ck); dev.execute('Repeat',ck,repk,rk)
            return largest(a,rk,boundq)
        dev.execute('Amax',a,axis0,True,cq); dev.execute('Repeat',cq,repq,rq)
        return largest(rq,bt,boundk)
    ids=[]
    for name in CASES:
        dev.check(); r['phase']=name
        x,y=inputs(np,base,name); yt=np.ascontiguousarray(y[:l].T)
        # Only diagnostics: on synthetic inputs these Half maxima can also be
        # independently reconstructed from the small registered fixture.
        qmax,kmax=float(np.abs(x).max()),float(np.abs(yt).max())
        case=r['cases'][name]=dict(qmax=qmax,kmax=kmax,legs={},
            sha256=[digest(z.tobytes()) for z in (x,yt,y[l:])])
        ids.append(case['sha256']);dev.copy(pq,x,True);dev.copy(pk,yt,True)
        tags=(['warm_A','warm_B']+[k+str(i) for k in 'ABR' for i in range(5)]
              if name=='split' else ['A','B','R'])
        for tag in tags:
            dev.check();r['leg']=tag; fast='B' in tag
            before=dev.r['d2h']; at=dev.r['submits']['Mm']; begin=time.monotonic()
            dev.execute('Abs',q,a); dev.execute('Abs',kt,bt)
            result=alg.refine(qmax,kmax,one if fast else None,full,dev.check)
            elapsed=time.monotonic()-begin
            route=ROUTE[name] if fast else 'pairs'
            calls=len(result['reductions'])
            need(dev.r['submits']['Mm']-at==calls and dev.r['d2h']-before==4*calls, 'accounting')
            vals=[x[1] for x in result['reductions']]
            row=case['legs'][tag]=dict(wall_s=elapsed,method=result['method'],passed=result['passed'],
                    upper=result['upper'],mm=calls,read_bytes=4*calls,values=vals)
            need(result['method']==route and result['passed']==(name not in NEGATIVES),'decision drift '+name)
            if result['method']=='pairs':
                expected=([MAG[name]]*13 if name in CASES[:3] else [0.0]*12+[MAG[name]])
                need(vals[-13:]==expected,'slab extremum')
            else:
                need(vals[-1]==MAG[name],'one-side extremum')
            if fast and name=='transpose':need(vals[0]==22330.9921875,'first bound')
            if fast and name=='cross':need(vals[:2]==[25600.0,25600.0],'fallback')
        if name=='cancel_last':
            # Signed diagnostic only. The input was rejected by the envelope;
            # this is not a softmax or attention invocation. All signed scores
            # are zero despite the dangerous last-query/last-key partial sum.
            dev.check(); _,qs,out=slabs[alg.TILES[-1]]
            dev.execute('Mm',qs,kt,out,0); dev.execute('Max',out,maximum);dev.fence()
            dev.copy(ps,scalar,False); hi=float(scalar[0])
            dev.execute('Min',out,maximum);dev.fence();dev.copy(ps,scalar,False)
            case['signed_last_range']=[float(scalar[0]),hi]
            need(case['signed_last_range']==[0.,0.],'signed cancellation')
    need(digest(json.dumps(ids,separators=(',',':')).encode())==r['fixtures'],'input identity')
    samples=r['cases']['split']['legs']
    r['median_s']={k:median(samples[k+str(i)]['wall_s'] for i in range(5)) for k in 'ABR'}
    r['phase']='measured'


def main():
    check,g,gate=admission()
    import p194a_qk as base
    import c124_abs_envelope as alg
    r=dict(run_id=RUN,scope='synthetic single-head partial-sum diagnostic only',host='ts-194',card=0,
           int8_launches=0,collectives=0,model_loaded=False,completed_clips=0,production_admitted=False,
           cuda_compared=False,completed=False,phase='init',sources=g['sources'],fixtures=g['fixtures'],
           gate_sha256=gate,comment=g['comment'],submits=dict.fromkeys(('Mm','Max','Min','Abs','Amax','Repeat'),0),
           cleanup_errors=[],alloc_bytes=0,workspace_max=0,h2d=0,d2h=0,fences=0,cases={},sdk_pins=base.PINS)
    start=time.monotonic()
    try:
        for name,h in base.PINS.items():need(digest((base.SDK/name).read_bytes())==h,'SDK drift')
        import numpy as np
        need(np.__version__=='1.21.6','numpy')
        # Verify the full input sequence BEFORE device work, independently
        # from the per-case checksums recorded during the A/B/A sequence.
        ids=[]
        for name in CASES:
            x,y=inputs(np,base,name)
            ids.append([digest(z.tobytes()) for z in (x,y[:base.LIVE].T,y[base.LIVE:])])
        need(digest(json.dumps(ids,separators=(',',':')).encode())==r['fixtures'],'fixture preflight')
        check()
        with ExitStack() as stack:
            dev=base.Device(stack,r,check);r['setup_s']=time.monotonic()-start
            r['phase']='witness'; witness(np,dev,r); exercise(np,dev,base,alg,r);check()
        need(not r['cleanup_errors'],'cleanup failed')
        r['completed']=True
    except Exception as e:
        r.update(error_type=type(e).__name__,error=str(e)[:256])
    r['wall_s']=time.monotonic()-start
    with open('receipt.json','x') as f:
        json.dump(r,f,sort_keys=True,separators=(',',':'),allow_nan=False); f.write('\n')
    return int(not r['completed'])


if __name__=='__main__':
    sys.exit(main())
