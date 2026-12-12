"""P194E: synthetic single-head sign-envelope vs full signed diagnostic.

Standalone one-shot ACLNN worker for the separately claimed spare device.
Never uses H3 activations, weights, FA, model code or the original target.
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

RUN='p194e20261213'
ROOT=Path('/home/h3-convrot-i8-'+RUN)
PY='/usr/local/python/python375/bin/python3'
SOURCES={'p194a_qk.py':'651ce8ab60467fe2bf17aa40f215d2d32e6a12f4762a49c1a0b8248959119a4d',
         'p194b_bounds.py':'653e732daa8d1d4a1cc78ad4ee107148132fab85b222f08f66f59184524539aa',
         'c124_abs_envelope.py':'aff8fed7bf61ca47ec2ee2d9d68c602d81068c68ce9434b8834fd136870bdd3b',
         'c128_partial.py':'f429a7bb42442282b17eaf6fa26a65a554e8f917ea1baec544bcb84a2ad75361'}
FIXTURES='4cba7170144b1b8371fe3570bc047aaaad99147c7f38854c25261e72a8398c69'
BOOT=Path('/proc/sys/kernel/random/boot_id')
N,L,D,TILE=12992,12990,128,1024
NAMES=('twin_safe','twin_hot','twin_negative','folded','dense','partial_safe',
       'partial_over','edge_below','edge_round','trap','pad')
TIMED=('twin_safe','folded','dense')
EARLY=('twin_safe','dense','partial_safe','edge_below','pad')
REJECT=('twin_hot','twin_negative','partial_over','edge_round','trap')
NOW=time.monotonic


def need(value,why):
    if not value:raise ValueError(why)


def sh(x):
    return sha256(x).hexdigest()


def admission():
    need(Path.cwd()==ROOT==Path(__file__).resolve().parent and ROOT.stat().st_uid==os.geteuid()
         and ROOT.stat().st_mode & 0o777 == 0o700 and socket.gethostname()=='ascend194','scope')
    need(sys.executable==PY and sys.byteorder=='little' and sh(Path(PY).read_bytes())==
         'ae085525539e6bd49ffa0be9bb670091f3ae8ccd21549ec6f129ad28a4aab95c','runtime')
    raw=Path('gate.json').read_bytes(); g=json.loads(raw)
    files=dict(SOURCES,**{'p194e_probe.py':sh(Path(__file__).read_bytes())})
    need(g['sources']==files and g['project_ok'] is True and g['run_id']==RUN and g['fixtures']==FIXTURES and
         g['comment'].isdigit() and len(g['comment'])==10 and Path('started').read_text()==RUN,'binding')
    for name,h in files.items():
        path=ROOT/name
        need(path.resolve()==path and path.stat().st_mode & 0o777 == 0o600 and sh(path.read_bytes())==h,'source: '+name)
    rec=g['lease']
    a,b,s=[datetime.fromisoformat(x) for x in (rec['claimed_at'],rec['expires_at'],g['verified_at'])]
    need((rec['host'],rec['pool'],rec['note'])==('ts-194','dormant','#30:'+RUN) and
         b-a==timedelta(minutes=40) and a<=s<b-timedelta(seconds=490) and
         all(x.utcoffset()==timedelta(0) for x in (a,b,s)), 'lease')
    def check():
        age=time.clock_gettime(time.CLOCK_BOOTTIME)-g['boot_s']
        need(BOOT.read_text().strip()==g['boot_id'] and 0<=age<295 and 'LD_PRELOAD' not in os.environ and
             os.environ.get('ASCEND_RT_VISIBLE_DEVICES')=='0' and Path('gate.json').read_bytes()==raw,'handoff')
    check()
    info=subprocess.check_output(['npu-smi','info'],timeout=12).decode()
    need(info.count('910PremiumA')==8 and info.count('No running processes found in NPU')==8,'occupied')
    need(time.clock_gettime(time.CLOCK_BOOTTIME)-g['boot_s']<30,'old handoff')
    return check,g,sh(raw)


def inputs(np,name):
    need(name in NAMES,'bad case')
    q=np.zeros((N,D),'<f2'); k=np.zeros_like(q)
    if name in NAMES[:4]:
        # 96 active dimensions at tile 8,7. A separate cluster in 12,12
        # controls the whole-head bound, not the original tile maximum.
        main=[6]*13+[5]*64+[4,0,-1,-2,-3,-4,-5,-6,-8,-9,-13,-14,-15,-16,-17,-21,-22]
        tail=[6]*4+[5]*15+[4,-4,-5,-6,-9,-12,-13,-14,-15,-17,-19,-20,-22]
        need(len(main)==94 and len(tail)==32,'layout')
        q[8223,:2]=19.796875; k[7231,:2]=376.
        for off,exps,qr,kr in ((2,main,8223,7231),(96,tail,N-1,L-1)):
            for i,e in enumerate(exps,off):
                q[qr,i]=2.**(e//2); k[kr,i]=2.**(e-e//2)
        if name in ('twin_safe','folded'):k[7231,1]=-376.
        if name=='folded':q[8224,:96]=-q[8223,:96]
        if name=='twin_negative':k[7231,:96]*=-1
    elif name=='dense':
        q[:,:3]=(32,32,1);k[:L,:3]=(400,-400,1)
        q[-1,2]=2.; k[L-1,2]=-.5
    elif name in ('partial_over','partial_safe'):
        q[-1,:2]=192. if name=='partial_over' else 128.
        k[L-1,:2]=(100,-100)
    else:
        q[-1,0]=127.9375; k[L-1,0]=128.
        if name=='trap':
            q[-1,1:3]=(7.25,100); k[L-1,1:3]=(1.,-100.)
        if name=='edge_round':q[-1,1]=7.5; k[L-1,1]=1.
        if name=='pad':k[L:]=65504.
    return q,np.ascontiguousarray(k[:L].T),k[L:]


def run(np,dev,base,prev,alg,r,ids):
    need((N,L,D,TILE)==(base.N,base.LIVE,base.D,base.TILE),'geometry')
    r['phase']='witness';prev.witness(np,dev,r)
    axis0,axis1,_,_=prev.bind(dev,base)
    # The controller operator preflight must check the installed Amin ABI.
    P,I,U64=base.P,base.I,base.L
    for name,args in [('aclnnAminGetWorkspaceSize',(P,P,C.c_bool,P,C.POINTER(U64),C.POINTER(P))),
                      ('aclnnAmin',(P,U64,P,P))]:
        fn=getattr(dev.op,name);fn.argtypes=args;fn.restype=I;dev.fn[name]=fn
    pq=dev.alloc(N*D*2);pk=dev.alloc(L*D*2)
    q=dev.tensor((N,D),1,pq); k=dev.tensor((D,L),1,pk)
    table=dev.alloc(4*D*2); signed=dev.alloc(13*64); out=dev.alloc(TILE*L*4)
    summaries=[dev.tensor((1,D) if i<2 else (D,1),1,P(table.value+i*D*2)) for i in range(4)]
    slabs={}
    for s,(i,j) in enumerate(alg.old.TILES):
        lo=P(signed.value+64*s); hi=P(lo.value+32)
        slabs[i,j]=(dev.tensor((j-i,D),1,P(pq.value+2*i*D)),dev.tensor((j-i,L),0,out),
                    dev.tensor((),0,lo),dev.tensor((),0,hi),lo,hi)
    table_h=np.empty((4,D),dtype='<f2'); scalar=np.empty(1,dtype='<f4')
    bad=np.full(1024+13*64,255,dtype='u1')
    def scan(i,j):
        x,z,low,high,lp,hp=slabs[i,j]
        dev.execute('Mm',x,k,z,0);dev.execute('Min',z,low);dev.execute('Max',z,high);dev.fence()
        dev.copy(lp,scalar,False); a=float(scalar[0]);dev.copy(hp,scalar,False)
        return a,float(scalar[0])
    for index,name in enumerate(NAMES):
        dev.check();r['phase']=name
        qh,kh,pad=inputs(np,name); known=ids[index]
        need([sh(x.tobytes()) for x in (qh,kh,pad)]==known,'fixture changed')
        dev.copy(pq,qh,True);dev.copy(pk,kh,True)
        row=r['cases'][name]=dict(inputs=known,legs=[])
        tags=(['warm_'+a for a in 'ABR']+[a+str(i) for a in 'ABR' for i in range(5)] if name in TIMED else list('ABR'))
        ref=None
        for tag in tags:
            dev.check();r['leg']=tag;quick='B' in tag
            dev.copy(table,bad[:1024],True);dev.copy(signed,bad[1024:],True)
            before=r['d2h'];start=NOW()
            for tensor,axis,pair in ((q,axis0,summaries[:2]),(k,axis1,summaries[2:])):
                dev.execute('Amin',tensor,axis,True,pair[0]);dev.execute('Amax',tensor,axis,True,pair[1])
            dev.fence();dev.copy(table,table_h,False)
            z=alg.diagnostic(*table_h.tolist(),scan,dev.check,quick)
            dt=NOW()-start
            z.update(tag=tag,wall_s=dt,d2h=r['d2h']-before);row['legs'].append(z)
            if ref is None:ref=z['signed']
            if 'extrema' not in row:row['extrema']=sh(table_h.tobytes())
            short=quick and name in EARLY
            need(sh(table_h.tobytes())==row['extrema'] and z['within']==(name not in REJECT) and
                 len(z['signed'])==(0 if short else 13) and (short or z['signed']==ref) and
                 z['d2h']==1024+len(z['signed'])*8,'gate, range or ledger drift')
        # Only live K entered the device. Keep the excluded pad digest as an
        # independent host control. Neither Q nor K is used to generate output.
        dev.copy(pq,qh,False);dev.copy(pk,kh,False)
        row['restored']=[sh(x.tobytes()) for x in (qh,kh,pad)]
        need(row['restored']==known,'input mutation')
        if name in TIMED:
            r['median_s'][name]={a:median(z['wall_s'] for z in row['legs'][3:] if z['tag'][0]==a) for a in 'ABR'}


def main():
    check,g,gate=admission()
    import p194a_qk as base
    import p194b_bounds as prev
    import c128_partial as alg
    r=dict(run_id=RUN,host='ts-194',card=0,gate_sha256=gate,comment=g['comment'],fixtures=FIXTURES,
           sources=g['sources'],sdk_pins=base.PINS,completed=False,phase='sdk',names=NAMES,cases={},median_s={},
           cleanup_errors=[],alloc_bytes=0,workspace_max=0,h2d=0,d2h=0,fences=0,
           submits=dict.fromkeys(('Mm','Max','Min','Amax','Amin'),0),model_loaded=False,int8_launches=0,
           fa_calls=0,collectives=0,cuda_compared=False,production_admitted=False,completed_clips=0)
    start=NOW()
    try:
        for name,h in base.PINS.items():need(sh((base.SDK/name).read_bytes())==h,'SDK drift')
        import numpy as np
        need(np.__version__=='1.21.6','NumPy')
        ids=[[sh(x.tobytes()) for x in inputs(np,n)] for n in NAMES]
        need(sh(json.dumps(ids,separators=(',',':')).encode())==FIXTURES,'fixture preflight')
        check()
        with ExitStack() as stack:
            dev=base.Device(stack,r,check);r['setup_s']=NOW()-start
            run(np,dev,base,prev,alg,r,ids);check()
        need(not r['cleanup_errors'],'cleanup')
        r.update(completed=True,phase='measured')
    except Exception as exc:
        r.update(error_type=type(exc).__name__,error=str(exc)[:280])
    r['wall_s']=NOW()-start
    with open('receipt.json','x') as f:
        json.dump(r,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return int(not r['completed'])


if __name__=='__main__':
    sys.exit(main())
