"""Independent Python stdlib fixture encoder and P194B scalar/DMA ledger."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import math
import struct

HERE = Path(__file__).resolve().parent
CASES = ('split', 'transpose', 'cross', 'safe_last', 'margin_last', 'over_last', 'cancel_last', 'poison')
N, D, LIVE = 12992, 128, 12990


def check(ok, name):
    if not ok:
        raise ValueError(name)


def row(name, query, i):
    v = [0.] * D
    if name in ('split', 'transpose'):
        hot = 19.796875 if query else 376.
        v[i % 3] = hot
        if query and name == 'transpose':
            v[:3] = [hot] * 3
        v[4:124] = [1/32] * 120
        if i % 6 >= 3:
            v = [-w for w in v]
    elif name == 'cross':
        if query:
            v[:4] = [0.,0.,-32.,-32.] if i%2 else [32.,32.,0.,0.]
        else:
            v[:4] = [0.,-400.,0.,-400.] if i%2 else [400.,0.,400.,0.]
    elif i == (N if query else LIVE)-1:
        if name == 'cancel_last':
            v[:2] = [192.,192.] if query else [100.,-100.]
        elif name == 'over_last':
            v[0] = 128. if query else 129.
        else:
            v[0] = 127.9375 if query else 128.
            if name == 'margin_last':
                v[1] = 7.5 if query else 1.
    return v


def identities():
    ids = {}
    for name in CASES:
        periodic = name in CASES[:3]
        count = 6 if periodic else 1
        q0 = b''.join(struct.pack('<128e',*row(name,True,i)) for i in range(count))
        q = sha256()
        if periodic:
            q.update(q0 * (N // 6) + q0[:(N % 6)*256])
        else:
            q.update(bytes((N-1)*256)); q.update(struct.pack('<128e',*row(name,True,N-1)))
        k = sha256()
        if periodic:
            for col in zip(*(row(name,False,i) for i in range(6))):
                k.update(struct.pack('<6e',*col) * (LIVE // 6))
        else:
            for x in row(name,False,LIVE-1):
                k.update(bytes(2*(LIVE-1)) + struct.pack('<e',x))
        poison = 65504. if name == 'poison' else 0.
        ids[name] = [q.hexdigest(),k.hexdigest(),sha256(struct.pack('<e',poison)*256).hexdigest()]
    return ids, sha256(json.dumps(list(ids.values()),separators=(',',':')).encode()).hexdigest()


def verify(r):
    ids,signature=identities()
    check(r['completed'] is True and r['phase']=='measured' and r['cleanup_errors']==[], 'execution')
    check((r['host'],r['soc'],r['visible'],r['card'],r['run_id'])==('ts-194','Ascend910PremiumA',1,0,'p194b20261212'), 'scope')
    check(not any(r[k] for k in ('cuda_compared','model_loaded','production_admitted','int8_launches','completed_clips','collectives')), 'model claims')
    check(r['fixtures']==signature and r['witness_words']==256 and set(r['cases'])==set(CASES),'missing fixtures')
    check(set(r['sources'])=={'p194a_qk.py','p194b_bounds.py','c124_abs_envelope.py'},'manifest')
    for n,h in r['sources'].items():
        check(sha256((HERE/n).read_bytes()).hexdigest()==h, 'source: '+n)
    # Independently derive every extremum, including the two one-sided ones.
    mm=reductions=passes=sides=0
    for name in CASES:
        case=r['cases'][name]; legs=case['legs']
        check(case['sha256']==ids[name], 'fixture '+name)
        q=[row(name,True,i) for i in (*range(6),N-1)]
        k=[row(name,False,i) for i in (*range(6),LIVE-1)]
        mq=[max(map(abs,col)) for col in zip(*q)]; mk=[max(map(abs,col)) for col in zip(*k)]
        check((case['qmax'],case['kmax'])==(max(mq),max(mk)), 'maxima')
        # Analytical dyadic sums over the six fixture patterns only; no model GEMM.
        def mag(a,b):
            return sum(abs(x*y) for x,y in zip(a,b))
        first=max(mag(x,mk) for x in q); second=max(mag(mq,y) for y in k)
        pair=max(mag(x,y) for x in q for y in k)
        expect=(['warm_A','warm_B']+[g+str(i) for g in 'ABR' for i in range(5)] if name=='split' else ['A','B','R'])
        check(set(legs)==set(expect),'legs')
        for tag,v in legs.items():
            passes+=1
            quick='B' in tag
            if quick and name in ('split','safe_last','poison'):
                method,values='q',[first]
            elif quick and name=='transpose':
                method,values='k',[first,second]
            else:
                method='pairs'
                values=([first,second] if quick else []) + ([pair]*13 if name in CASES[:3] else [0.]*12+[pair])
            check(v['values']==values and v['method']==method and v['mm']==len(values),'reduction '+name+tag)
            check(v['read_bytes']==4*len(values) and math.isfinite(v['wall_s']) and v['wall_s']>0,'copy/time')
            mm+=len(values); reductions+=len(values); sides+=len(values)-(13 if method=='pairs' else 0)
            rfp=F(272,2**23); noise=F(272,2**126)
            forward=((F(pair)*(1-rfp)+noise)/(1-2*rfp)+F(128,2**14)*F(max(mq+mk))+noise)/(1-rfp)
            check(F(v['upper'])>=forward and F(v['upper'])-forward < F(1,2**35),'enclosure')
            check(v['passed'] is (forward<=16384) and v['passed'] is (name not in ('margin_last','over_last','cancel_last')),'classification')
        if name=='cancel_last':
            check(case['signed_last_range']==[0.,0.] and pair==38400.,'cancellation')
    check(r['submits']==dict(Mm=mm+2,Max=reductions+1,Min=1,Abs=2*passes,Amax=sides,Repeat=sides), 'operation accounting')
    check(r['fences']==reductions+3 and r['d2h']==1024+4*(reductions+2) and r['h2d']==8192+8*(N+LIVE)*D*2,'DMA')
    check(0<r['workspace_max']<=128<<20 and 0<r['alloc_bytes']<=512<<20,'memory')
    legs=r['cases']['split']['legs']
    med={s:median(legs[s+str(i)]['wall_s'] for i in range(5)) for s in 'ABR'}
    check(med==r['median_s'],'median')
    return {'medians':med,'cases':len(CASES),'passes':passes,'total_mm':mm+2,'scope':'synthetic diagnostic only'}


if __name__=='__main__':
    print(verify(json.loads((HERE/'ts194_p194b_20261212.json').read_bytes())))
