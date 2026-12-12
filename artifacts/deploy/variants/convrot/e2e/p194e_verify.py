"""Independent P194E checks; no NumPy/ACL, model inputs or model GEMM.

Generate the dyadic fixtures from the two integer constraints, not the device
implementation's exponent lists.  Check sparse layouts and signed extrema
analytically; the host never multiplies dense matrices. The matched example
constrains only the published summary, NOT the unpublished model operands.
"""
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import struct

HERE=Path(__file__).resolve().parent
N,L,D,TILE=12992,12990,128,1024
REGIONS=((0,96),(96,128))
CASES=('twin_safe','twin_hot','twin_negative','folded','dense','partial_safe',
       'partial_over','edge_below','edge_round','trap','pad')
EARLY={'twin_safe','dense','partial_safe','edge_below','pad'}
REJECT={'twin_hot','twin_negative','partial_over','edge_round','trap'}
PIN='c5d7598e6b419bbfa3daffbf9b8a7f356720c49427d02f121db317baeea9a509'
BASE=F(5006100147570999296,1<<48)
CHANNEL=F(4859455673,1<<18)  # one consistent value, not recovered exact data
U=F(1,1<<14)
R,T=F(272,1<<23),F(272,1<<126)


def digest(raw):
    return sha256(raw).hexdigest()


def need(ok,why):
    if not ok:
        raise ValueError(why)


def split(x,n):
    """Decompose a positive dyadic into n exact products of normal Halves."""
    y=x*(1<<23)
    need(y.denominator==1 and y>0, 'invalid exact dyadic')
    parts=[i-23 for i in range(y.numerator.bit_length()) if (y.numerator>>i)&1]
    while len(parts)<n:
        high=max(parts)
        parts.remove(high)
        parts.extend([high-1]*2)
    need(len(parts)==n and min(parts)>=-28 and max(parts)<=8,'product budget')
    return [(2.**(e//2),2.**(e-e//2)) for e in sorted(parts,reverse=True)]


def patterns(case):
    """Separate maps of exceptional Q and live K rows; empty key -1 means default."""
    need(case in CASES,'fixture name')
    def row(*xs):
        return tuple(float(x) for x in xs)+(0.,)*(128-len(xs))
    z=row(); q={-1:z}; k={-1:z}
    if case in CASES[:4]:
        hot=(19.796875,376.)
        a=BASE-32*U*U
        main=[hot,hot]+split(a-F(2)*F(hot[0])*376,94)
        ext=split(CHANNEL-a,32)
        x,y=map(list,zip(*main))
        if case in ('twin_safe','folded'):
            y[1] = -y[1]
        if case=='twin_negative':
            y=[-v for v in y]
        q[8223]=row(*x); k[7231]=row(*y)
        if case=='folded':q[8224]=row(*(-v for v in x))
        x,y=zip(*ext)
        q[N-1]=row(*([0.]*96+list(x))); k[L-1]=row(*([0.]*96+list(y)))
    elif case=='dense':
        q[-1]=row(32.,32.,1.); k[-1]=row(400.,-400.,1.)
        q[N-1]=row(32.,32.,2.); k[L-1]=row(400.,-400.,-.5)
    elif case.startswith('partial'):
        x=192. if case=='partial_over' else 128.
        q[N-1]=row(x,x); k[L-1]=row(100.,-100.)
    elif case=='trap':
        q[N-1]=row(127.9375,7.25,100.); k[L-1]=row(128.,1.,-100.)
    elif case=='edge_round':
        q[N-1]=row(127.9375,7.5); k[L-1]=row(128.,1.)
    else:
        q[N-1]=row(127.9375); k[L-1]=row(128.)
    return q,k


def sequences(rows,limit):
    at=0
    for i in sorted(i for i in rows if i!=-1):
        if i>at:yield at,i,rows[-1]
        yield i,i+1,rows[i]
        at=i+1
    if at<limit:yield at,limit,rows[-1]


def ids(case):
    q,k=patterns(case)
    x=sha256(); y=sha256()
    for i,j,values in sequences(q,N):x.update(struct.pack('<128e',*values)*(j-i))
    for d in range(D):
        for i,j,values in sequences(k,L):y.update(struct.pack('<e',values[d])*(j-i))
    return [x.hexdigest(),y.hexdigest(),digest(struct.pack('<e',65504. if case=='pad' else 0.)*256)]


def signatures():
    inputs={name:ids(name) for name in CASES}
    return inputs,digest(json.dumps(list(inputs.values()),separators=(',',':')).encode())


def channel_edges(case):
    q,k=patterns(case)
    return [tuple(fn(c) for c in zip(*bank.values())) for bank in (q,k) for fn in (min,max)]


def evidence(case):
    """Enumerate only the few distinct *synthetic* patterns with exact scalars."""
    q,k=patterns(case)
    def terms(a,b):
        products=[F(x)*F(y) for x,y in zip(a,b)]
        return (sum(products), sum(abs(v) for v in products),
                max(sum(max(v,0) for v in products),sum(max(-v,0) for v in products)))
    rows={a:[terms(a,b) for b in k.values()] for a in q.values()}
    exact=max(z[2] for options in rows.values() for z in options)
    ranges=[]
    for start in range(0,N,TILE):
        possible=[z for a,b,r in sequences(q,N) if b>start and a<start+TILE for z in rows[r]]
        ranges.append((min(z[0] for z in possible),max(z[0] for z in possible),max(z[1] for z in possible)))
    edge=channel_edges(case)
    full=pos=neg=F(0)
    for lo,hi,left,right in zip(*edge):
        # Independent formulation: extreme corners of the padded rectangle.
        v=[u*w for u in (min(F(lo),-U),max(F(hi),U)) for w in (min(F(left),-U),max(F(right),U))]
        full+=max(map(abs,v));pos+=max(v);neg-=min(v)
    return edge,(full,pos,neg),ranges,exact


def outward(x):
    val=float(x)
    if F(val)<x:val=math.nextafter(val,math.inf)
    return val


def matched():
    raw=(HERE/'walk-2.json').read_bytes()
    need(digest(raw)==PIN, 'original walk drift')
    d=json.loads(raw)['layers'][-1]['domain']
    need(d['certified'] is False and d['examined_heads']==12 and d['worst_head']==11,'wrong coordinate')
    verdicts={}
    for case in CASES[:4]:
        q,k=patterns(case)
        def tile_max(bank,end):
            tiles=[]
            for x in range(0,end,TILE):
                rows=[r for i,j,r in sequences(bank,end) if j>x and i<x+TILE]
                tiles.append([max(U,*map(abs,col)) for col in zip(*rows)])
            return tiles
        qs=tile_max(q,N);ks=tile_max(k,L)
        totals=[(sum(F(a)*F(b) for a,b in zip(x,y)),i,j) for i,x in enumerate(qs) for j,y in enumerate(ks)]
        highest,qi,ki=max(totals)
        need(sum(x==highest for x,_,_ in totals)==1 and highest==BASE and
             (qi,ki)==(d['query_tile'],d['key_tile']) and int(highest*2**48)==int(d['max_product_sum_units2']), 'unmatched tile')
        edge,(full,_,_),_,worst=evidence(case)
        need((full,outward((full+T)/(1-R)),outward((highest+T)/(1-R)))==
             (CHANNEL,d['head_channel_upper_seen'],d['cube_upper']), 'wrong channel or tile envelope')
        qm,km=max(map(max,qs)),max(map(max,ks))
        need((qm,km,qm*km*128)==(d['scaled_q_max'],d['live_k_max'],d['legacy_global']), 'maxima')
        verdicts[case]=float(worst)
    return verdicts


def tags(case):
    if case in ('twin_safe','folded','dense'):
        return ['warm_'+k for k in 'ABR']+[k+str(i) for k in 'ABR' for i in range(5)]
    return list('ABR')


def _leg(leg,case,quick,info):
    edge,(a,pos,neg),ranges,exact=info
    err=(R*a+T)/(1-R)
    direct=max(pos,neg)+err
    fast=quick and case in EARLY
    need((direct<=16384)==(case in EARLY),'wrong shortcut condition')
    need(leg['mode']==('endpoints' if fast else 'combined') and
         len(leg['signed'])==(0 if fast else 13),'coverage')
    need(leg['units']==[str(int(x*2**48)) for x in (a,pos,neg)] and
         leg['endpoint_upper']==outward(direct) and leg['c92_upper']==outward(a+err),'exact endpoints')
    boundary=direct
    if not fast:
        for pair,(lo,hi,s) in zip(leg['signed'],ranges,strict=True):
            need(type(pair) is list and len(pair)==2 and pair[0]<=pair[1],'invalid extrema')
            for raw,goal in zip(pair,(lo,hi)):
                need(type(raw) is float and math.isfinite(raw) and struct.unpack('<f',struct.pack('<f',raw))[0]==raw,
                     'non-FP32 range')
                # Every synthetic nonzero operand is normal. All products here
                # are dyadic. Non-twin controls are even exactly summable.
                need(abs(F(raw)-goal)<=(R*s+T)/(1-R) and (case in CASES[:4] or raw==goal),'signed range')
        m=max(abs(v) for pair in leg['signed'] for v in pair)
        bound=F(m)+err+D*U*max(abs(F(x)) for col in edge for x in col)
        boundary=min(a,(a+bound)/2)+err
    need(leg['upper']==outward(boundary) and leg['within'] is (boundary<=16384) and
         leg['within'] is (case not in REJECT) and boundary>=exact,'partial sum gate')
    need(type(leg['wall_s']) is float and 0<leg['wall_s']<295 and
         leg['d2h']==1024+8*len(leg['signed']), 'copy or time drift')


def verify(r):
    inputs,sig=signatures()
    need((r['run_id'],r['host'],r['soc'],r['card'],r['visible'],r['fixtures'])==
         ('p194e20261213','ts-194','Ascend910PremiumA',0,1,sig), 'scope')
    need(r['completed'] is True and r['phase']=='measured' and not r['cleanup_errors'] and
         r['witness_words']==256 and r['cold_s']>0 and 0<r['setup_s']<r['wall_s']<295,'execution')
    need(all(r[k] is False for k in ('model_loaded','production_admitted','cuda_compared')) and
         all(type(r[k]) is int and r[k]==0 for k in ('int8_launches','fa_calls','completed_clips','collectives')), 'model claim')
    need(set(r['sources'])=={'p194e_probe.py','p194a_qk.py','p194b_bounds.py','c124_abs_envelope.py','c128_partial.py'} and
         all(digest((HERE/n).read_bytes())==pin for n,pin in r['sources'].items()),'manifest')
    need(r['names']==list(CASES) and set(r['cases'])==set(CASES), 'lost cases')
    med={}; passes=slabs=shortcuts=0
    for case in CASES:
        row=r['cases'][case];info=evidence(case)
        need(row['inputs']==row['restored']==inputs[case] and
             row['extrema']==digest(b''.join(struct.pack('<128e',*v) for v in info[0])), 'identity or extrema')
        legs=row['legs'];need([leg['tag'] for leg in legs]==tags(case),'wrong call order')
        control=None
        for leg in legs:
            _leg(leg,case,'B' in leg['tag'],info)
            passes+=1; slabs+=len(leg['signed']);shortcuts+=int(not leg['signed'])
            if leg['signed']:
                if control is None:control=leg['signed']
                need(leg['signed']==control,'restored signed range drift')
        if len(legs)>3:
            med[case]={a:median(leg['wall_s'] for leg in legs[3:] if leg['tag'][0]==a) for a in 'ABR'}
    need(med==r['median_s'] and r['submits']==dict(Mm=1+slabs,Max=slabs,Min=slabs,Amax=2*passes,Amin=2*passes), 'ledger')
    bank=(N+L)*D*2
    need(r['h2d']==8192+len(CASES)*bank+passes*(1024+13*64) and
         r['d2h']==1024+len(CASES)*bank+passes*1024+8*slabs and r['fences']==1+passes+slabs,'transfer')
    need(r['alloc_bytes']==(128<<20)+8192+1024+bank+1024+13*64+TILE*L*4 and
         0<r['workspace_max']<=128<<20,'allocation')
    return dict(passes=passes,full=passes-shortcuts,direct=shortcuts,slabs=slabs,median_s=med,
                matched_worst_partial=matched(),model_claim=False)


if __name__=='__main__':
    print(verify(json.loads((HERE/'ts194_p194e_20261213.json').read_bytes())))
