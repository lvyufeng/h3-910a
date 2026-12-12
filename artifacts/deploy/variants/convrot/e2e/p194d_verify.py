"""Independent, CPU-only replay of a P194D receipt; no Torch, NumPy, or device."""
from hashlib import sha256
from pathlib import Path
import json
import math
from statistics import median
from struct import pack, unpack

HERE = Path(__file__).resolve().parent
S = 11640832  # logical elements in seven heads
NUM = 93126656
PATCHES = [[0,31744],[11640833,64512],[34922495,31745],[34930689,64513],
           [52383744,32256],[69844990,65024],[81485568,32767],[93126655,65535]]
WORKER = 'cd27799c1eedc36bb661143bd875600bd158dbb7c9007941cdbc0d9dca2a587b'
DEVICE = '651ce8ab60467fe2bf17aa40f215d2d32e6a12f4762a49c1a0b8248959119a4d'


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return sha256(data).hexdigest()


def exhaustive():
    """Decode all raw patterns using IEEE Half instead of the worker's exponent mask."""
    raw=bytearray();expected=bytearray();native=bytearray()
    for bits in range(65536):
        word=pack('<H',bits)
        valid=math.isfinite(unpack('<e',word)[0])
        x=unpack('<h',word)[0]
        y=abs(x+512.5)
        check((512.5<=y<=32255.5)==valid and unpack('<f',pack('<f',y))[0]==y,'word proof')
        raw.extend(word);expected.extend(pack('<f',y));native.append(valid)
    check(sum(native)==63488,'IEEE coverage')
    return dict(input=digest(raw),mag=digest(expected),native_mask=digest(native),finite=sum(native),
                refused=len(native)-sum(native),candidate_differences=0,native_differences=0)


def identities():
    check(8*S==NUM==56*12992*128,'geometry')
    pins=[];original=[];bounds=[]
    for i,(index,bad) in enumerate(PATCHES):
        check(index//S==i and not math.isfinite(unpack('<e',pack('<H',bad))[0]),'bad injection')
        n=31744-2*i
        def word(j):
            return i+j%n+((j//n)%2)*32768
        body=b''.join(pack('<H',word(j)) for j in range(n*2))
        repeats,tail=divmod(S,n*2)
        h=sha256()
        for _ in range(repeats):h.update(body)
        h.update(body[:tail*2]);pins.append(h.hexdigest());original.append(word(index%S))
        magnitudes=[abs(unpack('<h',pack('<H',word(j)))[0]+512.5) for j in range(n*2)]
        bounds.append([min(magnitudes),max(magnitudes)])
    sig=digest(json.dumps([pins,original,PATCHES],separators=(',',':')).encode())
    return pins,original,bounds,sig


def verify(r):
    pins,original,bounds,sig=identities()
    check(r['completed'] is True and r['qualified'] is True and r['phase']=='measured' and
          not r['native_misses'] and not r['cleanup_errors'],'incomplete or inconclusive')
    check((r['host'],r['run_id'],r['soc'],r['visible'],r['card'])==
          ('ts-194','p194d20261213','Ascend910PremiumA',1,0),'device')
    check(not any(r[k] for k in ('int8_launches','model_loaded','fa_calls','collectives','cuda_compared',
                                 'production_admitted','completed_clips')),'wrong scope')
    check(r['sources']=={'p194a_qk.py':DEVICE,'p194d_probe.py':WORKER} and
          all(digest((HERE/n).read_bytes())==h for n,h in r['sources'].items()),'source')
    check(r['codes']==exhaustive(),'bit mapping')
    check(r['slabs']==r['after']==pins and r['original']==original and r['patches']==PATCHES and
          r['fixtures']==sig,'input or restoration')
    tags=[(a,i) for i in range(8) for a in 'ABR']+[('warm_'+a,None) for a in 'ABR']
    tags+=[(a+str(i),None) for a in 'ABR' for i in range(7)]
    check(len(r['legs'])==len(tags)==48,'coverage')
    for row,(tag,bad) in zip(r['legs'],tags):
        arm=tag.removeprefix('warm_')[0]
        check((row['tag'],row['bad'],row['arm'])==(tag,bad,arm) and row['passed'] is (bad is None),
              'unexpected verdict or order')
        if arm=='B':
            values=[x.copy() for x in bounds]
            if bad is not None:
                u=abs(unpack('<h',pack('<H',PATCHES[bad][1]))[0]+512.5)
                lo,hi=values[bad];values[bad]=[min(u,lo),max(u,hi)]
        else:
            values=[int(i!=bad) for i in range(8)]
        check(row['values']==values and 0<row['wall_s']<300,'extrema or clock')
    samples={arm:[s['wall_s'] for s in r['legs'][27:] if s['arm']==arm] for arm in 'ABR'}
    mid={a:median(t) for a,t in samples.items()}
    check(r['median_s']==mid and all(len(x)==7 for x in samples.values()),'timing')
    # A/R 32 full passes and B 16. The 65536-word pass omits All and extrema.
    check(r['submits']==dict(IsFinite=257,All=256,Cast=129,Adds=129,Abs=129,Min=128,Max=128),
          'submission ledger')
    check(r['fences']==2+48*2 and r['h2d']==2*65536+2*NUM+32+512*48 and
          r['d2h']==(4+1+2)*65536+3*2*NUM+32+512*48,'transfer ledger')
    check(r['alloc_bytes']==(128<<20)+2*NUM+9*S+512<=512<<20 and 0<=r['workspace_max']<=128<<20,'memory')
    times=[r[k] for k in ('setup_s','first_native_s','first_transform_s')]+[s['wall_s'] for s in r['legs']]
    check(all(t>0 for t in times) and sum(times)<=r['wall_s']<300,'clock consistency')
    return dict(words=NUM,passes=48,exhaustive=65536,refusals=24,median_s=mid,
                faster_than_both=max(samples['B'])<min(samples['A']+samples['R']),model_claim=False)


if __name__=='__main__':
    print(verify(json.loads((HERE/'ts194_p194d_20261213.json').read_bytes())))
