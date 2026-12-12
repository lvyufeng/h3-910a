"""P194C offline-only independent synthetic fixture builder and scalar verifier."""
from fractions import Fraction as F
from hashlib import sha256, shake_256
import json
import math
from pathlib import Path
from statistics import median
import struct

if __package__:
    from . import p194b_verify as old
else:
    import p194b_verify as old

HERE = Path(__file__).resolve().parent
SIZES = (115605504, 38535168, 154140672, 77070336)
CASES = ('split', 'transpose', 'cross', 'span', 'mixed', 'safe_last', 'poison',
         'margin_last', 'over_last', 'cancel_last')
BENCH = ('split', 'cross', 'span', 'mixed')
REJECT = ('margin_last', 'over_last', 'cancel_last')
check = old.check


def identities():
    base, _ = old.identities()
    result = {name: base[name] for name in old.CASES}
    for name, period in [('span', 812), ('mixed', 16)]:
        sha = sha256()
        for start in range(0, old.N, period):
            word = struct.pack('<128e', *old.row('cross', True, (start//period) % 2))
            sha.update(word * min(period, old.N-start))
        result[name] = [sha.hexdigest(), *base['cross'][1:]]
    copies = []
    for i, size in enumerate(SIZES):
        # 64 KiB chunks: position-dependent 8-byte tag and a non-constant body.
        blob = shake_256(('p194c-fixture:%d' % i).encode()).digest(65528)
        h = sha256()
        for j in range(size//65536):
            h.update(struct.pack('<II', i, j))
            h.update(blob)
        check(size % 65536 == 0, 'bad span')
        copies.append(h.hexdigest())
    sig = sha256(json.dumps([copies, [result[n] for n in CASES]], separators=(',', ':')).encode()).hexdigest()
    return copies, result, sig


def expected(name, candidate):
    # Enumerate only distinct, analytically known synthetic channel populations.
    kind = 'cross' if name in ('span', 'mixed') else name
    qs, ks = ([old.row(kind, query, i) for i in (*range(6), end-1)]
              for query, end in [(True, old.N), (False, old.LIVE)])
    mq = [max(map(abs, col)) for col in zip(*qs)]
    mk = [max(map(abs, col)) for col in zip(*ks)]
    def product(a,b):
        return sum(abs(x*y) for x,y in zip(a,b))
    a = max(product(q, mk) for q in qs)
    b = max(product(mq, k) for k in ks)
    pair = max(product(q, k) for q in qs for k in ks)
    # Stripe uses i%16, span uses i//812. The mixed population changes at
    # multiples of 16, so BOTH partitions retain conflicting maxima.
    path = [('q', a)]
    if candidate:
        path += [('stripe', pair if name == 'cross' else b), ('span', pair if name == 'span' else b)]
    else:
        path.append(('k', b))
    rho = F(272, 2**23)
    noise = F(272, 2**126)
    def ceiling(x):
        raw = ((1-rho)*F(x) + noise)/(1-2*rho)
        return (raw + F(128, 2**14)*max(mq+mk) + noise)/(1-rho)
    vals = []
    for method, v in path:
        vals.append(v)
        if ceiling(v) <= 16384:
            break
    else:
        method = 'pairs'
        vals += [pair]*13 if name in BENCH or name == 'transpose' else [0.]*12 + [pair]
    upper = ceiling(vals[-1])
    check((upper <= 16384) == (name not in REJECT), 'unexpected classification')
    return method, vals, upper, max(mq), max(mk)


def stats(samples):
    return {tag: median([row['wall_s'] for row in samples if row['arm'] == tag]) for tag in 'ABR'}


def verify(r):
    copies, ids, sig = identities()
    check(r['completed'] is True and r['phase'] == 'measured' and not r['cleanup_errors'], 'incomplete')
    check((r['host'],r['soc'],r['visible'],r['card'],r['run_id']) ==
          ('ts-194','Ascend910PremiumA',1,0,'p194c20261213'), 'identity')
    check(not any(r[k] for k in ('production_admitted','cuda_compared','model_loaded','int8_launches',
                                'completed_clips','collectives','fa_calls')), 'scope')
    check(r['fixtures'] == sig and r['witness_words'] == 256 and set(r['cases']) == set(CASES), 'fixtures')
    check(set(r['sources']) == {'p194c_probe.py','p194c_direct.py','p194c_groups.py','p194b_bounds.py',
                                'p194a_qk.py','c124_abs_envelope.py'}, 'manifest')
    for name, pin in r['sources'].items():
        check(sha256((HERE/name).read_bytes()).hexdigest() == pin, 'source drift: '+name)
    dma = r['dma']
    check(dma['before'] == dma['after'] == copies and dma['sizes'] == list(SIZES), 'immutable sources')
    check(dma['verified'] == {k: copies for k in 'ABR'} and dma['checked_bytes'] == 3*sum(SIZES), 'copy drift')
    order = ''.join(k*7 for k in 'ABR')
    check(''.join(row['arm'] for row in dma['samples']) == order, 'DMA sequence')
    for row in dma['samples']:
        check(len(row['parts_s']) == 4 and all(math.isfinite(t) and t>0 for t in row['parts_s']) and
              sum(row['parts_s']) <= row['wall_s'] < 300 and row['bytes'] == sum(SIZES) and
              row['temp_bytes'] == (0 if row['arm']=='B' else sum(SIZES)), 'DMA timing or coverage')
    check(stats(dma['samples']) == dma['median_s'], 'DMA median')
    # Three qualification passes (including full D2H) plus 21 timed passes.
    check(dma['h2d_count'] == 96 and dma['temp_bytes'] == 16*sum(SIZES) and
          dma['direct_bytes'] == 8*sum(SIZES), 'H2D traffic')
    total = calls = amax = repeat = 0
    for name in CASES:
        case = r['cases'][name]
        check(case['sha256'] == ids[name], 'QK identity')
        tags = ['warm_A','warm_B'] + [k+str(i) for k in 'ABR' for i in range(5)] if name in BENCH else list('ABR')
        check([s['tag'] for s in case['legs']] == tags, 'QK order')
        for x in case['legs']:
            total += 1
            method, vals, upper, qm, km = expected(name, x['arm']=='B')
            check((case['qmax'],case['kmax']) == (qm,km) and x['method']==method and x['values']==vals
                  and x['arm']==x['tag'].split('_')[-1][0] and x['passed'] is (name not in REJECT), 'panel coverage '+name)
            check(0 <= F(x['upper']) - upper < F(1,2**35) and x['read_bytes'] == 4*len(vals)
                  and x['mm']==len(vals) and 0 < x['wall_s'] < 300, 'upper, traffic or time')
            calls += len(vals)
            sides = len(vals) - 13*(method=='pairs')
            amax += sides
            repeat += 1 if x['arm']=='B' else sides
        if name in BENCH:
            check(case['median_s']==stats(case['legs'][2:]), 'warm samples included')
    check(r['submits']==dict(Mm=calls+1, Max=calls, Min=0, Abs=2*total, Amax=amax, Repeat=repeat), 'op counts')
    check(r['h2d']==8192+len(CASES)*(old.N+old.LIVE)*128*2+24*sum(SIZES) and
          r['d2h']==1024+4*calls+3*sum(SIZES) and r['fences']==1+calls+96, 'DMA or fence ledger')
    check(0 < r['workspace_max'] <= 128<<20 and 0 < r['alloc_bytes'] <= 512<<20, 'allocation')
    return dict(dma=dma['median_s'], cases={k:r['cases'][k]['median_s'] for k in BENCH}, passes=total,
                checked_bytes=dma['checked_bytes'], diagnostic_only=True)


if __name__ == '__main__':
    print(verify(json.loads((HERE/'ts194_p194c_20261213.json').read_bytes())))
