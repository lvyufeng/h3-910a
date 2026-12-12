"""Offline, standard-library-only reconciliation of the P194A receipt. No SSH."""
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import struct

HERE = Path(__file__).resolve().parent
RECEIPT = 'ts194_p194a_20261212.json'
PINS = {
    RECEIPT: 'f604577f513eceb6c0c492bf9821657902d7f5294d1598194a6fb54875f63c22',
    'p194a_qk.py': '651ce8ab60467fe2bf17aa40f215d2d32e6a12f4762a49c1a0b8248959119a4d',
    'p194a_launch.py': '00bfa35275deb6905cbee99708285c249096bbcee4bd2811c0304da0cc24da4d',
}


def need(ok, label):
    if not ok:
        raise ValueError(label)


def fixture_hashes():
    # Independent six-row period, including negative-zero bits in signed rows.
    def row(mag, n):
        hot = [0.0]*4
        hot[n % 3] = mag
        values = hot + [1/32]*120 + [0.0]*4
        return values if n < 3 else [-x for x in values]
    q = sha256()
    for n in range(12992):
        q.update(struct.pack('<128e', *row(19.796875, n % 6)))
    kt = sha256()
    for column in zip(*(row(376.0, n) for n in range(6))):
        kt.update(struct.pack('<6e', *column) * (12990 // 6))
    return [q.hexdigest(), kt.hexdigest()]


def reconcile(r):
    need((r['run_id'], r['host'], r['soc'], r['visible'], r['card'], r['start_comment']) ==
         ('p194a20261212', 'ts-194', 'Ascend910PremiumA', 1, 0, '7647506048'), 'scope')
    need(r['completed'] is True and r['phase'] == 'measured' and r['cleanup_errors'] == [], 'incomplete')
    need(all(r[k] is False for k in ('full_clip','model_loaded','production_admitted','cuda_compared'))
         and r['int8_launches'] == r['collectives'] == 0, 'not a model run')
    need(r['source'] == PINS['p194a_qk.py'] and r['gate_sha256'] ==
         '446d6d3c50f2b7bc28c0edbf1d4cf587271bff4cc27ba9ece0e51f5741251289', 'source binding')
    need(r['shape'] == [12992,128,12990] and r['pairs_per_pass'] == 12992*12990, 'head geometry')
    need(r['witness'] == [128000., 1. + 2**-12] and r['input_sha256'] == fixture_hashes(), 'inputs')
    # Exact bound for this particular construction, not a general activation test.
    tiny = Fraction(1, 1 << 28)
    tail = Fraction(120, 1024)
    q, k = Fraction(1267,64), 376
    expected = q*k + tail
    cs2 = (q*q + tail + 7*tiny)*(k*k + tail + 7*tiny)
    cap = 16384*(1-Fraction(272, 1<<23)) - Fraction(272, 1<<126)
    p = r['proof']
    need(p['limit'] == 16384 and p['cs_pass'] is True and p['l1_pass'] is False and
         Fraction(p['expected_abs']) == expected and Fraction(p['cs_squared_exact']) == cs2 and
         Fraction(p['cap_exact']) == cap and expected**2 <= cs2 <= cap**2 and
         Fraction(p['l1_raw']) == 3*q*k + tail + 5*tiny > cap, 'fixture envelope')
    digest = sha256(json.dumps([[-float(expected),float(expected)]]*13).encode()).hexdigest()
    legs = r['legs']
    need(set(legs) == {'warm_A','warm_B','A1','A2','B1','B2','R1','R2'}, 'leg list')
    for key,leg in legs.items():
        need(leg['tiles'] == 13 and leg['min'] == -expected and leg['max'] == expected and
             leg['extrema_sha256'] == digest, 'extrema '+key)
        need(leg['d2h_bytes'] == (104 if 'B' in key else 12992*12990*4), 'readback '+key)
        need(math.isfinite(leg['wall_s']) and leg['wall_s'] > 0, 'timing '+key)
    medians = {k:median(legs[k+i]['wall_s'] for i in '12') for k in 'ABR'}
    need(medians == r['median_s'], 'median')
    need(r['d2h'] == sum(x['d2h_bytes'] for x in legs.values()) + 16*16*4 and
         r['h2d'] == 2*128*(12992+12990+32), 'total DMA')
    need(r['submits'] == {'Mm':105,'Max':39,'Min':39} and r['fences'] == 105, 'ACLNN calls')
    need(0 < r['workspace_max'] <= 128 << 20 and r['alloc_bytes'] <= 512 << 20, 'allocation')
    return {'scope':'diagnostic only: synthetic single-head QK extrema', 'median_s':medians,
            'sample_count_per_leg':2, 'd2h_B_bytes':104, 'full_model_timing':False}


def verify():
    blobs = {name:(HERE/name).read_bytes() for name in PINS}
    for name, data in blobs.items():
        need(sha256(data).hexdigest() == PINS[name], 'pin '+name)
    return reconcile(json.loads(blobs[RECEIPT]))


if __name__ == '__main__':
    print(json.dumps(verify(), sort_keys=True))
