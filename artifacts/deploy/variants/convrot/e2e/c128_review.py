"""C128: review scalar C124 evidence, never change the C124 worker or result.

With no arguments, print a conditional threshold for the known C123 refusal
using the pinned historical bytes. This is NOT an observation of a real score.

Given a private *copy* of the future five scalar evidence files, supply both
SHA256s from an independent attested readback. This command does not SSH,
transfer, launch, grant permission, resume an interrupted run, or emit a model
input. A passing bound alone does not authorize another FA or sampler call.
"""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path
import struct

if __package__:
    from . import c128_receipt as audit, c128_partial as guard
else:
    import c128_receipt as audit, c128_partial as guard

need, upward = guard.need, guard.old.upward
LIMIT, UNIT = guard.LIMIT, guard.UNIT


def _tile_cap(original):
    # C92 exhausts the entire 13x13 Cartesian product for a head BEFORE it
    # breaks. The saved winner is not a sample or a claim about heads 12..55.
    need((original['worst_head'], original['examined_heads'], original['query_tile'],
          original['key_tile'], original['refined_heads'], original['tile_rows']) ==
         (11,12,8,7,1,1024) and original['certified'] is False and original['limit']==LIMIT,
         'wrong C92 scope')
    a = F(int(original['max_product_sum_units2']), UNIT**2)
    need(upward(a+guard._error(a)) == original['cube_upper'] > LIMIT, 'old envelope drift')
    return a


def _threshold(a, qm, km):
    """Largest representable nonnegative FP32 extremum satisfying the proof.

    E=(r*A+t)/(1-r) and H=D*2^-14*max(qmax,kmax,2^-14).
    If A+E is too large, (A+m+E+H)/2 + E <= 16384 iff
    m <= 32768-A-3*E-H. No approximate decision at the discontinuity.
    """
    err = guard._error(a)
    if a+err <= LIMIT:
        return dict(mode='absolute_sufficient')
    threshold = 2*LIMIT-a-3*err-guard.D*guard.FLOOR*max(F(qm),F(km),guard.FLOOR)
    if threshold < 0:
        return dict(mode='requires_tighter_absolute_cap')
    as_float = lambda bits:struct.unpack('<f',struct.pack('<I', bits))[0]
    bits = struct.unpack('<I',struct.pack('<f',float(threshold)))[0]
    if F(as_float(bits)) > threshold:
        bits -= 1
    lo,hi = as_float(bits),as_float(bits+1)
    need(F(lo) <= threshold < F(hi) and
         guard.combined(a,-lo,lo,qm,km) <= LIMIT < guard.combined(a,-hi,hi,qm,km),
         'incorrect binary32 neighbors')
    return dict(mode='conditional_signed_max',last_sufficient=lo,next_insufficient=hi)


def historical():
    """Only the *conditional* C123 head 11 cutoff. Never a diagnosis of data."""
    _,_,receipt,walks = audit._lineage()
    original = walks[2]['layers'][49]['domain']
    a = _tile_cap(original)
    return dict(scope='C123 historical scalar constraint only', request_sha256=receipt['request_sha256'],
                refusal_receipt_sha256=audit.site.OLD_RECEIPT, head=11, step=2, layer=49,
                exact_tile_cap=str(a), c92_upper=original['cube_upper'],
                required_scope='ALL 12992 x 12990 pairs of head 11, not tile 8,7 alone',
                cutoff=_threshold(a,original['scaled_q_max'],original['live_k_max']),
                observed_signed_extrema=None, original_refusal_stands=True,
                third_return=False, production_admitted=False)


def _head(row, original):
    """After audit.validate, combine *only* all-pair bounds on this same head."""
    i = row['head']
    qm,km = row['qmax'],row['kmax']
    absolute = {'channel':F(int(row['channel_units2']), UNIT**2)}
    if i==11:
        absolute['all_tile_pairs'] = _tile_cap(original)
    reductions = row['proof']['reductions']
    def reverse(record):
        # C124.ceiling is a FORWARD Cube bound. Undo only that outer
        # margin using the original y, never the rounded 'upper' field.
        return guard.old.ceiling(record[1],qm,km)*(1-guard.R)-guard.T
    for rec in reductions[:2]:
        need(rec[0] in ('q','k'), 'one-sided reduction required')
        absolute[rec[0]] = reverse(rec)
    if len(reductions)>2:
        slabs = reductions[2:]
        need([r[0] for r in slabs]==[a for a,b in guard.old.TILES], 'incomplete absolute slabs')
        # A small maximum in just one of these slabs proves nothing about
        # the other 12. Only their maximum is global for this head.
        absolute['pairs'] = max(map(reverse,slabs))
    method = min(absolute,key=absolute.get)
    a = absolute[method]
    lo,hi = row['signed']['minimum'],row['signed']['maximum']
    combined = guard.combined(a,lo,hi,qm,km)
    original_bound = row['proof']['upper']
    reported = max(abs(lo),abs(hi))
    need(reported<=combined<=a+guard._error(a)<=F(original_bound), 'inconsistent evidence')
    return dict(head=i, prior_upper=original_bound, absolute_source=method,
                absolute_forward_upper=upward(a+guard._error(a)), signed_abs_observed=reported,
                joint_upper=upward(combined), cutoff=_threshold(a,qm,km), within=combined<=LIMIT)


def review(gate,receipt,walks,*,gate_pin,receipt_pin):
    diagnostic = audit.validate(gate,receipt,walks,gate_pin=gate_pin,receipt_pin=receipt_pin)
    rows = [_head(r,diagnostic['original']) for r in diagnostic['heads']]
    failed = [z['head'] for z in rows if not z['within']]
    outside = [z['head'] for z in rows if z['signed_abs_observed']>LIMIT]
    need(len(rows)==56 and set(outside)<=set(failed)<=set(diagnostic['unresolved']),
         'review coverage or downgrade')
    return dict(scope='C124 evidence review only', receipt_sha256=receipt_pin, gate_sha256=gate_pin,
                prior_unresolved=diagnostic['unresolved'], unresolved=failed,
                observed_wide_outside_limit=outside, heads=rows, limit=LIMIT,
                disposition='UNRESOLVED' if failed else 'REVIEW_ONLY',
                original_refusal_stands=True, third_return=False, production_admitted=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet',type=Path,help='absolute path to local C124 scalar packet')
    parser.add_argument('--gate-sha256')
    parser.add_argument('--receipt-sha256')
    args = parser.parse_args(argv)
    if all(v is None for v in vars(args).values()):
        report = historical()
    else:
        if not all(vars(args).values()):
            parser.error('packet and both independently verified pins required')
        root = args.packet
        need(root.is_absolute() and root.resolve()==root and root.is_dir(), 'noncanonical evidence root')
        read = audit.plan.source._read
        report = review(read(root/'execution-gate.json',16384),read(root/'receipt.json',262144),
                        [read(root/f'walk-{j}.json',262144) for j in range(3)],
                        gate_pin=args.gate_sha256, receipt_pin=args.receipt_sha256)
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    return int(report.get('disposition')=='UNRESOLVED')


if __name__=='__main__':
    raise SystemExit(main())
