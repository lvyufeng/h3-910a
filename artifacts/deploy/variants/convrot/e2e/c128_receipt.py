"""Offline-only C124 review. No target imports, launch, permission or FA result.

The caller must supply *independently trusted* SHA256s, not hashes learned from
this packet. A valid hash binds what the worker recorded, not its provenance by
itself. Neither the target handoff age nor individual channel maxima nor the 13
signed ranges are saved. Their digests cannot be inverted to audit raw scores.
"""
from datetime import datetime, timedelta
from fractions import Fraction as F
import json
import math
from pathlib import Path
import re
import struct

if __package__:
    from . import c124_launch_plan as plan, round43_cases as cases
else:
    import c124_launch_plan as plan, round43_cases as cases

HERE = Path(__file__).resolve().parent
site, need, sha = plan.site, plan.source.need, plan.source.sha
# 93 reviewed flat files (including the C124 registry), five controllers and
# the two original receipts not already independently read by plan.prepare.
CLOSURE = '4962e3907df5ff57fa91caa6df79302e31ff5de18d287571e8eeac2b53eb7e65'
EXTRA = ('launch_round43.py', 'c124_launch_plan.py', 'c123_launch_plan.py',
         'c121_launch_plan.py', 'c112_launch_plan.py', 'ts58_c109_20261210.json',
         'ts58_c112_20261210.json')
UNIT, D, LIMIT = 1 << 24, 128, 16384
R, T = F(272, 1 << 23), F(272, 1 << 126)
SLOT = 387359520 - 4*72
STORE = 11*SLOT + (1025*8+16)*4 + 64
CAP = 20 << 30


def _wire(x):
    return (json.dumps(x, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()


def _same(got, expected, name):
    # Unlike Python equality this distinguishes 1, 1.0 and true, recursively.
    need(_wire(got) == _wire(expected), name)


def _pin(x):
    need(type(x) is str and re.fullmatch('[0-9a-f]{64}', x), 'SHA256 required')
    return x


def _parse(raw, pin, *, gate=False):
    need(type(raw) is bytes and 0 < len(raw) < (16385 if gate else 262144)
         and sha(raw) == _pin(pin), 'unbound original bytes')
    x = plan.source._object(raw)  # rejects duplicate keys
    need(raw == (json.dumps(x, allow_nan=False).encode() if gate else _wire(x)),
         'not launcher/worker JSON')
    return x


def _lineage():
    def read(name):
        return plan.source._read(HERE/name, 262144)
    for module in (cases, site, site.env, plan, plan.parent, plan.parent.prior, plan.source):
        need(Path(module.__file__).resolve().parent == HERE, 'unexpected controller origin')
    sources, _, _ = plan.prepare(cases, HERE)
    ledger = {**sources, **{n:sha(read(n)) for n in EXTRA}}
    need(len(sources) == 93 and sha(_wire(ledger)) == CLOSURE, 'C124 source closure')
    old, receipt, walks = site.history(read('execution-gate.json'), read('ts58_c123_20261210.json'),
                                       [read(f'walk-{i}.json') for i in range(3)])
    return sources, old, receipt, walks


def _handoff(g, sources, old):
    lease, clock = g['lease'], g['clock']
    need(set(lease) == set(old['lease']) and set(clock) == set(old['clock']) and
         tuple(g['sources']) == tuple(cases.files('c124')), 'gate schema')
    _same(g, dict(old, run_id=site.RUN, scope='convrot_ts58_card0_c124', sources=sources,
                  start_comment='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+site.COMMENT,
                  lease=dict(old['lease'], note='#30:'+site.RUN, claimed_at=lease['claimed_at'],
                             expires_at=lease['expires_at']), clock=clock), 'C124 registered handoff')
    boot, stamp = clock['target_boot_id'], clock['target_boottime_ns']
    need(re.fullmatch('[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}', boot) and
         type(stamp) is int and 0 < stamp < 2**63 and (boot != old['clock']['target_boot_id'] or
         stamp > old['clock']['target_boottime_ns']), 'boot or pre-C123 clock')
    start, end, now = map(datetime.fromisoformat, (lease['claimed_at'], lease['expires_at'],
                                                  clock['controller_verified_at']))
    # The controller sampled UTC *before* live(margin+8). The worker separately
    # checks boot age <=30 s and remaining >=2240 s; no age field is exported.
    need(all(dt.utcoffset() == timedelta(0) for dt in (start,end,now)) and
         end-start == timedelta(minutes=40) and datetime.fromisoformat(old['lease']['expires_at']) <= start <= now
         and end-now > timedelta(seconds=2248), 'invalid C124 lease window')


def _times(obj, *keys):
    xs = [obj[k] for k in keys]
    need(all(type(x) is float and 0 < x < 2100 for x in xs), 'invalid duration')
    return sum(xs)


def _walk(i, step, prior, raw, history):
    partial = i == 2
    key = 'partial_walk_sha256' if partial else 'walk_sha256'
    need(step[key] not in site.OLD_WALKS, 'recycled C123 walk')
    w = _parse(raw, step[key])
    rows = w['layers']
    need(type(rows) is list and len(rows) == 50, 'walk extent')
    expected = dict(history, input_and_scratch_s=w['input_and_scratch_s'], layers=rows)
    elapsed = _times(w, 'input_and_scratch_s')
    for j, row in enumerate(rows):
        if partial and j == 49:
            _same(row, dict(index=49, input_sha256=site.ENTRY), 'not a pre-FA stop')
            break
        ref = history['layers'][j]
        v = row['vector']
        # Only the unordered vector reference and clock may vary. Bind all
        # tree, dense, LSE, poison, actual/residual and *prior* vector hashes.
        a, rm = v['max_abs'], v['max_row_rrmse']
        need(type(a) is type(rm) is float and 0 <= rm <= .02 and
             0 <= a <= (.002+.005*65504)/(1-.005), 'vector oracle')
        vector = dict(max_abs=a, max_row_rrmse=rm, words=3328, violations=0, passed=True)
        _same(row, dict(ref, audit_s=row['audit_s'], vector=vector,
                        vector_reference_sha256=_pin(row['vector_reference_sha256'])), f'walk {i} layer {j}')
    layers = sum(_times(z, 'audit_s') for z in rows[:49 if partial else 50])
    linked = dict(prior, **{key:step[key]})
    if not partial:
        peak = w['peak_reserved']
        backbone = _times(w, 'backbone_including_oracles_s')
        wall = _times(w, 'wall_audited_s')
        need(type(peak) is int and STORE <= peak <= CAP and layers <= backbone and
             _times(w, 'layout_read_pack_s', 'h2d_submit_sync_s') <= backbone and
             elapsed+backbone+_times(w, 'heads_s') <= wall, 'walk accounting')
        expected.update({k:x for k,x in w.items() if k in history and k.endswith('_s')}, peak_reserved=peak)
        summary = {k:x for k,x in w.items() if k != 'layers'}
        linked.update(walk=dict(prior['walk'], **summary), audited_update_repack_s=step['audited_update_repack_s'])
        elapsed = wall + _times(step, 'audited_update_repack_s')
    else:
        elapsed += layers
    _same(w, expected, 'walk timing, heads or staging')
    _same(step, linked, 'linked walk, native transition or model clocks')
    return w, elapsed


def _budget(r, walks, elapsed, old):
    b = r['budget']
    entry, projected = _times(b, 'entry_elapsed_s'), _times(b, 'projected_from_start_s')
    boundary = _times(b, 'boundary_elapsed_s')
    base = old['budget']
    reserve = base['post_producer_walk_projection_s'][:]
    need(base['projected_from_entry_s'] < projected <= base['projected_from_entry_s']+entry < 2100,
         'entry projection')
    spent = entry + _times(r, 'producer_s', 'native_front_s')
    need(spent+34.+10.4+1.1*sum(reserve) < 2100, 'post-producer budget')
    spent += _times(r, 'store_setup_s')
    # C123 keeps the original four-walk reservation even though step 2 stops.
    for i, w in enumerate(walks[:2]):
        need(spent+10.+.1*(4-i)+1.1*sum(reserve[i:]) < 2100, 'walk projection')
        spent += elapsed[i]
        def rate(backend, default):
            xs = sorted(z['audit_s'] for z in w['layers'] if z['backend'] == backend)
            return xs[len(xs)//2] if xs else default
        a, b109 = rate('sealed-C79',3.0213), rate('sealed-C109-dual-limb',5.7065)
        tail = w['input_and_scratch_s']+w['heads_s']
        for j in range(i+1,4):
            reserve[j] = max(reserve[j], (37*a+13*b109 if j == 1 else 50*b109)+tail)
    remain = 10.2+1.1*sum(reserve[2:])
    _same(b, dict(base, entry_elapsed_s=entry, projected_from_start_s=projected,
                  boundary_elapsed_s=boundary, walk_projection_s=reserve,
                  remaining_projection_s=remain), 'reprojection drift')
    end = boundary + elapsed[2] + _times(r['diagnostic'], 'original_negative_s', 'audit_s', 'restored_negative_s')
    need(spent <= boundary and boundary+remain < 2100 and end < 2085 and end < _times(r,'wall_s'),
         'expired or overlapping stages')


def _up(x):
    f = float(x)
    return math.nextafter(f, math.inf) if F(f) < x else f


def _fp(x, fmt='f'):
    # A sum of FP16 products remains on the 2^-48 lattice after FP32 rounds.
    need(type(x) is float and math.isfinite(x) and (x*UNIT**2).is_integer() and
         struct.unpack('<'+fmt, struct.pack('<'+fmt,x))[0] == x, 'not a finite device scalar')
    return x


def _proof(row, negative):
    i, obs = row['head'], row['proof']['reductions']
    q, k = _fp(row['qmax'],'e'), _fp(row['kmax'],'e')
    token = row['channel_units2']
    need(q >= 0 and k >= 0 and type(token) is str and re.fullmatch('[1-9][0-9]{0,26}',token),
         'invalid maxima or channel sum')
    n = int(token)
    a,b = (max(int(x*UNIT),1024) for x in (q,k))
    need((a+b+(D-2)*1024)*1024 <= n <= D*a*b, 'impossible channel sum')
    coarse = (F(n,UNIT**2)+T)/(1-R)
    if i <= 11:
        need((coarse <= LIMIT) == (i < 11), 'changed C92 refinement prefix')
    if i == 11:
        need(_up(coarse) == negative['head_channel_upper_seen'] and
             n >= int(negative['max_product_sum_units2']), 'wrong head 11')
    need(type(obs) is list and len(obs) in (0,1,2,15), 'reduction count')
    reductions = []
    def reduce(tag):
        y = _fp(obs[len(reductions)][1])
        need(0 <= y <= coarse, 'absolute reduction outside channel bound')
        # Reverse the absolute Cube's rounding, account for flushed Half inputs,
        # then apply the signed Cube's *independent* forward error and ceil.
        exact = ((1-R)*F(y)+T)/(1-2*R) + D*max(F(q),F(k),F(1,16384))/16384
        upper = (exact+T)/(1-R)
        reductions.append([tag,y,_up(upper)])
        return upper
    method, bound = 'channel', coarse
    if bound > LIMIT:
        for method in ('q','k'):
            bound = reduce(method)
            if bound <= LIMIT:
                break
        else:
            method = 'pairs'
            bound = max(reduce(j) for j in range(0,12992,1024))
    if method == 'pairs':
        # Every complete pair also satisfies both one-sided inequalities; use
        # *upper* (not raw) values to allow independent FP32 reductions.
        pair_cap = min(reductions[0][2], reductions[1][2])
        if i == 11:
            pair_cap = min(pair_cap, negative['cube_upper'])
        need(max(z[1] for z in reductions[2:]) <= pair_cap, 'contradictory absolute slabs')
    # Each channel product occurs in *some* pair, not necessarily the same
    # pair. Even with Half flushing the largest corrected bound therefore
    # covers at least the mean channel contribution; signed cancellation
    # alone cannot establish (or refute) this check.
    caps = [bound, *(F(z[2]) for z in reductions[:2])]
    need(coarse <= D*min(caps), 'absolute result too small for measured channels')
    proof = dict(method=method, upper=_up(bound), passed=bound <= LIMIT, rows=12992, live=12990,
                 query_tiles=13 if method=='pairs' else 0, reductions=reductions)
    _same(row['proof'], proof, 'absolute proof or upward rounding')
    s = row['signed']
    lo,hi = _fp(s['minimum']), _fp(s['maximum'])
    cap = min(coarse, *caps)
    need(-cap <= lo <= hi <= cap, 'signed range contradicts envelope')
    pair = None
    if i == 11:
        pair = s['tile_8_7']
        limit = negative['cube_upper']
        need(-limit <= lo <= hi <= limit and type(pair) is list and len(pair)==2 and
             lo <= _fp(pair[0]) <= _fp(pair[1]) <= hi, 'signed tile 8/7')
        if method == 'pairs':
            need(max(map(abs,pair)) <= reductions[2+8][2], 'signed tile outside slab')
    _same(s, dict(tiles=13, minimum=lo, maximum=hi, tile_8_7=pair,
                  extrema_sha256=_pin(s['extrema_sha256'])), 'signed scan')
    _same(row, dict(head=i,channel_units2=token,qmax=q,kmax=k,proof=proof,signed=s), 'head schema')


def _diagnostic(d, negative):
    heads = d['heads']
    need(type(heads) is list and len(heads) == 56, 'all 56 heads required')
    for i,row in enumerate(heads):
        need(type(row['head']) is int and row['head']==i, 'head order')
        _proof(row,negative)
    need(max(z['qmax'] for z in heads) == negative['scaled_q_max'] and
         max(z['kmax'] for z in heads) == negative['live_k_max'], 'global QK mismatch')
    mem, peak = d['memory_before'], d['peak_reserved_walk']
    need(set(mem)=={'allocated','reserved','free','total'} and
         all(type(x) is int for x in (*mem.values(),peak)) and
         STORE <= mem['allocated'] <= mem['reserved'] <= peak <= CAP <= mem['total'] and
         (512<<20)+(3<<30) <= mem['free'] <= mem['total'] and
         mem['reserved']+(512<<20)+(3<<30) <= CAP, 'inconsistent memory')
    report = site.audit_heads(heads.__getitem__,lambda:None)
    report.update(original=negative, restored=negative, attention_enqueued=False,
                  memory_before=mem, peak_reserved_walk=peak,
                  **{k:d[k] for k in ('original_negative_s','audit_s','restored_negative_s')})
    _same(d, report, 'signed/absolute totals, rejection or restoration')
    return 'REVIEW_ONLY' if report['all_bounds_within_limit'] else 'UNRESOLVED'


def validate(gate: bytes, receipt: bytes, walks: list[bytes], *, gate_pin: str, receipt_pin: str):
    """Return only the original verified diagnostic, including unresolved heads."""
    try:
        need(type(walks) is list and len(walks)==3, 'need exactly three walk files')
        g, r = _parse(gate,gate_pin,gate=True), _parse(receipt,receipt_pin)
        sources, before, old, history = _lineage()
        _handoff(g,sources,before)
        need(type(r['steps']) is list and len(r['steps'])==3, 'wrong step count')
        ws, elapsed = zip(*(_walk(i,r['steps'][i],old['steps'][i],walks[i],history[i]) for i in range(3)))
        _budget(r,ws,elapsed,old)
        disposition = _diagnostic(r['diagnostic'],history[2]['layers'][49]['domain'])
        prefix = dict(int8=149*52+13, step_h2d_bytes=3*40*SLOT, complete_layers=149, final_qkv=13,
                      final_attention=0, poison_pairs_step2=49, step2_input=site.ENTRY)
        # C124 reuses C123.measure but not its main(), error path or admission fields.
        expected = {k:x for k,x in old.items() if k not in
                    ('admission_sha256','c121_original','error','error_type','location')}
        expected.update(run_id=site.RUN, prior_negative=site.OLD_RECEIPT, execution_gate_sha256=gate_pin,
                        completed=True, store_closed=True, phase='diagnostic_only_no_third_return',
                        disposition=disposition, prefix=prefix, **{k:r[k] for k in
                        ('steps','budget','diagnostic','producer_s','native_front_s','store_setup_s','wall_s')})
        _same(r, expected, 'incomplete C124 scope, runtime, request or staging')
        return r['diagnostic']
    except (TypeError, KeyError, IndexError, AttributeError, ArithmeticError, struct.error,
            RecursionError, OSError) as exc:
        raise ValueError('invalid C124 evidence') from exc
