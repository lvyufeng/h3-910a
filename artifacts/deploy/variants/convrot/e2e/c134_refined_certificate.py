"""C134: separately reviewed pre-centering domain certificate with a finer extrema partition.

Same 16384 limit, same D=128, same 1024-row slabs, same scaled Q, same sealed C79/C109 attention
kernels and the same nonnegative-product arithmetic as C92. The frozen C92 object is called first
and is never edited. Only when C92's per-head channel/tile bound exceeds 16384 does this object
refine the *bound* for the same live operands:

  * per-head channel bound (C92 formula, exact rationals on Half channel maxima);
  * if that exceeds 16384: a one-sided bound via a nonnegative wide Cube reduction
    max_i sum_d |Q_id| * max_j |K_jd| (and the transposed side), computed on device;
  * if both one-sided bounds still exceed 16384: all 13 query-slab nonnegative maxima.

The observed FP32 reduction y is turned into an upper bound on the exact nonnegative sum S with
the same 272-round FP32 accumulation model as C92, applied in both directions, plus the Half-flush
term (c124_abs_envelope.ceiling). The resulting exact-rational upper bound is compared with 16384
exactly and rounded upward once. No measured signed score is accepted as a certificate, no score
matrix is read back, and no kernel or payload changes. Fail closed: an unresolved head raises and
leaves certified=False in the report.

Callers must already have checked finiteness, device, width, stream and Half operand identity.
This object performs no FA launch and returns no tensor to a model.
"""
from __future__ import annotations
import math
import re
import struct

if __package__:
    from . import c92_certified_domain as base, c124_abs_envelope as env
else:
    import c92_certified_domain as base, c124_abs_envelope as env

need = env.need
LIMIT = base.LIMIT_QK
D, N, LIVE, HEADS, TILE = env.D, env.N, env.LIVE, env.HEADS, env.TILE
UNIT = base.UNIT
SLABS = tuple(a for a, _ in env.TILES)
PROOF_KEYS = frozenset(('method', 'upper', 'reductions', 'query_tiles', 'rows', 'live', 'passed'))
REPORT_KEYS = frozenset(('method', 'certified', 'limit', 'rows', 'live', 'heads', 'legacy_global',
                         'scaled_q_max', 'live_k_max', 'cube_upper', 'worst_head', 'unresolved',
                         'evidence', 'coarse', 'extra_extrema_d2h_bytes'))
COARSE_SIDE_D2H = 26 * D * 4
EXTRAS = re.compile('[1-9][0-9]{0,26}')


def channel_proof(exact_units2):
    """C92's own exact per-head channel bound as a proof row (only if it certifies)."""
    coarse = base.cube_bound(int(exact_units2))
    need(coarse <= LIMIT, 'channel bound does not certify')
    return dict(method='channel', upper=base.upfloat(coarse), passed=True,
                rows=N, live=LIVE, reductions=[], query_tiles=0)


def _observed(value):
    need(type(value) is float and math.isfinite(value) and value >= 0, 'invalid reduction')
    need(struct.unpack('<f', struct.pack('<f', value))[0] == value, 'inexact FP32 reduction')
    need((value * UNIT ** 2).is_integer(), 'reduction off the Half-product lattice')
    return value


def _entry(value, rounded, qmax, kmax):
    y = _observed(value)
    exact = env.ceiling(y, qmax, kmax)
    need(type(rounded) is float and rounded == env.upward(exact), 'entry upper')
    return exact


def verify_proof(qmax, kmax, exact_units2, proof):
    """Exact-rational re-derivation of one head's proof row. Returns its decision."""
    need(type(qmax) is float and type(kmax) is float, 'head maxima type')
    a = base.units(qmax)
    b = base.units(kmax)
    need(type(exact_units2) is str and EXTRAS.fullmatch(exact_units2) is not None, 'channel token')
    n = int(exact_units2)
    need((a + b + (D - 2) * 1024) * 1024 <= n <= D * a * b, 'channel sum outside extrema')
    coarse = base.cube_bound(n)
    need(type(proof) is dict and set(proof) == PROOF_KEYS, 'proof schema')
    need(type(proof['rows']) is int and proof['rows'] == N
         and type(proof['live']) is int and proof['live'] == LIVE, 'proof geometry')
    need(type(proof['passed']) is bool, 'proof decision type')
    need(type(proof['upper']) is float and math.isfinite(proof['upper']), 'proof upper')
    if coarse <= LIMIT:
        need(proof == channel_proof(n), 'channel proof differs from exact bound')
        return True
    method = proof['method']
    need(method in ('q', 'k', 'pairs'), 'refined proof method')
    rows = proof['reductions']
    need(type(rows) is list and all(type(e) is list and len(e) == 3 for e in rows), 'reduction rows')
    need(type(proof['query_tiles']) is int, 'query tile count type')
    if method == 'q':
        need(len(rows) == 1 and type(rows[0][0]) is str and rows[0][0] == 'q', 'q reductions')
        exact = _entry(rows[0][1], rows[0][2], qmax, kmax)
        need(proof['query_tiles'] == 0, 'q tiles')
        expected = env.upward(exact)
        need(proof['upper'] == expected and proof['passed'] is (exact <= LIMIT), 'q upper')
        need(proof['passed'] is True, 'q row cannot fail')
        return True
    if method == 'k':
        need(len(rows) == 2 and type(rows[0][0]) is str and rows[0][0] == 'q'
             and type(rows[1][0]) is str and rows[1][0] == 'k', 'k reductions')
        q_exact = _entry(rows[0][1], rows[0][2], qmax, kmax)
        need(q_exact > LIMIT, 'k refinement began after a passing q side')
        k_exact = _entry(rows[1][1], rows[1][2], qmax, kmax)
        need(k_exact <= LIMIT, 'k row cannot fail')
        expected = env.upward(k_exact)
        need(proof['query_tiles'] == 0, 'k tiles')
        need(proof['upper'] == expected and proof['passed'] is (k_exact <= LIMIT), 'k upper')
        return proof['passed']
    need(len(rows) == 2 + len(env.TILES), 'pair reductions')
    for i, tag in ((0, 'q'), (1, 'k')):
        need(type(rows[i][0]) is str and rows[i][0] == tag, 'pair side order')
        side = _entry(rows[i][1], rows[i][2], qmax, kmax)
        need(side > LIMIT, 'pair scan began after a passing side')
    observed = []
    for i, (lo, hi) in enumerate(env.TILES):
        e = rows[2 + i]
        need(type(e[0]) is int and e[0] == lo, 'pair slab start')
        observed.append(_entry(e[1], e[2], qmax, kmax))
    need(proof['query_tiles'] == len(env.TILES), 'pair tiles')
    # env.refine keeps the *observed* maxima; the exact bound is ceiling of the largest one.
    worst = max(rows[2 + i][1] for i in range(len(env.TILES)))
    exact = env.ceiling(worst, qmax, kmax)
    expected = env.upward(exact)
    need(proof['upper'] == expected and proof['passed'] is (exact <= LIMIT), 'pair upper')
    return proof['passed']


def verify_head(row):
    need(type(row) is dict and set(row) == {'head', 'qmax', 'kmax', 'channel_units2', 'proof'},
         'head row schema')
    need(type(row['head']) is int and 0 <= row['head'] < HEADS, 'head index')
    return verify_proof(row['qmax'], row['kmax'], row['channel_units2'], row['proof'])


def build_report(evidence, coarse):
    """Assemble the refined certificate from measured head rows and the frozen C92 refusal."""
    need(type(evidence) is list and len(evidence) == HEADS, 'head evidence count')
    need(all(type(z) is dict and z.get('head') == i for i, z in enumerate(evidence)), 'head order')
    passed = [verify_head(z) for z in evidence]
    unresolved = [i for i, ok in enumerate(passed) if not ok]
    uppers = [z['proof']['upper'] for z in evidence]
    largest = max(uppers)
    worst = uppers.index(largest)
    extra = 2 * D * 4 * HEADS + 4 * sum(len(z['proof']['reductions']) for z in evidence)
    return dict(method='refined_partition', certified=not unresolved, limit=LIMIT, rows=N, live=LIVE,
                heads=HEADS, legacy_global=coarse['legacy_global'], scaled_q_max=coarse['scaled_q_max'],
                live_k_max=coarse['live_k_max'], cube_upper=largest, worst_head=worst,
                unresolved=unresolved, evidence=evidence, coarse=dict(coarse),
                extra_extrema_d2h_bytes=extra)


def _check_coarse(coarse):
    keys = {'method', 'limit', 'legacy_global', 'scaled_q_max', 'live_k_max', 'cube_upper',
            'certified', 'extra_extrema_d2h_bytes', 'refined_heads', 'max_product_sum_units2',
            'worst_head', 'query_tile', 'key_tile', 'tile_rows', 'head_channel_worst_seen',
            'head_channel_upper_seen', 'examined_heads'}
    need(type(coarse) is dict and set(coarse) == keys, 'coarse refusal schema')
    need(coarse['certified'] is False and coarse['limit'] == LIMIT
         and coarse['method'] == 'per_head_channel_and_tiles' and coarse['tile_rows'] == TILE,
         'coarse refusal header')
    examined = coarse['examined_heads']
    refined = coarse['refined_heads']
    need(type(examined) is int and 1 <= examined <= HEADS, 'examined heads')
    need(type(refined) is int and 1 <= refined <= examined, 'refined heads')
    need(coarse['extra_extrema_d2h_bytes'] == 2 * D * 4 * examined + refined * COARSE_SIDE_D2H,
         'coarse extrema bytes')
    for key in ('worst_head', 'head_channel_worst_seen'):
        need(type(coarse[key]) is int and 0 <= coarse[key] < examined, 'coarse head index')
    for key in ('query_tile', 'key_tile'):
        need(type(coarse[key]) is int and 0 <= coarse[key] < len(env.TILES), 'coarse tile index')
    token = coarse['max_product_sum_units2']
    need(type(token) is str and EXTRAS.fullmatch(token) is not None, 'coarse worst sum token')
    n = int(token)
    need(n <= D * 65504 * 65504 * UNIT ** 2, 'coarse sum above Half range')
    need(coarse['cube_upper'] == base.upfloat(base.cube_bound(n))
         and coarse['cube_upper'] > LIMIT, 'coarse upper')
    need(type(coarse['head_channel_upper_seen']) is float
         and math.isfinite(coarse['head_channel_upper_seen'])
         and coarse['head_channel_upper_seen'] >= coarse['cube_upper'],
         'coarse channel upper')
    for key in ('legacy_global', 'scaled_q_max', 'live_k_max'):
        need(type(coarse[key]) is float and math.isfinite(coarse[key]) and coarse[key] >= 0,
             'coarse scalar')


def verify_report(report):
    """Full offline verification of a refined row. Recomputes every bound exactly."""
    need(type(report) is dict and set(report) == REPORT_KEYS, 'refined report schema')
    need(report['method'] == 'refined_partition' and report['limit'] == LIMIT
         and report['rows'] == N and report['live'] == LIVE and report['heads'] == HEADS,
         'refined report header')
    _check_coarse(report['coarse'])
    for key in ('legacy_global', 'scaled_q_max', 'live_k_max'):
        need(report[key] == report['coarse'][key], 'refined scalar snapshot')
    evidence = report['evidence']
    need(type(evidence) is list and len(evidence) == HEADS, 'evidence count')
    need(all(type(z) is dict and z.get('head') == i for i, z in enumerate(evidence)), 'head order')
    passed = [verify_head(z) for z in evidence]
    unresolved = [i for i, ok in enumerate(passed) if not ok]
    need(report['unresolved'] == unresolved, 'unresolved list')
    need(report['certified'] is (len(unresolved) == 0)
         and type(report['certified']) is bool, 'certified decision')
    uppers = [z['proof']['upper'] for z in evidence]
    largest = max(uppers)
    need(report['cube_upper'] == largest, 'largest upper')
    need(report['worst_head'] == uppers.index(largest), 'worst head')
    need(report['extra_extrema_d2h_bytes']
         == 2 * D * 4 * HEADS + 4 * sum(len(z['proof']['reductions']) for z in evidence),
         'refined extrema bytes')
    return True


def _refused_base(report, exc):
    return (str(exc).startswith('uncertified C79 domain before raw launch:')
            and report.get('certified') is False)


def certify(t, scaled, k, auth, report, *, live, wide, check=None, prepare=None):
    """Same ABI/report entry point as c92_certified_domain.certify.

    First runs the frozen C92 certificate untouched. If it certifies, the report is exactly the
    C92 report. If it refuses with the known pre-launch message, the finer partition is computed
    on the same live operands and replaces the report content (keeping the C92 refusal snapshot
    under 'coarse'). Raises ValueError with an explicit refined refusal when any head stays
    unresolved, leaving certified=False in the report.
    """
    need(type(live) is int and live == LIVE and isinstance(report, dict), 'refined ABI')
    need(scaled.shape == k.shape and scaled.ndim == 4 and scaled.shape[0] == 1
         and scaled.shape[-1] == D and 0 < live <= k.shape[2]
         and scaled.dtype == k.dtype == t.float16 and scaled.device == k.device, 'QK bank ABI')
    need(tuple(scaled.shape) == (1, HEADS, N, D), 'refined geometry')
    need(auth() is True, 'expired before refined domain')
    try:
        base.certify(t, scaled, k, auth, report, live=live)
        return False
    except ValueError as exc:
        if not _refused_base(report, exc):
            raise
    coarse = dict(report)
    if check is None:
        def check():
            need(auth() is True, 'expired inside refined domain proof')
    if prepare is not None:
        prepare()
    wide._runtime(t, auth)
    evidence = []
    for h in range(HEADS):
        check()
        qh = scaled[0, h]
        kh = k[0, h]
        cq = base.maxima(qh, N)
        ck = base.maxima(kh, live)
        need(len(cq) == len(ck) == D, 'channel maxima shape')
        exact = base.channel_total(cq, ck)
        qmax = float(max(cq))
        kmax = float(max(ck))
        if base.cube_bound(exact) <= LIMIT:
            proof = channel_proof(exact)
        else:
            kt = kh[:live].T.contiguous()
            a = qh.abs()
            bt = kt.abs()

            def largest(left, right):
                z = wide._mm(t, left, right)
                need(bool(z.isfinite().all()) and bool((z >= 0).all()), 'invalid absolute product')
                return float(z.amax().item())

            def one(side):
                if side == 'q':
                    return largest(a, bt.amax(dim=1, keepdim=True).repeat(1, 16).contiguous())
                return largest(a.amax(dim=0, keepdim=True).repeat(16, 1).contiguous(), bt)

            def full(lo, hi):
                return largest(a[lo:hi], bt)

            proof = env.refine(qmax, kmax, one, full, check)
        evidence.append(dict(head=h, qmax=qmax, kmax=kmax, channel_units2=str(exact), proof=proof))
        check()
    report.clear()
    report.update(build_report(evidence, coarse))
    need(report['certified'], 'uncertified refined C79 domain before raw launch: head=%s method=%s '
         'upper=%s limit=16384' % (report['worst_head'],
                                   evidence[report['worst_head']]['proof']['method'],
                                   report['cube_upper']))
    return True
