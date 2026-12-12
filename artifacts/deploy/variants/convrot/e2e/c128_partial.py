"""C128: scalar-only, sufficient tests for a signed partial QK sum.

No FA dispatch and no model data. Compatible with Python 3.7 (P194E).
Quantities here are independent enclosures, not predictions of Cube order.

If A bounds sum |q_i k_i| and P,N are the sums of respectively positive
and absolute negative products, every subset lies in [-N,P].  Thus a bound
on max(P,N) suffices *before* roundoff.  For a signed sum S, max(P,N) =
(sum |q_i k_i| + |S|)/2. Neither |S| alone nor a relative error tied to
|S| or max(P,N) is safe: the rounding error must use ALL absolute products.
"""
from fractions import Fraction as F
from math import isfinite
import struct

if __package__:
    from . import c124_abs_envelope as old
else:
    import c124_abs_envelope as old

need = old.need
D, UNIT = 128, 1 << 24
FLOOR, LIMIT = F(1, 1 << 14), 16384
R, T = F(272, 1 << 23), F(272, 1 << 126)
MAX_A = D * 65504**2
need((D, FLOOR, LIMIT, R, T) == (old.D, old.FLOOR, old.LIMIT, old.R, old.T), 'domain constants')


def _half(x):
    need(type(x) is float and isfinite(x) and abs(x) <= 65504 and
         struct.unpack('<e', struct.pack('<e', x))[0] == x, 'invalid signed Half extreme')
    return int(x * UNIT)


def _sides(lo, hi):
    # Using C92's min-normal floor in BOTH directions also covers a lost
    # subnormal when a max/min reduction or its input conversion flushes.
    x, y = _half(lo), _half(hi)
    need(x <= y, 'reversed endpoints')
    return max(1024,y), max(1024,-x)


def endpoints(qlo, qhi, klo, khi):
    """Exact integer reductions of four 128-word extrema, not a host GEMM."""
    need(all(len(x) == D for x in (qlo,qhi,klo,khi)), 'missing channels')
    pos = neg = total = 0
    for a,b,c,d in zip(qlo,qhi,klo,khi):
        qp,qn = _sides(a,b)
        kp,kn = _sides(c,d)
        pos += max(qp*kp,qn*kn)
        neg += max(qp*kn,qn*kp)
        total += max(qp,qn)*max(kp,kn)
    return total,pos,neg


def _error(a):
    # C92 forward enclosure: a + error(a) = (a + T)/(1-R).
    # A flushed Half term is a dropped summand (already a subset). For an
    # INVERSE signed measurement we separately charge all possible missing
    # terms; otherwise cancellation could make the inferred true |S| too low.
    need(type(a) is F and 0 <= a <= MAX_A, 'invalid total')
    return (R*a + T) / (1-R)


def direct(total,pos,neg):
    need(all(type(x) is int for x in (total,pos,neg)) and
         D*1024**2 <= min(pos,neg) <= max(pos,neg) <= total <= pos+neg,
         'inconsistent endpoint units')
    return F(max(pos,neg), UNIT**2) + _error(F(total, UNIT**2))


def combined(a, lo, hi, qmax, kmax):
    """All-pair |signed| and all-pair absolute cap may come from different pairs.

    The signed FP32 observation is another computation, not necessarily the
    same reduction as FA. Both inverse AND forward errors are charged. Never
    shrink an inconsistent observation to fit a claimed bound.
    """
    err = _error(a)
    need(type(qmax) is type(kmax) is float and qmax >= 0 and kmax >= 0, 'negative magnitude')
    max_operand = F(max(_half(qmax),_half(kmax),1024),UNIT)
    need(type(lo) is type(hi) is float and lo <= hi, 'invalid signed range')
    observed = max(old._nonnegative(abs(v),'f') for v in (lo,hi))
    need(observed <= a+err, 'signed measurement exceeds its absolute enclosure')
    signed = observed + err + D*FLOOR*max_operand
    return min(a, (a+signed)/2) + err


def diagnostic(qlo,qhi,klo,khi,scan,check,quick):
    """P194E synthetic one-head review. Not a replacement C124 observer.

    A/R always measure all 13 signed slabs. B may prove both directions
    directly. A failed signed scan or caller check is never caught or reused.
    """
    need(type(quick) is bool, 'unknown diagnostic mode')
    check()
    total,pos,neg = endpoints(qlo,qhi,klo,khi)
    a = F(total, UNIT**2)
    reported = direct(total,pos,neg)
    result = dict(units=[str(x) for x in (total,pos,neg)],
                  c92_upper=old.upward(a+_error(a)), endpoint_upper=old.upward(reported),
                  mode='endpoints', signed=[])
    if not quick or reported > LIMIT:
        qm = max(max(qhi), -min(qlo))
        km = max(max(khi), -min(klo))
        for i,j in old.TILES:
            check()
            lo,hi = scan(i,j)
            # Check every pair of reported extrema, not just the worst range.
            combined(a,lo,hi,qm,km)
            result['signed'].append([lo,hi])
        bounds = result['signed']
        need(len(bounds)==13, 'missing signed slabs')
        reported = combined(a,min(r[0] for r in bounds),max(r[1] for r in bounds),qm,km)
        result['mode'] = 'combined'
    check()
    result.update(upper=old.upward(reported), within=reported<=LIMIT)
    return result
