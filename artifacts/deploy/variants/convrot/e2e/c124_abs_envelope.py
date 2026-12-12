"""C124 diagnostic: bound partial QK sums without relying on cancellation.

The caller must already have checked finiteness, device, width, stream & Half
operand identity. This module performs no FA launches and returns no output to a
model. Diagnostic-only; no change to the frozen C92/C123 gates.

For a head let A=|scaled Q|, B=|live K|, cA/cB = column maxima. Then
 max_ij sum_d A_id B_jd <= max_i sum_d A_id cB_d
                        <= sum_d cA_d cB_d,
likewise exchanging A,B. If both one-sided bounds are too loose, compute the
full nonnegative product in query slabs, retaining just per-slab maxima.
Each bound covers every signed partial sum independent of reduction order.

As in C92 assume at most 272 FP32 rounds, per-round error <= 2^-23 relative
plus 2^-126, with true Half products (exact in FP32). For exact nonnegative
S, observed y, r=272*2^-23, t=272*2^-126:
  |y-S| <= (r*S+t)/(1-r)  =>  S <= ((1-r)*y+t)/(1-2*r).
Apply the inverse inequality to the diagnostic reduction, *then* C92's forward
inequality to the actual signed Cube. The intervening additive correction covers
a flushed Half on either or both sides in any channel, using the largest of
both operand maxima and the min-normal Half. All decisions are exact rational.
No assumption that different reductions round in the same direction.
"""
from fractions import Fraction
import math
import struct

D, N, LIVE, HEADS, TILE = 128, 12992, 12990, 56, 1024
LIMIT = 16384
R = Fraction(272, 1 << 23)
T = Fraction(272, 1 << 126)
FLOOR = Fraction(1, 1 << 14)
TILES = tuple((a, min(N, a + TILE)) for a in range(0, N, TILE))


def need(ok, why):
    if not ok:
        raise ValueError(why)


def _nonnegative(value, fmt):
    need(type(value) is float and math.isfinite(value) and 0 <= value <= (65504 if fmt=='e' else 2**40),
         'invalid finite reduction')
    need(struct.unpack('<'+fmt, struct.pack('<'+fmt, value))[0] == value, 'inexact reduction format')
    return Fraction.from_float(value)


def ceiling(observed, qmax, kmax):
    y = _nonnegative(observed, 'f')
    largest = max(_nonnegative(qmax, 'e'), _nonnegative(kmax, 'e'), FLOOR)
    exact_upper = ((1-R)*y + T)/(1-2*R) + D*FLOOR*largest
    return (exact_upper + T)/(1-R)


def upward(x):
    """Positive rational -> upward float, also on Python 3.7."""
    val = float(x)
    if Fraction.from_float(val) < x:
        bits, = struct.unpack('<Q', struct.pack('<d', val))
        return struct.unpack('<d',struct.pack('<Q', bits+1))[0]
    return val


def refine(qmax, kmax, one_side, full, check):
    """One head; callbacks evaluate on the current NPU operands, never samples.

    one_side=None selects an unconditional all-pair control. The only legal
    early exit is a complete one-sided proof on all rows of that operand.
    """
    _nonnegative(qmax, 'e'); _nonnegative(kmax, 'e')
    observations = []
    if one_side is not None:
        for side in ('q','k'):
            check()
            m = one_side(side)
            upper = ceiling(m, qmax, kmax)
            observations.append([side,m,upward(upper)])
            if upper <= LIMIT:
                check()
                return dict(passed=True, method=side, upper=upward(upper), reductions=observations,
                            query_tiles=0, rows=N, live=LIVE)
    for a,b in TILES:
        check()
        m = full(a,b)
        upper = ceiling(m,qmax,kmax)
        observations.append([a,m,upward(upper)])
    check()
    observed = max(s[1] for s in observations[-len(TILES):])
    upper = ceiling(observed,qmax,kmax)
    return dict(passed=upper<=LIMIT, method='pairs', upper=upward(upper), reductions=observations,
                query_tiles=len(TILES), rows=N, live=LIVE)
