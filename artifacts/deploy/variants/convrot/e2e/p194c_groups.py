"""P194C: conservative alternatives when both whole-head channel bounds are loose.

For a partition I_g of query rows let M_gd = max_{i in I_g} |Q_id|. Then
  sum_d |Q_id K_jd| <= sum_d M_gd |K_jd|   for every i in I_g, j live.
Taking the maximum over ALL g,j covers every pair and any signed partial sum.
Maxima of nonnegative Half values are exact except possible FTZ already charged
by C124. Use the original inverse+forward error enclosure on each trial, never
an uncorrected threshold. No inference about data locality or model outputs.
"""
if __package__:
    from . import c124_abs_envelope as env
else:
    import c124_abs_envelope as env

GROUPS = 16
PART = env.N // GROUPS


def grouping(mode):
    """View the same contiguous [N,D] tensor; no padding, gather or sorting."""
    env.need(PART * GROUPS == env.N == 12992, 'incomplete grouping')
    if mode == 'stripe':
        return (PART, GROUPS, env.D), 0
    if mode == 'span':
        return (GROUPS, PART, env.D), 1
    raise ValueError('unknown partition')


def refine(qmax, kmax, reduce, full, check):
    """New diagnostic only. `reduce` returns the global FP32 max of each full panel."""
    env._nonnegative(qmax, 'e')
    env._nonnegative(kmax, 'e')
    seen = []
    for method in ('q', 'stripe', 'span'):
        check()
        y = reduce(method)
        upper = env.ceiling(y, qmax, kmax)
        seen.append([method, y, env.upward(upper)])
        if upper <= env.LIMIT:
            check()
            return dict(passed=True, method=method, upper=env.upward(upper), reductions=seen,
                        query_tiles=0, rows=env.N, live=env.LIVE)
    # Never reject or admit solely because of loose panels. On a miss revert to
    # the original exhaustive nonnegative product, including the 704-row tail.
    result = env.refine(qmax, kmax, None, full, check)
    result['reductions'] = seen + result['reductions']
    return result
