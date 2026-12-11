"""Derive bounded facts about the C123 layer-49 certificate refusal from pinned receipts.

Usage: python -B -S analyze_c123_certificate.py (stdout JSON only). No target
access, hardware/framework import, model launch, or new benchmark.

Everything here is arithmetic on values already recorded in the committed C121
and C123 receipts plus the reviewed C92 constants. Nothing is projected onto a
model input, and no new bound is proposed as accepted. The question answered is
narrow: is a finer extrema partition a plausible remedy for the ONE refused site,
and what would it cost? The answer constrains the next preregistration; it does
not authorize one.
"""
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Reviewed C92 constants. These are pinned by C92_RUNNER inside
# c100_tail_precision.py; they are inputs to this analysis, never changes.
LIMIT_QK = 16384
D = 128
TILE = 1024
UNIT = 1 << 24
OPS = 272
N = 12992
LIVE = 12990
HEADS = 56

RECEIPTS = {
    'ts58_c121_20261210.json': 'dab4b857c3ab4b51d42bf10ad5a92441b1c9c2ceb62fcbe7086127bed19ea44b',
    'ts58_c123_20261210.json': '202c0e3a4cd0cd0eb31bac1df1aa848fe3ca1545a33eaafb2d98764a25fafc68',
    'walk-2.json': 'c5d7598e6b419bbfa3daffbf9b8a7f356720c49427d02f121db317baeea9a509',
}
SOURCES = {
    'c92_certified_domain.py': '32304e345bd66a10005dd476bf7f06f6356e56b4293c2c03dd5709a065051bdc',
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def pinned(path, expected):
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == expected, 'pin mismatch: ' + path.name)
    return raw


def cube_bound(n):
    """Exact rational copy of the reviewed bound. No float comparison."""
    return (Fraction(n, UNIT ** 2) + Fraction(OPS, 1 << 126)) / (1 - Fraction(OPS, 1 << 23))


def largest_certifying_n():
    """Largest integer absolute-product sum (units^2) whose bound is <= LIMIT_QK."""
    den = 1 - Fraction(OPS, 1 << 23)
    return math.floor((Fraction(LIMIT_QK) * den - Fraction(OPS, 1 << 126)) * UNIT ** 2)


def load(root=HERE):
    for name, h in SOURCES.items():
        pinned(root / name, h)
    out = {}
    for name, h in RECEIPTS.items():
        out[name] = json.loads(pinned(root / name, h))
    return out


def analyze(data):
    c121, c123, walk2 = (data[k] for k in ('ts58_c121_20261210.json', 'ts58_c123_20261210.json', 'walk-2.json'))
    need(c121['run_id'] == 'e2e20261210c121' and c121['completed'] is True, 'wrong C121 receipt')
    need(c123['run_id'] == 'e2e20261210c123' and c123['completed'] is False, 'wrong C123 receipt')
    need(c123['error_type'] == 'ValueError' and 'uncertified C79 domain' in c123['error'], 'C123 is not the certificate refusal')
    need(c123['actual_positive_model_returns'] == 2 and c123['sampler_updates'] == 2, 'unexpected C123 step count')

    s0 = c121['steps'][0]['walk']['layers']
    s1 = c121['steps'][1]['walk']['layers']
    s2 = walk2['layers']
    need(len(s0) == len(s1) == len(s2) == 50, 'incomplete layer records')

    refused = s2[49]
    need(refused['domain']['certified'] is False, 'layer 49 is not the refused site')
    # Pre-launch refusal: no kernel work and no output exist for this layer.
    for absent in ('successful_int8_launches', 'output_sha256', 'backend'):
        need(absent not in refused, 'refused layer unexpectedly ran: ' + absent)
    need(refused['input_sha256'] == s2[48]['output_sha256'], 'broken residual chain at the refused site')

    d0, d1, d2 = s0[49]['domain'], s1[49]['domain'], refused['domain']
    nmax = largest_certifying_n()

    def site(d):
        n = int(d['max_product_sum_units2'])
        bound = cube_bound(n)
        return {
            'method': d['method'],
            'worst_head': d.get('worst_head'),
            'query_tile': d.get('query_tile'),
            'key_tile': d.get('key_tile'),
            'scaled_q_max': d['scaled_q_max'],
            'live_k_max': d['live_k_max'],
            'max_product_sum_units2': n,
            'cube_upper': float(bound),
            'certifies': bound <= LIMIT_QK,
            'fraction_of_largest_certifying_n': float(Fraction(n, nmax)),
            'headroom_to_limit': LIMIT_QK - float(bound),
        }

    sites = {'step0': site(d0), 'step1': site(d1), 'step2': site(d2)}
    need(sites['step0']['certifies'] and sites['step1']['certifies'], 'replayed steps must certify')
    need(sites['step2']['certifies'] is False, 'step 2 must be the refusal')
    need(sites['step0']['max_product_sum_units2'] < sites['step1']['max_product_sum_units2']
         < sites['step2']['max_product_sum_units2'], 'bound is not monotone')

    # Tiling gain actually measured at the refused site.
    whole = d2['head_channel_upper_seen']
    tiled = d2['cube_upper']
    need(tiled < whole, 'tiling did not tighten')
    tiling_gain = (whole - tiled) / whole
    reduction_needed = 1 - LIMIT_QK / tiled

    # How much the certificate's own cost model charges for finer partitions.
    ladder = []
    for t in (1024, 512, 256, 128, 64, 32, 16):
        qt, kt = math.ceil(N / t), math.ceil(LIVE / t)
        ladder.append({'tile_rows': t, 'query_tiles': qt, 'key_tiles': kt, 'tile_pairs_per_head': qt * kt,
                       'refined_head_extra_d2h_bytes': (qt + kt) * D * 4})

    # The per-row Q extrema that a tighter bound would need are already resident
    # on device; only the maxima leave it, so a device-side reduction adds no
    # per-row host traffic. Charging D2H of raw Q would be a different, far
    # more expensive design and is NOT what the current code does.
    per_head_whole_d2h = 2 * D * 4
    receipt_d2h = d2['extra_extrema_d2h_bytes']
    modelled = d2['examined_heads'] * per_head_whole_d2h + (math.ceil(N / TILE) + math.ceil(LIVE / TILE)) * D * 4
    need(modelled == receipt_d2h, 'D2H cost model does not reproduce the receipt')

    # Every other layer, over all three real steps.
    others = []
    for rows in (s0, s1):
        others += [(i, r['domain']['cube_upper']) for i, r in enumerate(rows[:49])]
    others += [(i, r['domain']['cube_upper']) for i, r in enumerate(s2[:49]) if 'domain' in r]
    worst_other = max(v for _, v in others)
    worst_other_layer = max(others, key=lambda x: x[1])[0]

    kmax = [r['domain']['live_k_max'] for r in s1]
    outliers = sorted(((v, i) for i, v in enumerate(kmax) if v > 64), reverse=True)

    return {
        'kind': 'offline reanalysis of existing receipts; no new execution, kernel or benchmark',
        'receipt_sha256': RECEIPTS,
        'operation_source_sha256': {k + '.py': v for k, v in SOURCES.items()},
        'reviewed_c92_constants': {'LIMIT_QK': LIMIT_QK, 'D': D, 'TILE': TILE, 'UNIT': UNIT, 'OPS': OPS,
                                   'rows': N, 'live_keys': LIVE, 'heads': HEADS,
                                   'frozen': 'pinned as C92_RUNNER in c100_tail_precision.py'},
        'largest_certifying_product_sum_units2': nmax,
        'layer49_sites': sites,
        'growth': {
            'step1_over_step0': sites['step1']['max_product_sum_units2'] / sites['step0']['max_product_sum_units2'],
            'step2_over_step1': sites['step2']['max_product_sum_units2'] / sites['step1']['max_product_sum_units2'],
            'whole_head_step2_over_step1': whole / d1['cube_upper'],
            'scaled_q_max_step2_over_step1': d2['scaled_q_max'] / d1['scaled_q_max'],
            'note': 'the whole-head per-channel bound moved far more than the global scaled_q_max; '
                    'head 11 channel maxima grew, not the single global extremum',
        },
        'tiling_effect_at_refused_site': {
            'whole_head_bound': whole,
            'tile_refined_bound': tiled,
            'measured_tiling_gain_fraction': tiling_gain,
            'reduction_still_needed_fraction': reduction_needed,
            'needed_over_measured_gain': reduction_needed / tiling_gain,
            'interpretation': 'the only refinement step the reviewed code offers closed less than half the gap; '
                              'a single further halving would have to be roughly twice as effective',
        },
        'refinement_cost_model': {
            'per_head_whole_extrema_d2h_bytes': per_head_whole_d2h,
            'receipt_extra_extrema_d2h_bytes': receipt_d2h,
            'modelled_from_examined_heads': modelled,
            'matches_receipt': modelled == receipt_d2h,
            'ladder': ladder,
            'raw_q_d2h_if_charged_per_row_bytes': N * D * 4 * HEADS * 50,
            'note': 'a tighter bound needs per-row/per-tile Q extrema that are already resident on device; '
                    'only their maxima leave it. Charging raw per-row Q D2H describes a different and far '
                    'more expensive design than the current code.',
        },
        'other_layers': {
            'worst_cube_upper_layers_0_to_48': worst_other,
            'worst_layer_index': worst_other_layer,
            'margin_factor_below_limit': LIMIT_QK / worst_other,
            'layer49_over_worst_other': d1['cube_upper'] / worst_other,
            'live_k_max_outliers_above_64_step1': [{'layer': i, 'live_k_max': v} for v, i in outliers],
            'interpretation': 'layers 45, 48 and 49 are the only sites with live_k_max above 64; layer 49 is '
                              'the only one near the limit, and it is the only layer the certificate cannot '
                              'carry beyond two real steps',
        },
        'forward_projection_planning_only': {
            'method': 'geometric continuation of the measured step1->step2 whole-head ratio',
            'per_step_factor': whole / d1['cube_upper'],
            'projected_cube_upper': {f'step_{s}': whole * (whole / d1['cube_upper']) ** (s - 2) for s in range(3, 9)},
            'warning': 'planning arithmetic on two measured points, NOT a prediction of real activations and '
                       'NOT evidence that any step was run. Step 3 and beyond have no measured bound.',
        },
        'decision': {
            'finding': 'The refusal is one layer. Layers 0..48 keep at least a 4.20x margin over all three real '
                       'steps, while layer 49 alone is already past the limit at step 2 and grew at both measured '
                       'steps. The sealed INT8 attention path therefore cannot certify a full 49-evaluation '
                       'schedule for this request as the reviewed certificate stands.',
            'what_this_is_not': 'Not proof that a real score exceeded 16384. The C92 docstring states a loose '
                                'bound is an unresolved diagnostic, not a proof about the mathematical score.',
            'next_control': 'A separately reviewed certificate object with a finer extrema partition at this one '
                            'site, measured against the recorded layer-49 ingress f091ef2f...1bb5. It must not '
                            'edit c92_certified_domain.py, must not change TILE as a tuning knob, and must not '
                            'relax 16384.',
            'explicitly_ruled_out': [
                'routing layer 49 to the C100 dense path: the certificate runs before the backend branch in '
                'every route, so dense would meet the identical refusal',
                'loosening or clamping the bound: not authorized',
                'using the tiling ladder above as a result: it is a cost model, not a measurement',
            ],
        },
    }


def main():
    print(json.dumps(analyze(load()), sort_keys=True, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
