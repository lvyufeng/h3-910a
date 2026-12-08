"""Roofline floors for the projection work of one clip, on 4090 and on the 910A.

Two independent lower bounds per DiT forward: the bytes of INT8 weight that must
come out of HBM, and the multiply-accumulates that must be issued. Whichever is
larger is the floor for that forward. Everything here is arithmetic over the
audited weight bytes plus public vendor peaks; nothing was measured, and the
non-projection work (attention, norms, AdaLN, encoder, VAEs) is excluded, so a
real clip is always slower than these numbers.
"""
from __future__ import annotations

from fractions import Fraction

if __package__:
    from .capacity_model import FORWARDS_PER_CLIP, macs_per_token_forward
else:
    from capacity_model import FORWARDS_PER_CLIP, macs_per_token_forward

PROJECTION_WEIGHT_BYTES = 19_267_584_000
GB = 10 ** 9

# Public vendor numbers, used to bracket floors. They are specifications, not
# sustained measurements on either machine.
DEVICES = {
    'rtx4090': {'hbm_gbps': 1008.0, 'int8_tops_dense': 660.6, 'hbm_bytes': 24 * GB},
    'ascend910a': {'hbm_gbps': 1200.0, 'int8_tops_dense': 512.0, 'hbm_bytes': 32 * GB},
}


def _check():
    assert PROJECTION_WEIGHT_BYTES == macs_per_token_forward()
    assert PROJECTION_WEIGHT_BYTES == 19_267_584_000
    assert FORWARDS_PER_CLIP == 50


def _bytes_per_second(device):
    if device not in DEVICES:
        raise ValueError('unknown device')
    return Fraction(DEVICES[device]['hbm_gbps']) * 10 ** 9


def weight_read_s(device, forwards=FORWARDS_PER_CLIP):
    _check()
    if device not in DEVICES:
        raise ValueError('unknown device')
    return Fraction(PROJECTION_WEIGHT_BYTES * forwards) / _bytes_per_second(device)


def compute_s(device, tokens, forwards=FORWARDS_PER_CLIP):
    if device not in DEVICES:
        raise ValueError('unknown device')
    if tokens <= 0:
        raise ValueError('token count must be positive')
    ops = 2 * tokens * PROJECTION_WEIGHT_BYTES * forwards
    return Fraction(ops) / (Fraction(DEVICES[device]['int8_tops_dense']) * 10 ** 12)


def forward_floor_s(device, tokens):
    return max(Fraction(PROJECTION_WEIGHT_BYTES) / _bytes_per_second(device),
               Fraction(2 * tokens * PROJECTION_WEIGHT_BYTES) /
               (Fraction(DEVICES[device]['int8_tops_dense']) * 10 ** 12))


def clip_floor_s(device, tokens, forwards=FORWARDS_PER_CLIP):
    return forward_floor_s(device, tokens) * forwards


def implied_utilization(device, tokens, observed_clip_s):
    """Share of the vendor INT8 peak a measured clip time would imply."""
    if observed_clip_s <= 0:
        raise ValueError('observed clip time must be positive')
    floor = compute_s(device, tokens)
    return floor / Fraction(observed_clip_s)


def parity_utilization(tokens, reference_clip_s, device='ascend910a'):
    """Sustained INT8 needed for a reference clip time, as a share of the peak."""
    share = implied_utilization(device, tokens, reference_clip_s)
    return {'device': device, 'tokens': tokens, 'reference_clip_s': float(reference_clip_s),
            'required_fraction_of_vendor_peak': float(share),
            'required_tops': float(share * Fraction(DEVICES[device]['int8_tops_dense']))}


def floors_table(tokens_scenarios=(8_000, 12_000, 16_000, 20_000, 30_000)):
    rows = []
    for tokens in tokens_scenarios:
        rows.append({'tokens': tokens,
                     'rtx4090_clip_floor_s': float(clip_floor_s('rtx4090', tokens)),
                     'ascend910a_clip_floor_s': float(clip_floor_s('ascend910a', tokens)),
                     'ratio_910a_over_4090': float(clip_floor_s('ascend910a', tokens) /
                                                  clip_floor_s('rtx4090', tokens)),
                     'memory_floor_per_forward_s': float(
                         Fraction(PROJECTION_WEIGHT_BYTES) / _bytes_per_second('rtx4090'))})
    return rows


def roofline_receipt():
    _check()
    return {
        'schema': 'h3.convrot.roofline_floor/v1',
        'scope': 'projection work only: 200 INT8 quantised matrices per DiT forward, '
                 'excludes attention, norms, AdaLN, text encoder and VAEs',
        'inputs': {'projection_weight_bytes': PROJECTION_WEIGHT_BYTES,
                   'forwards_per_clip': FORWARDS_PER_CLIP,
                   'devices': {name: dict(spec, source='public vendor specification, not measured')
                               for name, spec in DEVICES.items()}},
        'memory_floor': {
            'per_forward_s': {name: float(Fraction(PROJECTION_WEIGHT_BYTES) /
                                         _bytes_per_second(name)) for name in DEVICES},
            'note': 'weight bytes divided by peak HBM bandwidth; with 19.3 GB of int8 weights '
                    'this is far below the compute floor at production token counts',
        },
        'floors': floors_table(),
        'reference_check': {
            'example_reference_clip_s': 150.0,
            'implied_utilization': {
                'rtx4090_at_20k_tokens': float(implied_utilization('rtx4090', 20_000, 150.0)),
                'ascend910a_at_20k_tokens': float(implied_utilization('ascend910a', 20_000, 150.0)),
            },
            'reading': 'a 150 s clip on this model is physically possible only if the projections '
                       'sustain roughly a third to a half of the vendor peak; the floor itself is '
                       'not a prediction and the historical 150 s figure is not a measured baseline',
        },
        'unknown_inputs': ['tokens per DiT forward in the production request geometry',
                           'sustained INT8 throughput on the 910A at those shapes',
                           'share of clip time spent outside the quantised projections',
                           'measured 4090 clip time under the same eight-lane load'],
        'not_claimable': ['no measured performance, no parity verdict, no quality claim',
                          'floors exclude non-projection work, so any real clip is slower',
                          'vendor peaks are specifications and may be unreachable'],
    }