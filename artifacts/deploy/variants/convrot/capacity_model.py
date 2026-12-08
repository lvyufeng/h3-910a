"""Bandwidth and throughput requirements for the eight-lane 910A deployment.

Derived only from the audited 4090 baseline receipt: the DiT's per-dtype payload
bytes, the 50-block structure, and the published offload recipe (10 resident
blocks, 40 streamed per forward, encoder and VAEs offloaded). This computes what
the 910A must sustain to match a 4090 clip time that has not been measured yet,
so every number here is a requirement or a sensitivity, never a result.

Only the quantised projections split exactly over the fifty blocks (four copies
per block); the remaining BF16/F16/F32/U8 payload is a whole-model total whose
per-block split the receipt does not give, so its contribution is reported as a
bound rather than folded into a single number.
"""
from __future__ import annotations

from fractions import Fraction

# Audited DiT receipt, artifacts/deploy/variants/convrot/ts133_baseline_20261207.json
DIT_FILE_BYTES = 20_970_379_616
HEADER_BYTES = 95_416
HEADER_FRAMING = 8 + HEADER_BYTES            # safetensors length prefix plus header
DIT_PAYLOAD = {'I8': 19_267_584_000, 'BF16': 1_597_634_048, 'F16': 87_284_736,
               'F32': 17_767_008, 'U8': 14_400}
PAYLOAD_TOTAL = sum(DIT_PAYLOAD.values())
BLOCKS = 50
I8_COPIES = 200                              # four quantised projections per block
PROJECTIONS_PER_BLOCK = I8_COPIES // BLOCKS
RESIDENT_BLOCKS = 10
STREAMED_BLOCKS = BLOCKS - RESIDENT_BLOCKS
FORWARDS_PER_CLIP = 50                       # 49 actual evaluations, 50 sigma boundaries
TEXT_ENCODER_BYTES = 66_714_912_872
AUDIO_VAE_BYTES = 605_429_308
LANES = 8
GB = 10 ** 9
# Public vendor peaks, used only to bracket the requirement, never as a verdict.
VENDOR_PEAK_TOPS = {'ascend910a_int8': 512, 'rtx4090_int8_dense': 660.6}


def _check():
    assert PAYLOAD_TOTAL + HEADER_FRAMING == DIT_FILE_BYTES, \
        (PAYLOAD_TOTAL + HEADER_FRAMING, DIT_FILE_BYTES)
    assert I8_COPIES == BLOCKS * PROJECTIONS_PER_BLOCK
    assert RESIDENT_BLOCKS + STREAMED_BLOCKS == BLOCKS
    assert DIT_PAYLOAD['I8'] % I8_COPIES == 0


def projection_bytes():
    """Bytes of one quantised projection (weight plus its per-channel scale)."""
    _check()
    return DIT_PAYLOAD['I8'] // I8_COPIES


def block_bytes():
    """Quantised-projection bytes of one block: four projections."""
    return projection_bytes() * PROJECTIONS_PER_BLOCK


def stream_bytes_per_forward():
    """Host-to-device bytes for the quantised weights of the forty streamed blocks."""
    return block_bytes() * STREAMED_BLOCKS


def stream_bytes_bounds():
    """Per-forward streamed bytes: exact lower bound and a conservative upper bound.

    The lower bound streams only the quantised projections. The upper bound also
    charges every non-quantised payload byte to the stream, which over-counts the
    whole-model tensors that never move per block.
    """
    low = stream_bytes_per_forward()
    return low, low + (PAYLOAD_TOTAL - DIT_PAYLOAD['I8'])


def stream_seconds(gbps, forwards=FORWARDS_PER_CLIP, upper_bound=False):
    """Serial streaming time; overlap with compute is a separate factor."""
    if gbps <= 0:
        raise ValueError('bandwidth must be positive')
    payload = stream_bytes_bounds()[1 if upper_bound else 0] * forwards
    return Fraction(payload) / Fraction(gbps) / GB


def required_gbps(target_clip_s, forwards=FORWARDS_PER_CLIP, overlap=0.0, upper_bound=False):
    """Sustained host-to-device bandwidth for streaming alone to fit the target.

    ``overlap`` is the fraction of streaming hidden behind compute: the default
    0.0 means fully exposed, 1.0 means fully hidden. Only the exposed part imposes
    a bandwidth requirement.
    """
    if not 0.0 <= overlap <= 1.0:
        raise ValueError('overlap must be within [0, 1]')
    if target_clip_s <= 0:
        raise ValueError('target must be positive')
    payload = stream_bytes_bounds()[1 if upper_bound else 0] * forwards
    exposed = Fraction(payload) * Fraction(1.0 - overlap) / GB
    return exposed / Fraction(target_clip_s)


def macs_per_token_forward():
    """Multiply-accumulates one token costs in one DiT forward.

    Every quantised projection contributes N*K products per token, so the sum
    over the two hundred copies is exactly the audited I8 element count.
    """
    _check()
    return DIT_PAYLOAD['I8']


def clip_macs(tokens, forwards=FORWARDS_PER_CLIP):
    if tokens <= 0:
        raise ValueError('token count must be positive')
    return tokens * macs_per_token_forward() * forwards


def required_tops(tokens, target_clip_s, forwards=FORWARDS_PER_CLIP):
    """Sustained INT8 ops/s for the projection work to fit in the target clip.

    Two ops per multiply-accumulate is the conventional TOPS accounting.
    """
    if target_clip_s <= 0:
        raise ValueError('target must be positive')
    return Fraction(2 * clip_macs(tokens, forwards)) / Fraction(target_clip_s)


def compute_s_per_forward(tokens, effective_tops):
    if effective_tops <= 0:
        raise ValueError('throughput must be positive')
    return Fraction(2 * tokens * macs_per_token_forward()) / Fraction(effective_tops)


def overlap_requirements(tokens, gbps, effective_tops, target_clip_s,
                         forwards=FORWARDS_PER_CLIP, upper_bound=False):
    """Perfect-pipelining bound: per forward the slowest stage sets the pace.

    Streaming and compute of one forward overlap fully, so the clip is at least
    ``forwards * max(stream_per_forward, compute_per_forward)``. The result names
    the binding stage for the given inputs instead of assuming one.
    """
    if gbps <= 0 or effective_tops <= 0:
        raise ValueError('bandwidth and throughput must be positive')
    budget = Fraction(target_clip_s) / forwards
    stream = stream_seconds(gbps, 1, upper_bound)
    compute = compute_s_per_forward(tokens, effective_tops)
    pace = max(stream, compute)
    return {'tokens': tokens, 'gbps': gbps, 'effective_tops': effective_tops,
            'stream_s_per_forward': float(stream),
            'compute_s_per_forward': float(compute),
            'budget_s_per_forward': float(budget),
            'pace_s_per_forward': float(pace),
            'binding_stage': 'stream' if stream >= compute else 'compute',
            'fits_target': pace <= budget,
            'clip_s_lower_bound': float(pace * forwards)}


def clips_per_hour(clip_s):
    if clip_s <= 0:
        raise ValueError('clip time must be positive')
    return Fraction(LANES * 3600) / Fraction(clip_s)


def required_clip_time(clips_per_hour_target):
    """Slowest allowed clip time that still meets a per-fleet clips/hour target."""
    if clips_per_hour_target <= 0:
        raise ValueError('target rate must be positive')
    return Fraction(LANES * 3600) / Fraction(clips_per_hour_target)


def sensitivity(link_gbps=(8, 12, 16, 20, 25), forwards=FORWARDS_PER_CLIP):
    """Streaming time per clip across plausible sustained link rates, both bounds."""
    rows = []
    for rate in link_gbps:
        rows.append({'gbps': rate,
                     'lower_bound_s_per_clip': float(stream_seconds(rate, forwards)),
                     'upper_bound_s_per_clip': float(stream_seconds(rate, forwards, True)),
                     'lower_bound_s_per_forward': float(stream_seconds(rate, 1))})
    return rows


def parity_requirements(reference_clip_s, tokens=None):
    """What matching an (unmeasured) reference clip time requires from the 910A side.

    Two independent conditions: the per-forward stream time and the per-forward
    projection time must each fit inside one fiftieth of the reference clip time.
    The token count is the measured production value; without it the compute
    condition can only be reported per token.
    """
    if reference_clip_s <= 0:
        raise ValueError('reference clip time must be positive')
    low, high = stream_bytes_bounds()
    budget = Fraction(reference_clip_s) / FORWARDS_PER_CLIP
    return {
        'reference_clip_s': float(reference_clip_s),
        'required_clip_s_for_rate_parity': float(reference_clip_s),
        'required_clip_s_for_p95_parity': float(reference_clip_s),
        'required_exposed_stream_gbps_lower_bound': float(
            required_gbps(reference_clip_s, overlap=0.0)),
        'required_exposed_stream_gbps_upper_bound': float(
            required_gbps(reference_clip_s, overlap=0.0, upper_bound=True)),
        'streamed_bytes_per_clip_lower_bound': low * FORWARDS_PER_CLIP,
        'streamed_bytes_per_clip_upper_bound': high * FORWARDS_PER_CLIP,
        'implied_clips_per_hour_at_reference': float(clips_per_hour(reference_clip_s)),
        'per_forward_budget_s': float(budget),
        'required_stream_gbps_with_perfect_overlap': float(
            Fraction(stream_bytes_bounds()[0]) / GB / budget),
        'required_tops_per_1000_tokens': float(
            required_tops(1000, reference_clip_s)),
        'required_tops_at_measured_tokens': (
            None if tokens is None else float(required_tops(tokens, reference_clip_s))),
        'vendor_peak_tops': dict(VENDOR_PEAK_TOPS),
    }


def requirements_receipt():
    """Deterministic receipt of the planning facts, with the unknowns named."""
    _check()
    low, high = stream_bytes_bounds()
    return {
        'schema': 'h3.convrot.capacity_requirements/v1',
        'derived_from': 'audited 4090 baseline receipt (ts133_baseline_20261207.json); no 910A measurement',
        'dit': {'file_bytes': DIT_FILE_BYTES, 'payload_bytes': PAYLOAD_TOTAL,
                'header_framing_bytes': HEADER_FRAMING,
                'payload_by_dtype': dict(DIT_PAYLOAD), 'blocks': BLOCKS,
                'quantised_copies': I8_COPIES,
                'projections_per_block': PROJECTIONS_PER_BLOCK,
                'projection_bytes': projection_bytes(),
                'block_bytes': block_bytes(),
                'resident_blocks': RESIDENT_BLOCKS, 'streamed_blocks': STREAMED_BLOCKS},
        'streaming': {'bytes_per_forward_lower_bound': low,
                      'bytes_per_forward_upper_bound': high,
                      'bytes_per_clip_lower_bound': low * FORWARDS_PER_CLIP,
                      'bytes_per_clip_upper_bound': high * FORWARDS_PER_CLIP,
                      'forwards_per_clip': FORWARDS_PER_CLIP,
                      'split_note': 'only the quantised projections split exactly over the fifty '
                                    'blocks; the remaining payload is a whole-model total, so the '
                                    'upper bound charges all of it to the stream'},
        'offloaded_components': {'text_encoder_bytes': TEXT_ENCODER_BYTES,
                                 'audio_vae_bytes': AUDIO_VAE_BYTES,
                                 'bytes_not_included_in_dit_numbers': True},
        'lanes': LANES,
        'compute': {
            'macs_per_token_forward': macs_per_token_forward(),
            'ops_per_token_forward': 2 * macs_per_token_forward(),
            'example_scenarios': [
                {'tokens': tokens, 'clip_macs': clip_macs(tokens),
                 'required_tops_for_150s': float(required_tops(tokens, 150)),
                 'share_of_ascend_peak_at_150s': float(
                     required_tops(tokens, 150)) / 1e12
                 / VENDOR_PEAK_TOPS['ascend910a_int8']}
                for tokens in (8_000, 12_000, 16_000, 20_000, 30_000)],
            'note': 'token counts are scenarios, not measured production values; vendor peaks are '
                    'public specifications, not sustained measurements',
        },
        'sensitivity_exposed': sensitivity(),
        'unknown_inputs_required_before_any_verdict': [
            'ts-58 sustained host-to-device bandwidth per card (PCIe generation/width and measured copy rate)',
            'ts-58 per-card INT8 throughput at the production token shapes',
            'measured 4090 clip time under the same eight-lane load (the baseline receipt explicitly has no measured clip time)',
            'overlap factor actually achievable between weight streaming and compute',
            'per-block split of the non-quantised payload (the receipt gives a whole-model total only)',
            'tokens per DiT forward in the production request geometry',
            'sustained effective INT8 TOPS on the 910A at those token shapes',
        ],
        'not_claimable': ['no throughput, latency, parity or quality result is implied by this model',
                          'the 910A has not run any of these numbers',
                          'a historical 4090 clip time is not a measured comparison baseline'],
    }