"""One lane's per-clip phases: what sits in HBM, what streams, and what it costs.

The deployment question is not only the DiT: a request also streams the 66.71 GB
Qwen3-VL text encoder and the VAEs through the same card. This module prices each
phase in bytes for the two DiT recipes (all-resident on a 32 GB card, or the
4090's ten-resident/forty-streamed), checks that the streamed encoder layer still
fits beside a resident DiT, and aggregates the traffic eight lanes imply.

Bytes and stated assumptions only. No bandwidth, latency or quality claim.
"""
from __future__ import annotations

from fractions import Fraction

if __package__:
    from . import hbm_budget as hbm
else:
    import hbm_budget as hbm

GB = 10 ** 9
FORWARDS_PER_CLIP = 50
TEXT_ENCODER_BYTES = 66_714_912_872
TEXT_ENCODER_SHARDS = 14
TEXT_ENCODER_MODEL_TYPE = 'qwen3_vl'
ASSUMED_ENCODER_LAYERS = 64          # assumption: not verified from the local config
AUDIO_VAE_BYTES = 605_429_308
DIT_PAYLOAD_BYTES = 20_970_284_192
VIDEO_VAE_BYTES_UNKNOWN = True
RESIDENT_RECIPE_BLOCKS = 10
STREAMED_PER_FORWARD = 15_494_380_800
CLIP_FLOOR_OPS = 2 * hbm.TOKENS * 19_267_584_000 * FORWARDS_PER_CLIP
CARD_DENSE_PEAK = {'ascend910a': 512_000_000_000_000, 'rtx4090': 660_600_000_000_000}


class PhaseError(ValueError):
    """Inconsistent phase plan, with a constant code."""


def _require(condition, code):
    if not condition:
        raise PhaseError(code)


def encoder_layer_bytes(layers=ASSUMED_ENCODER_LAYERS):
    _require(type(layers) is int and layers > 0, 'bad_layer_count')
    return Fraction(TEXT_ENCODER_BYTES, layers)


def phases(recipe='all_resident', encoder_layers=ASSUMED_ENCODER_LAYERS,
           video_vae_bytes=None):
    """Per-clip phases in order, each with residency and streamed bytes."""
    _require(recipe in ('all_resident', 'offload_10_40'), 'unknown_recipe')
    layer = encoder_layer_bytes(encoder_layers)
    dit_streamed = 0 if recipe == 'all_resident' else STREAMED_PER_FORWARD * FORWARDS_PER_CLIP
    vae_streamed = AUDIO_VAE_BYTES + (0 if video_vae_bytes is None else int(video_vae_bytes))
    return {
        'recipe': recipe,
        'phases': [
            {'name': 'text_encode', 'kept_on_card': [],
             'streamed_bytes': TEXT_ENCODER_BYTES,
             'max_single_resident': int(layer),
             'note': 'encoder layers stream one at a time'},
            {'name': 'dit_denoise',
             'kept_on_card': ['all 50 blocks'] if recipe == 'all_resident'
             else ['blocks 0-9'],
             'streamed_bytes': dit_streamed,
             'max_single_resident': 0 if recipe == 'all_resident'
             else STREAMED_PER_FORWARD,
             'note': f'{FORWARDS_PER_CLIP} forwards'},
            {'name': 'vae_decode', 'kept_on_card': [],
             'streamed_bytes': vae_streamed,
             'max_single_resident': 0,
             'note': 'audio VAE pinned; video VAE size unknown' if video_vae_bytes is None
                     else 'both VAEs'},
        ],
    }


def per_clip_traffic(recipe='all_resident', encoder_layers=ASSUMED_ENCODER_LAYERS,
                     video_vae_bytes=None):
    entries = phases(recipe, encoder_layers, video_vae_bytes)['phases']
    total = sum(entry['streamed_bytes'] for entry in entries)
    return {'recipe': recipe,
            'streamed_bytes_per_clip': total,
            'by_phase': {entry['name']: entry['streamed_bytes'] for entry in entries},
            'dit_share': float(Fraction(entries[1]['streamed_bytes'], total)) if total else 0.0,
            'encoder_share': float(Fraction(entries[0]['streamed_bytes'], total)) if total else 0.0}


def lane_round_eight(recipe='all_resident', lanes=8):
    _require(type(lanes) is int and lanes > 0, 'bad_lane_count')
    clip = per_clip_traffic(recipe)
    return {'lanes': lanes, 'recipe': recipe,
            'streamed_bytes_per_round': clip['streamed_bytes_per_clip'] * lanes,
            'streamed_bytes_per_clip': clip['streamed_bytes_per_clip'],
            'encoder_share': clip['encoder_share'], 'dit_share': clip['dit_share']}


def hbm_headroom(recipe='all_resident', encoder_layers=ASSUMED_ENCODER_LAYERS):
    """Does the streamed encoder layer fit beside what stays resident?"""
    budget = hbm.budget('ascend910a')
    layer = encoder_layer_bytes(encoder_layers)
    if recipe == 'all_resident':
        resident = budget['footprint_bytes'] - budget['reserved_bytes'] // 2
    else:
        resident = hbm.streamed_traffic_per_clip()['resident_footprint']
    return {'recipe': recipe, 'resident_bytes': int(resident),
            'capacity_bytes': hbm.HBM_CAPACITY['ascend910a'],
            'encoder_layer_bytes': int(layer),
            'headroom_after_resident_bytes': hbm.HBM_CAPACITY['ascend910a'] - int(resident),
            'fits': int(resident) + int(layer) <= hbm.HBM_CAPACITY['ascend910a']}


def clip_floor_seconds(card='ascend910a', efficiency=1.0):
    _require(card in CARD_DENSE_PEAK, 'unknown_card')
    _require(0 < efficiency <= 1, 'bad_efficiency')
    return Fraction(CLIP_FLOOR_OPS, int(CARD_DENSE_PEAK[card] * efficiency))


def lane_phases_receipt():
    all_resident = per_clip_traffic('all_resident')
    offloaded = per_clip_traffic('offload_10_40')
    return {
        'schema': 'h3.convrot.lane_phases/v1',
        'why': 'the DiT is not the only traffic: each request also streams a 66.71 GB text '
               'encoder through the same card, so the recipe comparison must include it',
        'pins': {'text_encoder_bytes': TEXT_ENCODER_BYTES,
                 'text_encoder_shards': TEXT_ENCODER_SHARDS,
                 'text_encoder_model_type': TEXT_ENCODER_MODEL_TYPE,
                 'audio_vae_bytes': AUDIO_VAE_BYTES,
                 'video_vae_bytes_unknown': VIDEO_VAE_BYTES_UNKNOWN,
                 'dit_payload_bytes': DIT_PAYLOAD_BYTES,
                 'forwards_per_clip': FORWARDS_PER_CLIP},
        'assumptions': {'assumed_encoder_layers': ASSUMED_ENCODER_LAYERS,
                        'video_vae_bytes': None,
                        'clip_floor_ops': CLIP_FLOOR_OPS,
                        'note': 'encoder layer count and video VAE size are not pinned locally'},
        'all_resident': all_resident,
        'offload_10_40': offloaded,
        'eight_lanes': {'all_resident': lane_round_eight('all_resident'),
                        'offload_10_40': lane_round_eight('offload_10_40')},
        'headroom': {'all_resident': hbm_headroom('all_resident'),
                     'offload_10_40': hbm_headroom('offload_10_40')},
        'clip_floor_s': {'at_full_peak': float(clip_floor_seconds('ascend910a', 1.0)),
                         'at_28_5_percent': float(clip_floor_seconds('ascend910a', 0.285)),
                         'formula': '2 * tokens * MACs_per_token_forward * 50 / (peak * efficiency)'},
        'not_claimable': ['byte arithmetic is not a bandwidth or latency measurement',
                          'encoder layer count and video VAE size are assumptions, not pins',
                          'no quality, acceptance or parity conclusion follows'],
    }