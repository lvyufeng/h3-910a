"""Exact DiT token geometry for the audited request, from the deployed stack's source.

The production stack is SGLang 0.5.23, and its MiniMax-H3 stages state the shape
math directly: frames snap to ``17n+5``, the video latent T is ``((frames-5)//17)*5+2``,
the video VAE compresses 16x spatially and 4x temporally, the audio latent runs at
40 Hz, and the patch size is ``[1,2,2]``. Applied to the audited request geometry
(800x448, 107 frames, 24 fps) that gives an exact, non-guessed token count, which
is what the throughput requirement in capacity_model.py needs.

Public source only: no weights, no device, no measurement.
"""
from __future__ import annotations

from fractions import Fraction

if __package__:
    from .capacity_model import FORWARDS_PER_CLIP, macs_per_token_forward
else:
    from capacity_model import FORWARDS_PER_CLIP, macs_per_token_forward

FPS = 24
SPATIAL_RATIO = 16
TEMPORAL_RATIO = 4
VIDEO_PATCH = (1, 2, 2)          # [t, h, w] from the official transformer config
AUDIO_LATENT_HZ = 40
CANVAS_MULTIPLE = 32

# Public source pins (fetched as metadata/source only; no tensor payload).
PINS = {
    'sglang_tag': 'v0.5.23',
    'time_request.py': 'cf2b25a8d328b2189fd8eb75e6ead68d8d363a00f3b3d63e4f3dec857dad3912',
    'packed_tokens.py': '5441c9c3eb183a7694902f093c0ec5c9ffcf4351b4f8c64011cc75a85aff29da',
    'official_video_vae_config_sha256': '3edd2cdd1ebc823c868be55ef917e1b3b8a398fde4d3150dae44a3bf05d9f627',
    'constants.py': '0b7978209dfad236d642f16ac1b2f6fd40a880d235e28e8a4568734818f5facd',
    'minimax_h3_video.py': '31dc06304212744c74568d214c49a9f646204e02ca73f4c018df1607a140e17f',
    'official_transformer_config_sha256': 'f619093a231fcfbcc3d035bec26c50ad864e7331a500d5c519f5045dc1e50458',
}
SEEN = {'width': 800, 'height': 448, 'frames': 107, 'fps': 24}


def _require(condition, code):
    if not condition:
        raise ValueError(code)


def align_frame_count(frame_count):
    """Snap frames up to the 17n+5 boundary, exactly as the deployed stack does."""
    if frame_count <= 0:
        return 1
    current = int(frame_count)
    return current + (5 - current) % 17


def video_latent_t(frame_count):
    if frame_count <= 5:
        return 2
    return ((int(frame_count) - 5) // 17) * 5 + 2


def frame_count_from_video_latent_t(latent_t):
    if latent_t == 1:
        return 1
    _require(latent_t >= 2 and (latent_t - 2) % 5 == 0, 'bad_latent_t')
    return 17 * ((int(latent_t) - 2) // 5) + 5


def audio_latent_t(duration_seconds):
    _require(duration_seconds > 0, 'bad_duration')
    return int(round(float(duration_seconds) * AUDIO_LATENT_HZ))


def latent_grid(width, height):
    """Video latent spatial grid before patchification."""
    _require(width % (SPATIAL_RATIO * VIDEO_PATCH[2]) == 0, 'width_not_patch_aligned')
    _require(height % (SPATIAL_RATIO * VIDEO_PATCH[1]) == 0, 'height_not_patch_aligned')
    return height // SPATIAL_RATIO // VIDEO_PATCH[1], width // SPATIAL_RATIO // VIDEO_PATCH[2]


def video_tokens(frame_count, width, height):
    latent_t = video_latent_t(align_frame_count(frame_count))
    rows, columns = latent_grid(width, height)
    return latent_t * rows * columns


def tokens(*, width, height, frames, fps=FPS):
    """Exact per-forward token count for a request geometry."""
    _require(fps > 0, 'bad_fps')
    aligned = align_frame_count(frames)
    duration = Fraction(aligned, int(fps))
    video = video_tokens(aligned, width, height)
    audio = audio_latent_t(float(duration))
    return {'width': width, 'height': height, 'frames': frames, 'aligned_frames': aligned,
            'fps': fps, 'duration_s': float(duration),
            'latent_t': video_latent_t(aligned),
            'latent_grid': list(latent_grid(width, height)),
            'video_tokens': video, 'audio_tokens': audio,
            'dit_tokens_excluding_text': video + audio,
            'text_tokens': None,
            'note': 'text tokens are added by the text stage and are not derived here'}


def required_tops(total_tokens, target_clip_s, forwards=FORWARDS_PER_CLIP):
    """Projection-only INT8 throughput needed for a clip time (2 ops per MAC)."""
    _require(total_tokens > 0 and target_clip_s > 0, 'bad_input')
    ops = 2 * int(total_tokens) * macs_per_token_forward() * forwards
    return Fraction(ops) / Fraction(target_clip_s)


def scenario_table(reference_clip_s=(120, 150, 180, 240)):
    """What the audited request needs at several candidate reference clip times."""
    geometry = tokens(**SEEN)
    total = geometry['dit_tokens_excluding_text']
    asc_peak = Fraction(512 * 10 ** 12)
    rows = []
    for clip in reference_clip_s:
        needed = required_tops(total, clip)
        rows.append({'reference_clip_s': clip,
                     'required_tops': float(needed),
                     'share_of_ascend910a_peak': float(needed / asc_peak)})
    return {'tokens': total, 'rows': rows}


def token_geometry_receipt():
    geometry = tokens(**SEEN)
    scenario = scenario_table()
    return {
        'schema': 'h3.convrot.token_geometry/v1',
        'derived_from': 'public SGLang v0.5.23 MiniMax-H3 stage source plus the audited request geometry',
        'pins': dict(PINS),
        'geometry': geometry,
        'requirement_at_audited_request': scenario,
        'public_inputs_reused': ['spatial_compression_ratio 16', 'temporal_compression_ratio 4',
                                 'patch_size [1,2,2]', '17n+5 frame snap',
                                 'video_latent_t = ((frames-5)//17)*5+2', 'audio latents at 40 Hz'],
        'not_claimable': [
            'token geometry is derived from public source, not observed in the 4090 log',
            'text tokens are excluded; the real forward is larger by the text length',
            'no measurement, throughput result or parity claim follows from this arithmetic',
        ],
    }