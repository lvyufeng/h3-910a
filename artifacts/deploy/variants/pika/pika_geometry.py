#!/usr/bin/env python3
"""Faithful port of the pinned upstream ``pika_h3/core/geometry.py``.

Stdlib only: every formula here is shape arithmetic, so it must be testable
without torch. Values transcribed from the pinned source at
``Pika-Labs/Pika-H3-Flex@f961d7ed`` and cross-checked against the released
checkpoint's VAE configs (24 latent channels, spatial /16, 17n+5 frames,
32 audio channels at 40 latents/s, transformer patch (1, 2, 2)).
"""

from __future__ import annotations

import math

VIDEO_LATENT_CHANNELS = 24
VAE_SPATIAL_FACTOR = 16
VAE_FRAMES_PER_CHUNK = 17
VAE_LATENTS_PER_CHUNK = 5
PATCH_SIZE = (1, 2, 2)
CANVAS_MULTIPLE = VAE_SPATIAL_FACTOR * PATCH_SIZE[2]  # 32
FPS = 24
AUDIO_LATENT_CHANNELS = 32
AUDIO_CHANNELS = 2
AUDIO_SAMPLE_RATE = 32000
AUDIO_LATENTS_PER_SECOND = 40
AUDIO_HOP = AUDIO_SAMPLE_RATE // AUDIO_LATENTS_PER_SECOND  # 800
AUDIO_EXTERNAL_DIM = AUDIO_CHANNELS * AUDIO_LATENT_CHANNELS  # 64
TEXT_DIM = 5120
MAX_TEXT_TOKENS = 2048
KEYFRAME_NOISE_AUG = 0.999

# Modality tags: the packed sequence tags video rows 0, text rows 1, audio rows 2.
VIDEO_TAG = 0
TEXT_TAG = 1
AUDIO_TAG = 2


class GeometryError(ValueError):
    """A shape or duration cannot be produced by the released VAE geometry."""


def align_num_frames(num_frames: int) -> int:
    """Snap up to the next ``17 n + 5`` the video VAE encodes without padding."""
    num_frames = int(num_frames)
    if num_frames < 1:
        raise GeometryError(f"num_frames must be positive, got {num_frames}")
    while num_frames % VAE_FRAMES_PER_CHUNK != VAE_LATENTS_PER_CHUNK:
        num_frames += 1
    return num_frames


def align_num_frames_down(num_frames: int) -> int:
    """Largest ``17 n + 5`` that is <= num_frames (at least 5)."""
    num_frames = int(num_frames)
    if num_frames < VAE_LATENTS_PER_CHUNK:
        raise GeometryError(f"num_frames must be >= {VAE_LATENTS_PER_CHUNK}, got {num_frames}")
    n = (num_frames - VAE_LATENTS_PER_CHUNK) // VAE_FRAMES_PER_CHUNK
    return n * VAE_FRAMES_PER_CHUNK + VAE_LATENTS_PER_CHUNK


def video_latent_num_frames(num_frames: int) -> int:
    num_frames = int(num_frames)
    if num_frames % VAE_FRAMES_PER_CHUNK != VAE_LATENTS_PER_CHUNK:
        raise GeometryError(f"num_frames must be 17n+5, got {num_frames}")
    return (num_frames - VAE_LATENTS_PER_CHUNK) // VAE_FRAMES_PER_CHUNK * VAE_LATENTS_PER_CHUNK + 2


def audio_latent_num_frames(num_frames: int) -> int:
    return int(round(int(num_frames) / FPS * AUDIO_LATENTS_PER_SECOND))


def latent_hw(height: int, width: int) -> tuple[int, int]:
    height, width = int(height), int(width)
    if height % CANVAS_MULTIPLE or width % CANVAS_MULTIPLE:
        raise GeometryError(f"canvas must be a multiple of {CANVAS_MULTIPLE}, got {height}x{width}")
    return height // VAE_SPATIAL_FACTOR, width // VAE_SPATIAL_FACTOR


def rows_per_frame(latent_height: int, latent_width: int) -> int:
    return (int(latent_height) // PATCH_SIZE[1]) * (int(latent_width) // PATCH_SIZE[2])


def packed_token_count(
    *,
    num_text_tokens: int,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    num_keyframes: int = 0,
    reference_video_rows: int = 0,
    reference_audio_rows: int = 0,
) -> dict[str, int]:
    """Row budget of a packed document, split by role (upstream ``PackedTokenCount``)."""
    rpf = rows_per_frame(latent_height, latent_width)
    counts = {
        "text": int(num_text_tokens),
        "condition_video": int(num_keyframes) * rpf + int(reference_video_rows),
        "condition_audio": int(reference_audio_rows),
        "audio": int(num_audio_latents) * AUDIO_CHANNELS,
        "video": int(num_latent_frames) * rpf,
    }
    counts["total"] = (
        counts["text"]
        + counts["condition_video"]
        + counts["condition_audio"]
        + counts["audio"]
        + counts["video"]
    )
    return counts


def resolve_canvas_size(
    aspect_width: float,
    aspect_height: float,
    short_edge: int = 768,
    max_pixels: int = 768 * 1344,
    canvas_multiple: int = CANVAS_MULTIPLE,
    min_aspect_ratio: float = 0.25,
    max_aspect_ratio: float = 4.0,
) -> tuple[int, int]:
    """``(height, width)`` — the diffusers pipeline's ``resolve_canvas_size`` arithmetic."""
    aspect_width, aspect_height = float(aspect_width), float(aspect_height)
    if aspect_width <= 0 or aspect_height <= 0:
        raise GeometryError("aspect must be positive")
    ratio = aspect_width / aspect_height
    if not min_aspect_ratio <= ratio <= max_aspect_ratio:
        raise GeometryError(f"aspect ratio {ratio:g} outside [{min_aspect_ratio}, {max_aspect_ratio}]")
    if ratio >= 1.0:
        width, height = short_edge * ratio, float(short_edge)
    else:
        width, height = float(short_edge), short_edge / ratio
    area = width * height
    if area > max_pixels:
        scale = (max_pixels / area) ** 0.5
        width, height = width * scale, height * scale
    m = canvas_multiple
    return max(m, round(height / m) * m), max(m, round(width / m) * m)


def resolve_request_geometry(
    *,
    num_frames: int,
    num_text_tokens: int,
    keyframe_anchors: tuple[str, ...] = (),
    height: int | None = None,
    width: int | None = None,
    min_duration: float = 5.0,
    max_duration: float = 15.0,
) -> dict[str, int]:
    """Resolve every shape a packed request needs, mirroring the layout block's checks."""
    if num_text_tokens <= 0:
        raise GeometryError(f"num_text_tokens must be positive, got {num_text_tokens}")
    if num_text_tokens > MAX_TEXT_TOKENS:
        raise GeometryError(f"num_text_tokens {num_text_tokens} exceeds the {MAX_TEXT_TOKENS}-row ceiling")
    if (height is None) != (width is None):
        raise GeometryError("height and width must be passed together, or neither")
    if height is None:
        height, width = resolve_canvas_size(16, 9)
    if height % CANVAS_MULTIPLE or width % CANVAS_MULTIPLE:
        raise GeometryError(
            f"height and width must be multiples of {CANVAS_MULTIPLE}, got {height}x{width}"
        )
    aligned = align_num_frames(num_frames)
    duration = aligned / FPS
    if not min_duration <= duration <= max_duration:
        raise GeometryError(
            f"MiniMax-H3 generates between {min_duration} and {max_duration} s at {FPS} fps; "
            f"{num_frames} rounds up to {aligned} = {duration:.3f} s"
        )
    latent_height, latent_width = latent_hw(height, width)
    num_latent_frames = video_latent_num_frames(aligned)
    num_audio_latents = audio_latent_num_frames(aligned)
    for anchor in keyframe_anchors:
        if anchor not in ("first", "last"):
            raise GeometryError(f"keyframe anchor must be 'first' or 'last', got {anchor!r}")
    counts = packed_token_count(
        num_text_tokens=num_text_tokens,
        num_latent_frames=num_latent_frames,
        latent_height=latent_height,
        latent_width=latent_width,
        num_audio_latents=num_audio_latents,
        num_keyframes=len(keyframe_anchors),
    )
    return {
        "height": int(height),
        "width": int(width),
        "num_frames": int(aligned),
        "num_latent_frames": int(num_latent_frames),
        "latent_height": int(latent_height),
        "latent_width": int(latent_width),
        "num_audio_latents": int(num_audio_latents),
        "rows_per_frame": int(rows_per_frame(latent_height, latent_width)),
        "num_text_tokens": int(num_text_tokens),
        "num_keyframes": len(keyframe_anchors),
        "duration_seconds": float(duration),
        **{f"rows_{name}": value for name, value in counts.items() if name != "total"},
        "rows_total": counts["total"],
    }


if __name__ == "__main__":
    import json

    print(json.dumps(resolve_request_geometry(num_frames=124, num_text_tokens=2043), indent=2))