"""Check decoded audio extent for a private A/V smoke, not for quality or E2E."""
from __future__ import annotations

import math


_MAX_GAP_S = 0.25


def _positive_real(name: str, value: int | float) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be finite and positive")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite and positive") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def audio_extent(*, frames: int, fps: int | float, sample_rate: int,
                 metadata_seconds: float, decoded_samples: int) -> float:
    """Return decoded per-channel sample duration, with all three extents checked.

    Use the actual aligned video frames, not requested seconds. Keep the smoke's
    inclusive 250 ms bound for each pair of video, stream metadata, and decoded
    audio duration. This does not inspect signal, synchronization, or content.
    """
    for name, count in (("frames", frames), ("sample_rate", sample_rate),
                        ("decoded_samples", decoded_samples)):
        if type(count) is not int or count <= 0:
            raise ValueError(f"{name} must be a positive integer")
    frame_rate = _positive_real("video fps", fps)
    declared_seconds = _positive_real("stereo stream metadata duration", metadata_seconds)
    try:
        video_seconds = frames / frame_rate
        decoded_seconds = decoded_samples / sample_rate
    except OverflowError as exc:
        raise ValueError("Aligned video and decoded stereo durations must be finite and positive") from exc
    if not all(math.isfinite(t) and t > 0 for t in (video_seconds, decoded_seconds)):
        raise ValueError("Aligned video and decoded stereo durations must be finite and positive")
    for observed, reference, role, compared_to in (
        (declared_seconds, video_seconds, "Stereo stream metadata", "aligned video"),
        (decoded_seconds, video_seconds, "Decoded stereo audio", "aligned video"),
        (decoded_seconds, declared_seconds, "Decoded stereo audio", "stream metadata"),
    ):
        if abs(observed - reference) > _MAX_GAP_S:
            raise ValueError(f"{role} duration differs from the {compared_to} by over 250 ms")
    return decoded_seconds
