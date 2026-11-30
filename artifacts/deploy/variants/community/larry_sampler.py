"""Larry v4's pinned dual-clock Euler sampler, no CUDA/Comfy dependency.

This is the legacy/standalone velocity contract in upstream generate.py: the
model returns video velocity and audio velocity * d(sigma_a)/d(sigma_v).
A modern ModelSamplingAV-normalized latent needs a DIFFERENT sampler. We reject
that contract rather than silently double-applying the audio clock.
"""
from __future__ import annotations
import math

CONTRACT = "video-velocity/audio-velocity-times-slope"


def shift_sigma(u, shift):
    return shift * u / (1.0 + (shift - 1.0) * u)


def time_shift_sigma(sigma, from_shift=12.0, to_shift=3.0):
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def time_shift_slope(sigma, from_shift=12.0, to_shift=3.0):
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return (to_shift * (1.0 + (from_shift - 1.0) * base) ** 2) / (
        from_shift * (1.0 + (to_shift - 1.0) * base) ** 2)


def timesteps(steps=6):
    if type(steps) is not int or not 4 <= steps <= 8:
        raise ValueError("Pinned Larry v4 contract uses 4..8 steps; default is 6")
    return [shift_sigma(1.0 - i / steps, 12.0) for i in range(steps + 1)]


def step_coefficients(sigma, next_sigma):
    if not (math.isfinite(sigma) and math.isfinite(next_sigma) and 1 >= sigma > next_sigma >= 0):
        raise ValueError("Expected a decreasing finite sigma interval within [0,1]")
    slope = time_shift_slope(max(sigma, 1e-6))
    return next_sigma - sigma, time_shift_sigma(next_sigma) - time_shift_sigma(sigma), slope


def sample(vfn, video, audio, *, steps=6, velocity_contract, callback=None):
    if velocity_contract != CONTRACT:
        raise ValueError("Explicit standalone slope-scaled audio velocity required; native ModelSamplingAV is not this path")
    grid = timesteps(steps)
    for index, (sigma, next_sigma) in enumerate(zip(grid, grid[1:])):
        v_velocity, a_scaled_velocity = vfn(video, audio, sigma)
        dv, da, slope = step_coefficients(sigma, next_sigma)
        # Keep the upstream operation order (divide before multiply).
        video = video + dv * v_velocity
        audio = audio + da * (a_scaled_velocity / slope)
        if callback:
            callback({"index": index, "sigma_video": sigma, "next_video": next_sigma,
                      "sigma_audio": time_shift_sigma(sigma), "next_audio": time_shift_sigma(next_sigma)})
    return video, audio


def geometry(width, height, frames):
    if any(type(x) is not int for x in (width, height, frames)) or width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("Upstream image canvas is positive and 32-aligned")
    if not 124 <= frames <= 362 or frames % 17 != 5:
        raise ValueError("Require explicit upstream 17*k+5 frame count in validated 124..362 range; do not silently round")
    return {"video": [1, 24, (frames - 5) // 17 * 5 + 2, height // 16, width // 16],
            "audio": [1, 32, 2, round(frames / 24 * 40)], "fps": 24,
            "noise_seeds": {"video": "seed", "audio": "seed+1"},
            "noise_rng_parity": "device RNG implementation must be independently validated on NPU"}
