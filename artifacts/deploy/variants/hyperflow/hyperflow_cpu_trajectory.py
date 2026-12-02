"""HyperFlow FL2VA/T2VA six-step, target-only CPU trajectory probe.

Inputs are already packed, including any pre-augmented visual condition rows.
The caller supplies synthetic velocities; this is not a pipeline, model loader,
or a scheduler for the private 910A runtime. No RNG, conditioning encoder,
padding backend, TP, VAE or service is provided here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from hyperflow_fl2va_contract import DEFAULT_EVALUATIONS, PINNED_ARCH
from hyperflow_torch import SplitClock, require_torch, torch_batch

# Bound fixture checking/copies, not a limit on the released request geometry.
MAX_CPU_ROWS = 32_768
MAX_CPU_PROMPT_ROWS = 4_096
MAX_CPU_INPUT_BYTES = 64 << 20


@dataclass(frozen=True)
class CPUHyperFlowStep:
    index: int
    video_time: tuple[float, float]
    audio_time: tuple[float, float]
    # Isolated copy of the CPU torch_batch ABI. No scheduler state is exposed.
    model_inputs: dict[str, Any]


@dataclass(frozen=True)
class CPUHyperFlowTrajectory:
    video_latents: Any  # full packed video rows including the unchanged prefix
    audio_latents: Any
    num_condition_video_rows: int
    clocks: tuple[tuple[float, float, float, float], ...]
    scope: str = "cpu_synthetic_velocity_eta0_not_native_binding"

    @property
    def target_video_latents(self) -> Any:
        return self.video_latents[self.num_condition_video_rows:]

    @property
    def generator_calls(self) -> int:
        return len(self.clocks)

    @property
    def renoise_draws(self) -> int:
        return 0


def _eta0(sample, velocity, timestep, sigma, sigma_next):
    # Diffusers v0.40.0 MiniMaxH3Scheduler.step: read the sigma used for x0
    # back from the FP32 conditioning time. Only the ratio uses the stored
    # sigma ladder. Replacing either with the other or collapsing the blend
    # into one velocity increment is not bit-preserving.
    sigma_from_t = (1 - timestep).reshape(1, 1)
    denoised = sample + sigma_from_t * velocity.float()
    ratio = sigma_next / sigma
    return ratio * sample + (1.0 - ratio) * denoised


def _cpu_tensor(value, name, torch):
    # Reject tensor subclasses such as FakeTensor that can report a CPU
    # device but cannot provide the words this fixture compares.
    if type(value) is not torch.Tensor or value.device.type != "cpu" or value.layout != torch.strided:
        raise ValueError(f"{name} must be a CPU strided tensor")


def _velocity(value, state, name, torch):
    _cpu_tensor(value, name, torch)
    if tuple(value.shape) != (1, *state.shape) or value.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"{name} must cover all packed modality rows at shape {(1, *state.shape)} in a floating dtype")
    return value[0]


def run_cpu_packed_trajectory(
    *,
    task: str,
    video_latents,
    audio_latents,
    encoder_hidden_states,
    token_tags,
    position_ids,
    video_indices,
    audio_indices,
    text_indices,
    velocity_fixture: Callable[[CPUHyperFlowStep], tuple[Any, Any]],
    num_condition_video_rows: int = 0,
    keyframe_noise_aug: float | None = None,
    spec=PINNED_ARCH,
) -> CPUHyperFlowTrajectory:
    """Apply the published six-step Euler updates to one CPU packed document.

    Like the original block state, the media states are FP32 ``[rows, dim]``
    and the BF16 prompt has a batch axis. ``torch_batch`` validates layout
    and produces checked per-step FP32 time pairs; the callback sees batched
    media, and must return both full velocity heads. The video condition
    prefix is neither integrated nor checked as a velocity output. Only the
    target audio/video rows move, on their respective clocks, without noise.
    """
    if task not in ("t2va", "fl2va") or not callable(velocity_fixture):
        raise ValueError("the CPU probe requires T2VA or FL2VA with an explicit velocity fixture")
    if (type(num_condition_video_rows) is not int
            or (task == "fl2va" and num_condition_video_rows <= 0)
            or (task == "t2va" and (num_condition_video_rows != 0 or keyframe_noise_aug is not None))):
        raise ValueError("conditioning rows must agree with the selected T2VA/FL2VA task")

    torch = require_torch()
    tensors = dict(video_latents=video_latents, audio_latents=audio_latents,
                   encoder_hidden_states=encoder_hidden_states, token_tags=token_tags,
                   position_ids=position_ids, video_indices=video_indices,
                   audio_indices=audio_indices, text_indices=text_indices)
    for name, value in tensors.items():
        _cpu_tensor(value, name, torch)
    if any(media.ndim != 2 or media.dtype != torch.float32 for media in (video_latents, audio_latents)):
        raise ValueError("video_latents and audio_latents must be packed FP32 [rows, dim] states")
    if encoder_hidden_states.ndim != 3 or encoder_hidden_states.shape[0] != 1 or encoder_hidden_states.dtype != torch.bfloat16:
        raise ValueError("encoder_hidden_states must preserve the BF16 [1, rows, dim] prompt boundary")
    if (encoder_hidden_states.shape[1] > MAX_CPU_PROMPT_ROWS
            or encoder_hidden_states.shape[1] + video_latents.shape[0] + audio_latents.shape[0] > MAX_CPU_ROWS
            or sum(value.numel() * value.element_size() for value in tensors.values()) > MAX_CPU_INPUT_BYTES):
        raise ValueError("fixture exceeds the CPU packed-row or input byte budget")

    n = num_condition_video_rows
    clock = SplitClock.pinned(DEFAULT_EVALUATIONS)
    with torch.inference_mode():
        # torch_batch checks dimensions, partition/index order, tags and
        # anchor count before cloning. Do not let a callback mutate the
        # caller's buffers or any clock/anchor borrowed by later steps.
        layout_flags = dict(num_condition_video_rows=n, keyframe_noise_aug=keyframe_noise_aug, spec=spec)
        first = torch_batch(clock, step=0, **tensors, **layout_flags)
        for name in ("hidden_states", "audio_hidden_states", "encoder_hidden_states", "position_ids"):
            if not bool(torch.isfinite(first[name]).all()):
                raise ValueError(f"{name} must be finite before sampling")
        owned = {name: value.clone() for name, value in tensors.items()}
        video, audio = owned.pop("video_latents"), owned.pop("audio_latents")
        video_sigmas = torch.tensor(clock.video_sigmas, dtype=torch.float32, device="cpu")
        audio_sigmas = torch.tensor(clock.audio_sigmas, dtype=torch.float32, device="cpu")
        # Mirrors scheduler.set_timesteps(sigmas=...) readback: explicit shifts
        # are already applied by SplitClock and never applied again here.
        video_t = 1.0 - video_sigmas[:-1]
        audio_t = 1.0 - audio_sigmas[:-1]

        completed = []
        for i, pair in enumerate(clock.pairs):
            step = torch_batch(clock, step=i, video_latents=video, audio_latents=audio, **owned, **layout_flags)
            for name in ("hidden_states", "audio_hidden_states"):
                step[name] = step[name].unsqueeze(0)
            result = velocity_fixture(CPUHyperFlowStep(i, pair[:2], pair[2:], {
                **{name: value.clone() for name, value in step.items()}, "return_dict": False,
            }))
            if not isinstance(result, (tuple, list)) or len(result) != 2:
                raise ValueError("velocity fixture must return a video and audio head")
            v = _velocity(result[0], video, "video velocity", torch)[n:]
            a = _velocity(result[1], audio, "audio velocity", torch)
            if not bool(torch.isfinite(v).all()) or not bool(torch.isfinite(a).all()):
                raise ValueError("target velocity must be finite")
            next_video = _eta0(video[n:], v, video_t[i], video_sigmas[i], video_sigmas[i + 1])
            next_audio = _eta0(audio, a, audio_t[i], audio_sigmas[i], audio_sigmas[i + 1])
            if not bool(torch.isfinite(next_video).all()) or not bool(torch.isfinite(next_audio).all()):
                raise ValueError("FP32 target update must remain finite")
            video[n:] = next_video
            audio = next_audio
            completed.append(pair)

    return CPUHyperFlowTrajectory(video, audio, n, tuple(completed))
