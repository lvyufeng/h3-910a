#!/usr/bin/env python3
"""Real tensor runtime for the Pika H3 Flex six-step FL2VA ``renoise`` sample.

The scheduler in ``pika_scheduler.py`` owns the algorithm; this module supplies
the concrete tensor backends it runs on, plus the *exact* noise construction the
released package performs. Splitting it this way means the arithmetic is tested
once, on a machine with no accelerator, and the backends stay thin enough to
audit by eye.

Two backends exist on purpose:

* ``TorchBackend`` — the production/staging path (torch + torch_npu). It is a
  thin adapter over the same three primitives the released code calls.
* ``NumpyBackend`` — a real N-d array backend used for local tests on hosts
  without torch. It does genuine float32/float16 array math, so dtype and
  broadcast behaviour are exercised for real rather than mocked.

**RNG equality across libraries is not claimed.** torch and NumPy use different
bit generators, so ``NumpyBackend`` cannot reproduce a torch noise stream
exactly. What is pinned and tested is the *stream topology*: which generator
seeds what, the draw order, the draw count, and that FP32 noise is drawn before
any cast. A staging run on torch is still required for byte-level verification.

Missing on purpose (see ``MISSING``): LoRA load/merge, text encoder, VAE
encode/decode, and the upstream ``packing.py`` row layout. Those need real
weights or upstream code this module does not have.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

import pika_contract as contract
import pika_scheduler as scheduler

# Noise is always drawn in FP32 (upstream dtype=torch.float32) and only the
# final blend is cast back to the latent dtype.
NOISE_DTYPE = "float32"

# The RELEASED sampler stream is FP32, not BF16/FP16, and this is not an
# accident we may quietly "optimise":
#   * initial latents are FP32 noise;
#   * the wrapper returns ``x0_rows = x_t + sigma*v`` in FP32 and then does
#     ``.to(noisy_image_or_video.dtype)``, which is FP32 because x_t is FP32;
#   * ``add_noise`` casts to ``original.dtype`` = the prediction's dtype;
#   * ``sample_evaluation_ladder`` ends with ``.float()``.
# So the transformer is BF16 while the sampled latent trajectory stays FP32.
# Running this ladder in FP16 latents is a DEVIATION that must be declared.
RELEASED_LATENT_DTYPE = "float32"

# Seeds are taken from the request seed; re-noising uses a separate stream.
INITIAL_SEED_OFFSET = 0
RENOISE_SEED_OFFSET = 1
# Reference augmentation uses yet another stream (upstream evaluation_noise_scope).
AUGMENTATION_SEED_OFFSET = 7919

MISSING = (
    "LoRA load/merge (peft apply_lora + load_lora_weights): needs the real adapter safetensors.",
    "Text encoder / H3ConditionEncoder: not implemented in this variant directory.",
    "VAE encode for keyframe latents and VAE decode for pixels/audio: not implemented here.",
    "Upstream packing.py row layout: not ported; callers must supply their own layout object.",
    "Byte-level torch RNG reproduction: NumPy and torch generators differ; a staging run must confirm.",
)


class RuntimeUnavailable(RuntimeError):
    """The requested tensor backend is not importable on this host."""


class TensorBackend(Protocol):
    """Backend contract consumed by ``pika_scheduler.run_renoise``."""

    name: str

    def generator(self, seed: int) -> Any: ...

    def randn(self, shape: Sequence[int], generator: Any, *, dtype: str = NOISE_DTYPE) -> Any: ...

    def affine(self, x0: Any, eps: Any, coef_x0: float, coef_eps: float, dtype: str) -> Any: ...

    def shape(self, tensor: Any) -> tuple[int, ...]: ...

    def astype(self, tensor: Any, dtype: str) -> Any: ...

    def is_finite(self, tensor: Any) -> bool: ...

    def to_python(self, tensor: Any) -> float: ...

    def flatten(self, tensor: Any) -> list[float]: ...

    def narrow_rows(self, tensor: Any, count: int) -> Any: ...


# torch understands bfloat16; NumPy does not (it has no native bf16 dtype).
_TORCH_DTYPES = {"float32": "float32", "float16": "float16", "float64": "float64", "bfloat16": "bfloat16"}
_NUMPY_DTYPES = {"float32": "float32", "float16": "float16", "float64": "float64"}


class TorchBackend:
    """torch / torch_npu backend. Import is deferred so this module stays importable."""

    name = "torch"

    def __init__(self, torch_module: Any = None, device: str | None = None) -> None:
        if torch_module is None:
            try:
                import torch as torch_module  # noqa: PLC0415
            except ImportError as error:  # pragma: no cover - host dependent
                raise RuntimeUnavailable(
                    "torch is not importable on this host; the tensor runtime can only execute on the "
                    "staging/910A host. Use NumpyBackend for local arithmetic tests."
                ) from error
        self.torch = torch_module
        self.device = device

    def _dtype(self, dtype: str) -> Any:
        return getattr(self.torch, _TORCH_DTYPES[dtype])

    def generator(self, seed: int) -> Any:
        # Upstream: ``torch.Generator(device).manual_seed(seed)``. The re-noising
        # stream is a *separate* generator, never a continuation of the initial one.
        kwargs = {} if self.device is None else {"device": self.device}
        generator = self.torch.Generator(**kwargs)
        return generator.manual_seed(int(seed))

    def randn(self, shape: Sequence[int], generator: Any, *, dtype: str = NOISE_DTYPE) -> Any:
        # Upstream draws noise in float32 regardless of latent dtype.
        kwargs = {"dtype": self._dtype(dtype), "generator": generator}
        if self.device is not None:
            kwargs["device"] = self.device
        return self.torch.randn(tuple(shape), **kwargs)

    def affine(self, x0: Any, eps: Any, coef_x0: float, coef_eps: float, dtype: str) -> Any:
        if tuple(x0.shape) != tuple(eps.shape):
            raise ValueError(f"shape mismatch {tuple(x0.shape)} vs {tuple(eps.shape)}")
        # Upstream add_noise: compute the blend in float32, then cast once.
        blended = coef_x0 * x0.float() + coef_eps * eps.float()
        return blended.to(self._dtype(dtype))

    def shape(self, tensor: Any) -> tuple[int, ...]:
        return tuple(tensor.shape)

    def astype(self, tensor: Any, dtype: str) -> Any:
        return tensor.to(self._dtype(dtype))

    def is_finite(self, tensor: Any) -> bool:
        return bool(self.torch.isfinite(tensor.float()).all())

    def to_python(self, tensor: Any) -> float:
        return float(tensor.item())

    def flatten(self, tensor: Any) -> list[float]:
        return [float(v) for v in tensor.reshape(-1).tolist()]

    def narrow_rows(self, tensor: Any, count: int) -> Any:
        # Upstream drops the leading condition rows from the prediction: ``v[:, n_cond:]``.
        return tensor[:, int(count) :]


class NumpyBackend:
    """NumPy backend for real local tests where torch is unavailable."""

    name = "numpy"

    def __init__(self, numpy_module: Any = None) -> None:
        if numpy_module is None:
            try:
                import numpy as numpy_module  # noqa: PLC0415
            except ImportError as error:  # pragma: no cover - host dependent
                raise RuntimeUnavailable(
                    "numpy is not importable; install it or run the logic tests through FakeBackend."
                ) from error
        self.np = numpy_module

    def _dtype(self, dtype: str) -> Any:
        if dtype not in _NUMPY_DTYPES:
            raise RuntimeUnavailable(
                f"NumPy has no {dtype!r} dtype, so the {dtype} conditioning path cannot be exercised locally. "
                "Use the torch backend on staging for bfloat16; NumPy covers the float16/float32 arithmetic only."
            )
        return getattr(self.np, _NUMPY_DTYPES[dtype])

    def generator(self, seed: int) -> Any:
        # A distinct PCG64 stream per seed. Topology matches upstream (separate
        # generator objects per role); bit values do not.
        return self.np.random.Generator(self.np.random.PCG64(int(seed)))

    def randn(self, shape: Sequence[int], generator: Any, *, dtype: str = NOISE_DTYPE) -> Any:
        # standard_normal only supports float32/float64; noise is FP32 by contract.
        values = generator.standard_normal(tuple(shape), dtype=self.np.float32)
        return values.astype(self._dtype(dtype), copy=False)

    def affine(self, x0: Any, eps: Any, coef_x0: float, coef_eps: float, dtype: str) -> Any:
        if tuple(x0.shape) != tuple(eps.shape):
            raise ValueError(f"shape mismatch {tuple(x0.shape)} vs {tuple(eps.shape)}")
        blended = self.np.float32(coef_x0) * x0.astype(self.np.float32) + self.np.float32(
            coef_eps
        ) * eps.astype(self.np.float32)
        return blended.astype(self._dtype(dtype), copy=False)

    def shape(self, tensor: Any) -> tuple[int, ...]:
        return tuple(tensor.shape)

    def astype(self, tensor: Any, dtype: str) -> Any:
        return tensor.astype(self._dtype(dtype), copy=False)

    def is_finite(self, tensor: Any) -> bool:
        return bool(self.np.isfinite(tensor.astype(self.np.float32)).all())

    def to_python(self, tensor: Any) -> float:
        return float(self.np.asarray(tensor).item())

    def flatten(self, tensor: Any) -> list[float]:
        return [float(v) for v in self.np.asarray(tensor).reshape(-1).tolist()]

    def narrow_rows(self, tensor: Any, count: int) -> Any:
        return tensor[:, int(count) :]


def get_backend(*, prefer: str = "torch", torch_module: Any = None, numpy_module: Any = None) -> TensorBackend:
    """Return the requested backend or raise ``RuntimeUnavailable`` with a clear reason."""
    if prefer == "torch":
        return TorchBackend(torch_module=torch_module)
    if prefer == "numpy":
        return NumpyBackend(numpy_module=numpy_module)
    raise RuntimeUnavailable(f"unknown backend {prefer!r}; expected 'torch' or 'numpy'")


def make_initial_noise(
    backend: TensorBackend,
    *,
    video_shape: Sequence[int],
    audio_shape: Sequence[int],
    seed: int,
) -> tuple[Any, Any]:
    """Initial latents: one generator seeded with the request seed, video then audio.

    Upstream draws video first and audio second **from the same generator**, so
    the audio tensor is not independently seeded. Drawing them in the other
    order, or from two generators, is a different noise field.
    """
    generator = backend.generator(int(seed) + INITIAL_SEED_OFFSET)
    video = backend.randn(tuple(video_shape), generator)
    audio = backend.randn(tuple(audio_shape), generator)
    return video, audio


def make_renoise_generator(backend: TensorBackend, seed: int) -> Any:
    """The re-noising stream: a separate generator seeded ``seed + 1``."""
    return backend.generator(int(seed) + RENOISE_SEED_OFFSET)


@dataclass
class SampleResult:
    """What one six-step sample produced, plus the bookkeeping a receipt needs."""

    video: Any
    audio: Any
    records: list[scheduler.StepRecord]
    generator_calls: int
    renoise_draws: int
    seed: int
    backend: str
    video_dtype: str
    audio_dtype: str
    noise_version: str = scheduler.EVAL_NOISE_VERSION
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "seed": self.seed,
            "generator_calls": self.generator_calls,
            "renoise_draws": self.renoise_draws,
            "num_eval_steps": len(self.records),
            "terminal_index": self.records[-1].index if self.records else None,
            "video_dtype": self.video_dtype,
            "audio_dtype": self.audio_dtype,
            "noise_version": self.noise_version,
            "notes": list(self.notes),
        }


def sample_fl2va(
    *,
    backend: TensorBackend,
    generator_fn: Any,
    partition: str = contract.FL2VA,
    seed: int,
    video_shape: Sequence[int],
    audio_shape: Sequence[int],
    condition_fn: Any = None,
    video_dtype: str = "float32",
    audio_dtype: str = "float32",
    initial_noise: tuple[Any, Any] | None = None,
) -> SampleResult:
    """Run the released six-evaluation FL2VA sample on a real backend.

    ``generator_fn`` takes the same keyword arguments the released wrapper takes
    (``noisy_image_or_video``, ``conditional_dict``, ``timestep``,
    ``noisy_audio``, ``audio_timestep``) and must return ``(x0_video, x0_audio)``
    — see ``pika_bridge.PikaH3Bridge``.
    """
    if partition != contract.FL2VA:
        raise RuntimeUnavailable(
            f"this runtime implements only the {contract.FL2VA!r} partition; {partition!r} needs its own "
            "adapter/trunk and is not claimed here"
        )
    schedule = schedule_for(partition)
    if initial_noise is None:
        video_noise, audio_noise = make_initial_noise(
            backend, video_shape=video_shape, audio_shape=audio_shape, seed=seed
        )
    else:
        video_noise, audio_noise = initial_noise
        if tuple(backend.shape(video_noise)) != tuple(video_shape):
            raise ValueError(
                f"video noise shape {tuple(backend.shape(video_noise))} != requested {tuple(video_shape)}"
            )
        if tuple(backend.shape(audio_noise)) != tuple(audio_shape):
            raise ValueError(
                f"audio noise shape {tuple(backend.shape(audio_noise))} != requested {tuple(audio_shape)}"
            )
    renoise_generator = make_renoise_generator(backend, seed)
    conditional = None if condition_fn is None else condition_fn()
    result = scheduler.run_renoise(
        generator_fn,
        backend=backend,
        video_noise=video_noise,
        audio_noise=audio_noise,
        sigmas_v=schedule.video_ladder,
        sigmas_a=schedule.audio_ladder,
        noise_generator=renoise_generator,
        conditional_dict=conditional,
        sampler="renoise",
        video_dtype=video_dtype,
        audio_dtype=audio_dtype,
    )
    notes = [
        "six generator evaluations; terminal 0 knot is a re-noise target only",
        "noise drawn in FP32 then blended in FP32 before one cast to the latent dtype",
        "re-noising stream is a separate generator seeded seed+1",
    ]
    if backend.name != "torch":
        notes.append(
            "RNG is not torch's; this run verifies topology/dtype arithmetic, not byte-level torch noise"
        )
    return SampleResult(
        video=result.latents[0],
        audio=result.latents[1],
        records=result.records,
        generator_calls=result.generator_calls,
        renoise_draws=result.renoise_draws,
        seed=int(seed),
        backend=backend.name,
        video_dtype=video_dtype,
        audio_dtype=audio_dtype,
        notes=notes,
    )


def schedule_for(partition: str) -> scheduler.H3SigmaSchedule:
    """Build the ladder from the *pinned manifest*, not from a local default."""
    manifest = contract.load_manifest(partition)
    contract.validate_manifest(manifest, partition)
    sampling = manifest["sampling"]
    return scheduler.H3SigmaSchedule(
        denoising_step_list=sampling["knots"],
        video_score_sigma_shift=sampling["video_shift"],
        audio_score_sigma_shift=sampling["audio_shift"],
    )


def availability_report() -> dict[str, Any]:
    """Explicit statement of what can execute here versus on staging."""
    report: dict[str, Any] = {
        "implemented": [
            "six-step renoise algorithm",
            "FP32 noise + FP32 blend + single cast",
            "initial (seed) and re-noising (seed+1) stream separation",
            "torch and numpy tensor backends",
        ],
        "missing": list(MISSING),
        "backends": {},
    }
    for name, importer in (("torch", _probe_torch), ("numpy", _probe_numpy)):
        try:
            report["backends"][name] = importer()
        except RuntimeUnavailable as error:
            report["backends"][name] = {"available": False, "reason": str(error)}
    report["can_execute_here"] = report["backends"].get("torch", {}).get("available", False)
    report["npu_note"] = (
        "torch_npu availability is a staging-host fact and is not probed here; no accelerator was touched."
    )
    return report


def _probe_torch() -> dict[str, Any]:
    try:
        import torch  # noqa: PLC0415
    except ImportError as error:
        raise RuntimeUnavailable(f"torch not importable: {error}") from error
    info = {"available": True, "version": torch.__version__}
    try:
        import torch_npu  # noqa: PLC0415

        info["torch_npu"] = getattr(torch_npu, "__version__", "unknown")
        info["npu_available"] = bool(torch.npu.is_available())
    except ImportError:
        info["torch_npu"] = None
        info["npu_available"] = False
    return info


def _probe_numpy() -> dict[str, Any]:
    try:
        import numpy  # noqa: PLC0415
    except ImportError as error:
        raise RuntimeUnavailable(f"numpy not importable: {error}") from error
    return {"available": True, "version": numpy.__version__}


if __name__ == "__main__":
    import json

    print(json.dumps(availability_report(), indent=2))