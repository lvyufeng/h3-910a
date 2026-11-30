#!/usr/bin/env python3
"""Locked contracts for the two first-party LightX2V FL2VA Turbo variants.

Scope: this module is data only.  It never loads weights, never touches the
production model tree, and never starts a server.  Every number below is
transcribed from two primary sources and is deliberately *not* inferred:

1. The upstream artefact contract table in the vLLM-Omni recipe
   ``recipes/MiniMaxAI/MiniMax-H3.md`` ("Turbo LoRA" section, rows for
   ``minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16`` and
   ``minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16``).  That table fixes, per
   artefact: task family, denoiser forwards, ``num_inference_steps``,
   ``flow_shift`` and the declared LoRA ``alpha``.  It also records the family
   wide ``audio_flow_shift`` of 3.0, that every artefact is rank 128, that the
   LoRA delta is applied at ``scale * alpha / rank``, and that
   ``8step_v1.2`` is the one artefact that *additionally* adapts timestep
   modulation: a rank-16 pair on the AdaLN projection of each of the 50 DiT
   blocks and of the output layer, stored with an alpha tensor next to every
   pair and applied at its own ``scale * alpha / rank`` (16 / 16).  It is also
   the one ``_768p`` artefact that runs at ``flow_shift`` 12.
2. The publisher's model repository and the roadmap's pinned artefact table
   (``docs/h3-910a-variant-roadmap.md`` section 2), which pins the LFS
   SHA-256 of each file at revision ``ff0edf44...``.

Anything the sources do not state is represented as ``None``/"unknown" here and
must be measured on the reference server by ``inspect_artifact.py`` before use.
Guessing keys, ranks or mapping rules is a hard failure by design.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

# Pinned publisher revision for both artefacts (roadmap section 2).
PINNED_REVISION: Final = "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e"

# Upstream repository that hosts the Diffusers-layout files.
UPSTREAM_REPO: Final = "lightx2v/Minimax-h3-Turbo"

# Family-wide audio schedule shift (recipe: "audio_flow_shift is 3.0 across the
# family").
AUDIO_FLOW_SHIFT: Final = 3.0

# Every published artefact is rank 128; the delta is applied at
# scale * alpha / rank (recipe, "Turbo LoRA" note).
LORA_RANK: Final = 128

# Target module count reported for the FlashGen native adapter is unrelated;
# the LightX2V Diffusers-layout files are not documented as a module count, so
# the inspection tool reports the measured count and compares it against a
# *recorded* expectation that starts as None until a server run fills it in.
TASK_FAMILY: Final = "fl2va"


@dataclass(frozen=True)
class AdalnSpec:
    """Timestep-modulation branch carried by ``8step_v1.2`` only.

    Key names are now **verified**, not guessed: the 51 pairs live at
    ``transformer_blocks.{0..49}.adaln_proj.linear`` plus ``norm_out.linear`` in
    the Diffusers layout (upstream loader rev ``8656334235``), and map to
    ``blocks.{i}.adaln_proj.linear`` / ``final_layer.adaln_proj.linear``.
    """

    present: bool
    rank: int | None = None
    #: Number of adapters: 50 DiT blocks + the output layer.
    expected_pairs: int | None = None
    #: Recipe/artifact: every pair stores its own alpha, applied as alpha/rank.
    alpha: int | None = None
    block_module_template: str | None = None
    norm_module: str | None = None
    key_prefix_known: bool = False


@dataclass(frozen=True)
class VariantContract:
    """One opt-in variant.  ``alias`` is the public product ID."""

    alias: str
    artifact: str
    sha256: str
    revision: str
    task: str = TASK_FAMILY
    num_inference_steps: int = 0
    denoiser_forwards: int = 0
    flow_shift: float = 0.0
    audio_flow_shift: float = AUDIO_FLOW_SHIFT
    alpha: int | None = None
    rank: int = LORA_RANK
    #: Expected number of rank-128 pairs; ``None`` when not verified.
    main_pair_count: int | None = None
    adaln: AdalnSpec = field(default_factory=lambda: AdalnSpec(present=False))
    #: Diffusers layout is required; the publisher's ``_comfyui_`` exports fuse
    #: QKV into one projection and the upstream recipe refuses them by name.
    layout: str = "diffusers"
    #: Substrings that must never appear in the file name or header metadata.
    forbidden_markers: tuple[str, ...] = ("_comfyui_",)
    notes: tuple[str, ...] = ()

    @property
    def effective_delta_scale(self) -> float:
        """``scale * alpha / rank`` at request ``scale = 1.0``."""
        if self.alpha is None:
            raise ValueError(
                f"{self.alias}: alpha is not declared by the source; the upstream "
                "recipe says alpha 8 is *not* a neutral default for every file, so "
                "measure it before use"
            )
        return self.alpha / self.rank


VARIANTS: Final[dict[str, VariantContract]] = {
    "minimax-h3-turbo-fl2va-4-v10": VariantContract(
        alias="minimax-h3-turbo-fl2va-4-v10",
        artifact="minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
        sha256="1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c",
        revision=PINNED_REVISION,
        num_inference_steps=4,
        denoiser_forwards=4,
        flow_shift=6.0,
        alpha=128,
        notes=(
            "balanced/fast draft tier; 768p artefact trained at 1344x768 with shift 6",
            "recipe note: 'none -> 8' applies to 4step_v0.1 only, not to this file",
            "pair count not re-verified this round; only the v1.2 file was header-verified",
        ),
    ),
    "minimax-h3-turbo-fl2va-8-v12": VariantContract(
        alias="minimax-h3-turbo-fl2va-8-v12",
        artifact="minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors",
        sha256="4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39",
        revision=PINNED_REVISION,
        num_inference_steps=8,
        denoiser_forwards=8,
        flow_shift=12.0,
        alpha=128,
        adaln=AdalnSpec(
            present=True,
            rank=16,
            expected_pairs=51,
            alpha=16,
            block_module_template="transformer_blocks.{index}.adaln_proj.linear",
            norm_module="norm_out.linear",
            key_prefix_known=True,
        ),
        main_pair_count=312,
        notes=(
            "the only _768p artefact that runs at flow_shift 12",
            "312 rank-128 pairs (50 blocks + 2 refiner blocks) x 6 targets, header-verified",
            "51 rank-16 AdaLN pairs at transformer_blocks.N.adaln_proj.linear + norm_out.linear",
        ),
    ),
}


def get(alias: str) -> VariantContract:
    try:
        return VARIANTS[alias]
    except KeyError:
        raise KeyError(
            f"unknown variant alias {alias!r}; known aliases: {sorted(VARIANTS)}"
        ) from None


def require_supported_by_runtime(alias: str, runtime_specs: dict[str, object]) -> None:
    """Fail closed unless the *deployed* runtime advertises this artefact.

    ``runtime_specs`` is whatever the on-server probe could read out of the
    installed ``vllm_omni...minimax_h3.lora`` module (see ``runtime_probe.py``).
    A missing entry means the deployed version predates the artefact, which is
    exactly the case the runtime-overlay decision has to answer; it must not be
    papered over with a hand written schedule in the request.
    """

    contract = get(alias)
    if contract.artifact not in runtime_specs:
        raise RuntimeError(
            f"{alias}: deployed runtime does not advertise {contract.artifact!r}. "
            "Use the streaming premerge path (premerge.py) instead of a runtime "
            "adapter, or upgrade the runtime. Do not synthesise the schedule in "
            "the request."
        )


__all__ = [
    "AUDIO_FLOW_SHIFT",
    "AdalnSpec",
    "LORA_RANK",
    "PINNED_REVISION",
    "TASK_FAMILY",
    "UPSTREAM_REPO",
    "VARIANTS",
    "VariantContract",
    "get",
    "require_supported_by_runtime",
]