#!/usr/bin/env python3
"""Synthetic FastH3 contract fixtures for the V2 lane tests.

The V2 fixture is *transcribed* from the pinned upstream parser's required
mapping (``artifacts/deploy/fasth3/fasth3_checkpoint_pdd.py`` lines 88-98); the
upstream ``fastvideo_inference.json`` itself is not vendored and must not be
downloaded from this workspace.  The PDD fixtures reproduce the discriminators of
the deployed Omni dense export so the lane's rejection path is exercised.

Nothing here resembles real weights: a checkpoint root built from these fixtures
contains only JSON metadata and an empty ``transformer/`` directory, which is all
the planned loader is allowed to inspect.
"""

from __future__ import annotations

import json
from pathlib import Path

from upstream_contract import (
    PDD_MODEL_ID,
    PDD_REJECTED_VALUES,
    V2_MODEL_ID,
    V2_PROVENANCE_FILENAME,
    V2_REQUIRED_METADATA,
)


def v2_metadata() -> dict[str, object]:
    """The exact V2 contract the pinned parser requires, as a fresh dict."""
    metadata: dict[str, object] = {}
    for key, value in V2_REQUIRED_METADATA.items():
        metadata[key] = list(value) if isinstance(value, list) else value
    return metadata


def pdd_metadata() -> dict[str, object]:
    """A PDD-8 dense-export contract (must be rejected by this lane)."""
    return {
        "model_id": PDD_MODEL_ID,
        "schema": PDD_REJECTED_VALUES["schema"],
        "pdd_steps": PDD_REJECTED_VALUES["pdd_steps"],
        "pdd_step_indices": list(range(0, 33, 4)),
        "num_inference_steps": 8,
        "transformer_forwards": 8,
        "grid_max_t": PDD_REJECTED_VALUES["grid_max_t"],
        "video_scheduler_shift": PDD_REJECTED_VALUES["video_scheduler_shift"],
        "audio_scheduler_shift": PDD_REJECTED_VALUES["audio_scheduler_shift"],
        "guidance_scale": 1.0,
        "model_type": PDD_REJECTED_VALUES["model_type"],
        "conditioning": PDD_REJECTED_VALUES["conditioning"],
    }


def write_v2_checkpoint(
    root: Path,
    *,
    metadata: dict[str, object] | None = None,
    provenance: dict[str, object] | None = None,
    with_provenance: bool = False,
    with_weights_dir: bool = True,
) -> Path:
    """Write a metadata-only checkpoint root the planned loader can validate."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "fastvideo_inference.json").write_text(
        json.dumps(metadata if metadata is not None else v2_metadata(), indent=2),
        encoding="utf-8")
    (root / "modular_model_index.json").write_text(
        json.dumps({"model_index": {"_class_name": "MiniMaxH3ModularPipeline"}},
                   indent=2),
        encoding="utf-8")
    if with_provenance:
        pinned = {"base_model": "hf://MiniMaxAI/MiniMax-H3@12253298adb81e36757eabebb81d2ba1c0cc70cc"}
        (root / V2_PROVENANCE_FILENAME).write_text(
            json.dumps(provenance if provenance is not None else pinned, indent=2),
            encoding="utf-8")
    if with_weights_dir:
        (root / "transformer").mkdir(exist_ok=True)
    return root


__all__ = [
    "pdd_metadata",
    "v2_metadata",
    "write_v2_checkpoint",
]