#!/usr/bin/env python3
"""On-host CPU smoke for the overlay: real ``safe_open`` + real adapter, no device.

Run this on the staging host (it has ``safetensors`` + the private clone) before
any NPU work:

    python3 -m runtime_overlay.smoke_cpu \\
        --artifact /path/minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors \\
        --json /tmp/overlay_smoke.json

It imports the *installed* ``minimax_h3.lora`` and pipeline modules, installs the
overlay (including the pipeline call-site binding), loads the real adapter on CPU
in FP16 through the private runtime's own manager, then asserts:

* 363 modules registered: 312 rank-128 + 51 AdaLN rank-16;
* every weight's ``rank`` equals its A/B tensor dimensions (the mixed-rank
  invariant the old loader cannot establish by itself);
* AdaLN scaling is 16/16 = 1.0 and the main branch is 128/128 = 1.0;
* 52 fused ``mlp.fc1`` modules are packed into gate/up halves;
* the file's sampler contract is 8 forwards / 9 sigma points / shift 12-3.

It never launches a server and never touches a device.  Exit codes: 0 passed,
2 refused (capability/invariant), 3 imports unavailable (wrong host).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:  # package import
    from . import mapping as m
    from . import overlay
except ImportError:  # direct execution
    import mapping as m
    import overlay

LORA_MODULE = "vllm_omni.diffusion.models.minimax_h3.lora"
PIPELINE_MODULE = "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3"


def _packed_lists(weight) -> dict:
    """Packed fc1 exposes lora_a/lora_b/scaling as per-half lists (not tensors)."""

    a, b = getattr(weight, "lora_a", None), getattr(weight, "lora_b", None)
    scaling = getattr(weight, "scaling", 1.0)
    alphas = getattr(weight, "lora_alphas", [])
    return {
        "a_is_list": isinstance(a, list),
        "b_is_list": isinstance(b, list),
        "two_halves": isinstance(a, list) and isinstance(b, list) and len(a) == 2 and len(b) == 2,
        "a_shapes_equal": isinstance(a, list) and len({tuple(x.shape) for x in a}) == 1,
        "b_shapes_equal": isinstance(b, list) and len({tuple(x.shape) for x in b}) == 1,
        "rank_matches": isinstance(a, list) and isinstance(b, list)
        and all(int(weight.rank) == int(x.shape[0]) for x in a)
        and all(int(weight.rank) == int(x.shape[1]) for x in b),
        "alpha_entries": isinstance(alphas, list) and len(alphas) == 2,
        "scaling_entries": isinstance(scaling, list) and len(scaling) == 2,
    }


def _plain_rank_ok(weight) -> bool:
    try:
        return (int(weight.rank) == int(weight.lora_a.shape[0])
                == int(weight.lora_b.shape[1]))
    except (AttributeError, TypeError):
        return False


def evaluate(loras: dict, spec, expected: dict) -> dict:
    """Check one loaded adapter against the flavor contract (device-free)."""

    adaln = {k: w for k, w in loras.items() if "adaln_proj.linear" in k}
    main = {k: w for k, w in loras.items() if "adaln_proj.linear" not in k}
    fc1 = {k: w for k, w in loras.items() if k.endswith(".mlp.fc1")}
    packed_stats = {k: _packed_lists(w) for k, w in fc1.items()}
    checks = {
        "module_count": len(loras) == expected["modules"],
        "adaln_count": len(adaln) == expected["adaln"],
        "main_count": len(main) == expected["modules"] - expected["adaln"],
        "fc1_packed": len(fc1) == 52,
        "fc1_packed_shape": all(all(stats.values()) for stats in packed_stats.values()),
        "main_rank_128": all(int(getattr(w, "rank", -1)) == 128 for w in main.values()),
        "rank_matches_tensors": all(_plain_rank_ok(w) for k, w in loras.items() if k not in fc1),
        "steps": int(spec.denoise_steps) == expected["steps"],
        "shift": (float(spec.video_shift), float(spec.audio_shift)) == expected["shift"],
        "alpha_128": abs(float(spec.alpha) - 128.0) < 1e-9,
    }
    if expected["adaln"]:
        checks["adaln_rank_16"] = all(int(w.rank) == 16 for w in adaln.values())
        checks["adaln_alpha_16"] = all(abs(float(w.lora_alpha) - 16.0) < 1e-9
                                       for w in adaln.values())
        checks["adaln_scaling_1"] = all(abs(float(w.scaling) - 1.0) < 1e-9
                                        for w in adaln.values())
    return checks


def smoke(artifact: Path) -> tuple[int, dict]:
    import importlib

    try:
        lora_module = importlib.import_module(LORA_MODULE)
        pipeline = importlib.import_module(PIPELINE_MODULE)
    except Exception as exc:  # noqa: BLE001
        return 3, {"error": f"private runtime not importable: {type(exc).__name__}: {exc}"}

    name = artifact.name
    if name not in m.SUPPORTED_FILENAMES:
        return 2, {"error": f"unsupported artifact filename: {name}"}
    expected = _expectations(name)
    report: dict = {
        "artifact": str(artifact),
        "filename": name,
        "sha256": _artifact_sha(artifact),
        "capabilities": overlay.probe_module(lora_module),
    }
    try:
        install = overlay.install(lora_module, pipeline=pipeline)
        report["install"] = {"installed": install["installed"], "receipt": install.get("receipt")}
        loaded = pipeline.load_minimax_h3_turbo_lora(
            partition="fl2va",
            lora_request=_request(artifact),
            lora_path=str(artifact),
            dtype=_dtype(),
        )
        if loaded is None:
            return 2, {**report, "error": "loader returned None for a supported artifact"}
        lora_model, peft_helper, spec = loaded
        checks = evaluate(lora_model.loras, spec, expected)
        report["fc1_packed_modules"] = len(
            [k for k in lora_model.loras if k.endswith(".mlp.fc1")]
        )
        report.update({"spec": {
            "filename": spec.filename, "steps": spec.denoise_steps,
            "video_shift": spec.video_shift, "audio_shift": spec.audio_shift,
            "rank": spec.rank, "alpha": spec.alpha,
        }, "checks": checks})
        passed = all(checks.values())
        report["passed"] = passed
        return (0 if passed else 2), report
    except (overlay.CapabilityError, ValueError, RuntimeError) as exc:
        return 2, {**report, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if overlay.installed():
            report["uninstall"] = overlay.uninstall()


EXPECTATIONS = {
    m.V1_0_4STEP_FILENAME: {"modules": 312, "adaln": 0, "steps": 4, "shift": (6.0, 3.0)},
    m.V1_2_8STEP_FILENAME: {"modules": 363, "adaln": 51, "steps": 8, "shift": (12.0, 3.0)},
}


def _expectations(name: str) -> dict:
    return EXPECTATIONS[name]


def _artifact_sha(path: Path) -> str | None:
    try:  # package import
        from . import manifest
    except ImportError:  # direct execution
        import manifest  # noqa: PLC0415
    try:
        return manifest.digest(path)
    except OSError:
        return None


def _request(artifact: Path):
    from types import SimpleNamespace

    return SimpleNamespace(path=str(artifact), lora_int_id=101)


def _dtype():
    try:
        import torch

        return torch.float16
    except ImportError:
        return "float16"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    code, report = smoke(args.artifact)
    text = json.dumps(report, indent=2, sort_keys=True, default=str)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")
    print(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())