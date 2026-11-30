#!/usr/bin/env python3
"""Smallest isolated overlay that teaches a pre-865633 runtime the Turbo v1.2 layout.

The deployed private clone (vLLM 0.30.0 / Omni 0.30.0+npu) predates the mixed-rank
Turbo loader.  Rather than edit that clone, this overlay injects the missing
*loader* into the already-imported ``minimax_h3.lora`` module object:

* it never touches files on disk;
* ``install()`` refuses unless every symbol it must build on is present;
* ``uninstall()`` restores the exact originals (idempotent install);
* the replacement loader keeps the deployed signatures, so the pipeline's
  existing call site and request-level activation keep working unchanged.

What is injected (nothing else):

======================  ==================================================
``parse_turbo_filename``  adds the v1.2 shift override + supported set
``load_minimax_h3_turbo_lora``  mixed-rank validation, per-target alpha,
                          fc1 gate-first packing, AdaLN rank/alpha overrides
========================  ==================================================

Everything numeric comes from ``mapping.py``/``convert.py``, which are transcribed
from public commit ``8656334235``.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping

try:  # package import
    from . import convert as cvt
    from . import mapping as m
except ImportError:  # direct script/module execution
    import convert as cvt
    import mapping as m


class CapabilityError(RuntimeError):
    """The deployed module lacks a symbol the overlay must build on."""

    def __init__(self, missing: list[str], detail: str = ""):
        self.missing = list(missing)
        super().__init__(
            "deployed runtime is missing overlay prerequisites: "
            + ", ".join(self.missing)
            + (f" ({detail})" if detail else "")
        )


class NumpyOps(cvt.Ops):
    def ndim(self, tensor):
        return getattr(tensor, "ndim", len(getattr(tensor, "shape", ())))

    def shape(self, tensor):
        return tuple(getattr(tensor, "shape", ()))

    def chunk_cat(self, tensor, parts: int):
        import numpy as np

        value, gate = np.array_split(tensor, parts, axis=0)
        return np.concatenate([gate, value], axis=0)

    def as_float(self, tensor):
        return float(tensor.item() if hasattr(tensor, "item") else tensor)


class TorchOps(cvt.Ops):
    def ndim(self, tensor):
        return int(tensor.ndim)

    def shape(self, tensor):
        return tuple(int(v) for v in tensor.shape)

    def chunk_cat(self, tensor, parts: int):
        torch = _require_torch()
        value, gate = tensor.chunk(parts, dim=0)
        return torch.cat((gate, value), dim=0).contiguous()

    def as_float(self, tensor):
        return float(tensor.float().item())


def _require_torch():
    import torch  # noqa: PLC0415

    return torch


def _ops_for(tensor) -> cvt.Ops:
    if _OPS_OVERRIDE is not None:
        return _OPS_OVERRIDE
    module = type(tensor).__module__ or ""
    return TorchOps() if module.startswith("torch") else NumpyOps()


#: Symbols the overlay must find on the deployed module.
REQUIRED_ATTRS: tuple[str, ...] = (
    "TurboSpec",
    "_select_turbo_file",
    "LoRAModel",
    "PEFTHelper",
    "PackedLoRALayerWeights",
    "WeightsMapper",
)

#: Upstream manager regexes (module names after mapping).
MANAGER_TARGET_PATTERN = (
    r"^transformer\.(?:token_refiner\.blocks|blocks)\.\d+\."
    r"(?:attn\.(?:to_q|to_k|to_v|out_proj)|mlp\.(?:fc1|fc2))$"
)
MANAGER_ADALN_TARGET_PATTERN = (
    rf"(?:{MANAGER_TARGET_PATTERN}|^transformer\.(?:blocks\.\d+|final_layer)\.adaln_proj\.linear$)"
)


class CheckpointView(cvt.Checkpoint):
    """Adapt a ``safe_open`` handle (or any mapping) to :class:`convert.Checkpoint`."""

    def __init__(self, handle) -> None:
        self._handle = handle

    def keys(self):
        return self._handle.keys()

    def get_tensor(self, name):
        return self._handle.get_tensor(name)

    def metadata(self) -> Mapping[str, str]:
        return self._handle.metadata() or {}


@dataclass
class Installed:
    """Receipt of one install, used by ``uninstall`` and the probe report."""

    module: Any
    originals: list = field(default_factory=list)   # [(owner_module, attr, original)]
    added: Dict[str, Any] = field(default_factory=dict)
    caps: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "replaced": [f"{getattr(owner, '__name__', owner)}.{attr}"
                         for owner, attr, _ in self.originals],
            "added": sorted(self.added),
            "caps": self.caps,
        }


_STATE: Installed | None = None
#: Tests can substitute the tensor-ops implementation (e.g. meta tensors).
_OPS_OVERRIDE: cvt.Ops | None = None


def probe_module(module) -> dict:
    """Report which prerequisites exist, without importing anything else."""

    caps: dict[str, Any] = {"missing": [], "present": {}}
    for attr in REQUIRED_ATTRS:
        if hasattr(module, attr):
            caps["present"][attr] = True
        else:
            caps["missing"].append(attr)
    for attr in ("safe_open", "logger"):
        caps["present"][attr] = hasattr(module, attr)
    from_lora = getattr(getattr(module, "LoRAModel", None), "from_lora_tensors", None)
    caps["from_lora_tensors_params"] = (
        list(inspect.signature(from_lora).parameters) if from_lora else []
    )
    caps["supports_weights_mapper"] = "weights_mapper" in caps["from_lora_tensors_params"]
    spec_cls = getattr(module, "TurboSpec", None)
    caps["turbo_spec_fields"] = (
        [f.name for f in spec_cls.__dataclass_fields__.values()]
        if spec_cls is not None and hasattr(spec_cls, "__dataclass_fields__")
        else []
    )
    return caps


def _build_spec(module, spec_dict: dict):
    """Instantiate the deployed ``TurboSpec`` from our contract dict."""

    fields = set(getattr(getattr(module, "TurboSpec", None), "__dataclass_fields__", {}) or {})
    kwargs = {
        "filename": spec_dict["filename"],
        "task_family": spec_dict["task_family"],
        "denoise_steps": spec_dict["denoise_steps"],
        "video_shift": spec_dict["video_shift"],
        "audio_shift": spec_dict["audio_shift"],
        "rank": spec_dict["rank"],
        "alpha": spec_dict["alpha"],
    }
    if fields:
        missing = [k for k in kwargs if k not in fields]
        if missing:
            raise CapabilityError(
                [f"TurboSpec.{name}" for name in missing],
                "deployed TurboSpec fields differ from the pinned contract",
            )
    return module.TurboSpec(**kwargs)


def _patched_parse(module):
    """Keep the deployed parser; only correct the v1.2 shift.

    The old parser is the authority for step counts, task families and the
    default alpha; the overlay adds the one fact it lacks (``8step_v1.2`` uses the
    base model's shift, not 768p's 6.0).
    """

    import dataclasses

    original = getattr(module, "parse_turbo_filename", None)

    def parse_turbo_filename(name: str):
        if original is not None:
            spec = original(name)
            if spec is None:
                return None
            if name not in m.SUPPORTED_FILENAMES:
                return None
            if name == m.V1_2_8STEP_FILENAME:
                spec = (
                    dataclasses.replace(spec, video_shift=12.0)
                    if dataclasses.is_dataclass(spec)
                    else _replace_shift(spec, 12.0)
                )
            return spec
        result = m.parse_turbo_filename(name)
        return None if result is None or not result["supported_by_overlay"] else _build_spec(module, result)

    return parse_turbo_filename


def _replace_shift(spec, shift: float):
    spec.video_shift = shift
    return spec


def _patched_loader(module):
    def load_minimax_h3_turbo_lora(
        *,
        partition,
        lora_request,
        lora_path,
        dtype,
        unsupported_offload_mode=None,
    ):
        token = getattr(lora_request, "path", lora_path)
        selected = module._select_turbo_file(token)
        if selected is None:
            return None
        filename = selected.name
        if filename not in m.SUPPORTED_FILENAMES:
            raise ValueError(
                f"{filename} is a Turbo artifact this overlay does not support "
                f"(supported: {list(m.SUPPORTED_FILENAMES)})"
            )
        spec_dict = m.parse_turbo_filename(filename)
        if spec_dict is None:
            return None
        if unsupported_offload_mode is not None:
            raise ValueError(
                f"MiniMax-H3 Turbo dynamic LoRA does not support {unsupported_offload_mode}"
            )
        if spec_dict["task_family"] == "ref2v" and partition != "ref2va":
            raise ValueError(
                f"{filename} is a Ref2VA artifact; start with --task-type ref2va"
            )
        if spec_dict["task_family"] == "fl2v" and partition == "ref2va":
            raise ValueError(
                f"{filename} is an FL2VA/T2VA artifact; a Ref2VA-only server cannot serve it"
            )
        with module.safe_open(str(selected), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            declared_format = metadata.get("key_format")
            if declared_format not in (None, "minimax-h3-diffusers"):
                raise ValueError(
                    f"{filename} declares key_format={declared_format!r}, "
                    "expected 'minimax-h3-diffusers'"
                )
            view = CheckpointView(handle)
            probe_key = next(iter(view.keys()))
            converted = cvt.validate_and_convert(
                view,
                _ops_for(view.get_tensor(probe_key)),
                filename=filename,
                require_adaln=filename == m.V1_2_8STEP_FILENAME,
            )
        spec = _build_spec(module, converted.spec)
        peft_helper = module.PEFTHelper.from_dict(
            {
                "r": spec.rank,
                "lora_alpha": spec.alpha,
                "target_modules": (
                    MANAGER_ADALN_TARGET_PATTERN if converted.adaln else MANAGER_TARGET_PATTERN
                ),
            }
        )
        from_lora = getattr(module.LoRAModel, "from_lora_tensors")
        params = inspect.signature(from_lora).parameters
        kwargs = {
            "lora_model_id": getattr(lora_request, "lora_int_id", 0),
            "tensors": converted.tensors,
            "peft_helper": peft_helper,
            "device": "cpu",
            "dtype": dtype,
        }
        if "weights_mapper" in params:
            kwargs["weights_mapper"] = module.WeightsMapper(
                orig_to_new_substr={
                    "token_refiner.refiner_blocks.": "token_refiner.blocks.",
                    "transformer_blocks.": "blocks.",
                    "norm_out.linear.": "final_layer.adaln_proj.linear.",
                    ".attn.to_out.0.": ".attn.out_proj.",
                    ".ff.net.0.proj.": ".mlp.fc1.",
                    ".ff.net.2.": ".mlp.fc2.",
                    ".lora_A.default.": ".lora_A.",
                    ".lora_B.default.": ".lora_B.",
                }
            )
        lora_model = from_lora(**kwargs)
        for module_name, (rank, alpha) in converted.adaln.items():
            weights = lora_model.loras[module_name]
            weights.rank = rank
            weights.lora_alpha = alpha
            weights.scaling = alpha / rank
        packer = getattr(module, "_pack_h3_turbo_fc1", None)
        if packer is not None:
            packer(lora_model)     # deployed code path, same semantics as upstream
        else:
            _pack_fc1(module, lora_model)
        getattr(module, "logger", None) and module.logger.info(
            "overlay: %s task=%s steps=%d sigma_points=%d rank=%d alpha=%g adaln=%d shift=%g/%g",
            filename, spec.task_family, spec.denoise_steps, spec.denoise_steps + 1,
            spec.rank, spec.alpha, len(converted.adaln), spec.video_shift, spec.audio_shift,
        )
        return lora_model, peft_helper, spec

    return load_minimax_h3_turbo_lora


def _pack_fc1(module, lora_model) -> None:
    """Replicate upstream ``_pack_h3_turbo_fc1`` (gate/up halves, gate first)."""

    for module_name, weights in tuple(lora_model.loras.items()):
        if not module_name.endswith(".mlp.fc1"):
            continue
        gate_b, up_b = weights.lora_b.chunk(2, dim=0) if hasattr(weights.lora_b, "chunk") else (
            weights.lora_b[: weights.lora_b.shape[0] // 2],
            weights.lora_b[weights.lora_b.shape[0] // 2:],
        )
        lora_model.loras[module_name] = module.PackedLoRALayerWeights(
            module_name=module_name,
            rank=weights.rank,
            lora_alphas=[weights.lora_alpha, weights.lora_alpha],
            lora_a=[weights.lora_a, weights.lora_a],
            lora_b=[gate_b.contiguous(), up_b.contiguous()],
            scaling=[weights.scaling, weights.scaling],
        )


def install(module, *, pipeline=None, strict: bool = True,
            ops: cvt.Ops | None = None) -> dict:
    """Inject the Turbo loader into an already imported ``minimax_h3.lora`` module.

    ``pipeline`` must be passed when the server already imported the pipeline:
    ``pipeline_old.py`` does ``from .lora import load_minimax_h3_turbo_lora``, so
    patching only the lora module would leave the call site bound to the old
    function.  Both bindings are replaced and restored together.
    """

    global _STATE, _OPS_OVERRIDE
    _OPS_OVERRIDE = ops
    caps = probe_module(module)
    if caps["missing"]:
        if strict:
            raise CapabilityError(caps["missing"])
        return {"installed": False, "caps": caps}
    if _STATE is not None and _STATE.module is module:
        return {"installed": True, "already": True, "caps": caps}

    originals: list[tuple[Any, str, Any]] = []
    added: dict[str, Any] = {}
    new_parse = _patched_parse(module)
    new_loader = _patched_loader(module)
    for attr, replacement in (("parse_turbo_filename", new_parse),
                              ("load_minimax_h3_turbo_lora", new_loader)):
        originals.append((module, attr, getattr(module, attr, None)))
        setattr(module, attr, replacement)
        added[attr] = True
    # ``pipeline_old.py`` imports the loader by name, so its binding must be
    # replaced too or the call site keeps calling the old function.
    if pipeline is not None and hasattr(pipeline, "load_minimax_h3_turbo_lora"):
        originals.append((pipeline, "load_minimax_h3_turbo_lora",
                          pipeline.load_minimax_h3_turbo_lora))
        pipeline.load_minimax_h3_turbo_lora = new_loader
        added["pipeline.load_minimax_h3_turbo_lora"] = True

    _STATE = Installed(module=module, originals=originals, added=added, caps=caps)
    return {"installed": True, "already": False, "caps": caps, "receipt": _STATE.as_dict()}


def uninstall() -> dict:
    """Restore the exact originals captured by :func:`install`."""

    global _STATE
    if _STATE is None:
        return {"uninstalled": False, "reason": "not installed"}
    for owner, attr, original in reversed(_STATE.originals):
        if original is None:
            try:
                delattr(owner, attr)
            except AttributeError:  # pragma: no cover
                pass
        else:
            setattr(owner, attr, original)
    global _OPS_OVERRIDE
    receipt = {"uninstalled": True,
               "restored": [f"{getattr(owner, '__name__', owner)}.{attr}"
                            for owner, attr, _ in _STATE.originals]}
    _STATE = None
    _OPS_OVERRIDE = None
    return receipt


def installed() -> bool:
    return _STATE is not None


__all__ = [
    "CapabilityError",
    "CheckpointView",
    "Installed",
    "MANAGER_ADALN_TARGET_PATTERN",
    "MANAGER_TARGET_PATTERN",
    "NumpyOps",
    "REQUIRED_ATTRS",
    "TorchOps",
    "install",
    "installed",
    "probe_module",
    "uninstall",
]