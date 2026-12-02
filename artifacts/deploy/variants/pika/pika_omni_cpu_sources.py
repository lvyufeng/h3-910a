"""Read and compile allowlisted CPU definitions from exact public Omni bytes.

Shared by offline ABI probes only. No Omni imports, model loading, production
binding, runtime discovery or network reads.
"""
from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

OMNI_REVISION = "8656334235dcd1c034dc61443fbcf6e3c4550ce3"
_SOURCE_ROOT = Path(__file__).resolve().parents[1] / "fastvideo/upstream_vllm_omni/vllm_omni/diffusion"
PACKER = "models/minimax_h3/packed_sequence.py"
BRANCH = "models/minimax_h3/denoise_loop.py"
LAYOUT_TYPES = "attention/backends/abstract.py"
SEQ_ALIGN = 64
# Whole-file pins, independent of the local provenance JSON. Execute the same
# bytes we hash; a second read could select different source definitions.
_SOURCE_PINS = {
    PACKER: (31718, "b15109158459299e4aac7fece97ee7fa083bf9c5537f377cac8910a86ef43800"),
    BRANCH: (28621, "7b0182d9aa26f3881cc1db2f0ec9d4dbc26674edd7c91f74e1de96496e53d612"),
    LAYOUT_TYPES: (19780, "03256309e46ada724d3c9cdf1c7e920981d7311a74dd2481ef68b7ed38c5c4bb"),
}


class OmniSourceError(ValueError):
    """The vendored exact-source CPU boundary could not be loaded."""


def verified_source(name: str) -> tuple[Path, bytes]:
    size, digest = _SOURCE_PINS[name]
    path = _SOURCE_ROOT / name
    try:
        with path.open("rb") as handle:
            data = handle.read(size + 1)
    except OSError as exc:
        raise OmniSourceError(f"missing pinned Omni source: {name}") from exc
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise OmniSourceError(f"pinned Omni source drift at {OMNI_REVISION}: {name}")
    return path, data


def selected_defs(name: str, names: str, deps: dict[str, Any], *, branch_methods: str = "") -> dict[str, Any]:
    """Compile exact allowlisted definitions, not Omni imports or initialization."""
    path, data = verified_source(name)
    wanted = set(names.split())
    body = []
    for node in ast.parse(data, filename=str(path)).body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            body.append(node)
            continue
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            key = node.name
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            key = node.target.id
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
        else:
            continue
        if key not in wanted:
            continue
        wanted.remove(key)
        if isinstance(node, ast.ClassDef) and key == "MiniMaxH3DenoiseBranch":
            selected = set(branch_methods.split())
            node.body = [item for item in node.body if isinstance(item, ast.FunctionDef) and item.name in selected]
            if {item.name for item in node.body} != selected:
                raise OmniSourceError("pinned Omni branch methods do not match the CPU scope")
        body.append(node)
    if wanted:
        raise OmniSourceError(f"pinned Omni definitions missing in {name}: {sorted(wanted)}")
    scope = {"__name__": f"_pika_omni_cpu_{path.stem}", **deps}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec", dont_inherit=True), scope)
    return scope


def load_denoise_branch(torch: Any) -> tuple[Any, Any]:
    layouts = selected_defs(LAYOUT_TYPES, "VideoTokenSpan VideoTokenLayout", dict(dataclass=dataclass, Literal=Literal))
    branch = selected_defs(
        BRANCH, "MiniMaxH3DenoiseBranch minimax_h3_prepare_denoise_rows MINIMAX_H3_VIDEO_ROW_WIDTH MINIMAX_H3_AUDIO_ROW_WIDTH",
        dict(torch=torch, Any=Any, REFERENCE_ISOLATION_STATE="reference_isolation",
             VideoTokenSpan=layouts["VideoTokenSpan"], VideoTokenLayout=layouts["VideoTokenLayout"]),
        branch_methods="__init__ forward_kwargs _unique_step_timesteps _upload fill_timesteps",
    )
    return branch["MiniMaxH3DenoiseBranch"], branch["minimax_h3_prepare_denoise_rows"]


def copy_static(value: Any, torch: Any) -> Any:
    """Callbacks can inspect tensors without mutating the branch's fixed inputs."""
    if type(value) is torch.Tensor:
        return value.clone()
    if isinstance(value, dict):
        return {key: copy_static(item, torch) for key, item in value.items()}
    # Pinned VideoTokenLayout/Span are frozen and hold plain ints and tuples.
    return value
