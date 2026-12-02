"""Offline first/last FL2VA handoff through the pinned public Omni branch.

Use the Pika publisher's already-encoded conditioning boundary, not Omni's
standalone condition-noise recipe. Only selected CPU definitions from the
verified source snapshots run here. No Omni installation, serving, DiT, model
binding, private runtime, media or accelerator is involved.
"""
from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import pika_fl2va_cpu as release
import pika_geometry as geometry
import pika_native_denoise as native
import pika_packing as packing
import pika_scheduler as scheduler

OMNI_REVISION = "8656334235dcd1c034dc61443fbcf6e3c4550ce3"
_SOURCE_ROOT = Path(__file__).resolve().parents[1] / "fastvideo/upstream_vllm_omni/vllm_omni/diffusion"
_PACKER = "models/minimax_h3/packed_sequence.py"
_BRANCH = "models/minimax_h3/denoise_loop.py"
_LAYOUT_TYPES = "attention/backends/abstract.py"
# Whole file pins verified against the public revision, independent of the
# checked-out provenance JSON. Execute the same bytes we hash, not a reread.
_SOURCE_PINS = {
    _PACKER: (31718, "b15109158459299e4aac7fece97ee7fa083bf9c5537f377cac8910a86ef43800"),
    _BRANCH: (28621, "7b0182d9aa26f3881cc1db2f0ec9d4dbc26674edd7c91f74e1de96496e53d612"),
    _LAYOUT_TYPES: (19780, "03256309e46ada724d3c9cdf1c7e920981d7311a74dd2481ef68b7ed38c5c4bb"),
}
_SEQ_ALIGN = 64


@dataclass(frozen=True)
class NativeFL2VAStep:
    index: int
    sigma_video: float
    sigma_audio: float
    model_inputs: dict[str, Any]
    # Actual fill_timesteps output and all-target audio mask (sideband, not
    # arguments to the synthetic/native forward).
    row_timesteps: Any
    audio_update_mask: Any


@dataclass(frozen=True)
class NativeFL2VAProbe:
    denoise: native.PikaNativeResult
    terminal_latents: tuple[Any, Any]
    seq_len: int
    used_len: int
    augmentation_seed: int
    omni_revision: str = OMNI_REVISION
    scope: str = "cpu_fl2va_public_omni_branch_synthetic_velocity_only"


def _verified_source(name: str) -> tuple[Path, bytes]:
    path = _SOURCE_ROOT / name
    size, digest = _SOURCE_PINS[name]
    try:
        with path.open("rb") as handle:
            data = handle.read(size + 1)
    except OSError as exc:
        raise release.CPUFL2VAError(f"missing pinned Omni source: {name}") from exc
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise release.CPUFL2VAError(f"pinned Omni source drift at {OMNI_REVISION}: {name}")
    return path, data


def _selected_defs(name: str, names: str, deps: dict[str, Any], *, branch_methods: str = "") -> dict[str, Any]:
    """Compile exact allowlisted definitions, not Omni imports or initialization."""
    path, data = _verified_source(name)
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
                raise release.CPUFL2VAError("pinned Omni branch methods do not match the CPU scope")
        body.append(node)
    if wanted:
        raise release.CPUFL2VAError(f"pinned Omni definitions missing in {name}: {sorted(wanted)}")
    scope = {"__name__": f"_pika_omni_cpu_{path.stem}", **deps}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec", dont_inherit=True), scope)
    return scope


def _load_omni_cpu(torch: Any) -> tuple[Any, Any, Any]:
    import numpy as np

    layouts = _selected_defs(_LAYOUT_TYPES, "VideoTokenSpan VideoTokenLayout", dict(dataclass=dataclass, Literal=Literal))
    packer = _selected_defs(
        _PACKER,
        """minimax_h3_packed_sequence _resolve_padded_seq_len _keyframe_cond_frame_indices
           _resolve_keyframe_frame_indices _axis_from_sqrt_area _video_t_grid _temporal_position_span
           MINIMAX_H3_FL2VA_KEYFRAME_SIGNATURES MINIMAX_H3_TEXT_ID MINIMAX_H3_IMGVID_COND_ID
           MINIMAX_H3_AUDIO_FIRST_ID MINIMAX_H3_AUDIO_ID MINIMAX_H3_VIDEO_FIRST_ID MINIMAX_H3_VIDEO_ID
           MINIMAX_H3_VIDEO_LAST_ID MINIMAX_H3_PAD_ID MINIMAX_H3_SEQ_ALIGN
           _PATCH_H _PATCH_W _FRAME_RESCALE _T_GROUP _FRAME_PER_TOKEN _INTERP""",
        dict(torch=torch, np=np, Sequence=Sequence, OmniClientError=release.CPUFL2VAError),
    )
    branch = _selected_defs(
        _BRANCH, "MiniMaxH3DenoiseBranch minimax_h3_prepare_denoise_rows MINIMAX_H3_VIDEO_ROW_WIDTH MINIMAX_H3_AUDIO_ROW_WIDTH",
        dict(torch=torch, Any=Any, REFERENCE_ISOLATION_STATE="reference_isolation",
             VideoTokenSpan=layouts["VideoTokenSpan"], VideoTokenLayout=layouts["VideoTokenLayout"]),
        branch_methods="__init__ forward_kwargs _unique_step_timesteps _upload fill_timesteps",
    )
    return packer["minimax_h3_packed_sequence"], branch["MiniMaxH3DenoiseBranch"], branch["minimax_h3_prepare_denoise_rows"]


def _require_equal(name: str, actual: Any, expected: Any, torch: Any) -> None:
    release._require_cpu(actual, name, torch, dtype=expected.dtype)
    if not torch.equal(actual, expected):
        raise release.CPUFL2VAError(f"unsupported native FL2VA {name}")


def _require_first_last_packed(
    packed: dict[str, Any], *, text: int, cond: int, audio: int, video: int,
    grid: tuple[int, int, int], seq_len: int, torch: Any,
) -> None:
    # Unlike the legacy unpadded adapter, validate the exact order and mask,
    # not just the number of False entries. native_pika_denoise slices the
    # leading condition block, so arbitrary masks could silently shift state.
    keys = {"seq_len", "input_ids", "image_mask", "audio_mask", "img_pos", "audio_pos", "text_pos",
            "update_mask", "img_position_ids", "token_tags", "cu_seqlens", "document_id", "latent_grid",
            "video_row_start", "video_spans"}
    if type(packed) is not dict or set(packed) != keys:
        raise release.CPUFL2VAError("unsupported native FL2VA packed schema (no audio references or mixed rows)")
    a0, v0, used = text + cond, text + cond + audio, text + cond + audio + video
    rows = torch.arange(seq_len)
    for name, value in (
        ("seq_len", torch.tensor(seq_len)),
        ("cu_seqlens", torch.tensor([0, used, seq_len], dtype=torch.int32)),
        ("text_pos", rows[:text]),
        ("img_pos", torch.cat((rows[text:a0], rows[v0:used]))),
        ("audio_pos", rows[a0:v0]),
        ("image_mask", ((rows >= text) & (rows < a0)) | ((rows >= v0) & (rows < used))),
        ("audio_mask", (rows >= a0) & (rows < v0)),
        ("document_id", (rows >= used).to(torch.int32)),
        ("latent_grid", torch.tensor(grid)),
        ("video_row_start", torch.tensor(v0)),
    ):
        _require_equal(name, packed[name], value, torch)
    _require_equal("update_mask (exact condition prefix)", packed["update_mask"], torch.arange(cond + video) >= cond, torch)
    if packed["video_spans"] != ({"start": v0, "latent_grid": grid, "role": "target"},):
        raise release.CPUFL2VAError("unsupported native FL2VA video spans")
    positions = packed["img_position_ids"]
    release._require_cpu(positions, "native positions", torch, dtype=torch.float64)
    if tuple(positions.shape) != (seq_len, 3) or not bool(torch.isfinite(positions).all()):
        raise release.CPUFL2VAError("native FL2VA needs finite FP64 positions covering the padded sequence")
    _require_equal("padding positions", positions[used:], torch.zeros((seq_len - used, 3), dtype=torch.float64), torch)
    tags = torch.full((seq_len,), -1, dtype=torch.long)
    tags[:text], tags[text:a0], tags[a0:v0], tags[v0:used] = 1, 0, 2, 0
    _require_equal("token_tags", packed["token_tags"], tags, torch)


def _copy_static(value: Any, torch: Any) -> Any:
    if type(value) is torch.Tensor:
        return value.clone()
    if isinstance(value, dict):
        return {key: _copy_static(item, torch) for key, item in value.items()}
    # The pinned VideoTokenLayout/Span types are frozen, and hold plain ints.
    return value


def run_cpu_native_first_last_fl2va(
    *,
    task: str,
    keyframes: Sequence[Mapping[str, Any]],
    text_token_tags: Any,
    prompt_embeds: Any,
    target_latent_grid: tuple[int, int, int],
    target_audio_latents: int,
    frame_count: int,
    seed: int,
    velocity_fixture: Callable[[NativeFL2VAStep], tuple[Any, Any]],
    pad_seq_len: int | None = None,
) -> NativeFL2VAProbe:
    """Pass the publisher's encoded Pika first/last anchors into exact Omni methods.

    ``frame_count`` resolves semantic (0,-1); this is not a pixel geometry
    validator. The fixture returns compact [C+V,96] and [2T,32] velocities.
    No prepacked inputs, other tasks, externally supplied branch, or model
    options. The native loop's finite gate also covers discarded anchor logits.
    """
    if type(frame_count) is not int or frame_count < 2:
        raise release.CPUFL2VAError("distinct first/last pixel frame indices require frame_count >= 2")
    if not callable(velocity_fixture):
        raise release.CPUFL2VAError("this CPU probe needs an explicit velocity fixture")
    backend = native.native_torch_backend(device="cpu")
    torch = backend.torch
    prepared = release._prepare_first_last_inputs(
        torch=torch, task=task, keyframes=keyframes, text_token_tags=text_token_tags, prompt_embeds=prompt_embeds,
        target_latent_grid=target_latent_grid, target_audio_latents=target_audio_latents, seed=seed, manifest=None,
    )
    f, h, w = target_latent_grid
    if f < 2:
        raise release.CPUFL2VAError("distinct first/last positions need at least two video latents")
    used = prepared.used_rows
    seq = ((used + _SEQ_ALIGN - 1) // _SEQ_ALIGN) * _SEQ_ALIGN if pad_seq_len is None else pad_seq_len
    if type(seq) is not int or not used <= seq <= release.MAX_CPU_PACKED_ROWS or seq % _SEQ_ALIGN:
        raise release.CPUFL2VAError("pad_seq_len must cover used rows, align to 64 and fit the CPU row budget")
    patch_grid = (f, h // 2, w // 2)
    rpf = geometry.rows_per_frame(h, w)
    l, c, a, v = prepared.tags.numel(), 2 * rpf, 2 * target_audio_latents, f * rpf
    v_shape, a_shape = (c + v, native.VIDEO_ROW_WIDTH), (a, native.AUDIO_ROW_WIDTH)
    plan = native.build_plan(
        variant=task, request_seed=seed, latent_grid=target_latent_grid, video_noise_shape=prepared.video_shape,
        audio_noise_shape=prepared.audio_shape, num_condition_video_rows=c, schedule=prepared.schedule,
    )
    pack, branch_type, pin_rows = _load_omni_cpu(torch)
    device = torch.device("cpu")
    # Several pinned definitions intentionally allocate host tensors without a
    # device argument. Set a scoped CPU context; do not alter the caller's default.
    with device, torch.no_grad():
        packed = pack(text_len=l, latent_t=f, latent_h=h, latent_w=w, audio_t=target_audio_latents,
                      include_keyframe_cond=True, keyframe_frame_indices=(0, -1), frame_count=frame_count, seq_len=pad_seq_len)
        _require_first_last_packed(packed, text=l, cond=c, audio=a, video=v, grid=patch_grid, seq_len=seq, torch=torch)
        tags = packed["token_tags"].clone()
        tags[packed["text_pos"]] = prepared.tags  # native pipeline's vision-span override
        branch = branch_type(packed=packed, text_embeddings=prepared.prompt, token_tags=tags, device=device)
        _require_equal("branch update_mask", branch.update_mask_dev, packed["update_mask"], torch)
        _require_equal("branch audio_update_mask", branch.audio_update_mask_dev, torch.ones(a, dtype=torch.bool), torch)

        video, audio, anchors = release._draw_first_last_inputs(prepared, backend)
        convert = native.native_noise_converter()

        def singleton(role, value):
            return convert(role, value)[0]  # external noise is B=1; native gathers are rank 2

        full_video, initial_audio = pin_rows(
            positive=branch, initial_video_rows=torch.cat((torch.zeros_like(anchors[0]), singleton("video", video))),
            initial_audio_rows=singleton("audio", audio), keyframe_cond_rows=anchors[0], audio_ref_rows=None, device=device,
        )
        calls = 0

        def predict(**model_inputs):
            nonlocal calls
            sv, sa = plan.video_ladder[calls], plan.audio_ladder[calls]
            tv, ta = scheduler.timestep_from_sigma(sv), scheduler.timestep_from_sigma(sa)
            filled = torch.empty(seq, dtype=torch.float32)
            branch.fill_timesteps(filled, t_video=tv, t_audio=ta,
                                  imgvid_cond_timestep=max(tv, geometry.KEYFRAME_NOISE_AUG), audio_ref_cond_timestep=1.0)
            _require_equal("branch scalar timestep reduction",
                           model_inputs["unique_timesteps"][model_inputs["inverse_indices"]], filled, torch)
            # Only static values alias the branch. Expose copies so a fixture
            # may inspect/mutate snapshots without poisoning later forwards.
            for key in branch.static_kwargs:
                model_inputs[key] = _copy_static(model_inputs[key], torch)
            step = NativeFL2VAStep(calls, sv, sa, model_inputs, filled, branch.audio_update_mask_dev.clone())
            calls += 1
            result = velocity_fixture(step)
            release._check_velocities(result, v_shape, a_shape, torch)
            return result

        denoise = native.native_pika_denoise(
            model=predict, positive=branch, initial_target_video_rows=full_video[branch.update_mask_dev],
            initial_target_audio_rows=initial_audio, keyframe_cond_rows=full_video[~branch.update_mask_dev],
            request_seed=seed, backend=backend, plan=plan, noise_to_rows=singleton,
            lora_binding="none_cpu_synthetic_fixture", publish=lambda *_: None,
        )
        terminal = (
            packing.video_rows_to_external(denoise.target_video_rows[None], f, h, w).contiguous(),
            packing.audio_rows_to_external(denoise.target_audio_rows[None], target_audio_latents).contiguous(),
        )
    return NativeFL2VAProbe(denoise, terminal, seq, used, prepared.augmentation_seed)
