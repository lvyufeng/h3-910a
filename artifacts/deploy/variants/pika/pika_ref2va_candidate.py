#!/usr/bin/env python3
"""Evidence-only Ref2VA role/packing candidate for the Pika six-step variant.

This module is a **metadata oracle**, not a runtime. It reproduces the native
``minimax_h3_packed_sequence_ref2va_blocks`` contract exactly enough to answer
the questions a Ref2VA wiring attempt has to settle *before* a device is
claimed: which packed rows are reference (pinned) and which are target, in what
order, which token ids/tags they carry, and what relative image/video/audio
position they get.

It deliberately does **not** import torch or NumPy, claim the native denoiser
is Ref2VA-ready, or wire a request-reference producer. The historical native
producer is visible in R76 but is not the pinned private runtime ABI, and its
multimodal order cannot be substituted for Pika's normalized request order.
The separate CPU single-image tensor seam consumes an already-encoded latent.

Pinned sources
--------------
* native packing: local
  ``/private/tmp/h3-overlay-321-source.8CR79RRC/omni_vllm_omni_diffusion_models_minimax_h3_packed_sequence.py``
  (``minimax_h3_packed_sequence_ref2va_blocks``, token-id constants, position
  helpers),
* native task/trunk routing: local ``pipeline_old.py``
  (``_dit_modules``, ``transformers_ref``, ``_transformer_for_task``),
* upstream Pika: ``Pika-Labs/Pika-H3-Flex`` @
  ``f961d7ed09a5932b7533559211b7d233e8f1c8e8`` (``src/pika_h3/pipeline.py``,
  ``src/pika_h3/core/conditioning.py``) for the reference limits, the
  ``tiered``/``pipeline`` reference rules and the FP32 condition contract.

Two distinctions this module exists to keep
-------------------------------------------
1. **The released Ref2VA trunk is a different set of weights from FL2VA.**
   In the historical combined native loader those weights are in
   ``transformers_ref``, not aliased to ``transformer``. A dedicated native
   Ref2VA load can name its sole module ``transformer``; asset identity, not
   the spelling of that slot, is the deployment gate.
2. **Released Ref2VA conditions are FP32** (``fp32_conditioning_v1``), unlike
   FL2VA's ``bf16_conditioning_v1``. The candidate records the required
   condition dtype and refuses to describe a plan as exact if the producer's
   dtype is unknown.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any, Mapping, Sequence

import pika_packing as packing

# ---------------------------------------------------------------- native pins
PATCH_H = 2
PATCH_W = 2
AUDIO_CHANNELS = 2
INTERP = 32
T_GROUP = 5
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0

#: Native token ids from the pinned packed-sequence module.
PAD_ID = -1
TEXT_ID = -5
IMGVID_COND_ID = -11
AUDIO_REF_COND_ID = -17
AUDIO_FIRST_ID = -15
AUDIO_ID = -14
VIDEO_FIRST_ID = -3
VIDEO_ID = -2
VIDEO_LAST_ID = -4

#: ``token_tags`` values.
TAG_VIDEO = 0
TAG_TEXT = 1
TAG_AUDIO = 2
TAG_PADDING = -1

#: Ref2VA trunk, and the native attribute that holds it.
REF2VA_TRUNK = "transformer_ref"
NATIVE_REF2VA_ATTR = "transformers_ref"
NATIVE_DEFAULT_ATTR = "transformer"
REF2VA_NUMERICS_POLICY = "fp32_conditioning_v1"
FL2VA_NUMERICS_POLICY = "bf16_conditioning_v1"

#: Upstream reference limits (``pipeline.py`` / ``conditioning.normalize_references``).
MAX_REFERENCES = 12
MAX_IMAGES = 9
MAX_VIDEOS = 3
MAX_AUDIO = 3
MAX_VIDEO_SECONDS_TOTAL = 15.0
MAX_AUDIO_SECONDS_TOTAL = 15.0
MIN_MEDIA_SECONDS = 2.0
MIN_VIDEO_REF_FRAMES = 22

#: Things this candidate does **not** pin. Each is a named refusal, not a guess.
OPEN_GATES: dict[str, str] = {
    "ref_blocks_producer": (
        "the exact private conditioning.ref_blocks producer has not been source-pinned for this lane; "
        "the historical R76 producer is reference material only, not a verified mapping for Pika"
    ),
    "numpy_bit_exactness": (
        "the CPU tensor seam compares representative single-image layouts against the published "
        "NumPy/Torch formulas; other reference layouts and private native runtime equality remain unverified"
    ),
    "condition_dtype_enforcement": (
        "the metadata oracle cannot verify media tensors; the CPU seam requires a pre-encoded FP32 "
        "single-image latent, not proof that a native producer emits it"
    ),
    "native_ref2va_ready": (
        "the Pika native denoiser implements FL2VA only; nothing here makes it Ref2VA-ready"
    ),
}


class Ref2VAError(ValueError):
    """The request violates the pinned Ref2VA contract."""


class Ref2VANotPinned(NotImplementedError):
    """The requested fact is not pinned by the available sources."""


# ------------------------------------------------------------------ positions
def axis_from_sqrt_area(dim: int, patch: int, sqrt_area: float) -> list[float]:
    """The Ref2VA spatial axis uses the same float64 grid as the FL2VA port."""
    if int(dim) // int(patch) <= 0:
        raise Ref2VAError(f"axis needs at least one cell, got dim={dim} patch={patch}")
    return packing.spatial_position_grid(dim, patch, sqrt_area)


def video_t_grid(n: int, origin: float) -> list[float]:
    """Published/native grid: accumulate AV frame spans *before* adding the origin."""
    if n <= 0:
        raise Ref2VAError(f"video_t_grid needs n >= 1, got {n}")
    return packing.temporal_position_grid(n, origin)


def video_t_span(n: int) -> float:
    """Native ``_video_t_span``: sequential float64 sum, on purpose."""
    total = 0.0
    for index in range(n):
        total += FRAME_RESCALE * FRAME_PER_TOKEN[index % T_GROUP]
    return total


def frame_grid(latent_h: int, latent_w: int, sqrt_area: float | None = None) -> list[tuple[float, float]]:
    """Row-major ``(h, w)`` pairs for one latent frame on a sqrt-area canvas."""
    area = float(latent_h * latent_w) ** 0.5 if sqrt_area is None else float(sqrt_area)
    h_grid = axis_from_sqrt_area(latent_h, PATCH_H, area)
    w_grid = axis_from_sqrt_area(latent_w, PATCH_W, area)
    return [(h, w) for h in h_grid for w in w_grid]


# -------------------------------------------------------------------- census
@dataclass(frozen=True)
class ReferenceEntry:
    """One reference in request order.

    Geometry is in **latent** cells for video-bearing entries (exactly what the
    native builder receives), never in pixels: a plan built from pixels would be
    silently wrong for every non-16 canvas.
    """

    kind: str  # image | video | audio
    latent_h: int = 0
    latent_w: int = 0
    latent_t: int = 0
    ref_audio_t: int = 0
    seconds: float | None = None
    frames: int | None = None

    def to_ref_block(self) -> dict[str, Any]:
        """The native ``ref_blocks`` entry this reference maps to."""
        if self.kind == "image":
            return {"kind": "image", "latent_h": self.latent_h, "latent_w": self.latent_w}
        if self.kind == "audio":
            return {"kind": "audio", "ref_audio_t": self.ref_audio_t}
        if self.kind == "latent_guide":
            # Internal AV condition block: last, on the target canvas, and it does
            # not advance the reference clock.
            return {
                "kind": "latent_guide",
                "ref_audio_t": self.ref_audio_t,
                "latent_t": self.latent_t,
                "latent_h": self.latent_h,
                "latent_w": self.latent_w,
            }
        if self.kind == "video":
            # A video reference that carries audio is the ``video_audio`` block;
            # the native builder packs its audio rows immediately before its
            # video rows and advances the clock by the longer span.
            block: dict[str, Any] = {
                "kind": "video_audio" if self.ref_audio_t else "video",
                "ref_audio_t": self.ref_audio_t,
                "latent_t": self.latent_t,
                "latent_h": self.latent_h,
                "latent_w": self.latent_w,
            }
            return block
        raise Ref2VAError(f"unsupported reference kind {self.kind!r}")

    @property
    def visual_rows(self) -> int:
        if self.kind == "image":
            return (self.latent_h // PATCH_H) * (self.latent_w // PATCH_W)
        if self.kind in ("video", "latent_guide"):
            return self.latent_t * (self.latent_h // PATCH_H) * (self.latent_w // PATCH_W)
        return 0

    @property
    def audio_rows(self) -> int:
        if self.kind == "audio":
            return self.ref_audio_t * AUDIO_CHANNELS
        if self.kind in ("video", "latent_guide"):
            return self.ref_audio_t * AUDIO_CHANNELS
        return 0


@dataclass(frozen=True)
class ReferenceCensus:
    """Per-request reference count/threshold census, with reasons on failure."""

    images: int
    videos: int
    audio: int
    total: int
    video_seconds: float
    audio_seconds: float
    failures: tuple[str, ...] = ()

    @property
    def has_visual_reference(self) -> bool:
        return (self.images + self.videos) > 0

    @property
    def ok(self) -> bool:
        return not self.failures

    def require(self) -> "ReferenceCensus":
        if self.failures:
            raise Ref2VAError("reference census failed: " + "; ".join(self.failures))
        return self

    def summary(self) -> dict[str, Any]:
        return {
            "counts": {"image": self.images, "video": self.videos, "audio": self.audio, "total": self.total},
            "limits": {
                "max_total": MAX_REFERENCES,
                "max_image": MAX_IMAGES,
                "max_video": MAX_VIDEOS,
                "max_audio": MAX_AUDIO,
                "max_video_seconds": MAX_VIDEO_SECONDS_TOTAL,
                "max_audio_seconds": MAX_AUDIO_SECONDS_TOTAL,
                "min_media_seconds": MIN_MEDIA_SECONDS,
                "min_video_frames": MIN_VIDEO_REF_FRAMES,
            },
            "video_seconds": self.video_seconds,
            "audio_seconds": self.audio_seconds,
            "has_visual_reference": self.has_visual_reference,
            "ok": self.ok,
            "failures": list(self.failures),
        }


def census(references: Sequence[ReferenceEntry]) -> ReferenceCensus:
    """Apply the upstream limits to an already-ordered reference list.

    ``seconds``/``frames`` are optional: when a caller has not measured them the
    duration rules are skipped rather than assumed satisfied, which is recorded
    as a failure so the gap cannot pass silently.
    """
    counts = {"image": 0, "video": 0, "audio": 0}
    for entry in references:
        if entry.kind == "latent_guide":
            continue  # internal conditioning block, not a user reference
        if entry.kind not in counts:
            raise Ref2VAError(f"unsupported reference kind {entry.kind!r}")
        counts[entry.kind] += 1
    total = sum(counts.values())
    failures: list[str] = []
    if total > MAX_REFERENCES:
        failures.append(f"{total} references exceeds {MAX_REFERENCES}")
    if counts["image"] > MAX_IMAGES:
        failures.append(f"{counts['image']} image references exceeds {MAX_IMAGES}")
    if counts["video"] > MAX_VIDEOS:
        failures.append(f"{counts['video']} video references exceeds {MAX_VIDEOS}")
    if counts["audio"] > MAX_AUDIO:
        failures.append(f"{counts['audio']} audio references exceeds {MAX_AUDIO}")
    if counts["image"] + counts["video"] == 0:
        failures.append("ref2va requires at least one image or video reference")

    video_seconds = 0.0
    audio_seconds = 0.0
    for index, entry in enumerate(references):
        if entry.kind == "video" and entry.frames is not None:
            if entry.seconds is None:
                failures.append(f"reference[{index}] video has frames but no measured seconds")
            else:
                video_seconds += float(entry.seconds)
                if not (MIN_MEDIA_SECONDS <= entry.seconds <= MAX_VIDEO_SECONDS_TOTAL):
                    failures.append(
                        f"reference[{index}] video is {entry.seconds:.3f}s, must be "
                        f"{MIN_MEDIA_SECONDS}–{MAX_VIDEO_SECONDS_TOTAL}s"
                    )
            if entry.frames < MIN_VIDEO_REF_FRAMES:
                failures.append(
                    f"reference[{index}] video has {entry.frames} frames, needs >= {MIN_VIDEO_REF_FRAMES}"
                )
        elif entry.kind == "audio" and entry.seconds is not None:
            audio_seconds += float(entry.seconds)
            if not (MIN_MEDIA_SECONDS <= entry.seconds <= MAX_AUDIO_SECONDS_TOTAL):
                failures.append(
                    f"reference[{index}] audio is {entry.seconds:.3f}s, must be "
                    f"{MIN_MEDIA_SECONDS}–{MAX_AUDIO_SECONDS_TOTAL}s"
                )
        elif entry.kind == "audio" and entry.seconds is None:
            failures.append(f"reference[{index}] audio has no measured seconds")
    if video_seconds > MAX_VIDEO_SECONDS_TOTAL + 1e-6:
        failures.append(f"video reference total {video_seconds:.3f}s exceeds {MAX_VIDEO_SECONDS_TOTAL}s")
    if audio_seconds > MAX_AUDIO_SECONDS_TOTAL + 1e-6:
        failures.append(f"standalone audio reference total {audio_seconds:.3f}s exceeds {MAX_AUDIO_SECONDS_TOTAL}s")

    return ReferenceCensus(
        images=counts["image"],
        videos=counts["video"],
        audio=counts["audio"],
        total=total,
        video_seconds=video_seconds,
        audio_seconds=audio_seconds,
        failures=tuple(failures),
    )


# ---------------------------------------------------------------------- plan
@dataclass(frozen=True)
class BlockSpan:
    """Where one reference block landed in the packed sequence."""

    index: int
    kind: str
    audio_slice: tuple[int, int] | None = None
    visual_slice: tuple[int, int] | None = None


@dataclass
class Ref2VAPlan:
    """Native packed layout for one Ref2VA request (metadata only)."""

    text_len: int
    latent_t: int
    latent_h: int
    latent_w: int
    audio_t: int
    blocks: list[BlockSpan]
    target_audio_slice: tuple[int, int]
    target_video_slice: tuple[int, int]
    pad_slice: tuple[int, int]
    used: int
    seq_len: int
    img_pos: list[int]
    audio_pos: list[int]
    text_pos: list[int]
    update_mask: list[bool]
    audio_update_mask: list[bool]
    token_tags: list[int]
    input_ids: list[int]
    img_position_ids: list[tuple[float, float, float]]
    video_spans: list[dict[str, Any]]
    temporal_offset: float
    media_time_origin: int
    reference_visual_rows: int
    reference_audio_rows: int

    # -- derived views -------------------------------------------------
    @property
    def target_visual_rows(self) -> int:
        return self.target_video_slice[1] - self.target_video_slice[0]

    @property
    def target_audio_rows(self) -> int:
        return self.target_audio_slice[1] - self.target_audio_slice[0]

    def pinned_visual_rows(self) -> list[int]:
        return [row for row, keep in zip(self.img_pos, self.update_mask) if not keep]

    def updated_visual_rows(self) -> list[int]:
        return [row for row, keep in zip(self.img_pos, self.update_mask) if keep]

    def pinned_audio_rows(self) -> list[int]:
        return [row for row, keep in zip(self.audio_pos, self.audio_update_mask) if not keep]

    def census(self) -> dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "used": self.used,
            "text_rows": self.text_len,
            "reference_visual_rows": self.reference_visual_rows,
            "reference_audio_rows": self.reference_audio_rows,
            "target_visual_rows": self.target_visual_rows,
            "target_audio_rows": self.target_audio_rows,
            "updated_visual_rows": len(self.updated_visual_rows()),
            "pinned_visual_rows": len(self.pinned_visual_rows()),
            "updated_audio_rows": int(sum(self.audio_update_mask)),
            "pinned_audio_rows": len(self.pinned_audio_rows()),
            "blocks": [
                {"index": b.index, "kind": b.kind, "audio_slice": b.audio_slice, "visual_slice": b.visual_slice}
                for b in self.blocks
            ],
            "target_audio_slice": self.target_audio_slice,
            "target_video_slice": self.target_video_slice,
            "pad_slice": self.pad_slice,
            "video_spans": list(self.video_spans),
            "media_time_origin": self.media_time_origin,
            "temporal_offset": self.temporal_offset,
        }


def _positive(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise Ref2VAError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0 or (value == 0 and not allow_zero):
        raise Ref2VAError(f"{name} must be {'>= 0' if allow_zero else '> 0'}, got {value}")
    return int(value)


def build_ref2va_plan(
    *,
    text_len: int,
    latent_t: int,
    latent_h: int,
    latent_w: int,
    audio_t: int,
    references: Sequence[ReferenceEntry],
    seq_len: int | None = None,
    temporal_offset: float = 0.0,
    media_time_origin: int | None = None,
    text_token_tags: Sequence[int] | None = None,
    single_image_publisher_sqrt: bool = False,
) -> Ref2VAPlan:
    """Replicate ``minimax_h3_packed_sequence_ref2va_blocks`` for one request.

    ``references`` must already be in **request order**: this function does not
    reorder them. If supplied, ``text_token_tags`` preserves the presentation's
    video-tagged vision rows without moving them out of the text prefix.
    Only the single-image CPU proof opts into the publisher's square root;
    the default and other reference layouts keep their historical arithmetic.
    """
    text_len = _positive(text_len, "text_len", allow_zero=True)
    tags = [TAG_TEXT] * text_len if text_token_tags is None else list(text_token_tags)
    if len(tags) != text_len or any(type(tag) is not int or tag not in (TAG_VIDEO, TAG_TEXT) for tag in tags):
        raise Ref2VAError("presentation tags must contain one integer VIDEO/TEXT tag per text row")
    latent_t = _positive(latent_t, "latent_t")
    latent_h = _positive(latent_h, "latent_h")
    latent_w = _positive(latent_w, "latent_w")
    audio_t = _positive(audio_t, "audio_t")
    if not isinstance(temporal_offset, float) and not isinstance(temporal_offset, int):
        raise Ref2VAError("temporal_offset must be a number")
    temporal_offset = float(temporal_offset)
    if temporal_offset != temporal_offset or temporal_offset in (float("inf"), float("-inf")):
        raise Ref2VAError("temporal_offset must be finite")
    if temporal_offset < 0:
        raise Ref2VAError("temporal_offset must be non-negative")
    if media_time_origin is not None and int(media_time_origin) < text_len:
        raise Ref2VAError("media_time_origin must follow the text prefix")
    origin_time = float(text_len if media_time_origin is None else int(media_time_origin))

    if type(single_image_publisher_sqrt) is not bool:
        raise Ref2VAError("single_image_publisher_sqrt must be a bool")
    blocks_in = [entry.to_ref_block() for entry in references]
    if not blocks_in:
        raise Ref2VAError("ref2va layout needs at least one reference block")
    if single_image_publisher_sqrt and (len(blocks_in) != 1 or blocks_in[0]["kind"] != "image"):
        raise Ref2VAError("publisher square root is scoped to one image reference")

    # ---- pass 1: parse and count (matches the native two-pass structure)
    parsed: list[dict[str, Any]] = []
    ref_visual_rows = 0
    ref_audio_rows = 0
    for index, raw in enumerate(blocks_in):
        kind = raw["kind"]
        if kind == "image":
            rh = _positive(raw["latent_h"], f"ref_blocks[{index}].latent_h")
            rw = _positive(raw["latent_w"], f"ref_blocks[{index}].latent_w")
            rows = (rh // PATCH_H) * (rw // PATCH_W)
            item = {"kind": kind, "latent_h": rh, "latent_w": rw, "rows": rows}
            ref_visual_rows += rows
        elif kind == "audio":
            rt = _positive(raw["ref_audio_t"], f"ref_blocks[{index}].ref_audio_t", allow_zero=True)
            rows = rt * AUDIO_CHANNELS
            item = {"kind": kind, "ref_audio_t": rt, "audio_rows": rows}
            ref_audio_rows += rows
        elif kind in ("video", "video_audio", "latent_guide"):
            rt = _positive(raw["ref_audio_t"], f"ref_blocks[{index}].ref_audio_t", allow_zero=True)
            vt = _positive(raw["latent_t"], f"ref_blocks[{index}].latent_t")
            vh = _positive(raw["latent_h"], f"ref_blocks[{index}].latent_h")
            vw = _positive(raw["latent_w"], f"ref_blocks[{index}].latent_w")
            if kind == "latent_guide" and (
                index != len(blocks_in) - 1
                or (vh, vw) != (latent_h, latent_w)
                or vt > latent_t
                or rt > audio_t
            ):
                raise Ref2VAError(
                    "latent_guide must be last, match the target canvas, and fit its AV lengths"
                )
            frame_rows = (vh // PATCH_H) * (vw // PATCH_W)
            item = {
                "kind": kind,
                "ref_audio_t": rt,
                "latent_t": vt,
                "latent_h": vh,
                "latent_w": vw,
                "frame_rows": frame_rows,
                "audio_rows": rt * AUDIO_CHANNELS,
                "video_rows": vt * frame_rows,
            }
            ref_audio_rows += item["audio_rows"]
            ref_visual_rows += item["video_rows"]
        else:
            raise Ref2VAError(f"ref_blocks[{index}].kind unsupported for ref2va: {kind!r}")
        parsed.append(item)

    ph, pw = latent_h // PATCH_H, latent_w // PATCH_W
    frame_rows = ph * pw
    video_rows = latent_t * frame_rows
    audio_rows = audio_t * AUDIO_CHANNELS
    used = text_len + ref_visual_rows + ref_audio_rows + audio_rows + video_rows
    resolved_seq_len = used if seq_len is None else _positive(seq_len, "seq_len")
    if resolved_seq_len < used:
        raise Ref2VAError(f"seq_len {resolved_seq_len} is smaller than the used length {used}")

    # ---- pass 2: slices, in request order, audio before video per AV block
    cursor = text_len
    spans: list[BlockSpan] = []
    for index, item in enumerate(parsed):
        kind = str(item["kind"])
        if kind == "image":
            rows = int(item["rows"])
            spans.append(BlockSpan(index=index, kind=kind, visual_slice=(cursor, cursor + rows)))
            cursor += rows
        elif kind == "audio":
            rows = int(item["audio_rows"])
            spans.append(BlockSpan(index=index, kind=kind, audio_slice=(cursor, cursor + rows)))
            cursor += rows
        else:
            a_rows = int(item["audio_rows"])
            v_rows = int(item["video_rows"])
            audio_slice = (cursor, cursor + a_rows)
            visual_slice = (audio_slice[1], audio_slice[1] + v_rows)
            spans.append(BlockSpan(index=index, kind=kind, audio_slice=audio_slice, visual_slice=visual_slice))
            cursor = visual_slice[1]

    target_audio_slice = (cursor, cursor + audio_rows)
    target_video_slice = (target_audio_slice[1], target_audio_slice[1] + video_rows)
    pad_slice = (target_video_slice[1], resolved_seq_len)

    # ---- positions
    target_area = sqrt(latent_h * latent_w) if single_image_publisher_sqrt else (latent_h * latent_w) ** 0.5
    target_frame = frame_grid(latent_h, latent_w, target_area)
    h_grid = axis_from_sqrt_area(latent_h, PATCH_H, target_area)
    w_grid = axis_from_sqrt_area(latent_w, PATCH_W, target_area)

    position = [[0.0, 0.0, 0.0] for _ in range(resolved_seq_len)]
    input_ids = [PAD_ID] * resolved_seq_len
    token_tags = [TAG_PADDING] * resolved_seq_len

    text_rows = list(range(text_len))
    for row, tag in enumerate(tags):
        input_ids[row] = TEXT_ID
        token_tags[row] = tag
        position[row][0] = float(row)

    video_spans: list[dict[str, Any]] = []
    ref_img_pos: list[int] = []
    ref_audio_pos: list[int] = []
    audio_ref_rows: list[int] = []
    t_cursor = origin_time

    for span, item in zip(spans, parsed):
        kind = span.kind
        if kind == "image":
            assert span.visual_slice is not None
            start, stop = span.visual_slice
            rows = list(range(start, stop))
            for row in rows:
                input_ids[row] = IMGVID_COND_ID
                token_tags[row] = TAG_VIDEO
            ref_img_pos.extend(rows)
            rh, rw = int(item["latent_h"]), int(item["latent_w"])
            ref_area = sqrt(rh * rw) if single_image_publisher_sqrt else None
            for offset, (h, w) in enumerate(frame_grid(rh, rw, ref_area)):
                position[start + offset] = [t_cursor, h, w]
            t_cursor += 1.0
        elif kind == "audio":
            assert span.audio_slice is not None
            start, stop = span.audio_slice
            ref_t = int(item["ref_audio_t"])
            rows = list(range(start, stop))
            for row in rows:
                input_ids[row] = AUDIO_REF_COND_ID
                token_tags[row] = TAG_AUDIO
            ref_audio_pos.extend(rows)
            audio_ref_rows.extend(rows)
            for offset, index in enumerate(range(ref_t)):
                position[start + offset][0] = t_cursor + index
            if ref_t:
                for offset in range(ref_t):
                    position[start + offset][2] = float(w_grid[0])
                for offset in range(ref_t, int(item["audio_rows"])):
                    position[start + offset][2] = float(w_grid[-1])
            t_cursor += float(ref_t)
        else:
            assert span.audio_slice is not None and span.visual_slice is not None
            a_start, a_stop = span.audio_slice
            v_start, v_stop = span.visual_slice
            ref_t = int(item["ref_audio_t"])
            vt, vh, vw = int(item["latent_t"]), int(item["latent_h"]), int(item["latent_w"])
            a_rows = list(range(a_start, a_stop))
            v_rows = list(range(v_start, v_stop))
            for row in a_rows:
                input_ids[row] = AUDIO_REF_COND_ID
                token_tags[row] = TAG_AUDIO
            for row in v_rows:
                input_ids[row] = IMGVID_COND_ID
                token_tags[row] = TAG_VIDEO
            ref_audio_pos.extend(a_rows)
            audio_ref_rows.extend(a_rows)
            ref_img_pos.extend(v_rows)

            ref_grid_h = axis_from_sqrt_area(vh, PATCH_H, (vh * vw) ** 0.5)
            ref_grid_w = axis_from_sqrt_area(vw, PATCH_W, (vh * vw) ** 0.5)
            for offset, index in enumerate(range(ref_t)):
                position[a_start + offset][0] = t_cursor + index
            if ref_t:
                for offset in range(ref_t):
                    position[a_start + offset][2] = float(ref_grid_w[0])
                for offset in range(ref_t, int(item["audio_rows"])):
                    position[a_start + offset][2] = float(ref_grid_w[-1])
            ref_frame = [(h, w) for h in ref_grid_h for w in ref_grid_w]
            t_values = video_t_grid(vt, t_cursor)
            for frame in range(vt):
                for cell, (h, w) in enumerate(ref_frame):
                    position[v_start + frame * len(ref_frame) + cell] = [t_values[frame], h, w]
            video_spans.append(
                {
                    "start": v_start,
                    "latent_grid": (vt, vh // PATCH_H, vw // PATCH_W),
                    "role": "reference",
                }
            )
            if kind != "latent_guide":
                t_cursor += max(float(ref_t), video_t_span(vt))

    video_spans.append(
        {"start": target_video_slice[0], "latent_grid": (latent_t, ph, pw), "role": "target"}
    )

    # ---- target segment: audio then video, at the accumulated clock
    a_start, a_stop = target_audio_slice
    v_start, v_stop = target_video_slice
    for row in range(a_start, a_stop):
        input_ids[row] = AUDIO_ID
        token_tags[row] = TAG_AUDIO
    input_ids[a_start] = AUDIO_FIRST_ID
    for row in range(v_start, v_stop):
        input_ids[row] = VIDEO_ID
        token_tags[row] = TAG_VIDEO
    input_ids[v_start] = VIDEO_FIRST_ID
    input_ids[v_stop - 1] = VIDEO_LAST_ID

    for index in range(audio_t):
        for channel in range(AUDIO_CHANNELS):
            row = a_start + channel * audio_t + index
            position[row][0] = t_cursor + index
            position[row][2] = float(w_grid[0]) if channel == 0 else float(w_grid[-1])

    t_values = video_t_grid(latent_t, t_cursor)
    for frame in range(latent_t):
        for cell, (h, w) in enumerate(target_frame):
            position[v_start + frame * len(target_frame) + cell] = [t_values[frame], h, w]

    # ---- temporal offset: target AV, reference AV; images and text stay put
    if temporal_offset:
        # Native adds the offset to every audio_mask row and every reference/target
        # video row; images, text and padding keep their clock.
        for row in audio_ref_rows:
            position[row][0] += temporal_offset
        for row in range(a_start, a_stop):
            position[row][0] += temporal_offset
        for row in range(v_start, v_stop):
            position[row][0] += temporal_offset
        for span_block in spans:
            if span_block.kind in ("video", "video_audio", "latent_guide"):
                assert span_block.visual_slice is not None
                for row in range(*span_block.visual_slice):
                    position[row][0] += temporal_offset

    # ---- masks and gather order (references first, then target)
    target_img_pos = list(range(v_start, v_stop))
    target_audio_pos = list(range(a_start, a_stop))
    img_pos = ref_img_pos + target_img_pos
    audio_pos = ref_audio_pos + target_audio_pos
    update_mask = [False] * ref_visual_rows + [True] * len(target_img_pos)
    if len(update_mask) != len(img_pos):
        raise Ref2VAError("update_mask length disagrees with img_pos")
    audio_update_mask = [False] * ref_audio_rows + [True] * len(target_audio_pos)
    if len(audio_update_mask) != len(audio_pos):
        raise Ref2VAError("audio_update_mask length disagrees with audio_pos")

    return Ref2VAPlan(
        text_len=text_len,
        latent_t=latent_t,
        latent_h=latent_h,
        latent_w=latent_w,
        audio_t=audio_t,
        blocks=spans,
        target_audio_slice=target_audio_slice,
        target_video_slice=target_video_slice,
        pad_slice=pad_slice,
        used=used,
        seq_len=resolved_seq_len,
        img_pos=img_pos,
        audio_pos=audio_pos,
        text_pos=text_rows,
        update_mask=update_mask,
        audio_update_mask=audio_update_mask,
        token_tags=token_tags,
        input_ids=input_ids,
        img_position_ids=[tuple(value) for value in position],
        video_spans=video_spans,
        temporal_offset=temporal_offset,
        media_time_origin=int(origin_time),
        reference_visual_rows=ref_visual_rows,
        reference_audio_rows=ref_audio_rows,
    )


# ------------------------------------------------------------------- trunk
@dataclass(frozen=True)
class TrunkBinding:
    """Which trunk a Ref2VA request must run, and why it is not the FL2VA one."""

    task: str
    trunk: str
    native_attribute: str
    weights_prefix: str
    numerics_policy: str
    shares_weights_with_fl2va: bool
    note: str

    def summary(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "trunk": self.trunk,
            "native_attribute": self.native_attribute,
            "weights_prefix": self.weights_prefix,
            "numerics_policy": self.numerics_policy,
            "shares_weights_with_fl2va": self.shares_weights_with_fl2va,
            "note": self.note,
        }


def resolve_trunk_binding(task: str) -> TrunkBinding:
    """Historical **combined** native loader's task routing, not a live pin.

    Its ``transformers_ref`` is a separate module instance with its own weight
    prefix, never a view of FL2VA. The dedicated historical Ref2VA loader
    instead used ``transformer`` for the sole Ref2VA module. A live integration
    must verify the private source and Ref2VA asset, not infer either from a
    Python attribute name.
    """
    if task == "ref2va":
        return TrunkBinding(
            task=task,
            trunk=REF2VA_TRUNK,
            native_attribute=NATIVE_REF2VA_ATTR,
            weights_prefix="transformers_ref.",
            numerics_policy=REF2VA_NUMERICS_POLICY,
            shares_weights_with_fl2va=False,
            note=(
                "native _transformer_for_task returns self.transformers_ref for ref2va; it is a distinct "
                "MiniMaxH3DiTModel with its own weight prefix, and the reference adapter targets trunk "
                "'transformer_ref' (fp32_conditioning_v1), unlike FL2VA's 'transformer' "
                "(bf16_conditioning_v1)"
            ),
        )
    if task == "fl2va":
        return TrunkBinding(
            task=task,
            trunk="transformer",
            native_attribute=NATIVE_DEFAULT_ATTR,
            weights_prefix="transformer.",
            numerics_policy=FL2VA_NUMERICS_POLICY,
            shares_weights_with_fl2va=True,
            note="FL2VA stays on the default trunk; this candidate does not modify it",
        )
    raise Ref2VAError(f"unknown task {task!r}")


def require_ref2va_producer(*, pinned: bool = False) -> None:
    """Refuse to describe an unordered reference list as a Ref2VA plan."""
    if not pinned:
        raise Ref2VANotPinned(OPEN_GATES["ref_blocks_producer"])


def condition_dtype_contract(numerics_policy: str) -> str:
    """The condition dtype each released policy requires."""
    if numerics_policy == REF2VA_NUMERICS_POLICY:
        return "float32"
    if numerics_policy == FL2VA_NUMERICS_POLICY:
        return "bfloat16"
    raise Ref2VAError(f"unknown numerics policy {numerics_policy!r}")


def open_gates() -> dict[str, str]:
    """Named refusals: what this candidate does not pin."""
    return dict(OPEN_GATES)


__all__ = [
    "AUDIO_CHANNELS",
    "AUDIO_FIRST_ID",
    "AUDIO_ID",
    "AUDIO_REF_COND_ID",
    "BlockSpan",
    "FL2VA_NUMERICS_POLICY",
    "IMGVID_COND_ID",
    "MAX_AUDIO",
    "MAX_AUDIO_SECONDS_TOTAL",
    "MAX_IMAGES",
    "MAX_REFERENCES",
    "MAX_VIDEOS",
    "MAX_VIDEO_SECONDS_TOTAL",
    "MIN_MEDIA_SECONDS",
    "MIN_VIDEO_REF_FRAMES",
    "NATIVE_DEFAULT_ATTR",
    "NATIVE_REF2VA_ATTR",
    "OPEN_GATES",
    "PAD_ID",
    "REF2VA_NUMERICS_POLICY",
    "REF2VA_TRUNK",
    "Ref2VAError",
    "Ref2VANotPinned",
    "Ref2VAPlan",
    "ReferenceCensus",
    "ReferenceEntry",
    "TAG_AUDIO",
    "TAG_PADDING",
    "TAG_TEXT",
    "TAG_VIDEO",
    "TEXT_ID",
    "TrunkBinding",
    "VIDEO_FIRST_ID",
    "VIDEO_ID",
    "VIDEO_LAST_ID",
    "axis_from_sqrt_area",
    "build_ref2va_plan",
    "census",
    "condition_dtype_contract",
    "frame_grid",
    "open_gates",
    "require_ref2va_producer",
    "resolve_trunk_binding",
    "video_t_grid",
    "video_t_span",
]