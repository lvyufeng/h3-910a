"""R322: guarded request-local Larry sampler/native raw-logit boundary.

NO global patch, FlashGen loader, merge, remote operation, model download or
native x0-scheduler fallback. Use with the independently installed activation
bypass. Native model returns raw POSITIVE logits; Larry standalone returns
(-video.to(state_dtype), -slope * audio.to(state_dtype)). Preserve those casts,
then its multiply/divide/add order, including half rounding. These operations
must not be algebraically cancelled into a raw-logit Euler step.

Default scope is six-evaluation T2VA. Pre-noised native anchors and isolated tail
padding are available only with explicit external evidence; they are NOT proved
by the vendor's standalone T2VA source. This module is a boundary implementation,
not a verified full pipeline. CUDA BF16 RNG != native CPU FP32 same-seed RNG !=
NPU FP16 RNG; provenance and exact supplied row hashes are mandatory.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import inspect
from pathlib import Path
from typing import Any, Callable

import larry_sampler as vendor_math
from community_contract import LARRY, adapter_pairs

RAW_CONTRACT = "omni-native-positive-video-and-audio-logits/no-slope"
BRIDGE_SCHEDULER = "larry-standalone-dual-clock-euler"
VENDOR_SHA = "ca8d2f18c71c062f21739e321374e71a451e0db3884327cb6711e973d40f9555"
NATIVE_PINS = {
    "transformer": "56a8df4bd41033c3169ae29bfc6c7045f28faf60a3c3fcac7f290c18bd4028c7",
    "branch": "9009d843a5097f2193d3b1aeb36a679e7ec51d88e655d791738a576a910cd0ea",
    "pipeline_audit_only": "f4be02f3aa3ee273a02bff491931fdf84a1acf4ee50051bd9d3106434514d473",
    "time_request_audit_only": "c20569799afd74c984e6a323a12c0a587dc6c70d84d375770c81cdccb503de9e",
}
VIDEO_SIGMAS = tuple(vendor_math.timesteps(6))
AUDIO_SIGMAS = tuple(vendor_math.time_shift_sigma(s) for s in VIDEO_SIGMAS)


@dataclass(frozen=True)
class Request:
    alias: str
    task: str
    seed: int
    precision: str
    evaluations: int = 6
    video_shift: float = 12.0
    audio_shift: float = 3.0
    scheduler: str = BRIDGE_SCHEDULER
    cfg_scale: float = 1.0
    acknowledge_fp16_candidate: bool = False
    # These evidence IDs do not certify themselves: receipt marks extension scope.
    anchor_evidence: str = ""
    padding_evidence: str = ""

    def validate(self):
        if self.alias != LARRY.alias or self.task not in ("t2va", "fl2va", "ref2va"):
            raise ValueError("Explicit independent Larry alias and supported boundary task required")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63 - 1:
            raise ValueError("Explicit nonnegative seed with a valid seed+1 required")
        if (self.evaluations, self.video_shift, self.audio_shift, self.scheduler, self.cfg_scale) != (6, 12., 3., BRIDGE_SCHEDULER, 1.):
            raise ValueError("This bridge pins six evaluations, video/audio 12/3, direct dual-clock Euler and no CFG branch")
        if self.precision not in ("fp16-candidate", "bf16-reference"):
            raise ValueError("Choose an explicit precision lane")
        if self.precision == "fp16-candidate" and not self.acknowledge_fp16_candidate:
            raise ValueError("FP16 differs from upstream BF16; explicit candidate acknowledgement required")
        if self.task != "t2va" and not self.anchor_evidence:
            raise ValueError("Vendor standalone is T2VA; conditional boundary extension requires independent anchor evidence")


@dataclass(frozen=True)
class Layout:
    seq_len: int
    used_len: int
    text_positions: tuple[int, ...]
    video_positions: tuple[int, ...]
    audio_positions: tuple[int, ...]
    video_update: tuple[bool, ...]
    audio_update: tuple[bool, ...]
    token_tags: tuple[int, ...]

    @property
    def video_targets(self):
        return tuple(i for i, update in enumerate(self.video_update) if update)
    @property
    def audio_targets(self):
        return tuple(i for i, update in enumerate(self.audio_update) if update)
    @property
    def video_anchors(self):
        return tuple(i for i, update in enumerate(self.video_update) if not update)
    @property
    def audio_anchors(self):
        return tuple(i for i, update in enumerate(self.audio_update) if not update)

    def validate(self, request):
        request.validate()
        if type(self.seq_len) is not int or type(self.used_len) is not int or not 0 < self.used_len <= self.seq_len:
            raise ValueError("Invalid single-request packed extent")
        if len(self.token_tags) != self.seq_len or len(self.video_update) != len(self.video_positions) or len(self.audio_update) != len(self.audio_positions):
            raise ValueError("Packed row/mask/tag lengths disagree")
        if any(type(v) is not bool for v in (*self.video_update, *self.audio_update)):
            raise ValueError("Update masks must contain exact booleans")
        positions = (*self.text_positions, *self.video_positions, *self.audio_positions)
        if len(positions) != self.used_len or set(positions) != set(range(self.used_len)):
            raise ValueError("Text/media rows must partition the used document, with no overlap or unknown row")
        for group in (self.text_positions, self.video_positions, self.audio_positions):
            if not group or tuple(sorted(set(group))) != group:
                raise ValueError("Each packed position sequence must be nonempty, unique and ordered")
        if any(self.token_tags[p] not in (0, 1) for p in self.text_positions) or any(self.token_tags[p] != 0 for p in self.video_positions) or any(self.token_tags[p] != 2 for p in self.audio_positions):
            raise ValueError("Native modality tags differ from the checked text/video/audio contract")
        if not self.video_targets or not self.audio_targets:
            raise ValueError("Both target streams are required; locked audio is unsupported")
        if self.seq_len > self.used_len:
            if not request.padding_evidence or any(tag != -1 for tag in self.token_tags[self.used_len:]):
                raise ValueError("Only externally verified isolated suffix padding with -1 tags is supported")
        if request.task == "t2va" and (self.video_anchors or self.audio_anchors):
            raise ValueError("T2VA cannot silently contain reference/keyframe anchors")
        if request.task == "fl2va" and (not self.video_anchors or self.audio_anchors):
            raise ValueError("FL2VA boundary requires visual-only anchors")
        if request.task == "ref2va" and not (self.video_anchors or self.audio_anchors):
            raise ValueError("Ref2VA requires declared reference rows")


@dataclass(frozen=True)
class NoiseReceipt:
    mode: str
    video_seed: int
    audio_seed: int
    rng_device: str
    video_rows_sha256: str
    audio_rows_sha256: str
    provenance: str

    def validate(self, request, video_targets, audio_targets, ops):
        if self.mode not in ("device-seeded-candidate", "external-identical-values") or not self.provenance:
            raise ValueError("Explicit noise provenance is required; native same-seed CPU noise is not a Larry default")
        if (self.video_seed, self.audio_seed) != (request.seed, request.seed + 1):
            raise ValueError("Larry uses independent generators seed and seed+1, never native same-seed audio")
        if not self.rng_device or self.video_rows_sha256 != ops.digest(video_targets) or self.audio_rows_sha256 != ops.digest(audio_targets):
            raise ValueError("Noise provenance does not match these exact target values/layout/dtype")


@dataclass(frozen=True)
class Step:
    index: int
    sigma_video: float
    sigma_audio: float
    t_video: float
    t_audio: float
    visual_anchor_t: float
    audio_anchor_t: float
    video_rows: Any
    audio_rows: Any


@dataclass(frozen=True)
class NativeLogits:
    video: Any
    audio: Any
    sigma_video: float
    contract: str


def vendor_velocities(logits, video_like, audio_like, *, sigma_video, ops):
    """Mirror vendor forward's final return, BEFORE vendor sample's division."""
    if not isinstance(logits, NativeLogits) or logits.contract != RAW_CONTRACT or logits.sigma_video != sigma_video:
        raise ValueError("Tagged same-step native positive logits/no-slope required; do not pass velocity or denoised x0")
    video = ops.cast_like(logits.video, video_like)
    audio = ops.cast_like(logits.audio, audio_like)
    slope = vendor_math.time_shift_slope(max(sigma_video, 1e-6))
    return -video, (-slope) * audio


class TorchOps:
    """Only imported on the host where caller already holds the request tensors."""
    def __init__(self):
        import torch
        self.torch = torch
    def clone(self, x): return x.clone()
    def permute(self, x, axes): return x.permute(*axes)
    def select(self, x, rows):
        index = self.torch.tensor(rows, dtype=self.torch.long, device=x.device)
        return x.index_select(0, index)
    def put(self, dst, rows, src):
        index = self.torch.tensor(rows, dtype=self.torch.long, device=dst.device)
        dst[index] = src.to(dtype=dst.dtype)
    def cast_like(self, x, like): return x.to(device=like.device, dtype=like.dtype)
    def dtype(self, x): return str(x.dtype).removeprefix("torch.")
    def device(self, x): return str(x.device)
    def sequence(self, x): return tuple(x.detach().cpu().reshape(-1).tolist())
    def digest(self, x):
        raw = x.detach().cpu().contiguous().view(self.torch.uint8).numpy()
        return hashlib.sha256(memoryview(raw)).hexdigest()
    def current_device_check(self, x):
        if x.device.type in ("npu", "privateuseone") and x.device.index != self.torch.npu.current_device():
            raise ValueError("Request tensor is not on the current NPU device")


def denoise_request(call_native, *, request, layout, initial_video_rows, initial_audio_rows,
                    noise_receipt, ops, progress=None, cancel=None):
    """Return full media rows plus honest request-local evidence, not a pipeline.

    call_native(Step)->NativeLogits must be an explicitly tagged boundary; for a
    real module use bind_native_branch below. Video/audio rows contain only their
    own streams (anchors included), not all packed sequence rows. Anchors are
    already noised externally; this function never re-noises/reorders them.
    """
    layout.validate(request)
    if getattr(call_native, "contract", None) != RAW_CONTRACT:
        raise ValueError("Explicit native positive-logit callable required")
    if getattr(call_native, "locked_audio", False) or getattr(call_native, "pdd", False) or getattr(call_native, "edit", False):
        raise ValueError("Locked audio, edits and PDD/FlashGen schedules are unsupported")
    video, audio = initial_video_rows, initial_audio_rows
    if tuple(video.shape) != (len(layout.video_positions), 96) or tuple(audio.shape) != (len(layout.audio_positions), 32):
        raise ValueError("Expected complete native video[rows,96] and audio[rows,32]")
    state_dtype = "float16" if request.precision == "fp16-candidate" else "bfloat16"
    if ops.dtype(video) != state_dtype or ops.dtype(audio) != state_dtype or ops.device(video) != ops.device(audio):
        raise ValueError("State dtype/device must be explicit; native FP32 state is not vendor half arithmetic")
    ops.current_device_check(video)
    v_template, a_template = ops.clone(video), ops.clone(audio)
    v_state, a_state = ops.select(video, layout.video_targets), ops.select(audio, layout.audio_targets)
    noise_receipt.validate(request, v_state, a_state, ops)
    v_anchor_sha = ops.digest(ops.select(video, layout.video_anchors))
    a_anchor_sha = ops.digest(ops.select(audio, layout.audio_anchors))
    calls = []

    def velocity(v, a, sigma):
        index = len(calls)
        if index >= 6 or sigma != VIDEO_SIGMAS[index]:
            raise ValueError("Unexpected/repeated sampler request interval")
        if cancel: cancel()
        ops.current_device_check(v)
        if ops.dtype(v) != state_dtype or ops.dtype(a) != state_dtype or ops.device(v) != ops.device(a):
            raise ValueError("Sampler state precision/device changed during six-step trajectory")
        full_v, full_a = ops.clone(v_template), ops.clone(a_template)
        ops.put(full_v, layout.video_targets, v)
        ops.put(full_a, layout.audio_targets, a)
        sa = AUDIO_SIGMAS[index]
        tv, ta = 1.0 - sigma, 1.0 - sa
        frame = Step(index, sigma, sa, tv, ta, max(tv, .999), max(ta, 1.), full_v, full_a)
        if progress: progress(index, sigma, 6)
        raw = call_native(frame)
        if not isinstance(raw, NativeLogits) or tuple(raw.video.shape) != tuple(full_v.shape) or tuple(raw.audio.shape) != tuple(full_a.shape):
            raise ValueError("Native callable returned wrong complete media output shapes")
        if ops.dtype(raw.video) != "float32" or ops.dtype(raw.audio) != "float32" or ops.device(raw.video) != ops.device(v) or ops.device(raw.audio) != ops.device(a):
            raise ValueError("Pinned native output heads must return same-device FP32 raw logits")
        selected = NativeLogits(ops.select(raw.video, layout.video_targets), ops.select(raw.audio, layout.audio_targets), raw.sigma_video, raw.contract)
        vv, aa = vendor_velocities(selected, v, a, sigma_video=sigma, ops=ops)
        calls.append({"index": index, "sigma_video": sigma, "sigma_audio": sa,
                      "t_video": tv, "t_audio": ta, "visual_anchor_t": frame.visual_anchor_t,
                      "audio_anchor_t": frame.audio_anchor_t})
        return vv, aa

    try:
        # No x0 conversion; exact source scalar multiply/divide/add sequence.
        final_v, final_a = vendor_math.sample(velocity, v_state, a_state, steps=6,
                                             velocity_contract=vendor_math.CONTRACT)
    finally:
        if progress: progress(None, None, None)
    if len(calls) != 6 or ops.dtype(final_v) != state_dtype or ops.dtype(final_a) != state_dtype:
        raise RuntimeError("Sampler did not perform exactly six precision-preserving native evaluations")
    out_v, out_a = ops.clone(v_template), ops.clone(a_template)
    ops.put(out_v, layout.video_targets, final_v)
    ops.put(out_a, layout.audio_targets, final_a)
    if ops.digest(ops.select(out_v, layout.video_anchors)) != v_anchor_sha or ops.digest(ops.select(out_a, layout.audio_anchors)) != a_anchor_sha:
        raise RuntimeError("Condition/reference anchor bits changed")
    return out_v, out_a, {
        "alias": LARRY.alias, "task": request.task, "evaluations": len(calls),
        "scheduler": BRIDGE_SCHEDULER, "video_sigmas": list(VIDEO_SIGMAS), "audio_sigmas": list(AUDIO_SIGMAS),
        "raw_contract": RAW_CONTRACT, "sampler_velocity_contract": vendor_math.CONTRACT,
        "output_cast_before_sign_slope": True, "audio_slope_multiply_divide_preserved": True,
        "native_x0_scheduler_used": False, "flashgen_or_hf_fallback": False,
        "noise_mode": noise_receipt.mode, "rng_device": noise_receipt.rng_device,
        "video_seed": noise_receipt.video_seed, "audio_seed": noise_receipt.audio_seed,
        "cuda_bf16_rng_identity_claimed": False, "precision": request.precision,
        "standalone_t2va_boundary_scope": request.task == "t2va" and not layout.video_anchors and not layout.audio_anchors,
        "conditional_extension_evidence": request.anchor_evidence or None,
        "padding_evidence": request.padding_evidence or None,
        "anchors_bitwise_preserved": True, "calls": calls,
        "native_model_bound": bool(getattr(call_native, "native_model_bound", False)),
        "full_pipeline_or_video_verified": False,
    }


def validate_active_bypass(model, installation, request):
    if installation is None or installation.restored:
        raise ValueError("Live independently installed Larry activation bypass required; baseline is not a fallback")
    receipt = installation.receipt
    if (receipt.get("alias"), receipt.get("artifact_sha256"), receipt.get("projection_count"), receipt.get("precision")) != (LARRY.alias, LARRY.sha256, 259, request.precision):
        raise ValueError("Installed activation bypass differs from this exact request/artifact/precision")
    expected = {name[:-len(".weight")] for name in adapter_pairs()}
    if {b.plan.module for b in installation.bindings} != expected or len(installation.bindings) != 259:
        raise ValueError("Every one of the 259 pinned projections must be bound, not a single-canary hook")
    for binding in installation.bindings:
        module = model.get_submodule(binding.plan.module)
        if module is not binding.module or module.forward is not binding.replacement or getattr(module, "_larry_v4_bypass", None) is not binding:
            raise ValueError("Larry hook was restored/replaced or attached to a different model")
    for owner, attribute, _ in installation.caches:
        if getattr(owner, attribute) is not None:
            raise ValueError("Baseline AdaLN cache became active during request")


class NativeBranchCall:
    contract = RAW_CONTRACT
    native_model_bound = True
    pdd = edit = locked_audio = False
    def __init__(self, model, branch, layout, ops, installation=None, request=None):
        self.model, self.branch, self.layout, self.ops = model, branch, layout, ops
        self.installation, self.request = installation, request
        self.native_model_bound = installation is not None
    def _rows_for_native_scatter(self, rows, buffer_name, positions, width, modality):
        # forward_kwargs fills cloned FP32 buffers via advanced indexing. Torch
        # requires the RHS to match the buffer dtype, even though the Larry
        # sampler owns FP16/BF16 state. Widen only this call's input rows; do not
        # change the RNG, sampler state, logits, or the native scatter itself.
        buffer = getattr(self.branch, buffer_name, None)
        if (buffer is None or self.ops.dtype(buffer) != "float32"
                or tuple(buffer.shape) != (1, self.layout.seq_len, width)):
            raise ValueError(f"Native {buffer_name} must retain its packed FP32 buffer layout")
        if tuple(rows.shape) != (len(positions), width):
            raise ValueError(f"Larry {modality} row shape does not match the native positions")
        if self.ops.dtype(rows) not in ("float16", "bfloat16"):
            raise ValueError(f"Larry {modality} rows must remain FP16 or BF16 before staging")
        if self.ops.device(rows) != self.ops.device(buffer):
            raise ValueError(f"Larry {modality} rows and native buffer must be on the same device")
        return self.ops.cast_like(rows, buffer)

    def __call__(self, step):
        if self.installation is not None:
            validate_active_bypass(self.model, self.installation, self.request)
        observed = (self.ops.sequence(self.branch.img_pos), self.ops.sequence(self.branch.audio_pos),
                    self.ops.sequence(self.branch.update_mask), self.ops.sequence(self.branch.audio_update_mask),
                    self.ops.sequence(self.branch.token_tags_dev))
        expected = (self.layout.video_positions, self.layout.audio_positions, self.layout.video_update,
                    self.layout.audio_update, self.layout.token_tags)
        if observed != expected:
            raise ValueError("Request packing/masks/tags changed after boundary bind")
        # Reuse the existing packed kwargs/positions/RoPE/TP-aware model. No new
        # permutation, synthetic mask, model loader or global monkeypatch.
        video_rows = self._rows_for_native_scatter(step.video_rows, "x_base", self.layout.video_positions, 96, "video")
        audio_rows = self._rows_for_native_scatter(step.audio_rows, "audio_x_base", self.layout.audio_positions, 32, "audio")
        kwargs = self.branch.forward_kwargs(video_rows=video_rows, audio_rows=audio_rows,
            t_video=step.t_video, t_audio=step.t_audio, imgvid_cond_timestep=step.visual_anchor_t,
            audio_ref_cond_timestep=step.audio_anchor_t)
        if set(kwargs) & {"pdd_step", "video_target_timesteps", "audio_target_timesteps"}:
            raise ValueError("Unexpected edited/PDD forward contract")
        video, audio = self.model(**kwargs)
        return NativeLogits(video, audio, step.sigma_video, RAW_CONTRACT)


def bind_native_branch(model, branch, *, request, installation, ops=None):
    """Verify exact provided native sources and snapshot packing before binding.

    No call is made here, no model/cache/sampler is changed. Caller remains in
    inference_mode with independently installed Larry bypass and verified TP.

    Usage (caller-supplied exact noise; no pipeline _initial_noise fallback)::

        ops = TorchOps()
        req = Request(LARRY.alias, "t2va", seed, "fp16-candidate",
                      acknowledge_fp16_candidate=True,
                      padding_evidence="verified single-document suffix mask receipt")
        call, layout = bind_native_branch(model, branch, request=req,
                                          installation=live_bypass, ops=ops)
        vr, ar, noise = noise_from_latents(video_half_noise, audio_half_noise,
            request=req, provenance="actual seeds+device/values receipt",
            mode="device-seeded-candidate", rng_device="npu", ops=ops)
        vr, ar, receipt = denoise_request(call, request=req, layout=layout,
            initial_video_rows=vr, initial_audio_rows=ar, noise_receipt=noise,
            ops=ops, progress=native_publish_progress, cancel=check_cancel)

    For conditional extension, full media rows must already include independently
    noised anchors at layout.video_anchors/audio_anchors; the NoiseReceipt hashes
    cover target rows only. Never label a native same-seed CPU noise stream as
    device-seeded Larry noise or label this request bridge a verified pipeline.
    """
    request.validate()
    ops = TorchOps() if ops is None else ops
    for obj, key in ((type(model), "transformer"), (type(branch), "branch")):
        path = inspect.getsourcefile(obj)
        if path is None or hashlib.sha256(Path(path).read_bytes()).hexdigest() != NATIVE_PINS[key]:
            raise ValueError(f"Native {key} source differs from the reviewed pin; re-audit instead of fallback")
    validate_active_bypass(model, installation, request)
    if getattr(getattr(model, "arch", None), "pdd_steps", 0) or getattr(branch, "locked_audio_rows", None) is not None:
        raise ValueError("PDD or locked audio is unsupported")
    packed = branch.static_kwargs["packed_seq_params"]
    cu = ops.sequence(packed["cu_seqlens_q"])
    if packed.get("num_requests") != 1 or cu != (0, branch.used_len, branch.seq_len):
        raise ValueError("Only the original single-request used-prefix/suffix-pad packing is supported")
    if branch.static_kwargs.get("skip_mask_out_condition") is not False:
        raise ValueError("Native condition-output masking contract differs")
    layout = Layout(int(branch.seq_len), int(branch.used_len),
        ops.sequence(branch.text_pos_dev), ops.sequence(branch.img_pos), ops.sequence(branch.audio_pos),
        ops.sequence(branch.update_mask), ops.sequence(branch.audio_update_mask), ops.sequence(branch.token_tags_dev))
    layout.validate(request)
    return NativeBranchCall(model, branch, layout, ops, installation, request), layout


def noise_from_latents(video_latent, audio_latent, *, request, provenance, mode, rng_device, ops=None):
    """Pack caller-supplied exact noise values, not native _initial_noise fallback.

    Device RNG and BF16/FP16 streams differ: use external identical latent values
    for a numerical parity experiment. For an NPU product candidate explicitly
    name its different RNG provenance. No CUDA parity assertion is manufactured.
    """
    request.validate()
    ops = TorchOps() if ops is None else ops
    if len(video_latent.shape) != 5 or tuple(video_latent.shape[:2]) != (1, 24) or len(audio_latent.shape) != 4 or tuple(audio_latent.shape[:3]) != (1, 32, 2):
        raise ValueError("Require B1 C24 video and B1 C32 stereo-audio latent tensors")
    _, _, t, h, w = video_latent.shape
    if t <= 0 or h <= 0 or w <= 0 or audio_latent.shape[-1] <= 0 or h % 2 or w % 2:
        raise ValueError("No empty noise or silent latent spatial padding; supply explicit even H/W")
    state_dtype = "float16" if request.precision == "fp16-candidate" else "bfloat16"
    if ops.dtype(video_latent) != state_dtype or ops.dtype(audio_latent) != state_dtype or ops.device(video_latent) != ops.device(audio_latent):
        raise ValueError("Noise latents must already use the explicit same-device state precision")
    # Source patchify_video / pack_audio order, channel-major stereo rows.
    video = ops.permute(video_latent.reshape(1, 24, t, h // 2, 2, w // 2, 2), (0, 2, 3, 5, 1, 4, 6)).reshape(-1, 96)
    audio = ops.permute(audio_latent[0], (1, 2, 0)).reshape(-1, 32)
    receipt = NoiseReceipt(mode, request.seed, request.seed + 1, rng_device,
                           ops.digest(video), ops.digest(audio), provenance)
    receipt.validate(request, video, audio, ops)
    return video, audio, receipt
