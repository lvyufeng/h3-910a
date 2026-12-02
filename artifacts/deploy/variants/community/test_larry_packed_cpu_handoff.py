"""Larry request arithmetic on the exact R324 branch, with synthetic CPU logits.

Historical branch/pipeline/VAE source sections are reconstructed in memory
and hash-checked. The pipeline archive predates the final private pipeline.
No overlay is installed, and no runtime, PDD/native scheduler, model weights,
accelerator, trained decoder or media is used here.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
import time
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Literal, Sequence
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parents[2]
PUBLIC = "deploy/variants/fastvideo/upstream_vllm_omni/vllm_omni/diffusion"
H3 = f"{PUBLIC}/models/minimax_h3"
OLD_BRANCH = "diagnostics/round111/source/denoise_loop.py"
ARCHIVE_DIFF = "deploy/fasth3/pdd_port.patch"
OMNI_H3 = "vllm_omni/diffusion/models/minimax_h3"
PACKER = f"{H3}/packed_sequence.py"
LAYOUT = f"{PUBLIC}/attention/backends/abstract.py"
PACKED_TOKENS = "diagnostics/round122/source_support122/packed_tokens.py"
PIPELINE = "diagnostics/round126/native_sources/pipeline.py"
VAE = "diagnostics/round126/native_sources/vae.py"
DAC = "diagnostics/round137/native_sources/dac_audio_vae.py"
COMFY = "deploy/variants/community/sources/comfy_model.py"
VENDOR = "deploy/variants/community/sources/larry_generate.py"

sys.path.insert(0, str(HERE))
import larry_native_denoise as bridge
import larry_omni_request as lifecycle
import larry_private_runtime as runtime
import larry_sampler as sampler

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None

SOURCE_PINS = {
    OLD_BRANCH: "f1462a7768fce060462299d5dadb3b235f630ceee61ad1b7096bc8c607c2bb6b",
    ARCHIVE_DIFF: "0e444f486737b51aa64816045bd84f648c395807eca538d82080363c16326196",
    PACKER: "b15109158459299e4aac7fece97ee7fa083bf9c5537f377cac8910a86ef43800",
    LAYOUT: "03256309e46ada724d3c9cdf1c7e920981d7311a74dd2481ef68b7ed38c5c4bb",
    PACKED_TOKENS: "20994e723054071e34acc41398e9d1636c226802e49894ac9162f5a808feb06f",
    PIPELINE: "d6bdeefd6ca0424d2cc8e3c441e3736538d6a989d21b595c109d79650f9bd399",
    VAE: "4d5bbe4ff0f4b5d00757682b76465a16356aff5cc28b40f3caeb53e858731827",
    DAC: "ec04939602d4710d039e83f558a7572547669652f7fa967e3de0a3b6c48cfd48",
    COMFY: "882c280b05aa60cd17f231e5e2389b921b52880fb3b4e23574c0aba5f2bd5024",
    VENDOR: bridge.VENDOR_SHA,
}
SEED = 324
CANONICAL_TEXT_ROWS = 49  # Synthetic prompt length, not a live encoder result.


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read_source(name):
    with (ARTIFACTS / name).open("rb") as source:
        data = source.read(256 * 1024 + 1)
    if len(data) > 256 * 1024 or _sha(data) != SOURCE_PINS[name]:
        raise ValueError(f"Larry CPU source drift: {name}")
    return data


def _assignment(node):
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return None


ARCHIVED_OUTPUTS = {
    OLD_BRANCH: ("denoise_loop.py", bridge.NATIVE_PINS["branch"]),
    # This pipeline is the reproducible intermediate, not the later private
    # f4be02f3… whole-file pin. Do not admit it to the serving code.
    PIPELINE: ("pipeline_minimax_h3.py", "99262a6f10e614182fc8af18c46cfe7634add07dd9fba69c633a9b2d6b4aa435"),
    VAE: ("vae.py", "b890a0e9a5558dbdaa8d3cc37ae2a6d4e4dc22305509b017c57043c20625eaf9"),
}
_HUNK = re.compile(rb"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@[^\n]*\n", re.M)


def _reconstruct(name):
    """Replay an exact, single archived diff section without a runtime tree."""
    rel, expected = ARCHIVED_OUTPUTS[name]
    path = f"{OMNI_H3}/{rel}"
    source = _read_source(name).splitlines(keepends=True)
    diff = _read_source(ARCHIVE_DIFF)
    marker = f"--- a/{path}\n+++ b/{path}\n".encode()
    if diff.count(marker) != 1:
        raise ValueError(f"missing unique archived diff section: {path}")
    section = diff.split(marker, 1)[1].split(b"\n--- a/", 1)[0]
    if not section.endswith(b"\n"):
        section += b"\n"
    hunks = list(_HUNK.finditer(section))
    if not hunks:
        raise ValueError(f"missing archived hunks for {path}")
    cursor, output = 0, []
    for index, hunk in enumerate(hunks):
        old_at, old_count, new_at, new_count = map(int, hunk.groups())
        old_at, new_at = old_at - 1, new_at - 1
        stop = hunks[index + 1].start() if index + 1 < len(hunks) else len(section)
        old, new = [], []
        for line in section[hunk.end():stop].splitlines(keepends=True):
            if len(old) == old_count and len(new) == new_count and line == b"\n":
                continue  # separator between archived file sections
            if line == b"\n":
                line = b" \n"  # archived blank context has no leading space
            if line[:1] not in (b" ", b"-", b"+"):
                raise ValueError(f"unsupported archived patch line for {path}")
            if not line.startswith(b"+"):
                old.append(line[1:])
            if not line.startswith(b"-"):
                new.append(line[1:])
        if (old_at < cursor or source[old_at:old_at + old_count] != old
                or len(old) != old_count or len(new) != new_count or len(output) + old_at - cursor != new_at):
            raise ValueError(f"archived hunk does not match its exact context: {path}")
        output.extend(source[cursor:old_at])
        output.extend(new)
        cursor = old_at + old_count
    output.extend(source[cursor:])
    data = b"".join(output)
    if _sha(data) != expected:
        raise ValueError(f"reconstructed Larry source differs from pin: {path}")
    return data


def _definitions(name, names, namespace, *, methods=None, data=None):
    """Execute only pinned definitions, never source-module imports or startup."""
    tree = ast.parse(_read_source(name) if data is None else data, filename=name)
    wanted = set(names.split())
    body = [ast.parse("from __future__ import annotations").body[0]]
    for node in tree.body:
        key = node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else _assignment(node)
        if key not in wanted:
            continue
        wanted.remove(key)
        if methods and key in methods:
            selected = set(methods[key].split())
            # Only exact selected methods are needed from archive classes;
            # avoid loading their base classes or unrelated method decorators.
            kept = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in selected]
            if {n.name for n in kept} != selected:
                raise ValueError(f"missing pinned methods in {name}:{key}")
            node.body, node.bases, node.keywords, node.decorator_list = kept, [], [], []
        body.append(node)
    if wanted:
        raise ValueError(f"missing definitions in {name}: {sorted(wanted)}")
    mod = ModuleType(f"_larry_cpu_{Path(name).stem}")
    mod.__dict__.update(namespace)
    with patch.dict(sys.modules, {mod.__name__: mod}):
        exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), name, "exec"), mod.__dict__)
    return mod


class ArchivePins(unittest.TestCase):
    def test_reconstructed_archive_matches_recorded_branch_and_vae_not_the_final_pipeline(self):
        self.assertEqual(_sha(_reconstruct(OLD_BRANCH)), bridge.NATIVE_PINS["branch"])
        self.assertEqual(_sha(_reconstruct(VAE)), "b890a0e9a5558dbdaa8d3cc37ae2a6d4e4dc22305509b017c57043c20625eaf9")
        pipeline_pin = _sha(_reconstruct(PIPELINE))
        self.assertEqual(pipeline_pin, "99262a6f10e614182fc8af18c46cfe7634add07dd9fba69c633a9b2d6b4aa435")
        self.assertNotEqual(pipeline_pin, bridge.NATIVE_PINS["pipeline_audit_only"])

    def test_archived_streaming_and_vendor_route_differ_at_decoder_inputs(self):
        # In the archived pipeline the two unpacked values go straight to the
        # decoders; the Half-to-FP32 widening isn't hidden in a call argument.
        # This is intentionally not a claim about the unavailable final file.
        cls = next(node for node in ast.parse(_reconstruct(PIPELINE)).body
                   if isinstance(node, ast.ClassDef) and node.name == "MiniMaxH3Pipeline")
        decode = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "decode_to_mp4")
        calls = [n for n in ast.walk(decode) if isinstance(n, ast.Call)]
        for name, args in (("self.audio_vae.decode_latent", ["audio_latent"]),
                           ("decode_chunks_to_mp4", ["self.video_vae", "video_latent"])):
            selected = [n for n in calls if ast.unparse(n.func) == name]
            self.assertEqual([[ast.unparse(x) for x in n.args] for n in selected], [args])
        self.assertFalse(any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                             and n.id in ("audio_latent", "video_latent") for n in ast.walk(decode)))
        vendor = ast.parse(_read_source(VENDOR))
        for call, arg in (("video_vae.decode", "zv.float()"), ("audio_vae.decode", "za.float()")):
            self.assertEqual([[ast.unparse(x) for x in n.args] for n in ast.walk(vendor)
                              if isinstance(n, ast.Call) and ast.unparse(n.func) == call], [[arg]])

    def test_source_and_reconstructed_digests_are_both_required(self):
        with patch.dict(SOURCE_PINS, {ARCHIVE_DIFF: "0" * 64}):
            with self.assertRaisesRegex(ValueError, "source drift"):
                _reconstruct(OLD_BRANCH)
        with patch.dict(ARCHIVED_OUTPUTS, {OLD_BRANCH: ("denoise_loop.py", "0" * 64)}):
            with self.assertRaisesRegex(ValueError, "reconstructed Larry source differs"):
                _reconstruct(OLD_BRANCH)


class DrawTrace(runtime.SeededTorchOps):
    def __init__(self):
        super().__init__()
        self.draws = []
        self.generators = []

    def generator(self, seed, device=None):
        g = super().generator(seed, device)
        self.generators.append(g)
        return g

    def randn(self, shape, generator, *, dtype, device):
        self.draws.append((tuple(shape), generator.initial_seed(), dtype, str(device)))
        return super().randn(shape, generator, dtype=dtype, device=device)


@unittest.skipIf(torch is None, "CPU Torch and NumPy required")
class PackedCPUTrajectory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ns = dict(torch=torch, np=np, Sequence=Sequence, Literal=Literal, dataclass=dataclass)
        types = _definitions(LAYOUT, "VideoTokenSpan VideoTokenLayout", ns)
        cls.native = _definitions(OLD_BRANCH, "MiniMaxH3DenoiseBranch MINIMAX_H3_VIDEO_ROW_WIDTH MINIMAX_H3_AUDIO_ROW_WIDTH",
                                  ns | {"VideoTokenSpan": types.VideoTokenSpan, "VideoTokenLayout": types.VideoTokenLayout},
                                  methods={"MiniMaxH3DenoiseBranch": "__init__ forward_kwargs fill_timesteps"},
                                  data=_reconstruct(OLD_BRANCH))
        cls.packer = _definitions(PACKER,
            """minimax_h3_packed_sequence _resolve_padded_seq_len _keyframe_cond_frame_indices _resolve_keyframe_frame_indices
            _axis_from_sqrt_area _video_t_grid _temporal_position_span MINIMAX_H3_FL2VA_KEYFRAME_SIGNATURES
            MINIMAX_H3_TEXT_ID MINIMAX_H3_IMGVID_COND_ID MINIMAX_H3_AUDIO_FIRST_ID MINIMAX_H3_AUDIO_ID
            MINIMAX_H3_VIDEO_FIRST_ID MINIMAX_H3_VIDEO_ID MINIMAX_H3_VIDEO_LAST_ID MINIMAX_H3_PAD_ID
            MINIMAX_H3_SEQ_ALIGN _FRAME_RESCALE _FRAME_PER_TOKEN _T_GROUP _PATCH_H _PATCH_W _INTERP""",
            ns | {"OmniClientError": ValueError})
        tokens = _definitions(PACKED_TOKENS, "_int_tuple _rank minimax_h3_unpatchify_video_tokens minimax_h3_unpack_audio_tokens", ns)
        cls.archive = _definitions(PIPELINE, "MiniMaxH3Pipeline", ns | {
            "minimax_h3_unpatchify_video_tokens": tokens.minimax_h3_unpatchify_video_tokens,
            "minimax_h3_unpack_audio_tokens": tokens.minimax_h3_unpack_audio_tokens,
        }, methods={"MiniMaxH3Pipeline": "_unpack_denoised_rows"}, data=_reconstruct(PIPELINE))
        cls.vae = _definitions(VAE, "MiniMaxH3VideoVAE MiniMaxH3AudioVAE", ns,
            methods={"MiniMaxH3VideoVAE": "_denormalize_latent", "MiniMaxH3AudioVAE": "decode_latent"}, data=_reconstruct(VAE))
        cls.dac = _definitions(DAC, "DacAudioVAE", ns, methods={"DacAudioVAE": "decode"})
        cls.comfy = _definitions(COMFY, "patchify_video unpatchify_video pack_audio unpack_audio", ns)
        vendor_data = _read_source(VENDOR)
        cls.vendor = _definitions(VENDOR, "SHIFT_VIDEO SHIFT_AUDIO shift_sigma time_shift_sigma time_shift_slope timesteps audio_sigma audio_slope sample timestep_rows",
                                  ns, data=vendor_data)
        vendor_tree = ast.parse(vendor_data, filename=VENDOR)
        vendor_forward = next(n for n in vendor_tree.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
        cls.vendor_return = compile(ast.Expression(vendor_forward.body[-1].value), VENDOR, "eval")
        vendor_main = next(n for n in vendor_tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        # Only the pinned frame alignment and shape calculation, never the
        # vendor entrypoint, asset loading, CUDA RNG, or decoder code.
        first = next(i for i, n in enumerate(vendor_main.body) if _assignment(n) == "frames")
        stop = next(i for i, n in enumerate(vendor_main.body) if _assignment(n) == "ts")
        cls.vendor_geometry = compile(ast.Module(body=vendor_main.body[first:stop], type_ignores=[]), VENDOR, "exec")

    def assert_bits(self, actual, expected):
        self.assertEqual((actual.device.type, expected.device.type), ("cpu", "cpu"))
        self.assertEqual((actual.shape, actual.dtype), (expected.shape, expected.dtype))
        self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))

    def make_branch(self, f, h, w, a, ntext):
        packed = self.packer.minimax_h3_packed_sequence(text_len=ntext, latent_t=f, latent_h=h, latent_w=w,
                                                       audio_t=a, include_keyframe_cond=False)
        prompt = torch.arange(ntext * 5120, dtype=torch.float32, device="cpu").remainder(13).reshape(ntext, 5120).half()
        branch = self.native.MiniMaxH3DenoiseBranch(packed=packed, text_embeddings=prompt,
                                                    token_tags=packed["token_tags"], device=torch.device("cpu"))
        return packed, branch

    def test_unstaged_real_branch_reproduces_the_indexed_write_error_in_both_modalities(self):
        with torch.device("cpu"), torch.inference_mode():
            _, b = self.make_branch(7, 4, 6, 3, 5)
            v = torch.zeros((42, 96), dtype=torch.float16)
            a = torch.zeros((6, 32), dtype=torch.float16)
            times = dict(t_video=0., t_audio=0., imgvid_cond_timestep=.999, audio_ref_cond_timestep=1.)
            for inputs in ((v, a.float()), (v.float(), a)):
                with self.subTest(dtypes=tuple(x.dtype for x in inputs)):
                    with self.assertRaisesRegex(RuntimeError, "source and destination dtypes match"):
                        b.forward_kwargs(video_rows=inputs[0], audio_rows=inputs[1], **times)
            self.assertEqual(int(b.x_base.count_nonzero() + b.audio_x_base.count_nonzero()), 0)

    def run_trajectory(self, *, f, h, w, a, ntext, dtype):
        ops = DrawTrace()
        packed, branch = self.make_branch(f, h, w, a, ntext)
        arms, layout, _ = lifecycle.arms_from_native_branch(branch, seed=SEED, ops=ops,
                                                            padding_evidence="source-pinned synthetic CPU suffix only")
        request = arms.request if dtype == torch.float16 else replace(arms.request, precision="bf16-reference")
        self.assertEqual((request.evaluations, request.video_shift, request.audio_shift), (6, 12., 3.))
        v_shape, a_shape = (1, 24, f, h, w), (1, 32, 2, a)
        v_count, a_count = f * (h // 2) * (w // 2), 2 * a
        video_start = ntext + a_count
        used = video_start + v_count
        physical = (used + 63) // 64 * 64
        self.assertEqual((layout.used_len, layout.seq_len), (used, physical))
        self.assertEqual(layout.text_positions, tuple(range(ntext)))
        self.assertEqual(layout.audio_positions, tuple(range(ntext, video_start)))
        self.assertEqual(layout.video_positions, tuple(range(video_start, used)))
        self.assertEqual(layout.token_tags, (1,) * ntext + (2,) * a_count + (0,) * v_count + (-1,) * (physical - used))
        self.assertEqual((layout.video_anchors, layout.audio_anchors), ((), ()))
        self.assertEqual(packed["document_id"].tolist(), [0] * used + [1] * (physical - used))
        self.assertEqual(packed["img_position_ids"].dtype, torch.float64)
        self.assertEqual(int(packed["img_position_ids"][used:].view(torch.int64).count_nonzero()), 0)

        video_rows, audio_rows, noise = runtime.seeded_noise(request, ops=ops, video_latent_shape=v_shape,
                audio_latent_shape=a_shape, rng_device=torch.device("cpu"), provenance="CPU synthetic input; not device RNG parity")
        v0 = torch.randn(v_shape, dtype=dtype, generator=torch.Generator(device="cpu").manual_seed(SEED), device="cpu")
        a0 = torch.randn(a_shape, dtype=dtype, generator=torch.Generator(device="cpu").manual_seed(SEED + 1), device="cpu")
        self.assert_bits(video_rows, self.comfy.patchify_video(v0))
        self.assert_bits(audio_rows, self.comfy.pack_audio(a0))
        self.assertIsNot(ops.generators[0], ops.generators[1])
        initial_digests = ops.digest(video_rows), ops.digest(audio_rows)
        offsets_v = (torch.arange(v0.numel(), dtype=torch.int32).remainder(17).reshape(v_shape) - 6).float() * .0171
        offsets_a = (torch.arange(a0.numel(), dtype=torch.int32).remainder(11).reshape(a_shape) - 5).float() * .0239

        def raw(video, audio, sigma):
            return (video.float() * .137 + offsets_v + .0357 * sigma,
                    audio.float() * .213 + offsets_a - .0531 * sigma)

        steps = []
        model_clocks = SimpleNamespace(sigma_shift_video=12., sigma_shift_audio=3.)

        def released_velocity(v, a, sigma):
            self.assertEqual((v.dtype, a.dtype), (dtype, dtype))
            steps.append((v, a, sigma))
            rv, ra = raw(v, a, sigma)
            return eval(self.vendor_return, {"video_out": rv, "audio_out": ra, "video_x": v, "audio_x": a,
                                             "slope_a": self.vendor.audio_slope(sigma)})

        video_sigmas = self.vendor.timesteps(6)
        audio_sigmas = [self.vendor.audio_sigma(sigma) for sigma in video_sigmas]
        expected_v, expected_a = self.vendor.sample(released_velocity, v0, a0, video_sigmas)
        observed = []

        def model(**kw):
            index = len(observed)
            state_v, state_a, sigma = steps[index]
            v = self.comfy.patchify_video(state_v.float())
            au = self.comfy.pack_audio(state_a.float())
            expected_x = torch.zeros((1, physical, 96), dtype=torch.float32)
            expected_ax = torch.zeros((1, physical, 32), dtype=torch.float32)
            expected_x[0, video_start:used] = v
            expected_ax[0, ntext:video_start] = au
            self.assert_bits(kw["x"], expected_x)
            self.assert_bits(kw["audio_x"], expected_ax)
            self.assert_bits(kw["img_position_ids"], packed["img_position_ids"][None])
            self.assertEqual(kw["packed_seq_params"]["cu_seqlens_q"].tolist(), [0, used, physical])
            self.assertEqual(kw["packed_seq_params"]["max_seqlen_q"], used)
            self.assertEqual(kw["packed_seq_params"]["num_requests"], 1)
            self.assertEqual(kw["packed_seq_params"]["vsa_prefix_segments"], (ntext, a_count))
            self.assertEqual(kw["img_pos_for_infer_output_info"]["position_ids"].tolist(), list(range(video_start, used)))
            self.assertEqual(kw["token_tags"].tolist(), list(layout.token_tags))
            self.assertFalse(kw["skip_mask_out_condition"])
            self.assertNotIn("pdd_step", kw)
            self.assertTrue(kw["update_mask"].all())
            self.assert_bits(kw["prompt_embeds"], branch.text_embeddings_dev)
            clocks, unique, _ = self.vendor.timestep_rows(model_clocks, sigma)
            diffused_times = torch.full((physical,), clocks["video"], dtype=torch.float32)
            diffused_times[ntext:video_start] = clocks["audio"]
            self.assert_bits(kw["unique_timesteps"], torch.tensor(unique, dtype=torch.float32))
            self.assert_bits(kw["unique_timesteps"][kw["inverse_indices"]], diffused_times)
            vv, aa = raw(self.comfy.unpatchify_video(kw["x"][0, video_start:used], f, h // 2, w // 2),
                         self.comfy.unpack_audio(kw["audio_x"][0, ntext:video_start]), sigma)
            observed.append(index)
            return self.comfy.patchify_video(vv), self.comfy.pack_audio(aa)

        progress = []
        # This is a peerless toy predictor. Never fake a live installation or
        # change the binding/pin gate to admit this CPU path.
        call = bridge.NativeBranchCall(model, branch, layout, ops)
        v, au, receipt = bridge.denoise_request(call, request=request, layout=layout,
                initial_video_rows=video_rows, initial_audio_rows=audio_rows, noise_receipt=noise,
                ops=ops, progress=lambda *item: progress.append(item))
        self.assertEqual(observed, list(range(6)))
        self.assertEqual(progress, [(i, step[2], 6) for i, step in enumerate(steps)] + [(None, None, None)])
        self.assertEqual(ops.draws, [(v_shape, SEED, dtype, "cpu"), (a_shape, SEED + 1, dtype, "cpu")])
        self.assertEqual(initial_digests, (ops.digest(video_rows), ops.digest(audio_rows)))
        self.assertEqual(int(branch.x_base.count_nonzero() + branch.audio_x_base.count_nonzero()), 0)
        self.assertFalse(receipt["native_model_bound"])
        self.assertFalse(receipt["full_pipeline_or_video_verified"])
        self.assertFalse(receipt["cuda_bf16_rng_identity_claimed"])
        self.assertEqual((receipt["evaluations"], receipt["video_seed"], receipt["audio_seed"]), (6, SEED, SEED + 1))
        self.assertEqual((receipt["video_sigmas"], receipt["audio_sigmas"]), (video_sigmas, audio_sigmas))
        self.assertTrue(receipt["output_cast_before_sign_slope"])
        self.assertTrue(receipt["audio_slope_multiply_divide_preserved"])
        self.assertFalse(receipt["native_x0_scheduler_used"])
        with self.assertRaisesRegex(runtime.LarryRuntimeError, "without a bound native model"):
            runtime.RESPONSE.validate(receipt)

        self.assert_bits(v, self.comfy.patchify_video(expected_v))
        self.assert_bits(au, self.comfy.pack_audio(expected_a))
        unpack = self.archive.MiniMaxH3Pipeline()._unpack_denoised_rows
        zv, za = unpack(branch, v, au, latent_t=f, latent_h=h, latent_w=w, audio_t=a)
        self.assert_bits(zv, expected_v)
        self.assert_bits(za, expected_a[0].permute(1, 0, 2))
        self.assertTrue(torch.isfinite(zv).all() and torch.isfinite(za).all())
        self.assertEqual((tuple(zv.shape), tuple(za.shape)), (v_shape, (2, 32, a)))
        return SimpleNamespace(zv=zv, za=za, summary={
            "scope": "CPU synthetic, no model/TP/decoders", "dtype": str(dtype),
            "text_rows": ntext, "video_rows": v_count, "audio_rows": a_count,
            "used_rows": used, "padded_rows": physical, "evaluations": len(observed),
            "video_seed": SEED, "audio_seed": SEED + 1, "shifts": [12, 3],
            "draw_video_shape": list(v_shape), "draw_audio_shape": list(a_shape),
            "exact_staging_fp32_words": len(observed) * physical * (96 + 32),
            "exact_av_words": zv.numel() + za.numel(),
            "video_shape": list(zv.shape), "audio_shape": list(za.shape),
            "video_sha256": ops.digest(zv), "audio_sha256": ops.digest(za),
        })

    def run_geometry(self, *, width, height, seconds, frames, latent, extents):
        start = time.perf_counter()
        f, h, w, a = latent
        external_shapes = ([1, 24, f, h, w], [1, 32, 2, a])
        geometry = sampler.geometry(width, height, frames)
        self.assertEqual((geometry["video"], geometry["audio"]), external_shapes)
        vendor_shapes = {"args": SimpleNamespace(width=width, height=height, frames=frames)}
        exec(self.vendor_geometry, vendor_shapes)
        self.assertEqual(vendor_shapes["frames"], frames)  # Already aligned; no rounding allowed here.
        self.assertEqual((list(vendor_shapes["v_shape"]), list(vendor_shapes["a_shape"])), external_shapes)
        with torch.device("cpu"), torch.inference_mode():
            result = self.run_trajectory(f=f, h=h, w=w, a=a, ntext=CANONICAL_TEXT_ROWS, dtype=torch.float16)
        self.assertEqual((result.summary["used_rows"], result.summary["padded_rows"]), extents)
        summary = {**result.summary, "size": f"{width}x{height}", "seconds": seconds, "frames": frames,
                   "cpu_elapsed_s": round(time.perf_counter() - start, 3)}
        print("LARRY_CPU_HANDOFF " + json.dumps(summary, sort_keys=True), flush=True)

    def test_six_exact_steps_and_archived_vae_input_shapes_half_and_bf16(self):
        with torch.device("cpu"), torch.inference_mode():
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(dtype=dtype):
                    self.run_trajectory(f=7, h=4, w=6, a=3, ntext=5, dtype=dtype)

    def test_historical_864x480_124f_geometry_one_cpu_trajectory(self):
        self.run_geometry(width=864, height=480, seconds=5, frames=124,
                          latent=(37, 30, 54, 207), extents=(15448, 15488))

    def test_canonical_832x480_124f_geometry(self):
        self.run_geometry(width=832, height=480, seconds=5, frames=124,
                          latent=(37, 30, 52, 207), extents=(14893, 14912))

    def test_canonical_832x480_243f_geometry(self):
        self.run_geometry(width=832, height=480, seconds=10, frames=243,
                          latent=(72, 30, 52, 405), extents=(28939, 28992))

    def test_canonical_1344x768_124f_geometry(self):
        self.run_geometry(width=1344, height=768, seconds=5, frames=124,
                          latent=(37, 48, 84, 207), extents=(37759, 37760))

    def test_canonical_1344x768_243f_geometry(self):
        self.run_geometry(width=1344, height=768, seconds=10, frames=243,
                          latent=(72, 48, 84, 405), extents=(73435, 73472))

    def test_archived_normalization_exposes_terminal_half_boundary_not_device_failure(self):
        # Larry's vendor casts both latents to float before decoding. The
        # archived native unpack preserves Half; archived normalization makes
        # constants in the input dtype. Compare before any real decoder.
        with torch.device("cpu"), torch.inference_mode():
            result = self.run_trajectory(f=7, h=4, w=6, a=3, ntext=5, dtype=torch.float16)
            info = {}
            for role, latent, channels in (("video", result.zv, 24), ("audio", result.za, 32)):
                config = {"latent_channels": channels, "latents_mean": [.1137 + i / 257 for i in range(channels)],
                          "latents_std": [.7323 + i / 121 for i in range(channels)]}
                if role == "video":
                    dec = self.vae.MiniMaxH3VideoVAE()
                    dec.config_dict = config
                    normalize = dec._denormalize_latent
                else:
                    # Boundary-only tripwire; no audio decoder is run.
                    seen = []
                    dec = self.vae.MiniMaxH3AudioVAE()
                    dec.config_dict = config
                    def capture(z):
                        seen.append(z)
                        return torch.empty((2, 1, 0), dtype=torch.float32)
                    dec.remote = SimpleNamespace(decode=capture)
                    def normalize(z):
                        dec.decode_latent(z)
                        return seen.pop()
                via_half = normalize(latent)
                via_float = normalize(latent.float())
                self.assertEqual((via_half.dtype, via_float.dtype), (torch.float16, torch.float32))
                self.assert_bits(latent.float().half(), latent)
                changed = int((via_half.float().view(torch.int32) != via_float.view(torch.int32)).sum())
                self.assertGreater(changed, 0)
                info[role] = {"changed_fp32_words_after_widening_normalized_half": changed, "words": latent.numel(),
                              "max_abs": float((via_half.float() - via_float).abs().max())}
            print("LARRY_CPU_ARCHIVED_VAE_BOUNDARY " + json.dumps(info, sort_keys=True), flush=True)

    def test_archived_dac_reaches_fp32_projection_only_after_exact_widening(self):
        # The archived DAC starts with dec_in_proj. Use that dispatch and a
        # deterministic tiny CPU Conv1d, not the checkpoint or its decoder.
        with torch.device("cpu"), torch.inference_mode(), torch.autocast("cpu", enabled=False):
            result = self.run_trajectory(f=7, h=4, w=6, a=3, ntext=5, dtype=torch.float16)
            latent = result.za
            weight = torch.arange(64, dtype=torch.float32).reshape(2, 32, 1).remainder(9) * .0021
            bias = torch.tensor([.0123, -.0987], dtype=torch.float32)
            calls, decoder_inputs = [], []

            def project(z):
                calls.append(z)
                return torch.nn.functional.conv1d(z, weight, bias)

            def stop_after_projection(z):
                decoder_inputs.append(z)
                return z[:, :1]  # placeholder, not waveform decoding

            dac = self.dac.DacAudioVAE()
            dac.dec_in_proj, dac.decoder = project, stop_after_projection
            vae = self.vae.MiniMaxH3AudioVAE()
            vae.remote = dac
            vae.config_dict = {"latent_channels": 32, "latents_mean": [.1137] * 32,
                               "latents_std": [.7323] * 32}
            with self.assertRaisesRegex(RuntimeError, r"[Ii]nput type.*bias type.*should be the same"):
                vae.decode_latent(latent)
            self.assertEqual([x.dtype for x in calls], [torch.float16])
            self.assertEqual(decoder_inputs, [])

            # Same terminal state values, widened BEFORE native normalization;
            # this mirrors the published dtype boundary, not decoder equivalence.
            promoted = latent.float()
            self.assert_bits(promoted.half(), latent)
            result_boundary = vae.decode_latent(promoted)
            expected_norm = latent.float() * torch.tensor(.7323, dtype=torch.float32) + torch.tensor(.1137, dtype=torch.float32)
            self.assertEqual([x.dtype for x in calls], [torch.float16, torch.float32])
            self.assert_bits(calls[1], expected_norm)
            projection = torch.nn.functional.conv1d(expected_norm, weight, bias)
            self.assertEqual(len(decoder_inputs), 1)
            self.assert_bits(decoder_inputs[0], projection)
            self.assert_bits(result_boundary, projection[:, :1].permute(1, 0, 2))


if __name__ == "__main__":
    unittest.main()
