"""R322 portable native/raw-logit to pinned Larry sampler boundary tests.

Run with a Python containing NumPy for arithmetic cases. No native model,
weights, remote call, tensor download or NPU launch is performed by these tests.
"""
from __future__ import annotations
import ast
from dataclasses import replace
import hashlib
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import larry_native_denoise as bridge
from community_contract import LARRY
try:
    import numpy as np
    import numpy.testing
except ImportError:
    np = None


class NumpyOps:
    def clone(self, x): return x.copy()
    def permute(self, x, axes): return x.transpose(axes)
    def select(self, x, rows): return x[list(rows)].copy()
    def put(self, dst, rows, src): dst[list(rows)] = src.astype(dst.dtype)
    def cast_like(self, x, like): return x.astype(like.dtype)
    def dtype(self, x): return str(x.dtype)
    def device(self, x): return "cpu-test"
    def digest(self, x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    def sequence(self, x): return tuple(np.asarray(x).reshape(-1).tolist())
    def current_device_check(self, x): pass


def request(**kwargs):
    return replace(bridge.Request(LARRY.alias, "t2va", 121, "fp16-candidate", acknowledge_fp16_candidate=True), **kwargs)


def layout(**kwargs):
    return replace(bridge.Layout(7, 7, (0, 1), (4, 5, 6), (2, 3), (True,) * 3, (True,) * 2,
                                 (1, 1, 2, 2, 0, 0, 0)), **kwargs)


def vendor_functions():
    """Execute only exact arithmetic functions and return from vendor source."""
    text = (HERE / "sources/larry_generate.py").read_text()
    if hashlib.sha256(text.encode()).hexdigest() != bridge.VENDOR_SHA:
        raise ValueError("Vendor source SHA changed")
    tree = ast.parse(text)
    wanted = {"sample", "shift_sigma", "time_shift_sigma", "time_shift_slope", "timesteps",
              "audio_sigma", "audio_slope", "timestep_rows"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    for n in nodes: n.decorator_list = []
    scope = {"SHIFT_VIDEO": 12., "SHIFT_AUDIO": 3.}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "<exact pinned Larry sampler>", "exec"), scope)
    # Pin/evaluate the exact final forward cast/sign/slope return expression,
    # rather than using the bridge's own adapter as its oracle.
    forward = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    final_return = forward.body[-1]
    assert isinstance(final_return, ast.Return)
    expression = compile(ast.Expression(body=final_return.value), "<pinned vendor velocity return>", "eval")
    def velocities(video, audio, v_like, a_like, sigma):
        class Tensor:
            def __init__(self, x): self.x, self.dtype = x, x.dtype
            def to(self, dtype): return self.x.astype(dtype)
        return eval(expression, {"video_out": Tensor(video), "audio_out": Tensor(audio),
                                 "video_x": Tensor(v_like), "audio_x": Tensor(a_like),
                                 "slope_a": scope["audio_slope"](sigma)})
    scope["velocities"] = velocities
    return scope


class Guards(unittest.TestCase):
    def test_exact_step_count_schedule_and_explicit_lane(self):
        r = request(); r.validate()
        self.assertEqual(len(bridge.VIDEO_SIGMAS), 7)
        self.assertEqual(bridge.VIDEO_SIGMAS[0], 1.)
        self.assertEqual(bridge.VIDEO_SIGMAS[-1], 0.)
        v = vendor_functions()
        self.assertEqual(list(bridge.VIDEO_SIGMAS), v["timesteps"](6))
        self.assertEqual(list(bridge.AUDIO_SIGMAS), [v["audio_sigma"](s) for s in bridge.VIDEO_SIGMAS])
        for changed in (replace(r, evaluations=4), replace(r, video_shift=6), replace(r, audio_shift=12),
                        replace(r, scheduler="native-x0"), replace(r, cfg_scale=7),
                        replace(r, alias="minimax-h3"), replace(r, acknowledge_fp16_candidate=False)):
            with self.assertRaises(ValueError): changed.validate()

    def test_rejects_ambiguous_padding_anchors_and_tags(self):
        r = request()
        for changed in (layout(seq_len=8, token_tags=(1, 1, 2, 2, 0, 0, 0, -1)),
                        layout(video_positions=(3, 5, 6)), layout(video_update=(False, True, True)),
                        layout(token_tags=(1, 1, 2, 2, 1, 0, 0)), layout(audio_update=(False, False)),
                        layout(video_update=(1, True, True))):
            with self.assertRaises(ValueError): changed.validate(r)
        with self.assertRaises(ValueError): request(task="fl2va").validate()
        with self.assertRaises(ValueError): request(task="ref2va").validate()
        good_pad = layout(seq_len=8, token_tags=(1, 1, 2, 2, 0, 0, 0, -1))
        good_pad.validate(request(padding_evidence="independent attention isolation audit"))

    def test_missing_restored_or_partial_bypass_is_not_baseline_fallback(self):
        with self.assertRaises(ValueError):
            bridge.validate_active_bypass(object(), None, request())
        installation = SimpleNamespace(restored=False, receipt={"alias": LARRY.alias,
            "artifact_sha256": LARRY.sha256, "projection_count": 259, "precision": "fp16-candidate"},
            bindings=[], caches=[])
        with self.assertRaises(ValueError):
            bridge.validate_active_bypass(object(), installation, request())
        installation.restored = True
        with self.assertRaises(ValueError):
            bridge.validate_active_bypass(object(), installation, request())

    def test_exact_259_hook_model_identity_and_cache_guard(self):
        names = [name[:-len(".weight")] for name in bridge.adapter_pairs()]
        modules, bindings = {}, []
        for name in names:
            module = SimpleNamespace()
            binding = SimpleNamespace(plan=SimpleNamespace(module=name), module=module, replacement=lambda x: x)
            module.forward, module._larry_v4_bypass = binding.replacement, binding
            modules[name] = module; bindings.append(binding)
        model = SimpleNamespace(get_submodule=lambda name: modules[name])
        owner = SimpleNamespace(_adaln_cache=None)
        installation = SimpleNamespace(restored=False, receipt={"alias": LARRY.alias,
            "artifact_sha256": LARRY.sha256, "projection_count": 259, "precision": "fp16-candidate"},
            bindings=bindings, caches=[(owner, "_adaln_cache", object())])
        bridge.validate_active_bypass(model, installation, request())
        owner._adaln_cache = object()
        with self.assertRaises(ValueError): bridge.validate_active_bypass(model, installation, request())
        owner._adaln_cache = None
        bindings[0].module.forward = lambda x: x
        with self.assertRaises(ValueError): bridge.validate_active_bypass(model, installation, request())

    def test_only_named_source_files_have_read_only_pins(self):
        self.assertEqual(len(bridge.NATIVE_PINS["transformer"]), 64)
        self.assertEqual(len(bridge.NATIVE_PINS["branch"]), 64)
        source = (HERE / "larry_native_denoise.py").read_text()
        self.assertNotIn("urlopen", source)
        self.assertNotIn("subprocess", source)
        self.assertNotIn("minimax_h3_euler_eta0_step(", source)
        self.assertNotIn("load_minimax_h3_native_lora(", source)


@unittest.skipIf(np is None, "NumPy required: bundled Python or staging host")
class Numeric(unittest.TestCase):
    def setUp(self):
        self.ops = NumpyOps()
        self.v = vendor_functions()
        rng = np.random.default_rng(121)
        self.video = (rng.standard_normal((3, 96)) / 2).astype(np.float16)
        self.audio = (rng.standard_normal((2, 32)) / 2).astype(np.float16)
    def noise(self, video=None, audio=None, **kwargs):
        v = self.video if video is None else video
        a = self.audio if audio is None else audio
        return replace(bridge.NoiseReceipt("external-identical-values", 121, 122, "externally supplied", self.ops.digest(v), self.ops.digest(a),
                                           "synthetic exact same latent values; no CUDA/NPU RNG parity assertion"), **kwargs)
    def raw(self, v, a, sigma):
        # Fresh FP32 heads with non-half-exact output to exercise BEFORE-slope cast.
        rv = (v.astype(np.float32) * np.float32(.17) + np.float32(sigma * .11) + np.float32(.002345)).astype(np.float32)
        ra = (a.astype(np.float32) * np.float32(.23) + np.float32(sigma * .071) - np.float32(.001234)).astype(np.float32)
        return rv, ra
    def call(self):
        saved = []
        def fn(frame):
            saved.append(frame)
            v, a = self.raw(frame.video_rows, frame.audio_rows, frame.sigma_video)
            return bridge.NativeLogits(v, a, frame.sigma_video, bridge.RAW_CONTRACT)
        fn.contract = bridge.RAW_CONTRACT
        fn.frames = saved
        return fn

    def test_sign_slope_and_cast_exact_vendor_return(self):
        raw_v, raw_a = self.raw(self.video, self.audio, bridge.VIDEO_SIGMAS[3])
        for sigma in bridge.VIDEO_SIGMAS[:-1]:
            expected = self.v["velocities"](raw_v, raw_a, self.video, self.audio, sigma)
            got = bridge.vendor_velocities(bridge.NativeLogits(raw_v, raw_a, sigma, bridge.RAW_CONTRACT),
                                           self.video, self.audio, sigma_video=sigma, ops=self.ops)
            for a, b in zip(got, expected):
                np.testing.assert_array_equal(a.view(np.uint16), b.view(np.uint16))
        with self.assertRaises(ValueError):
            bridge.vendor_velocities((raw_v, raw_a), self.video, self.audio, sigma_video=1., ops=self.ops)
        for tag, sigma in (("velocity", 1.), (bridge.RAW_CONTRACT, .5)):
            with self.assertRaises(ValueError):
                bridge.vendor_velocities(bridge.NativeLogits(raw_v, raw_a, sigma, tag), self.video, self.audio, sigma_video=1., ops=self.ops)

    def test_six_native_calls_bitwise_match_vendor_full_trajectory(self):
        expected_steps = []
        def vendor_vfn(v, a, sigma):
            rv, ra = self.raw(v, a, sigma)
            expected_steps.append((v.copy(), a.copy()))
            return self.v["velocities"](rv, ra, v, a, sigma)
        expected_v, expected_a = self.v["sample"](vendor_vfn, self.video.copy(), self.audio.copy(), self.v["timesteps"](6))
        fn, progress = self.call(), []
        out_v, out_a, receipt = bridge.denoise_request(fn, request=request(), layout=layout(),
            initial_video_rows=self.video, initial_audio_rows=self.audio, noise_receipt=self.noise(),
            ops=self.ops, progress=lambda *values: progress.append(values))
        np.testing.assert_array_equal(out_v.view(np.uint16), expected_v.view(np.uint16))
        np.testing.assert_array_equal(out_a.view(np.uint16), expected_a.view(np.uint16))
        self.assertEqual(len(fn.frames), 6)
        self.assertEqual(progress[-1], (None, None, None))
        for frame, (v, a) in zip(fn.frames, expected_steps):
            np.testing.assert_array_equal(frame.video_rows, v)
            np.testing.assert_array_equal(frame.audio_rows, a)
        self.assertEqual(receipt["evaluations"], 6)
        self.assertTrue(receipt["audio_slope_multiply_divide_preserved"])
        self.assertFalse(receipt["full_pipeline_or_video_verified"])
        self.assertFalse(receipt["cuda_bf16_rng_identity_claimed"])
        self.assertFalse(receipt["native_model_bound"])

    def test_slope_cancellation_is_not_silently_assumed(self):
        r_v, r_a = self.raw(self.video, self.audio, bridge.VIDEO_SIGMAS[3])
        sv = bridge.VIDEO_SIGMAS[3]; sn = bridge.VIDEO_SIGMAS[4]
        ov, oa = self.v["velocities"](r_v, r_a, self.video, self.audio, sv)
        sl = self.v["audio_slope"](sv)
        da = self.v["audio_sigma"](sn) - self.v["audio_sigma"](sv)
        exact = self.audio + da * (oa / sl)
        simplified = self.audio + (-da) * r_a.astype(np.float16)
        self.assertGreater(int(np.count_nonzero(exact.view(np.uint16) != simplified.view(np.uint16))), 0)
        # Missing raw-positive sign moves state in the opposite direction.
        wrong = self.video + (sn - sv) * r_v.astype(np.float16)
        correct = self.video + (sn - sv) * ov
        self.assertGreater(int(np.count_nonzero(wrong.view(np.uint16) != correct.view(np.uint16))), 0)

    def test_noise_provenance_and_native_fp32_state_rejected(self):
        for bad in (self.noise(audio_seed=121), self.noise(mode="native-same-seed"), self.noise(video_rows_sha256="0" * 64),
                    self.noise(provenance="")):
            with self.assertRaises(ValueError):
                bridge.denoise_request(self.call(), request=request(), layout=layout(),
                    initial_video_rows=self.video, initial_audio_rows=self.audio, noise_receipt=bad, ops=self.ops)
        with self.assertRaises(ValueError):
            bridge.denoise_request(self.call(), request=request(), layout=layout(),
                initial_video_rows=self.video.astype(np.float32), initial_audio_rows=self.audio.astype(np.float32),
                noise_receipt=self.noise(), ops=self.ops)

    def test_external_anchors_bitwise_preserved_and_flagged_extension(self):
        l = layout(video_update=(False, True, True))
        r = request(task="fl2va", anchor_evidence="native noised first-frame anchor independently verified")
        old_v, old_a = self.video.copy(), self.audio.copy()
        noise = self.noise(video=self.video[1:])
        fn = self.call()
        out_v, out_a, receipt = bridge.denoise_request(fn, request=r, layout=l,
            initial_video_rows=self.video, initial_audio_rows=self.audio, noise_receipt=noise, ops=self.ops)
        np.testing.assert_array_equal(out_v[:1].view(np.uint16), old_v[:1].view(np.uint16))
        np.testing.assert_array_equal(self.video, old_v)
        np.testing.assert_array_equal(self.audio, old_a)
        for frame in fn.frames:
            np.testing.assert_array_equal(frame.video_rows[:1], old_v[:1])
            self.assertEqual(frame.visual_anchor_t, max(frame.t_video, .999))
        self.assertTrue(receipt["anchors_bitwise_preserved"])
        self.assertFalse(receipt["standalone_t2va_boundary_scope"])
        self.assertTrue(receipt["conditional_extension_evidence"])

    def test_wrong_output_contract_and_cancellation_cleanup(self):
        fn = self.call()
        fn.contract = "already-negative-and-slope-scaled"
        with self.assertRaises(ValueError):
            bridge.denoise_request(fn, request=request(), layout=layout(), initial_video_rows=self.video,
                initial_audio_rows=self.audio, noise_receipt=self.noise(), ops=self.ops)
        fn = self.call(); fn.locked_audio = True
        with self.assertRaises(ValueError):
            bridge.denoise_request(fn, request=request(), layout=layout(), initial_video_rows=self.video,
                initial_audio_rows=self.audio, noise_receipt=self.noise(), ops=self.ops)
        progress = []
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            bridge.denoise_request(self.call(), request=request(), layout=layout(), initial_video_rows=self.video,
                initial_audio_rows=self.audio, noise_receipt=self.noise(), ops=self.ops,
                progress=lambda *x: progress.append(x), cancel=lambda: (_ for _ in ()).throw(RuntimeError("cancelled")))
        self.assertEqual(progress[-1], (None, None, None))

    def test_training_time_tags_match_source_then_fp32_native_storage(self):
        fn = self.call()
        bridge.denoise_request(fn, request=request(), layout=layout(), initial_video_rows=self.video,
            initial_audio_rows=self.audio, noise_receipt=self.noise(), ops=self.ops)
        for frame in fn.frames:
            seg, unique, _ = self.v["timestep_rows"](SimpleNamespace(sigma_shift_video=12., sigma_shift_audio=3.), frame.sigma_video)
            self.assertEqual((frame.t_video, frame.t_audio), (seg["video"], seg["audio"]))
            # Native branch stores float32 timesteps before unique; for this
            # pinned six-point set, no double-distinct rows collapse after cast.
            native_unique = np.unique(np.asarray([frame.t_video, frame.t_audio], dtype=np.float32))
            expected = np.asarray(unique, dtype=np.float32)
            np.testing.assert_array_equal(native_unique, expected)

    def test_noise_packing_matches_source_patchify_and_stereo_order(self):
        video = np.arange(1 * 24 * 2 * 4 * 6).reshape(1, 24, 2, 4, 6).astype(np.float16)
        audio = np.arange(1 * 32 * 2 * 3).reshape(1, 32, 2, 3).astype(np.float16)
        vr, ar, receipt = bridge.noise_from_latents(video, audio, request=request(),
            provenance="externally identical latent values", mode="external-identical-values", rng_device="cpu-test", ops=self.ops)
        # The pinned model.py patchify uses this exact einsum order.
        expected = np.einsum("nctrhpwq->nthwcrpq", video.reshape(1, 24, 2, 1, 2, 2, 3, 2)).reshape(-1, 96)
        expected_audio = audio[0].transpose(1, 2, 0).reshape(-1, 32)
        np.testing.assert_array_equal(vr.view(np.uint16), expected.view(np.uint16))
        np.testing.assert_array_equal(ar.view(np.uint16), expected_audio.view(np.uint16))
        self.assertEqual(receipt.video_rows_sha256, self.ops.digest(vr))
        self.assertEqual(receipt.audio_seed, 122)
        with self.assertRaises(ValueError):
            bridge.noise_from_latents(video[..., :3], audio, request=request(), provenance="test",
                                     mode="external-identical-values", rng_device="cpu-test", ops=self.ops)

    def test_native_float32_linspace_is_not_claimed_vendor_identity(self):
        base = np.linspace(1, 0, 7, dtype=np.float32)
        native = (np.float32(12) * base / (np.float32(1) + np.float32(11) * base)).astype(np.float32)
        self.assertTrue(any(float(a) != b for a, b in zip(native, bridge.VIDEO_SIGMAS)))

    def test_bound_callable_reuses_original_branch_kwargs_without_repacking(self):
        seen = []
        class Branch:
            def forward_kwargs(self, **kw): seen.append(kw); return {"same_packing_marker": 121, **kw}
        class Model:
            def __call__(self, **kw):
                self.kw = kw
                return np.ones((3, 96), dtype=np.float32), np.ones((2, 32), dtype=np.float32)
        m = Model(); b = Branch()
        b.img_pos, b.audio_pos = np.array((4, 5, 6)), np.array((2, 3))
        b.update_mask, b.audio_update_mask = np.ones(3, dtype=bool), np.ones(2, dtype=bool)
        b.token_tags_dev = np.array(layout().token_tags)
        b.x_base = np.zeros((1, 7, 96), dtype=np.float32)
        b.audio_x_base = np.zeros((1, 7, 32), dtype=np.float32)
        call = bridge.NativeBranchCall(m, b, layout(), self.ops)
        step = bridge.Step(0, 1., 1., 0., 0., .999, 1., self.video, self.audio)
        result = call(step)
        self.assertEqual(m.kw["same_packing_marker"], 121)
        for name, state in (("video_rows", self.video), ("audio_rows", self.audio)):
            self.assertEqual(state.dtype, np.float16)
            self.assertEqual(seen[0][name].dtype, np.float32)
            np.testing.assert_array_equal(seen[0][name].astype(np.float16).view(np.uint16), state.view(np.uint16))
        self.assertEqual(result.contract, bridge.RAW_CONTRACT)
        self.assertEqual(result.sigma_video, 1.)

    def test_native_staging_rejects_dtype_or_shape_drift_before_dispatch(self):
        b = SimpleNamespace(img_pos=np.array((4, 5, 6)), audio_pos=np.array((2, 3)),
            update_mask=np.ones(3, dtype=bool), audio_update_mask=np.ones(2, dtype=bool),
            token_tags_dev=np.array(layout().token_tags), x_base=np.zeros((1, 7, 96), dtype=np.float32),
            audio_x_base=np.zeros((1, 7, 32), dtype=np.float16), forward_kwargs=unittest.mock.Mock())
        m = unittest.mock.Mock()
        call = bridge.NativeBranchCall(m, b, layout(), self.ops)
        step = bridge.Step(0, 1., 1., 0., 0., .999, 1., self.video, self.audio)
        with self.assertRaisesRegex(ValueError, r"audio_x_base.*FP32"):
            call(step)
        b.audio_x_base = np.zeros((1, 7, 32), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, r"video.*row shape"):
            call(replace(step, video_rows=self.video[None]))
        with self.assertRaisesRegex(ValueError, r"video.*FP16 or BF16"):
            call(replace(step, video_rows=self.video.astype(np.float32)))
        b.x_base = np.zeros((1, 8, 96), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, r"x_base.*FP32"):
            call(step)
        m.assert_not_called()
        b.forward_kwargs.assert_not_called()


class TorchScatterRegression(unittest.TestCase):
    """CPU reproduction of the R324 indexed-write dtype contract, not a DiT run."""

    def test_native_scatter_uses_exact_widening_on_both_streams(self):
        try:
            import torch
        except ImportError:
            self.skipTest("CPU Torch required for native indexed-write regression")
        ops = bridge.TorchOps()
        b = SimpleNamespace(img_pos=torch.tensor([4, 5, 6]), audio_pos=torch.tensor([2, 3]),
            update_mask=torch.ones(3, dtype=torch.bool), audio_update_mask=torch.ones(2, dtype=torch.bool),
            token_tags_dev=torch.tensor(layout().token_tags), x_base=torch.zeros(1, 7, 96, dtype=torch.float32),
            audio_x_base=torch.zeros(1, 7, 32, dtype=torch.float32))

        def forward_kwargs(*, video_rows, audio_rows, **times):
            # Same advanced indexing as the native branch: unlike NumPy, Torch
            # requires the destination and source dtype to match here.
            x = b.x_base.clone()
            x[0][b.img_pos] = video_rows
            audio_x = b.audio_x_base.clone()
            audio_x[0][b.audio_pos] = audio_rows
            return dict(x=x, audio_x=audio_x, **times)

        b.forward_kwargs = forward_kwargs
        model = unittest.mock.Mock(side_effect=lambda x, audio_x, **_: (x[0][b.img_pos], audio_x[0][b.audio_pos]))
        call = bridge.NativeBranchCall(model, b, layout(), ops)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                info = torch.finfo(dtype)
                vals = torch.tensor([-0., info.max, -info.max, info.tiny, -info.tiny, info.tiny * info.eps, .103515625], dtype=dtype)
                video = vals.repeat(42)[:288].reshape(3, 96)
                audio = vals.flip(0).repeat(10)[:64].reshape(2, 32)
                old_video, old_audio = video.view(torch.int16).clone(), audio.view(torch.int16).clone()
                step = bridge.Step(0, 1., 1., 0., 0., .999, 1., video, audio)
                for video_arg, audio_arg in ((video, audio.float()), (video.float(), audio)):
                    with self.assertRaisesRegex(RuntimeError, "source and destination dtypes match"):
                        forward_kwargs(video_rows=video_arg, audio_rows=audio_arg)
                out = call(step)
                for new, state, old in ((out.video, video, old_video), (out.audio, audio, old_audio)):
                    self.assertEqual(new.dtype, torch.float32)
                    self.assertEqual(new.device, state.device)
                    self.assertTrue(torch.equal(new.to(dtype).view(torch.int16), old))
                    self.assertTrue(torch.equal(state.view(torch.int16), old))
                packed = model.call_args.kwargs
                self.assertEqual(packed["imgvid_cond_timestep"], step.visual_anchor_t)
                self.assertEqual(packed["audio_ref_cond_timestep"], step.audio_anchor_t)
                self.assertEqual(torch.count_nonzero(b.x_base).item(), 0)
                self.assertEqual(torch.count_nonzero(b.audio_x_base).item(), 0)
        b.x_base = torch.empty((1, 7, 96), dtype=torch.float32, device="meta")
        with self.assertRaisesRegex(ValueError, r"video.*same device"):
            call(step)
        self.assertEqual(model.call_count, 2)


if __name__ == "__main__":
    unittest.main()
