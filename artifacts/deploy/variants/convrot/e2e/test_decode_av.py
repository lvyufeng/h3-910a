"""Offline contracts; no target calls, real model payloads, or user media."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
from fractions import Fraction
import sys
import tempfile
from types import SimpleNamespace as N
import unittest
from unittest.mock import Mock, patch

E = Path(__file__).resolve().parent
ART = E.parents[3]
DIAG = ART / 'diagnostics'
ROLE_DOC = ART / 'deploy/variants/fastvideo/release_metadata/component-identities-323.json'
sys.path.insert(0, str(E))
import decode_av as d

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None


def yes():
    return True


def sample_receipt(request, video=None, audio=None):
    v = sha(b'v') if video is None else sha(video.numpy())
    a = sha(b'a') if audio is None else sha(audio.numpy())
    return dict(request_sha256=request, phase='complete_latents', mode='diagnostic_full', terminal_denoise=True,
                completed=True, nfe=50, updates=50, attempted_steps=50, schedule_intervals=50, planned_evaluations=50,
                requested_steps=50, next_sigma_video=0.0, next_sigma_audio=0.0, tables_sha256=sha(b'tables'),
                final_video_rows_sha256=v, final_audio_rows_sha256=a,
                steps=[dict(index=i, block_calls=50, fa_calls=50, video_target_sha256=v, audio_target_sha256=a)
                       for i in range(50)])


def sha(b):
    return hashlib.sha256(b).hexdigest()


def method_from(path, name, ns):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    out = {'__name__': '__fixture__', **ns}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), out)
    return out[name]


class ExactSource(unittest.TestCase):
    def test_wrapper_support_role_and_full_weight_pins(self):
        self.assertEqual(sha((DIAG / 'round124/NPU_vae_before124.py').read_bytes()), d.WRAPPER_SHA)
        receipt = json.loads((ART / 'deploy/fasth3/pdd_port_manifest.json').read_bytes())
        self.assertEqual(receipt['files']['vllm_omni/diffusion/models/minimax_h3/vae.py']['deployed_sha256'], d.C49_ENCODE_ONLY_SHA)
        for term in ('ops.vae', 'ops.vae.dispatch', 'vae_temporal', 'module_residency'):
            local = {'ops.vae': 'vae_ops', 'ops.vae.dispatch': 'vae_actual_dispatch'}.get(term, term)
            pin = next(v for k, v in d.WRAPPER_SUPPORT.items() if k.endswith('.' + term))
            self.assertEqual(sha((DIAG / ('round126/native_sources/' + local + '.py')).read_bytes()), pin)
        self.assertEqual(sha((E.parent / 'fa910a.py').read_bytes()), d.FA_SHA)
        manifest = d._role_objects(ROLE_DOC)
        for f, (n, pin) in d.WEIGHTS.items():
            self.assertEqual(manifest[f], dict(bytes=n, algorithm='sha256', digest=pin))
        self.assertEqual(len(manifest), 31)

    def test_reject_c49_before_any_import(self):
        with tempfile.TemporaryDirectory() as td, patch.object(d, '_digest_file', return_value=(d.C49_ENCODE_ONLY_SHA, None, b'')), \
                patch.object(d.importlib, 'import_module') as imp:
            with self.assertRaisesRegex(d.DecodeRefused, 'C49 encode-only'):
                d._private_wrapper(Path(td))
            imp.assert_not_called()

    def test_original_temporal_trim_and_fa_geometry_from_actual_archived_ast(self):
        kl = DIAG / 'round126/native_sources/remote_klvae.py'
        module = N(clip_length=17, frame_pre_padding=3, vae_ratio_t=4, tokens_chunk_size=5,
                   token_overlap=2, token_drop=3, decoder_tile_size=256, decoder_tile_overlap_min=64,
                   vae_ratio=16, _decode_temporal_pad_frames=lambda *a: 0)
        self.assertEqual(method_from(kl, '_decode_temporal_output_frame_plan', {})(module,
                          N(shape=(1, 24, 32, 28, 50)), None, None, 6, 0), (107, 0, 107))
        tiles = method_from(kl, 'split_tiles', {'math': math})
        for w, out in ((448, 2), (800, 4)):
            _, lens, _ = tiles(module, w, True)
            self.assertEqual(lens, [256] * out)
        self.assertEqual(d.FA_ROWS, (module.tokens_chunk_size + module.token_overlap) * 16 * 16 + 5)
        self.assertEqual(d.FA_CALLS, 1728)

    def test_exact_32k_bigvgan_sample_clock_from_source(self):
        path = DIAG / 'round137/native_sources/dac_audio_vae.py'
        role = d._role_objects(ROLE_DOC)['audio_vae/' + path.name]
        b = path.read_bytes(); prefix = f'blob {len(b)}\0'.encode()
        self.assertEqual(hashlib.sha1(prefix + b).hexdigest(), role['digest'])
        conf = next(n.body[0].value for n in ast.walk(ast.parse(b)) if isinstance(n, ast.If)
                    and ast.unparse(n.test) == 'sample_rate == 32000')
        values = {k.value: v for k, v in zip(conf.keys, conf.values, strict=True)}
        rates = ast.literal_eval(values['upsample_rates'])
        sizes = ast.literal_eval(values['upsample_kernel_sizes'])
        samples = 178
        for stride, kernel in zip(rates, sizes, strict=True):
            samples = (samples - 1) * stride + kernel - 2 * ((kernel - stride) // 2)
        self.assertEqual(samples, d.SAMPLES)
        self.assertEqual(samples, 142400)
        self.assertEqual(Fraction(107, 24) - Fraction(samples, 32000), Fraction(1, 120))

    def test_tiny_component_identity_rejects_equal_size_content_drift(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            paths = ['video_vae/source/model.safetensors', 'audio_vae/model.safetensors', 'video_vae/model.py']
            roles = {}
            for i, name in enumerate(paths):
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                payload = bytes([i + 1, 2, 3, 4]); p.write_bytes(payload)
                alg = 'sha256' if i < 2 else 'git_blob_sha1'
                pin = sha(payload) if i < 2 else hashlib.sha1(b'blob 4\0' + payload).hexdigest()
                roles[name] = dict(algorithm=alg, digest=pin, bytes=4)
            with patch.object(d, '_role_objects', return_value=roles):
                accepted, stamps = d._verify_components(root, ROLE_DOC, yes)
                self.assertEqual(accepted, roles)
                target = root / paths[2]; self.assertEqual(target.resolve(), root / paths[2]); target.write_bytes(b'abcd')
                with self.assertRaisesRegex(d.DecodeRefused, 'changed'):
                    d._verify_stamps(stamps)
                with self.assertRaisesRegex(d.DecodeRefused, 'changed VAE component'):
                    d._verify_components(root, ROLE_DOC, yes)

    def test_prebuilt_fa_masks_and_refuses_compilation_with_restored_cache(self):
        from types import ModuleType
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve(); src = root / 'fa910a.py'
            f = ModuleType('fa910a')
            exec('def flash_attention_910a(*args, **kwargs): pass', f.__dict__)
            f._LIB_PATH, f._KERNEL_DIR = str(d.BRIDGE), str(root / 'fa_cache')
            f._runtime_core_budget = lambda: 32
            f.pick_tile = lambda n, cap: 128 if cap == 128 else 240
            key = 'b1_h32_n1920_d64_br128_bc240_c32_k1797_v3'
            f._kernel_cache_key = Mock(return_value=key)
            f._CACHE, f._build = {'previous': 'untouched'}, Mock()
            original = f._build
            base = root / 'fa_cache' / key
            base.mkdir(parents=True)
            obj = base / (key + '.o')
            obj.write_bytes(b'not an executable: fixture')
            md = obj.with_suffix('.json')
            md.write_text(json.dumps(dict(blockDim=32, fa910a_key_seq_limit=1797, fa910a_kernel_version=3)))
            pins = dict(object_sha256=sha(obj.read_bytes()), metadata_sha256=sha(md.read_bytes()))
            with patch.object(d, '_small'), patch.object(d, '_module_bytes', return_value=(src, d.FA_SHA, None, None)), \
                    patch.object(d.importlib, 'import_module', return_value=f):
                with self.assertRaisesRegex(d.DecodeRefused, 'no compile/fallback'):
                    with d._prebuilt_fa(root, pins) as (call, proof):
                        self.assertIs(call, f.flash_attention_910a)
                        self.assertEqual(proof['sequence'], 1797)
                        self.assertEqual(f._CACHE[(1, 32, 1920, 64, 32, 1797)], (str(obj), key + '__kernel0', 32))
                        f._build()
                self.assertEqual(f._CACHE, {'previous': 'untouched'})
                self.assertIs(f._build, original)
                original.assert_not_called()
                f._kernel_cache_key.assert_called_once_with(1, 32, 1920, 64, 128, 240, 32, 1797)
                md.write_text(json.dumps(dict(blockDim=32, fa910a_key_seq_limit=1920, fa910a_kernel_version=3)))
                with self.assertRaisesRegex(d.DecodeRefused, 'does not exclude'):
                    with d._prebuilt_fa(root, dict(pins, metadata_sha256=sha(md.read_bytes()))):
                        self.fail('unmasked metadata admitted')

    def test_only_request_bound_terminal_sampler_ledger_admitted(self):
        rq = sha(b'request')
        valid = sample_receipt(rq)
        self.assertEqual(d._bind_sampler_receipt(valid, rq), {'video': sha(b'v'), 'audio': sha(b'a')})
        cases = [dict(phase='nonterminal_diagnostic_prefix'), dict(next_sigma_audio=.2), dict(nfe=49),
                 dict(updates=True), dict(final_audio_rows_sha256=sha(b'corrupt')),
                 dict(request_sha256=sha(b'other')), dict(steps=valid['steps'][:-1])]
        for change in cases:
            with self.subTest(change=set(change)), self.assertRaises(d.DecodeRefused):
                d._bind_sampler_receipt(dict(valid, **change), rq)

    def test_public_refuses_without_lease_or_model_before_runtime(self):
        rq = sha(b'fixture')
        args = dict(private_root=E, role_manifest=ROLE_DOC, authorize=lambda: False,
                    fa_kernel_pins={}, request_sha256=rq, dit_sha256=d.DIT_SHA, sampler_receipt=sample_receipt(rq))
        with self.assertRaisesRegex(d.DecodeRefused, 'lease'):
            d.decode_and_write(None, None, **args)
        with self.assertRaisesRegex(d.DecodeRefused, 'DiT identity'):
            d.decode_and_write(None, None, **dict(args, dit_sha256=sha(b'other')))
        with d._bounded_worker(), self.assertRaisesRegex(d.DecodeRefused, 'only one'):
            d.decode_and_write(None, None, **args)


@unittest.skipIf(torch is None, 'CPU Torch/NumPy unavailable')
class LatentsAndFA(unittest.TestCase):
    def setUp(self):
        self.cpu = torch.device('cpu')
        self.vid = torch.arange(math.prod(d.VIDEO_ROWS), dtype=torch.float32, device=self.cpu).reshape(d.VIDEO_ROWS)
        self.aud = torch.arange(math.prod(d.AUDIO_ROWS), dtype=torch.float32, device=self.cpu).reshape(d.AUDIO_ROWS)

    def test_video_cells_and_non_interleaved_stereo(self):
        v, a = d._unpack_terminal_rows(torch, self.vid, self.aud, device=self.cpu)
        self.assertEqual(tuple(v.shape), d.VIDEO_LATENT)
        self.assertEqual(tuple(a.shape), d.AUDIO_LATENT)
        for t, y, x, c in [(0, 1, 0, 0), (0, 0, 1, 1), (1, 0, 0, 1), (31, 27, 49, 23)]:
            row = (t * 14 + y // 2) * 25 + x // 2
            col = (c * 2 + y % 2) * 2 + x % 2
            self.assertEqual(v[0, c, t, y, x].item(), self.vid[row, col].item())
        for ch, t, c in [(0, 177, 12), (1, 0, 12), (1, 177, 31)]:
            self.assertEqual(a[ch, c, t].item(), self.aud[ch * 178 + t, c].item())
        self.assertTrue(v.is_contiguous() and a.is_contiguous())

    def test_unpacked_terminal_rows_are_normalized_until_exact_wrapper_denorm(self):
        archive = DIAG / 'round124/NPU_vae_before124.py'
        v, a = d._unpack_terminal_rows(torch, self.vid, self.aud, device=self.cpu)
        src_v = method_from(archive, '_denormalize_latent', {'torch': torch})
        cfg = {'latent_channels': 24, 'latents_mean': [1.0] * 24, 'latents_std': [2.0] * 24}
        self.assertTrue(torch.equal(src_v(N(config_dict=cfg), v), 2 * v + 1))
        cfg = {'latent_channels': 32, 'latents_mean': [1.0] * 32, 'latents_std': [2.0] * 32}
        check = Mock(return_value=torch.arange(8, dtype=torch.float32).reshape(2, 1, 4))
        tree = ast.parse(archive.read_bytes())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MiniMaxH3AudioVAE')
        func = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'decode_latent')
        func.decorator_list = []
        ns = {'torch': torch}
        exec(compile(ast.Module(body=[func], type_ignores=[]), str(archive), 'exec'), ns)
        out = ns['decode_latent'](N(config_dict=cfg, remote=N(decode=check), encode_only=False), a)
        self.assertTrue(torch.equal(check.call_args.args[0], 2 * a + 1))
        self.assertTrue(torch.equal(out, torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)))

    def test_terminal_digest_detects_equal_shape_content_drift(self):
        rq = sha(b'fixture')
        bound = d._bind_sampler_receipt(sample_receipt(rq, self.vid, self.aud), rq)
        d._unpack_terminal_rows(torch, self.vid, self.aud, device=self.cpu, bound=bound)
        self.aud[-1, -1] += 1
        with self.assertRaisesRegex(d.DecodeRefused, 'audio rows are not the audited terminal state'):
            d._unpack_terminal_rows(torch, self.vid, self.aud, device=self.cpu, bound=bound)

    def test_bad_rows_refuse_without_hidden_cast_or_anchor_strip(self):
        for v in (self.vid[:-1], self.vid.half(), self.vid.t().contiguous().t(),
                  torch.cat((self.vid[:700], self.vid)), torch.full_like(self.vid, torch.nan)):
            with self.subTest(shape=tuple(v.shape), dtype=v.dtype), self.assertRaises(d.DecodeRefused):
                d._unpack_terminal_rows(torch, v, self.aud, device=self.cpu)

    def test_tbe_abi_tail_mask_and_native_result_prefix(self):
        with patch.multiple(d, FA_ROWS=5, FA_ALLOC=16, FA_HEADS=2, FA_DIM=16, FA_CALLS=2):
            hits = [0]; launches = []
            stream = [9]
            def launch(q, k, v, *, n_pad, stream):
                launches.append((n_pad, stream))
                self.assertTrue(torch.equal(v[:, :, :5], values.transpose(1, 2)))
                self.assertTrue((k[:, :, 5:] == 0).all())
                return v.clone()
            hook = d._fa_adapter(torch, launch, self.cpu, yes, hits, lambda: stream[0])
            values = torch.arange(160, dtype=torch.float16).view(1, 5, 2, 16)
            self.assertTrue(torch.equal(hook(values, values, values), values))
            stream[0] = 7
            with self.assertRaisesRegex(d.DecodeRefused, 'stream changed'):
                hook(values, values, values)
            stream[0] = 9
            self.assertTrue(torch.equal(hook(values, values, values), values))
            self.assertEqual((hits, launches), ([2], [(11, 9), (11, 9)]))
            with self.assertRaisesRegex(d.DecodeRefused, 'masked'):
                hook(values, values, values, mask_mod=lambda: None)
            with self.assertRaisesRegex(d.DecodeRefused, 'geometry'):
                hook(values, values, values)

    def test_scoped_native_fa_restores_both_globals_after_error(self):
        class Attention:
            spatial_parallel = False
        old = Mock()
        modules = {'attention': N(Attention=Attention, flash_attn=old), 'flash': N(flash_attn=old)}
        attn = [N(attn=Attention()) for _ in range(36)]
        video = N(parallel_size=1, model=N(stack_tiling=False, decoder=N(t_causal=False, transformer_blocks=attn)))
        provider = Mock()
        with self.assertRaisesRegex(RuntimeError, 'fault'):
            with d._video_fa(video, modules, provider):
                self.assertIs(modules['attention'].flash_attn, provider)
                self.assertIs(modules['flash'].flash_attn, provider)
                raise RuntimeError('fault')
        self.assertIs(modules['attention'].flash_attn, old)
        self.assertIs(modules['flash'].flash_attn, old)


def fake_media(*, video_frames=3, audio_samples=4000, corrupt=False, skipped_pts=False, silent=False,
               audio_duration=4000, bad_layout=False):
    v = N(index=0, codec_context=N(name='h264'), width=16, height=16, pix_fmt='yuv420p',
          average_rate=24, start_time=0, time_base=Fraction(1, 24), duration=3)
    a = N(index=1, codec_context=N(name='aac', sample_rate=32000, channels=2, layout=N(name='mono' if bad_layout else 'stereo')),
          start_time=0, time_base=Fraction(1, 32000), duration=audio_duration)
    class Streams(list):
        audio = [a]
        video = [v]
    class Plane(bytearray):
        line_size = 16
    def video_frame(i):
        return N(pts=i + (i == 1 and skipped_pts), time_base=v.time_base, width=16, height=16,
                 planes=[Plane(bytes([17 + i]) * 256)], is_corrupt=corrupt)
    def audio_frame(i, n):
        def to_array():
            x = np.full((2, n), .05, dtype=np.float32)
            x[1] = 0. if silent else .1
            return x
        return N(pts=i, time_base=a.time_base, is_corrupt=False, samples=n, sample_rate=32000,
                 layout=N(name='stereo'), format=N(name='fltp'), to_ndarray=to_array)
    class Demux:
        streams = Streams([v, a])
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def demux(self, *streams):
            for i in range(video_frames):
                yield N(stream=v, decode=lambda i=i: [video_frame(i)])
            for i in range(0, audio_samples, 1024):
                yield N(stream=a, decode=lambda i=i: [audio_frame(i, min(1024, audio_samples - i))])
    return N(open=lambda *a, **kw: Demux())


@unittest.skipIf(np is None, 'NumPy unavailable')
class MediaGate(unittest.TestCase):
    def test_clock_full_decode_and_aac_discard_tail(self):
        with patch.multiple(d, W=16, H=16, FRAMES=3, SAMPLES=4000):
            r = d._inspect_mp4(fake_media(audio_samples=4096), io.BytesIO(b'not input media'), yes)
        self.assertEqual((r['frames'], r['audio_samples'], r['decoded_aac_padding']), (3, 4000, 96))
        self.assertEqual(r['video_end'], [3, 24]); self.assertEqual(r['audio_end'], [4000, 32000])
        self.assertEqual(r['nonzero_samples_per_channel'], [4000, 4000])
        self.assertEqual(r['rms_millidbfs_per_channel'], [-26021, -20000])

    def test_missing_frames_pts_short_stereo_and_corruption_rejected(self):
        with patch.multiple(d, W=16, H=16, FRAMES=3, SAMPLES=4000):
            for kw in (dict(video_frames=2), dict(video_frames=4), dict(audio_samples=3999), dict(audio_duration=3999),
                       dict(skipped_pts=True), dict(silent=True), dict(corrupt=True), dict(bad_layout=True)):
                with self.subTest(kw=kw), self.assertRaises(d.DecodeRefused):
                    d._inspect_mp4(fake_media(**kw), io.BytesIO(), yes)

    def test_invalid_mux_never_published_and_sealed_once(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            fake = b'fixture: simulated MP4 writer, not real media'
            def fake_encoder(av, file, frames, pcm, authorize):
                file.write(fake)
            with patch.object(d, '_encode_mp4', side_effect=fake_encoder), patch.object(d, '_inspect_mp4') as validate:
                validate.side_effect = d.DecodeRefused('fixture failure')
                with self.assertRaisesRegex(d.DecodeRefused, 'fixture failure'):
                    d._publish(None, root, None, None, yes)
                self.assertEqual(list(root.iterdir()), [])
                validate.side_effect = None
                validate.return_value = {'frames': 107}
                r = d._publish(None, root, None, None, yes)
                dst = root / d.OUTPUT
                self.assertEqual(dst.read_bytes(), fake)
                self.assertEqual(r['bytes_sha256'], sha(fake))
                self.assertEqual(dst.stat().st_mode & 0o777, 0o400)
                self.assertEqual(list(root.iterdir()), [dst])
                with self.assertRaisesRegex(d.DecodeRefused, 'never replace'):
                    d._publish(None, root, None, None, yes)

    def test_seekable_mux_rejects_over_budget_and_expired_lease(self):
        with patch.object(d, 'MAX_MP4_BYTES', 8):
            out = d._BoundedOutput(io.BytesIO(), yes)
            self.assertEqual(out.write(b'abc'), 3)
            out.seek(7)
            with self.assertRaisesRegex(d.DecodeRefused, 'byte budget'):
                out.write(b'def')
            with self.assertRaisesRegex(d.DecodeRefused, 'byte budget'):
                out.seek(9)
            out.authorize = lambda: False
            with self.assertRaisesRegex(d.DecodeRefused, 'lease'):
                out.write(b'h')

    @unittest.skipUnless(importlib.util.find_spec('av'), 'preinstalled PyAV unavailable (no install permitted)')
    def test_optional_real_h264_aac_roundtrip_at_native_samples(self):
        import av
        try:
            av.Codec('libx264', 'w'); av.Codec('aac', 'w')
        except (ValueError, OSError):
            self.skipTest('preinstalled codec build does not provide H.264/AAC')
        with tempfile.TemporaryDirectory() as td, patch.multiple(d, W=32, H=32):
            frames = np.empty((d.FRAMES, 32, 32, 3), dtype=np.uint8)
            for i in range(d.FRAMES):
                frames[i] = (32 + i, 80, 180 - i)
            x = np.arange(d.SAMPLES, dtype=np.float64)
            pcm = np.stack([.125 * np.sin(2 * np.pi * f * x / d.RATE) for f in (440, 550)]).astype(np.float32)
            r = d._publish(av, Path(td).resolve(), frames, pcm, yes)
            self.assertEqual((r['frames'], r['audio_samples'], r['decode_errors']), (107, 142400, 0))


if __name__ == '__main__':
    unittest.main()
