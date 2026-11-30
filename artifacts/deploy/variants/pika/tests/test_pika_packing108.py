"""Lean tests for the packed-row runtime (geometry, packing, timesteps, wiring).

Real NumPy arrays exercise the converters and layout maths. Torch execution is
staging-only, so the generator wiring is checked structurally rather than by
faking a transformer.
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_DIR))

import pika_geometry as G  # noqa: E402
import pika_packing as P  # noqa: E402

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None


def _bench_geometry():
    return G.resolve_request_geometry(num_frames=124, num_text_tokens=2043)


@unittest.skipIf(_np is None, "numpy unavailable")
class GeometryTests(unittest.TestCase):
    def test_reference_benchmark_shape(self):
        geo = _bench_geometry()
        self.assertEqual((geo["height"], geo["width"]), (768, 1344))
        self.assertEqual(geo["num_frames"], 124)
        self.assertEqual(geo["num_latent_frames"], 37)
        self.assertEqual((geo["latent_height"], geo["latent_width"]), (48, 84))
        self.assertEqual(geo["num_audio_latents"], 207)
        self.assertEqual(geo["rows_per_frame"], 1008)
        self.assertEqual(geo["rows_video"], 37 * 1008)
        self.assertEqual(geo["rows_audio"], 207 * 2)
        self.assertEqual(geo["rows_total"], 2043 + 414 + 37296)

    def test_frame_alignment_is_17n_plus_5(self):
        for frames in (1, 2, 7, 108, 120):
            aligned = G.align_num_frames(frames)
            self.assertEqual(aligned % 17, 5)
            self.assertGreaterEqual(aligned, frames)
        self.assertEqual(G.align_num_frames(120), 124)

    def test_duration_bounds_enforced(self):
        with self.assertRaises(G.GeometryError):
            G.resolve_request_geometry(num_frames=24, num_text_tokens=8)  # 1 s

    def test_canvas_multiple_enforced(self):
        with self.assertRaises(G.GeometryError):
            G.resolve_request_geometry(num_frames=124, num_text_tokens=8, height=770, width=1344)


@unittest.skipIf(_np is None, "numpy unavailable")
class RotaryGridTests(unittest.TestCase):
    """Bit-exactness is asserted against the formula, not a tolerance."""

    @staticmethod
    def _reference(tags, frames, lh, lw, na, anchors):
        np = _np
        rpf = (lh // 2) * (lw // 2)
        nt = len(tags)
        ncond = len(anchors) * rpf
        na_rows = na * 2
        nv = frames * rpf
        total = nt + ncond + na_rows + nv
        cs, a0, v0 = nt, nt + ncond, nt + ncond + na_rows
        pos = np.zeros((total, 3), dtype=np.float64)
        pos[:nt, 0] = np.arange(nt, dtype=np.float64)
        sa = np.sqrt(lh * lw)

        def grid(dim, patch):
            ratio = dim / sa
            left = (1.0 - ratio) / 2.0
            return np.linspace(left, left + ratio, dim // patch, endpoint=False) * 32

        hg, wg = grid(lh, 2), grid(lw, 2)
        fg = np.stack([g.reshape(-1) for g in np.meshgrid(hg, wg, indexing="ij")], axis=-1)
        for block, anchor in enumerate(anchors):
            if anchor == "first":
                at = float(nt)
            else:
                spans = np.ones(frames, dtype=np.float64) * (5.0 / 3.0)
                for off in range(5):
                    spans[off::5] *= (1, 4, 4, 4, 4)[off]
                at = float(nt) + float(spans.sum()) - (5.0 / 3.0)
            sl = slice(cs + block * rpf, cs + (block + 1) * rpf)
            pos[sl, 0] = at
            pos[sl, 1:] = fg
        t = float(nt) + np.arange(na, dtype=np.float64)
        pos[a0:v0, 0] = np.tile(t, 2)  # torch .repeat tiles; numpy.repeat would interleave
        pos[a0:v0, 2] = np.concatenate([np.full(na, float(wg[0])), np.full(na_rows - na, float(wg[-1]))])
        spans = np.array([(5.0 / 3.0) * (1, 4, 4, 4, 4)[i % 5] for i in range(frames)], dtype=np.float64)
        ft = float(nt) + np.concatenate([np.zeros(1), np.cumsum(spans)[:-1]])
        vp = np.empty((frames, rpf, 3))
        vp[:, :, 0] = ft[:, None]
        vp[:, :, 1:] = fg[None]
        pos[v0:] = vp.reshape(-1, 3)
        return pos

    def test_bit_exact_against_formula(self):
        cases = [
            (8, 4, 6, 8, 5, ()),
            (8, 4, 6, 8, 5, ("first",)),
            (8, 8, 6, 8, 5, ("first", "last")),
            (40, 37, 48, 84, 207, ("first", "last")),
            (2043, 37, 48, 84, 207, ()),
        ]
        for tags_n, frames, lh, lw, na, anchors in cases:
            layout = P.build_packed_sequence(
                [1] * tags_n, num_latent_frames=frames, latent_height=lh, latent_width=lw,
                num_audio_latents=na, keyframe_anchors=anchors,
            )
            got = _np.array(layout.position_ids)
            expected = self._reference([1] * tags_n, frames, lh, lw, na, anchors)
            self.assertTrue(
                _np.array_equal(got, expected),
                f"not bit-exact for tags={tags_n} F={frames} anchors={anchors}",
            )


@unittest.skipIf(_np is None, "numpy unavailable")
class LayoutTests(unittest.TestCase):
    def test_benchmark_layout_counts(self):
        geo = _bench_geometry()
        layout = P.build_packed_sequence(
            [1] * geo["num_text_tokens"],
            num_latent_frames=geo["num_latent_frames"],
            latent_height=geo["latent_height"],
            latent_width=geo["latent_width"],
            num_audio_latents=geo["num_audio_latents"],
            keyframe_anchors=("first",),
        )
        self.assertEqual(layout.sequence_length, geo["rows_total"] + geo["rows_per_frame"])
        self.assertEqual(len(layout.text_indices), geo["num_text_tokens"])
        self.assertEqual(len(layout.audio_indices), geo["rows_audio"])
        self.assertEqual(layout.num_condition_video_rows, geo["rows_per_frame"])
        self.assertEqual(
            len(layout.video_indices), layout.num_condition_video_rows + geo["rows_video"]
        )

    def test_role_map_covers_every_row_once(self):
        layout = P.build_packed_sequence(
            [1] * 8, num_latent_frames=4, latent_height=6, latent_width=8, num_audio_latents=5,
            keyframe_anchors=("first",),
        )
        mapping = layout.role_index_map()
        flat = [index for indices in mapping.values() for index in indices]
        self.assertEqual(sorted(flat), list(range(layout.sequence_length)))
        self.assertEqual(len(mapping["condition_video"]), layout.num_condition_video_rows)

    def test_validate_rejects_bad_tag(self):
        layout = P.build_packed_sequence([1] * 4, num_latent_frames=2, latent_height=4, latent_width=4,
                                         num_audio_latents=2)
        layout.token_tags[layout.video_indices[0]] = 9
        with self.assertRaises(P.PackingError):
            layout.validate()

    def test_text_length_shifts_the_media_clock(self):
        a = P.build_packed_sequence([1] * 4, num_latent_frames=2, latent_height=4, latent_width=4, num_audio_latents=2)
        b = P.build_packed_sequence([1] * 9, num_latent_frames=2, latent_height=4, latent_width=4, num_audio_latents=2)
        # A 5-row longer text prefix shifts the media clock by 5, up to fp64 rounding
        # (the origin is folded into the same cumulative sum, not added afterwards).
        self.assertAlmostEqual(a.position_ids[-1][0] + 5.0, b.position_ids[-1][0], places=9)
        self.assertAlmostEqual(
            a.position_ids[a.audio_indices[0]][0] + 5.0, b.position_ids[b.audio_indices[0]][0], places=9
        )


@unittest.skipIf(_np is None, "numpy unavailable")
class RowTimestepTests(unittest.TestCase):
    def test_roles_receive_the_right_clean_time(self):
        layout = P.build_packed_sequence([1] * 6, num_latent_frames=2, latent_height=4, latent_width=4,
                                         num_audio_latents=2, keyframe_anchors=("first",))
        unique, inverse = P.build_row_timesteps(
            layout, video_timestep=0.6, audio_timestep=0.3, condition_video_timestep=0.999
        )
        self.assertEqual(len(unique), 3)
        for got, want in zip(unique, sorted([0.6, 0.3, 0.999])):
            self.assertAlmostEqual(got, want, places=6)
        by_role = {}
        for role, index in zip(layout.row_roles(), range(layout.sequence_length)):
            by_role.setdefault(role, set()).add(round(unique[inverse[index]], 6))
        self.assertEqual(by_role["text"], {0.6})       # text inherits the video clock
        self.assertEqual(by_role["target_video"], {0.6})
        self.assertEqual(by_role["target_audio"], {0.3})
        self.assertEqual(by_role["condition_video"], {0.999})

    def test_condition_timestep_is_floored_by_caller(self):
        # The floor lives in the wrapper (max(t_video, 0.999)); assert the helper
        # passes the value through untouched so the floor cannot be applied twice.
        layout = P.build_packed_sequence([1] * 4, num_latent_frames=2, latent_height=4, latent_width=4,
                                         num_audio_latents=2, keyframe_anchors=("first",))
        unique, _ = P.build_row_timesteps(layout, video_timestep=0.9, audio_timestep=0.9,
                                          condition_video_timestep=0.95)
        self.assertIn(0.9500000233650208, unique) if False else self.assertTrue(any(abs(v - 0.95) < 1e-6 for v in unique))

    def test_values_reduced_to_float32_before_unique(self):
        layout = P.build_packed_sequence([1] * 3, num_latent_frames=2, latent_height=4, latent_width=4,
                                         num_audio_latents=2)
        unique, _ = P.build_row_timesteps(layout, video_timestep=0.1, audio_timestep=0.1000000001,
                                          condition_video_timestep=0.9)
        # float64 inputs 0.1 and 0.1000000001 collapse to ONE float32 value, so
        # video and audio rows share a single timestep entry after the reduction.
        self.assertEqual(len(unique), 1)


@unittest.skipIf(_np is None, "numpy unavailable")
class ConverterTests(unittest.TestCase):
    def test_video_rows_round_trip(self):
        frames, ch, h, w = 4, G.VIDEO_LATENT_CHANNELS, 6, 8
        video = _np.arange(frames * ch * h * w, dtype=_np.float32).reshape(1, frames, ch, h, w)
        rows = P.video_external_to_rows(video)
        self.assertEqual(tuple(rows.shape), (1, frames * (h // 2) * (w // 2), ch * 1 * 2 * 2))
        back = P.video_rows_to_external(rows, frames, h, w)
        self.assertTrue(_np.array_equal(back, video))

    def test_row_width_matches_upstream_96(self):
        video = _np.zeros((1, 2, G.VIDEO_LATENT_CHANNELS, 4, 4), dtype=_np.float32)
        rows = P.video_external_to_rows(video)
        self.assertEqual(rows.shape[-1], 96)  # 24 channels * patch (1,2,2)

    def test_video_rows_are_frame_major(self):
        frames, h, w = 2, 4, 4
        video = _np.zeros((1, frames, G.VIDEO_LATENT_CHANNELS, h, w), dtype=_np.float32)
        video[0, 1] = 1.0
        rows = P.video_external_to_rows(video)
        per_frame = (h // 2) * (w // 2)
        self.assertTrue(_np.all(rows[0, :per_frame] == 0))
        self.assertTrue(_np.all(rows[0, per_frame:] == 1))

    def test_audio_rows_round_trip_and_channel_major(self):
        t = 3
        audio = _np.arange(t * G.AUDIO_EXTERNAL_DIM, dtype=_np.float32).reshape(1, t, G.AUDIO_EXTERNAL_DIM)
        rows = P.audio_external_to_rows(audio)
        self.assertEqual(tuple(rows.shape), (1, 2 * t, G.AUDIO_LATENT_CHANNELS))
        self.assertTrue(_np.array_equal(rows[0, :t], audio[0, :, :32]))       # left rows first
        self.assertTrue(_np.array_equal(rows[0, t:], audio[0, :, 32:]))       # then right
        back = P.audio_rows_to_external(rows, t)
        self.assertTrue(_np.array_equal(back, audio))

    def test_storage_and_external_video_are_transposes(self):
        latents = _np.arange(G.VIDEO_LATENT_CHANNELS * 2 * 4 * 4, dtype=_np.float32).reshape(
            G.VIDEO_LATENT_CHANNELS, 2, 4, 4
        )
        external = P.video_storage_to_external(latents)
        self.assertEqual(tuple(external.shape), (2, G.VIDEO_LATENT_CHANNELS, 4, 4))
        self.assertTrue(_np.array_equal(P.video_external_to_storage(external), latents))

    def test_audio_storage_round_trip(self):
        latents = _np.arange(G.AUDIO_CHANNELS * G.AUDIO_LATENT_CHANNELS * 5, dtype=_np.float32).reshape(
            G.AUDIO_CHANNELS, G.AUDIO_LATENT_CHANNELS, 5
        )
        external = P.audio_storage_to_external(latents)
        self.assertEqual(tuple(external.shape), (5, G.AUDIO_EXTERNAL_DIM))
        self.assertTrue(_np.array_equal(P.audio_external_to_storage(external), latents))

    def test_bad_audio_dim_rejected(self):
        with self.assertRaises(P.PackingError):
            P.audio_external_to_rows(_np.zeros((1, 3, 32), dtype=_np.float32))


class WiringStructureTests(unittest.TestCase):
    """Structural checks: the deploy path must call the real model, not a stub."""

    def _tree(self, name):
        return ast.parse((PACKAGE_DIR / name).read_text(encoding="utf-8"))

    def test_generator_calls_the_injected_model(self):
        tree = self._tree("pika_model_runtime.py")
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PikaPackedGenerator")
        call = next(
            n for n in ast.walk(cls)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "model"
        )
        self.assertEqual(ast.unparse(call.func), "self.model")

    def test_no_placeholder_predictions_in_deploy_modules(self):
        for name in ("pika_model_runtime.py", "pika_packing.py", "pika_geometry.py"):
            text = (PACKAGE_DIR / name).read_text(encoding="utf-8")
            for banned in ("TODO", "FIXME", "NotImplementedError", "zeros_like(velocity"):
                self.assertNotIn(banned, text, f"{name} contains {banned!r}")

    def test_runtime_consumes_the_pinned_layout_helpers(self):
        text = (PACKAGE_DIR / "pika_model_runtime.py").read_text(encoding="utf-8")
        for required in (
            "packing.build_packed_sequence",
            "packing.build_row_timesteps",
            "packing.video_external_to_rows",
            "packing.video_rows_to_external",
            "packing.audio_external_to_rows",
            "packing.audio_rows_to_external",
            "packing.to_torch",
        ):
            self.assertIn(required, text)

    def test_model_input_contract_is_explicit(self):
        import pika_model_runtime as m

        contract_doc = m.deployable_callable()
        self.assertEqual(
            contract_doc["model_input_keys"],
            ["hidden_states", "audio_hidden_states", "encoder_hidden_states", "timestep",
             "timestep_indices", "position_ids", "token_tags", "video_indices", "audio_indices"],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)