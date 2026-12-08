"""Offline checks for the derived DiT token geometry."""
import json
from pathlib import Path
import unittest

if __package__:
    from . import token_geometry as geo
else:
    import token_geometry as geo

HERE = Path(__file__).resolve().parent


class FrameMath(unittest.TestCase):
    def test_frames_snap_to_the_17n_plus_5_grid(self):
        for frames, aligned in ((107, 107), (100, 107), (108, 124), (5, 5), (1, 5), (17, 22),
                                (22, 22), (23, 39)):
            with self.subTest(frames=frames):
                self.assertEqual(geo.align_frame_count(frames), aligned)
                self.assertEqual((aligned - 5) % 17, 0)
        self.assertEqual(geo.align_frame_count(0), 1)

    def test_video_latent_t_matches_the_published_formula(self):
        self.assertEqual(geo.video_latent_t(5), 2)
        self.assertEqual(geo.video_latent_t(22), 7)
        self.assertEqual(geo.video_latent_t(107), 32)
        self.assertEqual(geo.video_latent_t(107), ((107 - 5) // 17) * 5 + 2)
        for latent_t in (2, 7, 12, 32, 97):
            self.assertEqual(geo.video_latent_t(geo.frame_count_from_video_latent_t(latent_t)),
                             latent_t)
        with self.assertRaises(ValueError):
            geo.frame_count_from_video_latent_t(3)

    def test_audio_latents_run_at_40_hz(self):
        self.assertEqual(geo.audio_latent_t(4.0), 160)
        self.assertEqual(geo.audio_latent_t(4.4583333333), 178)
        with self.assertRaises(ValueError):
            geo.audio_latent_t(0)


class Tokens(unittest.TestCase):
    def test_audited_request_geometry(self):
        geometry = geo.tokens(**geo.SEEN)
        self.assertEqual(geometry['aligned_frames'], 107)
        self.assertEqual(geometry['latent_t'], 32)
        self.assertEqual(geometry['latent_grid'], [14, 25])
        self.assertEqual(geometry['video_tokens'], 32 * 14 * 25)
        self.assertEqual(geometry['video_tokens'], 11_200)
        self.assertEqual(geometry['audio_tokens'], 178)
        self.assertEqual(geometry['dit_tokens_excluding_text'], 11_378)

    def test_grid_requires_patch_alignment(self):
        self.assertEqual(geo.latent_grid(800, 448), (14, 25))
        with self.assertRaises(ValueError):
            geo.latent_grid(800 + 16, 448)
        with self.assertRaises(ValueError):
            geo.latent_grid(800, 448 + 16)

    def test_tokens_scale_with_geometry(self):
        small = geo.tokens(width=448, height=448, frames=107)
        big = geo.tokens(width=800, height=448, frames=107)
        self.assertEqual(small['video_tokens'], 32 * 14 * 14)
        self.assertGreater(big['video_tokens'], small['video_tokens'])
        longer = geo.tokens(width=800, height=448, frames=192)
        self.assertGreater(longer['video_tokens'], big['video_tokens'])


class Requirement(unittest.TestCase):
    def test_requirement_at_the_audited_token_count(self):
        total = geo.tokens(**geo.SEEN)['dit_tokens_excluding_text']
        self.assertAlmostEqual(float(geo.required_tops(total, 150)) / 1e12, 146.151, places=2)
        self.assertAlmostEqual(float(geo.required_tops(total, 180)) / 1e12, 121.793, places=2)
        self.assertAlmostEqual(float(geo.required_tops(total, 240)) / 1e12, 91.344, places=2)
        for clip in (120, 150):
            table = geo.scenario_table((clip,))['rows'][0]
            self.assertAlmostEqual(table['required_tops'],
                                   float(geo.required_tops(total, clip)), places=3)
        with self.assertRaises(ValueError):
            geo.required_tops(0, 150)


class Receipt(unittest.TestCase):
    def test_committed_receipt_reproduces(self):
        committed = json.loads((HERE / 'token_geometry_20261208.json').read_text())
        self.assertEqual(committed, geo.token_geometry_receipt())
        self.assertEqual(committed['geometry']['video_tokens'], 11_200)
        self.assertEqual(committed['geometry']['audio_tokens'], 178)
        self.assertEqual(committed['requirement_at_audited_request']['tokens'], 11_378)
        self.assertEqual(committed['pins']['sglang_tag'], 'v0.5.23')
        self.assertEqual(len(committed['not_claimable']), 3)

    def test_receipt_names_the_public_source_and_the_text_gap(self):
        receipt = geo.token_geometry_receipt()
        self.assertIn('SGLang v0.5.23', receipt['derived_from'])
        self.assertIn('text', ' '.join(receipt['not_claimable']))
        self.assertIsNone(receipt['geometry']['text_tokens'])


if __name__ == '__main__':
    unittest.main()