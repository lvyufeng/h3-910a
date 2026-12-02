"""Offline tests for the bounded Turbo audio/video smoke contract."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from runtime import smoke_h3_variant as smoke


class SmokeContractTest(unittest.TestCase):
    def test_locked_schedules_and_actual_frame_grid(self):
        for model, steps, shift in (
            ('minimax-h3-turbo-fl2va-4-v10', 4, 6),
            ('minimax-h3-turbo-fl2va-8-v12', 8, 12),
        ):
            for s, frames in [(5, 124), (10, 243)]:
                args = smoke.fields(model, 'mug', s, '864x480', 321)
                self.assertEqual((args['seconds'], args['num_frames'], args['fps']), (s, frames, 24))
                self.assertEqual((args['num_inference_steps'], args['flow_shift']), (steps, shift))
                self.assertEqual(json.loads(args['extra_params']), {'task': 't2va', 'audio_flow_shift': 3})

    def probe(self, *, seconds=5, rate=44100, frames=None, decoded_frames=None,
              audio_samples=None, channels=2, age=None):
        expected_frames = smoke.ALIGNED_FRAMES[seconds]
        frames = expected_frames if frames is None else frames
        audio_samples = round(expected_frames / 24 * rate) if audio_samples is None else audio_samples
        age = expected_frames / 24 if age is None else age
        video = SimpleNamespace(width=864, height=480, average_rate=24, frames=frames,
                                codec_context=SimpleNamespace(name='h264'))
        audio = SimpleNamespace(rate=rate, channels=channels, duration=age * rate,
                                time_base=1 / rate, codec_context=SimpleNamespace(name='aac'))

        class Container:
            streams = SimpleNamespace(video=[video], audio=[audio])

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def decode(self, stream=None, **kwargs):
                if stream is video:
                    return iter([object()] * (frames if decoded_frames is None else decoded_frames))
                if kwargs == {'audio': 0} and audio_samples:
                    return iter([SimpleNamespace(samples=audio_samples)])
                return iter(())

        with TemporaryDirectory() as td, patch.dict(sys.modules, {'av': SimpleNamespace(open=lambda *_a, **_k: Container())}):
            path = Path(td)/'smoke.mp4'
            path.write_bytes(b'mock-probe-only')
            return smoke.media_census(path, expected_size='864x480', expected_seconds=seconds)

    def test_requires_full_decode_and_accepts_missing_container_frame_metadata(self):
        self.assertEqual(self.probe(frames=0, decoded_frames=124)['frames'], 124)
        with self.assertRaisesRegex(RuntimeError, 'aligned frames'):
            self.probe(decoded_frames=123)

    def test_accepts_realistic_stereo_sample_count_and_bounded_padding(self):
        historical = self.probe(rate=32000, audio_samples=165600, age=5.175)
        self.assertEqual(historical['decoded_audio_samples_per_channel'], 165600)
        self.assertEqual(historical['decoded_audio_duration_s'], 5.175)
        self.assertAlmostEqual(historical['audio_duration_s'], 5.175)
        padded = self.probe(seconds=10, rate=44100, audio_samples=447536)
        self.assertEqual(padded['frames'], 243)
        self.assertEqual(padded['decoded_audio_duration_s'], 447536 / 44100)

    def test_rejects_mono_missing_samples_and_bad_duration(self):
        for key, value, error in [('channels', 1, 'stereo'), ('audio_samples', 0, 'decoded_samples'),
                                  ('audio_samples', 1024, 'Decoded stereo audio.*aligned video'),
                                  ('age', 4.9, 'duration'), ('age', float('nan'), 'finite and positive')]:
            with self.subTest(key=key, value=value), self.assertRaisesRegex(RuntimeError, error):
                self.probe(**{key: value})


if __name__ == '__main__':
    unittest.main()
