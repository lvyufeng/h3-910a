"""Private smoke extent checks with in-memory PyAV and metadata-only fixtures."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import io
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from runtime import smoke_singularity_variant as smoke
from runtime.smoke_audio_extent import audio_extent


class AudioExtentTests(unittest.TestCase):
    def measure(self, **changes: object) -> float:
        return audio_extent(**{
            "frames": 124, "fps": 24, "sample_rate": 32000,
            "metadata_seconds": 5.175, "decoded_samples": 165600, **changes,
        })

    def test_historical_frame_and_sample_count(self):
        self.assertEqual(self.measure(), 5.175)

    def test_aligned_five_and_ten_second_geometries_with_padding(self):
        for frames in (124, 243):
            for rate in (32000, 44100):
                for padding in (0, 1024):
                    with self.subTest(frames=frames, rate=rate, padding=padding):
                        samples = round(Fraction(frames * rate, 24)) + padding
                        self.assertEqual(self.measure(frames=frames, fps=24.0, sample_rate=rate,
                                                      metadata_seconds=frames / 24, decoded_samples=samples),
                                         samples / rate)

    def test_nominal_metadata_cannot_cover_truncated_samples(self):
        with self.assertRaisesRegex(ValueError, "Decoded stereo audio.*aligned video"):
            self.measure(metadata_seconds=124 / 24, decoded_samples=1024)

    def test_individual_agreement_with_video_cannot_hide_audio_disagreement(self):
        # 4.92 and 5.40 each fit around 5.166... but differ by 480 ms.
        with self.assertRaisesRegex(ValueError, "Decoded stereo audio.*stream metadata"):
            self.measure(metadata_seconds=5.4, decoded_samples=157440)

    def test_250_ms_is_inclusive_and_one_sample_more_is_rejected(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                video_seconds = 243 / 24
                on_edge = video_seconds + direction * .25
                samples = round(on_edge * 32000)
                common = {"frames": 243, "metadata_seconds": video_seconds}
                self.assertEqual(self.measure(**common, decoded_samples=samples), on_edge)
                with self.assertRaisesRegex(ValueError, "Decoded stereo audio.*aligned video"):
                    self.measure(**common, decoded_samples=samples + direction)
                self.assertEqual(self.measure(frames=243, metadata_seconds=on_edge,
                                              decoded_samples=round(video_seconds * 32000)), video_seconds)
                outside = math.nextafter(on_edge, math.inf if direction > 0 else -math.inf)
                with self.assertRaisesRegex(ValueError, "Stereo stream metadata.*aligned video"):
                    self.measure(frames=243, metadata_seconds=outside,
                                 decoded_samples=round(video_seconds * 32000))

    def test_250_ms_is_inclusive_between_metadata_and_decoded_audio(self):
        self.assertEqual(self.measure(frames=243, metadata_seconds=10.25, decoded_samples=320000), 10.0)
        with self.assertRaisesRegex(ValueError, "Decoded stereo audio.*stream metadata"):
            self.measure(frames=243, metadata_seconds=10.25, decoded_samples=319999)

    def test_rejects_nonnumeric_and_nonfinite_or_nonpositive_values(self):
        for key in ("frames", "fps", "sample_rate", "metadata_seconds", "decoded_samples"):
            for value in (True, False, 0, -1, "1", None, math.nan, math.inf, -math.inf):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.measure(**{key: value})
        for key in ("frames", "sample_rate", "decoded_samples"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "positive integer"):
                self.measure(**{key: 1.0})

    def test_rejects_unrepresentable_or_underflowed_derived_extents(self):
        for values in ({"fps": 10**400}, {"metadata_seconds": 10**400}, {"frames": 10**400},
                       {"fps": math.ulp(0.0)}, {"decoded_samples": 10**400}, {"sample_rate": 10**400}):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "finite and positive"):
                self.measure(**values)


class SingularityAudioExtentTests(unittest.TestCase):
    """Exercise the selected client census without real media or a server."""

    def census(self, *, seconds=5, size="832x480", frames=None, rate=32000, channels=2,
               metadata_ticks=None, samples=(1024, 164576), error=None):
        frames = smoke.FRAMES[seconds] if frames is None else frames
        width, height = map(int, size.split("x"))
        metadata_ticks = round(Fraction(smoke.FRAMES[seconds] * rate, 24)) if metadata_ticks is None else metadata_ticks
        video = SimpleNamespace(width=width, height=height, average_rate=Fraction(24),
                                codec_context=SimpleNamespace(name="h264"))
        audio = SimpleNamespace(rate=rate, channels=channels, duration=metadata_ticks,
                                time_base=Fraction(1, rate), codec_context=SimpleNamespace(name="aac"))
        calls = []

        class Container:
            streams = SimpleNamespace(video=[video], audio=[audio])

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def decode(self, stream=None, **select):
                if stream is video and not select:
                    calls.append("video")
                    return iter(range(frames))
                if stream is None and select == {"audio": 0}:
                    calls.append("audio")
                    return iter(SimpleNamespace(samples=s) for s in samples)
                raise AssertionError("unexpected track selection")

        path = Path("/synthetic/not-an-mp4.mp4")
        payload = b"in-memory hash fixture, not media"
        open_container = Mock(side_effect=lambda name: Container())
        with (patch.dict(sys.modules, {"av": SimpleNamespace(open=open_container)}),
              patch.object(Path, "open", return_value=io.BytesIO(payload)) as hash_input,
              patch.object(Path, "stat", return_value=SimpleNamespace(st_size=len(payload))) as stat_input):
            if error is not None:
                with self.assertRaisesRegex(ValueError, error):
                    smoke.media_census(path, size, seconds)
                hash_input.assert_not_called()
                stat_input.assert_not_called()
                return calls
            result = smoke.media_census(path, size, seconds)
        self.assertEqual(calls, ["video", "audio"])
        self.assertEqual([c.args for c in open_container.call_args_list], [(str(path),)] * 2)
        hash_input.assert_called_once_with("rb")
        stat_input.assert_called_once_with()
        self.assertEqual(result["sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(result["bytes"], len(payload))
        return result

    def test_historical_stereo_receipt_keeps_metadata_and_decoded_evidence(self):
        result = self.census(size="864x480", metadata_ticks=165333)
        self.assertEqual((result["frames"], result["fps"], result["audio_channels"], result["audio_rate"]),
                         (124, 24, 2, 32000))
        self.assertEqual(result["audio_samples_per_channel"], 165600)
        self.assertEqual(result["audio_duration_s"], 165333 / 32000)
        self.assertEqual(result["decoded_audio_duration_s"], 5.175)
        self.assertNotEqual(result["audio_duration_s"], result["decoded_audio_duration_s"])

    def test_supports_both_sample_rates_and_aligned_lengths(self):
        for seconds, size in ((5, "832x480"), (10, "1344x768")):
            for rate in (32000, 44100):
                with self.subTest(seconds=seconds, rate=rate):
                    count = round(Fraction(smoke.FRAMES[seconds] * rate, 24))
                    result = self.census(seconds=seconds, size=size, rate=rate, samples=(count, 1024))
                    self.assertEqual(result["audio_samples_per_channel"], count + 1024)
                    self.assertEqual(result["audio_duration_s"], count / rate)
                    self.assertEqual(result["decoded_audio_duration_s"], (count + 1024) / rate)

    def test_rejects_short_decode_with_plausible_metadata_and_codec(self):
        self.assertEqual(self.census(metadata_ticks=165333, samples=(1024,),
                                     error="Decoded stereo audio.*aligned video"), ["video", "audio"])

    def test_rejects_empty_audio_and_nonfinite_stream_duration(self):
        self.assertEqual(self.census(samples=(), error="decoded_samples must be a positive integer"),
                         ["video", "audio"])
        for ticks in (math.nan, math.inf, -math.inf, 0, -32000):
            with self.subTest(ticks=ticks):
                self.assertEqual(self.census(metadata_ticks=ticks, error="metadata duration.*finite and positive"),
                                 ["video", "audio"])

    def test_stereo_and_aligned_frame_guards_stay_in_force(self):
        self.assertEqual(self.census(channels=1, error="audio stereo metadata"), [])
        self.assertEqual(self.census(frames=123, error="actual aligned frame count"), ["video"])


if __name__ == "__main__":
    unittest.main()
