"""Repeat libx264/AAC muxing with the native-AV parameters used by decode_av_c140.py.

Diagnostic only: encode the same synthetic 107-frame clip in-process and in a
separate process, print SHA-256 and byte size; deterministic bytes show that
MP4 differences after identical inputs cannot come from the encoder.
"""
import av, hashlib, json, math, os, sys
from fractions import Fraction
import numpy as np

W, H, FPS, RATE, FRAMES, SAMPLES, CHANNELS = 800, 448, 24, 32000, 107, 142400, 2

def encode(out):
    rng = np.random.RandomState(1234)
    frames = (rng.rand(FRAMES, H, W, 3) * 255).astype(np.uint8)
    t = np.arange(SAMPLES) / RATE
    pcm = np.stack([0.2 * np.sin(2 * np.pi * 440 * t),
                    0.2 * np.sin(2 * np.pi * 660 * t)]).astype(np.float32)
    with av.open(out, mode='w', format='mp4',
                 options={'movie_timescale': str(math.lcm(FPS, RATE))}) as o:
        video = o.add_stream('libx264', rate=FPS)
        video.width, video.height, video.pix_fmt = W, H, 'yuv420p'
        video.codec_context.thread_count = 1
        video.options = {'crf': '18', 'preset': 'medium', 'bf': '0'}
        audio = o.add_stream('aac', rate=RATE)
        audio.layout, audio.bit_rate = 'stereo', 192000
        i = j = 0
        while i < FRAMES or j < SAMPLES:
            if i < FRAMES and (j == SAMPLES or i * RATE <= j * FPS):
                f = av.VideoFrame.from_ndarray(frames[i], format='rgb24')
                f.pts, f.time_base = i, Fraction(1, FPS)
                for p in video.encode(f):
                    o.mux(p)
                i += 1
            else:
                end = min(j + 1024, SAMPLES)
                f = av.AudioFrame.from_ndarray(np.ascontiguousarray(pcm[:, j:end]),
                                               format='fltp', layout='stereo')
                f.sample_rate, f.pts, f.time_base = RATE, j, Fraction(1, RATE)
                for p in audio.encode(f):
                    o.mux(p)
                j = end
        for s in (video, audio):
            for p in s.encode():
                o.mux(p)
    raw = open(out, 'rb').read()
    return dict(path=out, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())

if __name__ == '__main__':
    print(json.dumps(dict(pyav=str(av.__version__),
                          outputs=[encode(x) for x in sys.argv[1:]],
                          params=dict(codec='libx264', crf=18, preset='medium', bf=0,
                                      thread_count=1, pix_fmt='yuv420p',
                                      width=W, height=H, fps=FPS, frames=FRAMES,
                                      audio='aac', audio_hz=RATE, audio_bitrate=192000,
                                      channels=CHANNELS, samples=SAMPLES,
                                      frame_seed=1234, movie_timescale=96000)),
                sort_keys=True))
