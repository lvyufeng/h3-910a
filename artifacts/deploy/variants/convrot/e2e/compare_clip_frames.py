"""Compare decoded video frames and audio PCM of native-AV MP4 clips.

Run on ts-58 with the private PyAV/numpy runtime, e.g.
  PATH=.../venv/bin:$PATH PYTHONPATH=.../site:.../omni .../venv/bin/python compare_clip_frames.py \
      clipA.mp4 clipB.mp4 [clipC.mp4 ...]
Outputs a JSON evidence document to stdout. This is a diagnostic byte/content
comparison only; it makes no quality or acceptance claim.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import time
from itertools import combinations

import av
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest(), os.path.getsize(path)


def decode(path):
    c = av.open(path)
    v = c.streams.video[0]
    vinfo = dict(video_codec=v.codec_context.name, width=v.width, height=v.height,
                 fps=str(v.average_rate))
    frames = [f.to_ndarray(format='rgb24') for f in c.decode(v)]
    c.close()
    c = av.open(path)
    a = c.streams.audio[0]
    ainfo = dict(audio_codec=a.codec_context.name,
                 sample_rate=a.codec_context.sample_rate,
                 channels=a.codec_context.channels)
    pcm = [f.to_ndarray().astype(np.float32) for f in c.decode(a)]
    c.close()
    pcm = np.concatenate(pcm, axis=1) if pcm else np.empty((0, 0), np.float32)
    return dict(
        **vinfo, **ainfo, frames=len(frames),
        frame_sha256=[hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in frames],
        pcm=pcm,
        pcm_sha256=hashlib.sha256(np.ascontiguousarray(pcm).tobytes()).hexdigest(),
        frames_data=frames,
    )


def main():
    if len(sys.argv) < 3:
        raise SystemExit('usage: compare_clip_frames.py clipA clipB [clipC ...]')
    paths = sys.argv[1:]
    raw = {}
    meta = {}
    for p in paths:
        d = decode(p)
        sha, size = digest(p)
        raw[p] = d
        meta[p] = {k: v for k, v in d.items() if k not in ('pcm', 'frames_data')}
        meta[p].update(path=p, clip_sha256=sha, clip_bytes=size)
    pairs = []
    for x, y in combinations(paths, 2):
        ax, ay = raw[x], raw[y]
        per_frame = []
        for i, (u, v) in enumerate(zip(ax['frames_data'], ay['frames_data'])):
            if u.shape != v.shape or u.dtype != v.dtype:
                per_frame.append(dict(index=i, shape_mismatch=True))
                continue
            d = np.abs(u.astype(np.int16) - v.astype(np.int16))
            per_frame.append(dict(index=i, max_abs=int(d.max()),
                                  mean_abs=float(d.mean()),
                                  differing_values=int((d > 0).sum())))
        diffs = [r for r in per_frame if not r.get('shape_mismatch') and r.get('differing_values', 0)]
        frames_identical = sum(1 for u, v in zip(ax['frame_sha256'], ay['frame_sha256']) if u == v)
        first_diff = next((i for i, (u, v) in enumerate(
            zip(ax['frame_sha256'], ay['frame_sha256'])) if u != v), None)
        row = dict(
            a=paths.index(x), b=paths.index(y), a_path=x, b_path=y,
            video=dict(
                a_frames=ax['frames'], b_frames=ay['frames'],
                a_shape=list(ax['frames_data'][0].shape) if ax['frames_data'] else None,
                b_shape=list(ay['frames_data'][0].shape) if ay['frames_data'] else None,
                frames_identical=frames_identical,
                first_differing_frame=first_diff,
                first_diff_max_abs=diffs[0]['max_abs'] if diffs else 0,
                first_diff_mean_abs=diffs[0]['mean_abs'] if diffs else 0.0,
                first_diff_values=diffs[0]['differing_values'] if diffs else 0,
                max_abs_overall=max((r['max_abs'] for r in diffs), default=0),
                mean_abs_overall=(float(np.mean(np.stack(
                    [np.abs(ax['frames_data'][i].astype(np.int16) -
                            ay['frames_data'][i].astype(np.int16)) for i in range(len(ax['frames_data']))])))
                    if ax['frames_data'] and len(ax['frames_data']) == len(ay['frames_data']) else None),
                per_frame=per_frame,
            ),
            audio=dict(
                a_samples=int(ax['pcm'].shape[1]), b_samples=int(ay['pcm'].shape[1]),
                a_shape=list(ax['pcm'].shape), b_shape=list(ay['pcm'].shape),
                a_sha256=ax['pcm_sha256'], b_sha256=ay['pcm_sha256'],
                samples_identical=bool(ax['pcm'].shape == ay['pcm'].shape
                                       and np.array_equal(ax['pcm'], ay['pcm'])),
                max_abs_diff=(float(np.max(np.abs(ax['pcm'] - ay['pcm'])))
                              if ax['pcm'].shape == ay['pcm'].shape else None),
                differing_samples=(int(np.count_nonzero(ax['pcm'] != ay['pcm']))
                                   if ax['pcm'].shape == ay['pcm'].shape else None),
            ),
        )
        pairs.append(row)
    out = dict(
        schema='h3.convrot.clip_compare/v1',
        host=socket.gethostname(), pyav=str(av.__version__), numpy=str(np.__version__),
        recorded_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        clips=meta, pairs=pairs,
    )
    json.dump(out, sys.stdout, allow_nan=False, sort_keys=True)
    sys.stdout.write('\n')


if __name__ == '__main__':
    main()
