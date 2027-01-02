#!/usr/bin/env python3
"""Local, no-device, no-PyAV/NumPy checks for the C169 media-tolerance module.

Run from the e2e directory:
    PYTHONPATH="$PWD:$PWD/.." python3 -B -S media_tolerance/test_c169_media_local.py

These checks cover the policy/metadata/serialization paths only.  The actual
decode/PSNR/relative-RMS comparison runs on the device (PyAV + NumPy) in
`c169_worker` and is not faked here.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent.parent))
import c169_media as m  # noqa: E402

BASE = dict(
    container='mp4', video_codec='h264', audio_codec='aac', width=800, height=448,
    frames=107, fps_num=24, fps_den=1, audio_hz=32000, channels=2,
    audio_samples=142400, video_end=[107, 24], audio_end=[142400, 32000],
    decode_errors=0, bytes=10, bytes_sha256='0' * 64, model_media_verified=True,
    rms_millidbfs_per_channel=[-40191, -40729],
)


def test_metadata():
    fields, errors = m._compare_metadata(dict(BASE), dict(BASE))
    assert not errors and all(v['equal'] for v in fields.values())
    bad = dict(BASE, audio_hz=16000)
    fields, errors = m._compare_metadata(bad, dict(BASE))
    assert any('audio_hz' in e for e in errors), errors
    assert fields['audio_hz']['equal'] is False
    print('ok metadata equality/inequality')


def test_digests():
    a = m.media_dict_sha256(dict(BASE))
    b = m.media_dict_sha256(dict(BASE))
    assert a == b and len(a) == 64
    print('ok media dict digest')


def test_proposal():
    video = dict(worst_frame_psnr_db=32.46, mean_psnr_db=40.0,
                 max_abs_overall=200, frames_differing=10)
    audio = dict(max_abs=0.002, relative_rms=0.0004)
    p = m._propose_thresholds(video, audio)
    assert p['status'] == 'PROPOSED_AWAITING_USER_DECISION'
    assert p['binding'] is False and p['verdict'] == 'Awaiting'
    # C147 floor wins when the measured audio delta is smaller.
    assert p['candidate']['audio_pcm_max_abs']['value'] == m.C147_AUDIO_MAX_ABS
    assert p['candidate']['audio_pcm_relative_rms']['value'] == 0.0005
    assert p['candidate']['video_frame_psnr_db']['value'] == 29.4
    # Above the C147 floor the measured value with headroom wins.
    audio2 = dict(max_abs=0.02, relative_rms=0.004)
    p2 = m._propose_thresholds(video, audio2)
    assert p2['candidate']['audio_pcm_max_abs']['value'] == 0.025
    assert p2['candidate']['audio_pcm_relative_rms']['value'] == 0.005
    # JSON-safe with strict allow_nan=False.
    json.dumps(p, allow_nan=False, sort_keys=True)
    print('ok threshold proposal (non-binding, C147 floor, headroom)')


def test_failure_paths():
    raw_p = b'not-a-real-mp4-produced'
    raw_r = b'not-a-real-mp4-reference'
    media = dict(BASE)
    for raw in (raw_p, raw_r):
        media['bytes'] = len(raw)
        media['bytes_sha256'] = hashlib.sha256(raw).hexdigest()
    # Equal metadata and self-consistent digests: decode is attempted and the
    # missing PyAV/NumPy (or invalid MP4 on the device) is captured structurally.
    out = m.compare_media_bytes(
        raw_p, raw_r, dict(media), dict(media),
        expected_produced_sha256=media['bytes_sha256'],
        expected_reference_sha256=media['bytes_sha256'],
        expected_reference_bytes=len(raw_r))
    assert out['structural']['ok'] is False
    assert out['verdict'] == 'FAILED_STRUCTURAL'
    assert out['structural']['errors'], out
    json.dumps(out, allow_nan=False, sort_keys=True)
    # A digest mismatch must also be structural, before any decode.
    bad = dict(media, bytes_sha256='f' * 64)
    out2 = m.compare_media_bytes(raw_p, raw_r, bad, dict(media),
                                 expected_reference_sha256=media['bytes_sha256'])
    assert out2['structural']['ok'] is False
    assert any('bytes_sha256' in e for e in out2['structural']['errors'])
    fail = m.failure_result('boom')
    assert fail['structural']['ok'] is False and fail['verdict'] == 'FAILED_STRUCTURAL'
    json.dumps(fail, allow_nan=False, sort_keys=True)
    print('ok structural failure paths and JSON safety')


if __name__ == '__main__':
    test_metadata()
    test_digests()
    test_proposal()
    test_failure_paths()
    print('all local C169 media-tolerance checks passed')
