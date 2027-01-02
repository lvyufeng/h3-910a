"""C169 media-tolerance measurement for the produced clip vs the pinned C140 clip.

This module is a pure measurement/reporting helper: it has no import-time
dependency on torch, torch_npu, the pinned runtime, or the device, and its
heavy imports (PyAV, NumPy) happen inside the decode functions.  It is used by
`c169_worker` only after the C168 numeric tolerance checks have already
passed.

The measurement is deliberately separate from policy: it records what changed
and whether the media is structurally identical.  Thresholds are emitted as a
*proposal* derived from the measurement plus the recorded C147/C146 evidence;
they are never applied as a gate here and are marked `binding=false`.  The
caller (C169) reports `Awaiting` until the user decides.
"""
from __future__ import annotations

import hashlib
import io
import json
import math

SCHEMA = 'h3.convrot.c169_media_tolerance/v1'
STATUS = 'Awaiting'
DISPOSITION = 'AWAITING_USER_MEDIA_TOLERANCE_DECISION'

# Evidence recorded before C169 (see the C169 issue-#30 preregistration and
# c147_4090_20261227/clip_compare.json, ts58_c146_20261210.json).
C147_AUDIO_MAX_ABS = 0.008973320946097374
C147_AUDIO_MEAN_ABS = 8.045735739869997e-05
C147_VIDEO_IDENTICAL = True
C146_PURE_DECODE_MAX_ABS = 250
C146_PURE_DECODE_MEAN_ABS = 4.284173542153427
C146_PURE_DECODE_FRAMES = 107

# Proposal headroom: a deterministic, visible policy choice, not a quality claim.
AUDIO_MAX_ABS_HEADROOM = 1.25
AUDIO_RELATIVE_RMS_HEADROOM = 1.25
VIDEO_PSNR_HEADROOM_DB = 3.0

# Container/codec/geometry metadata that must be exactly equal.  Bytes and
# bytes_sha256 are digests, not container/codec metadata, and are recorded
# separately.  rms_millidbfs_per_channel is content-dependent and recorded as
# a delta, not a structural equality.
STRUCTURAL_METADATA_KEYS = (
    'container', 'video_codec', 'audio_codec', 'width', 'height', 'frames',
    'fps_num', 'fps_den', 'audio_hz', 'channels', 'audio_samples',
    'video_end', 'audio_end', 'decode_errors',
)

AUDIO_PACKET = 1024
PSNR_PEAK = 255.0


class MediaStructuralError(RuntimeError):
    """Media is structurally wrong (not merely bit-different)."""


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canon(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':'))
            + '\n').encode()


def media_dict_sha256(media):
    return _sha(_canon(media))


def _num(value):
    """Convert numpy scalars to plain JSON-safe numbers and reject non-finite."""
    value = float(value)
    if not math.isfinite(value):
        raise MediaStructuralError('non-finite measurement value')
    return value


def _round_up(value, quantum):
    # The tiny epsilon keeps exact multiples (e.g. 0.0004 * 1.25) from
    # overshooting because of binary floating-point representation.
    return _num(round(math.ceil(float(value) / quantum - 1e-9) * quantum, 9))


def _round_down(value, quantum):
    return _num(round(math.floor(float(value) / quantum + 1e-9) * quantum, 9))


def _clock(pts, base, label):
    from fractions import Fraction
    if type(pts) is not int or base is None or Fraction(base) <= 0:
        raise MediaStructuralError(f'{label}: missing actual media clock')
    return pts * Fraction(base)


def _decode_clip(raw, expected, label):
    """Decode one MP4 byte string and verify its structure against `expected`.

    `expected` carries the container/codec/geometry fields from the pinned
    reference media dict.  Any structural mismatch or decode error raises
    MediaStructuralError; bit differences are not inspected here.
    """
    try:
        import av
        import numpy as np
        from fractions import Fraction
    except Exception as exc:  # pragma: no cover - device runtime provides these
        raise MediaStructuralError(f'{label}: decoder unavailable: {exc}') from exc

    try:
        container = av.open(io.BytesIO(raw), mode='r', format='mp4')
    except Exception as exc:
        raise MediaStructuralError(f'{label}: cannot open MP4: {exc}') from exc

    frames = []
    pcm_chunks = []
    visible = set()
    nvideo = 0
    samples = 0
    try:
        with container as media:
            if len(media.streams) != 2 or len(media.streams.video) != 1 \
                    or len(media.streams.audio) != 1:
                raise MediaStructuralError(
                    f'{label}: MP4 must contain exactly one video and one audio stream')
            v, a = media.streams.video[0], media.streams.audio[0]
            expected_layout = 'stereo' if int(expected['channels']) == 2 else str(expected['channels'])
            if (v.codec_context.name != expected['video_codec']
                    or (v.width, v.height) != (expected['width'], expected['height'])
                    or v.pix_fmt != 'yuv420p'
                    or v.average_rate != Fraction(expected['fps_num'], expected['fps_den'])
                    or a.codec_context.name != expected['audio_codec']
                    or (a.codec_context.sample_rate, a.codec_context.channels,
                        a.codec_context.layout.name)
                    != (expected['audio_hz'], expected['channels'], expected_layout)):
                raise MediaStructuralError(
                    f'{label}: unexpected actual MP4 codec, geometry or audio channel layout')
            if (not (_clock(v.start_time, v.time_base, label + ' video')
                     == _clock(a.start_time, a.time_base, label + ' audio') == 0)
                    or _clock(v.duration, v.time_base, label + ' video')
                    != Fraction(expected['frames'], expected['fps_num'])
                    or _clock(a.duration, a.time_base, label + ' audio')
                    != Fraction(expected['audio_samples'], expected['audio_hz'])):
                raise MediaStructuralError(
                    f'{label}: MP4 presentation clock differs from native output')
            for packet in media.demux(v, a):
                for frame in packet.decode():
                    if frame.is_corrupt:
                        raise MediaStructuralError(f'{label}: corrupt frame from reopened MP4')
                    clock = _clock(frame.pts, frame.time_base, label + ' frame')
                    if packet.stream.index == v.index:
                        if (nvideo >= expected['frames']
                                or clock != Fraction(nvideo, expected['fps_num'])
                                or (frame.width, frame.height)
                                != (expected['width'], expected['height'])):
                            raise MediaStructuralError(
                                f'{label}: decoded video frame count/PTS/extent mismatch')
                        array = frame.to_ndarray(format='rgb24')
                        if array.shape != (expected['height'], expected['width'], 3):
                            raise MediaStructuralError(
                                f'{label}: decoded RGB frame shape {array.shape} differs')
                        if int(array.max()) <= 16:
                            raise MediaStructuralError(f'{label}: blank decoded video frame')
                        visible.add(_sha(np.ascontiguousarray(array[::32, ::32]).tobytes()))
                        frames.append(array.astype(np.uint8, copy=True))
                        nvideo += 1
                    else:
                        if (clock != Fraction(samples, expected['audio_hz'])
                                or frame.sample_rate != expected['audio_hz']
                                or frame.layout.name != expected_layout
                                or frame.format.name != 'fltp'
                                or not (0 < frame.samples <= AUDIO_PACKET)
                                or samples + frame.samples
                                >= expected['audio_samples'] + AUDIO_PACKET):
                            raise MediaStructuralError(
                                f'{label}: decoded stereo discontinuity or unsupported AAC representation')
                        decoded = frame.to_ndarray()
                        if (decoded.shape != (expected['channels'], frame.samples)
                                or not bool(np.isfinite(decoded).all())):
                            raise MediaStructuralError(f'{label}: invalid decoded AAC samples')
                        pcm_chunks.append(decoded.astype(np.float32, copy=True))
                        samples += frame.samples
    except MediaStructuralError:
        raise
    except Exception as exc:
        raise MediaStructuralError(f'{label}: decode error: {type(exc).__name__}: {exc}') from exc

    if nvideo != expected['frames'] or len(visible) <= 1:
        raise MediaStructuralError(
            f'{label}: incomplete video (frames {nvideo}/{expected["frames"]}), '
            'or video does not advance')
    if not (expected['audio_samples'] <= samples
            < expected['audio_samples'] + AUDIO_PACKET):
        raise MediaStructuralError(
            f'{label}: incomplete audio ({samples} decoded samples, expected '
            f'{expected["audio_samples"]} + padding)')

    pcm = np.concatenate(pcm_chunks, axis=1) if pcm_chunks else np.empty((0, 0), np.float32)
    pcm = np.ascontiguousarray(pcm[:, :expected['audio_samples']], dtype=np.float32)
    if pcm.shape != (expected['channels'], expected['audio_samples']):
        raise MediaStructuralError(f'{label}: decoded PCM shape {pcm.shape} differs')
    frame_sha = [_sha(np.ascontiguousarray(frame).tobytes()) for frame in frames]
    array_sha = _sha(b''.join(np.ascontiguousarray(frame).tobytes() for frame in frames))
    pcm_sha = _sha(np.ascontiguousarray(pcm).tobytes())
    return dict(frames=frames, pcm=pcm, frame_sha256=frame_sha,
                array_sha256=array_sha, pcm_sha256=pcm_sha,
                raw_decoded_aac_samples=samples,
                decoded_aac_padding=samples - expected['audio_samples'])


def _expected_from_media(media, label='reference'):
    try:
        expected = {k: media[k] for k in (
            'video_codec', 'audio_codec', 'width', 'height', 'fps_num', 'fps_den',
            'audio_hz', 'channels', 'frames', 'audio_samples')}
    except (KeyError, TypeError) as exc:
        raise MediaStructuralError(f'{label}: media metadata missing {exc}') from exc
    return expected


def _compare_metadata(produced_media, reference_media):
    fields = {}
    errors = []
    for key in STRUCTURAL_METADATA_KEYS:
        got = produced_media.get(key) if isinstance(produced_media, dict) else None
        want = reference_media.get(key) if isinstance(reference_media, dict) else None
        equal = (got == want)
        fields[key] = dict(equal=equal, produced=got, reference=want)
        if not equal:
            errors.append(f'metadata {key}: produced={got!r} reference={want!r}')
    return fields, errors


def _video_compare(produced, reference):
    import numpy as np
    if len(produced['frames']) != len(reference['frames']):
        raise MediaStructuralError('produced/reference frame count differs')
    per_frame = []
    diff_sq = 0.0
    total_values = 0
    differing_values_total = 0
    max_abs_overall = 0
    for index, (got, want) in enumerate(zip(produced['frames'], reference['frames'])):
        if got.shape != want.shape or got.dtype != want.dtype:
            raise MediaStructuralError(f'frame {index}: shape/dtype differs')
        diff = np.abs(got.astype(np.int16) - want.astype(np.int16))
        max_abs = int(diff.max())
        differing_values = int((diff > 0).sum())
        frame_diff_sq = float((diff.astype(np.float64) ** 2).sum())
        mse = frame_diff_sq / diff.size
        psnr = None if mse == 0 else _num(10.0 * math.log10((PSNR_PEAK ** 2) / mse))
        per_frame.append(dict(
            frame=index,
            max_abs=max_abs,
            identical=(mse == 0),
            psnr=psnr,
            psnr_db=psnr,
            mse=_num(mse),
            mean_abs=_num(diff.mean()),
            differing_values=differing_values,
        ))
        diff_sq += frame_diff_sq
        total_values += diff.size
        differing_values_total += differing_values
        max_abs_overall = max(max_abs_overall, max_abs)
    differing = [r['frame'] for r in per_frame if r['differing_values']]
    psnrs = [r['psnr_db'] for r in per_frame if r['psnr_db'] is not None]
    return dict(
        frames=len(per_frame),
        frames_identical=len(per_frame) - len(differing),
        frames_differing=len(differing),
        first_differing_frame=(differing[0] if differing else None),
        max_abs_overall=max_abs_overall,
        differing_values_total=differing_values_total,
        total_values=total_values,
        mean_squared_error=_num(diff_sq / total_values) if total_values else 0.0,
        mean_psnr_db=(_num(sum(psnrs) / len(psnrs)) if psnrs else None),
        worst_frame_psnr_db=(min(psnrs) if psnrs else None),
        psnr_definition='10*log10(255^2 / MSE) over 8-bit RGB values; identical frames recorded as psnr=null and identical=true',
        per_frame=per_frame,
    )


def _audio_compare(produced_pcm, reference_pcm, produced_media, reference_media):
    import numpy as np
    if produced_pcm.shape != reference_pcm.shape:
        raise MediaStructuralError(
            f'produced/reference PCM shape differs: {produced_pcm.shape} vs {reference_pcm.shape}')
    diff = produced_pcm.astype(np.float64) - reference_pcm.astype(np.float64)
    ref = reference_pcm.astype(np.float64)
    diff_sq = float(np.sum(diff * diff))
    ref_sq = float(np.sum(ref * ref))
    max_abs = float(np.max(np.abs(diff)))
    rel_rms = None if ref_sq == 0 else _num(math.sqrt(diff_sq / ref_sq))
    per_channel = []
    for ch in range(int(reference_media['channels'])):
        d = diff[ch]
        r = ref[ch]
        d2 = float(np.sum(d * d))
        r2 = float(np.sum(r * r))
        per_channel.append(dict(
            channel=ch,
            max_abs=_num(np.max(np.abs(d))),
            relative_rms=(None if r2 == 0 else _num(math.sqrt(d2 / r2))),
            differing_samples=int(np.count_nonzero(d)),
        ))
    return dict(
        channels=int(reference_media['channels']),
        samples=int(reference_pcm.shape[1]),
        values=int(diff.size),
        max_abs=_num(max_abs),
        mean_abs=_num(np.mean(np.abs(diff))),
        relative_rms=rel_rms,
        rms_definition='sqrt(sum((produced-reference)^2)/sum(reference^2)) over all channels and samples in float64',
        differing_samples=int(np.count_nonzero(diff)),
        identical=bool(diff_sq == 0.0),
        per_channel=per_channel,
        rms_millidbfs_per_channel=dict(
            produced=produced_media.get('rms_millidbfs_per_channel'),
            reference=reference_media.get('rms_millidbfs_per_channel'),
        ),
    )


def _propose_thresholds(video, audio):
    """Emit a measurement-derived, non-binding threshold proposal.

    The rule is fixed here before the C169 run; the resulting numbers are
    evidence for the user, never an automatic Keep.
    """
    audio_max = max(C147_AUDIO_MAX_ABS,
                    _round_up(audio['max_abs'] * AUDIO_MAX_ABS_HEADROOM, 1e-6))
    audio_rel = _round_up(audio['relative_rms'] * AUDIO_RELATIVE_RMS_HEADROOM, 1e-6) \
        if audio['relative_rms'] is not None else None
    worst = video['worst_frame_psnr_db']
    psnr_floor = (_round_down(worst - VIDEO_PSNR_HEADROOM_DB, 0.1)
                  if worst is not None else None)
    return dict(
        status='PROPOSED_AWAITING_USER_DECISION',
        binding=False,
        verdict='Awaiting',
        note=('Proposal only.  C169 does not enforce these values and does not '
              'report Keep; the user must decide before any threshold becomes binding.'),
        rule=dict(
            audio_pcm_max_abs=('ceil(max(C147 reference-path repeat max_abs='
                               f'{C147_AUDIO_MAX_ABS!r}, {AUDIO_MAX_ABS_HEADROOM} * C169 '
                               'measured max_abs), 1e-6)'),
            audio_pcm_relative_rms=(f'ceil({AUDIO_RELATIVE_RMS_HEADROOM} * C169 measured '
                                    'relative_rms, 1e-6); no reference-hardware floor is '
                                    'available (C147 records absolute values only)'),
            video_frame_psnr_db=(f'floor(C169 worst-frame PSNR - {VIDEO_PSNR_HEADROOM_DB} dB, '
                                 '0.1) when any frame differs; no floor is derived from C146 '
                                 'because identical-latent pure decodes themselves differed on '
                                 f'{C146_PURE_DECODE_FRAMES}/{C146_PURE_DECODE_FRAMES} frames '
                                 f'(max abs {C146_PURE_DECODE_MAX_ABS}, mean abs '
                                 f'{C146_PURE_DECODE_MEAN_ABS})'),
            video_frame_max_abs='recorded only, no threshold proposed (C146 observed 250 = full uint8 range)',
            video_differing_frames='recorded only; user must decide whether to cap it',
        ),
        candidate=dict(
            audio_pcm_max_abs=dict(value=audio_max, unit='normalized float PCM',
                                   measured=audio['max_abs'], floor=C147_AUDIO_MAX_ABS),
            audio_pcm_relative_rms=dict(value=audio_rel,
                                        measured=audio['relative_rms']),
            video_frame_psnr_db=dict(value=psnr_floor, unit='dB',
                                     measured_worst_frame=worst,
                                     measured_mean=video['mean_psnr_db']),
            video_frame_max_abs=dict(value=None, measured=video['max_abs_overall']),
            video_differing_frames=dict(value=None, measured=video['frames_differing']),
        ),
        evidence=dict(
            c147=dict(
                source='c147_4090_20261227/clip_compare.json',
                note=('4090 reference path, same request twice: video bit-identical, '
                      'audio PCM not bit-identical; this is the reason a strict bitwise '
                      'clip gate is not a property of the reference hardware.'),
                audio_max_abs=C147_AUDIO_MAX_ABS,
                audio_mean_abs=C147_AUDIO_MEAN_ABS,
                video_identical=C147_VIDEO_IDENTICAL,
            ),
            c146=dict(
                source='ts58_c146_20261210.json',
                note=('910A video VAE pure decode of the same synthetic latent twice: '
                      'all frames differed, max abs 250, mean abs 4.284; video pixel '
                      'max-abs saturates and is not a useful low gate.'),
                pure_decode_max_abs=C146_PURE_DECODE_MAX_ABS,
                pure_decode_mean_abs=C146_PURE_DECODE_MEAN_ABS,
                pure_decode_frames=C146_PURE_DECODE_FRAMES,
            ),
            prior_receipts=dict(
                note=('C142/C163/C168 receipts kept container/codec/geometry metadata '
                      'equal to C140; only bytes/bytes_sha256 differed, and C163/C168 '
                      'audio rms_millidbfs_per_channel differed by about 0.02 dB.'),
                c142=dict(media_diff=['bytes', 'bytes_sha256']),
                c163=dict(media_diff=['bytes', 'bytes_sha256', 'rms_millidbfs_per_channel']),
                c168=dict(media_diff=['bytes', 'bytes_sha256', 'rms_millidbfs_per_channel']),
            ),
            c169_measurement=dict(
                audio_pcm_max_abs=audio['max_abs'],
                audio_pcm_relative_rms=audio['relative_rms'],
                video_max_abs_overall=video['max_abs_overall'],
                video_worst_frame_psnr_db=video['worst_frame_psnr_db'],
                video_mean_psnr_db=video['mean_psnr_db'],
                video_frames_differing=video['frames_differing'],
            ),
        ),
    )


def _result(*, produced_media, reference_media, produced_raw, reference_raw,
            errors, metadata_fields, decoded):
    structural_ok = not errors
    result = dict(
        schema=SCHEMA,
        verdict='AWAITING' if structural_ok else 'FAILED_STRUCTURAL',
        status=STATUS if structural_ok else 'FAILED_STRUCTURAL',
        disposition=DISPOSITION,
        binding=False,
        production_admitted=False,
        note=('C169 measures the produced clip against the pinned C140 clip. '
              'Structural equality is required; bit equality is not. Thresholds '
              'are a proposal for the user and remain non-binding.'),
        structural=dict(
            ok=structural_ok,
            errors=list(errors),
            metadata=metadata_fields,
            required_metadata_keys=list(STRUCTURAL_METADATA_KEYS),
        ),
        digests=dict(
            produced=dict(
                bytes=len(produced_raw),
                bytes_sha256=_sha(produced_raw),
                media_dict_sha256=media_dict_sha256(produced_media),
                decoded_video_array_sha256=(decoded['produced']['array_sha256']
                                            if decoded.get('produced') else None),
                decoded_pcm_sha256=(decoded['produced']['pcm_sha256']
                                    if decoded.get('produced') else None),
            ),
            reference=dict(
                bytes=len(reference_raw),
                bytes_sha256=_sha(reference_raw),
                media_dict_sha256=media_dict_sha256(reference_media),
                decoded_video_array_sha256=(decoded['reference']['array_sha256']
                                            if decoded.get('reference') else None),
                decoded_pcm_sha256=(decoded['reference']['pcm_sha256']
                                    if decoded.get('reference') else None),
            ),
        ),
        video=None,
        audio=None,
        thresholds=dict(
            status='PROPOSED_AWAITING_USER_DECISION',
            binding=False,
            verdict='Awaiting',
            note='No threshold is evaluated by C169; see proposal after a successful measurement.',
        ),
        decoder=dict(measurement='PyAV decode of both MP4 byte strings (produced and C140 reference)',
                     video_pixel_format='rgb24',
                     psnr_peak=PSNR_PEAK,
                     audio_packet_samples=AUDIO_PACKET),
    )
    return result


def compare_media_bytes(produced_raw, reference_raw, produced_media, reference_media, *,
                        expected_produced_sha256=None, expected_reference_sha256=None,
                        expected_reference_bytes=None):
    """Decode and compare two MP4 byte strings; return a JSON-safe evidence dict.

    Structural problems are collected in ``structural.errors`` and never raised
    as Python exceptions (decoder/runtime failures are captured there too), so
    the caller can persist the evidence and then fail loudly.
    """
    errors = []
    if not isinstance(produced_media, dict):
        errors.append('produced media metadata is not a dict')
        produced_media = {}
    if not isinstance(reference_media, dict):
        errors.append('reference media metadata is not a dict')
        reference_media = {}
    metadata_fields, meta_errors = _compare_metadata(produced_media, reference_media)
    errors.extend(meta_errors)

    for label, raw, media, exp_sha, exp_bytes in (
            ('produced', produced_raw, produced_media, expected_produced_sha256, None),
            ('reference', reference_raw, reference_media, expected_reference_sha256,
             expected_reference_bytes)):
        sha = _sha(raw)
        if media.get('bytes_sha256') != sha:
            errors.append(f'{label}: bytes_sha256 does not match the decoded file bytes')
        if media.get('bytes') != len(raw):
            errors.append(f'{label}: bytes does not match the decoded file size')
        if exp_sha is not None and sha != exp_sha:
            errors.append(f'{label}: file sha256 differs from the pinned digest')
        if exp_bytes is not None and len(raw) != exp_bytes:
            errors.append(f'{label}: file size differs from the pinned size')
        if media.get('model_media_verified') is not True:
            errors.append(f'{label}: model_media_verified is not true')
        if media.get('decode_errors') != 0:
            errors.append(f'{label}: decode_errors is not zero')

    decoded = {}
    if not errors:
        try:
            expected = _expected_from_media(reference_media, 'reference')
        except MediaStructuralError as exc:
            errors.append(str(exc))
            expected = None
        if expected is not None:
            for label, raw in (('produced', produced_raw), ('reference', reference_raw)):
                try:
                    decoded[label] = _decode_clip(raw, expected, label)
                except MediaStructuralError as exc:
                    errors.append(str(exc))
                except Exception as exc:  # defensive: decode path must fail loudly
                    errors.append(f'{label}: unexpected decode failure: '
                                  f'{type(exc).__name__}: {exc}')

    result = _result(produced_media=produced_media, reference_media=reference_media,
                     produced_raw=produced_raw, reference_raw=reference_raw,
                     errors=errors, metadata_fields=metadata_fields, decoded=decoded)
    if errors or set(decoded) != {'produced', 'reference'}:
        if not errors:
            errors.append('decode did not complete for both clips')
        result['structural']['ok'] = False
        result['structural']['errors'] = list(errors)
        result['verdict'] = 'FAILED_STRUCTURAL'
        result['status'] = 'FAILED_STRUCTURAL'
        return result

    try:
        video = _video_compare(decoded['produced'], decoded['reference'])
        audio = _audio_compare(decoded['produced']['pcm'], decoded['reference']['pcm'],
                               produced_media, reference_media)
    except MediaStructuralError as exc:
        result['structural']['ok'] = False
        result['structural']['errors'] = [str(exc)]
        result['verdict'] = 'FAILED_STRUCTURAL'
        result['status'] = 'FAILED_STRUCTURAL'
        return result
    except Exception as exc:
        result['structural']['ok'] = False
        result['structural']['errors'] = [f'comparison failure: {type(exc).__name__}: {exc}']
        result['verdict'] = 'FAILED_STRUCTURAL'
        result['status'] = 'FAILED_STRUCTURAL'
        return result

    result['video'] = video
    result['audio'] = audio
    result['thresholds'] = _propose_thresholds(video, audio)
    result['digests']['produced']['video_frame_sha256'] = decoded['produced']['frame_sha256']
    result['digests']['reference']['video_frame_sha256'] = decoded['reference']['frame_sha256']
    return result


def failure_result(error):
    """A JSON-safe result for a failure before compare_media_bytes could run."""
    return dict(
        schema=SCHEMA,
        verdict='FAILED_STRUCTURAL',
        status='FAILED_STRUCTURAL',
        disposition=DISPOSITION,
        binding=False,
        production_admitted=False,
        note='C169 media measurement could not read or decode the clips.',
        structural=dict(ok=False, errors=[str(error)], metadata={},
                        required_metadata_keys=list(STRUCTURAL_METADATA_KEYS)),
        digests={}, video=None, audio=None,
        thresholds=dict(status='PROPOSED_AWAITING_USER_DECISION', binding=False,
                        verdict='Awaiting',
                        note='No proposal: measurement failed structurally.'),
        decoder=dict(measurement='PyAV decode of both MP4 byte strings (produced and C140 reference)',
                     video_pixel_format='rgb24', psnr_peak=PSNR_PEAK,
                     audio_packet_samples=AUDIO_PACKET),
    )
