#!/usr/bin/env python3
"""Submit one bounded T2VA candidate request from its private serving host.

The durable attempt and original POST response must agree before --wait-id
can write a new smoke receipt. It only issues GETs; omit request parameters
on resume to use the saved ones, or supply them as assertions. An uncertain
POST or a legacy/unlinked record is for read-only operator reconciliation,
not replay or new attestation. Media stays in the original private run.
A decoded stream census does not establish precision, quality or deployment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import sys
import time
from urllib import parse, request

if __package__:
    from .smoke_audio_extent import audio_extent
else:
    from smoke_audio_extent import audio_extent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from video_job import JobError, NoRedirect, TERMINAL, fetch_video, json_request, multipart, wait_for_job  # noqa: E402

LARRY_ALIAS = 'minimax-h3-larry-v4-600-ema-fl2va'
LARRY_RECOVERY_PORT = 28491
LARRY_RECOVERY_RUN = Path('/home/h3-variants-324-larry-scatter-run')
PIKA_ALIAS = 'pika-h3-flex-fl2va-6'
PREFIXES = {'ascend88': Path('/data2'), 'ascend58': Path('/home')}

PROFILES = {
    'minimax-h3-turbo-fl2va-4-v10': (4, 6),
    'minimax-h3-turbo-fl2va-8-v12': (8, 12),
    PIKA_ALIAS: (6, 12),
    LARRY_ALIAS: (6, 12),
}
FPS = 24
# MiniMax H3 aligns the video VAE to 17n+5; send the resolved count.
ALIGNED_FRAMES = {5: 124, 10: 243}
SIZES = ('864x480', '1344x768')
ATTEMPT_FILE = 'submission-attempted.json'
SUBMITTED_FILE = 'submitted.json'
RECORD_SCHEMA = 'h3_candidate_t2va_wire_v1'
ATTEMPT_LINK = '_h3_candidate_attempt_sha256'
RECORD_LIMIT = 1024**2
CONTENT_TYPE = re.compile(r'multipart/form-data; boundary=(h3-job-[0-9a-f]{32})')
SHA256 = re.compile(r'[0-9a-f]{64}')
JOB_ID = re.compile(r'video_gen_[0-9a-f]{32}')


def fields(alias, prompt, seconds, size, seed):
    if (not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode('utf-8')) > RECORD_LIMIT // 4
            or type(seconds) is not int or seconds not in ALIGNED_FRAMES or size not in SIZES
            or type(seed) is not int or not -(2**63) <= seed < 2**63):
        raise ValueError('Explicit bounded T2VA prompt, geometry and signed int64 seed required')
    steps, shift = PROFILES[alias]
    return {
        'model': alias, 'prompt': prompt, 'seconds': seconds, 'size': size,
        'num_frames': ALIGNED_FRAMES[seconds], 'fps': FPS, 'aspect_ratio': '16:9',
        'guidance_scale': 1, 'flow_shift': shift, 'num_inference_steps': steps,
        'seed': seed, 'generate_sound': 'true', 'quality': 'lossless',
        'extra_params': json.dumps({'task': 't2va', 'audio_flow_shift': 3}),
    }


def exact_form(args, *, prompt, seconds, size, seed, adapter, check_file):
    if args.model == PIKA_ALIAS and ((args.expect_host, size, seconds, adapter) != ('ascend58', '864x480', 5, None)
                                     or args.port not in (28480, 28482, 28483)):
        raise ValueError('Pika first candidate requires its exact private loopback endpoint, 864x480/5s, and fixed resident adapter')
    if args.model == LARRY_ALIAS and (args.expect_host, args.port, args.out_root, size, seconds, adapter) != (
            'ascend58', LARRY_RECOVERY_PORT, LARRY_RECOVERY_RUN, '864x480', 5, None):
        raise ValueError('Larry recovery requires its new private loopback endpoint and run root, 864x480/5s, and resident bypass')
    form = fields(args.model, prompt, seconds, size, seed)
    if adapter is not None:
        if (not adapter.is_absolute() or '..' in adapter.parts or PREFIXES[args.expect_host] not in adapter.parents
                or (check_file and (adapter.resolve() != adapter or not adapter.is_file() or adapter.is_symlink()))):
            raise ValueError('Dynamic adapter must be an exact file on the served host')
        # This is a client-side path/scale binding, not a loader/weight attestation.
        form['lora'] = json.dumps({'name': args.model, 'path': str(adapter), 'scale': 1.0})
    return form


def record_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_new_record(path, value):
    raw = record_bytes(value)
    if len(raw) > RECORD_LIMIT:
        raise ValueError(f'Record too large: {path.name}')
    with path.open('xb') as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return sha256(raw)


def read_record(path):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f'Duplicate key in original record: {path.name}')
            value[key] = item
        return value

    def opener(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    with open(path, 'rb', opener=opener) as handle:
        info = os.fstat(handle.fileno())
        if (not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= RECORD_LIMIT
                or info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise ValueError(f'Expected an owner-private, bounded original record: {path.name}')
        raw = handle.read(RECORD_LIMIT + 1)
    if len(raw) > RECORD_LIMIT:
        raise ValueError(f'Original record grew beyond the bound: {path.name}')
    value = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError(f'Expected original record object: {path.name}')
    return value, sha256(raw)


def check_response(response, form, *, job=None, terminal=False, created_at=None):
    ident = response.get('id') if isinstance(response, dict) else None
    if not isinstance(ident, str) or JOB_ID.fullmatch(ident) is None or (job is not None and ident != job):
        raise ValueError('Response ID differs from the original job or is missing/invalid')
    for key in ('model', 'prompt', 'size'):
        if response.get(key) != form[key]:
            raise ValueError(f'Response {key} differs from the original request or is missing')
    seconds = response.get('seconds')
    if type(seconds) not in (int, str) or str(seconds) != str(form['seconds']):
        raise ValueError('Response seconds differs from the original request or is missing')
    for key, types, expected in (
        ('num_frames', (int,), form['num_frames']), ('fps', (int, float), form['fps']),
        ('seed', (int,), form['seed']), ('quality', (str,), form['quality']), ('object', (str,), 'video'),
    ):
        reported = response.get(key)
        if reported is not None and (type(reported) not in types or reported != expected):
            raise ValueError(f'Response {key} differs from the original request')
    created = response.get('created_at')
    if created is not None and (type(created) is not int or created < 0):
        raise ValueError('Invalid response creation timestamp')
    if created_at is not None and created != created_at:
        raise ValueError('Response creation timestamp differs from the original job')
    allowed = TERMINAL if terminal else TERMINAL | {'queued', 'in_progress'}
    if not isinstance(response.get('status'), str) or response['status'] not in allowed:
        raise ValueError('Response status is invalid for this phase')
    return ident


def build_attempt(args, base):
    if args.prompt is None:
        raise ValueError('A fresh attempt requires --prompt')
    form = exact_form(args, prompt=args.prompt, seconds=5 if args.seconds is None else args.seconds,
                      size='864x480' if args.size is None else args.size, seed=437 if args.seed is None else args.seed,
                      adapter=args.adapter, check_file=True)
    payload, content_type = multipart(form, [])
    boundary = CONTENT_TYPE.fullmatch(content_type)
    if boundary is None or any(boundary[1] in str(value) for value in form.values()):
        raise ValueError('Invalid multipart boundary or request collision; no POST attempted')
    attempt = {'schema': RECORD_SCHEMA, 'host': args.expect_host, 'endpoint': base,
               'run_root': str(args.out_root), 'model': args.model, 'fields': form,
               'adapter_path': str(args.adapter) if args.adapter is not None else None,
               'content_type': content_type, 'request_body_sha256': sha256(payload)}
    return attempt, payload


def original_request(args, base):
    attempt, attempt_sha = read_record(args.out_root / ATTEMPT_FILE)
    saved, _ = read_record(args.out_root / SUBMITTED_FILE)
    if attempt.get('schema') != RECORD_SCHEMA or saved.get(ATTEMPT_LINK) != attempt_sha:
        raise ValueError('GET-only resume requires the linked original attempt and POST response; legacy/unlinked records cannot attest it')
    if (attempt.get('host'), attempt.get('endpoint'), attempt.get('model'), attempt.get('run_root')) != (
            args.expect_host, base, args.model, str(args.out_root)):
        raise ValueError('Original attempt host, endpoint, model or run root differs')
    body_sha, content_type = attempt.get('request_body_sha256'), attempt.get('content_type')
    if not isinstance(body_sha, str) or SHA256.fullmatch(body_sha) is None or not isinstance(content_type, str) or CONTENT_TYPE.fullmatch(content_type) is None:
        raise ValueError('Original attempt is missing a valid wire digest or content type')
    form, adapter_path = attempt.get('fields'), attempt.get('adapter_path')
    if not isinstance(form, dict) or 'adapter_path' not in attempt or (adapter_path is not None and not isinstance(adapter_path, str)):
        raise ValueError('Original attempt is missing its request fields or adapter mode')
    adapter = Path(adapter_path) if adapter_path is not None else None
    canonical = exact_form(args, prompt=form.get('prompt'), seconds=form.get('seconds'), size=form.get('size'),
                           seed=form.get('seed'), adapter=adapter, check_file=False)
    if record_bytes(form) != record_bytes(canonical) or (adapter is not None and str(adapter) != adapter_path):
        raise ValueError('Original fields differ from the exact T2VA profile')
    job = check_response(saved, form, job=args.wait_id)
    for key in ('prompt', 'seconds', 'size', 'seed'):
        asserted = getattr(args, key)
        if asserted is not None and asserted != form[key]:
            raise ValueError(f'Resume {key} differs from the original request')
    if args.adapter is not None and args.adapter != adapter:
        raise ValueError('Resume adapter differs from the original request')
    return attempt, attempt_sha, saved, job


def media_census(path, *, expected_size, expected_seconds):
    import av

    width, height = (int(x) for x in expected_size.split('x'))
    frames = ALIGNED_FRAMES[expected_seconds]
    with av.open(str(path), mode='r') as container:
        video, audio = list(container.streams.video), list(container.streams.audio)
        if len(video) != 1 or len(audio) != 1:
            raise RuntimeError('expected one video and one generated audio stream')
        v, a = video[0], audio[0]
        fps = float(v.average_rate or 0)
        if (v.width, v.height, fps) != (width, height, FPS) or a.rate <= 0 or a.channels != 2 or a.duration is None or a.time_base is None:
            raise RuntimeError('decoded format does not match requested size, 24 fps and stereo')
        decoded_frames = sum(1 for _ in container.decode(v))
        if decoded_frames != frames or v.frames not in (0, frames):
            raise RuntimeError(f'expected {frames} aligned frames, decoded {decoded_frames}')
        result = {'frames': decoded_frames, 'width': v.width, 'height': v.height, 'fps': fps,
                  'audio_channels': a.channels, 'audio_rate': a.rate,
                  'audio_duration_s': float(a.duration * a.time_base),
                  'video_codec': v.codec_context.name, 'audio_codec': a.codec_context.name}
    with av.open(str(path), mode='r') as container:
        samples = sum(frame.samples for frame in container.decode(audio=0))
    try:
        result['decoded_audio_duration_s'] = audio_extent(
            frames=decoded_frames, fps=fps, sample_rate=result['audio_rate'],
            metadata_seconds=result['audio_duration_s'], decoded_samples=samples,
        )
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    result['decoded_audio_samples_per_channel'] = samples
    with path.open('rb') as file:
        result['sha256'] = hashlib.file_digest(file, 'sha256').hexdigest()
    result['bytes'] = path.stat().st_size
    return result


def run_attempt(args, base, attempt, *, recovered, payload):
    out = args.out_root
    client = request.build_opener(request.ProxyHandler({}), NoRedirect())
    models = json_request(client, base+'/models', timeout=10).get('data')
    if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict) or models[0].get('id') != args.model:
        raise ValueError('Live served-model identity differs; no POST was sent')
    form = attempt['fields']
    started = time.monotonic()
    if recovered is not None:
        attempt_sha, submit, job = recovered
    else:
        if payload is None:
            raise ValueError('Missing original POST body')
        attempt_sha = write_new_record(out / ATTEMPT_FILE, attempt)
        try:
            submit = json_request(client, base+'/videos', timeout=40, data=payload, content_type=attempt['content_type'])
            job = check_response(submit, form)
            # Keep the response ID at top level for existing audit consumers.
            write_new_record(out / SUBMITTED_FILE, {**submit, ATTEMPT_LINK: attempt_sha})
        except (JobError, OSError, ValueError) as exc:
            raise ValueError(f'Original POST not durably acknowledged; retain the attempt and never replay: {exc}') from exc
    print(json.dumps({'scope': 'private_candidate_job_id', 'job_id': job, 'model': args.model}), flush=True)
    url = base+'/videos/'+parse.quote(job, safe='')
    final = wait_for_job(client, url, args.timeout, 5)
    check_response(final, form, job=job, terminal=True, created_at=submit.get('created_at'))
    result = {
        'scope': 'candidate_av_smoke_not_quality_approval', 'job_id': job, 'model': args.model,
        'expected_media': {'size': form['size'], 'frames': form['num_frames'], 'fps': FPS, 'audio_channels': 2},
        'mode': 'resume_get_only' if recovered is not None else 'original_submit',
        'ended': {k: final.get(k) for k in ('id', 'model', 'status', 'num_frames', 'fps', 'duration_s', 'inference_time_s', 'error')},
        'client_wait_wall_s': time.monotonic()-started,
        'client_wall_scope': 'resume_wait_only' if recovered is not None else 'post_and_wait',
        'attempt_sha256': attempt_sha, 'request_body_sha256': attempt['request_body_sha256'],
        'request_fields_sha256': sha256(record_bytes(form)),
    }
    if final['status'] == 'completed':
        try:
            fetch_video(client, url, out/'smoke.mp4')
            result['probe'] = media_census(out/'smoke.mp4', expected_size=form['size'], expected_seconds=form['seconds'])
        except Exception as exc:
            result['media_validation_error'] = str(exc)
    write_new_record(out/'smoke-receipt.json', result)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if 'probe' in result else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expect-host', required=True, choices=PREFIXES)
    p.add_argument('--port', required=True, type=int)
    p.add_argument('--out-root', required=True, type=Path)
    p.add_argument('--model', required=True, choices=PROFILES)
    p.add_argument('--prompt', help='required for a fresh request; optional original-value assertion on resume')
    p.add_argument('--size', choices=SIZES, help='fresh default: 864x480; original value on resume')
    p.add_argument('--seconds', choices=tuple(ALIGNED_FRAMES), type=int, help='fresh default: 5; original value on resume')
    p.add_argument('--seed', type=int, help='fresh default: 437; original value on resume')
    p.add_argument('--timeout', type=int, default=1200)
    p.add_argument('--wait-id', help='original saved job ID; GET only, never submit')
    p.add_argument('--adapter', type=Path, help='server-local dynamic adapter; optional original-path assertion on resume')
    a = p.parse_args(argv)
    if socket.gethostname() != a.expect_host or sys.platform != 'linux' or not 28440 <= a.port <= 28549:
        p.error('Only a loopback candidate on the named leased 910A test host')
    out = a.out_root
    base = f'http://127.0.0.1:{a.port}/v1'
    prefix = PREFIXES[a.expect_host]
    resume = a.wait_id is not None
    try:
        if (out.parent != prefix or not out.name.startswith('h3-variants-') or out.resolve() != out
                or not out.is_dir() or out.stat().st_uid != os.getuid() or out.stat().st_mode & 0o077
                or not 30 <= a.timeout <= 5400):
            raise ValueError('Use an existing owner-private run scratch and a bounded timeout')
        if any(f.exists() or f.is_symlink() for f in (out/'smoke.mp4', out/'smoke-receipt.json')):
            raise ValueError('Existing smoke outputs are never overwritten')
        if resume:
            if JOB_ID.fullmatch(a.wait_id) is None:
                raise ValueError('Expected the exact original async job ID')
            attempt, attempt_sha, submit, job = original_request(a, base)
            recovered, payload = (attempt_sha, submit, job), None
        else:
            if any(f.exists() or f.is_symlink() for f in (out/ATTEMPT_FILE, out/SUBMITTED_FILE)):
                raise ValueError('Original submission evidence exists; do not replay POST')
            attempt, payload = build_attempt(a, base)
            recovered = None
    except (OSError, ValueError, JobError) as exc:
        p.error(str(exc))
    old_mask = os.umask(0o077)
    try:
        return run_attempt(a, base, attempt, recovered=recovered, payload=payload)
    except (OSError, ValueError, JobError) as exc:
        p.error(str(exc))
    finally:
        os.umask(old_mask)


if __name__ == '__main__':
    raise SystemExit(main())
