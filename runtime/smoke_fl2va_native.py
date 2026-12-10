#!/usr/bin/env python3
"""Submit one FL2VA request to the isolated 910A Omni backend and collect the clip.

Async /v1/videos client with stdlib only: POST multipart (prompt, geometry, step
table, dual shifts, two keyframe images), poll the job, download the media and
write a receipt with stage metrics. One attempt per invocation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path


def multipart(fields: dict[str, str], files: list[tuple[str, Path]]) -> tuple[bytes, str]:
    boundary = 'convrot-e2e-' + uuid.uuid4().hex
    out = bytearray()
    for name, value in fields.items():
        out += f'--{boundary}\r\n'.encode()
        out += f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        out += str(value).encode() + b'\r\n'
    for name, path in files:
        ctype = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
        out += f'--{boundary}\r\n'.encode()
        out += f'Content-Disposition: form-data; name="{name}"; filename="{path.name}"\r\n'.encode()
        out += f'Content-Type: {ctype}\r\n\r\n'.encode()
        out += path.read_bytes() + b'\r\n'
    out += f'--{boundary}--\r\n'.encode()
    return bytes(out), f'multipart/form-data; boundary={boundary}'


def post_json(url: str, body: bytes, ctype: str, timeout: float):
    request = urllib.request.Request(url, data=body, method='POST')
    request.add_header('Content-Type', ctype)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, json.loads(response.read().decode())


def get_json(url: str, timeout: float):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.status, json.loads(response.read().decode())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:28490')
    parser.add_argument('--model', default='fl2va-native')
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--first', required=True, type=Path)
    parser.add_argument('--last', required=True, type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--size', default='800x448')
    parser.add_argument('--num-frames', type=int, default=107)
    parser.add_argument('--fps', type=float, default=24.0)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--video-shift', type=float, default=12.0)
    parser.add_argument('--audio-shift', type=float, default=3.0)
    parser.add_argument('--seed', type=int, default=20261210)
    parser.add_argument('--poll-timeout', type=float, default=7200.0)
    parser.add_argument('--poll-interval', type=float, default=10.0)
    args = parser.parse_args()
    args.out_dir.mkdir(mode=0o700, exist_ok=True)
    report = {'schema': 'h3.convrot.e2e_fl2va_smoke/v1', 'base': args.base,
              'model': args.model, 'completed': False,
              'request': {'prompt': args.prompt, 'size': args.size, 'num_frames': args.num_frames,
                          'fps': args.fps, 'steps': args.steps, 'video_shift': args.video_shift,
                          'audio_shift': args.audio_shift, 'seed': args.seed}}
    started = time.time()
    fields = {
        'model': args.model,
        'prompt': args.prompt,
        'size': args.size,
        'num_frames': str(args.num_frames),
        'fps': str(args.fps),
        'num_inference_steps': str(args.steps),
        'guidance_scale': '1',
        'generate_sound': 'true',
        'flow_shift': str(args.video_shift),
        'seed': str(args.seed),
        'extra_params': json.dumps({'task': 'fl2va', 'audio_flow_shift': args.audio_shift}),
    }
    body, ctype = multipart(fields, [('input_references', args.first), ('input_references', args.last)])
    report['request_sha256'] = hashlib.sha256(body).hexdigest()
    try:
        status, created = post_json(args.base + '/v1/videos', body, ctype, timeout=120)
        report['submit_status'] = status
        report['submit_response'] = created
        job = created.get('id') or created.get('request_id') or created.get('task_id')
        if not job:
            raise SystemExit('no job id in response: ' + json.dumps(created)[:400])
        report['job_id'] = job
        deadline = time.time() + args.poll_timeout
        final = None
        while time.time() < deadline:
            time.sleep(args.poll_interval)
            try:
                _, status_obj = get_json(args.base + '/v1/videos/' + urllib.parse.quote(job, safe=''), timeout=60)
            except urllib.error.HTTPError as exc:
                report['poll_error'] = f'{exc.code}: {exc.read()[:200]!r}'
                continue
            report['last_status'] = status_obj.get('status')
            report['poll_updates'] = report.get('poll_updates', 0) + 1
            if status_obj.get('status') in ('completed', 'failed', 'cancelled'):
                final = status_obj
                break
        if final is None:
            raise SystemExit('poll timeout')
        report['final_status'] = final
        if final.get('status') != 'completed':
            raise SystemExit('job finished as ' + str(final.get('status')))
        media = args.out_dir / 'clip.mp4'
        with urllib.request.urlopen(args.base + '/v1/videos/' + urllib.parse.quote(job, safe='') + '/content',
                                    timeout=600) as response:
            data = response.read()
        media.write_bytes(data)
        report['media_bytes'] = len(data)
        report['media_sha256'] = hashlib.sha256(data).hexdigest()
        report['completed'] = True
        rc = 0
    except BaseException as exc:  # noqa: BLE001 - receipt must record failures
        import traceback
        report.update(error_type=type(exc).__name__, error=str(exc)[:2000],
                      traceback=traceback.format_exc()[-3000:])
        rc = 1
    report['wall_s'] = round(time.time() - started, 1)
    with (args.out_dir / 'receipt.json').open('w') as handle:
        handle.write(json.dumps(report, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({k: report.get(k) for k in ('completed', 'job_id', 'last_status', 'media_bytes', 'wall_s', 'error')}, sort_keys=True))
    return rc


if __name__ == '__main__':
    sys.exit(main())
