#!/usr/bin/env python3
"""Submit one bounded, pinned candidate request from the serving host.

Reuses the client multipart and asynchronous job contract. No retry or replay
of POST; loss of a reply means reconcile on the original server. Media is saved
only under the operator's private host run directory. A local MP4 stream census
is narrower than a deploy/quality/throughput receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
from urllib import parse, request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from video_job import NoRedirect, fetch_video, json_request, multipart, wait_for_job  # noqa: E402

LARRY_ALIAS = 'minimax-h3-larry-v4-600-ema-fl2va'
LARRY_RECOVERY_PORT = 28491
LARRY_RECOVERY_RUN = Path('/home/h3-variants-324-larry-scatter-run')

PROFILES = {
    'minimax-h3-turbo-fl2va-4-v10': (4, 6),
    'minimax-h3-turbo-fl2va-8-v12': (8, 12),
    'pika-h3-flex-fl2va-6': (6, 12),
    LARRY_ALIAS: (6, 12),
}
FPS = 24
# MiniMax H3 aligns the video VAE to 17n+5. Send the resolved frame count
# explicitly rather than treating the initial API metadata as a media receipt.
ALIGNED_FRAMES = {5: 124, 10: 243}


def fields(alias, prompt, seconds, size, seed):
    steps, shift = PROFILES[alias]
    return {
        'model': alias, 'prompt': prompt, 'seconds': seconds, 'size': size,
        'num_frames': ALIGNED_FRAMES[seconds], 'fps': FPS, 'aspect_ratio': '16:9',
        'guidance_scale': 1, 'flow_shift': shift, 'num_inference_steps': steps,
        'seed': seed, 'generate_sound': 'true', 'quality': 'lossless',
        'extra_params': json.dumps({'task':'t2va','audio_flow_shift':3}),
    }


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
        if (v.width, v.height, fps) != (width, height, FPS) or a.rate <= 0 or a.channels != 2 or a.duration is None:
            raise RuntimeError('decoded format does not match requested size, 24 fps and stereo')
        decoded_frames = sum(1 for _ in container.decode(v))
        if decoded_frames != frames or v.frames not in (0, frames):
            raise RuntimeError(f'expected {frames} aligned frames, decoded {decoded_frames}')
        result = {'frames': decoded_frames, 'width': v.width, 'height': v.height, 'fps': fps,
                  'audio_channels': a.channels, 'audio_rate': a.rate,
                  'audio_duration_s': float(a.duration * a.time_base),
                  'video_codec': v.codec_context.name, 'audio_codec': a.codec_context.name}
    with av.open(str(path), mode='r') as container:
        audio_samples = sum(frame.samples for frame in container.decode(audio=0))
        if audio_samples <= 0:
            raise RuntimeError('audio track could not be decoded')
        result['decoded_audio_samples_per_channel'] = audio_samples
        # AAC padding and the alignment remainder are not silence/quality tests.
        if abs(result['audio_duration_s']-frames/FPS) > 0.25:
            raise RuntimeError('stereo audio duration differs from the aligned video by over 250 ms')
    with path.open('rb') as file:
        result['sha256'] = hashlib.file_digest(file, 'sha256').hexdigest()
    result['bytes'] = path.stat().st_size
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expect-host', required=True, choices=('ascend88', 'ascend58'))
    p.add_argument('--port', required=True, type=int)
    p.add_argument('--out-root', required=True, type=Path)
    p.add_argument('--model', required=True, choices=PROFILES)
    p.add_argument('--prompt', required=True)
    p.add_argument('--size', choices=('864x480', '1344x768'), default='864x480')
    p.add_argument('--seconds', choices=(5, 10), type=int, default=5)
    p.add_argument('--seed', type=int, default=437)
    p.add_argument('--timeout', type=int, default=1200)
    p.add_argument('--wait-id', help='query an existing job; never submit')
    p.add_argument('--adapter', type=Path, help='use the exact server-local artifact for the dynamic route')
    a = p.parse_args()
    if socket.gethostname() != a.expect_host or sys.platform != 'linux' or not 28440 <= a.port <= 28549:
        p.error('only a loopback candidate on the named leased 910A test host')
    if a.model=='pika-h3-flex-fl2va-6' and ((a.expect_host,a.size,a.seconds,a.adapter)!=('ascend58','864x480',5,None) or a.port not in (28480,28482,28483)):
        p.error('Pika first candidate requires its exact private loopback endpoint, 864x480/5s, and its fixed resident adapter')
    if a.model == LARRY_ALIAS and (a.expect_host, a.port, a.out_root, a.size, a.seconds, a.adapter) != (
            'ascend58', LARRY_RECOVERY_PORT, LARRY_RECOVERY_RUN, '864x480', 5, None):
        p.error('Larry recovery requires its new private loopback endpoint and run root, 864x480/5s, and the resident bypass')
    prefix = Path('/data2' if a.expect_host=='ascend88' else '/home')
    out = a.out_root
    if (out.parent != prefix or not out.name.startswith('h3-variants-') or out.resolve() != out
            or not out.is_dir() or out.stat().st_uid != os.getuid() or out.stat().st_mode & 0o077
            or not 30 <= a.timeout <= 5400 or (out/'smoke.mp4').exists()):
        p.error('use an existing private run scratch and a fresh output')
    u = f'http://127.0.0.1:{a.port}/v1'
    client = request.build_opener(request.ProxyHandler({}), NoRedirect())
    started = time.monotonic(); os.umask(0o077)
    identity = json_request(client, u+'/models', timeout=10)
    if [x['id'] for x in identity['data']] != [a.model]:
        p.error('live model identity differs; no POST was sent')
    receipt = out/'submitted.json'
    request_fields = fields(a.model,a.prompt,a.seconds,a.size,a.seed)
    if a.adapter is not None:
        if a.adapter.resolve()!=a.adapter or not a.adapter.is_file() or a.adapter.is_symlink() or prefix not in a.adapter.parents:
            p.error('dynamic adapter must be an exact file on the served host')
        request_fields['lora']=json.dumps({'name':a.model,'path':str(a.adapter),'scale':1.0})
    body, kind = multipart(request_fields, [])
    if a.wait_id is None:
        # Commit the claim before a POST, preventing accidental replay after a
        # disconnected terminal. Report the original server identity via GET.
        with (out/'submission-attempted.json').open('x') as claim:
            json.dump({'model':a.model,'request_body_sha256':hashlib.sha256(body).hexdigest()},claim)
        submit = json_request(client, u+'/videos', timeout=40, data=body, content_type=kind)
        with receipt.open('x') as f:
            json.dump(submit,f)
        job_id = submit['id']
    else:
        job_id = a.wait_id
        if receipt.is_file() and json.loads(receipt.read_text()).get('id') != job_id:
            p.error('wait ID differs from the original submitted job')
    print(json.dumps({'scope':'private_candidate_job_id','job_id':job_id,'model':a.model}),flush=True)
    url=u+'/videos/'+parse.quote(job_id,safe='')
    final=wait_for_job(client,url,a.timeout,5)
    result={'scope':'candidate_av_smoke_not_quality_approval','job_id':job_id,'model':a.model,
            'expected_media':{'size':a.size,'frames':ALIGNED_FRAMES[a.seconds],'fps':FPS,'audio_channels':2},
            'mode':'resume_get_only' if a.wait_id is not None else 'original_submit',
            'ended':{k:final.get(k) for k in ('status','num_frames','fps','duration_s','inference_time_s','error')},
            'client_wait_wall_s':time.monotonic()-started}
    if final.get('status')=='completed':
        try:
            fetch_video(client,url,out/'smoke.mp4')
            result['probe']=media_census(out/'smoke.mp4', expected_size=a.size, expected_seconds=a.seconds)
        except Exception as exc:
            result['media_validation_error']=str(exc)
    print(json.dumps(result,sort_keys=True),flush=True)
    with (out/'smoke-receipt.json').open('x') as f:
        json.dump(result,f,sort_keys=True)
    return 0 if 'probe' in result else 1


if __name__=='__main__':
    raise SystemExit(main())
