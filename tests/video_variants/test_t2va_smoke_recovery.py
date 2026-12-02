"""CPU-only tests of the isolated T2VA POST/GET record contract."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from email import policy
from email.parser import BytesParser
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from runtime import smoke_h3_variant as smoke

HOST = 'ascend58'
PORT = '28473'
BASE = f'http://127.0.0.1:{PORT}/v1'
TURBO4 = 'minimax-h3-turbo-fl2va-4-v10'
TURBO8 = 'minimax-h3-turbo-fl2va-8-v12'
JOB = 'video_gen_' + '1' * 32
OTHER_JOB = 'video_gen_' + '2' * 32
PROMPT = '一只蓝色杯子；spoon clink'


class StubTransport:
    """Pass only in-memory replies to the real HTTP Request/wait helpers."""

    def __init__(self):
        self.calls = []
        self.post_reply = None
        self.final_reply = None
        self.final_http = None
        self.on_post = None
        self.base = BASE
        self.model = TURBO4

    def open(self, req, timeout):
        call = req.get_method(), req.full_url
        self.calls.append(call)
        if call == ('GET', self.base + '/models'):
            reply = {'data': [{'id': self.model}]}
        elif call == ('POST', self.base + '/videos'):
            if self.on_post is not None:
                self.on_post(req)
            if isinstance(self.post_reply, Exception):
                raise self.post_reply
            reply = self.post_reply
        elif call == ('GET', self.base + '/videos/' + JOB):
            reply = self.final_reply
            if self.final_http is not None:
                raise HTTPError(req.full_url, self.final_http, 'synthetic', None, BytesIO(json.dumps(reply).encode()))
        else:
            raise AssertionError(f'Unexpected stub request: {call}')
        return BytesIO(json.dumps(reply).encode())


class T2VASmokeRecoveryTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.prefix = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.out = self.prefix / 'h3-variants-r8-stub'
        self.out.mkdir(mode=0o700)
        self.attempt = self.out / smoke.ATTEMPT_FILE
        self.ack = self.out / smoke.SUBMITTED_FILE
        self.receipt = self.out / 'smoke-receipt.json'
        self.adapter = self.prefix / 'adapter.safetensors'
        self.adapter.touch()
        self.transport = StubTransport()
        stack.enter_context(patch.object(smoke.socket, 'gethostname', return_value=HOST))
        stack.enter_context(patch.dict(smoke.PREFIXES, {HOST: self.prefix}))
        stack.enter_context(patch.object(smoke.request, 'build_opener', return_value=self.transport))
        self.fetch = stack.enter_context(patch.object(smoke, 'fetch_video'))
        self.probe = stack.enter_context(patch.object(smoke, 'media_census', return_value={'synthetic_only': True}))

    def run_cli(self, args, *, error=None, out=None, port=PORT, model=TURBO4):
        flags = ['--expect-host', HOST, '--port', port, '--out-root', str(out or self.out), '--model', model, *args]
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as errors:
            if error is None:
                return smoke.main(flags)
            with self.assertRaises(SystemExit) as cm:
                smoke.main(flags)
        self.assertEqual(cm.exception.code, 2)
        self.assertRegex(errors.getvalue(), error)

    def fresh(self, *args, **kwargs):
        return self.run_cli(['--prompt', PROMPT, *args], **kwargs)

    def resume(self, *args, job=JOB, **kwargs):
        return self.run_cli(['--wait-id', job, *args], **kwargs)

    @staticmethod
    def response(status='queued', *, model=TURBO4, seconds=10, size='1344x768'):
        # Native's stored response has string seconds and optional float FPS.
        return {'id': JOB, 'model': model, 'prompt': PROMPT, 'status': status,
                'seconds': str(seconds), 'size': size, 'num_frames': {5: 124, 10: 243}[seconds],
                'fps': 24.0, 'object': 'video', 'quality': 'lossless', 'created_at': 100}

    def capture_original(self):
        self.transport.post_reply = self.response()
        self.transport.final_reply = {}
        self.transport.final_http = 404
        self.fresh('--seconds', '10', '--size', '1344x768', '--seed', '324', '--adapter', str(self.adapter),
                   error='HTTP 404')
        self.assertFalse(self.receipt.exists())
        self.transport.final_http = None
        self.transport.calls.clear()
        return self.attempt.read_bytes(), self.ack.read_bytes()

    def test_fresh_wire_defaults_are_separate_for_each_candidate(self):
        for model, port, steps, shift in ((TURBO4, '28473', 4, 6), (TURBO8, '28472', 8, 12),
                                          (smoke.PIKA_ALIAS, '28483', 6, 12), (smoke.LARRY_ALIAS, '28491', 6, 12)):
            with self.subTest(model=model):
                out = self.prefix / ('h3-variants-' + model)
                out.mkdir(mode=0o700)
                self.transport.base = f'http://127.0.0.1:{port}/v1'
                self.transport.model = model
                self.transport.post_reply = self.response(model=model, seconds=5, size='864x480')
                self.transport.final_reply = self.response('completed', model=model, seconds=5, size='864x480')
                self.transport.calls.clear()
                args = ['--adapter', str(self.adapter)] if model in (TURBO4, TURBO8) else []
                self.transport.on_post = lambda request: self.check_wire(request, out, model, steps, shift, self.adapter if args else None)
                with patch.object(smoke, 'LARRY_RECOVERY_RUN', out):
                    self.assertEqual(self.fresh(*args, out=out, model=model, port=port), 0)
                a = json.loads((out / smoke.SUBMITTED_FILE).read_bytes())
                r = json.loads((out / self.receipt.name).read_bytes())
                self.assertEqual(a['id'], JOB)
                self.assertEqual(a[smoke.ATTEMPT_LINK], smoke.sha256((out / smoke.ATTEMPT_FILE).read_bytes()))
                self.assertEqual((r['job_id'], r['model'], r['client_wall_scope']), (JOB, model, 'post_and_wait'))
                self.assertEqual([verb for verb, _ in self.transport.calls], ['GET', 'POST', 'GET'])

    def check_wire(self, req, out, model, steps, shift, adapter):
        path = out / smoke.ATTEMPT_FILE
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        claim = json.loads(path.read_bytes())
        self.assertEqual(claim['request_body_sha256'], smoke.sha256(req.data))
        self.assertEqual(claim['content_type'], req.get_header('Content-type'))
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {claim['content_type']}\r\nMIME-Version: 1.0\r\n\r\n".encode() + req.data)
        parts = list(message.iter_parts())
        self.assertTrue(parts)
        self.assertTrue(all(part.get_filename() is None for part in parts))
        parsed = {part.get_param('name', header='content-disposition'): part.get_payload(decode=True).decode() for part in parts}
        self.assertEqual(len(parts), len(parsed))
        self.assertEqual(parsed, {k: str(v) for k, v in claim['fields'].items()})
        self.assertEqual((parsed['model'], parsed['prompt'], parsed['seconds'], parsed['num_frames'], parsed['seed']),
                         (model, PROMPT, '5', '124', '437'))
        self.assertEqual((parsed['num_inference_steps'], parsed['flow_shift'], parsed['generate_sound']), (str(steps), str(shift), 'true'))
        self.assertEqual(json.loads(parsed['extra_params']), {'task': 't2va', 'audio_flow_shift': 3})
        if adapter:
            self.assertEqual(json.loads(parsed['lora']), {'name': model, 'path': str(adapter), 'scale': 1.0})
        else:
            self.assertNotIn('lora', parsed)

    def test_resume_is_get_only_and_uses_exact_original_dimensions(self):
        original, ack = self.capture_original()
        self.transport.final_reply = self.response('completed')
        with patch.object(smoke, 'multipart', side_effect=AssertionError('resume must not rebuild the body')):
            self.assertEqual(self.resume(), 0)
        self.assertEqual(self.transport.calls, [('GET', BASE + '/models'), ('GET', BASE + '/videos/' + JOB)])
        self.fetch.assert_called_once_with(self.transport, BASE + '/videos/' + JOB, self.out / 'smoke.mp4')
        self.probe.assert_called_once_with(self.out / 'smoke.mp4', expected_size='1344x768', expected_seconds=10)
        r = json.loads(self.receipt.read_bytes())
        self.assertEqual(r['expected_media'], {'size': '1344x768', 'frames': 243, 'fps': 24, 'audio_channels': 2})
        self.assertEqual((r['mode'], r['client_wall_scope']), ('resume_get_only', 'resume_wait_only'))
        self.assertEqual(r['attempt_sha256'], smoke.sha256(original))
        self.assertEqual(r['request_body_sha256'], json.loads(original)['request_body_sha256'])
        self.assertEqual((self.attempt.read_bytes(), self.ack.read_bytes()), (original, ack))

    def test_explicit_resume_parameters_and_endpoint_are_assertions(self):
        self.capture_original()
        for options, error in ((('--prompt', 'changed'), 'Resume prompt'), (('--size', '864x480'), 'Resume size'),
                               (('--seed', '325'), 'Resume seed'), (('--seconds', '5'), 'Resume seconds'),
                               (('--adapter', str(self.prefix / 'another.safetensors')), 'Resume adapter')):
            with self.subTest(options=options):
                self.resume(*options, error=error)
        self.resume(port='28474', error='endpoint')
        self.resume(model=TURBO8, error='model')
        self.resume(job=OTHER_JOB, error='Response ID')
        self.resume(job='../other', error='exact original async job ID')
        self.assertFalse(self.transport.calls)
        self.transport.final_reply = self.response('completed')
        self.assertEqual(self.resume('--adapter', str(self.adapter), '--seed', '324', '--prompt', PROMPT,
                                     '--seconds', '10', '--size', '1344x768'), 0)

    def test_missing_or_legacy_records_cannot_attest_or_send_again(self):
        self.resume(error=smoke.ATTEMPT_FILE)
        self.ack.touch(mode=0o600)
        self.ack.write_bytes(smoke.record_bytes(self.response()))
        # A legacy ack on its own must block fresh even if no attempt marker exists.
        self.fresh(error='Original submission evidence exists')
        self.attempt.touch(mode=0o600)
        self.attempt.write_bytes(smoke.record_bytes({'model': TURBO4, 'request_body_sha256': 'a' * 64}))
        self.resume(error='legacy/unlinked')
        self.assertFalse(self.transport.calls)
        self.assertFalse(self.receipt.exists())

    def test_lost_post_retains_marker_and_never_replays(self):
        self.transport.post_reply = TimeoutError('synthetic lost acknowledgement')
        self.fresh(error='retain the attempt and never replay')
        self.assertTrue(self.attempt.is_file())
        self.assertFalse(self.ack.exists())
        self.assertFalse(self.receipt.exists())
        self.resume(error=smoke.SUBMITTED_FILE)
        self.fresh(error='do not replay')
        self.assertEqual([verb for verb, _ in self.transport.calls], ['GET', 'POST'])
        self.fetch.assert_not_called()

    def test_wrong_post_response_keeps_only_attempt(self):
        self.transport.post_reply = {**self.response(seconds=5, size='864x480'), 'model': TURBO8}
        self.fresh(error='Response model differs')
        self.assertTrue(self.attempt.is_file())
        self.assertFalse(self.ack.exists())
        self.assertEqual([verb for verb, _ in self.transport.calls], ['GET', 'POST'])

    def test_invalid_terminal_does_not_fetch_or_write_a_receipt(self):
        self.capture_original()
        for key, value in (('id', OTHER_JOB), ('model', TURBO8), ('prompt', 'different'), ('size', '864x480'),
                           ('seconds', '5'), ('fps', 25), ('num_frames', 124), ('created_at', 101), ('seed', 325)):
            with self.subTest(key=key):
                self.transport.final_reply = {**self.response('completed'), key: value}
                self.resume(error='Response .* differs')
                self.assertFalse(self.receipt.exists())
        self.fetch.assert_not_called()
        self.probe.assert_not_called()
        self.assertNotIn('POST', [verb for verb, _ in self.transport.calls])

    def test_matching_failed_http_terminal_is_recorded_without_media(self):
        self.capture_original()
        self.transport.final_http = 500
        self.transport.final_reply = {**self.response('failed'), 'error': {'message': 'synthetic terminal'}}
        self.assertEqual(self.resume(), 1)
        r = json.loads(self.receipt.read_bytes())
        self.assertEqual((r['job_id'], r['ended']['id'], r['ended']['status']), (JOB, JOB, 'failed'))
        self.assertNotIn('probe', r)
        self.fetch.assert_not_called()
        self.resume(error='Existing smoke outputs')

    def test_attempt_link_and_run_root_must_match(self):
        original, ack = self.capture_original()
        moved = self.prefix / 'h3-variants-another-run'
        moved.mkdir(mode=0o700)
        for name, raw in ((self.attempt.name, original), (self.ack.name, ack)):
            dest = moved / name
            dest.touch(mode=0o600)
            dest.write_bytes(raw)
        self.resume(out=moved, error='run root differs')
        self.attempt.write_bytes(original + b'\n')
        self.resume(error='legacy/unlinked')
        self.assertFalse(self.transport.calls)

    def test_ambiguous_or_nonprivate_original_record_is_refused(self):
        original, _ = self.capture_original()
        self.attempt.chmod(0o644)
        self.resume(error='owner-private')
        self.attempt.chmod(0o600)
        self.attempt.write_bytes(b'{"schema":"first","schema":"second"}')
        self.resume(error='Duplicate key')
        self.attempt.write_bytes(original)
        self.assertFalse(self.transport.calls)

    def test_resident_candidate_geometry_and_placement_remain_locked(self):
        for args, model, port, error in (
            (('--seconds', '10'), smoke.PIKA_ALIAS, '28483', 'Pika first candidate'),
            (('--adapter', str(self.adapter)), smoke.PIKA_ALIAS, '28483', 'Pika first candidate'),
            ((), smoke.PIKA_ALIAS, PORT, 'Pika first candidate'),
            ((), smoke.LARRY_ALIAS, PORT, 'Larry recovery'),
            (('--size', '1344x768'), smoke.LARRY_ALIAS, '28491', 'Larry recovery'),
            (('--size', '832x480'), smoke.LARRY_ALIAS, '28491', 'invalid choice'),
        ):
            with self.subTest(model=model, args=args, port=port), patch.object(smoke, 'LARRY_RECOVERY_RUN', self.out):
                self.fresh(*args, model=model, port=port, error=error)
        self.assertFalse(self.transport.calls)

    def test_fresh_model_identity_is_required_before_attempt(self):
        self.transport.model = TURBO8
        self.fresh(error='Live served-model identity differs')
        self.assertFalse(self.attempt.exists())
        self.assertFalse(self.ack.exists())
        self.assertEqual(self.transport.calls, [('GET', BASE + '/models')])


if __name__ == '__main__':
    unittest.main()
