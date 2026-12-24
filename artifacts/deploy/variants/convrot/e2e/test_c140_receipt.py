"""Offline tests for the C140 post-run validator.

The fixture reuses C135's real four-step readback and synthetic continuation
rows; it is not a device run.  It exercises the full receipt, fifty walk files,
fifty complete-step files, sampler ledger and decode-identity path, plus
tamper rejections.
"""
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

if __package__:
    from . import c140_receipt as v, c140_worker as w, c140_launch_plan as plan
    from . import c140_cases as case, decode_av_c140 as dec, sgl_schedule as sgl
    from . import round43_cases as registry, test_c140_worker_verify as base
else:
    import c140_receipt as v
    import c140_worker as w
    import c140_launch_plan as plan
    import c140_cases as case
    import decode_av_c140 as dec
    import sgl_schedule as sgl
    import round43_cases as registry
    import test_c140_worker_verify as base

HERE = Path(__file__).resolve().parent


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def wire(x):
    return (json.dumps(x, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def resign(r, steps, i):
    """Recompute the complete-step file and digest for one tampered row."""
    r['complete_step_sha256'][i] = sha(wire(r['steps'][i]))
    steps = list(steps)
    steps[i] = wire(r['steps'][i])
    return steps


def make_gate(sources):
    start = dt.datetime(2026, 12, 23, 6, 32, 27, tzinfo=dt.timezone.utc)
    end = start + dt.timedelta(minutes=480)
    now = start + dt.timedelta(minutes=2)
    return wire(dict(
        scope=case.SCOPE, run_id=case.RUN,
        start_comment='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-' + case.comment(),
        project_in_progress_verified=True,
        lease=dict(host='ts-58', pool='dormant', claimed_at=start.isoformat(),
                   expires_at=end.isoformat(), note='#30:' + case.RUN),
        clock=dict(controller_verified_at=now.isoformat(),
                   target_boot_id='01234567-89ab-cdef-0123-456789abcdef',
                   target_boottime_ns=123456789000),
        sources=sources, cann_env_sha256=w.guard.CANN,
        bridge_sha256='bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043'))


def fixture():
    saved, r, walks135, steps135 = base.fixture()
    r = copy.deepcopy(r)
    r['admission_sha256'] = w.ADMISSION_SHA
    r['disposition'] = 'SINGLE_CARD_DIAGNOSTIC_CLIP_ONLY'
    r['production_admitted'] = False
    r['cuda_compared'] = False
    r['completed_clips'] = 1
    r['full_clip'] = True
    r['generation_nfe'] = 50
    r['phase'] = 'single_card_full_generation_and_native_decode_verified'
    r['step'] = 50
    r['c121_original'] = dict(w.PLAN['c121_original'])
    r['c123_original'] = dict(w.PLAN['c123_original'])
    r['c135_original'] = dict(w.PLAN['c135_original'])
    r135 = json.loads((HERE / 'ts58_c135_20261210.json').read_bytes())
    r['c135_refined_sites'] = [dict(z) for z in r135['refined_sites']]
    r['refined_sites'] = w.verify_steps(saved, r, walks135, steps135)
    # w.verify_steps replays C135 rows and rewrites their prior-vector
    # reference; re-pin the canonical walk digests after that replay.
    for i, row in enumerate(r['steps']):
        row['walk_sha256'] = sha(wire(saved[f'walk-{i}']))
    r['execution_gate_sha256'] = '0' * 64  # overwritten after gate construction
    r['producer_s'] = 616.0
    r['native_front_s'] = 0.7
    r['fa_prebuild_s'] = 1.2
    r['store_setup_s'] = 29.0
    r['store_exit_s'] = 0.002
    r['wall_s'] = 15000.0
    r['runtime'] = {'process_math_modes_restored': True}
    r['av_codec_preflight'] = dict(
        pyav='14.0.0', checked=[['libx264', 'w', 'is_encoder'], ['aac', 'w', 'is_encoder'],
                                ['h264', 'r', 'is_decoder'], ['aac', 'r', 'is_decoder']])
    r['vae_component_preflight'] = {'objects': 31, 'bytes': 11021156084}
    r['fa_prebuild'] = dict(key=w.FA_STEM, object_sha256=w.FA_KNOWN_OBJ,
                            metadata_sha256=w.FA_KNOWN_META, block_dim=32, cores=32,
                            sequence=1797, allocation=1920,
                            source='copied_c58_c64_audited_pair', c58_c64_audited=True)
    r['budget'] = dict(fixed_s=w.FIXED, safety=1.1, tail_s=w.TAIL,
                       fa_build_s=w.FA_BUILD_S, decode_s=w.DECODE_S,
                       walk_projection_s=[310.0] * 50, limit_s=w.LIMIT)
    tables = r['native_tables']
    tables_sha = sgl._binding(bytes.fromhex(tables['video']['f32le']),
                              bytes.fromhex(tables['audio']['f32le']))
    term = dict(video_rows_sha256=r['steps'][-1]['next_targets'][0]['sha256'],
                audio_rows_sha256=r['steps'][-1]['next_targets'][1]['sha256'],
                tables_sha256=tables_sha)
    ledger = dict(request_sha256=w.site.REQUEST, phase='complete_latents',
                  mode='diagnostic_full', terminal_denoise=True, completed=True,
                  nfe=50, updates=50, attempted_steps=50, schedule_intervals=50,
                  planned_evaluations=50, requested_steps=50,
                  next_sigma_video=0.0, next_sigma_audio=0.0, tables_sha256=tables_sha,
                  steps=[dict(index=i, block_calls=50, fa_calls=50,
                              video_target_sha256=r['steps'][i]['next_targets'][0]['sha256'],
                              audio_target_sha256=r['steps'][i]['next_targets'][1]['sha256'])
                         for i in range(50)])
    ledger['final_video_rows_sha256'] = ledger['steps'][-1]['video_target_sha256']
    ledger['final_audio_rows_sha256'] = ledger['steps'][-1]['audio_target_sha256']
    term['sampler_ledger'] = ledger
    r['terminal'] = term
    media = dict(container='mp4', video_codec='h264', audio_codec='aac',
                 width=800, height=448, frames=107, fps_num=24, fps_den=1,
                 audio_hz=32000, channels=2, audio_samples=142400,
                 raw_decoded_aac_samples=142464, decoded_aac_padding=64,
                 video_end=[107, 24], audio_end=[142400, 32000], decode_errors=0,
                 nonzero_samples_per_channel=[142000, 141999],
                 rms_millidbfs_per_channel=[-300, -301],
                 bytes=123456, bytes_sha256='a0' * 32, model_media_verified=True)
    r['media'] = media
    r['decode'] = dict(
        schema='h3.convrot.private_native_decode/v1',
        scope='paired structural AV diagnostic, not quality/performance acceptance',
        request_sha256=w.site.REQUEST, dit_sha256=w.site.MODEL,
        terminal_rows_sha256={'video': term['video_rows_sha256'],
                              'audio': term['audio_rows_sha256']},
        sampler_tables_sha256=tables_sha,
        video_vae_sha256=dec.WEIGHTS['video_vae/source/model.safetensors'][1],
        audio_vae_sha256=dec.WEIGHTS['audio_vae/model.safetensors'][1],
        component_manifest_sha256=dec.ROLE_MANIFEST_SHA,
        wrapper_sha256=dec.WRAPPER_SHA, cann_env_sha256=w.guard.CANN,
        fa_driver_sha256=dec.FA_SHA,
        fa=dict(object_sha256=w.FA_KNOWN_OBJ, metadata_sha256=w.FA_KNOWN_META,
                sequence=1797, allocation=1920, cores=32, block_dim=32),
        video_autocast='fp16', parameter_storage='fp32', audio_autocast=False,
        acl_precision_mode_observed=None, per_op_precision_verified=False,
        production_admitted=False, media=media,
        stages={'decode_video': {}, 'decode_audio': {}, 'mux_and_local_readback': {}},
        private_name='clip.mp4',
        audio_conv_routing=dict(
            mode='c111_c115_exact_fp32_convolution_routing', tag='native_audio',
            source_sha256={n: sha((HERE / n).read_bytes()) for n in (
                'audio_fp32_route_c140.py', 'c111_audio_wide.py', 'c106_audio_decoder.py',
                'c102_deterministic_pair.py', 'c96_real_input.py', 'decode_av.py')},
            operations=390, trained_sites=136,
            ledger=dict(conv=256, transpose=134, depthwise=254, cube_calls=83397,
                        oracle_words=0, model_ops=3287),
            conv_trace_sha256='b' * 64, wall_s=52.2,
            deterministic_before=[False, False], deterministic_restored=True))
    r['decode_cann_pin_correction'] = dict(
        before=w.DECODE_CANN_HISTORICAL, after=w.guard.CANN, guard=w.guard.CANN,
        observed_env_sha256=w.guard.CANN,
        historical_source_sha256=sha((HERE / 'decode_av_c140.py').read_bytes()), restored=True)
    sources, metadata, env = plan.prepare(registry, HERE)
    gate = make_gate(sources)
    r['execution_gate_sha256'] = sha(gate)
    steps = r['steps']
    for i, row in enumerate(steps):
        saved[f'complete-step-{i}'] = row
        r['complete_step_sha256'][i] = sha(wire(row))
    walk_raws = [wire(saved[f'walk-{i}']) for i in range(50)]
    step_raws = [wire(saved[f'complete-step-{i}']) for i in range(50)]
    return gate, wire(r), walk_raws, step_raws, r, saved


class Validator(unittest.TestCase):
    def test_valid_fixture_passes_and_returns_summary(self):
        gate, receipt, walks, steps, r, _ = fixture()
        out = v.validate(gate, receipt, walks, steps)
        self.assertEqual(out['run_id'], w.RUN)
        self.assertEqual(out['phase'],
                         'single_card_full_generation_and_native_decode_verified')
        self.assertEqual(out['step_sha'], r['complete_step_sha256'])
        self.assertEqual(out['clip_sha'], 'a0' * 32)
        self.assertEqual(len(out['walk_sha']), 50)
        self.assertEqual(out['fa_source'], 'copied_c58_c64_audited_pair')

    def test_missing_or_modified_walk_and_step_files_are_rejected(self):
        gate, receipt, walks, steps, r, saved = fixture()
        bad = list(walks)
        bad[17] = wire(dict(saved['walk-17'], wall_audited_s=999.0))
        with self.assertRaisesRegex(ValueError, 'walk is not canonical JSON|walk binding 17'):
            v.validate(gate, receipt, bad, steps)
        bad = list(steps)
        bad[42] = wire(dict(saved['complete-step-42'], audited_update_repack_s=9.9))
        with self.assertRaisesRegex(ValueError, 'complete-step file differs'):
            v.validate(gate, receipt, walks, bad)
        with self.assertRaisesRegex(ValueError, 'fifty walks required'):
            v.validate(gate, receipt, walks[:-1], steps)

    def test_receipt_schema_and_replay_tamper_are_rejected(self):
        gate, receipt, walks, steps, r, saved = fixture()
        bad = copy.deepcopy(r)
        bad['production_admitted'] = True
        with self.assertRaisesRegex(ValueError, 'receipt scope'):
            v.validate(gate, wire(bad), walks, steps)
        bad = copy.deepcopy(r)
        bad['decode']['production_admitted'] = True
        with self.assertRaisesRegex(ValueError, 'decode identity'):
            v.validate(gate, wire(bad), walks, steps)
        bad = copy.deepcopy(r)
        bad['decode']['cann_env_sha256'] = dec.CANN_SHA
        with self.assertRaisesRegex(ValueError, 'decode identity'):
            v.validate(gate, wire(bad), walks, steps)
        bad = copy.deepcopy(r)
        bad['decode']['audio_conv_routing']['operations'] = 391
        with self.assertRaisesRegex(ValueError, 'audio conv routing'):
            v.validate(gate, wire(bad), walks, steps)
        bad = copy.deepcopy(r)
        bad['decode']['audio_conv_routing']['source_sha256']['c111_audio_wide.py'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'audio conv routing'):
            v.validate(gate, wire(bad), walks, steps)
        bad = copy.deepcopy(r)
        bad['decode']['audio_conv_routing']['ledger']['oracle_words'] = 1
        with self.assertRaisesRegex(ValueError, 'audio conv routing'):
            v.validate(gate, wire(bad), walks, steps)
        bad = copy.deepcopy(r)
        bad['decode']['audio_conv_routing']['deterministic_restored'] = False
        with self.assertRaisesRegex(ValueError, 'audio conv routing'):
            v.validate(gate, wire(bad), walks, steps)
        bad = copy.deepcopy(r)
        bad['decode']['audio_conv_routing']['wall_s'] = 0.0
        with self.assertRaisesRegex(ValueError, 'audio conv routing'):
            v.validate(gate, wire(bad), walks, steps)
        bad = copy.deepcopy(r)
        bad['decode_cann_pin_correction']['restored'] = False
        with self.assertRaisesRegex(ValueError, 'decode CANN pin correction'):
            v.validate(gate, wire(bad), walks, steps)
        bad = copy.deepcopy(r)
        bad['steps'][5]['next_targets'][0]['sha256'] = '0' * 64
        bad_steps = resign(bad, steps, 5)
        with self.assertRaisesRegex(ValueError, 'walk summary 5|sampler ledger 5|terminal'):
            v.validate(gate, wire(bad), walks, bad_steps)
        # Replay a tampered C135 prefix row with all local digests refreshed:
        # the C135 replay gate must still catch the drift.
        bad = copy.deepcopy(r)
        w0 = copy.deepcopy(saved['walk-0'])
        w0['layers'][5]['all_rows_sha256'] = 'e0' * 32
        bad_walks = list(walks)
        bad_walks[0] = wire(w0)
        bad['steps'][0]['walk_sha256'] = sha(bad_walks[0])
        bad_steps = resign(bad, steps, 0)
        with self.assertRaisesRegex(ValueError, 'deterministic C119 replay drift'):
            v.validate(gate, wire(bad), bad_walks, bad_steps)

    def test_native_clock_update_and_terminal_tamper_are_rejected(self):
        gate, receipt, walks, steps, r, saved = fixture()
        bad = copy.deepcopy(r)
        bad['steps'][9]['native_update']['video']['delta'] *= 2
        bad_steps = resign(bad, steps, 9)
        with self.assertRaisesRegex(ValueError, 'native update certificate'):
            v.validate(gate, wire(bad), walks, bad_steps)
        bad = copy.deepcopy(r)
        bad['steps'][10]['model_clocks_f32le'] = '0' * 24
        bad_steps = resign(bad, steps, 10)
        with self.assertRaisesRegex(ValueError, 'clock 10'):
            v.validate(gate, wire(bad), walks, bad_steps)
        bad = copy.deepcopy(r)
        bad['terminal']['video_rows_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'terminal rows|terminal rows'):
            v.validate(gate, wire(bad), walks, steps)
        bad = copy.deepcopy(r)
        bad['terminal']['sampler_ledger']['steps'][3]['fa_calls'] = 49
        with self.assertRaisesRegex(ValueError, 'sampler ledger 3'):
            v.validate(gate, wire(bad), walks, steps)

    def test_gate_requires_the_480_minute_lease(self):
        gate, receipt, walks, steps, r, _ = fixture()
        g = json.loads(gate)
        a = dt.datetime.fromisoformat(g['lease']['claimed_at'])
        g['lease']['expires_at'] = (a + dt.timedelta(minutes=240)).isoformat()
        with self.assertRaisesRegex(ValueError, 'lease window'):
            v.validate(wire(g), receipt, walks, steps)
        g = json.loads(gate)
        g['sources'].pop(next(iter(g['sources'])))
        with self.assertRaisesRegex(ValueError, 'gate sources changed'):
            v.validate(wire(g), receipt, walks, steps)

    def test_clip_bytes_must_match_the_media_identity(self):
        gate, receipt, walks, steps, r, _ = fixture()
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / 'clip.mp4'
            raw = b'not-a-real-mp4' * 1024
            clip.write_bytes(raw)
            media = dict(r['media'], bytes=len(raw), bytes_sha256=sha(raw))
            rr = copy.deepcopy(r)
            rr['media'] = media
            rr['decode']['media'] = media
            ok = v.validate(gate, wire(rr), walks, steps, clip_path=clip, clip_pin=sha(raw))
            self.assertEqual(ok['clip_bytes'], len(raw))
            clip.write_bytes(raw + b'x')
            with self.assertRaisesRegex(ValueError, 'clip bytes/identity'):
                v.validate(gate, wire(rr), walks, steps, clip_path=clip)
            clip.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, 'clip pin'):
                v.validate(gate, wire(rr), walks, steps, clip_path=clip, clip_pin='0' * 64)


if __name__ == '__main__':
    unittest.main()
