"""Offline-only C140 review of the single-card 50-step generation and native AV decode.

The caller supplies the read-back execution gate, bounded receipt, all fifty walk
files, the fifty complete-step files and optionally the published clip. No target
imports or device access occur here. Every refined pre-centering certificate is
re-derived by the frozen C134 verifier, C135's first four steps are replayed
byte-for-byte against the recorded readback, all later rows are checked layer by
layer, and the terminal sampler ledger and decode identities are bound to the
verified receipt. A valid hash binds bytes, not provenance by itself; human
review and the Issue comment remain required.
"""
from datetime import datetime, timedelta
import hashlib
import json
import math
import re
from pathlib import Path

if __package__:
    from . import c140_worker as w, c140_launch_plan as plan, c135_receipt as old
    from . import decode_av_c140 as dec, sgl_schedule as sgl, round43_cases as registry
    from . import c124_readonly_site as site
else:
    import c140_worker as w
    import c140_launch_plan as plan
    import c135_receipt as old
    import decode_av_c140 as dec
    import sgl_schedule as sgl
    import round43_cases as registry
    import c124_readonly_site as site

HERE = Path(__file__).resolve().parent
need = w.need
SHA = re.compile('[0-9a-f]{64}')
H2D = w.p.H2D
MODEL = site.MODEL
REQUEST = site.REQUEST
BACKEND = w.p.fused.q100.BACKEND
ROUTE = w.route50
OPS = w.p.core.lb.OPS
TILES = dict.fromkeys(OPS, 13)
LIMIT = w.LIMIT
STEP_COMMON = {'index', 'model_clocks_f32le', 'native_update', 'next_step_index',
               'next_targets', 'walk', 'walk_file', 'walk_sha256',
               'audited_update_repack_s'}
STEP_LAST = STEP_COMMON | {'terminal_rows'}
NO_PRIOR_NOVEL = w.NOVEL_KEYS
MEDIA_KEYS = {'container', 'video_codec', 'audio_codec', 'width', 'height', 'frames',
              'fps_num', 'fps_den', 'audio_hz', 'channels', 'audio_samples',
              'raw_decoded_aac_samples', 'decoded_aac_padding', 'video_end', 'audio_end',
              'decode_errors', 'nonzero_samples_per_channel', 'rms_millidbfs_per_channel',
              'bytes', 'bytes_sha256', 'model_media_verified'}
DECODE_KEYS = {'schema', 'scope', 'request_sha256', 'dit_sha256', 'terminal_rows_sha256',
               'sampler_tables_sha256', 'video_vae_sha256', 'audio_vae_sha256',
               'component_manifest_sha256', 'wrapper_sha256', 'cann_env_sha256',
               'fa_driver_sha256', 'fa', 'video_autocast', 'parameter_storage',
               'audio_autocast', 'acl_precision_mode_observed', 'per_op_precision_verified',
               'production_admitted', 'media', 'stages', 'private_name',
               'audio_conv_routing'}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _wire(x):
    return (json.dumps(x, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def _parse(raw, cap):
    need(type(raw) is bytes and 0 < len(raw) <= cap, 'unbounded JSON')
    return old._parse(raw, cap)


def _sha_str(x):
    need(type(x) is str and SHA.fullmatch(x) is not None, 'expected sha256 hex')
    return x


def _int(x):
    need(type(x) is int, 'expected integer')
    return x


def _fp32(x, shape):
    need(type(x) is dict and set(x) == {'dtype', 'finite', 'sha256', 'shape'}
         and x['dtype'] == 'FP32' and x['finite'] is True and x['shape'] == list(shape),
         'FP32 receipt')
    _sha_str(x['sha256'])


def _gate(gate_raw, pin):
    if pin is not None:
        need(_sha(gate_raw) == pin, 'gate pin mismatch')
    g = _parse(gate_raw, 16384)
    need(type(g) is dict and set(g) == {'scope', 'run_id', 'start_comment',
                                        'project_in_progress_verified', 'lease', 'clock',
                                        'sources', 'cann_env_sha256', 'bridge_sha256'},
         'gate schema')
    need((g['run_id'], g['scope']) == (w.RUN, w.SCOPE)
         and g['start_comment'] == 'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-' + w.cases.comment()
         and g['project_in_progress_verified'] is True
         and g['cann_env_sha256'] == w.guard.CANN
         and g['bridge_sha256'] == 'bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043',
         'gate binding')
    sources, metadata, env = plan.prepare(registry, HERE)
    need(len(sources) == 108 and g['sources'] == sources, 'gate sources changed')
    lease, clock = g['lease'], g['clock']
    need(set(lease) == {'host', 'pool', 'claimed_at', 'expires_at', 'note'}
         and (lease['host'], lease['pool'], lease['note']) == ('ts-58', 'dormant', '#30:' + w.RUN),
         'lease fields')
    start, end = map(datetime.fromisoformat, (lease['claimed_at'], lease['expires_at']))
    now = datetime.fromisoformat(clock['controller_verified_at'])
    need(start.utcoffset() == end.utcoffset() == now.utcoffset() == timedelta(0)
         and end - start == timedelta(minutes=480) and start <= now < end
         and end - now >= timedelta(seconds=23550), 'lease window')
    need(set(clock) == {'controller_verified_at', 'target_boot_id', 'target_boottime_ns'}
         and re.fullmatch('[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}', clock['target_boot_id'])
         and type(clock['target_boottime_ns']) is int and 0 < clock['target_boottime_ns'] < 2**63,
         'target clock')
    return g


def _walk(raw, i):
    d = _parse(raw, 1 << 20)
    need(raw == _wire(d), 'walk is not canonical JSON')
    need(type(d) is dict and set(d) == {'first_input_live_sha256', 'layers',
                                       'input_and_scratch_s', 'backbone_including_oracles_s',
                                       'heads_s', 'video', 'audio', 'final_live_sha256',
                                       'int8_launches', 'h2d_bytes', 'layout_read_pack_s',
                                       'h2d_submit_sync_s', 'peak_reserved', 'wall_audited_s'},
         'walk schema %d' % i)
    _sha_str(d['first_input_live_sha256'])
    _sha_str(d['final_live_sha256'])
    _fp32(d['video'], (11200, 96))
    _fp32(d['audio'], (356, 32))
    need(type(d['layers']) is list and len(d['layers']) == 50, 'walk layers %d' % i)
    need(d['int8_launches'] == 2600 and d['h2d_bytes'] == H2D, 'walk dispatch %d' % i)
    need(type(d['peak_reserved']) is int and 0 < d['peak_reserved'] <= 20 << 30,
         'walk memory %d' % i)
    for k in ('input_and_scratch_s', 'backbone_including_oracles_s', 'heads_s',
              'layout_read_pack_s', 'h2d_submit_sync_s', 'wall_audited_s'):
        need(type(d[k]) is float and 0 <= d[k] < LIMIT, 'walk time %d %s' % (i, k))
    need(d['layers'][0]['input_sha256'] == d['first_input_live_sha256']
         and d['layers'][-1]['output_sha256'] == d['final_live_sha256'], 'walk residual ends %d' % i)
    for j in range(1, 50):
        need(d['layers'][j]['input_sha256'] == d['layers'][j - 1]['output_sha256'],
             'walk residual chain %d %d' % (i, j))
    return d


def _check_coarse(d, bound):
    return old._coarse(d, bound)


def _check_novel(row, j):
    need(type(row) is dict and set(row) == NO_PRIOR_NOVEL, 'novel row schema')
    need(row['index'] == j and row['backend'] == 'sealed-C109-dual-limb'
         and row['successful_int8_launches'] == 52 and row['tiles'] == TILES,
         'novel row identity')
    for k in ('input_sha256', 'output_sha256', 'all_rows_sha256'):
        _sha_str(row[k])
    need(row['output_sha256'] != row['input_sha256'], 'unchanged residual')
    for k in ('tree', 'vector'):
        need(type(row[k]) is dict and set(row[k]) == {'words', 'passed', 'max_abs',
                                                      'max_row_rrmse', 'violations'}
             and row[k]['passed'] is True and row[k]['words'] == 3328
             and row[k]['violations'] == 0
             and type(row[k]['max_abs']) is float and math.isfinite(row[k]['max_abs'])
             and row[k]['max_abs'] >= 0
             and type(row[k]['max_row_rrmse']) is float and math.isfinite(row[k]['max_row_rrmse'])
             and 0 <= row[k]['max_row_rrmse'] <= w.RRMSE, 'oracle metric')
    for k in ('sample_sha256', 'reference_sha256', 'vector_reference_sha256',
              'all_o_sha256', 'all_lse_sha256', 'poison_o_sha256', 'poison_lse_sha256'):
        _sha_str(row[k])
    need(row['poison_o_sha256'] == row['all_o_sha256']
         and row['poison_lse_sha256'] == row['all_lse_sha256'], 'poison output/LSE')
    lse = row['lse']
    need(type(lse) is dict and set(lse) == {'all_finite', 'violations', 'max_abs'}
         and lse['all_finite'] is True and lse['violations'] == 0
         and type(lse['max_abs']) is float and math.isfinite(lse['max_abs'])
         and lse['max_abs'] >= 0, 'LSE gate')
    need(type(row['audit_s']) is float and 0 < row['audit_s'] < LIMIT, 'row audit time')
    if row['domain'].get('method') == 'refined_partition':
        w.refined.verify_report(row['domain'])
        need(row['domain']['certified'] is True and row['domain']['unresolved'] == []
             and row['domain']['cube_upper'] <= 16384, 'refined decision')
    else:
        _check_coarse(row['domain'], row['score_abs_bound'])
    need(row['score_abs_bound'] == row['domain']['cube_upper'], 'score bound')


def _step_base(row, i, walk, walk_sha, steps135, receipts):
    need(type(row) is dict and row['index'] == i, 'step index')
    need(row['walk_file'] == f'walk-{i}.json' and row['walk_sha256'] == walk_sha,
         'walk binding %d' % i)
    need(type(row['model_clocks_f32le']) is str
         and re.fullmatch('[0-9a-f]{24}', row['model_clocks_f32le']) is not None, 'clock words')
    need(row['next_step_index'] == i + 1 and type(row['next_step_index']) is int,
         'next step index %d' % i)
    need(type(row['audited_update_repack_s']) is float
         and 0 <= row['audited_update_repack_s'] < 100, 'repack time')
    need(type(row['next_targets']) is list and len(row['next_targets']) == 2, 'next targets')
    _fp32(row['next_targets'][0], (11200, 96))
    _fp32(row['next_targets'][1], (356, 32))
    counts = {k: sum(ROUTE(i, j) == k for j in range(50)) for k in
              ('sealed-C79', 'sealed-C109-dual-limb', BACKEND)}
    poison = 0 if i < 2 else 50
    summary = {**{k: v for k, v in walk.items() if k != 'layers'},
               'consumed_attention': counts, 'poison_launches': poison}
    need(row['walk'] == summary, 'walk summary %d' % i)
    need(counts == {k: sum(z.get('backend') == k for z in walk['layers']) for k in counts},
         'walk routes %d' % i)
    need(sum('poison_o_sha256' in z for z in walk['layers']) == poison,
         'walk poison count %d' % i)


def validate(gate_raw, receipt_raw, walk_raws, step_raws, *, gate_pin=None, receipt_pin=None,
             clip_path=None, clip_pin=None):
    need(type(walk_raws) is list and len(walk_raws) == 50, 'fifty walks required')
    need(type(step_raws) is list and len(step_raws) == 50, 'fifty step files required')
    _gate(gate_raw, gate_pin)
    if receipt_pin is not None:
        need(_sha(receipt_raw) == receipt_pin, 'receipt pin mismatch')
    r = _parse(receipt_raw, 1 << 20)
    need(receipt_raw == _wire(r), 'receipt is not canonical JSON')
    need(r.get('error') is None and 'error_type' not in r, 'receipt records an error')
    need(r['run_id'] == w.RUN and r['request_sha256'] == REQUEST and r['model_hash'] == MODEL
         and r['admission_sha256'] == w.ADMISSION_SHA, 'receipt identity')
    need(r['c121_original'] == w.PLAN['c121_original']
         and r['c123_original'] == w.PLAN['c123_original']
         and r['c135_original'] == w.PLAN['c135_original'], 'receipt originals')
    need(r['completed'] is True
         and r['phase'] == 'single_card_full_generation_and_native_decode_verified'
         and r['disposition'] == 'SINGLE_CARD_DIAGNOSTIC_CLIP_ONLY', 'receipt decision')
    need(r['actual_positive_model_returns'] == r['sampler_updates'] == 50
         and r['completed_clips'] == 1 and r['full_clip'] is True
         and r['generation_nfe'] == 50 and r['production_admitted'] is False
         and r['cuda_compared'] is False, 'receipt scope')
    need(r['store_closed'] is True and r['store_open_count'] == 1
         and r['head_load_count'] == 1 and r['sealed_attention_handles'] == 2
         and r['integer_registrations'] == 4
         and r['final_fills'] == [1] * 10 + [50] * 40
         and r['total_step_h2d_bytes'] == 50 * H2D
         and r['total_int8_launches'] == 50 * 2600, 'receipt store/lifecycle')
    need(r['execution_gate_sha256'] == _sha(gate_raw), 'receipt gate hash')
    need(type(r['wall_s']) is float and 0 < r['wall_s'] < LIMIT, 'receipt wall')
    for k in ('producer_s', 'native_front_s', 'store_setup_s', 'fa_prebuild_s'):
        need(type(r.get(k)) is float and 0 <= r[k] < LIMIT, 'phase time ' + k)
    need(type(r['store_exit_s']) is float and 0 <= r['store_exit_s'] < 100, 'store exit')
    need(r['runtime'].get('process_math_modes_restored') is True, 'runtime math modes')
    need(r['av_codec_preflight']['checked'] ==
         [['libx264', 'w', 'is_encoder'], ['aac', 'w', 'is_encoder'],
          ['h264', 'r', 'is_decoder'], ['aac', 'r', 'is_decoder']], 'PyAV preflight')
    vae_bytes = sum(row['bytes'] for row in dec._role_objects(
        HERE.parents[1] / 'fastvideo/release_metadata/component-identities-323.json').values())
    need(r['vae_component_preflight'] == {'objects': 31, 'bytes': vae_bytes},
         'VAE component preflight')
    fa = r['fa_prebuild']
    need(fa['key'] == w.FA_STEM and fa['object_sha256'] == w.FA_KNOWN_OBJ
         and fa['metadata_sha256'] == w.FA_KNOWN_META and fa['sequence'] == 1797
         and fa['allocation'] == 1920 and fa['cores'] == 32 and fa['block_dim'] == 32
         and fa['c58_c64_audited'] is True
         and fa['source'] in ('copied_c58_c64_audited_pair',
                              'fresh_build_from_pinned_driver'), 'FA prebuild')
    budget = r['budget']
    need(budget['limit_s'] == LIMIT and budget['safety'] == 1.1
         and budget['fixed_s'] == w.FIXED and budget['tail_s'] == w.TAIL
         and budget['fa_build_s'] == w.FA_BUILD_S and budget['decode_s'] == w.DECODE_S
         and len(budget['walk_projection_s']) == 50
         and all(type(x) is float and 0 < x < 2100 for x in budget['walk_projection_s']),
         'budget')
    steps = r['steps']
    need(type(steps) is list and len(steps) == 50
         and [z['index'] for z in steps] == list(range(50)), 'step list')
    need(type(r['complete_step_sha256']) is list and len(r['complete_step_sha256']) == 50
         and all(SHA.fullmatch(x) for x in r['complete_step_sha256']), 'complete digests')
    c135 = _parse((HERE / 'ts58_c135_20261210.json').read_bytes(), 1 << 20)
    w135 = [_parse((HERE / f'c135_readback_20261217/walk-{i}.json').read_bytes(), 1 << 20)
            for i in range(4)]
    s135 = [_parse((HERE / f'c135_readback_20261217/complete-step-{i}.json').read_bytes(), 1 << 20)
            for i in range(4)]
    tables = r['native_tables']
    need(tables['video']['boundaries'] == tables['audio']['boundaries'] == 51
         and tables['video']['intervals'] == tables['audio']['intervals'] == 50
         and tables['video']['sha256'] == w.p.old.TABLES['video']
         and tables['audio']['sha256'] == w.p.old.TABLES['audio'], 'native tables')
    sigv = __import__('struct').unpack('<51f', bytes.fromhex(tables['video']['f32le']))
    siga = __import__('struct').unpack('<51f', bytes.fromhex(tables['audio']['f32le']))
    refined_sites = []
    walks = []
    for i in range(50):
        row = steps[i]
        need(set(row) == (STEP_LAST if i == 49 else (STEP_COMMON | {'next_native_clocks_f32le'})),
             'step keys %d' % i)
        need(step_raws[i] == _wire(row), 'complete-step file differs from receipt row %d' % i)
        need(_sha(step_raws[i]) == r['complete_step_sha256'][i], 'complete digest %d' % i)
        walk = _walk(walk_raws[i], i)
        walks.append(walk)
        _step_base(row, i, walk, _sha(walk_raws[i]), s135, c135)
        need(row['model_clocks_f32le'] == w._clocks(sigv, siga, i), 'clock %d' % i)
        if i < 49:
            need(row['next_native_clocks_f32le'] == w._clocks(sigv, siga, i + 1),
                 'next clock %d' % i)
        else:
            need(row['terminal_rows'] is True, 'terminal marker')
        w._update_cert(row['native_update'], sigv, siga, i)
        layers = walk['layers']
        if i < 4:
            hist = w135[i]
            need(walk['first_input_live_sha256'] == hist['first_input_live_sha256'],
                 'C135 ingress %d' % i)
            need(all(walk[k] == hist[k] for k in
                     ('video', 'audio', 'final_live_sha256', 'int8_launches', 'h2d_bytes')),
                 'C135 walk aggregate %d' % i)
            for j in range(50):
                z, hrow = layers[j], hist['layers'][j]
                need(z['index'] == j and z['successful_int8_launches'] == 52
                     and z['domain']['certified'] is True, 'C135 layer %d %d' % (i, j))
                w.replay_layer(z, hrow, i < 2)
                need(set(z) == set(hrow), 'C135 layer schema %d %d' % (i, j))
                if i >= 2:
                    need(z['poison_o_sha256'] == hrow['poison_o_sha256']
                         and z['poison_lse_sha256'] == hrow['poison_lse_sha256'],
                         'C135 poison %d %d' % (i, j))
            need(all(row[k] == s135[i][k] for k in
                     ('model_clocks_f32le', 'native_update', 'next_step_index',
                      'next_native_clocks_f32le', 'next_targets')),
                 'C135 transition %d' % i)
            need(not any(z['domain'].get('method') == 'refined_partition' for z in layers)
                 if i < 2 else True, 'replay refinement %d' % i)
        else:
            need({z.get('backend') for z in layers} == {'sealed-C109-dual-limb'},
                 'step %d backend' % i)
            for j, z in enumerate(layers):
                need(z.get('backend') == 'sealed-C109-dual-limb', 'layer backend %d %d' % (i, j))
                _check_novel(z, j)
                if z['domain'].get('method') == 'refined_partition':
                    refined_sites.append(dict(
                        step=i, layer=j, method=z['domain']['method'],
                        worst_head=z['domain']['worst_head'],
                        cube_upper=z['domain']['cube_upper'],
                        unresolved=z['domain']['unresolved']))
        if i >= 2:
            # C135's refined sites are part of the prefix; all later novel
            # refined sites are collected with the same schema.
            if i in (2, 3):
                for j, z in enumerate(layers):
                    _check_novel(z, j)
                    if z['domain'].get('method') == 'refined_partition':
                        w.refined.verify_report(z['domain'])
                        refined_sites.append(dict(
                            step=i, layer=j, method=z['domain']['method'],
                            worst_head=z['domain']['worst_head'],
                            cube_upper=z['domain']['cube_upper'],
                            unresolved=z['domain']['unresolved']))
    refined_sites.sort(key=lambda z: (z['step'], z['layer']))
    need(any(s['step'] == 2 and s['layer'] == 49 for s in refined_sites)
         and any(s['step'] == 3 and s['layer'] == 49 for s in refined_sites),
         'C135 refined sites missing')
    need(all(s['unresolved'] == [] for s in refined_sites), 'unresolved refined site')
    need(r['refined_sites'] == refined_sites, 'refined site manifest')
    need(r['c135_refined_sites'] == c135['refined_sites'], 'C135 refined manifest')
    need(type(r['c135_refined_sites']) is list and len(r['c135_refined_sites']) == 2,
         'C135 refined count')
    # Terminal rows and decode binding.
    term = r['terminal']
    need(type(term) is dict
         and set(term) == {'video_rows_sha256', 'audio_rows_sha256', 'tables_sha256',
                           'sampler_ledger'}, 'terminal schema')
    need(term['video_rows_sha256'] == steps[-1]['next_targets'][0]['sha256']
         and term['audio_rows_sha256'] == steps[-1]['next_targets'][1]['sha256'],
         'terminal rows')
    tables_sha = sgl._binding(bytes.fromhex(tables['video']['f32le']),
                              bytes.fromhex(tables['audio']['f32le']))
    need(term['tables_sha256'] == tables_sha, 'terminal tables')
    sampler = term['sampler_ledger']
    need(type(sampler) is dict and sampler.get('request_sha256') == REQUEST
         and sampler.get('phase') == 'complete_latents'
         and sampler.get('mode') == 'diagnostic_full'
         and sampler.get('terminal_denoise') is True and sampler.get('completed') is True
         and all(sampler.get(k) == 50 for k in
                 ('nfe', 'updates', 'attempted_steps', 'schedule_intervals',
                  'planned_evaluations', 'requested_steps'))
         and sampler.get('next_sigma_video') == 0.0 and sampler.get('next_sigma_audio') == 0.0
         and sampler.get('tables_sha256') == tables_sha, 'sampler header')
    need(type(sampler.get('steps')) is list and len(sampler['steps']) == 50,
         'sampler steps')
    for i, ledger in enumerate(sampler['steps']):
        need(type(ledger) is dict and ledger.get('index') == i
             and ledger.get('block_calls') == 50 and ledger.get('fa_calls') == 50
             and ledger.get('video_target_sha256') == steps[i]['next_targets'][0]['sha256']
             and ledger.get('audio_target_sha256') == steps[i]['next_targets'][1]['sha256'],
             'sampler ledger %d' % i)
    need(sampler.get('final_video_rows_sha256') == term['video_rows_sha256']
         and sampler.get('final_audio_rows_sha256') == term['audio_rows_sha256'],
         'sampler terminal')
    need(dec._bind_sampler_receipt(sampler, REQUEST)
         == {'video': term['video_rows_sha256'], 'audio': term['audio_rows_sha256']},
         'decode sampler binding')
    d = r['decode']
    need(type(d) is dict and set(d) == DECODE_KEYS, 'decode schema')
    need(d['schema'] == 'h3.convrot.private_native_decode/v1'
         and d['request_sha256'] == REQUEST and d['dit_sha256'] == MODEL
         and d['terminal_rows_sha256'] == {'video': term['video_rows_sha256'],
                                           'audio': term['audio_rows_sha256']}
         and d['sampler_tables_sha256'] == tables_sha
         and d['video_vae_sha256'] == dec.WEIGHTS['video_vae/source/model.safetensors'][1]
         and d['audio_vae_sha256'] == dec.WEIGHTS['audio_vae/model.safetensors'][1]
         and d['component_manifest_sha256'] == dec.ROLE_MANIFEST_SHA
         and d['wrapper_sha256'] == dec.WRAPPER_SHA
         and d['cann_env_sha256'] == w.guard.CANN
         and d['fa_driver_sha256'] == dec.FA_SHA
         and d['fa']['object_sha256'] == w.FA_KNOWN_OBJ
         and d['fa']['metadata_sha256'] == w.FA_KNOWN_META
         and d['fa']['sequence'] == 1797 and d['fa']['allocation'] == 1920
         and d['fa']['cores'] == 32 and d['fa']['block_dim'] == 32
         and d['video_autocast'] == 'fp16' and d['parameter_storage'] == 'fp32'
         and d['audio_autocast'] is False and d['production_admitted'] is False
         and d['per_op_precision_verified'] is False
         and d['private_name'] == 'clip.mp4'
         and type(d['stages']) is dict
         and set(d['stages']) == {'decode_video', 'decode_audio', 'mux_and_local_readback'},
         'decode identity')
    ac = d['audio_conv_routing']
    srcmap, _, _ = plan.prepare(registry, HERE)
    need(type(ac) is dict
         and set(ac) == {'mode', 'tag', 'source_sha256', 'operations', 'trained_sites',
                         'ledger', 'conv_trace_sha256', 'wall_s', 'deterministic_before',
                         'deterministic_restored'}, 'audio conv routing schema')
    led = ac['ledger']
    need(ac['mode'] == 'c111_c115_exact_fp32_convolution_routing'
         and ac['tag'] == 'native_audio'
         and ac['source_sha256'] == {n: srcmap[n] for n in (
             'audio_fp32_route_c140.py', 'c111_audio_wide.py', 'c106_audio_decoder.py',
             'c102_deterministic_pair.py', 'c96_real_input.py', 'decode_av.py')}
         and ac['operations'] == 390 and ac['trained_sites'] == 136
         and type(led) is dict
         and set(led) == {'conv', 'transpose', 'depthwise', 'cube_calls', 'oracle_words',
                          'model_ops'}
         and led['conv'] + led['transpose'] == 390 and led['depthwise'] == 254
         and led['cube_calls'] > 0 and led['oracle_words'] == 0 and led['model_ops'] > 390
         and _sha_str(ac['conv_trace_sha256']) == ac['conv_trace_sha256']
         and type(ac['wall_s']) is float and 0 < ac['wall_s'] < 1000
         and type(ac['deterministic_before']) is list and len(ac['deterministic_before']) == 2
         and all(type(x) is bool for x in ac['deterministic_before'])
         and ac['deterministic_restored'] is True, 'audio conv routing')
    corr = r['decode_cann_pin_correction']
    need(type(corr) is dict
         and set(corr) == {'before', 'after', 'guard', 'observed_env_sha256',
                           'historical_source_sha256', 'restored'}
         and corr['before'] == w.DECODE_CANN_HISTORICAL and len(corr['before']) == 62
         and corr['before'] == dec.CANN_SHA
         and corr['after'] == corr['guard'] == corr['observed_env_sha256'] == w.guard.CANN
         and len(corr['after']) == 64 and corr['restored'] is True
         and corr['historical_source_sha256'] == _sha((HERE / 'decode_av_c140.py').read_bytes()),
         'decode CANN pin correction')
    need(dec.CANN_SHA == w.DECODE_CANN_HISTORICAL and len(dec.CANN_SHA) == 62,
         'historical decode_av pin changed in the frozen source')
    need(d['media'] == r['media'], 'decode media duplicate')
    media = r['media']
    need(type(media) is dict and set(media) == MEDIA_KEYS
         and media['container'] == 'mp4' and media['video_codec'] == 'h264'
         and media['audio_codec'] == 'aac' and media['width'] == 800
         and media['height'] == 448 and media['frames'] == 107
         and media['fps_num'] == 24 and media['fps_den'] == 1
         and media['audio_hz'] == 32000 and media['channels'] == 2
         and media['audio_samples'] == 142400
         and media['video_end'] == [107, 24] and media['audio_end'] == [142400, 32000]
         and media['decode_errors'] == 0 and media['model_media_verified'] is True,
         'decode media')
    need(type(media['bytes']) is int and 0 < media['bytes'] <= dec.MAX_MP4_BYTES
         and SHA.fullmatch(media['bytes_sha256']) is not None, 'media bytes')
    need(type(media['nonzero_samples_per_channel']) is list
         and len(media['nonzero_samples_per_channel']) == 2
         and all(type(x) is int and x > 0 for x in media['nonzero_samples_per_channel'])
         and type(media['rms_millidbfs_per_channel']) is list
         and len(media['rms_millidbfs_per_channel']) == 2
         and all(type(x) is int and -60000 <= x <= 0
                 for x in media['rms_millidbfs_per_channel']), 'media levels')
    measured = (r['fa_prebuild_s'] + r['producer_s'] + r['native_front_s']
                + r['store_setup_s'] + r['store_exit_s']
                + sum(z['audited_update_repack_s'] for z in steps)
                + sum(walk['wall_audited_s'] for walk in walks))
    need(measured <= r['wall_s'] < LIMIT, 'timing accounting/wall')
    if clip_path is not None:
        clip = Path(clip_path)
        raw = clip.read_bytes()
        hs = _sha(raw)
        need(len(raw) == media['bytes'] and hs == media['bytes_sha256'],
             'clip bytes/identity')
        if clip_pin is not None:
            need(hs == clip_pin, 'clip pin')
    return dict(run_id=r['run_id'], completed=True, phase=r['phase'],
                wall_s=r['wall_s'], producer_s=r['producer_s'],
                store_setup_s=r['store_setup_s'], store_exit_s=r['store_exit_s'],
                fa_prebuild_s=r['fa_prebuild_s'], fa_source=fa['source'],
                refined_sites=refined_sites,
                largest_upper=max(z['cube_upper'] for z in refined_sites),
                gate_sha=_sha(gate_raw), receipt_sha=_sha(receipt_raw),
                walk_sha=[_sha(x) for x in walk_raws],
                step_sha=list(r['complete_step_sha256']),
                clip_sha=media['bytes_sha256'], clip_bytes=media['bytes'],
                media=media, decode_schema=d['schema'])
