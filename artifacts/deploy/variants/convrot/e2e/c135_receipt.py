"""Offline-only C135 review. No target imports or device access.

The caller supplies independently trusted SHA256 pins; a valid hash binds bytes, not
provenance by itself. Every refined pre-centering certificate is re-derived exactly by
c134_refined_certificate.verify_report; C121/C123 replay, poison equality, LSE gates,
routing, native-update chains, refined-site manifest and timing accounting are checked
against the frozen originals in this directory. Human review and the Issue comment remain
required.
"""
from datetime import datetime, timedelta
import hashlib
import json
import math
import re
from pathlib import Path

if __package__:
    from . import c135_worker as w, c134_refined_certificate as refined, c135_cases as case
    from . import c135_launch_plan as plan, c124_readonly_site as site, round43_cases as registry
else:
    import c135_worker as w
    import c134_refined_certificate as refined
    import c135_cases as case
    import c135_launch_plan as plan
    import c124_readonly_site as site
    import round43_cases as registry

HERE = Path(__file__).resolve().parent
need = w.need
H2D = w.p.H2D
ENTRY = site.ENTRY
MODEL = site.MODEL
REQUEST = site.REQUEST
BACKEND = w.p.fused.q100.BACKEND
ROUTE = w.p.route
OPS = w.p.core.lb.OPS
RRMSE = w.p.core.raw.q65.RRMSE
SHA = re.compile('[0-9a-f]{64}')
TILES = dict.fromkeys(OPS, 13)
COARSE_KEYS = {'legacy_global', 'scaled_q_max', 'live_k_max', 'cube_upper', 'limit', 'method',
               'certified', 'extra_extrema_d2h_bytes'}
HEAD_KEYS = COARSE_KEYS | {'examined_heads', 'refined_heads', 'max_product_sum_units2',
                           'worst_head', 'query_tile', 'key_tile', 'tile_rows',
                           'head_channel_worst_seen', 'head_channel_upper_seen'}
NOVEL_KEYS = {'index', 'input_sha256', 'backend', 'domain', 'score_abs_bound', 'tree', 'vector',
              'sample_sha256', 'reference_sha256', 'vector_reference_sha256', 'lse', 'all_o_sha256',
              'all_lse_sha256', 'poison_o_sha256', 'poison_lse_sha256', 'successful_int8_launches',
              'tiles', 'all_rows_sha256', 'output_sha256', 'audit_s'}
STEP_KEYS = {'index', 'model_clocks_f32le', 'native_update', 'next_step_index',
             'next_native_clocks_f32le', 'next_targets', 'walk', 'walk_file', 'walk_sha256',
             'audited_update_repack_s'}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _wire(x):
    return (json.dumps(x, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n').encode()


def _parse(raw, cap):
    need(type(raw) is bytes and 0 < len(raw) <= cap, 'unbounded JSON')
    def pairs(items):
        d = dict(items)
        need(len(d) == len(items), 'duplicate JSON key')
        return d
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('invalid JSON number')))


def _sha_str(x):
    need(type(x) is str and SHA.fullmatch(x) is not None, 'expected sha256 hex')
    return x


def _metric(m):
    need(type(m) is dict and set(m) == {'words', 'passed', 'max_abs', 'max_row_rrmse', 'violations'},
         'oracle metric schema')
    need(m['passed'] is True and m['words'] == 3328 and m['violations'] == 0
         and type(m['max_abs']) is float and math.isfinite(m['max_abs']) and m['max_abs'] >= 0
         and type(m['max_row_rrmse']) is float and math.isfinite(m['max_row_rrmse'])
         and 0 <= m['max_row_rrmse'] <= RRMSE, 'oracle metric gate')


def _replay(current, history):
    for row in (current, history):
        _metric(row['tree']); _metric(row['vector'])
        _sha_str(row['vector_reference_sha256'])
    for k, v in history.items():
        if k not in ('vector', 'vector_reference_sha256'):
            need(current[k] == v, 'C121/C123 replay drift at layer %s: %s' % (history.get('index'), k))


def _coarse(d, bound):
    need(type(d) is dict and d.get('certified') is True and d.get('limit') == 16384
         and type(d.get('cube_upper')) is float and math.isfinite(d['cube_upper'])
         and 0 <= d['cube_upper'] <= 16384 and d['cube_upper'] == bound, 'coarse domain')
    for key in ('legacy_global', 'scaled_q_max', 'live_k_max'):
        need(type(d[key]) is float and math.isfinite(d[key]) and d[key] >= 0, 'coarse scalar')
    method = d.get('method')
    if method == 'global':
        need(set(d) == COARSE_KEYS and d['extra_extrema_d2h_bytes'] == 0, 'global domain schema')
        return False
    need(method in ('per_head_channel', 'per_head_channel_and_tiles') and set(d) == HEAD_KEYS,
         'head domain schema')
    examined, refined_n = d['examined_heads'], d['refined_heads']
    need(type(examined) is int and 1 <= examined <= 56
         and type(refined_n) is int and 0 <= refined_n <= examined, 'examined/refined counts')
    need(d['extra_extrema_d2h_bytes'] == 2 * 128 * 4 * examined + 26 * 128 * 4 * refined_n,
         'extrema D2H bytes')
    need(d['tile_rows'] == 1024, 'tile rows')
    for key in ('worst_head', 'head_channel_worst_seen'):
        need(type(d[key]) is int and 0 <= d[key] < examined, 'head index')
    token = d['max_product_sum_units2']
    need(type(token) is str and re.fullmatch('[1-9][0-9]{0,26}', token) is not None, 'unit token')
    units2 = int(token)
    need(units2 <= 128 * 65504 * 65504 * (1 << 48), 'unit token bound')
    need(d['cube_upper'] == w.refined.base.upfloat(w.refined.base.cube_bound(units2))
         and d['cube_upper'] <= 16384, 'coarse upper formula')
    need(type(d['head_channel_upper_seen']) is float and math.isfinite(d['head_channel_upper_seen'])
         and d['head_channel_upper_seen'] >= d['cube_upper'], 'channel upper')
    if method == 'per_head_channel':
        need(refined_n == 0 and d['query_tile'] is None and d['key_tile'] is None, 'channel method')
    else:
        need(refined_n >= 1 and type(d['query_tile']) is int and 0 <= d['query_tile'] <= 12
             and type(d['key_tile']) is int and 0 <= d['key_tile'] <= 12, 'tile method')
    return False


def _domain(d, bound):
    need(type(d) is dict, 'domain type')
    if d.get('method') == 'refined_partition':
        refined.verify_report(d)
        need(d['certified'] is True and d['unresolved'] == [] and d['cube_upper'] <= 16384,
             'refined domain decision')
        need(d['cube_upper'] == bound, 'refined score bound')
        return True
    return _coarse(d, bound)


def _row_common(row, j):
    need(type(row) is dict and row.get('index') == j, 'row index')
    need(row.get('successful_int8_launches') == 52 and row.get('tiles') == TILES, 'row dispatch')
    for key in ('input_sha256', 'output_sha256', 'all_rows_sha256'):
        _sha_str(row.get(key))
    need(row['output_sha256'] != row['input_sha256'], 'unchanged residual')
    need(row.get('backend') in ('sealed-C79', 'sealed-C109-dual-limb', BACKEND), 'row backend')


def _row_history(row, hist, j):
    _row_common(row, j)
    need(set(row) == set(hist) and row['domain']['certified'] is True, 'historical row schema')
    _replay(row, {k: v for k, v in hist.items() if k != 'audit_s'})


def _row_novel(row, j, backend):
    _row_common(row, j)
    need(set(row) == NOVEL_KEYS, 'novel row schema')
    need(row['backend'] == backend, 'novel backend')
    _metric(row['tree']); _metric(row['vector'])
    for key in ('sample_sha256', 'reference_sha256', 'vector_reference_sha256', 'all_o_sha256',
                'all_lse_sha256', 'poison_o_sha256', 'poison_lse_sha256'):
        _sha_str(row[key])
    need(row['poison_o_sha256'] == row['all_o_sha256']
         and row['poison_lse_sha256'] == row['all_lse_sha256'], 'poison changed output/LSE')
    lse = row['lse']
    need(type(lse) is dict and set(lse) == {'all_finite', 'violations', 'max_abs'}
         and lse['all_finite'] is True and lse['violations'] == 0
         and type(lse['max_abs']) is float and math.isfinite(lse['max_abs']) and lse['max_abs'] >= 0,
         'LSE gate')
    need(type(row['audit_s']) is float and 0 < row['audit_s'] < 2100, 'row audit time')
    refined_here = _domain(row['domain'], row['score_abs_bound'])
    return refined_here


def _fp32_receipt(x, shape):
    need(type(x) is dict and set(x) == {'dtype', 'finite', 'sha256', 'shape'}
         and x['dtype'] == 'FP32' and x['finite'] is True and x['shape'] == shape, 'FP32 head receipt')
    _sha_str(x['sha256'])


def _walk_aggregate(detail):
    need(type(detail) is dict and set(detail) == {'first_input_live_sha256', 'layers',
                                                  'input_and_scratch_s', 'backbone_including_oracles_s',
                                                  'heads_s', 'video', 'audio', 'final_live_sha256',
                                                  'int8_launches', 'h2d_bytes', 'layout_read_pack_s',
                                                  'h2d_submit_sync_s', 'peak_reserved', 'wall_audited_s'},
         'walk schema')
    need(type(detail['layers']) is list and len(detail['layers']) == 50, 'walk layer count')
    _sha_str(detail['first_input_live_sha256']); _sha_str(detail['final_live_sha256'])
    _fp32_receipt(detail['video'], [11200, 96])
    _fp32_receipt(detail['audio'], [356, 32])
    need(detail['int8_launches'] == 2600 and detail['h2d_bytes'] == H2D
         and type(detail['peak_reserved']) is int and 0 < detail['peak_reserved'] <= 20 << 30,
         'walk aggregates')
    for key in ('input_and_scratch_s', 'backbone_including_oracles_s', 'heads_s',
                'layout_read_pack_s', 'h2d_submit_sync_s', 'wall_audited_s'):
        need(type(detail[key]) is float and 0 <= detail[key] < 2100, 'walk time')


def _gate(gate_raw, pin):
    if pin is not None:
        need(_sha(gate_raw) == pin, 'gate pin mismatch')
    g = _parse(gate_raw, 16384)
    need(type(g) is dict and set(g) == {'scope', 'run_id', 'start_comment',
                                        'project_in_progress_verified', 'lease', 'clock', 'sources',
                                        'cann_env_sha256', 'bridge_sha256'}, 'gate schema')
    need((g['run_id'], g['scope']) == (case.RUN, case.SCOPE)
         and g['start_comment'] == 'https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-' + case.comment()
         and g['project_in_progress_verified'] is True
         and g['cann_env_sha256'] == 'bbbda1c0f925b0e8673e8c83958d6bb333e0e7d3ed0eb389db1457d92b3c3b12'
         and g['bridge_sha256'] == 'bd50d7005bf48e9a9a853c01750eaea4eefbb3e0f69abb2e7153aa7139e8b043',
         'gate binding')
    sources, metadata, env = plan.prepare(registry, HERE)
    need(len(sources) == 98 and g['sources'] == sources, 'gate sources changed')
    lease, clock = g['lease'], g['clock']
    need(set(lease) == {'host', 'pool', 'claimed_at', 'expires_at', 'note'}
         and (lease['host'], lease['pool'], lease['note']) == ('ts-58', 'dormant', '#30:' + case.RUN),
         'lease fields')
    start, end = map(datetime.fromisoformat, (lease['claimed_at'], lease['expires_at']))
    now = datetime.fromisoformat(clock['controller_verified_at'])
    need(start.utcoffset() == end.utcoffset() == now.utcoffset() == timedelta(0)
         and end - start == timedelta(minutes=40) and start <= now < end
         and end - now >= timedelta(seconds=2240), 'lease window')
    need(set(clock) == {'controller_verified_at', 'target_boot_id', 'target_boottime_ns'}
         and re.fullmatch('[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}', clock['target_boot_id'])
         and type(clock['target_boottime_ns']) is int and 0 < clock['target_boottime_ns'] < 2**63,
         'target clock')
    return g


def validate(gate_raw, receipt_raw, walk_raws, step_raws=None, *, gate_pin=None, receipt_pin=None,
             walk_pins=None):
    need(type(walk_raws) is list and len(walk_raws) == 4, 'four walks required')
    if walk_pins is not None:
        need(type(walk_pins) is list and len(walk_pins) == 4
             and all(_sha(x) == p for x, p in zip(walk_raws, walk_pins)), 'walk pin mismatch')
    _gate(gate_raw, gate_pin)
    if receipt_pin is not None:
        need(_sha(receipt_raw) == receipt_pin, 'receipt pin mismatch')
    r = _parse(receipt_raw, 262144)
    need(receipt_raw == _wire(r), 'receipt is not the worker canonical JSON')
    need(r.get('error') is None and 'error_type' not in r, 'receipt records an error')
    need(r['run_id'] == case.RUN and r['request_sha256'] == REQUEST and r['model_hash'] == MODEL
         and r['admission_sha256'] == w.ADMISSION_SHA, 'receipt identity')
    need(all(r[key] == w.PLAN[key] for key in ('c121_original', 'c123_original', 'c124_original')),
         'receipt originals')
    need(r['c134_gate_negative'] == {'gate': w.PLAN['c134_gate_negative']['gate'],
                                     'receipt': w.PLAN['c134_gate_negative']['receipt']},
         'receipt C134 gate negative')
    need(r['completed'] is True and r['phase'] == 'verified_four_step_refined_domain_continuation'
         and r['disposition'] == 'REVIEW_ONLY', 'receipt decision')
    need(r['actual_positive_model_returns'] == r['sampler_updates'] == 4
         and r['completed_clips'] == 0 and r['full_clip'] is False
         and r['production_admitted'] is False and r['cuda_compared'] is False
         and r['generation_nfe'] is None, 'receipt scope')
    need(r['store_closed'] is True and r['store_open_count'] == 1 and r['head_load_count'] == 1
         and r['sealed_attention_handles'] == 2 and r['integer_registrations'] == 4
         and r['final_fills'] == [1] * 10 + [4] * 40
         and r['total_step_h2d_bytes'] == 4 * H2D and r['total_int8_launches'] == 10400,
         'receipt store/lifecycle')
    need(r['execution_gate_sha256'] == _sha(gate_raw), 'receipt gate hash')
    need(type(r['wall_s']) is float and 0 < r['wall_s'] < 2100, 'receipt wall limit')
    need(type(r['producer_s']) is float and 0 <= r['producer_s'] < 2100
         and type(r['store_setup_s']) is float and 0 <= r['store_setup_s'] < 2100
         and type(r['store_exit_s']) is float and 0 <= r['store_exit_s'] < 100, 'phase times')
    need(r['runtime'].get('process_math_modes_restored') is True, 'runtime math modes')
    budget = r['budget']
    need(budget['limit_s'] == 2100 and budget['safety'] == 1.1
         and len(budget['walk_projection_s']) == 4
         and all(type(x) is float and 0 < x < 500 for x in budget['walk_projection_s']), 'budget')
    steps = r['steps']
    need(type(steps) is list and len(steps) == 4 and [z['index'] for z in steps] == [0, 1, 2, 3],
         'step list')
    c123 = _parse((HERE / 'ts58_c123_20261210.json').read_bytes(), 262144)
    c123_walks = [_parse((HERE / f'walk-{i}.json').read_bytes(), 262144) for i in range(3)]
    if step_raws is not None:
        need(type(step_raws) is list and len(step_raws) == 4, 'four step files required')
    refined_sites = []
    timings = [r['producer_s'], r['store_setup_s'], r['store_exit_s']]
    for i, row in enumerate(steps):
        need(set(row) == STEP_KEYS and row['index'] == i
             and row['walk_file'] == f'walk-{i}.json'
             and row['walk_sha256'] == _sha(walk_raws[i]) and row['next_step_index'] == i + 1,
             'step row binding')
        if step_raws is not None:
            need(step_raws[i] == _wire(row), 'complete-step file differs from receipt row')
        detail = _parse(walk_raws[i], 1 << 20)
        need(walk_raws[i] == _wire(detail), 'walk is not the worker canonical JSON')
        _walk_aggregate(detail)
        counts = {k: sum(ROUTE(i, j) == k for j in range(50)) for k in
                  ('sealed-C79', 'sealed-C109-dual-limb', BACKEND)}
        poison = 0 if i < 2 else 50
        summary = {**{k: v for k, v in detail.items() if k != 'layers'},
                   'consumed_attention': counts, 'poison_launches': poison}
        need(row['walk'] == summary and counts == {k: sum(z['backend'] == k for z in detail['layers'])
                                                   for k in counts}, 'walk summary/routing')
        layers = detail['layers']
        for j, z in enumerate(layers):
            need(z.get('backend') == ROUTE(i, j), 'layer backend route')
            if i < 2:
                _row_history(z, c123_walks[i]['layers'][j], j)
            elif i == 2 and j < 49:
                need(z['domain']['certified'] is True and z['successful_int8_launches'] == 52
                     and set(z) == set(c123_walks[2]['layers'][j]), 'step 2 replay schema')
                _replay(z, {k: v for k, v in c123_walks[2]['layers'][j].items() if k != 'audit_s'})
            else:
                _row_novel(z, j, ROUTE(i, j))
                if z['domain'].get('method') == 'refined_partition':
                    refined_sites.append(dict(
                        step=i, layer=j, method=z['domain']['method'],
                        worst_head=z['domain']['worst_head'], cube_upper=z['domain']['cube_upper'],
                        unresolved=z['domain']['unresolved']))
        if i < 2:
            need(layers[0]['input_sha256'] == detail['first_input_live_sha256']
                 and layers[-1]['output_sha256'] == detail['final_live_sha256']
                 and all(layers[j]['input_sha256'] == layers[j - 1]['output_sha256'] for j in range(1, 50)),
                 'historical residual chain')
        elif i == 2:
            need(layers[49]['input_sha256'] == ENTRY, 'step 2 layer 49 entry')
        need(type(row['native_update']) is dict and set(row['native_update']) == {'video', 'audio'},
             'native update schema')
        for role in ('video', 'audio'):
            m = row['native_update'][role]
            need(type(m) is dict and set(m) == {'changed', 'delta', 'max_abs', 'max_normalized', 'words'}
                 and type(m['changed']) is int and type(m['words']) is int
                 and m['words'] == (1075200 if role == 'video' else 11392)
                 and 0 <= m['changed'] <= m['words']
                 and type(m['max_abs']) is float and math.isfinite(m['max_abs']) and m['max_abs'] >= 0
                 and type(m['max_normalized']) is float and math.isfinite(m['max_normalized'])
                 and type(m['delta']) is float and math.isfinite(m['delta']), 'native update numeric')
        need(type(row['audited_update_repack_s']) is float and 0 <= row['audited_update_repack_s'] < 5,
             'repack time')
        timings.append(row['audited_update_repack_s'])
        need(type(row['next_targets']) is list and len(row['next_targets']) == 2, 'next targets')
        for target in row['next_targets']:
            need(type(target) is dict and set(target) == {'dtype', 'finite', 'sha256', 'shape'}
                 and target['dtype'] == 'FP32' and target['finite'] is True
                 and isinstance(target['shape'], list) and target['shape']
                 and all(type(x) is int and x > 0 for x in target['shape']), 'next target receipt')
            _sha_str(target['sha256'])
        for key in ('model_clocks_f32le', 'next_native_clocks_f32le'):
            need(type(row[key]) is str and re.fullmatch('[0-9a-f]+', row[key]) is not None, 'clocks')
        if i < 2:
            need(all(row[key] == c123['steps'][i][key] for key in
                     ('native_update', 'next_step_index', 'next_native_clocks_f32le', 'next_targets',
                      'model_clocks_f32le')), 'C121/C123 native update changed')
        if i:
            need(row['model_clocks_f32le'] == steps[i - 1]['next_native_clocks_f32le'], 'clock chain')
    need(any(z['step'] == 2 and z['layer'] == 49 for z in refined_sites), 'missing refined layer 49')
    need(all(z['unresolved'] == [] for z in refined_sites), 'unresolved refined site')
    need(r['refined_sites'] == refined_sites, 'refined site manifest')
    need(all(z['domain'].get('method') != 'refined_partition'
             for i in (0, 1) for z in _parse(walk_raws[i], 1 << 20)['layers']),
         'refinement used in replay steps')
    measured = sum(timings) + sum(z['walk']['wall_audited_s'] for z in steps)
    need(measured <= r['wall_s'] < 2100, 'timing accounting/wall limit')
    return dict(run_id=r['run_id'], completed=True, phase=r['phase'], wall_s=r['wall_s'],
                refined_sites=refined_sites,
                largest_upper=max(z['cube_upper'] for z in refined_sites),
                walk_wall_s=[z['walk']['wall_audited_s'] for z in steps],
                producer_s=r['producer_s'], store_setup_s=r['store_setup_s'],
                store_exit_s=r['store_exit_s'], gate_sha=_sha(gate_raw), receipt_sha=_sha(receipt_raw),
                walk_sha=[_sha(x) for x in walk_raws])
