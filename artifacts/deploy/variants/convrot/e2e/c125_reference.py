"""C125: reconcile the original scalar records. No torch import or worker entry point."""
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import statistics
import struct

if __package__:
    from . import c98_sampler_trace as c98
else:
    import c98_sampler_trace as c98

ROOT = Path(__file__).resolve().parent
REQUEST = '868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1'
SGL_REQUEST = '42e19ca9bba576ef36d03676ebdb8dda6aefb7cb258019ab2f382ae90f2679f7'
C112 = '5dc570d4289739921d608bd8c3eaccf59d796ab43b0f347e5ebef98689f17333'
C123 = '202c0e3a4cd0cd0eb31bac1df1aa848fe3ca1545a33eaafb2d98764a25fafc68'
BASE = '02423a3719dd17ff6ae4c062249a626bd0ad692b6cb4ad9d9d086e685bf4f38f'
SUMMARY = '31e05c8736657d430969e704fc6eee87c63351246bf08ee953db34247680829e'
RAW = '66dce6ce257ca57eaaf751c00badc17da3a8ef7754fb8f2c91b2dac2696cda99'
SOURCES = {'c98_sampler_trace.py': '3873e08f12f79984146bb26eeb5a3ec719859d3f4561e9810a483c7e7e4f2faf',
           'sgl_schedule.py': 'ca20ea9fd4304bcca8f3aa4bd31aad25b551239c40d06b1ed940dae93585aa15'}
PROJECTIONS = {'attn.qkv_proj': [21504, 5376], 'attn.out_proj': [5376, 7168],
               'mlp.fc1': [28672, 5376], 'mlp.fc2': [5376, 14336]}
need = c98._need


def digest(data):
    return sha256(data).hexdigest()


def _record(path, expected):
    c98._verify_files(path.parent, {path.name: expected})
    data = path.read_bytes()
    need(digest(data) == expected, 'record changed: ' + path.name)
    return json.loads(data), len(data)


def reference():
    """Return the C98 request and the pinned, explicitly *partial* C123 observation."""
    c98._verify_files(ROOT, SOURCES)
    admission, _ = _record(ROOT/'c112-admission.json', C112)
    r, _ = _record(ROOT/'ts58_c123_20261210.json', C123)
    q = admission['request']
    # C112 hashes a compact JSON value without LF; C98 uses a different schema and LF.
    need(digest(c98._canonical(q)[:-1]) == admission['request_sha256'] == r['request_sha256'] == REQUEST
         and q['base_schedule'] is None and q['edits'] is q['pdd'] is q['lora'] is False
         and q['seed'] == r['live_noise']['positional_seed_and_dims']['seed'] == 20261210
         and r['model_hash'] == c98.sgl.DIT, 'unexpected seascape identity')
    first = c98._decode_clocks(r['model_role_f64le'], 'd', 4)
    req = {k: q[k] for k in ('task', 'width', 'height', 'frames', 'fps', 'anchor_indices', 'seed', 'requested_steps')}
    req.update(video_flow_shift=q['video_shift'], audio_flow_shift=q['audio_shift'],
               imgvid_aug=first[2], audio_aug=first[3], prompt_sha256=digest(q['prompt'].encode()),
               first_frame_sha256=q['input_files_sha256']['first'], last_frame_sha256=q['input_files_sha256']['last'])
    need(c98.request_sha256(req) == SGL_REQUEST, 'wrong C98 identity')
    steps = r['steps']
    need(r['actual_positive_model_returns'] == r['sampler_updates'] == 2 and r['generation_nfe'] is None
         and r['completed_clips'] == 0 and not r['completed'] and not r['full_clip']
         and tuple(r['role_names']) == c98._ROLES and [s['index'] for s in steps] == [0, 1, 2]
         and 'partial_walk_sha256' in steps[2] and 'native_update' not in steps[2]
         and all(steps[i]['next_native_clocks_f32le'] == steps[i+1]['model_clocks_f32le'] for i in range(2)),
         'C123 is two updates plus a third ingress, NOT a generation')
    for role in ('video', 'audio'):
        t = r['native_tables'][role]
        need(len(c98.sgl._decode(t['f32le'])) == t['boundaries'] == t['intervals'] + 1 == 51
             and digest(bytes.fromhex(t['f32le'])) == t['sha256'], 'bad original ' + role + ' table')
    return req, r


def ingress(profile, *, prompt, first, last):
    """Only for the independently admitted worker's actual pre-transform bytes, not URLs."""
    need(type(profile) is dict and set(profile) == set(c98._BUCKET) | {'seed'}
         and type(prompt) is str and all(type(b) is bytes and 0 < len(b) <= 8 << 20 for b in (first, last)),
         'missing original inputs')
    req = dict(profile, prompt_sha256=digest(prompt.encode()), first_frame_sha256=digest(first),
               last_frame_sha256=digest(last))
    need(c98.request_sha256(req) == SGL_REQUEST, 'mismatched prompt, PNG bytes, seed or profile')
    return req


def compare_tables(schedule, r):
    for role in ('video', 'audio'):
        need(schedule[role+'_f32le'] == r['native_tables'][role]['f32le'], 'C123 ' + role + ' sigma drift')


def reconcile(trace, *, install_sha256, execution_sha256):
    """Do not fill in unobserved 910A steps, or treat the requested count as measured NFE."""
    _, r = reference()
    schedule, fields = c98.validate_trace(trace, request_sha=SGL_REQUEST, install_receipt_sha256=install_sha256,
                                          execution_receipt_sha256=execution_sha256)
    compare_tables(schedule, r)
    words = trace['clock_words']
    names = ('video', 'audio', 'image_anchor', 'audio_ref_role')
    series = [c98._decode_clocks(words[k+'_branch_t_f64le'], 'd', fields['nfe']) for k in names]
    need(c98._clock_words([x[0] for x in series], 'd') == r['model_role_f64le']
         and words['model_unique_t_f32le'][0] == r['unique_f32le'], 'C123 first role drift')
    for i, step in enumerate(r['steps']):
        observed = bytes.fromhex(words['video_step_table_f32le'][8*i:8*i+8] +
                                 words['audio_step_table_f32le'][8*i:8*i+8]) + struct.pack('<f', series[2][i])
        need(observed.hex() == step['model_clocks_f32le'], 'C123 packed-clock prefix drift')
    return fields


def history(rows, raw, summary, target_seed):
    workload = summary['workload']
    need(len(rows) == len({x['job_id'] for x in rows}) == raw['completed'] == workload['clips'] == 24
         and raw['failed'] == 0 and raw['lanes'] == workload['lanes'] == 8 and raw['waves'] == workload['waves'] == 3
         and {(x['lane'], x['wave']) for x in rows} == {(i, j) for i in range(8) for j in range(3)},
         'incomplete historical matrix')
    for x in rows:
        need(x['seed'] == 1200 + 100*x['wave'] + x['lane'] and x['port'] == 8010 + 10*x['lane']
             and x['status'] == 'completed' and x['error'] is None and x['polls'] > 0
             and x['size'] == '800x448' and x['server_seconds'] == '4.458333'
             and abs(x['done_epoch'] - x['submit_epoch'] - x['wall_s']) <= .0005, 'bad status row')
    walls = sorted(x['wall_s'] for x in rows)
    inference = sorted(x['inference_time_s'] for x in rows)
    p95 = walls[ceil(.95*len(walls))-1]
    mean, median = statistics.mean(walls), statistics.median(walls)
    rate = len(rows)*3600 / raw['elapsed_s']
    need(walls == raw['wall_s_sorted'] == workload['submit_wall_sorted'] and
         inference == raw['server_inference_s'] == workload['server_inference_s_sorted'] and
         p95 == raw['p95_wall_s'] == workload['submit_wall_p95_s'] and
         round(mean, 3) == raw['mean_wall_s'] == workload['submit_wall_mean_s'] and
         round(median, 2) == workload['submit_wall_median_s'] and raw['elapsed_s'] == workload['elapsed_s']
         and round(rate, 2) == raw['clips_per_hour'] == workload['clips_per_hour_8_lanes'], 'historical aggregates drift')
    waves = [[x['submit_epoch'] for x in rows if x['wave'] == i] for i in range(3)]
    by_lane = [sorted((x for x in rows if x['lane'] == i), key=lambda x: x['wave']) for i in range(8)]
    gaps = [b['submit_epoch']-a['done_epoch'] for lane in by_lane for a, b in zip(lane, lane[1:])]
    need(min(gaps) >= 0, 'overlapping same-lane windows')
    overlaps = sum(any(y['lane'] != x['lane'] and y['submit_epoch'] < x['done_epoch'] and
                       y['done_epoch'] > x['submit_epoch'] for y in rows) for x in rows)
    return dict(completed_statuses=len(rows), other_lane_overlap_count=overlaps,
                matching_seed_count=sum(x['seed'] == target_seed for x in rows),
                wave_submit_spread_s=[round(max(w)-min(w), 6) for w in waves],
                largest_same_lane_resubmit_gap_ms=round(1000*max(gaps), 4),
                status_mean_s=round(mean, 6), status_median_s=median, status_nearest_rank_p95_s=p95,
                elapsed_reported_s=raw['elapsed_s'], epoch_span_s=round(max(x['done_epoch'] for x in rows)
                                                                    - min(x['submit_epoch'] for x in rows), 6),
                eight_lane_statuses_per_hour=round(rate, 6), isolated_qualified_samples=0,
                actual_nfe=None, verified_download_p95_s=None, qualified_clips_per_hour=None)


def audit():
    req, r = reference()
    base, _ = _record(ROOT.parent/'ts133_baseline_20261207.json', BASE)
    summary, _ = _record(ROOT.parent/'ts133_benchmark_20261209.json', SUMMARY)
    detail, size = _record(ROOT.parent/'ts133_benchmark_raw_20261209.json', RAW)
    dit, archived = base['dit'], summary['evidence']
    need(dit['original_host_full_sha256'] == r['model_hash'] and dit['original_host_hashed_bytes'] == 20970379616
         and dit['projection_weight_shapes_nk'] == PROJECTIONS and dit['observed_convrot_group_size'] == 256
         and digest(summary['request']['prompt'].encode()) == req['prompt_sha256'] and archived['bytes'] == size,
         'unexpected historical scope')
    return dict(schema='h3.c125.offline_only/v1', new_hardware_work=False, parity=None,
                sources=dict(c112=C112, c123=C123, baseline=BASE, summary=SUMMARY, **SOURCES),
                c112_request_sha256=REQUEST, c98_request_sha256=SGL_REQUEST, request=req, dit_sha256=r['model_hash'],
                requested_audio=dict(sample_rate_hz=32000, channels=2),
                ts58_prefix=dict(returns=r['actual_positive_model_returns'], updates=r['sampler_updates'],
                                 ingress_f32le=[x['model_clocks_f32le'] for x in r['steps']],
                                 sigmas_sha256={k: v['sha256'] for k, v in r['native_tables'].items()},
                                 generation_nfe=r['generation_nfe'], clips=r['completed_clips']),
                archive=dict(committed_bytes=size, committed_sha256=RAW, declared=archived,
                             matches_declared_sha256=RAW == archived['sha256'], explanation=None),
                historical_status_only=history(detail['results'], detail['summary'], summary, req['seed']),
                ts133_isolated_trace=None, ts133_qualified_av=None, paired_service_result=None)


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False))
