"""Summarize C140 baseline, C141 lean, C142 lean+cache and C143 repeat.

Reads only the collected receipts and optional clip frame comparison. This is a
diagnostic timing/equivalence summary; it makes no P95, throughput, quality,
CUDA-parity or production claim.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

E = Path(__file__).resolve().parent
C140 = E / 'ts58_c140_20261210.json'
C141 = E / 'ts58_c141_20261210.json'
C142 = E / 'ts58_c142_20261210.json'
C143 = E / 'ts58_c143_20261210.json'
CLIP_COMPARE = E / 'clip_compare_c140_c142_c143_20261226.json'
C140_CLIP = 'bca2354b5c949f766807cc25b60013a9fde4c2a8f85494d18521f68faa1f7165'


def _steps(r, key):
    rows = []
    for s in r.get('steps', ()):
        w = s['walk']
        rows.append({
            'index': s['index'],
            'wall_s': w.get('wall_lean_s', w.get('wall_audited_s')),
            'backbone_s': w.get('backbone_s', w.get('backbone_including_oracles_s')),
            'layout_read_pack_s': w.get('layout_read_pack_s'),
            'h2d_submit_sync_s': w.get('h2d_submit_sync_s'),
            'heads_s': w.get('heads_s'),
            'input_and_scratch_s': w.get('input_and_scratch_s'),
            'h2d_bytes': w.get('h2d_bytes'),
            'int8_launches': w.get('int8_launches'),
            'peak_reserved': w.get('peak_reserved'),
            'peak_allocated': w.get('peak_allocated'),
            'update_repack_s': s.get('audited_update_repack_s'),
            'cache': s.get('cache'),
        })
    return rows


def _agg(rows):
    walls = [x['wall_s'] for x in rows]
    out = {
        'count': len(rows),
        'steps_sum_s': sum(walls),
        'steps_median_s': statistics.median(walls) if walls else None,
        'steps_mean_s': statistics.mean(walls) if walls else None,
        'steps_min_s': min(walls) if walls else None,
        'steps_max_s': max(walls) if walls else None,
        'sum_backbone_s': sum(x['backbone_s'] for x in rows),
        'sum_layout_read_pack_s': sum(x['layout_read_pack_s'] for x in rows),
        'sum_h2d_submit_sync_s': sum(x['h2d_submit_sync_s'] for x in rows),
        'sum_heads_s': sum(x['heads_s'] for x in rows),
        'sum_input_and_scratch_s': sum(x['input_and_scratch_s'] for x in rows),
        'max_peak_reserved_bytes': max((x['peak_reserved'] or 0) for x in rows),
        'max_peak_allocated_bytes': max((x['peak_allocated'] or 0) for x in rows),
        'sum_temp_copy_and_h2d_sync_s': sum(
            (x['cache'] or {}).get('temp_copy_and_h2d_sync_s', 0.0) for x in rows),
    }
    return out


def _one(path, label, key):
    if not path.exists():
        return None
    r = json.loads(path.read_text())
    rows = _steps(r, key)
    decode = r.get('decode')
    media = r.get('media') or {}
    clip = r.get('clip')
    clip_sha = (clip or {}).get('sha256') or media.get('bytes_sha256')
    return {
        'key': key,
        'label': label,
        'run_id': r['run_id'],
        'completed': r['completed'],
        'phase': r.get('phase'),
        'disposition': r.get('disposition'),
        'error': r.get('error'),
        'error_type': r.get('error_type'),
        'wall_s': r.get('wall_s'),
        'producer_s': r.get('producer_s'),
        'store_setup_s': r.get('store_setup_s'),
        'store_exit_s': r.get('store_exit_s'),
        'store_closed': r.get('store_closed'),
        'generation_nfe': r.get('generation_nfe'),
        'completed_clips': r.get('completed_clips'),
        'full_clip': r.get('full_clip'),
        'production_admitted': r.get('production_admitted'),
        'cuda_compared': r.get('cuda_compared'),
        'strict_clip_gate_passed': (None if key == 'c141' else
                                    (r['completed'] is True and clip_sha == C140_CLIP)),
        'clip_bytes': media.get('bytes', (clip or {}).get('bytes')),
        'clip_sha256': clip_sha,
        'in_memory_terminal': r.get('terminal') is not None,
        'steps': rows,
        'steps_agg': _agg(rows),
        'decode_stages_s': (None if not decode else {
            k: (v['end_ns'] - v['start_ns']) / 1e9 for k, v in decode.get('stages', {}).items()
        }),
        'media': r.get('media'),
        'clip': clip,
        'cache_equal_to_c118_rollup': (
            r.get('cache_receipt', {}).get('entries_sha256')
            == 'a532ace7aa2053bf6f1a097ab5d27afceabae4a6961557efd682114d5b9a7768'
            if r.get('cache_receipt') else None),
        'cache': None if not r.get('cache_receipt') else {
            'plan': r.get('cache_plan'),
            'receipt': r.get('cache_receipt'),
        },
    }


def _equivalence(a, b):
    def clip_sha(row):
        return ((row.get('clip') or {}).get('sha256')
                or (row.get('media') or {}).get('bytes_sha256'))
    return {
        'all_steps_targets_equal': all(
            a['steps'][i]['next_targets'] == b['steps'][i]['next_targets']
            for i in range(len(a['steps']))),
        'terminal_equal': a.get('terminal') == b.get('terminal'),
        'refined_sites_equal': a.get('refined_sites') == b.get('refined_sites'),
        'media_equal': a.get('media') == b.get('media'),
        'clip_sha256_equal': clip_sha(a) == clip_sha(b),
        'a_clip_sha256': clip_sha(a),
        'b_clip_sha256': clip_sha(b),
    }


def main():
    c140 = _one(C140, 'C140 single-card audited baseline', 'c140')
    c141 = _one(C141, 'C141 four-step lean (no cache)', 'c141')
    c142 = _one(C142, 'C142 fifty-step lean + immutable host cache', 'c142')
    c143 = _one(C143, 'C143 repeat fifty-step lean + immutable host cache', 'c143')
    out = {
        'schema': 'h3.convrot.lean_perf_report/v2',
        'scope': ('single-card diagnostic timing and equivalence vs the pinned C140 audited run; '
                  'no P95/throughput/quality/4090/production claim'),
        'c140': c140, 'c141': c141, 'c142': c142, 'c143': c143,
        'comparisons': {},
        'limitations': [
            'single observation(s), not P95, throughput, or qualified clips/hour',
            'C141-C143 are diagnostic lean paths; C140 per-layer audit is not present',
            'C142 and C143 failed the pre-registered strict C140 media/clip SHA gate; all 50 DiT '
            'steps, terminal rows, sampler ledger and refined sites equal C140',
            'C142 and C143 have identical code and bit-identical terminal rows but produce different '
            'video MP4s; audio PCM is bit-identical across C140/C142/C143; the video decode stage '
            'is not bitwise reproducible run-to-run on this path (exact operator not localized)',
            'no 4090 comparison: ts-133 unreachable; no quality/blind evaluation, no production admission',
            'host cache and lean path are not adopted for production pending user decision on an '
            'authorized decode-equivalence criterion',
        ],
    }
    if c140 and c141:
        out['comparisons']['c141_vs_c140_first4'] = {
            'steps_sum_ratio': (c141['steps_agg']['steps_sum_s'] /
                                sum(x['wall_s'] for x in c140['steps'][:4])),
            'per_step': [
                {'index': i, 'c140_s': c140['steps'][i]['wall_s'],
                 'c141_s': c141['steps'][i]['wall_s'],
                 'speedup': c140['steps'][i]['wall_s'] / c141['steps'][i]['wall_s']}
                for i in range(min(4, len(c141['steps'])))
            ],
        }
    r140 = json.loads(C140.read_text())
    r141 = json.loads(C141.read_text()) if C141.exists() else {}
    for key, row in (('c142', c142), ('c143', c143)):
        if row is None:
            continue
        rr = json.loads((C142 if key == 'c142' else C143).read_text())
        out['comparisons'][key + '_vs_c140'] = {
            'total_wall_ratio': c140['wall_s'] / row['wall_s'],
            'steps_sum_ratio': c140['steps_agg']['steps_sum_s'] / row['steps_agg']['steps_sum_s'],
            'median_step_ratio': c140['steps_agg']['steps_median_s'] / row['steps_agg']['steps_median_s'],
            'total_wall_saving_s': c140['wall_s'] - row['wall_s'],
            'steps_sum_saving_s': c140['steps_agg']['steps_sum_s'] - row['steps_agg']['steps_sum_s'],
            'producer_saving_s': c140['producer_s'] - row['producer_s'],
            'store_saving_s': c140['store_setup_s'] - row['store_setup_s'],
            'decode_stages_c140_s': c140['decode_stages_s'],
            'decode_stages_' + key + '_s': row['decode_stages_s'],
            'equivalence': _equivalence(rr, r140),
            'steps_4step_subset_equal_c141': all(
                rr['steps'][i]['next_targets'] == r141['steps'][i]['next_targets']
                and rr['steps'][i]['walk']['video'] == r141['steps'][i]['walk']['video']
                and rr['steps'][i]['walk']['audio'] == r141['steps'][i]['walk']['audio']
                for i in range(4)),
        }
    if c142 and c143:
        r142 = json.loads(C142.read_text())
        r143 = json.loads(C143.read_text())
        out['comparisons']['c143_vs_c142'] = {
            'wall_s_142': c142['wall_s'], 'wall_s_143': c143['wall_s'],
            'steps_sum_s_142': c142['steps_agg']['steps_sum_s'],
            'steps_sum_s_143': c143['steps_agg']['steps_sum_s'],
            'median_step_s_142': c142['steps_agg']['steps_median_s'],
            'median_step_s_143': c143['steps_agg']['steps_median_s'],
            'equivalence': _equivalence(r143, r142),
            'cache_entries_equal': r143['cache_receipt']['entries_sha256']
            == r142['cache_receipt']['entries_sha256'],
        }
    if CLIP_COMPARE.exists():
        cc = json.loads(CLIP_COMPARE.read_text())
        out['clip_frame_compare'] = {
            'source': CLIP_COMPARE.name,
            'clips': {path.split('/')[-2]: {k: val for k, val in meta.items()
                                            if k in ('clip_bytes', 'clip_sha256', 'frames',
                                                     'width', 'height', 'pcm_sha256',
                                                     'audio_samples', 'sample_rate')}
                      for path, meta in cc['clips'].items()},
            'pairs': [
                {
                    'a': pair['a_path'].split('/')[-2],
                    'b': pair['b_path'].split('/')[-2],
                    'video': {k: pair['video'][k] for k in (
                        'frames_identical', 'first_differing_frame', 'first_diff_max_abs',
                        'first_diff_mean_abs', 'first_diff_values', 'max_abs_overall',
                        'mean_abs_overall')},
                    'audio': {k: pair['audio'][k] for k in (
                        'samples_identical', 'max_abs_diff', 'differing_samples',
                        'a_samples', 'b_samples')},
                }
                for pair in cc['pairs']
            ],
        }
    raw = (json.dumps(out, allow_nan=False, sort_keys=True, indent=2) + '\n').encode()
    (E / 'lean_report.json').write_bytes(raw)
    print(json.dumps({k: (None if v is None else
                          dict(run_id=v['run_id'], completed=v['completed'],
                               strict_gate=v['strict_clip_gate_passed']))
                      for k, v in (('c140', c140), ('c141', c141),
                                   ('c142', c142), ('c143', c143))}, sort_keys=True))


if __name__ == '__main__':
    main()
