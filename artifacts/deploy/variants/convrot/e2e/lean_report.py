"""Summarize the C140 baseline, C141 four-step lean and C142 lean+cache runs.

Reads only the collected receipts. This is a diagnostic timing/equivalence
summary; it makes no P95, throughput, quality, CUDA-parity or production claim.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

E = Path(__file__).resolve().parent
C140 = E / 'ts58_c140_20261210.json'
C141 = E / 'ts58_c141_20261210.json'
C142 = E / 'ts58_c142_20261210.json'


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
            'update_repack_s': s.get('audited_update_repack_s'),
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
        'sum_layout_read_pack_s': sum(x['layout_read_pack_s'] for x in rows),
        'sum_h2d_submit_sync_s': sum(x['h2d_submit_sync_s'] for x in rows),
        'sum_heads_s': sum(x['heads_s'] for x in rows),
        'sum_input_and_scratch_s': sum(x['input_and_scratch_s'] for x in rows),
        'max_peak_reserved_bytes': max((x['peak_reserved'] or 0) for x in rows),
    }
    return out


def _one(path, label, key):
    if not path.exists():
        return None
    r = json.loads(path.read_text())
    rows = _steps(r, key)
    decode = r.get('decode')
    return {
        'key': key,
        'label': label,
        'run_id': r['run_id'],
        'completed': r['completed'],
        'phase': r.get('phase'),
        'disposition': r.get('disposition'),
        'error': r.get('error'),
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
        'steps': rows,
        'steps_agg': _agg(rows),
        'decode_stages_s': (None if not decode else {
            k: (v['end_ns'] - v['start_ns']) / 1e9 for k, v in decode.get('stages', {}).items()
        }),
        'media': r.get('media'),
        'clip': r.get('clip'),
        'cache': None if not r.get('cache_receipt') else {
            'plan': r.get('cache_plan'),
            'receipt': r.get('cache_receipt'),
        },
    }


def main():
    c140 = _one(C140, 'C140 single-card audited baseline', 'c140')
    c141 = _one(C141, 'C141 four-step lean (no cache)', 'c141')
    c142 = _one(C142, 'C142 fifty-step lean + immutable host cache', 'c142')
    out = {
        'schema': 'h3.convrot.lean_perf_report/v1',
        'scope': 'single-card diagnostic timing compared to C140 audited run; no P95/throughput/quality/4090/production claim',
        'c140': c140, 'c141': c141, 'c142': c142,
        'comparisons': {},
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
    if c140 and c142:
        r140 = json.loads(C140.read_text())
        r142 = json.loads(C142.read_text())
        out['comparisons']['c142_vs_c140'] = {
            'total_wall_ratio': c140['wall_s'] / c142['wall_s'],
            'steps_sum_ratio': c140['steps_agg']['steps_sum_s'] / c142['steps_agg']['steps_sum_s'],
            'median_step_ratio': c140['steps_agg']['steps_median_s'] / c142['steps_agg']['steps_median_s'],
            'total_wall_saving_s': c140['wall_s'] - c142['wall_s'],
            'steps_sum_saving_s': (c140['steps_agg']['steps_sum_s'] -
                                   c142['steps_agg']['steps_sum_s']),
            'producer_saving_s': c140['producer_s'] - c142['producer_s'],
            'store_saving_s': c140['store_setup_s'] - c142['store_setup_s'],
            'decode_stages_c140_s': c140['decode_stages_s'],
            'decode_stages_c142_s': c142['decode_stages_s'],
            'equivalence': {
                'terminal_equal': r142.get('terminal') == r140.get('terminal'),
                'media_equal': r142.get('media') == r140.get('media'),
                'clip_sha256_equal': (r142.get('clip', {}).get('sha256') ==
                                      r140.get('media', {}).get('bytes_sha256')),
                'all_steps_targets_equal': all(
                    r142['steps'][i]['next_targets'] ==
                    r140['steps'][i]['next_targets']
                    for i in range(50)),
            },
            'limitations': [
                'single observation, not P95 or throughput',
                'diagnostic lean path; C140 per-step audit removed',
                'no 4090 comparison; ts-133 unavailable',
                'no quality/blind evaluation or production admission',
            ],
        }
    raw = (json.dumps(out, allow_nan=False, sort_keys=True, indent=2) + '\n').encode()
    (E / 'lean_report.json').write_bytes(raw)
    print(json.dumps({k: (None if v is None else v['run_id']) for k, v in
                      (('c140', c140), ('c141', c141), ('c142', c142))}, sort_keys=True))


if __name__ == '__main__':
    main()
