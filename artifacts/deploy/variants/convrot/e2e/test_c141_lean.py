"""Offline checks for the C141/C142 lean comparator (no device, no worker run).

The tests construct lean-shaped walk rows from the committed C140 readback and
confirm that the exact same data passes the strict C140 comparator, while a
single altered video receipt, per-layer domain or transition target fails.
"""
import json
import unittest
from copy import deepcopy
from pathlib import Path

import c141_lean_runtime as runtime

E = Path(__file__).resolve().parent
C140 = E / 'c140_readback_20261224'


def lean_detail(walk):
    d = deepcopy({k: v for k, v in walk.items() if k != 'layers'})
    d['final_all_rows_sha256'] = walk['layers'][-1]['all_rows_sha256']
    d['wall_lean_s'] = 0.0
    d['backbone_s'] = 0.0
    d['peak_allocated'] = 0
    d['layers'] = []
    for layer in walk['layers']:
        row = {k: layer[k] for k in ('index', 'backend', 'domain', 'score_abs_bound',
                                     'successful_int8_launches', 'tiles') if k in layer}
        if 'dense' in layer:
            row['dense'] = layer['dense']
        row['layer_s'] = 0.0
        d['layers'].append(row)
    return d


class LeanComparator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = json.loads((E / 'ts58_c140_20261210.json').read_text())
        cls.walks = [json.loads((C140 / f'walk-{i}.json').read_text()) for i in range(50)]

    def test_route_counts_match_c140(self):
        for i in range(50):
            self.assertEqual(runtime._route_counts(i), self.ref['steps'][i]['walk']['consumed_attention'])

    def test_lean_walks_and_transitions_pass(self):
        for i in range(50):
            runtime._compare_walk(i, lean_detail(self.walks[i]), self.ref['steps'][i], self.walks[i])
            runtime._compare_transition(i, self.ref['steps'][i], self.ref['steps'][i])

    def test_refined_sites_match(self):
        saved = {f'walk-{i}': lean_detail(self.walks[i]) for i in range(50)}
        self.assertEqual(runtime._refined_sites(saved, 50), self.ref['refined_sites'])
        self.assertEqual(runtime._refined_sites(saved, 4),
                         [x for x in self.ref['refined_sites'] if x['step'] < 4])

    def test_altered_receipt_rejected(self):
        for field in ('video', 'audio', 'final_live_sha256'):
            d = lean_detail(self.walks[2])
            if field == 'final_live_sha256':
                d[field] = '0' * 64
            else:
                d[field]['sha256'] = '0' * 64
            with self.assertRaises(ValueError):
                runtime._compare_walk(2, d, self.ref['steps'][2], self.walks[2])

    def test_altered_domain_rejected(self):
        d = lean_detail(self.walks[1])
        d['layers'][37]['domain'] = dict(d['layers'][37]['domain'], certified=False)
        with self.assertRaises(ValueError):
            runtime._compare_walk(1, d, self.ref['steps'][1], self.walks[1])

    def test_altered_transition_rejected(self):
        row = dict(self.ref['steps'][49])
        row['next_targets'] = [dict(x) for x in row['next_targets']]
        row['next_targets'][0]['sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            runtime._compare_transition(49, row, self.ref['steps'][49])


if __name__ == '__main__':
    unittest.main()
