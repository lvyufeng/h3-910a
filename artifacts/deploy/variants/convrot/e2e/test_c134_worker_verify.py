"""Offline integration tests for c134_worker.verify_after using the real C123 originals.

These tests do not claim a device run: they substitute the missing step-2 layer-49 and step-3
walks with synthetic rows whose refined report is re-derived from the real C124 diagnostic
observations, then check that the verifier accepts the complete shape and rejects tampering.
"""
from copy import deepcopy
import json
from pathlib import Path
import unittest

if __package__:
    from . import c134_worker as w, c134_refined_certificate as cert
else:
    import c134_worker as w
    import c134_refined_certificate as cert

HERE = Path(__file__).resolve().parent


def real_report():
    r = json.loads((HERE / 'ts58_c124_20261210.json').read_bytes())
    d = r['diagnostic']
    rows = [dict(head=h['head'], qmax=h['qmax'], kmax=h['kmax'],
                 channel_units2=h['channel_units2'], proof=h['proof']) for h in d['heads']]
    report = cert.build_report(rows, d['original'])
    assert report['certified'] is True
    return report


def fixture():
    walks123 = [json.loads((HERE / f'walk-{i}.json').read_bytes()) for i in range(3)]
    report = real_report()
    row2 = dict(walks123[2]['layers'][0])
    row2.update(index=49, input_sha256=w.site.ENTRY, backend='sealed-C109-dual-limb',
                domain=deepcopy(report), successful_int8_launches=52,
                all_o_sha256='a' * 64, all_lse_sha256='b' * 64,
                poison_o_sha256='a' * 64, poison_lse_sha256='b' * 64)
    for key in ('tree', 'vector'):
        row2.pop(key, None)
    walk2 = deepcopy(walks123[2])
    walk2['layers'] = [deepcopy(z) for z in walks123[2]['layers'][:49]] + [row2]
    coarse = deepcopy(walks123[0]['layers'][0]['domain'])
    assert coarse['certified'] is True and coarse['method'] != 'refined_partition'
    layers3 = []
    for j in range(50):
        layers3.append(dict(index=j, input_sha256='%064x' % (j + 1), backend='sealed-C109-dual-limb',
                            domain=deepcopy(coarse), successful_int8_launches=52,
                            all_o_sha256='c' * 64, all_lse_sha256='d' * 64,
                            poison_o_sha256='c' * 64, poison_lse_sha256='d' * 64))
    walk3 = dict(first_input_live_sha256='e' * 64, layers=layers3)
    saved = {'walk-0': deepcopy(walks123[0]), 'walk-1': deepcopy(walks123[1]),
             'walk-2': walk2, 'walk-3': walk3}
    for i in range(4):
        saved[f'complete-step-{i}'] = {}
    r = dict(actual_positive_model_returns=4, sampler_updates=4, store_closed=True,
             store_open_count=1, head_load_count=1, sealed_attention_handles=2,
             integer_registrations=4, final_fills=[1] * 10 + [4] * 40,
             total_step_h2d_bytes=4 * w.p.H2D, total_int8_launches=10400,
             steps=[dict(index=i) for i in range(4)])
    return saved, walks123, r


class VerifyAfter(unittest.TestCase):
    def test_complete_synthetic_series_is_accepted_and_records_sites(self):
        saved, walks123, r = fixture()
        w.verify_after(saved, walks123, r)
        self.assertEqual([(s['step'], s['layer']) for s in r['refined_sites']], [(2, 49)])
        self.assertEqual(r['refined_sites'][0]['worst_head'], 9)
        self.assertEqual(r['refined_sites'][0]['cube_upper'], 15094.176521302916)

    def test_missing_refined_site_or_poison_mismatch_is_rejected(self):
        saved, walks123, r = fixture()
        saved['walk-2']['layers'][49]['domain'] = deepcopy(saved['walk-3']['layers'][0]['domain'])
        with self.assertRaisesRegex(ValueError, 'layer 49 was not refined-certified'):
            w.verify_after(saved, walks123, r)
        saved, walks123, r = fixture()
        saved['walk-3']['layers'][10]['poison_lse_sha256'] = 'x' * 64
        with self.assertRaisesRegex(ValueError, 'step 3 layer 10 incomplete'):
            w.verify_after(saved, walks123, r)
        saved, walks123, r = fixture()
        saved['walk-3']['layers'][10]['backend'] = 'sealed-C79'
        with self.assertRaisesRegex(ValueError, 'wrong step 3 routing'):
            w.verify_after(saved, walks123, r)

    def test_changed_prefix_layer_or_counts_are_rejected(self):
        saved, walks123, r = fixture()
        saved['walk-0']['layers'][5]['output_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'deterministic C119 replay drift'):
            w.verify_after(saved, walks123, r)
        saved, walks123, r = fixture()
        saved['walk-1']['layers'][37]['domain'] = deepcopy(saved['walk-1']['layers'][36]['domain'])
        with self.assertRaisesRegex(ValueError, 'deterministic C119 replay drift'):
            w.verify_after(saved, walks123, r)
        saved, walks123, r = fixture()
        r['total_int8_launches'] = 10399
        with self.assertRaisesRegex(ValueError, 'incomplete four-step series'):
            w.verify_after(saved, walks123, r)

    def test_partial_step_two_must_start_layer_49_at_original_entry(self):
        saved, walks123, r = fixture()
        saved['walk-2']['layers'][49]['input_sha256'] = '1' * 64
        with self.assertRaisesRegex(ValueError, 'partial prefix geometry or ingress'):
            w.verify_after(saved, walks123, r)


if __name__ == '__main__':
    unittest.main()
