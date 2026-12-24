"""Offline checks for C140's fifty-step verifier and native update certificates.

The synthetic continuation after C135's real four-step readback does not claim
a device execution; it exercises the full 50-row acceptance path and the
tamper rejections using the real request sigma tables and the real C135
prefix rows.
"""
from copy import deepcopy
import json
from pathlib import Path
import struct
import unittest

if __package__:
    from . import c140_worker as w
else:
    import c140_worker as w

HERE = Path(__file__).resolve().parent


def fp32(shape, ch):
    return dict(dtype='FP32', finite=True, sha256=(ch * 64)[:64], shape=list(shape))


def synth_layers(step, start, coarse):
    layers = []
    cur = '%064x' % (start + 100000)
    for j in range(50):
        nxt = '%064x' % (start + 100001 + j)
        layers.append(dict(
            index=j, input_sha256=cur, backend='sealed-C109-dual-limb',
            domain=deepcopy(coarse), score_abs_bound=coarse['cube_upper'],
            tree=dict(words=3328, passed=True, max_abs=1e-3, max_row_rrmse=1e-4, violations=0),
            vector=dict(words=3328, passed=True, max_abs=1e-3, max_row_rrmse=1e-4, violations=0),
            sample_sha256='1' * 64, reference_sha256='2' * 64, vector_reference_sha256='3' * 64,
            lse=dict(all_finite=True, violations=0, max_abs=1e-6),
            all_o_sha256='4' * 64, all_lse_sha256='5' * 64,
            poison_o_sha256='4' * 64, poison_lse_sha256='5' * 64,
            successful_int8_launches=52, tiles=deepcopy(w.TILES),
            all_rows_sha256='6' * 64, output_sha256=nxt, audit_s=5.5))
        cur = nxt
    return layers


def fixture():
    r135 = json.loads((HERE / 'ts58_c135_20261210.json').read_bytes())
    walks135 = [json.loads((HERE / f'c135_readback_20261217/walk-{i}.json').read_bytes())
                for i in range(4)]
    steps135 = [json.loads((HERE / f'c135_readback_20261217/complete-step-{i}.json').read_bytes())
                for i in range(4)]
    tables = r135['native_tables']
    sigv = struct.unpack('<51f', bytes.fromhex(tables['video']['f32le']))
    siga = struct.unpack('<51f', bytes.fromhex(tables['audio']['f32le']))
    coarse = deepcopy(walks135[2]['layers'][0]['domain'])
    assert coarse['method'] == 'global' and coarse['certified'] is True

    saved, steps = {}, []
    for i in range(50):
        if i < 4:
            detail = deepcopy(walks135[i])
            row = deepcopy(steps135[i])
            if i >= 2:
                for j, z in enumerate(detail['layers']):
                    assert w._row_novel(z, j, 'sealed-C109-dual-limb') == (j == 49)
        else:
            layers = synth_layers(i, 1000 * i, coarse)
            detail = dict(
                first_input_live_sha256=layers[0]['input_sha256'],
                layers=layers, input_and_scratch_s=1.5,
                backbone_including_oracles_s=270.0, heads_s=0.7,
                video=fp32((11200, 96), 'a'), audio=fp32((356, 32), 'b'),
                final_live_sha256=layers[-1]['output_sha256'],
                int8_launches=2600, h2d_bytes=w.p.H2D, layout_read_pack_s=0.1,
                h2d_submit_sync_s=2.0, peak_reserved=9 << 30, wall_audited_s=277.0)
            row = dict(index=i, model_clocks_f32le=w._clocks(sigv, siga, i),
                       next_step_index=i + 1,
                       next_targets=[fp32((11200, 96), 'c0'), fp32((356, 32), 'd0')],
                       native_update=dict(
                           video=dict(words=11200 * 96, changed=1000000,
                                      delta=sigv[i] - sigv[i + 1], max_abs=4.7e-7,
                                      max_normalized=0.05),
                           audio=dict(words=356 * 32, changed=11392,
                                      delta=siga[i] - siga[i + 1], max_abs=2.4e-7,
                                      max_normalized=0.03)),
                       audited_update_repack_s=0.05)
            if i < 49:
                row['next_native_clocks_f32le'] = w._clocks(sigv, siga, i + 1)
            else:
                row['terminal_rows'] = True
        summary = {k: v for k, v in detail.items() if k != 'layers'}
        summary.update(consumed_attention=w.routes_of(detail),
                       poison_launches=0 if i < 2 else 50)
        row['walk'] = summary
        row['walk_file'] = f'walk-{i}.json'
        row['walk_sha256'] = w.p.w.sh(w.canon(detail))
        steps.append(row)
        saved[f'walk-{i}'] = detail
    for i, row in enumerate(steps):
        saved[f'complete-step-{i}'] = row
        row['walk_sha256'] = w.p.w.sh(w.canon(saved[f'walk-{i}']))
    complete_hashes = [w.p.w.sh(w.canon(saved[f'complete-step-{i}'])) for i in range(50)]
    r = dict(run_id=w.RUN, request_sha256=w.site.REQUEST, model_hash=w.site.MODEL,
             native_tables=tables, steps=steps, complete_step_sha256=complete_hashes,
             actual_positive_model_returns=50, sampler_updates=50, store_closed=True,
             store_open_count=1, head_load_count=1, sealed_attention_handles=2,
             integer_registrations=4, final_fills=[1] * 10 + [50] * 40,
             total_step_h2d_bytes=50 * w.p.H2D, total_int8_launches=50 * 2600,
             terminal={}, completed=True, phase='fixture', completed_clips=1,
             full_clip=True, generation_nfe=50)
    saved['vae-extra'] = {'condition': True}
    return saved, r, walks135, steps135


def refresh(saved, r, i):
    detail = saved[f'walk-{i}']
    row = r['steps'][i]
    summary = {k: v for k, v in detail.items() if k != 'layers'}
    summary.update(consumed_attention=w.routes_of(detail),
                   poison_launches=0 if i < 2 else 50)
    row['walk'] = summary
    row['walk_sha256'] = w.p.w.sh(w.canon(detail))
    saved[f'complete-step-{i}'] = row
    r['complete_step_sha256'][i] = w.p.w.sh(w.canon(row))


class VerifySteps(unittest.TestCase):
    def test_full_fifty_step_series_is_accepted(self):
        saved, r, walks135, steps135 = fixture()
        sites = w.verify_steps(saved, r, walks135, steps135)
        self.assertEqual([(z['step'], z['layer']) for z in sites], [(2, 49), (3, 49)])
        self.assertEqual(sites[0]['worst_head'], 9)
        self.assertEqual(sites[0]['cube_upper'], 15094.176521302916)
        self.assertEqual(r['steps'][49]['next_step_index'], 50)
        self.assertNotIn('next_native_clocks_f32le', r['steps'][49])

    def test_missing_walk_or_digest_is_rejected(self):
        saved, r, w135, s135 = fixture()
        del saved['walk-17']
        with self.assertRaisesRegex(ValueError, 'missing walk or step record'):
            w.verify_steps(saved, r, w135, s135)
        saved, r, w135, s135 = fixture()
        saved['walk-17']['wall_audited_s'] += 1.0
        r['steps'][17]['walk']['wall_audited_s'] += 1.0
        with self.assertRaisesRegex(ValueError, 'walk digest mismatch 17'):
            w.verify_steps(saved, r, w135, s135)
        saved, r, w135, s135 = fixture()
        r['complete_step_sha256'][42] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'step digest mismatch 42'):
            w.verify_steps(saved, r, w135, s135)

    def test_native_clock_and_update_delta_are_bound_to_the_sigma_table(self):
        saved, r, w135, s135 = fixture()
        r['steps'][7]['model_clocks_f32le'] = '0' * 24
        with self.assertRaisesRegex(ValueError, 'model clock 7'):
            w.verify_steps(saved, r, w135, s135)
        saved, r, w135, s135 = fixture()
        r['steps'][8]['native_update']['video']['delta'] *= 2
        with self.assertRaisesRegex(ValueError, 'native update certificate'):
            w.verify_steps(saved, r, w135, s135)
        saved, r, w135, s135 = fixture()
        r['steps'][9]['next_native_clocks_f32le'] = '0' * 24
        with self.assertRaisesRegex(ValueError, 'next clock 9'):
            w.verify_steps(saved, r, w135, s135)

    def test_residual_chain_boundary_and_routing_tamper_are_rejected(self):
        saved, r, w135, s135 = fixture()
        saved['walk-12']['layers'][20]['input_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'walk residual chain 12 20'):
            w.verify_steps(saved, r, w135, s135)
        saved, r, w135, s135 = fixture()
        saved['walk-12']['first_input_live_sha256'] = '1' * 64
        with self.assertRaisesRegex(ValueError, 'walk residual boundary 12'):
            w.verify_steps(saved, r, w135, s135)
        saved, r, w135, s135 = fixture()
        saved['walk-13']['layers'][3]['backend'] = 'sealed-C79'
        refresh(saved, r, 13)
        with self.assertRaisesRegex(ValueError, 'wrong step 13 routing'):
            w.verify_steps(saved, r, w135, s135)
        saved, r, w135, s135 = fixture()
        saved['walk-14']['layers'][2]['poison_lse_sha256'] = 'f' * 64
        refresh(saved, r, 14)
        with self.assertRaisesRegex(ValueError, 'step 14 layer 2 incomplete'):
            w.verify_steps(saved, r, w135, s135)
        saved, r, w135, s135 = fixture()
        saved['walk-15']['layers'][0]['domain']['limit'] = 1
        refresh(saved, r, 15)
        with self.assertRaisesRegex(ValueError, 'coarse domain'):
            w.verify_steps(saved, r, w135, s135)

    def test_c135_prefix_drift_is_rejected_even_when_the_local_chain_is_consistent(self):
        saved, r, w135, s135 = fixture()
        row = saved['walk-0']['layers'][5]
        row['all_rows_sha256'] = 'e' * 64
        refresh(saved, r, 0)
        with self.assertRaisesRegex(ValueError, 'deterministic C119 replay drift'):
            w.verify_steps(saved, r, w135, s135)
        saved, r, w135, s135 = fixture()
        saved['walk-2']['layers'][49]['poison_o_sha256'] = '0' * 64
        refresh(saved, r, 2)
        with self.assertRaisesRegex(ValueError, 'C135 poison mismatch 2 49'):
            w.verify_steps(saved, r, w135, s135)
        saved, r, w135, s135 = fixture()
        r['steps'][3]['native_update']['audio']['changed'] = 0
        with self.assertRaisesRegex(ValueError, 'native update certificate'):
            w.verify_steps(saved, r, w135, s135)


class RealC139(unittest.TestCase):
    def test_real_c139_audio_decode_failure_still_verifies_its_fifty_steps(self):
        r = json.loads((HERE / 'ts58_c139_20261210.json').read_bytes())
        self.assertFalse(r['completed'])
        self.assertEqual(r['phase'], 'native_av_decode')
        self.assertEqual(r['error_type'], 'RuntimeError')
        self.assertEqual(r['actual_positive_model_returns'], 50)
        self.assertEqual(r['sampler_updates'], 50)
        self.assertTrue(r['store_closed'])
        self.assertEqual(r['final_fills'], [1] * 10 + [50] * 40)
        self.assertEqual(r['refined_sites'][-1]['step'], 49)
        walks135 = [json.loads((HERE / f'c135_readback_20261217/walk-{i}.json').read_bytes())
                    for i in range(4)]
        steps135 = [json.loads((HERE / f'c135_readback_20261217/complete-step-{i}.json').read_bytes())
                    for i in range(4)]
        d = HERE / 'c139_readback_20261224'
        saved = {}
        for i in range(50):
            saved[f'walk-{i}'] = json.loads((d / f'walk-{i}.json').read_bytes())
            saved[f'complete-step-{i}'] = json.loads((d / f'complete-step-{i}.json').read_bytes())
        sites = w.verify_steps(saved, r, walks135, steps135)
        self.assertEqual(len(sites), 48)
        self.assertTrue(all(z['layer'] == 49 and z['unresolved'] == [] for z in sites))
        self.assertEqual(max(z['cube_upper'] for z in sites), 16139.894693774786)
        self.assertEqual(r['refined_sites'], sites)
        self.assertEqual(r['decode_cann_pin_correction']['restored'], True)


class Helpers(unittest.TestCase):
    def test_route50_counts_and_bounds(self):
        self.assertEqual(w.counts(0)['sealed-C79'], 45)
        self.assertEqual(w.counts(0)[w.p.fused.q100.BACKEND], 5)
        self.assertEqual(w.counts(1)['sealed-C79'], 37)
        self.assertEqual(w.counts(1)['sealed-C109-dual-limb'], 13)
        for s in range(2, 50):
            self.assertEqual(w.counts(s)['sealed-C109-dual-limb'], 50)
        with self.assertRaises(Exception):
            w.route50(50, 0)
        with self.assertRaises(Exception):
            w.route50(0, 50)

    def test_canon_and_c135_prefix_hashes(self):
        saved, r, w135, s135 = fixture()
        self.assertEqual(saved['walk-0']['first_input_live_sha256'],
                         w135[0]['first_input_live_sha256'])
        self.assertEqual(r['steps'][0]['next_targets'], s135[0]['next_targets'])
        self.assertEqual(w.p.w.sh(w.canon(saved['walk-3'])),
                         '7db7c9559a01eee81338992e9bf6023947724b256f2ce1ae6e289e2b184f162f')
        self.assertEqual(w.p.w.sh(w.canon(saved['complete-step-2'])),
                         r['complete_step_sha256'][2])
        self.assertEqual(w._clocks(
            struct.unpack('<51f', bytes.fromhex(r['native_tables']['video']['f32le'])),
            struct.unpack('<51f', bytes.fromhex(r['native_tables']['audio']['f32le'])), 0),
            '000000000000000077be7f3f')


if __name__ == '__main__':
    unittest.main()
