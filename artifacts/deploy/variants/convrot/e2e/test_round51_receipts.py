"""Original on-device R51 results: strict scope, kernel counts and timing boundaries."""
import hashlib
import json
import unittest
from pathlib import Path
from . import c116_lean_fused_guard as g

HERE=Path(__file__).resolve().parent
C113='8f2a71b402c44ab704d74fe1950cf98779b3aeb188dbd2abc54dc903b09c6240'
G113='55ae8f1bc3de275324bad272b9b75a7facce820a60c37957a3a43b3f188abdce'
def raw(case):return (HERE/f'ts58_{case}_20261210.json').read_bytes()

class Matched(unittest.TestCase):
    def test_first_matched_whole_forward(self):
        old=g.parent.plan107.accepted100(raw('c100'));site=g.parent.accepted109(raw('c109'),old);z=g.accepted113(raw('c113'),C113,old,site);w=z['walks']
        a,b=w['dense_lean'],w['fused_lean'];self.assertEqual(z['observed_pair']['observations_per_backend'],1);self.assertFalse(z['observed_pair']['eligible_service_timing']);self.assertEqual(z['actual_int8_launches'],10400)
        self.assertEqual((a['wall_ns'],b['wall_ns']),(320617710150,132611832000));self.assertEqual((a['dense_mm'],b['dense_mm'],b['raw_c109']),(141960,0,5));self.assertEqual(a['wall_ns']-b['wall_ns'],188005878150)
        for r in (a,b):
            self.assertEqual(r['wall_ns'],sum(r[k] for k in ('embed_and_metadata_ns','backbone_ns','output_heads_ns')));self.assertEqual((r['h2d_bytes'],r['peak_reserved'],r['int8']),(15494369280,9514778624,2600));self.assertEqual(r['fills'],[0]*10+[1]*40)
            self.assertTrue(28<r['layout_read_pack_s']<31);self.assertTrue(.9<r['h2d_submit_sync_s']<1.1)
        for h in ('audio','video'):self.assertNotEqual(a[h]['sha256'],b[h]['sha256']);self.assertEqual(b[h],w['fused_repeat'][h]);self.assertEqual(a[h],old['walks']['first'][h])
        self.assertFalse(z['generation_nfe'] or z['full_clip'] or z['cuda_compared'] or z['production_admitted']);self.assertTrue(z['runtime']['process_math_modes_restored'])
    def test_future_guard_admission_uses_observed_positive_not_prediction(self):
        b=(HERE/'c116-admission.json').read_bytes();h=hashlib.sha256(b).hexdigest();self.assertEqual(h,'44a2069c6798a9c9787dd856aeeee246de837b58c090397c63865ce9bb69c846');p=g.review(b,h);self.assertEqual((p['c113_receipt'],p['c113_gate']),(C113,G113));self.assertEqual(len(p),24)

    def test_original_synthetic_stereo_is_repeatable_and_swaps_exactly(self):
        b=raw('c115');self.assertEqual(hashlib.sha256(b).hexdigest(),'cf2ce62217016a72146f462196f706259db6e26b50d2f5aa11f89b42628fbb90');r=json.loads(b);self.assertEqual((r['completed'],r['actual_full_returns'],r['phase']),(True,6,'qualified_candidate_stereo_fixture'));self.assertFalse(r['terminal_latents'] or r['full_clip']);self.assertTrue(r['offloaded'] and r['determinism_setting_restored'] and r['runtime']['process_math_modes_restored']);ps=r['passes'];p=ps['trace_A']['pcm'];self.assertEqual(set(ps),{'trace_A','trace_B','warm_1','warm_2','warm_3','swapped'});self.assertEqual((p['sample_rate'],p['shape']),(32000,[1,2,142400]));self.assertTrue(all(c['nonzero_samples']==142400 and c['exactly_clipped_samples']==0 for c in p['channels']))
        self.assertEqual(len(r['candidate_controls']['conv1d'])+len(r['candidate_controls']['conv_transpose1d']),16);self.assertTrue(all(v['passed'] for m in r['candidate_controls'].values() for v in m.values()));self.assertEqual(r['warm_s'],[ps['warm_'+str(i)]['wall_s'] for i in (1,2,3)]);self.assertEqual(r['median_warm_s'],sorted(r['warm_s'])[1]);self.assertAlmostEqual(r['median_warm_s'],85.477626)
        for tag,z in ps.items():
            self.assertEqual((z['trained_sites'],z['operations'],z['candidate_math']['norm']),(136,390,135));self.assertEqual((z['pointwise']['overall']['different_words'],z['pointwise']['overall']['max_abs']),(0,0.));self.assertEqual(z['pcm']['channels'],p['channels'][::-1] if tag=='swapped' else p['channels']);self.assertEqual(z['ledger']['oracle_words'],2340 if tag.startswith('trace') else 0)
            if tag.startswith('trace'):self.assertEqual((z['trace']['events'],z['trace']['mismatches'],z['candidate_math']['direct_norm_checks']),(5413,0,270))

if __name__=='__main__':unittest.main()
