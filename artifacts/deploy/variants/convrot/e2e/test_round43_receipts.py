"""Offline cross-run audit. These checks do not execute a model or qualify a clip."""
import hashlib,json,statistics,unittest
from pathlib import Path
P=Path(__file__).resolve().parent

def receipt(i): return json.loads((P/f'ts58_c{i}_20261210.json').read_bytes())
def sha(i):return hashlib.sha256((P/f'ts58_c{i}_20261210.json').read_bytes()).hexdigest()

class CrossRun(unittest.TestCase):
    def test_full_context_and_selected_gemms(self):
        r=receipt(51);f=r['full_forward'];b=f['backbone'];rows=b['layers'];self.assertEqual((b['live'],b['m'],b['pad_keys'],b['depth'],b['global_attention_calls'],b['ntiles']),(12990,12992,2,50,50,13));self.assertEqual(b['projection_tile_calls'],dict.fromkeys(['qkv','out','fc1','fc2'],650));self.assertEqual(list(range(50)),[q['index'] for q in rows]);self.assertEqual(len(set(q['live_output_sha256'] for q in rows)),50)
        self.assertEqual(b['first_stations'],r['large_block0']['first_stations']);self.assertEqual(b['first_stations']['input'],rows[0]['previous_live_sha256']);self.assertTrue(all(a['live_output_sha256']==z['previous_live_sha256'] for a,z in zip(rows,rows[1:])));self.assertEqual(f['final_live_words_sha256'],rows[-1]['live_output_sha256']);self.assertTrue(all(f[k]['finite'] for k in ('video_logits','audio_logits')));self.assertFalse(r['full_clip'] or r['cuda_compared'])
    def test_full_shape_restoration_and_peak(self):
        r=receipt(55);d=r['admission']['dense'];b=receipt(51)['full_forward']['backbone'];self.assertEqual(d['stations'],b['first_stations']);self.assertEqual(d['output_words']['live_sha256'],d['poison_live_sha256']);self.assertEqual([t['rows'] for t in d['qkv_tile_hashes']],[1024]*12+[704]);self.assertTrue(all(x==d for x in r['admission'].values()));self.assertTrue(r['dense_dispatch_restored']);v=r['warm_aba'];self.assertEqual(set(v),{'dense','fused','restored'});self.assertTrue(all(len(row['sync_wall_samples_s'])==3 and row['median_s']==statistics.median(row['sync_wall_samples_s']) for row in v.values()));self.assertGreaterEqual(max(v['fused']['sync_wall_samples_s']),min(v['restored']['sync_wall_samples_s']));self.assertFalse(r['full_clip'])
    def test_storage_is_not_arithmetic(self):
        r=receipt(50);w=r['conv3d_witness'];self.assertEqual(w['result'],w['fp16_operands']);self.assertNotEqual(w['result'],w['fp32_exact']);self.assertFalse(r['precision_parity_proven']);a,b,c=r['frames'];self.assertEqual(a['sha256'],c['sha256']);self.assertNotEqual(a['sha256'],b['sha256']);self.assertEqual((a['shape'],b['shape']),([350,96],[350,96]));q=receipt(54)['refiner'];self.assertEqual((len(q['linear_gates']),len(q['tensors'])),(9,19));self.assertTrue(all(row['ref_bf16_word_match'] for v in q['linear_gates'].values() for row in v['checked_scalars']));self.assertTrue(all(g['poisoned_tail_exact'] and g['extra_keys']==2 for g in q['attention_gates'].values()));self.assertFalse(q['cuda_compared'])
    def test_actual_shards_loaded_but_no_hidden(self):
        r=receipt(56);self.assertEqual((r['c52_receipt_sha256'],r['c53_receipt_sha256']),(sha(52),sha(53)));self.assertEqual(r['loader_sources'],902);self.assertTrue(r['payloads_verified']);self.assertEqual(r['blocks_entered'],{'vision':[0],'text':[]});self.assertEqual(r['blocks_completed'],{'vision':[],'text':[]});self.assertEqual(r['model_route_counts']['created'],{'gate_up':50,'qkv':50,'row':100});self.assertIn('161002',r['error']);self.assertFalse(r['completed'] or r['hidden_states_available']);self.assertEqual(receipt(53)['error'],'tensor model parallel group is not initialized')
