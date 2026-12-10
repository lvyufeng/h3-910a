"""Offline C60 checks. No accelerator, SDK compilation, or launch."""
import hashlib,json,unittest
from pathlib import Path
from unittest.mock import Mock
import numpy as np
from . import c60_padded_fa as f

class ExactPlan(unittest.TestCase):
    def test_tile_geometry_matches_exact_key_groups(self):
        g=f.geometry();self.assertEqual((g['q_blocks'],g['kv_blocks'],g['baseline_kv_blocks'],g['extra_rows'],g['all_masked_keys']),(105,60,58,448,450));self.assertEqual(f.LIVE%224,222)
        for args in [(12992,13440,12992,128,224),(12992,13440,12990,112,224),(12992,13440,12990,128,280)]:
            with self.assertRaises(ValueError):f.geometry(*args)

    def test_all_raw_words_and_pad_even_bf16_invisible_difference(self):
        v=np.arange(40,dtype='<u2').reshape(2,5,4)+0x3c00;v=v.astype('<u2');a=v.copy();p=f.word_proof(np,a,v,3);self.assertTrue(p['exact']);self.assertEqual(p['all_sha256'],hashlib.sha256(v).hexdigest());self.assertEqual(p['all_words'],40)
        a[0,0,0]^=1;a[1,4,2]^=1;p=f.word_proof(np,a,v,3);self.assertFalse(p['exact']);self.assertEqual((p['live_differences'],p['original_pad_differences']),(1,1));a[0,0,0]=0x7c00;self.assertEqual(f.word_proof(np,a,v,3)['nonfinite_words'],1)

    def test_failed_build_restores_original_observer(self):
        fa=Mock();fa._runtime_core_budget.return_value=32;fa._build.side_effect=RuntimeError('mock failure');orig=fa._install_key_sequence_limit
        with self.assertRaises(RuntimeError):f.build(fa,{})
        self.assertIs(fa._install_key_sequence_limit,orig);fa._build.assert_called_once_with(1,56,13440,128,br_cap=128,bc_cap=224,key_seq_limit=12990)

    def test_no_adoption_on_overlapping_or_slower_full_block(self):
        leg=lambda a,b:{'block_ms':a,'fa_ms':b};a=leg([11,12,13],[8,9,10]);z=leg([11.1,12.1,13.1],[8.1,9.1,10.1]);b=leg([6,7,8],[3,4,5]);self.assertEqual(f.choose(dict(baseline=a,candidate=b,restored=z))['decision'],'Keep_for_fixture_only');b['block_ms']=[10,11,12];self.assertEqual(f.choose(dict(baseline=a,candidate=b,restored=z))['decision'],'Retain_baseline')

    def test_original_reference_identity(self):
        raw=(Path(__file__).parent/'ts58_c57_20261210.json').read_bytes();self.assertEqual(hashlib.sha256(raw).hexdigest(),f.C57_SHA);r=json.loads(raw);self.assertTrue(r['completed']);self.assertEqual(r['fa'],{'key':f.prev.FA_NAME,'sha256':f.prev.FA_PINS})

if __name__=='__main__':unittest.main()
