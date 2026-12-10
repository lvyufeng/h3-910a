"""Offline contract only; no rerun, host, NPU or compilation."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import copy,json,math
import unittest
from unittest.mock import patch
from . import c63_full_cache as m

class FullCache(unittest.TestCase):
    def setUp(self):
        self.raw=(Path(__file__).parent/'ts58_c51_20261210.json').read_bytes();self.c51=json.loads(self.raw)
        self.g=m.gold(self.raw);self.walk=self.c51['full_forward']['backbone']

    def test_pinned_full_50_expected_weights_logits_five_stations(self):
        self.assertEqual(len(self.g['layers']),50);self.assertEqual(self.g['logits']['video_logits']['shape'],[11200,96]);self.assertEqual(self.g['logits']['audio_logits']['shape'],[356,32]);m.numeric(self.walk,self.g)
        with self.assertRaises(ValueError):m.gold(self.raw+b' ')
        for key,val in [('global_attention_calls',49),('ntiles',12),('projection_tile_calls',dict.fromkeys(m.lb.OPS,649)),('first_stations',{}),('valid_keys',12992)]:
            with self.assertRaises(ValueError):m.numeric(self.walk|{key:val},self.g)
        bad=copy.deepcopy(self.walk);bad['layers'][40]['live_output_sha256']='e'*64
        with self.assertRaisesRegex(ValueError,'40'):m.numeric(bad,self.g)
        bad=copy.deepcopy(self.walk);bad['layers'][29]['previous_live_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'29'):m.numeric(bad,self.g)

    def test_no_posthoc_sample_changes_or_prime_counted(self):
        for n in (1,2):
            w={k:{'sync_full_step_s':15. if k=='prime' else 2. if k.startswith('hot') else 3.} for k in m.plan(n)};s=m.select_summary(w,n);self.assertEqual(s['samples_per_leg'],n);self.assertEqual(s['baseline_hot_restored_s']['hot'],2.);self.assertEqual(s['samples_s']['hot'],[2.]*n);self.assertEqual(s['prime_full_step_s'],15.);self.assertTrue(s['no_tail_latency_estimate'])
            with self.assertRaises(ValueError):m.select_summary({k:v for k,v in w.items() if k!='prime'},n)
        with self.assertRaises(ValueError):m.select_summary(w,1)
        with self.assertRaises(ValueError):m.plan(True)

    def test_facade_restores_original_even_on_error_and_refuses_wrong_owners(self):
        original=SimpleNamespace(_plan=SimpleNamespace(active=None));policy=SimpleNamespace(st=original,cache=SimpleNamespace(closed=False)); eng=SimpleNamespace(stack_ok=True,busy=False,failed=False,closed=False,store=original)
        with self.assertRaises(LookupError):
            with m.policy_scope(eng,original,policy,lambda:True):self.assertIs(eng.store,policy);raise LookupError()
        self.assertIs(eng.store,original)
        for fake,ex in ((SimpleNamespace(st=object(),cache=policy.cache),lambda:True),(policy,lambda:False)):
            with self.assertRaises(ValueError):
                with m.policy_scope(eng,original,fake,ex):self.fail('invalid cache admitted')
        self.assertIs(eng.store,original)

    def test_cache_snapshots_bind_c48_entries_and_temp_copies(self):
        old=json.loads((Path(__file__).parent/'ts58_c48_20261210.json').read_bytes());snap=old['legs']['hot_2']['cache'];p=SimpleNamespace(receipt=lambda:None)
        with patch.object(m.score,'cache_gate',return_value=snap):self.assertEqual(m.cache_snapshot(p,2)['hits'],320)
        for changed in ({'entries_sha256':'c'*64},{'source_sha256':'a'*64},{'temporary_copy_bytes':m.score.PACK_BYTES}):
            with patch.object(m.score,'cache_gate',return_value=snap|changed),self.assertRaises(ValueError):m.cache_snapshot(p,2)
        self.assertEqual(m.score.H2D,15494369280);self.assertEqual(m.score.PACK_BYTES,15414067200)

    def test_fa_manifest_and_key_mismatch_fail_before_any_publication(self):
        self.assertEqual(set(m.FA),{1024,12992});self.assertEqual(m.FA[1024][0:2],(1001,m.ref.ROOT));self.assertEqual(m.FA[12992][0],12990);self.assertTrue(str(m.FA[12992][1]).endswith('c57'));self.assertEqual(m.FA[12992][3],m.prev.FA_PINS)
        fa=SimpleNamespace(_KERNEL_DIR=m.ROOT/'fa_cache',_CACHE={},_USE_TILE_PADDING=True,_kernel_sequence_length=lambda m,d,enabled:m,_runtime_core_budget=lambda:32,_kernel_cache_key=lambda *args:'wrong',pick_tile=lambda *args:64)
        with self.assertRaisesRegex(ValueError,'not retained'),patch.object(m.c,'write_new') as w:
            try:m.admit_fa(fa)
            finally:w.assert_not_called()

if __name__=='__main__':unittest.main()
