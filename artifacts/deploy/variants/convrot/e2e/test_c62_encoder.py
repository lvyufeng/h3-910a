"""CPU-only control/ownership checks; no new 910A or CUDA evidence."""
import hashlib,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from . import c62_encoder as c

class C62Tests(unittest.TestCase):
    def test_control_seals_and_observed_station(self):
        root=Path(__file__).parent;keys=(52,53,56,59,61);raw=[(root/f'ts58_c{k}_20261210.json').read_bytes() for k in keys];env={f'H3_C{k}_RECEIPT_SHA256':hashlib.sha256(b).hexdigest() for k,b in zip(keys,raw)}
        c.controls(raw,env);self.assertEqual(env['H3_C61_RECEIPT_SHA256'],c.P61)
        for k in keys:
            with self.assertRaises(ValueError):c.controls(raw,{**env,f'H3_C{k}_RECEIPT_SHA256':'0'*64})
        with self.assertRaises(ValueError):c.controls(raw[:-1]+[raw[-1]+b'\n'],env)
    def test_source_files_reused_not_overwritten(self):
        root=Path(__file__).parent
        for name in set(c.PINS)-set(c.gate.SOURCES):self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),c.PINS[name])
    def test_only_private_lane_binding_replaced_and_restored(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            root=Path(d);lane=SimpleNamespace(__file__=str(root/'wide_encoder_lane.py'),wide=c.w)
            with patch.object(Path,'cwd',return_value=root):
                with self.assertRaisesRegex(RuntimeError,'rejection'):
                    with c.private_lane(lane,root):self.assertIs(lane.wide.attach,c.attach);raise RuntimeError('rejection')
                self.assertIs(lane.wide,c.w)
                with self.assertRaisesRegex(ValueError,'unverified'):
                    with c.private_lane(SimpleNamespace(__file__='/foreign/wide_encoder_lane.py',wide=c.w),root):pass
    def test_finite_witness_control_with_cpu_test_standins(self):
        import torch as t
        mm=lambda t,a,b:t.mm(a.float(),b.float())
        def local(t,q,k,v,*,causal):return c.cand._candidate(t,q,k,v,causal,mm)
        with patch.object(c.w,'_cube',mm),patch.object(c.cand,'attention',local):
            r=c.witnesses(t,t.device('cpu'));self.assertEqual(r['wide']['residual'],1.);self.assertTrue(r['binary_causal_and_full']);self.assertEqual(r['wide']['72'],65536.25)

if __name__=='__main__':unittest.main()
