"""CPU tests of the C55 tail, sealed identities, fixture pin and dispatch guards."""
import hashlib,json,unittest
from pathlib import Path
from unittest.mock import Mock
from . import c55_qkv as c55, fused_long_qkv as f

class LongFused(unittest.TestCase):
    def test_rows_and_key_mask_are_independent(self):
        self.assertEqual(f.extents(12990,12992),[(1024,1024)]*12+[(704,702)])
        self.assertEqual(f.extents(1001,1024),[(1024,1001)])
        self.assertEqual(f.extents(1025,1088),[(1024,1024),(64,1)])
        for l,p in ((0,64),(65,64),(12990,13056),(True,64)):
            with self.assertRaises(ValueError):f.extents(l,p)

    def test_no_zeroing_two_physical_masked_rows_and_no_write_to_source(self):
        import torch as t
        src=t.arange(704,dtype=t.float32)[:,None].expand(704,f.H).contiguous();y=f.padded_input(t,src)
        self.assertEqual(y.shape,(1024,f.H));self.assertTrue(t.equal(y[:704],src));self.assertEqual(y[703,0].item(),703.)
        self.assertEqual(t.count_nonzero(y[704:]).item(),0);y[0,0]=-100
        self.assertEqual(src[0,0].item(),0.);self.assertIs(f.padded_input(t,y),y)
        with self.assertRaises(ValueError):f.padded_input(t,y[1:16])
        with self.assertRaises(ValueError):f.padded_input(t,y[:,:2])

    def test_original_receipt_reconstructs_expected_pins(self):
        receipt=json.loads((Path(__file__).parent/'ts58_c51_20261210.json').read_bytes());block=receipt['large_block0'];raw=(json.dumps(block,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),c55.C51_BLOCK);self.assertEqual(c55.check_gold(raw),block['first_stations']);c55.ref.check_plan(receipt['packing'])
        with self.assertRaises(ValueError):c55.check_gold(raw+b' ')

    def test_store_scope_and_refusal(self):
        ad=f._Adapter(Mock(),lambda:False,1,b'x');
        with self.assertRaises(ValueError):
            with ad.layer(0,fused=True):pass
        ad.policy.layer.assert_not_called();ad.auth=lambda:True;ad.closed=True
        with self.assertRaises(ValueError):ad.check()
        with self.assertRaises(ValueError):
            with f.registered(None,authorize=lambda:True,receipt={}):pass

    def test_leg_size_and_median(self):
        self.assertEqual(c55.timing_result([5.,4.,3.])['median_s'],4.)
        for s in ([1,2],[2.,0.,2.],[1.,float('inf'),1.]):
            with self.assertRaises(ValueError):c55.timing_result(s)

if __name__=='__main__':unittest.main()
