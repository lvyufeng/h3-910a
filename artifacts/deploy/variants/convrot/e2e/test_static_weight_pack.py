"""Byte-order checks; no checkpoint or device needed."""
import unittest
from ..production_packer import pack_weight
from .static_weight_pack import pack_static_weight


class TestStaticWeightPack(unittest.TestCase):
    def test_same_layout_all_bytes_multi_panel(self):
        for n,k in [(64,32),(128,96),(192,160)]:
            x=bytes((i*13 + (i//k)*11 + i//16)%256 for i in range(n*k))
            expected=pack_weight(x,n,k)
            self.assertEqual(pack_static_weight(x,n,k),expected)
            dst=bytearray([0xab])*len(x)
            self.assertIs(pack_static_weight(x,n,k,dst),dst)
            self.assertEqual(dst,expected)

    def test_no_overlap_or_silent_conversion(self):
        from array import array
        x=bytearray(64*64)
        for source,n,k,dest in [(x,64,64,x),(x,64,64,bytes(len(x))),
                    (x,32,128,None),(bytes(63),64,32,None),
                    (array('i',[0]*1024),64,64,None)]:
            with self.subTest(n=n,k=k), self.assertRaises(ValueError):
                pack_static_weight(source,n,k,dest)
