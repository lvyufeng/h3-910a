"""Pure CPU discriminators, not deployment or device parity tests."""
import hashlib
import struct
import unittest

from . import ffn_contract as f


class H3FFN(unittest.TestCase):
    def test_half_order_and_rounding_are_independently_visible(self):
        # gate=0.75, up=1.5; even the two BF16 mul outputs differ by a word.
        gate, up = 0x3f40, 0x3fc0
        sw, target, single, _ = f.pair(gate, up)
        self.assertEqual((sw, target, single), (0x3f02, 0x3f43, 0x3f44))
        self.assertEqual(f.pair(up, gate)[1], 0x3f6c)
        self.assertEqual(f.pair(f.word(-2.), f.word(1.25))[:3], (0xbe74, 0xbe98, 0xbe99))

    def test_fc2_quantization_detects_wrong_gate(self):
        g = [f.word(((17*j) % 97 - 48)/16) for j in range(256)]
        u = [f.word(((23*j) % 89 - 44)/16) for j in range(256)]
        pairs = [f.pair(a,b) for a,b in zip(g,u)]
        ref, one, fp = [[f.unpack(p[i]) if i < 3 else p[i] for p in pairs] for i in (1,2,3)]
        swap = [f.unpack(f.pair(b,a)[1]) for a,b in zip(g,u)]
        self.assertEqual(sum(a != b for a,b in zip(ref,one)), 49)
        q, scale = f.station(ref)
        self.assertEqual(hashlib.sha256(q).hexdigest(),'239886bed322d3747bbf765cf501a21885041412d99d3cb2f312508d7b7d5af0')
        self.assertEqual(struct.unpack('<I',struct.pack('<f',scale))[0],0x3d29f6a5)
        for wrong, count in [(one,28),(swap,254),(fp,25)]:
            q_bad, scale_bad = f.station(wrong)
            self.assertNotEqual(scale, scale_bad)
            self.assertEqual(sum(a != b for a,b in zip(q,q_bad)), count)

    def test_refuses_invalid_input_and_large_gate_proxy(self):
        for bad in [-1, 65536, 0x7f80, 0xffc1, True, 0.75]:
            with self.assertRaises(ValueError):
                f.unpack(bad)
        with self.assertRaises(ValueError):
            f.pair(f.word(-64.), f.word(1.))
