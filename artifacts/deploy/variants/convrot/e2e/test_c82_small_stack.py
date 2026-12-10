"""C82 offline tests. No device/model/lease, no fabricated acceptance receipt."""
import hashlib
import json
import struct
import unittest
from pathlib import Path
from unittest.mock import Mock

from . import c82_small_stack as c82


class ShortStackContract(unittest.TestCase):
    def test_frozen_sources_and_upstream_only_fixture(self):
        here=Path(c82.__file__).resolve().parent
        for name,h in c82.SOURCES.items():
            p=here/(name+'.py');p=p if p.exists() else here.parent/(name+'.py')
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),h,name)
        raw=(here/'ts58_c39_diagnostic_20261210.json').read_bytes();r=json.loads(raw)
        self.assertEqual(c82.sha(raw),c82.C39);self.assertEqual(r['stations']['input'],c82.INPUT)
        self.assertEqual(r['curve_times'],list(c82.TIMES));self.assertEqual(r['segments'],list(map(list,c82.chain.c39.SEG)))
        self.assertEqual(c82.sha(b''.join(struct.pack('<3f',*p) for p in c82.chain.c39.positions())),c82.POS)
        self.assertEqual(len(c82.ANCHORS),12);self.assertEqual({h for h,_ in c82.ANCHORS} & {0,55},{0,55})
        self.assertTrue({c82.L-1,c82.L,c82.N-1}<={i for _,i in c82.ANCHORS})

    def test_counter_requires_actual_successful_known_raw_launch(self):
        lib=Mock();wrap=c82._CountBridge(lib);q=c82.kernels()['qkv']['symbol'].encode('ascii')
        lib.fa910a_launch.return_value=7;self.assertEqual(wrap.fa910a_launch(1,q),7);self.assertEqual(wrap.calls,[])
        with self.assertRaisesRegex(ValueError,'unrecognized'):wrap.fa910a_launch(1,b'wrong-name')
        lib.fa910a_launch.return_value=0;self.assertEqual(wrap.fa910a_launch(1,q),0);self.assertEqual(wrap.calls,['qkv'])

    def test_reject_legacy_or_incomplete_receipt_even_if_digest_matches(self):
        path=Path(c82.__file__).with_name('ts58_c39_diagnostic_20261210.json');raw=path.read_bytes()
        for blob,pin in ((raw,'0'*64),(raw,c82.sha(raw)),(b'{}',c82.sha(b'{}'))):
            with self.assertRaises((ValueError,KeyError)):c82.for_c80(blob,pin)

    def test_short_wide_against_independent_rows_and_poison(self):
        import torch as t
        g=t.Generator().manual_seed(18);q,k,v=[t.randn((1,3,32,128),generator=g).half().contiguous() for _ in range(3)]
        def mm(t,a,b):return a.float()@b.float()  # offline harness only
        anchors=[(0,0),(1,14),(2,26),(2,31)];live=27
        tree,standard=c82.oracle(t,q,k,v,anchors,live)
        y,r=c82.evaluate(t,q,k,v,live=live,authorize=lambda:True,mm=mm)
        sampled=t.stack([y[0,h,i] for h,i in anchors]).numpy()
        for oracle in (tree,standard):self.assertTrue(c82.errors(sampled,oracle)['passed'])
        self.assertEqual((r['wide_mm_calls'],r['queried_rows'],r['valid_keys']),(9,96,27))
        pk,pv=k.clone(),v.clone();pk[:,:,live:].fill_(64.);pv[:,:,live:].fill_(127.)
        y1,_=c82.evaluate(t,q,pk,pv,live=live,authorize=lambda:True,mm=mm)
        self.assertTrue(t.equal(y.view(t.int16),y1.view(t.int16)))
        # Mutating the LAST valid value must be visible, unlike the first excluded one.
        pv[:,:,live-1].fill_(99.);y2,_=c82.evaluate(t,q,pk,pv,live=live,authorize=lambda:True,mm=mm)
        self.assertFalse(t.equal(y,y2))
        with self.assertRaisesRegex(ValueError,'deadline'):c82.evaluate(t,q,k,v,live=live,authorize=lambda:False,mm=mm)

    def test_limits_are_strict(self):
        import numpy as np
        a=np.ones((12,128));self.assertTrue(c82.errors(a,a)['passed']);self.assertFalse(c82.errors(a+.02,a)['passed'])
        for b in ([1.,0.,1.,1.,1.],[0.,0.,.99,1.,1.],[0.,0.,1.,1002.,1.],[0.,float('nan'),1.,1.,1.]):
            with self.assertRaises(ValueError):c82.check_bounds(b,1001)


if __name__=='__main__':unittest.main()
