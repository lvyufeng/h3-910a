"""P194D immutable receipt replay, controller isolation, and fault tests."""
import ast
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import io
import json
import math
import struct
import tarfile
import unittest
from unittest.mock import patch

from . import p194a_qk as device, p194d_probe as worker, p194d_verify as v, p194d_launch as ctl


class OutputProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = ctl.OUT.read_bytes()
        if v.digest(raw) != '5fb2857bd0ae84946e66794786b0698708c949d5c058877c2a6d9566962774be':
            raise AssertionError('different hardware receipt')
        cls.r = json.loads(raw)

    def test_reviewed_original_and_launch_binding(self):
        z = self.r
        self.assertEqual((z['comment'],z['gate_sha256']),
                         ('7659589548','a761a24e1c324df7321ad110a7e801d1a3bbf2ed8f60e337e2255aef17932a82'))
        self.assertEqual(z['sdk_pins'],device.PINS)
        self.assertEqual(z['sources'],ctl.PINS)
        self.assertEqual(v.digest((ctl.HERE/'p194d_launch.py').read_bytes()),
                         '22252e4d992144c5f7f5b8651f66adc51ca585a16ddf3049e20e34d9c770f642')
        self.assertEqual(ctl.local(ctl.helpers.registration).__globals__['__file__'],ctl.__file__)
        self.assertNotEqual(ctl.helpers.RUN,ctl.RUN)
        with tarfile.open(fileobj=io.BytesIO(ctl.local(ctl.helpers.pack)()),mode='r:gz') as bundle:
            self.assertEqual(len(bundle.getmembers()),2)
            self.assertEqual(set(bundle.getnames()),set(z['sources']))
            for entry in bundle:
                src = bundle.extractfile(entry).read()
                self.assertTrue(entry.isfile() and entry.mode == 0o600 and 0<len(src)<=32768)
                self.assertEqual(sha256(src).hexdigest(),ctl.PINS[entry.name])
                ast.parse(src,feature_version=(3,7))
        with patch.object(ctl.SSH,'remote',side_effect=AssertionError('SSH after receipt')):
            with self.assertRaisesRegex(ValueError,'one shot'):ctl.launch(z['comment'])
        with self.assertRaises(ValueError):ctl.local(ctl.helpers.launch)

    def test_full_measurement_and_control_restore(self):
        z = self.r
        report = v.verify(z)
        self.assertEqual((report['words'],report['passes'],report['refusals']),(93126656,48,24))
        self.assertTrue(report['faster_than_both'])
        self.assertFalse(report['model_claim'])
        self.assertEqual(z['median_s'],dict(A=0.1418273001909256,B=0.025316360406577587,R=0.1425844905897975))
        self.assertEqual((z['alloc_bytes'],z['workspace_max'],z['h2d'],z['d2h'],z['fences']),
                         (425239040,1024,186408992,559243296,98))
        for leg in z['legs']:
            self.assertIs(worker.decision(leg['arm'],leg['values']),leg['passed'])
        self.assertEqual([r['tag'] for r in z['legs'][24:]],worker.TAGS)
        self.assertEqual(z['patches'],[list(q) for q in worker.PATCHES])
        self.assertEqual([i//worker.SIZE for i,x in worker.PATCHES],list(range(8)))
        self.assertEqual(worker.PATCHES[-1][0],v.NUM-1)
        self.assertEqual((worker.PATCHES[-2][0]//128)%12992,12990)
        self.assertEqual(z['codes']['native_differences'],0)

    def test_exact_half_encoding_including_negative_nan_and_infinity(self):
        self.assertEqual(self.r['codes'],v.exhaustive())
        for u in range(65536):
            x = struct.pack('<H',u)
            y = abs(struct.unpack('<h',x)[0]+512.5)
            values = [[512.5,32255.5] for _ in range(8)]
            values[u%8] = [y,y]
            self.assertEqual(worker.decision('B',values),math.isfinite(struct.unpack('<e',x)[0]),hex(u))
        for bad in (math.inf,math.nan,0.,512.1,33280.,-1.):
            with self.assertRaises(ValueError):worker.decision('B',[[bad,bad]]*8)
        for arm,vals in [('A',[1]*7),('R',[1]*7+[255]),('B',[[1.5,.5]]*8),('C',[1]*8)]:
            with self.assertRaises(ValueError):worker.decision(arm,vals)

    def test_tampering_is_rejected_inside_replay(self):
        # Cache only the independent constants, not the evidence being checked.
        with patch.object(v,'identities',lru_cache(None)(v.identities)),\
             patch.object(v,'exhaustive',lru_cache(None)(v.exhaustive)):
            for mutation in ('extra','missing','bad','native','slab','bounds','timed','warmup',
                             'input','restore','bool','copy','operator','alloc','wrong_abi','source','scope'):
                z = deepcopy(self.r)
                if mutation=='extra':z['legs'].append(z['legs'][-1])
                if mutation=='missing':del z['legs'][23]
                if mutation=='bad':z['legs'][22]['passed']=True
                if mutation=='native':z['codes']['native_differences']=1
                if mutation=='slab':z['legs'][1]['values'].pop()
                if mutation=='bounds':z['legs'][22]['values'][-1][0]=512.5
                if mutation=='timed':z['median_s']['B']=z['legs'][25]['wall_s']
                if mutation=='warmup':z['legs'][25]['tag']='B0'
                if mutation=='input':z['patches'][7][0]-=1
                if mutation=='restore':z['after'][-1]='0'*64
                if mutation=='bool':z['legs'][0]['values'][0]=1
                if mutation=='copy':z['d2h']-=2
                if mutation=='operator':z['submits']['Min']-=1
                if mutation=='alloc':z['workspace_max']=129<<20
                if mutation=='wrong_abi':z['soc']='Ascend910A'
                if mutation=='source':z['sources']['p194d_probe.py']='f'*64
                if mutation=='scope':z['model_loaded']=True
                with self.subTest(mutation=mutation),self.assertRaises(ValueError):v.verify(z)


if __name__=='__main__':
    unittest.main()
