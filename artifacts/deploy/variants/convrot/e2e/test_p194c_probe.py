"""Independent CPU proofs and offline replay of the original P194C scalar ledger."""
import ast
import copy
import ctypes as C
from fractions import Fraction as F
from hashlib import sha256
import io
import json
import random
import tarfile
import unittest

from . import p194c_direct as dma, p194c_groups as panels, p194c_probe as worker
from . import p194c_launch as controller, p194c_verify as verifier


class Transfer(unittest.TestCase):
    def test_source_is_an_exact_byte_string_and_survives_call(self):
        b = bytes(range(256))*3
        ptrs = []
        def inspect(dst,n,src,m,kind):
            self.assertEqual((dst,n,m,kind), (1024,768,768,1))
            self.assertEqual(C.string_at(src,m), b)
            ptrs.append(src)
            return 0
        for _ in range(2):
            dma.copy_immutable(inspect, 1024, 768, b)
        self.assertEqual(ptrs, [dma._address(b)]*2)
        self.assertEqual(b, bytes(range(256))*3)

    def test_no_retry_or_truncation(self):
        def unexpected(*args):
            self.fail('DMA should not have been called')
        for dst,n,src in ((0,4,b'abcd'),(1,4,b'abcd'),(1024,0,b''),(1024,3,b'abcd'),
                          (1024,4,b'abc'),(1024,4,bytearray(4)),(1024,4,memoryview(b'abcd')),
                          (2**64,4,b'abcd'),(1024,True,b'a')):
            with self.subTest(dst=dst,n=n), self.assertRaises(ValueError):
                dma.copy_immutable(unexpected,dst,n,src)
        calls = []
        def bad(*args):
            calls.append(args)
            return 1
        with self.assertRaisesRegex(RuntimeError,'failed'):
            dma.copy_immutable(bad,1024,4,b'abcd')
        self.assertEqual(len(calls),1)


class Panel(unittest.TestCase):
    def test_both_groups_really_partition_all_queries(self):
        for mode in ('stripe','span'):
            (a,b,d),axis=panels.grouping(mode)
            self.assertEqual((a*b,d),(12992,128))
            groups=[[] for _ in range(16)]
            for i in range(a):
                for j in range(b):
                    slot = j if axis==0 else i
                    groups[slot].append(i*b+j)
            self.assertEqual([len(g) for g in groups],[812]*16)
            self.assertEqual(sorted(x for g in groups for x in g),list(range(12992)))
            self.assertEqual(groups[-1][-1],12991)
            for name,period in (('cross',1),('span',812),('mixed',16)):
                largest=max(len({(i//period)%2 for i in g}) for g in groups)
                isolates = (mode=='span' and name=='span') or (mode=='stripe' and name=='cross')
                self.assertEqual(largest, 1 if isolates else 2)
        with self.assertRaises(ValueError): panels.grouping('other')

    def test_arbitrary_signed_partial_sums_in_exact_arithmetic(self):
        rng=random.Random(20261213)
        def row(): return [rng.randrange(-128,129) for _ in range(128)]
        for _ in range(4):
            q,k=[row() for _ in range(64)],[row() for _ in range(4)]
            for size in (4,16):
                for g in range(size):
                    group = q[g::size]
                    peaks=[max(map(abs,col)) for col in zip(*group)]
                    for key in k:
                        panel=sum(x*abs(y) for x,y in zip(peaks,key))
                        for query in group:
                            partial=0
                            for x,y in zip(query,key):
                                partial+=x*y
                                self.assertLessEqual(abs(partial),panel)

    def test_every_positive_and_negative(self):
        for name in verifier.CASES:
            method, expected, top, q, k=verifier.expected(name, True)
            actual=[]
            def take(tag):
                actual.append(tag)
                return expected[len(actual)-1]
            result=panels.refine(q,k,take,lambda a,b:take((a,b)),lambda:None)
            self.assertEqual(result['method'],method)
            self.assertEqual(result['passed'],name not in verifier.REJECT)
            self.assertTrue(F(result['upper'])>=top)
            self.assertEqual(len(actual),len(expected))
            if method=='pairs':
                self.assertEqual(actual[3:],list(panels.env.TILES))
                self.assertEqual(actual[-1],(12288,12992))
        for bad in (float('nan'),float('inf'),-1.,.1):
            with self.assertRaises(ValueError):
                panels.refine(1.,2.,lambda _:bad,None,lambda:None)


class Binding(unittest.TestCase):
    def test_separate_private_registration_and_sources(self):
        self.assertNotEqual(controller.old.ROOT,controller.ROOT)
        self.assertEqual(controller.reuse(controller.old.live).__globals__['RUN'],worker.RUN)
        self.assertEqual(controller.old.RUN,'p194b20261212')
        bundle=controller.reuse(controller.old.pack)()
        with tarfile.open(mode='r:gz',fileobj=io.BytesIO(bundle)) as pack:
            self.assertEqual(set(pack.getnames()),set(controller.SOURCES))
            for f in pack.getmembers():
                self.assertTrue(f.isfile() and f.mode==0o600 and f.size<=32768)
                src=pack.extractfile(f).read()
                ast.parse(src,feature_version=(3,7))
                self.assertEqual(sha256(src).hexdigest(),controller.SOURCES[f.name])
        with self.assertRaises(ValueError): controller.reuse(controller.old.launch)

    def test_fixture_contract(self):
        self.assertEqual(verifier.identities()[2],worker.FIXTURES)
        self.assertEqual(worker.CASES,verifier.CASES)
        self.assertEqual(worker.SIZES,verifier.SIZES)
        self.assertEqual(sum(worker.SIZES)*40,15414067200)


class CacheHandoff(unittest.TestCase):
    def test_probe_extents_are_the_four_original_transient_spans(self):
        from . import c126_direct_cache as adapter
        specs = adapter.ls.bp.SPECS
        self.assertEqual(tuple(specs), ('qkv', 'out', 'fc1', 'fc2'))
        self.assertEqual(tuple(s.n*s.k for s in specs.values()), worker.SIZES)
        self.assertEqual(40*sum(worker.SIZES), adapter.imm.MAX_PAYLOAD)
        self.assertEqual(40*adapter.ls.DEVICE_SLOT_BYTES, adapter.old.p.H2D)
        self.assertEqual(adapter.old.p.H2D-adapter.imm.MAX_PAYLOAD, 80302080)
        self.assertIs(adapter.direct.copy_immutable, dma.copy_immutable)

    def test_tiny_checked_prime_is_the_only_transition_to_hot(self):
        # Shrink the test payload and independently construct its entry rollup.
        # Unlike the primitive-only tests, do NOT inject `sealed` or reset a walk.
        from contextlib import ExitStack
        from unittest.mock import patch
        from . import test_c126_direct_cache as tiny
        a = tiny.m
        names = tuple(s.layer+'.weight' for s in a.ls.bp.SPECS.values())
        size = 2048
        h = sha256(bytes(range(256))*8).hexdigest()
        manifest = [dict(layer=i,tensor=name,size=size,source_sha256=h,packed_sha256=h)
                    for i in range(10,50) for name in names]
        rollup = sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.assertNotEqual(rollup, a.old.ENTRY_ROLLUP)
        total = size*160
        for verify in (False, True):
            z = tiny.Local(verify)
            z.source = (a.ls.bp.FULL_SHA,)
            z.plan = a.imm.cache_plan(**a.old.KW)
            slots = {name:tiny.Tensor() for name in names}
            for j,x in enumerate(slots.values()): x.ptr += j*size
            z.st._slots[10] = slots
            z.st._layers = [dict.fromkeys(names, layer['w']) for layer in z.st._layers]
            z._manifest = {(i,n):z.st._layers[i][n] for i in range(10,50) for n in names}
            z.cache.targets = {n:(id(x),x.ptr) for n,x in slots.items()}
            z.cache.budget = total
            def put(dst,view):
                z.put(dst,view)
                if verify: z.stats['d2h_audit_bytes'] += len(view)
            z.st._put = put
            def transfer(dst,capacity,src,n,kind):
                self.assertEqual((size,size,1), (capacity,n,kind))
                x, = (x for x in slots.values() if x.ptr==dst)
                x.buffer = C.string_at(src,n)
                return 0
            z.cache.acl.memcpy = transfer
            with ExitStack() as stack:
                for obj,key,value in ((a.old,'ENTRY_ROLLUP',rollup),(a.imm,'MAX_PAYLOAD',total),
                                      (a.old.pack,'PACK_BYTES',total),(a.old.pack,'H2D',total),
                                      (a.old.p,'H2D',total)):
                    stack.enter_context(patch.object(obj,key,value))
                for j in range(3):
                    for i in range(50): z.visit(i)
                    if not j: self.assertIsNone(z.cache.sealed)
                    row = z.policy.checked_receipt(j)
                    self.assertEqual(row['entries_sha256'],rollup)
                    self.assertEqual(row['temporary_copy_bytes'],total)
                    self.assertEqual(row['direct_calls'],160*j)
                    self.assertEqual(row['direct_bytes'],total*j)
                    self.assertEqual(row['direct_audit_bytes'],total*j*verify)
                    self.assertEqual(z.stats['h2d_bytes'],total*(j+1))
                    self.assertEqual(z.stats['d2h_audit_bytes'],total*(j+1)*verify)
                    self.assertEqual(len(z.cache.sealed),160)
                with self.assertRaises(ValueError): z.visit(0)
                self.assertTrue(z.cache.closed and z.st._plan.failed)
        self.assertEqual(a.imm.MAX_PAYLOAD,15414067200)
        self.assertEqual(a.old.p.H2D,15494369280)


class OriginalRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw=controller.OUT.read_bytes()
        if sha256(raw).hexdigest() != '346e1364e8d4deb73478867dbc52e5a06ba28d2b25d584fbfba3031e74e2f822':
            raise AssertionError('not the independently retrieved hardware receipt')
        cls.r=json.loads(raw)

    def test_original_evidence(self):
        r=self.r
        self.assertEqual(r['comment'], '7658866717')
        self.assertEqual(r['gate_sha256'], '5c04fe4acd2109f115ad67f143ed06a38d2747e795a084785f9a3750fc674cea')
        self.assertEqual(r['sources'],controller.SOURCES)
        self.assertEqual(sha256((controller.HERE/'p194c_launch.py').read_bytes()).hexdigest(),
                         'dac0141f0a94e735aca9c6ec0c3d3c0c2d0fd285b8d9147a39e2614f170c7379')
        result=verifier.verify(r)
        self.assertEqual(result['passes'],86)
        self.assertEqual(result['checked_bytes'],1156055040)
        self.assertEqual(r['submits'],dict(Abs=172,Amax=164,Max=788,Min=0,Mm=789,Repeat=127))
        self.assertEqual((r['h2d'],r['d2h'],r['fences']),(9314962432,1156059216,885))
        self.assertEqual((r['alloc_bytes'],r['workspace_max']),(356549056,56804864))
        self.assertTrue(result['diagnostic_only'])

    def test_preserve_losses_and_restore_controls(self):
        samples=self.r['dma']['samples']
        self.assertLess(max(x['wall_s'] for x in samples if x['arm']=='B'),
                        min(x['wall_s'] for x in samples if x['arm']!='B'))
        for name in ('cross','span','mixed'):
            case=self.r['cases'][name]
            self.assertEqual([x['mm'] for x in case['legs'][2:]],
                             [15]*5 + [{'cross':2,'span':3,'mixed':16}[name]]*5 + [15]*5)
            a,b,r=(case['median_s'][k] for k in 'ABR')
            if name=='mixed': self.assertGreater(b,max(a,r))
            else: self.assertLess(b,min(a,r))

    def test_partial_transfer_or_forged_decision_rejected(self):
        # Retain independent analytic checks even after the outer byte hash.
        for kind in ('dma','head','slab','word','decision','counter','missing_restore','timing'):
            r=copy.deepcopy(self.r)
            if kind=='dma': r['dma']['verified']['B'][1]='0'*64
            elif kind=='head': r['cases']['span']['qmax']=0.
            elif kind=='slab': r['cases']['mixed']['legs'][7]['values'].pop()
            elif kind=='word': r['cases']['cross']['legs'][7]['upper']=12800.
            elif kind=='decision': r['cases']['margin_last']['legs'][1]['passed']=True
            elif kind=='counter': r['fences']-=1
            elif kind=='missing_restore': r['dma']['samples'].pop()
            else: r['cases']['cross']['median_s']['B']=0.
            with self.subTest(kind=kind), self.assertRaises(ValueError): verifier.verify(r)


if __name__=='__main__':
    unittest.main()
