"""C127 control-only tests, including cold witnesses and masked-row corruption.

No torch/ACL import, device, model execution or synthetic timing claims.
"""
from contextlib import ExitStack
from copy import deepcopy
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from . import c127_output_guard as g, p194d_verify as physical


class Word(float):
    def float(self):return self
    def __add__(self,x):return Word(float(self)+x)
    def abs(self):return abs(float(self))


class Words(unittest.TestCase):
    def test_all_patterns_and_threshold_endpoints(self):
        finite = 0
        for code in range(65536):
            word = struct.pack('<H',code)
            legal = math.isfinite(struct.unpack('<e',word)[0])
            y = g._magnitude(Word(struct.unpack('<h',word)[0]))
            self.assertIs(g._decision([y,y]*8),legal)
            finite += legal
        self.assertEqual(finite,63488)
        for row,expect in [([512.5,32255.5],True),([511.5,32255.5],False),
                           ([512.5,32256.5],False),([0.5,33279.5],False)]:
            for i in range(8):
                all_values = [512.5,32255.5]*8
                all_values[2*i:2*i+2] = row
                self.assertIs(g._decision(all_values),expect)
        for bad in ([1.5,0.5],[0.0,4.5],[1.5,33280.5],[1.1,1.5],[1.5,math.inf],[math.nan,9.5]):
            with self.assertRaises(ValueError):g._decision(bad*8)
        with self.assertRaises(ValueError):g._decision([512.5,32255.5]*7)

    def test_observed_device_candidate_extrema_match_offline_adapter(self):
        recorded = (physical.HERE/'ts194_p194d_20261213.json').read_bytes()
        self.assertEqual(physical.digest(recorded),'5fb2857bd0ae84946e66794786b0698708c949d5c058877c2a6d9566962774be')
        result = json.loads(recorded)
        legs = [row for row in result['legs'] if row['arm']=='B']
        self.assertEqual(len(legs),16)
        for row in legs:
            values = [x for pair in row['values'] for x in pair]
            self.assertIs(g._decision(values),row['passed'])
        self.assertEqual((g.WORDS,g.GROUP*g.N*g.D),(physical.NUM,physical.S))

    def test_no_lse_or_dual_control_bypass(self):
        t = NS(float32='float')
        out = Mock(device='npu:0')
        lse = Mock(device='npu:0',dtype=t.float32,shape=(1,56,12992))
        for dual in (False,True):
            for native,word,fp32 in ((True,True,True),(False,True,True),(True,False,True),(True,True,False)):
                out.isfinite.return_value.all.return_value = native
                lse.isfinite.return_value.all.return_value = fp32
                with patch.object(g,'_scan',return_value=word):
                    if word and fp32 and (not dual or native):
                        self.assertIs(g._checked_result(t,None,out,lse,dual=dual),out)
                    else:
                        with self.assertRaises(ValueError):g._checked_result(t,None,out,lse,dual=dual)
        lse.dtype='half'
        with self.assertRaisesRegex(ValueError,'LSE ABI'):g._checked_result(t,None,out,lse,dual=False)

    def test_scan_coverage_and_different_per_slab_maxima(self):
        # Shape/alias simulation only. Use independent values; the separate
        # hardware test reconciles the real transforms and all device decisions.
        class Dense:
            dtype='half'; layout='ND'; device=NS(type='npu',index=0); shape=g.SHAPE
            def is_inference(self):return True
            def is_contiguous(self):return True
            def untyped_storage(self):return self
            def storage_offset(self):return 0
            def nbytes(self):return g.WORDS*2
            def numel(self):return g.WORDS
            def data_ptr(self):return 1024
            def view(self,*args):
                if args==('i16',):return signed
                if args==(8,7*12992,128):return NS(unbind=lambda axis:slabs)
                raise AssertionError('wrong raw word shape')
        x, signed = Dense(), Dense()
        signed.dtype = 'i16'
        slabs = []
        for i in range(8):
            slab = Dense();slab.dtype = 'i16';slab.shape = (7*12992,128)
            slab.data_ptr = lambda i=i:x.data_ptr()+2*i*physical.S
            slabs.append(slab)
        stack = lambda pairs:NS(device=x.device,dtype='float',shape=(len(pairs),),
                                detach=lambda:NS(cpu=lambda:NS(tolist=lambda:pairs)))
        t = NS(Tensor=Dense,int16='i16',float16='half',float32='float',strided='ND',stack=stack)
        npu = NS(get_npu_format=lambda v:2)
        def fake_magnitude(z):
            seen.append(z)
            return NS(device=z.device,dtype='float',shape=z.shape,amin=lambda:512.5,
                      amax=lambda:32256.5 if z is bad else 32255.5)
        with patch.object(g,'_magnitude',side_effect=fake_magnitude):
            for bad in [None,*slabs]:
                seen=[]
                self.assertIs(g._scan(t,npu,x),bad is None)
                self.assertEqual(seen,slabs)
            slabs[-1].data_ptr = slabs[0].data_ptr
            with self.assertRaisesRegex(ValueError,'substituted'):g._scan(t,npu,x)
            slabs.pop()
            with self.assertRaisesRegex(ValueError,'missing output slab'):g._scan(t,npu,x)
        signed.data_ptr=lambda:1024+32
        with self.assertRaisesRegex(ValueError,'alias'):g._signed(t,x)


class Original(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = (Path(g.__file__).parent/'ts58_c113_20261210.json').read_bytes()
        if physical.digest(raw)!='8f2a71b402c44ab704d74fe1950cf98779b3aeb188dbd2abc54dc903b09c6240':
            raise AssertionError('wrong full fixture')
        walks = json.loads(raw)['walks']
        cls.control,cls.historical = walks['fused_first'],walks['fused_lean']

    def test_preserved_lean_and_domain(self):
        g._sources(self.control)
        local = g._local_walk(object())
        self.assertIs(local.__code__,g.p.lean.__code__)
        self.assertIsNot(local.__globals__,g.p.lean.__globals__)
        self.assertIs(local.__globals__['domain'],g.p.plan107.domain)
        self.assertIs(g.p.lean.__globals__['raw_call'],g.p.plan107.raw_call)
        self.assertEqual([k for k,x in local.__globals__.items() if g.p.lean.__globals__[k] is not x],['raw_call'])
        with self.assertRaises(ValueError):g._sources(self.historical)
        with patch.dict(g.SOURCES,{'c64_fenced_decode_fa.py':'0'*64}),self.assertRaises(ValueError):
            g._sources(self.control)
        with self.assertRaises(ValueError):g.Trial(None,None,None,None,None,authorize=lambda:False)

    def test_historical_outputs_and_corruption(self):
        g._audit(self.historical,self.control,[45,5,0],False)
        with self.assertRaises(ValueError):g._audit(self.historical,self.control,[45,5,0],True)
        for bad in ('audio','video','domain','order','wall_ns','int8','dense_mm','final_all_sha256','final_live_sha256'):
            z=deepcopy(self.historical)
            if bad in ('audio','video'):z[bad]['sha256']='0'*64
            elif bad=='domain':z['layers'][49]['domain']['certified']=False
            elif bad=='order':z['layers'][1]['index']=2
            else:z[bad]=None if bad.endswith('sha256') else z[bad]+1
            with self.subTest(bad=bad),self.assertRaises(ValueError):g._audit(z,self.control,[45,5,0],False)

    def test_controlled_raw_invocation_preserves_fences_and_original_output(self):
        events=[]
        def sync():events.append('torch')
        buf={name:Mock() for name in ('q','k','v','o','l')}
        for i,(name,x) in enumerate(buf.items()):
            x.data_ptr.return_value=32*(i+1)
            x.fill_.side_effect=lambda value,name=name:events.append((name,math.isnan(value)))
        def launch(*args):
            self.assertEqual(args[:-1],(5,b'fixture',32,32,64,96,128,160))
            self.assertEqual(args[-1].value,17)
            events.append('launch');return 0
        lib=NS(fa910a_launch=launch,fa910a_sync=lambda s:events.append(('stream',s.value)) or 0)
        op=NS(t=NS(npu=NS(synchronize=sync,current_device=lambda:0,current_stream=lambda:NS(npu_stream=17))),
              guard=lambda:True,lib=lib,buf=buf,stream=17)
        raw=g.core.raw.f64
        out=Mock();out.data_ptr.return_value=256
        with patch.object(raw,'copy_to_nz',side_effect=lambda src,*_:events.append(src)),\
             patch.object(raw,'torch_unpack',return_value=out),\
             patch.object(g,'_checked_result',return_value=out) as check:
            self.assertIs(g._candidate(op,None,5,'fixture','qs','k','v',dual=True),out)
            check.assert_called_once_with(op.t,None,out,buf['l'],dual=True)
            self.assertEqual(events,['qs','k','v',('o',True),('l',True),'torch',('stream',17),
                                     'launch',('stream',17),'torch'])
            events.clear();op.guard=lambda:False
            with self.assertRaises(ValueError):g._candidate(op,None,5,'fixture','qs','k','v',dual=True)
            self.assertFalse(events)

    def test_qualification_hashes_cover_first_and_tail_outputs(self):
        def chain(blob):
            return NS(detach=lambda: NS(cpu=lambda: NS(contiguous=lambda: NS(numpy=lambda:blob))))
        class Fixture:
            def __getitem__(self,key):
                if isinstance(key[-1],slice):
                    seen.append(key[1]);return chain(bytes([key[1]]))
                return key
        seen=[]
        sample=b'synthetic anchors only'
        def stack(items):
            self.assertEqual(items,[(0,h,i) for h,i in g.core.ANCHORS])
            return chain(sample)
        fixture=Fixture()
        t=NS(stack=stack)
        expected=dict(sample_sha256=physical.digest(sample),
                      layer0_full_live_fa_sha256=physical.digest(bytes(range(56))),
                      all_o_sha256='1'*64,all_lse_sha256='2'*64)
        with patch.object(g.p.site.old,'whole_stats',return_value=('1'*64,'2'*64)) as whole:
            for index in range(50):g._qualify(t,fixture,None,index,expected)
            self.assertEqual(seen,list(range(56)))
            self.assertEqual(whole.call_count,5)
            for key,index in (('sample_sha256',13),('layer0_full_live_fa_sha256',0),
                              ('all_o_sha256',45),('all_lse_sha256',49)):
                with self.subTest(key=key),self.assertRaises(ValueError):
                    g._qualify(t,fixture,None,index,{**expected,key:'0'*64})

    def test_qualification_and_restore_order_on_control_only_fixture(self):
        # No real clock or device is invoked. Drive only the phase controller
        # against the historical fixture with a mock dispatch, never publish it.
        trial=object.__new__(g.Trial)
        trial.failed=False;trial.phase=0;trial.control=self.control
        trial._guard=lambda:g.need(not trial.failed,'already failed')
        trial.st=NS(_fenced=NS(lib=None),stats=dict(h2d_bytes=0,fills=[1]*10+[0]*40))
        trial.op=NS(handle=2,fused=3,buf={'l':object()});trial.npu=None
        trial.t=NS(npu=NS(reset_peak_memory_stats=lambda _:None,max_memory_reserved=lambda _:1,
                           max_memory_allocated=lambda _:1))
        def local(raw):
            def simulate(t,st,io,disp,plan,inputs,md,cl,op,w,control,*,dense):
                self.assertFalse(dense)
                w['layers']=[]
                for i,row in enumerate(control['layers']):
                    w['layers'].append(row)
                    handle,sym=(op.handle,g.core.SYMBOL) if i<45 else (op.fused,g.p.site.SYM)
                    raw(op,handle,sym,None,None,None)
                w.update(deepcopy(self.historical))
                st.stats['h2d_bytes']+=g.p.H2D
                for i in range(10,50):st.stats['fills'][i]+=1
            return simulate
        with ExitStack() as ctx:
            ctx.enter_context(patch.object(g,'_local_walk',side_effect=local))
            ctx.enter_context(patch.object(g,'_sources'))
            baseline=ctx.enter_context(patch.object(g.p,'raw_call'))
            qualified=ctx.enter_context(patch.object(g,'_qualify'))
            candidate=ctx.enter_context(patch.object(g,'_candidate'))
            for label in g.PHASES:
                w=trial.walk(label,*([None]*5))
                self.assertEqual(w['guard_scans'],50 if label in ('qualify','B1','B2') else 0)
                self.assertEqual(w['native_checks'],0 if label.startswith('B') else 50)
                self.assertEqual(w['fp32_lse_checks'],50)
                self.assertEqual(w['domain_sha256'],'29dd310a9098d5c70ca8641acee95980e4248093a6a17bc7f43a959472261f64')
            self.assertEqual([c.args[3] for c in qualified.call_args_list],list(range(50)))
            self.assertEqual((baseline.call_count,candidate.call_count),(200,150))
            self.assertEqual(sum(c.kwargs['dual'] for c in candidate.call_args_list),50)
            with self.assertRaises(ValueError):trial.walk('B1',*([None]*5))
            self.assertTrue(trial.failed)


if __name__=='__main__':
    unittest.main()
