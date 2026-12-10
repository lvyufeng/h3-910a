"""CPU-only split-K, bounded diagnostic, failure attribution, CLI and original controls."""
import hashlib,json,runpy,sys,unittest
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import Mock,patch
from . import c102_deterministic_pair as c
HERE=Path(__file__).resolve().parent

class Replay(unittest.TestCase):
    def test_original_c96_failure_is_not_a_pair(self):
        data=(HERE/'ts58_c96_20261210.json').read_bytes();e={'H3_C96_RECEIPT_SHA256':c.P96};r=c.prior(data,e);self.assertEqual(r['repeat_different_fp32_words']['last'],51);self.assertEqual(hashlib.sha256((HERE/'c96_real_input.py').read_bytes()).hexdigest(),c.ENGINE)
        with self.assertRaises(ValueError):c.prior(data+b' ',e)

    def test_conv_k_261_short_tail_not_dropped(self):
        import torch as t
        gen=t.Generator().manual_seed(102);x=t.randn((1,29,2,5,6),generator=gen);w=t.randn((4,29,1,3,3),generator=gen);b=t.randn((4,),generator=gen);ks=[]
        def cube(t,a,b):ks.append(a.shape[1]);return t.mm(a.float(),b.float())
        def candidate(t,a,b):return c.contract(t,a,b,cube)
        def run(x,w):return c.old.calc(t,x,w,b,(1,1,2),{},candidate,lambda:True,sample=True,stats=c.old.accum())
        out=run(x,w);self.assertEqual(set(ks),{5,256});expected=t.nn.functional.conv3d(x.double(),w.double(),b.double(),stride=(1,1,2)).float();self.assertTrue(t.allclose(out,expected,atol=2.e-5,rtol=1.e-5));self.assertTrue(t.equal(out.view(t.int32),run(x,w).view(t.int32)));w[:,-1]=0;self.assertFalse(t.equal(out,run(x,w)))

    def test_digest_strided_and_signed_zero(self):
        import torch as t
        x=t.arange(589,dtype=t.float32).reshape(19,31).T;actual=c.words(t,x,16);self.assertEqual(hashlib.sha256(x.contiguous().numpy()).hexdigest(),actual);x[0,0]=-0.;self.assertNotEqual(c.words(t,x,16),actual);self.assertEqual(c.words(t,x,16),c.words(t,x,1024));self.assertEqual(c.words(t,t.tensor(6.)),hashlib.sha256(t.tensor(6.).numpy()).hexdigest())

    def test_first_drift_vs_same_input_and_incomplete(self):
        log={};tr=c.Trace(lambda k,v:log.setdefault(k,v));self.assertFalse(tr.passed())
        for image in ('first','last'):
            for i in range(140):tr.event(image+':0','conv_'+str(i),'x','y')
        for image in ('first','last'):
            for i in range(140):tr.event(image+':1','conv_'+str(i),'changed' if image=='last' and i==7 else 'x','bad' if image=='last' and i in (7,40) else 'y')
        tr.flush();self.assertEqual(len(log),8);self.assertFalse(tr.passed());self.assertEqual(tr.summary['last']['first_drift']['index'],7);self.assertEqual(tr.summary['last']['first_same_input_drift']['index'],40);self.assertIsNone(tr.summary['first']['first_drift'])

    def test_joined_trace_rejects_intermediate_drift_even_on_equal_final_rows(self):
        import torch as t
        from contextlib import contextmanager
        class Model(t.nn.Module):
            def __init__(self):
                super().__init__();self.encoder=t.nn.ModuleList([t.nn.Identity() for _ in range(33)]);self.quant_conv=t.nn.Identity()
            def _adaptive_encode(self,x):
                for module in self.encoder:x=module(x)
                return self.quant_conv(x)
            def encode_base(self,x):return self._adaptive_encode(x)
            def encode_images(self,x):return [self.encode_base(x).half()]
        @contextmanager
        def mock_scope(tt,model,dev,auth,role,stages):yield {'quant_conv'}|{'encoder.'+str(i) for i in range(33)}
        for perturb in (False,True):
            model=Model();role=[None];stages={};modes={};tr=c.Trace(lambda *a:None);rows={};saved=[];dev=t.device('cpu');org_methods=(c.old._mm,c.old.override,c.old.publish)
            with patch.object(c.old,'override',mock_scope),patch.object(c,'rng',return_value='cpu_sha:device_sha'),c.routed(t,HERE,tr):
                with c.old.override(t,model,dev,lambda:True,role,stages) as sites:
                    for label in ('first:0','last:0','first:1','last:1'):
                        role[0]=label;x=t.ones((4,4),dtype=t.float32);bad=model.encoder[0].register_forward_pre_hook(lambda m,args:(args[0]*2.,)) if perturb and label=='last:1' else None
                        lat=model.encode_images(x);self.assertEqual(lat[0].dtype,t.float16)
                        if bad:bad.remove()
                        # Stand-in for final normalization. Deliberately *identical*
                        # across passes to show that an echo cannot mask internal drift.
                        rows[label]=t.full((350,96),1. if label.startswith('first') else 2.)
                        stages[label]={k:dict(calls=1,samples=3,wide_mm=1) for k in sites}
                if perturb:
                    with self.assertRaisesRegex(ValueError,'trace diverged'):c.old.publish(t,lambda:True,rows,stages,sites,dev,lambda a,b:saved.append(1),{})
                else:c.old.publish(t,lambda:True,rows,stages,sites,dev,lambda a,b:saved.append(1),{})
            self.assertEqual(saved,[] if perturb else [1]);self.assertTrue(all(x not in model.__dict__ for x in ('encode_base','encode_images','_adaptive_encode')));self.assertEqual((c.old._mm,c.old.override,c.old.publish),org_methods);self.assertEqual(tr.passed(),not perturb)

    def test_actual_cli_guard_failure_no_hardware(self):
        writes={};comm=NS(check_private_runtime_root=lambda *a:None,read_small=lambda *a,**kw:(c.RUN+'\n').encode(),write_new=lambda path,data:writes.update({path.name:data}),stop_on_term=Mock());path=HERE/'c102_deterministic_pair.py'
        with patch.dict(sys.modules,{'run_i8_micro':comm,'round43_guard':NS(verified=lambda root,tag:lambda:False),'c96_real_input':c.old}),patch('signal.signal'),patch.object(sys,'argv',[str(path),'--diagnostic']):
            with self.assertRaises(SystemExit) as ex:runpy.run_path(str(path),run_name='__main__')
        self.assertEqual(ex.exception.code,1);self.assertEqual(set(writes),{'attempt.json','private-error.txt','receipt.json'});r=json.loads(writes['receipt.json']);self.assertEqual(r['error'],'expired');self.assertEqual(r['run_id'],c.RUN)
if __name__=='__main__':unittest.main()
