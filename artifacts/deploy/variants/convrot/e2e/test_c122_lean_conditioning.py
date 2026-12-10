"""CPU fixtures and original evidence only: no target, weights, or speed claim."""
import copy,hashlib,json,runpy,sys,unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
from . import c122_lean_conditioning as m
E=Path(__file__).resolve().parent

class LeanPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.t=torch

    def test_positive_c102_and_independent_image_role_words(self):
        raw=(E/'ts58_c102_20261210.json').read_bytes();h=m.historical(raw);self.assertEqual(h['phase'],'all_traces_and_real_pair_repeated');self.assertNotEqual(m.ROWS['first'],m.ROWS['last']);self.assertEqual(h['contractions']['max_k'],256)
        for role in m.IMAGES:
            for leg in ('0','1'):
                self.assertEqual(h['actual'][role+':'+leg]['output_sha256'],m.ROWS[role]);self.assertEqual(h['actual'][role+':'+leg]['image_sha256'],m.IMAGES[role]);self.assertNotEqual(h['historical_control'][role]['original_words_sha256'],m.ROWS[role]);self.assertEqual(h['trace_drift'][role]['different_outputs'],0)
        self.assertGreater(sum(h['actual'][k+':1']['wall_s'] for k in m.IMAGES),209.)
        with self.assertRaisesRegex(ValueError,'different original C102'):m.historical(raw+b' ')
        for f,pin in m.SOURCE.items():self.assertEqual(hashlib.sha256((E/f).read_bytes()).hexdigest(),pin)

    def test_original_34_site_override_one_leg_real_patch_reference_and_restore(self):
        t=self.t
        class Net(t.nn.Module):
            def __init__(self):
                super().__init__();self.encoder=t.nn.Module();layer=lambda:t.nn.Conv3d(2,2,1)
                self.encoder.conv_in=layer();self.encoder.mid=t.nn.ModuleList([layer() for _ in range(31)]);self.encoder.conv_out=layer();self.quant_conv=layer()
        def cpu_cube(tt,a,b):return tt.mm(a.float(),b.float())
        torch_mm,override_before=m.old._mm,m.old.override
        net=Net();dev=t.device('cpu');x=t.tensor([1.01,-1.01,2.,1.,3.,0.,8.,5.]).reshape(1,2,1,2,2);role=[None];st={};fixed,cnt=m._fixed(cpu_cube)
        with t.inference_mode(),m._instance_scope(fixed)(t,net,dev,lambda:True,role,st) as names:
            self.assertEqual(len(names),34)
            for name,mod in net.named_modules():
                if name in names:
                    for k in ('first:0','last:0'):
                        role[0]=k;y=mod(x);ref=t.nn.functional.conv3d(x.double(),mod.weight.double(),mod.bias.double()).float();t.testing.assert_close(y,ref,atol=1.e-5,rtol=2.e-5);mod(x)
        self.assertTrue(all('forward' not in l.__dict__ for name,l in net.named_modules() if name in names));self.assertIs(m.old._mm,torch_mm);self.assertIs(m.old.override,override_before)
        self.assertEqual(m._site_stats(st['first:0'],'first')['samples'],102);self.assertEqual(m._site_stats(st['last:0'],'last')['calls'],68);self.assertGreater(cnt['split_products'],0)
        with self.assertRaisesRegex(ValueError,'missing actual convolution oracle'):
            q=copy.deepcopy(st['first:0']);q['quant_conv']['samples']-=1;m._site_stats(q,'first')
        with self.assertRaisesRegex(RuntimeError,'synthetic abort'):
            with m._instance_scope(fixed)(t,net,dev,lambda:True,role,st):raise RuntimeError('synthetic abort')
        self.assertTrue(all('forward' not in l.__dict__ for name,l in net.named_modules() if name in names))

    def fixture(self):
        t=self.t;x=t.arange(350*96,dtype=t.float32).reshape(350,96);return {'first':x,'last':-x}

    def site_fixture(self):
        z=dict(calls=8,samples=3,wide_mm=3344,first_geometry=[[1,2,1,2,2],[2,2,1,1,1],[1,1,1]],max_abs_error=0.0000001);return {k:copy.deepcopy(z) for k in ['quant_conv']+[f'encoder.c{i}' for i in range(33)]}

    def test_live_pair_order_no_second_image_call_and_refuse_bit_change(self):
        t=self.t;f=self.fixture();pins={k:m.full.words(t,v) for k,v in f.items()};st={};role=[None];calls=[];read=[]
        @contextmanager
        def opened(key):read.append(key);yield key
        def encode(key):calls.append(key);st[role[0]]=self.site_fixture();return f[key]
        with patch.object(m,'ROWS',pins),patch.object(m,'PAIR',m.full.words(t,t.cat(tuple(f.values())))):
            ret,secs=m._encode_once(t,NS(encode_image=encode),t.device('cpu'),lambda:True,role,st,opened,lambda:None);self.assertEqual(read,calls);self.assertEqual(calls,['first','last']);self.assertIs(ret['last'],f['last']);a,b=m._stage_rows(t,ret,t.device('cpu'),lambda:True);self.assertTrue(t.equal(a,f['first']) and t.equal(b,f['last']));self.assertEqual(set(secs),set(m.IMAGES))
            with self.assertRaisesRegex(ValueError,'ordered device pair differs'):m._stage_rows(t,{'last':a,'first':b},t.device('cpu'),lambda:True)
            with self.assertRaisesRegex(ValueError,'ordered device pair differs'):
                z=a.clone();z[0,0]=-0.;m._stage_rows(t,{'last':b,'first':z},t.device('cpu'),lambda:True)
            with self.assertRaisesRegex(ValueError,'corrected first FP32 row mismatch'):
                m._encode_once(t,NS(encode_image=lambda k:f['last']),t.device('cpu'),lambda:True,[None],{},opened,lambda:None)

    def test_independent_full_post_control_refuses_changed_words_or_real_site(self):
        t=self.t;f=self.fixture();p=tuple(f.values());st={k+':0':self.site_fixture() for k in f};original={'sites-'+k+'-'+i:copy.deepcopy(st[k+':0']) for k in f for i in ('0','1')}
        with patch.object(m,'ROWS',{k:m.full.words(t,v) for k,v in f.items()}):
            q=m._compare(t,p,tuple(x.clone() for x in p),st,original);self.assertEqual(q['first']['words'],33600);self.assertEqual(q['last']['different_words'],0)
            with self.assertRaisesRegex(ValueError,'direct FP32 word mismatch'):
                changed=p[0].clone();changed[0,0]=-0.;m._compare(t,p,(changed,p[1]),st,original)
            original['sites-last-1']['quant_conv']['calls']+=1
            with self.assertRaisesRegex(ValueError,'per-site oracle/work mismatch'):m._compare(t,p,p,st,original)
            original.pop('sites-first-1');
            with self.assertRaisesRegex(ValueError,'full independent C102 repeat legs missing'):m._compare(t,p,p,st,original)

    def test_no_lean_only_use_without_independently_qualified_receipt(self):
        h=(E/'ts58_c102_20261210.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'original C122 confirmation receipt mismatch'):m._positive(h,'f'*64)
        with self.assertRaisesRegex(ValueError,'C122 not numerically confirmed'):m._positive(h,m.sha(h))

    def test_actual_cli_needs_new_private_registration_and_does_not_touch_device(self):
        path=E/'c122_lean_conditioning.py';writes={};rt=Mock();d=NS(check_private_runtime_root=lambda *a:None,read_small=lambda *a,**kw:(m.RUN+'\n').encode(),write_new=lambda p,b:writes.update({p.name:b}),stop_on_term=Mock(),with_checked_runtime=rt)
        with patch.dict(sys.modules,{'c102_deterministic_pair':m.full,'run_i8_micro':d,'round43_cases':NS(CASES={}), 'round43_guard':NS(verified=Mock())}),patch('signal.signal'),patch.object(sys,'argv',[str(path),'--diagnostic']):
            with self.assertRaises(SystemExit) as exc:runpy.run_path(str(path),run_name='__main__')
        rt.assert_not_called();self.assertEqual(exc.exception.code,1);r=json.loads(writes['receipt.json']);self.assertFalse(r['completed']);self.assertEqual(r['phase'],'gate');self.assertEqual((r['sampler_updates'],r['denoiser_forwards']),(0,0))

if __name__=='__main__':unittest.main()
