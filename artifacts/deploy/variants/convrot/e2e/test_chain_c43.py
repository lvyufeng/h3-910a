"""C43 offline admission, continuity and fixture tests; no NPU or compilation."""
import copy
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import unittest

from . import chain_c43 as c


class Chain43(unittest.TestCase):
    def setUp(self):
        self.t=100*c.NS
        self.boot='adadadad-dead-beef-aaaa-111111111111'
        start=datetime(2026,12,10,6,tzinfo=timezone.utc)
        self.pins={name:hashlib.sha256(name.encode()).hexdigest() for name in c.SOURCES}
        self.g={'scope':c.SCOPE,'run_id':c.RUN,'start_comment':c.START,'project_in_progress_verified':True,
                'cann_env_sha256':c.CANN,'bridge_sha256':c.common.BRIDGE_SHA,'sources':dict(self.pins),
                'clock':{'target_boot_id':self.boot,'target_boottime_ns':self.t,'controller_verified_at':(start+timedelta(seconds=10)).isoformat()},
                'lease':{'host':'ts-58','pool':'dormant','note':'#30:'+c.RUN,'claimed_at':start.isoformat(),'expires_at':(start+timedelta(minutes=40)).isoformat()}}

    def window(self,g=None,age=0):return c.LeaseWindow(g or self.g,self.pins,self.boot,self.t+age*c.NS)

    def test_real_prefix_and_cpu_fixture(self):
        import torch
        g=torch.Generator(device='cpu').manual_seed(3912026)
        x=torch.randn((c.c39.M,c.c39.H),generator=g,dtype=torch.float32)*.2
        # CPU is a test oracle for fixture identity, never the device execution.
        x=c.lane._bf16_rne(torch,x,False)
        h=hashlib.sha256(c.lane.word_store(torch,x[:c.c39.LIVE].contiguous()).numpy()).hexdigest()
        f=Path(c.__file__).parent/'ts58_c39_diagnostic_20261210.json';r=json.loads(f.read_bytes())
        from unittest.mock import patch
        # CPU RNG/FP32 multiplication can differ by architecture. Validate the
        # seed/operation order against the C39 procedure *on this interpreter*,
        # not by substituting a local hash for the device-side station gate.
        cpu=torch.device('cpu')
        with patch.object(torch,'device',return_value=cpu):
            same,md=c.c39_fixture(torch)
        self.assertEqual(h,hashlib.sha256(c.lane.word_store(torch,same[:c.c39.LIVE].contiguous()).numpy()).hexdigest()); self.assertEqual(c.PINS,r['stations'])
        self.assertEqual(md['segments'],c.c39.SEG);self.assertEqual(tuple(md['position_ids'].shape),(1024,3))
        self.assertEqual(c.C39_SOURCE,hashlib.sha256(Path(c.c39.__file__).read_bytes()).hexdigest())

    def test_checked_handoff_budget_and_expiry(self):
        w=self.window(age=1);self.assertTrue(w.check(self.boot,self.t+599*c.NS));self.assertEqual(w.checks,1)
        self.assertRaisesRegex(ValueError,'deadline',w.check,self.boot,self.t+601*c.NS)
        for boot,n in [('00000000-1111-2222-3333-444444444444',self.t+3*c.NS),(self.boot,self.t-1)]:
            with self.assertRaises(ValueError): w.check(boot,n)
        with self.assertRaisesRegex(ValueError,'window'):self.window(age=31)
        g=copy.deepcopy(self.g); end=datetime.fromisoformat(g['lease']['expires_at'])
        g['clock']['controller_verified_at']=(end-timedelta(seconds=729)).isoformat()
        with self.assertRaisesRegex(ValueError,'window'):self.window(g)
        g['clock']['controller_verified_at']=(end-timedelta(seconds=730)).isoformat()
        self.assertTrue(self.window(g).check(self.boot,self.t+599*c.NS))

    def test_deny_different_source_registration_lease_or_sdk(self):
        for section,key,val in [('lease','note','#30:old'),('lease','pool','ci'),('lease','host','ts-133'),
                ('sources',c.SOURCES[0],'f'*64),('clock','target_boot_id','x'),(None,'start_comment',c.START+'2'),
                (None,'cann_env_sha256','f'*64),(None,'project_in_progress_verified',False),(None,'run_id','untrusted')]:
            g=copy.deepcopy(self.g);(g if section is None else g[section])[key]=val
            with self.subTest(key=key),self.assertRaises((ValueError,c.common.Stop)): self.window(g)

    def test_layout_covers_token_extent_and_valid_time_indices(self):
        c.validate_layout(1024,1001,(.563,.83,.999),c.c39.SEG)
        for m,live,times,segments in [(15,1,[0],[[0,15,0,2]]),(16,17,[0],[[0,16,0,0]]),
                (16,10,[float('nan')],[[0,16,0,0]]),(16,10,[0],[[0,2,0,0],[3,16,0,0]]),
                (16,10,[0],[[0,16,1,0]]),(16,10,[0],[[0,16,0,3]]),(16,10,[0],[[0,True,0,0]]),
                (16,10,[0],[[0,15,0,1]])]:
            with self.subTest(m=m,live=live,segments=segments),self.assertRaises(ValueError):c.validate_layout(m,live,times,segments)

    def test_only_one_live_layer_and_next_input_is_last_output(self):
        class Store:
            def __init__(self):self.calls=[];self.active=None
            @contextmanager
            def layer(self,i):
                if self.active is not None: raise AssertionError('nested layer')
                self.active=i;self.calls.append(i)
                try:yield i
                finally:self.active=None
        store=Store();outputs=[object()]; start=outputs[0];r={}
        def apply(i,b,inp):
            self.assertEqual(store.active,i);self.assertEqual(b,i);self.assertIs(inp,outputs[-1]);outputs.append(object());return outputs[-1]
        self.assertIs(c._walk_once(store,start,apply,r),outputs[-1]); self.assertEqual(store.calls,list(range(50)));self.assertEqual(len(outputs),51)
        def fail(i,b,inp):
            if i==4: raise ValueError('input nonfinite')
            return (inp,)
        s=Store()
        with self.assertRaisesRegex(ValueError,'nonfinite'):c._walk_once(s,start,fail,{})
        self.assertIsNone(s.active);self.assertEqual(s.calls,[0,1,2,3,4])

    def test_static_upload_accounting(self):
        self.assertEqual(len(c.SOURCES),len(set(c.SOURCES)));self.assertEqual(c.WORKSPACE,4<<30);self.assertEqual(c.PROCESS_LIMIT,14<<30)
        self.assertEqual(50*c.ls.DEVICE_SLOT_BYTES+sum(c.ls.SIZES[d]*c.math.prod(shape) for d,shape,_ in c.ls.GLOBALS.values()),19367994464)

if __name__=='__main__':unittest.main()
