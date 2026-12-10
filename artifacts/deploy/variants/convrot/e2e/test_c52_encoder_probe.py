"""No targets/torch imports: C52 admission, C53 seal and failure receipt tests."""
from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import Mock,patch
from . import c52_encoder_probe as p
from . import c53_encoder as next_run


def fixture():
    g=p.G
    return dict(schema=p.FMT,run_id='e2e20261210c52',phase='preflight_pass',completed=True,caps=dict(p.CAPS),private_sources=dict(p.SOURCES),hidden_states_available=False,production_admitted=False,full_clip=False,cuda_compared=False,
        metadata=dict(header_only=True,payloads_verified=False,production_admitted=False,source_encoder_sha256=p.SOURCES['NPU_encoder_FP16_executed124.py'],shard_bytes=66714912872,text_blocks=50,vision_blocks=27,vision_grid=[[1,28,50]]*2,native_input_tokens=734,selected_parameter_bytes_fp16=48*g,shared_fp16_bytes=3*g,max_text_block_bytes=g,max_vision_block_bytes=g//8,npu_staging_bytes=6*g,cpu_increment_budget_bytes=102*g,npu_increment_budget_bytes=12*g,host_available_before=130*g,device_free_before=20*g,process_rss_before=g),
        runtime=dict(process_math_modes_restored=True,device_scope='Ascend910A/physical0',amp_enabled=False,actual_compile_full_soc='Ascend910A',actual_compile_arch='dav-c100',torch='2.10.0+cpu',torch_npu='2.10.0.post7'))


class GateAndRun(unittest.TestCase):
    def test_sources_match_committed_staging(self):
        here=Path(__file__).parent; rel=here.parents[1]/'fastvideo/release_metadata/component-identities-323.json'; native=here.parents[3]/'diagnostics/round124/NPU_encoder_FP16_executed124.py'
        for name,f in [('encoder_lane.py',here/'encoder_lane.py'),('conditioning.py',here/'conditioning.py'),('run_i8_micro.py',here.parent/'run_i8_micro.py'),('NPU_encoder_FP16_executed124.py',native),('component-identities-323.json',rel)]:self.assertEqual(p.SOURCES[name],hashlib.sha256(f.read_bytes()).hexdigest())

    def test_seal_requires_complete_identity_and_external_exact_bytes(self):
        r=fixture();raw=p.packed(r);pin=hashlib.sha256(raw).hexdigest();self.assertEqual(p.check_prior(raw,pin),r)
        for bad in (None,'','f'*64):
            with self.assertRaises(ValueError):p.check_prior(raw,bad)
        with self.assertRaises(ValueError):p.check_prior(raw+b'\n',pin)
        for container,key,v in [('','completed',False),('','full_clip',True),('','run_id','e2e20261210c53'),('','production_admitted',True),('caps','device_limit_bytes',64*p.G),('private_sources','conditioning.py','unknown'),('runtime','process_math_modes_restored',False),('metadata','header_only',False),('metadata','payloads_verified',True),('metadata','text_blocks',49),('metadata','host_available_before',1000),('metadata','npu_increment_budget_bytes',16*p.G+1)]:
            bad=deepcopy(r);dest=bad[container] if container else bad;dest[key]=v;data=p.packed(bad)
            with self.subTest(key=key),self.assertRaises(ValueError):p.check_prior(data,hashlib.sha256(data).hexdigest())

    def test_no_run_without_explicit_private_fp16(self):
        lane=Mock()
        with patch.dict(next_run.os.environ,{},clear=True),self.assertRaisesRegex(ValueError,'private FP16'):
            next_run.run(None,lane,lambda:True,{})
        lane.run_c31_hidden.assert_not_called()

    def test_failed_callback_survives_runtime_finally_failure(self):
        import json
        store={}; common=Mock(); common.RUNTIME=Path('/t');common.SDK=Mock();common.read_small.side_effect=lambda path,*a,**kw:(b'e2e20261210c52\n' if path.name=='launcher-started' else path.name.encode());common.digest.side_effect=lambda b:p.SOURCES.get(b.decode(),p.GOMP);common.write_new.side_effect=lambda path,b:store.__setitem__(path.name,b)
        def rt(r,path,func):
            r['phase']='tik_target_and_capability'
            try:func(Mock())
            finally: raise RuntimeError('restore failed')
        common.with_checked_runtime.side_effect=rt; native=NS(OFFLOADER={},ROOT_RUNTIME=Path('/t')); guard=NS(verified=lambda *a:lambda:True)
        def fail(*args):raise ValueError('encoder kernel stopped')
        with patch.dict(sys.modules,{'run_i8_micro':common,'round43_guard':guard,'encoder_lane':native}),patch.object(p.sys,'argv',['probe','--diagnostic']),patch.object(p.sys,'path',list(p.sys.path)),patch.object(p.ctypes,'CDLL'),patch.object(p.signal,'signal'):
            self.assertEqual(p.invoke('c52','unused',fail),1)
        row=json.loads(store['receipt.json']); self.assertFalse(row['completed']); self.assertEqual(row['phase'],'device_preflight');self.assertEqual(row['error_type'],'ValueError');self.assertEqual(row['error'],'encoder kernel stopped');self.assertIn('phase-device_preflight.json',store);self.assertEqual(row['runtime']['phase'],'tik_target_and_capability')

if __name__=='__main__':unittest.main()
