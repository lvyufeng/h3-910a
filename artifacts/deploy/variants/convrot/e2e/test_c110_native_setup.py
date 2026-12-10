"""Offline tests for C110's sealed input and import closure; no torch/hardware."""
from contextlib import ExitStack
from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from . import c108_native_request as native, c110_native_setup as c


HERE = Path(__file__).resolve().parent
ROOT = Path('/fictional/c31')


def fixture():
    p = c.obj((HERE/c.PROGRESS).read_bytes()); j = c.obj((HERE/c.CLOSE).read_bytes())
    q = p['request']
    r = dict(schema='h3.convrot.e2e_fl2va_smoke/v1',model='fl2va-native',completed=False,submit_status=200,
             request={k:q[k] for k in ('prompt','size','num_frames','fps','video_shift','audio_shift','seed')},
             job_id=q['job_id'],last_status='in_progress',error='poll timeout',wall_s=7201.9,request_sha256=native.C31_LEDGER)
    r['request']['steps']=q['num_inference_steps']
    a = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' + (800).to_bytes(4,'big') + (448).to_bytes(4,'big')
    raw={ROOT/'inputs/first.png':a+b'fake-first',ROOT/'inputs/last.png':a+b'fake-last',
         ROOT/'out/receipt.json':json.dumps(r,sort_keys=True).encode()}
    return p,j,dict(ledger_relative_path='out/receipt.json',ledger_sha256=c.sha(raw[ROOT/'out/receipt.json']),
                    sigma_dependency_sha256=c.DMD_ARCHIVE),raw


class Offline(unittest.TestCase):
    def test_archive_identity_and_ingress_binding(self):
        for filename,h in c.ARCHIVED.items():
            self.assertEqual(c.sha((HERE/filename).read_bytes()),h)
        p,j,s,raw=fixture()
        def get(path,max_bytes,*,root):
            self.assertEqual(root,ROOT)
            self.assertLess(len(raw[path]),max_bytes)
            return raw[path]
        common=SimpleNamespace(read_generated=get)
        # Fixture PNG bytes are intentionally not either original; verify the
        # original pin rejects them before checking other paths via a mock.
        with self.assertRaisesRegex(ValueError,'original C31 input identity'):
            c.collect_ingress(common,native,s,p,j,ROOT)
        with patch.object(native,'_bind_request') as bind:
            out=c.collect_ingress(common,native,s,p,j,ROOT)
            bind.assert_called_once_with(out,c.REQUEST_PIN)
            self.assertEqual(out['input_files_sha256'],{k:c.sha(raw[ROOT/'inputs'/(k+'.png')]) for k in ('first','last')})
            self.assertEqual(out['seed'],20261210)
        for edit in ('bad-hash','seed','job','corrupt-png','swapped-reference-order'):
            pp,jj,ss,rr=fixture()
            if edit=='bad-hash': ss['ledger_sha256']=c.sha(b'wrong')
            elif edit=='swapped-reference-order': pp['request']['keyframes'].reverse()
            elif edit=='corrupt-png': rr[ROOT/'inputs/last.png']=b'garbage'
            else:
                ledger=c.obj(rr[ROOT/'out/receipt.json'])
                if edit=='seed': ledger['request']['seed']=1200
                else: ledger['job_id']='wrong'
                rr[ROOT/'out/receipt.json']=json.dumps(ledger).encode();ss['ledger_sha256']=c.sha(rr[ROOT/'out/receipt.json'])
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                c.collect_ingress(SimpleNamespace(read_generated=lambda path,*a,**k:rr[path]),native,ss,pp,jj,ROOT)

    def test_original_dependency_import_no_parent_init(self):
        # The real host worker starts before torch is imported. An all-module
        # test discovery can already have imported torch for unrelated tests;
        # exercise this particular import contract in its own cold interpreter.
        if any(n.split('.')[0] in c.DENY+('torch',) for n in sys.modules):
            import subprocess
            result=subprocess.run([sys.executable,'-B','-S','-m','unittest',self.id()],
                                  cwd=HERE.parents[4],capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr)
            return
        fname=Path('/tmp/fixture-time.py')
        raw=b'from vllm_omni.diffusion.sched.sigma_schedule import DMD2SigmaSchedule\ndef binding(): return DMD2SigmaSchedule\n'
        code, found=c.preflight_code('time_request.py',fname,raw)
        self.assertTrue(found)
        with c.cpu_only(),ExitStack() as st:
            dep=c._materialize(st,c.DMD,Path('/tmp/fixture-sigma.py'),compile('class DMD2SigmaSchedule: pass','test','exec'))
            mod=c._materialize(st,native.MOD+'.time_request',fname,code,dependency=dep)
            self.assertIs(mod.binding(),dep.DMD2SigmaSchedule)
            self.assertNotIn('vllm_omni',sys.modules)
            self.assertNotIn('torch_npu',sys.modules)
            for k in ('torch_npu','vllm_omni','vllm','transformers'):
                with self.assertRaisesRegex(ImportError,'disallowed_runtime_import'):
                    importlib.import_module(k)
        self.assertNotIn(c.DMD,sys.modules)
        self.assertNotIn(native.MOD+'.time_request',sys.modules)
        for s in (b'import torch_npu\n',b'import vllm_omni\n',b'from .foo import bar\n',
                  b'from typing import SomethingElse\n',b'import numpy as burner\n'):
            with self.subTest(raw=s),self.assertRaises(ValueError):
                c.preflight_code('time_request.py',fname,s)
        with self.assertRaises(ValueError):
            c.preflight_code('packed_tokens.py',fname,raw)

    def test_bad_config_refuses_paths_and_unpinned_dependency(self):
        _,_,s,_=fixture()
        for edit in ({'ledger_relative_path':'/etc/receipt.json'}, {'ledger_relative_path':'../out/receipt.json'},
                     {'ledger_relative_path':'out//receipt.json'},{'ledger_relative_path':'private.log'},
                     {'sigma_dependency_sha256':c.sha(b'unreviewed')},{'ledger_sha256':None}):
            with self.subTest(edit=edit),self.assertRaises(ValueError):
                c.approved_path({**s,**edit},native)
        self.assertEqual(c.approved_path(s,native),Path('out/receipt.json'))
        for r in (b'{"a": 0, "a": 1}',b'{"a": NaN}',b'[]'):
            with self.assertRaises(ValueError):
                c.obj(r)

    def test_handoff_must_bind_exact_host_case_and_comment(self):
        common=SimpleNamespace(BOOT=SimpleNamespace(read_text=lambda:'fixed-boot'),NS=10**9,
                               checked_handoff=Mock(return_value=dict(handoff_age_ns=0,lease_remaining_lower_bound_ns=421*10**9)))
        value=dict(run_id=c.RUN,scope=c.SCOPE,start_comment=c.COMMENT)
        bad=dict(value,start_comment=c.COMMENT+'9')
        with self.assertRaises(ValueError): c.host_gate(common,json.dumps(bad).encode(),{})
        common.checked_handoff.assert_not_called()
        c.host_gate(common,json.dumps(value).encode(),{})
        args,kwargs=common.checked_handoff.call_args
        self.assertEqual(args[0]['run_id'],c.PARENT)
        self.assertEqual(kwargs['sources'],c.PIECES)


if __name__=='__main__':
    unittest.main()
