"""Run the actual C94 CLI as __main__ with target operations simulated on CPU."""
import contextlib
import ctypes
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch

HERE=Path(__file__).resolve().parent
ENTRY=HERE/'c94_condition_entry.py'
RUN='e2e20261210c94'
ROOT=Path('/home/h3-convrot-i8-'+RUN)
GATE_SHA='bd2a83a7e992956520d7066b731f6b74d1fca662a1b989c2438d7f3ffa9c84be'


class CLI(unittest.TestCase):
    def cli(self,argv=('--diagnostic',),*,missing=False,bad_marker=False,denied=False,altered=False):
        writes={};checked=[];callbacks=[];staged=HERE/'c91_stable_refiner.py';real_sha=hashlib.sha256
        def read(path,limit,**kw):
            if path.name=='launcher-started':return b'wrong' if bad_marker else (RUN+'\n').encode()
            if path.name=='execution-gate.json':return b'fixture gate'
            if path.name=='c91_stable_refiner.py':return staged.read_bytes()
            return b'fixture OpenMP'
        def logread(path,*a,**kw):
            self.assertEqual(path,Path('/home/h3-convrot-i8-e2e20261210c91/log/native.log'));return b'bad' if altered else (HERE/'ts58_c91_native_20261210.log').read_bytes()
        def write(path,buf):
            self.assertEqual(path.parent,ROOT);self.assertNotIn(path.name,writes);writes[path.name]=buf
        def rt(r,sdk,cb):cb(Mock());r['process_math_modes_restored']=True
        common=NS(RUNTIME=Path('/mock/runtime'),SDK=HERE,with_checked_runtime=rt,read_small=read,read_generated=logread,private_dir=lambda p:True,write_new=write,check_private_runtime_root=lambda root,src:checked.append((root,Path(src).resolve())),stop_on_term=Mock(),digest=lambda raw:'611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43')
        def verified(root,key):self.assertEqual((root,key),(ROOT,'c94'));return lambda:not denied
        def execute(t,root,auth,report,save):
            self.assertEqual(root,ROOT);self.assertTrue(auth());self.assertIn('attempt.json',writes);callbacks.append(1);report.update(c91_verified=True,joined_checks_passed=True)
        # Deliberately no global `gate` or `.main` on the engine stub: C94 must
        # have its own bound JSON writer and invoke ONLY its verified callable.
        engine=NS(__file__=str(ROOT/'c91_stable_refiner.py'),execute_joined=execute)
        mods={'run_i8_micro':common,'round43_guard':NS(verified=verified),'c91_stable_refiner':None if missing else engine}
        with patch.dict(sys.modules,mods),patch.object(sys,'path',list(sys.path)),patch.object(sys,'argv',[str(ENTRY),*argv]),patch('signal.signal'),patch.object(ctypes,'CDLL'),patch('os.path.lexists',return_value=False),patch.object(hashlib,'sha256',side_effect=lambda b:NS(hexdigest=lambda:GATE_SHA) if b==b'fixture gate' else real_sha(b)),contextlib.redirect_stderr(io.StringIO()):
            try:runpy.run_path(str(ENTRY),run_name='__main__')
            except SystemExit as exc:rc=exc.code
            except ValueError:rc='marker refused'
        return rc,writes,checked,callbacks

    def test_actual_cli_success_requires_new_marker_and_bound_json_writer(self):
        rc,w,checks,calls=self.cli();self.assertEqual(rc,0);self.assertEqual(checks,[(ROOT,ENTRY)]);self.assertEqual(calls,[1]);self.assertEqual(list(w),['attempt.json','receipt.json']);self.assertEqual(json.loads(w['attempt.json'])['run_id'],RUN);self.assertTrue(json.loads(w['receipt.json'])['completed'])

    def test_missing_engine_after_auth_yields_error_and_final_receipt(self):
        rc,w,_,calls=self.cli(missing=True);self.assertEqual(rc,1);self.assertFalse(calls);self.assertEqual(set(w),{'attempt.json','private-error.txt','receipt.json'});r=json.loads(w['receipt.json']);self.assertFalse(r['completed']);self.assertEqual(r['phase'],'import_private_engine');self.assertEqual(r['error_type'],'ModuleNotFoundError')

    def test_invalid_invocation_does_not_touch_worker(self):
        for args in ((),('--diagnostic','--retry')):
            rc,w,checks,calls=self.cli(args);self.assertEqual((rc,w,checks,calls),(2,{},[],[]))
        rc,w,_,calls=self.cli(bad_marker=True);self.assertEqual(rc,'marker refused');self.assertEqual((w,calls),({},[]))

    def test_failed_prior_or_lease_never_starts_device(self):
        for kw,phase in [({'altered':True},'confirm_c91_startup_failure'),({'denied':True},'verify_c94_lease')]:
            rc,w,_,calls=self.cli(**kw);self.assertEqual(rc,1);self.assertFalse(calls);self.assertEqual(json.loads(w['receipt.json'])['phase'],phase)

if __name__=='__main__':unittest.main()
