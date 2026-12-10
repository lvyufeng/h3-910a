"""Offline, no-device tests for C112 preregistration/manifest and inherited env."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import c112_launch_plan as plan,round43_cases as inherited

E=Path(__file__).resolve().parent


class Registration:
    """In-memory candidate registry only: never edits the shared registry."""
    def __init__(self):
        self.CASES=dict(inherited.CASES)
        self.CASES['c112']=plan.entry(inherited)
        self.c112_files=plan.files(inherited)
        self.parent_id=plan.RUN
        self.comment_id='1234567890123456'  # fixture, not a real issue record
    def files(self,key):return self.c112_files if key=='c112' else inherited.files(key)
    def parent(self,key):return self.parent_id if key=='c112' else inherited.parent(key)
    def comment(self,key):return self.comment_id if key=='c112' else inherited.comment(key)


class LaunchPlan(unittest.TestCase):
    def test_union_includes_every_predecessor_and_import_from_flat_only(self):
        proof=plan.preview(inherited,E);names=plan.files(inherited);self.assertEqual(len(names),76)
        self.assertEqual(set(names),set().union(*(inherited.files(k) for k in plan.BASES),[n+'.py' for n in plan.NEW],['c112-admission.json']))
        self.assertEqual(set(proof['sources']),set(names));self.assertNotIn('c112_launch_plan.py',names)
        with tempfile.TemporaryDirectory() as directory:
            flat=Path(directory)
            for name in names:(flat/name).write_bytes(plan.source_path(E,name).read_bytes())
            # -I -S means no user site or site-packages and -B creates no cache.
            # Proves the worker and producer/DiT bootstrap imports actually load
            # in flat mode, without accessing torch, vLLM or executing any model.
            script="import sys;sys.path.insert(0,sys.argv[1]);import c112_local_first_forward as w,c91_stable_refiner,c102_deterministic_pair,c100_tail_precision;assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules;assert w.RUN=='e2e20261210c112'"
            result=subprocess.run([sys.executable,'-I','-S','-B','-c',script,directory],capture_output=True,text=True,timeout=15)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_exact_admission_binds_gate_pins_not_just_receipts(self):
        raw=(E/'c112-admission.json').read_bytes();obs=plan.admit(raw)
        self.assertEqual(obs['originals']['c94']['gate'],'dd115610e0c15b0c169ebebeec872635fd2176cd97fe0a796eada51d6cfe96e3')
        for key in ('c94','c100','c102','c110'):
            self.assertEqual(obs['originals'][key]['receipt'],plan.sha((E/f'ts58_{key}_20261210.json').read_bytes()))
        with self.assertRaisesRegex(ValueError,'immutable admission'):plan.admit(raw+b' ')
        obs['originals']['c94']['gate']=obs['originals']['c100']['gate'];changed=(json.dumps(obs,sort_keys=True,separators=(',',':'))+'\n').encode()
        # Even allow-listing a changed JSON file as a whole would not implicitly
        # allow freshly derived or swapped original execution gates.
        with patch.object(plan,'ADMISSION_PIN',plan.sha(changed)),self.assertRaisesRegex(ValueError,'original gate/receipt'):plan.admit(changed)

    def test_native_knobs_and_all_14_receipt_controls_survive_shell_quoting(self):
        pairs=shlex.split(plan.extras(E));self.assertEqual(len(pairs),16)
        env=dict(kv.split('=',1) for kv in pairs);self.assertEqual(env,plan.env_dict(E))
        self.assertEqual(env['VLLM_OMNI_910A_TE_DTYPE'],'fp16');self.assertEqual(env['VLLM_OMNI_910A_TEXT_HF_MATH'],'1')
        self.assertEqual(set(plan.ENV_PINS),{50,52,53,56,59,61,62,65,67,73,78,84,87,96})
        for case in plan.ENV_PINS:self.assertEqual(env[f'H3_C{case}_RECEIPT_SHA256'],hashlib.sha256((E/f'ts58_c{case}_20261210.json').read_bytes()).hexdigest())
        self.assertTrue(all(k.startswith('H3_C') or k.startswith('VLLM_OMNI_910A_') for k in env))

    def test_registry_fails_closed_on_wrong_parent_comment_budget_or_missing_json(self):
        cases=Registration();self.assertEqual(plan.validate(cases,E)['lease_margin_s'],1940)
        for how in ('parent','comment','window','json','dup','script'):
            c=Registration()
            if how=='parent':c.parent_id='e2e20261210c113'
            elif how=='comment':c.comment_id=inherited.comment('c94')
            elif how=='window':c.CASES['c112']=(plan.ENTRY,600,730,c.CASES['c112'][3])
            elif how=='json':c.c112_files=tuple(n for n in c.c112_files if n!='component-identities-323.json')
            elif how=='dup':c.c112_files=c.c112_files+(c.c112_files[0],)
            else:c.CASES['c112']=(plan.ENTRY,1800,1940,c.CASES['c112'][3]+['c113_full_fused_dit'])
            with self.subTest(how=how),self.assertRaises(ValueError):plan.validate(c,E)

    def test_wrong_helper_contents_and_provider_fallback_refused(self):
        real=plan._read
        def changed(path,cap):
            raw=real(path,cap);return raw+b'\n' if path.name=='lane_sampler.py' else raw
        with patch.object(plan,'_read',side_effect=changed),self.assertRaisesRegex(ValueError,'fingerprint'):plan.preview(inherited,E)
        with self.assertRaises(ValueError):plan.source_path(E,'../not-registered.py')
        self.assertEqual(plan.source_path(E,'component-identities-323.json').parent.name,'release_metadata');self.assertEqual(plan.source_path(E,'NPU_encoder_FP16_executed124.py').parent.name,'round124')

if __name__=='__main__':unittest.main()
