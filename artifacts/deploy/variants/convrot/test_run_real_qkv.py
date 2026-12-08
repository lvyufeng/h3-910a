"""C01 isolation and reuse tests; no device, compiler, actual model file, or network."""
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import run_real_qkv as c, ts58_host_audit as audit
else:
    import run_real_qkv as c
    import ts58_host_audit as audit

HERE = Path(__file__).resolve().parent


class ImmutableInputs(unittest.TestCase):
    def test_b05_and_reference_are_the_previously_published_ones(self):
        b05 = json.loads((HERE/'ts58_qkv20261208b05.json').read_bytes())['kernel']
        self.assertEqual((c.OBJECT, c.METADATA, c.DISASSEMBLY, c.GENERATED_CCE),
                         tuple(b05[k] for k in ('object_sha256','metadata_sha256','disassembly_sha256','generated_signature_cce_sha256')))
        self.assertEqual(c.B05_ROOT.name, 'h3-convrot-i8-qkv20261208b05')
        self.assertEqual(c.ROOT.name, 'h3-convrot-i8-realqkv20261208c01')
        self.assertNotEqual(c.SCOPE, c.slab_run.SCOPE)
        pin = json.loads((HERE/'ts58_realqkv_block0_audit_20261208.json').read_bytes())
        self.assertEqual(c.ORACLE, pin['expected_i32_mn_sha256'])
        self.assertNotEqual(c.ORACLE, c.slab_run.EXPECTED)
        self.assertEqual((c.EVIDENCE_PINS['weight_sha256'], c.EVIDENCE_PINS['weight_scale_sha256']),
                         (pin['qkv_weight']['sha256'],pin['qkv_scale']['sha256']))
        self.assertEqual(c.EVIDENCE_PINS['activation_sha256'],pin['activation_sha256'])
        self.assertEqual(c.EVIDENCE_PINS['header_sha256'],pin['header_sha256'])
        self.assertEqual(pin['witness_first_last'],[138414,180631])

    def test_handoff_deadline_is_absolute_bounded_and_not_optional(self):
        sample = 500*c.common.NS
        c.check_deadline(str(sample+5*c.common.NS), sample, sample+4*c.common.NS)
        for txt,now in ((None,sample),('∞',sample),('+27',sample),('7'*20,sample),
                        (str(sample),sample), (str(sample+1),sample+2),
                        (str(sample+31*c.common.NS),sample), (str(sample+91*c.common.NS),sample), (str(sample+2),sample-1)):
            with self.subTest(text=txt,now=now), self.assertRaises(c.common.Stop):
                c.check_deadline(txt,sample,now)

    def test_missing_or_changed_b05_never_compiles(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            with patch.object(c.slab_run,'build',side_effect=AssertionError('no rebuild')):
                with self.assertRaises(FileNotFoundError): c.inspect_b05(root)
                data=b'{"completed":true}'; (root/'receipt.json').write_bytes(data)
                with self.assertRaisesRegex(c.common.Stop,'b05_artifact_digest_mismatch'):
                    c.inspect_b05(root)
                self.assertEqual(c.pinned_generated(root,'receipt.json',1024,c.common.digest(data)),data)
                (root/'fake.o').symlink_to(root/'receipt.json')
                with self.assertRaises(c.common.Stop): c.pinned_generated(root,'fake.o',1024,c.common.digest(data))
                self.assertFalse((root/'build-qkv').exists())

    def test_each_b05_artifact_is_pinned_before_its_bytes_can_be_used(self):
        sym=c.slab_run.slab.KERNEL+'__kernel0'; isa={'elf_kernel_text_bytes':1220}
        old=dict(object_sha256=c.OBJECT, metadata_sha256=c.METADATA, disassembly_sha256=c.DISASSEMBLY,
                 generated_signature_cce_sha256=c.GENERATED_CCE, explicit_five_gm_abi_verified=True,
                 registered_from_sealed_bytes=True, repeat_i32_words_identical=True, kernel_symbol=sym,
                 launches=[{'exact_accumulator_match':True}]*2, **isa)
        receipt=json.dumps(dict(schema='h3.convrot.integer_probe/v1',run_id=c.B05_RUN,completed=True,
            exact_accumulator_match=True, process_math_modes_restored=True,trials=[old])).encode()
        root=c.B05_ROOT; b=str(c.slab_run.slab.KERNEL); base='build-qkv/kernel_meta/'+b
        unit={root/'receipt.json':(receipt,c.B05_RECEIPT),root/(base+'.o'):(b'object',c.OBJECT),
              root/(base+'.json'):(b'{}',c.METADATA),root/'build-qkv/device-disassembly.txt':(b'dump',c.DISASSEMBLY)}
        valid={buf:pin for buf,pin in unit.values()}
        for changed in (*unit,None):
            def readfile(p,maximum,**kw):
                self.assertEqual(kw['root'],root); return b'corrupted' if p==changed else unit[p][0]
            with self.subTest(changed=changed), patch.object(c.common,'read_generated',side_effect=readfile), \
                 patch.object(c.common,'digest',side_effect=lambda data:valid.get(data,'0'*64)), \
                 patch.object(c.common,'exact_kernel_metadata',return_value=sym), \
                 patch.object(c.common,'device_kernel_span',return_value=Mock(size=1220)), \
                 patch.object(c.common,'isa_chain_evidence',return_value=isa), \
                 patch.object(c.common,'sealed_kernel_object',return_value=contextlib.nullcontext((1,'sealed'))) as sealed:
                if changed is not None:
                    with self.assertRaisesRegex(c.common.Stop,'b05_artifact_digest_mismatch'), c.existing_kernel({}):
                        self.fail('mutated artifact reached registration boundary')
                    sealed.assert_not_called()
                else:
                    row={}
                    with c.existing_kernel(row) as pair:
                        self.assertEqual(pair,('sealed',sym)); self.assertTrue(row['reused_b05_object'])
                        self.assertFalse(row['build_cce_returned']); self.assertEqual(row['b05_receipt_sha256'],c.B05_RECEIPT)
                    sealed.assert_called_once_with(b'object')

    def test_private_report_sources_and_real_witnesses_survive_but_data_do_not(self):
        pins={name:'f'*64 for name in c.SOURCES}
        self.assertEqual(audit.project_object({'sources':pins|{'private-array.raw':'b'*64}}),{'sources':pins})
        data={'b05_receipt_sha256':c.B05_RECEIPT,'reused_b05_object':True,'build_cce_returned':False,
              **c.EVIDENCE_PINS,'packed_activation_sha256':'d'*64,'packed_weight_sha256':'c'*64,
              'launches':[{'witness_first_i32':138414,'witness_last_i32':180631,'witness_match':True}]}
        self.assertEqual(audit.project_object({'trials':[data|{'raw_tensor':'private','weight_path':'private'}],
                                                'weight_read_attempted':True,'weight_scale_applied':False}),
                         {'trials':[data], 'weight_read_attempted':True,'weight_scale_applied':False})
        self.assertEqual(audit.project_object({'weight_sha256':'not a digest'}),{})

    def test_describe_needs_no_backend_and_execution_refuses_wrong_host(self):
        run=[sys.executable,'-S','-B',c.__file__]
        d=json.loads(subprocess.check_output(run+['--describe'],timeout=6)); self.assertTrue(d['not_executed'])
        self.assertEqual(d['object_sha256'],c.OBJECT); self.assertTrue(d['uses_real_weights']); self.assertFalse(d['new_compile'])
        if os.uname().nodename!='ascend58':
            res=subprocess.run(run+['--diagnostic-only'],capture_output=True,timeout=6)
            self.assertNotEqual(res.returncode,0); self.assertIn(b'wrong_host',res.stderr)


class RealDispatch(unittest.TestCase):
    def test_packed_values_are_bound_before_register(self):
        raw=(bytearray(86016),bytearray(115605504),bytearray([17])*32,bytearray([237])*32)
        facts=c.EVIDENCE_PINS | {'packed_weight_sha256':c.common.digest(raw[1]), 'packed_activation_sha256':c.common.digest(raw[0])}
        c.validate_inputs(raw,facts)
        with self.assertRaisesRegex(c.common.Stop,'real_input_or_oracle_not_pinned'):
            c.validate_inputs(raw, facts|{'weight_sha256':'0'*64})
        raw[0][-1]=77
        with self.assertRaisesRegex(c.common.Stop,'real_packed_operand_hash'):
            c.validate_inputs(raw,facts)
        with self.assertRaisesRegex(c.common.Stop,'real_packed_input_extent'): c.validate_inputs(raw[:3],facts)

    def test_no_registration_on_preparation_or_input_gate_failure(self):
        for phase in ('prepare','validate'):
            with self.subTest(phase=phase):
                report={}; row={'launches':[]}; register=Mock()
                prep=Mock(return_value=((),None,{})); validation=Mock()
                (prep if phase=='prepare' else validation).side_effect=c.common.Stop('test_invalid_pin')
                with patch.object(c.slab_run,'capacity',return_value={'core_count':32}), \
                     patch.object(c,'existing_kernel',return_value=contextlib.nullcontext(('sealed','sym'))), \
                     patch.object(c.inputs,'prepare',prep),patch.object(c,'validate_inputs',validation), \
                     patch.object(c.slab_run,'register_verified',register),self.assertRaisesRegex(c.common.Stop,'invalid_pin'):
                    c.run_case(None,None,None,None,report,row)
                register.assert_not_called(); self.assertEqual(row['launches'],[])

    def test_real_compare_uses_frozen_reference_and_actual_coordinate_witnesses(self):
        raw,expected=object(),object(); report={}; row={'launches':[]}
        def compare(data, oracle):
            self.assertIs(oracle,expected)
            return dict(witness_match=True,witness_first_i32=138414,witness_last_i32=180631 if data==b'ok' else -86709377)
        def measure(torch,torch_npu,lib,handle,symbol,operands,fn,oracle,field,trial):
            self.assertIs(operands,raw);self.assertIs(trial,row)
            self.assertEqual((handle,symbol,oracle,field),(12,'symbol',c.ORACLE,'witness_match'))
            self.assertTrue(fn(b'ok')[field]); self.assertFalse(fn(b'legacy')[field])
        with patch.object(c.slab_run,'capacity',return_value={'core_count':32}), \
             patch.object(c,'existing_kernel',return_value=contextlib.nullcontext(('sealed','symbol'))), \
             patch.object(c.inputs,'prepare',return_value=(raw,expected,c.EVIDENCE_PINS|{'packed_weight_sha256':'f'*64,'packed_activation_sha256':'b'*64})), \
             patch.object(c,'validate_inputs'),patch.object(c.inputs,'compare_output',side_effect=compare), \
             patch.object(c.slab_run,'register_verified',return_value=12),patch.object(c.slab_run,'measure_registered',side_effect=measure), \
             patch.object(c.slab_run,'build',side_effect=AssertionError('no compile')), \
             patch.object(c.slab_run,'compare_synthetic',side_effect=AssertionError('wrong oracle')):
            c.run_case(None,None,None,None,report,row)
        self.assertTrue(report['model_asset_loaded']); self.assertEqual(row['weight_sha256'],c.EVIDENCE_PINS['weight_sha256'])


if __name__=='__main__':
    unittest.main()
